"""The precision gate — the only thing between raw model output and what a
human reviewer would tolerate. It applies conservative confidence, nit,
duplicate, and changed-line anchor rules:

1. Confidence floor: the model must believe its own finding.
2. Nit suppression: style/formatting noise is dropped unless the model is
   very sure, and only when nits are enabled at all.
3. Added-line anchoring: findings must refer to an added line in a changed
   repository-relative path. Apply this before deduplication so an unpostable
   candidate cannot suppress a postable finding nearby.
4. Duplicate suppression: same-location or identical-title findings collapse
   to the most confident candidate.

Everything downstream (eval, reports) sees only gated comments.

"""

from __future__ import annotations

import bisect
import fnmatch
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import lru_cache
from pathlib import PurePosixPath

from .rules import _globstar_zero_variants
from .schema import Comment, is_finite_number

# #1365: prompt v12/v14 emit `formatting` for the same style/formatting
# noise the gate drops via `style`; both need >=0.9 confidence.
NIT_CATEGORIES = {"style", "formatting"}


def file_path_key(file) -> str | None:
    """Usable path for a payload file dict, or None (#1040, twin of #867).

    Only a non-empty *string* ``filename`` may shadow ``path``; any
    other ``filename`` value (truthy non-string such as an int, or an
    empty string) defers to ``path``, and only a non-empty string
    ``path`` is usable (#1690: an empty ``path`` previously propagated
    as "" and matched catch-all rules / counted as skip_paths-skipped).
    The old ``file.get("filename") or file.get("path")`` picked
    the first truthy value regardless of type, so a malformed
    ``filename`` silently discarded a valid ``path``.
    """
    if not isinstance(file, dict):
        return None
    filename = file.get("filename")
    if isinstance(filename, str) and filename:
        return filename
    path = file.get("path")
    return path if isinstance(path, str) and path else None


@lru_cache(maxsize=64)
def _combined_skip_matcher(globs: tuple[str, ...]) -> re.Pattern[str]:
    """One alternation regex for a skip-glob set (#774).

    fnmatch.translate already emits ``(?s:...)\\Z`` patterns, so the
    alternation keeps fnmatch.fnmatch's semantics exactly; globs are
    normcased at compile time and the path at match time so fnmatch's
    OS-case folding is preserved (same approach as Rule._matcher, #749).
    """
    # Zero-directory variants for whole-segment globstars (#651, #3152,
    # #3181): `**/` means "zero or more directories" (fnmatch requires
    # the `/`), so each eligible `**/` may collapse independently — the
    # original glob plus every zero-directory combination, the same
    # expansion Rule._matcher uses (#341). The old g.replace("**/", "")
    # only ever produced the all-collapsed variant, so
    # `src/**/foo/**/bar` missed `src/x/foo/bar` (zero dirs at the
    # second `**/`), and it also collapsed non-segment occurrences such
    # as `a**/b`, wrongly skipping `ab`. Non-segment `**/` is
    # intentionally left to fnmatch alone: only whole segments mean
    # "zero or more directories" (pinned in tests/test_gate.py).
    expanded: list[str] = []
    for g in globs:
        expanded.extend(_globstar_zero_variants(g))
    normcased = [os.path.normcase(g) for g in expanded]
    combined = (
        "(?:"
        + "|".join(fnmatch.translate(g).removesuffix("\\Z") for g in normcased)
        + ")\\Z"
    )
    return re.compile(combined)


def path_skipped(file, globs) -> bool:
    """True when this file's path matches one of the repo's skip globs.

    Shared by the worker's review scope and the adapters' incomplete-diff
    guard (#968/#1331): a file the repo excluded is never reviewed, so a
    diff GitHub/GitLab withheld for it must not fail the whole fetch.
    """
    if globs is None:
        return False
    if isinstance(globs, (str, bytes, bytearray, Mapping)) or not isinstance(
        globs, Iterable
    ):
        raise TypeError("globs must be a sequence of glob strings, not a string")
    globs_list = list(globs)
    if any(not isinstance(g, str) for g in globs_list):
        raise TypeError("globs must contain only glob strings")
    if not globs_list or not isinstance(file, dict):
        return False
    path = file_path_key(file)
    if path is None:
        return False
    # #774: match against one compiled alternation instead of fanning out
    # fnmatch per glob per file (~115ms/review at the documented caps of
    # 100 globs x 3000 files).
    return (
        _combined_skip_matcher(tuple(globs_list)).match(os.path.normcase(path))
        is not None
    )


_HUNK = re.compile(r"^@@ -[0-9]+(?:,[0-9]+)? \+([0-9]+)(?:,([0-9]+))? @@")
# Combined (diff --cc) header: one -start,count per parent, then the
# new side — `@@@ -1,2 -1,2 +1,3 @@@`. Body lines carry TWO prefix
# chars, one per parent, each comparing the result against that
# parent: '+' = in result, missing from that parent; '-' = in that
# parent, missing from result; ' ' = in both. The reviewed base is
# parent 1 (first parent / ours / HEAD), so a right-side addition
# is '+' in the FIRST column (`++` or `+ `); ` +` is content already
# present in parent 1 and is NOT an addition (#449 review).
# The header is pinned to exactly two parent ranges: >=3-parent
# (octopus) hunks would carry wider prefixes the two-column body
# logic cannot read, so they fail closed (right_line=None skips
# the hunk) instead of mis-numbering later additions.
_COMBINED_HUNK = re.compile(
    r"^@@@ -[0-9]+(?:,[0-9]+)? -[0-9]+(?:,[0-9]+)? \+([0-9]+)(?:,([0-9]+))? @@@"
)


def _hunk_start(match) -> int | None:
    """int() of a hunk-start capture, None on an over-long digit run
    (#1239): a >4300-digit start raises ValueError from Python's
    int-string limit — treat it as an unparseable header (the
    existing fail-closed arm) instead of escaping the gate."""
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _lf_lines(text: str) -> list[str]:
    """Split on LF only (#1584): str.splitlines() also breaks on
    Unicode line boundaries (U+2028/U+2029, VT, FF, NEL, FS/GS/RS)
    that can appear inside a diff line's content, tearing a deleted
    line into a fake added one."""
    if not text:
        return []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def _hunk_count(match) -> int | None:
    """int() of a hunk's new-side line count (default 1), None on junk."""
    try:
        raw = match.group(2)
        return 1 if raw is None else int(raw)
    except (ValueError, IndexError):
        return None


def changed_right_lines(patch: str | None) -> set[int]:
    """Return new-side added lines from a unified diff patch.

    Handles both plain `@@` hunks (one-char prefixes) and combined
    `@@@` hunks from `diff --cc` (two-char prefixes; an addition is
    any line whose FIRST char is '+', parent 1 being the base).
    """
    if not isinstance(patch, str) or not patch:
        return set()
    added: set[int] = set()
    right_line: int | None = None
    combined = False
    # Remaining new-side line count for the current hunk (#1416): when a
    # full-diff text is fed whole, the next file's `---`/`+++` headers
    # appear outside any hunk and must not be counted as body lines.
    remaining: int | None = None
    for line in _lf_lines(patch):
        if line.startswith(("diff --git ", "diff --cc ", "diff --combined ")):
            # #1416: a new file section resets numbering; identifiers
            # from the previous file must not carry across.
            right_line = None
            combined = False
            remaining = None
            continue
        if line.startswith("@@@"):
            match = _COMBINED_HUNK.match(line)
            right_line = _hunk_start(match) if match else None
            combined = right_line is not None
            remaining = _hunk_count(match) if match else None
            if right_line == 0 and remaining:  # #448: line 0 is malformed
                right_line = None
            continue
        if line.startswith("@@"):
            match = _HUNK.match(line)
            right_line = _hunk_start(match) if match else None
            combined = False
            remaining = _hunk_count(match) if match else None
            if right_line == 0 and remaining:  # #448: line 0 is malformed
                right_line = None
            continue
        if line.startswith(("--- ", "+++ ")) and (remaining is None or remaining <= 0):
            # File headers outside a hunk (e.g. after a +0,0 deletion
            # hunk left right_line=0): not added lines.
            right_line = None
            combined = False
            remaining = None
            continue
        if right_line is None or line.startswith("\\"):
            continue
        if remaining is not None and remaining <= 0:
            # #448: the header promised no further new-side lines; ignore
            # malformed overrun body lines instead of authorizing them.
            continue
        if combined:
            # Pad short prefixes (trailing-whitespace-stripped blank
            # context "" or "+ " -> "+") with spaces so stripped
            # lines account exactly like canonical ones (#480).
            prefix = line[:2].ljust(2)
            if prefix[0] == "+":
                added.add(right_line)
            # Advance only when the line is present in the result:
            # a '-' in ANY parent column means absent. `- ` (parent-1
            # only) consumes no +N,C number — advancing on it would
            # shift every later addition in the hunk (#449 review).
            if prefix[1] in "+ " and prefix[0] != "-":
                right_line += 1
                if remaining is not None:
                    remaining -= 1
            continue
        if line.startswith("+"):
            added.add(right_line)
            right_line += 1
            if remaining is not None:
                remaining -= 1
        elif line.startswith("-"):
            continue
        elif line.startswith(" ") or line == "":
            # A bare "" is a blank context line whose leading space
            # was stripped in transit; git apply treats it as
            # context, so it advances the counter (#227).
            right_line += 1
            if remaining is not None:
                remaining -= 1
    return added


_OLD_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def moved_anchor(patch: str | None, line: int, radius: int = 2) -> int | None:
    """Where old-side `line` sits in the new file, if the patch edited near it.

    Returns None when no added or removed line is within `radius` lines of
    it: the code there is as it was, so this patch addressed nothing.
    """
    if not isinstance(patch, str):
        return None
    old = new = position = None
    offset, touched = 0, False
    # _lf_lines (not patch.splitlines(), #3144): splitlines() also breaks on
    # Unicode line boundaries (U+2028/U+2029, VT, FF, NEL, FS/GS/RS) that can
    # sit inside a diff line, so each stray fragment is counted as a context
    # line, advancing both counters and drifting the anchor (and the `touched`
    # test) per embedded separator.
    for text in _lf_lines(patch):
        if text.startswith("@@"):
            match = _OLD_HUNK.match(text)
            if match:
                try:
                    old, new = int(match[1]), int(match[2])
                except ValueError:
                    old = new = None
            else:
                old = new = None
            continue
        if old is None or text.startswith("\\"):
            continue
        if text.startswith("+"):
            touched = touched or abs(old - line) <= radius
            new += 1
        else:
            if old == line:
                position = new
            if text.startswith("-"):
                touched = touched or abs(old - line) <= radius
            else:
                new += 1
            old += 1
        if old <= line:
            offset = new - old
    # Hunks below `line` leave offset alone: they do not move it.
    if not touched:
        return None
    return position if position is not None else line + offset


def _normalize_relative_path(path: str) -> str:
    """POSIX-normalize a relative repo path: './src/a.py', 'src//a.py'
    and 'src/./a.py' all become 'src/a.py' (#403). Preconditions: the
    caller already rejected absolute paths and '..' components; a '.'
    result means the path named no file → ''."""
    if not path:
        return ""
    try:
        normalized = PurePosixPath(path).as_posix()
    except ValueError:
        return ""
    return "" if normalized == "." else normalized


def filter_added_line_comments(
    comments: Iterable[Comment],
    files: Iterable[dict],
) -> tuple[list[Comment], list[dict[str, str]]]:
    """Keep comments on added lines in changed, repository-relative paths.

    A comment is kept only if its line is an added line (derived from
    the patch hunks by `changed_right_lines`) in a changed file.
    Equivalent path spellings (``./src/a.py``, ``src//a.py``,
    ``src/./a.py``) resolve onto the changed file's key (#403).
    """
    # #775: collect the merged patch list per path, but compute
    # changed_right_lines lazily only for paths a comment actually
    # targets. The old loop scanned every file in the diff on every
    # gate pass (3000x waste for a 3000-file diff with one comment).
    patches_by_path: dict[str, list[str]] = {}
    for file in files:
        if not isinstance(file, dict):
            continue
        path = file_path_key(file)
        if path:
            patch = file.get("patch")
            if patch:
                # Union across duplicate entries for one path (#157):
                # assignment kept only the last entry's hunks, so a
                # finding on an earlier entry's added line was
                # rejected line_not_added.
                patches_by_path.setdefault(path, []).append(patch)
    added_by_path: dict[str, set[int]] = {}

    def _added_lines(path: str) -> set[int]:
        if path not in added_by_path:
            lines: set[int] = set()
            for patch in patches_by_path[path]:
                lines.update(changed_right_lines(patch))
            added_by_path[path] = lines
        return added_by_path[path]

    # #403: alias normalized spellings of changed-file keys to the same
    # patches so a finding naming './src/a.py' resolves to 'src/a.py'.
    canonical_path: dict[str, str] = {}
    for raw_path in list(patches_by_path):
        norm = _normalize_relative_path(raw_path)
        if norm and norm not in patches_by_path:
            patches_by_path[norm] = patches_by_path[raw_path]
            canonical_path[norm] = raw_path

    valid = []
    rejected = []
    for comment in comments:
        if not isinstance(comment, Comment):
            continue
        reason = None
        path = comment.path
        if not isinstance(path, str) or not path:
            reason = "invalid_path"
        else:
            pure_path = PurePosixPath(path)
            if pure_path.is_absolute() or ".." in pure_path.parts:
                reason = "invalid_path"
            else:
                # Resolve path identity without discarding significant
                # whitespace (#1907): exact changed-file key first, then
                # the stripped form as a fallback for padded model output
                # (#580). Normalize only when the exact key is absent.
                resolved = (
                    canonical_path.get(path, path) if path in patches_by_path else None
                )
                if resolved is None:
                    stripped = path.strip()
                    if stripped:
                        pure_stripped = PurePosixPath(stripped)
                        if pure_stripped.is_absolute() or ".." in pure_stripped.parts:
                            reason = "invalid_path"
                        elif stripped in patches_by_path:
                            resolved = canonical_path.get(stripped, stripped)
                        else:
                            # #403: normalize equivalent spellings (./, //,
                            # /./); the comment is re-anchored to the changed
                            # file's canonical path.
                            for candidate in (
                                _normalize_relative_path(path),
                                _normalize_relative_path(stripped),
                            ):
                                if candidate and candidate in patches_by_path:
                                    resolved = canonical_path.get(candidate, candidate)
                                    break
                if reason is None:
                    if resolved is None:
                        reason = "file_not_changed"
                    elif (
                        isinstance(comment.line, bool)
                        or not isinstance(comment.line, int)
                        or comment.line not in _added_lines(resolved)
                    ):
                        reason = "line_not_added"
                    else:
                        if resolved != path:
                            comment = replace(comment, path=resolved)
                        valid.append(comment)
                        continue
        rejected.append({"title": comment.title, "reason": reason})
    return valid, rejected


def is_well_formed(comment: object) -> bool:
    """True when every field the gate compares has the type it should.

    ``Comment`` is a plain frozen dataclass, so a hand-built one, a
    ``dataclasses.replace`` in experts mode, or a future producer can carry a
    string confidence, a ``None`` line or a non-string title. The gate is the
    last line of defense: such a comment is dropped as junk instead of raising
    out of ``sort_key``, ``dedupe`` or ``agrees`` (#1294).
    """
    return (
        isinstance(comment, Comment)
        and isinstance(comment.path, str)
        and isinstance(comment.title, str)
        and isinstance(comment.category, str)
        and isinstance(comment.line, int)
        and not isinstance(comment.line, bool)
        and is_finite_number(comment.confidence)
    )


def _validate_thresholds(
    min_confidence: float,
    category_thresholds: dict[str, float] | None,
) -> None:
    """Validate operator-supplied thresholds at the gate boundary (#1927).

    Mirrors apply_gate's max_comments and filter_expert_agreement's
    min_experts guards. A non-number previously crashed raw TypeError,
    and NaN made every comparison False (silent fail-open). Shared by
    passes_gate and apply_gate, which validates once up front (#2259)
    instead of per comment."""
    if not is_finite_number(min_confidence):
        raise ValueError("min_confidence must be a finite number")
    if category_thresholds is not None:
        if not isinstance(category_thresholds, dict):
            raise ValueError("category_thresholds must be a dict or None")
        if not all(is_finite_number(value) for value in category_thresholds.values()):
            raise ValueError("category_thresholds values must be finite numbers")


def _passes_gate_validated(
    comment: Comment,
    min_confidence: float,
    allow_nits: bool,
    category_thresholds: dict[str, float] | None,
) -> bool:
    if not is_well_formed(comment):
        return False
    # #338: an explicit per-category threshold IS the effective floor for
    # that category — it can lower the bar as well as raise it (the
    # documented example {"style": 0.3, "correctness": 0.5} exists so
    # style/formatting and low-priority categories can be admitted below
    # the defaults). Categories without an explicit threshold keep the
    # current defaults: 0.9 for style/formatting and nit-severity
    # findings (or min_confidence, if stricter), else min_confidence. Nit suppression
    # (allow_nits) remains an independent gate.
    if comment.severity == "nit" and not allow_nits:
        return False
    explicit = (
        category_thresholds.get(comment.category)
        if category_thresholds is not None
        else None
    )
    if explicit is not None:
        floor = explicit
    elif comment.category in NIT_CATEGORIES or comment.severity == "nit":
        floor = max(0.9, min_confidence)
    else:
        floor = min_confidence
    return comment.confidence >= floor


def passes_gate(
    comment: Comment,
    min_confidence: float,
    allow_nits: bool,
    category_thresholds: dict[str, float] | None = None,
) -> bool:
    _validate_thresholds(min_confidence, category_thresholds)
    return _passes_gate_validated(
        comment, min_confidence, allow_nits, category_thresholds
    )


def gate_rejection_reason(
    comment: Comment,
    min_confidence: float,
    allow_nits: bool,
    category_thresholds: dict[str, float] | None = None,
) -> str | None:
    """Why ``apply_gate`` would drop ``comment``, or None if it passes (#845).

    Mirrors ``_passes_gate_validated`` so the reviewer can surface the
    findings it discarded as ``rejected_findings`` for the worker's
    no-APPROVE decision. The check order is the gate's: nit suppression,
    then an explicit per-category threshold as that category's effective
    floor (it can lower the bar below ``min_confidence``, #338), then the
    default 0.9/min_confidence bars. Thresholds are validated by
    ``apply_gate``; a non-dict mapping raises the same AttributeError as
    the gate would.
    """
    if not is_well_formed(comment):
        # Never admitted by the gate; keep the historical label so
        # downstream reason strings stay stable.
        return "below_confidence"
    if comment.severity == "nit" and not allow_nits:
        return "nits_disabled"
    explicit = (
        category_thresholds.get(comment.category)
        if category_thresholds is not None
        else None
    )
    if explicit is not None:
        # #338: the explicit threshold IS the effective floor for this
        # category, so a comment the gate keeps must not be reported as
        # rejected here (the reverse holds too).
        return None if comment.confidence >= explicit else "below_category_threshold"
    if comment.category in NIT_CATEGORIES or comment.severity == "nit":
        floor = max(0.9, min_confidence)
    else:
        floor = min_confidence
    return None if comment.confidence >= floor else "below_confidence"


def _normalized_title(title: str) -> str:
    """Canonical title identity: case-folded with internal whitespace
    collapsed, matching worker._normalized_title / store.finding_clusters
    (#2111)."""
    return " ".join(title.lower().split())


def dedupe(comments: Iterable[Comment]) -> list[Comment]:
    """Same file + (line within ±3 or identical title): keep the most severe, then the most confident.

    Severity leads (#1229): a minor remark two lines above a blocker is a
    different problem, and keeping the more confident one alone hid the
    blocker from the reader. ``Comment.sort_key`` is that order (severity,
    then confidence, then location).

    Bucketed (#160): kept lines per path stay sorted for a bisect
    window check, and normalized titles live in a set, so the scan is
    ~O(n log n) instead of O(n^2). Semantics are clause-identical to
    the naive scan (incl. the #154 same-file title clause): insertion
    happens in the same sort order and the ±3 / identical-title tests
    read the same kept set.
    """
    kept: list[Comment] = []
    kept_lines_by_path: dict[str, list[int]] = {}
    kept_titles: set[tuple[str, str]] = set()
    for c in sorted(
        (c for c in comments if is_well_formed(c)), key=lambda c: c.sort_key()
    ):
        # Identical-title clause (#866 + #154): empty titles never
        # clash ("" == "" is not a shared title), and the title must
        # be on the SAME file — mirroring filter_expert_agreement
        # .agrees. A generic title ("Add tests") in another file is a
        # distinct finding, not a duplicate.
        c_title = _normalized_title(c.title)
        lines = kept_lines_by_path.get(c.path)
        line_clash = False
        if lines:
            i = bisect.bisect_left(lines, c.line - 3)
            line_clash = i < len(lines) and lines[i] <= c.line + 3
        # Title bucket is keyed by (path, title) (#154): an identical
        # generic title in a DIFFERENT file is a distinct finding.
        if line_clash or (bool(c_title) and (c.path, c_title) in kept_titles):
            continue
        kept.append(c)
        if lines is None:
            kept_lines_by_path[c.path] = [c.line]
        else:
            bisect.insort(lines, c.line)
        if c_title:
            kept_titles.add((c.path, c_title))
    return kept


def apply_gate(
    comments: Iterable[Comment],
    min_confidence: float,
    allow_nits: bool,
    category_thresholds: dict[str, float] | None = None,
    max_comments: int | None = None,
) -> list[Comment]:
    """Gate + dedupe, then optionally cap to the top ``max_comments``.

    The cap keeps the most important findings (severity, then confidence,
    then location — ``Comment.sort_key``), so a repo-imposed ceiling sheds
    minor noise before it sheds blockers.
    """
    if max_comments is not None and (
        isinstance(max_comments, bool)
        or not isinstance(max_comments, int)
        or max_comments <= 0
    ):
        raise ValueError("max_comments must be a positive integer or None")
    # Validate once up front (#2259): the same thresholds must raise on
    # empty input too, not only when at least one comment reaches
    # passes_gate, and each comment must not re-validate every value.
    _validate_thresholds(min_confidence, category_thresholds)
    gated = dedupe(
        [
            c
            for c in comments
            if _passes_gate_validated(
                c, min_confidence, allow_nits, category_thresholds
            )
        ]
    )
    # dedupe() already returns findings in Comment.sort_key() order, so
    # the cap is a prefix slice — no redundant re-sort (#2259).
    if max_comments is not None and len(gated) > max_comments:
        gated = gated[:max_comments]
    return gated


def filter_expert_agreement(
    comments: list[Comment], min_experts: int = 2
) -> list[Comment]:
    """Require at least min_experts distinct experts to agree on a finding.

    Agreement = same file, and (line within ±3 or identical normalized
    title). The same-file requirement applies to both clauses: an
    identical title in a different file is a different finding. A comment
    is kept iff at least min_experts distinct experts directly agree with
    it (including itself) — agreement is not transitive, so a chain of
    pairwise agreements does not carry a finding over the threshold.
    Only comments with non-empty expert_origin are counted; unattributed
    comments pass through. The result is not deduplicated (#407): callers
    gate first, then dedupe (see apply_gate).

    Bucketed (#160): per-path sorted (line, expert) lists plus a
    (path, title) -> experts map replace the O(n^2) pairwise scan;
    the agreeing-expert set per comment is identical to the naive
    definition (direct agreement only, no transitivity).
    """
    # Named ValueError for every non-int / non-positive threshold,
    # mirroring apply_gate's max_comments validation (#1724): a str or
    # None previously crashed raw TypeError at the comparison below,
    # while float/NaN/inf thresholds silently dropped every finding.
    if isinstance(min_experts, bool) or not isinstance(min_experts, int):
        raise ValueError("min_experts must be a positive integer")
    if min_experts < 1:
        raise ValueError("min_experts must be a positive integer")
    comments = [c for c in comments if is_well_formed(c)]
    if min_experts == 1:
        # #1441: keep the qualify-then-dedupe composition every other
        # branch maintains; the raw early return emitted duplicates.
        return dedupe(list(comments))

    def _attributed(c: Comment) -> bool:
        # A non-str expert_origin (list/dict/int/mixed) is malformed:
        # treat it as unattributed instead of hashing/sorting a mixed
        # type and raising TypeError (#1890).
        return isinstance(c.expert_origin, str) and bool(c.expert_origin)

    attributed = [c for c in comments if _attributed(c)]

    by_path: dict[str, list[tuple[int, str]]] = {}
    by_title: dict[tuple[str, str], set[str]] = {}
    for o in attributed:
        by_path.setdefault(o.path, []).append((o.line, o.expert_origin))
        t = _normalized_title(o.title)
        if t:
            by_title.setdefault((o.path, t), set()).add(o.expert_origin)
    path_lines: dict[str, list[int]] = {}
    for path, pairs in by_path.items():
        pairs.sort()
        path_lines[path] = [ln for ln, _ in pairs]

    def agreeing_experts(c: Comment) -> set[str]:
        experts: set[str] = set()
        pairs = by_path.get(c.path)
        if pairs:
            lines = path_lines[c.path]
            lo = bisect.bisect_left(lines, c.line - 3)
            hi = bisect.bisect_right(lines, c.line + 3)
            experts.update(exp for _, exp in pairs[lo:hi])
        t = _normalized_title(c.title)
        if t:
            experts.update(by_title.get((c.path, t), ()))
        return experts

    result = [c for c in attributed if len(agreeing_experts(c)) >= min_experts]
    # Also keep comments without expert_origin (single-expert fallback)
    result.extend(c for c in comments if not _attributed(c))
    # #407: do not dedupe here. The caller runs apply_gate next, which
    # filters before deduping; deduping agreement here kept only the
    # highest-confidence version, so an agreeing version the gate rejects
    # (nit suppression / higher category threshold) could suppress a
    # passing agreeing version.
    return result
