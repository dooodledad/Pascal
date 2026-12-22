"""Linked GitHub-issue context for reviews (issue #19).

A PR body/title saying ``Closes #123`` states intent Pascal previously
never saw: only the PR title/body reached the model. This module
extracts the referenced issue numbers, fetches those issues via the
GitHub API, and hands capped title/body text to the worker, which
injects it into the prompt payload as untrusted data (same banner as
the diff itself).

Everything is best-effort: a missing/forbidden issue, a client without
``get_issue``, or an oversized body degrades to less context, never to
a blocked review. No external trackers (Jira/Linear) — GitHub-native
only, per the issue's scope.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from bisect import bisect_right
from collections import deque

from .prompt import _utf8_len, _utf8_prefix

logger = logging.getLogger(__name__)

MAX_LINKED_ISSUES = 5
MAX_ISSUE_BODY_CHARS = 4000
MAX_LINKED_TOTAL_CHARS = 8000
# Byte cap for the free-form API `state` field (#2094 review).
_MAX_STATE_BYTES = 64
# Overall deadline for the linked-issue fetch burst (#584): the client
# timeout applies per call, so without a bound a hung endpoint cost up
# to MAX_LINKED_ISSUES sequential timeouts on the review's critical
# path. Mirrors the worker's repo-context burst (#384).
_FETCH_DEADLINE_S = 15.0

_KEYWORD_RE = re.compile(
    # GitHub's full closing-keyword list (close/closed, fix/fixed,
    # resolve/resolved) plus refs/references — singular and past-tense
    # forms link issues on GitHub too, so they count here.
    r"\b(?:clos(?:e|es|ed)|fix(?:es|ed)?|resolv(?:e|es|ed)|refs?|references?)\b",
    re.IGNORECASE,
)
<<<<<<< HEAD
# Repo qualifier grammar for cross-repo references (owner/repo#N).
# Matches the delivery clients' repo part charset (no traversal/empty).
_REPO_QUALIFIER = r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"
_REPO_QUALIFIER_RE = re.compile(_REPO_QUALIFIER)
# Same-line only: [ \t] (not \s) so a bare #N on a following line is
# not swept into the previous keyword's list as a continuation. The
# optional owner/repo qualifier (#366) is captured per reference.
_NUMBER_LIST_RE = re.compile(
    r"(?:[ \t]*(?:" + _REPO_QUALIFIER + r")?#(\d+)[ \t]*(?:,|\band\b)?)+",
    re.IGNORECASE,
)
_REF_IN_LIST_RE = re.compile(r"(?:" + _REPO_QUALIFIER + r")?#(\d+)")
_REF_PART_RE = re.compile(r"(" + _REPO_QUALIFIER + r")?#(\d+)")


def _valid_repo_qualifier(repo: str | None) -> bool:
    """A qualified owner/repo with no traversal/empty segments (#366)."""
    if not isinstance(repo, str) or not _REPO_QUALIFIER_RE.fullmatch(repo):
        return False
    return all(part not in ("", ".", "..") for part in repo.split("/"))

=======
# Same-line only: horizontal Unicode whitespace (not \s) so a bare #N
# on a following line is not swept into the previous keyword's list as
# a continuation, while NBSP/em-space pasted from web/Word still count
# (#1417).
# Horizontal whitespace only: exclude every character Python treats as
# a line boundary (\r, \n, \v, \f, \x1c-\x1e, \x85, U+2028, U+2029)
# so "Closes #1<sep>#2" keeps the same-line-only invariant for all
# separators splitlines() recognizes (#1417 Pascal review).
# Separators between numbers: an optional comma, optional `and`, or
# `, and` (Oxford comma, #231) — plus the plain whitespace continuation
# `#12 #34`.
_HWS = r"[^\S\r\n\u2028\u2029\x0b\x0c\x1c-\x1e\x85]"
_NUMBER_LIST_RE = re.compile(
    rf"(?:{_HWS}*#(\d+){_HWS}*(?:,(?:{_HWS}*\band\b)?|\band\b)?)+", re.IGNORECASE
)
>>>>>>> origin/main

# Markdown code constructs (#1039): a keyword+#N inside a code span,
# fenced block, or blank-line-preceded indented block is documentation,
# not a closing reference GitHub would honor. Stripped before the
# keyword scan (same treatment #276 gave the @pascal command parser), so
# documentation text can neither trigger phantom issue fetches nor crowd
# real references out of the MAX_LINKED_ISSUES cap. Order matters:
# fenced blocks first (a fence inside a span cannot desynchronize the
# span pass), then indented blocks, then inline spans.
# Line-anchored fences are handled by the linear scanner below rather
# than one DOTALL regex (#1792/#1824): the old pattern backtracked over
# the `{3,}` opener run and re-scanned to end-of-text for every opener,
# so a 65KB PR body made of `~` characters or repeated ``` openers cost
# seconds of worker CPU per review. A fence is closed by a run of the
# SAME char at least as long as its opener, so a ```` block documenting
# a ``` fence must not close at the inner ```, and ~~~ fences count too.
# Indented block: blank-line-preceded (or start-of-text) run of
# lines indented 4+ spaces or a tab (Markdown indented-code rule;
# 1-3-space prose/list continuations are NOT code), allowing blank
# lines BETWEEN indented lines so a later indented paragraph
# ('Example:\n\n    Closes #42\n\n    Fixes #43') is part of the
# same block, not leaked prose (#1039 review).
# An indented-code line starts at column 4: four spaces, a tab at
# column 0, or 1-3 spaces then a tab (the tab advances to the next
# multiple of 4, CommonMark §2.2 — the #2293 tab-stop rule applied to
# this arm too, #2322).
_INDENTED_LINE = r"(?: {4}| {0,3}\t)"
_INDENTED_BLOCK_RE = re.compile(
    r"(?:\A|\r?\n[ \t]*\r?\n)"
    r"(?:(?:" + _INDENTED_LINE + r")[^\n]*\n?"
    r"|[ \t]*\r?\n(?=" + _INDENTED_LINE + r"))+"
)
# Inline code span: a backtick run closed by the SAME-length MAXIMAL
# run, possibly across lines — ``Closes #123`` (double-backtick) and
# multi-line spans must not leak their contents as real references.
# CommonMark §6.1: a backtick string is a maximal run, so the opener
# must not be part of a longer run and the closer must be exactly the
# opener's length — `Closes #99` followed by `` (a longer run) is
# literal prose, not a span (#2292). Backslash escapes are honoured
# for openers (#2323): a run preceded by an odd number of backslashes
# is literal prose and cannot open a span. Inside an open span escapes
# do not apply (CommonMark §2.4/§6.1), so the next matching run closes
# it regardless of any preceding backslash.
# No blank line inside a span: a stray backtick in one paragraph
# must not swallow a real reference in the next paragraph.
_BLANK_LINE_RE = re.compile(r"\r?\n[ \t]*\r?\n")


def _blank_inline_spans(text: str) -> str:
    """Replace inline code spans with a single space (escape-aware)."""
    length = len(text)
    runs: list[tuple[int, int, bool]] = []
    i = 0
    while i < length:
        if text[i] != "`":
            i += 1
            continue
        j = i
        while j < length and text[j] == "`":
            j += 1
        backslashes = 0
        k = i - 1
        while k >= 0 and text[k] == "\\":
            backslashes += 1
            k -= 1
        runs.append((i, j - i, backslashes % 2 == 0))
        i = j
    if not runs:
        return text
    # Parity applies only to an OPENER: CommonMark backslash escapes do
    # not work inside a code span, so once open, the next maximal run of
    # the matching length closes it regardless of any preceding backslash
    # (#2323 review). Every run is therefore a potential closer, while
    # only an even-backslash run can open.
    by_length: dict[int, list[int]] = {}
    for index, (_, run_length, _) in enumerate(runs):
        by_length.setdefault(run_length, []).append(index)
    pieces: list[str] = []
    previous = 0
    index = 0
    while index < len(runs):
        start, run_length, eligible = runs[index]
        if eligible:
            candidates = by_length[run_length]
            position = bisect_right(candidates, index)
            if position < len(candidates):
                closer_index = candidates[position]
                closer_start, closer_length, _ = runs[closer_index]
                if (
                    _BLANK_LINE_RE.search(text, start + run_length, closer_start)
                    is None
                ):
                    pieces.append(text[previous:start])
                    pieces.append(" ")
                    previous = closer_start + closer_length
                    index = closer_index + 1
                    continue
        index += 1
    pieces.append(text[previous:])
    return "".join(pieces)


_FENCE_RUN_RE = re.compile(r"`{3,}|~{3,}")
# Container prefixes (#2321): blockquote markers and list markers before
# a fence line. A fence opened inside a container ("- ```", "> ```",
# "1. ```") is still a fence; the scanners strip these prefixes before
# testing for a fence opener/closer.
_BLOCKQUOTE_PREFIX_RE = re.compile(r" {0,3}> ?")
_LIST_MARKER_RE = re.compile(r" {0,3}(?:[-+*]|\d{1,9}[.)])(?:[ \t]+|$)")


def _split_container(line: str) -> tuple[str, tuple[int, int]]:
    """Strip blockquote/list container prefixes from a fence line.

    Returns (remaining content, (quote_depth, list_depth)). Both prefixes
    may nest (`> - ````); the depth pair identifies the container so a
    closer is only matched for a compatible container (#2321).
    """
    quotes = 0
    lists = 0
    changed = True
    while changed:
        changed = False
        match = _BLOCKQUOTE_PREFIX_RE.match(line)
        if match is not None:
            quotes += 1
            line = line[match.end() :]
            changed = True
        match = _LIST_MARKER_RE.match(line)
        if match is not None:
            lists += 1
            line = line[match.end() :]
            changed = True
    return line, (quotes, lists)


def _line_starts(text: str) -> list[int]:
    """Offsets of every line start (the index the scanners below use)."""
    starts = [0]
    pos = text.find("\n")
    while pos != -1:
        starts.append(pos + 1)
        pos = text.find("\n", pos + 1)
    return starts


def _line_end(starts: list[int], index: int, length: int) -> int:
    """End offset of line `index`, excluding its newline."""
    if index + 1 < len(starts):
        return starts[index + 1] - 1
    return length


def _fence_opener(line: str) -> tuple[str, int] | None:
    """(char, run length) when `line` opens a fence, else None.

    At most three leading SPACES, then >=3 backticks whose info string
    holds no backtick, or >=3 tildes with any info string.

    A tab is not fence indentation: it expands to the next multiple of
    4 columns (CommonMark §2.2), so a tab-indented run is a 4-column
    indented code line, and a fence opener accepted there blanked a
    real closing reference (#2293).
    """
    line, _ = _split_container(line)
    i = 0
    while i < 3 and i < len(line) and line[i] == " ":
        i += 1
    if i >= len(line) or line[i] not in "`~":
        return None
    char = line[i]
    j = i
    while j < len(line) and line[j] == char:
        j += 1
    if j - i < 3:
        return None
    if char == "`" and "`" in line[j:]:
        return None
    return char, j - i


def _fence_closer(line: str, indent: str) -> tuple[str, int] | None:
    """(char, run length) when `line` is a closing fence line, else None.

    A closing fence line is <=3 `indent` characters, then a run of one
    fence char, then nothing but spaces, tabs and one trailing CR
    (CommonMark: the closing fence uses the same char as the opener and
    may only be followed by spaces/tabs, so `` ```~ `` is content, not a
    closer).
    """
    if line.endswith("\r"):
        line = line[:-1]
    line, _ = _split_container(line)
    i = 0
    while i < 3 and i < len(line) and line[i] in indent:
        i += 1
    if i >= len(line) or line[i] not in "`~":
        return None
    char = line[i]
    j = i
    while j < len(line) and line[j] == char:
        j += 1
    run = j - i
    if run < 3:
        return None
    if any(c not in " \t" for c in line[j:]):
        return None
    return char, run


class _CloserIndex:
    """Closing-fence lines indexed for "next closer after line i" queries.

    For each fence char and each run length the lines whose closing run
    is at least that long are kept in ascending order, so a query is one
    binary search instead of a rescan to end-of-text — the quadratic
    term #1792/#1824 was about. Building the per-length lists costs the
    sum of the closer runs, which is bounded by the text length.
    """

    def __init__(self, text: str, starts: list[int], indent: str) -> None:
        length = len(text)
        entries: dict[tuple[str, tuple[int, int]], list[tuple[int, int]]] = {}
        longest: dict[tuple[str, tuple[int, int]], int] = {}
        for index, start in enumerate(starts):
            if start >= length:
                continue
            line = text[start : _line_end(starts, index, length)]
            found = _fence_closer(line, indent)
            if found is not None:
                char, run = found
                _, container = _split_container(line)
                key = (char, container)
                entries.setdefault(key, []).append((index, run))
                longest[key] = max(longest.get(key, 0), run)
        self._lines: dict[tuple[str, tuple[int, int]], list[list[int]]] = {}
        for key, found_entries in entries.items():
            by_run: list[list[int]] = [[] for _ in range(longest[key] + 1)]
            for index, run in found_entries:
                for minimum in range(3, run + 1):
                    by_run[minimum].append(index)
            self._lines[key] = by_run

    def next_after(
        self,
        index: int,
        char: str,
        run: int,
        container: tuple[int, int] = (0, 0),
    ) -> int | None:
        """Line index of the first compatible closer after `index`.

        The closer must use the same fence char with run >= `run` and have
        a container no deeper than the opener's (#2321): a list-item or
        blockquote fence may close at a shallower container (a column-0
        closer ends the list item), but a top-level fence is not closed
        by a quoted or listed line.
        """
        quotes, lists = container
        best: int | None = None
        for q in range(quotes + 1):
            for list_depth in range(lists + 1):
                by_run = self._lines.get((char, (q, list_depth)))
                if by_run is None or run < 3 or run >= len(by_run):
                    continue
                lines = by_run[run]
                position = bisect_right(lines, index)
                if position < len(lines):
                    candidate = lines[position]
                    if best is None or candidate < best:
                        best = candidate
        return best


def _blank_fenced_blocks(text: str) -> str:
    """Replace closed line-anchored fenced blocks with a single space.

    Linear equivalent of the old `_FENCED_BLOCK_RE.sub(" ", text)`:
    opener lines are checked in order and a closed block's span is
    blanked, resuming after the closing line. An opener without a
    closing line is left in place for `_blank_unterminated_fences`.
    """
    length = len(text)
    starts = _line_starts(text)
    # Space-only indent (#2293): a tab-indented run is 4-column
    # indented code, never a closing fence (CommonMark §4.5), matching
    # `_blank_unterminated_fences`'s ` {0,3}` opener regex.
    closers = _CloserIndex(text, starts, indent=" ")
    pieces: list[str] = []
    previous = 0
    index = 0
    while index + 1 < len(starts):
        start = starts[index]
        line_text = text[start : _line_end(starts, index, length)]
        opener = _fence_opener(line_text)
        if opener is not None:
            # A closing fence is a run of the opener's own char at
            # least as long as its opener — for tildes too (CommonMark
            # §4.5). Backing a tilde opener off to a shorter later run
            # (the old `longest_after` path) closed a 5-run fence on a
            # 4-tilde content line and leaked refs after it (#2290).
            _, container = _split_container(line_text)
            closer = closers.next_after(index, opener[0], opener[1], container)
            if closer is not None:
                pieces.append(text[previous:start])
                pieces.append(" ")
                previous = _line_end(starts, closer, length)
                index = closer + 1
                continue
        index += 1
    pieces.append(text[previous:])
    return "".join(pieces)


def _blank_unterminated_fences(text: str) -> str:
    """Blank unterminated fence tails before the inline-span pass.

    A valid fence opener (line-anchored, <=3 spaces indent, and for
    backtick fences an info string without backticks) with no closing
    fence runs to end-of-text in Markdown, so everything from it is
    blanked. Any other run (mid-line, >3-space indent, backticks in the
    info string) is not a fence and stays literal prose: tildes never
    form an inline span at all, and the inline-span pass already keeps
    a backtick span inside one paragraph on a same-length maximal run —
    so blanking its paragraph tail only dropped real references after
    a stray run (#2291). Closed fences are skipped (the fence pass
    strips them).

    Line starts and closing fences are indexed once, so a body of
    repeated ``` runs costs one scan instead of a scan to end-of-text
    per run (#1824).
    """
    length = len(text)
    starts = _line_starts(text)
    closers = _CloserIndex(text, starts, indent=" ")
    deletions: list[tuple[int, int]] = []
    pos = 0
    while True:
        m = _FENCE_RUN_RE.search(text, pos)
        if m is None:
            break
        run = m.group(0)
        line_index = bisect_right(starts, m.start()) - 1
        line_start = starts[line_index]
        line_end = _line_end(starts, line_index, length)
        line_text = text[line_start:line_end]
        content, container = _split_container(line_text)
        content_start = line_start + len(line_text) - len(content)
        indent = text[content_start : m.start()]
        opener = _fence_opener(line_text)
        valid_opener = (
            len(indent) <= 3
            and indent.strip(" ") == ""
            and opener is not None
            and opener == (run[0], len(run))
        )
        # For a valid opener only a container-compatible closing fence
        # counts (same run, <=3 spaces, nothing else but spaces/CR on
        # the line — after stripping the opener's container prefix). Any
        # other run is content.
        if valid_opener:
            closing = closers.next_after(line_index, run[0], len(run), container)
            if closing is not None:
                pos = _line_end(starts, closing, length)
                continue
            deletions.append((m.start(), length))
            break
        pos = m.end()
    if not deletions:
        return text
    pieces = []
    prev = 0
    for start, end in deletions:
        pieces.append(text[prev:start])
        prev = end
    pieces.append(text[prev:])
    return "".join(pieces)


# HTML comments (#1418): PR templates carry boilerplate like
# `<!-- Closes #123 -->` that GitHub does not render; it must not fetch
# or inject that issue into the review prompt. Closed comments only, so
# a stray opener in prose does not swallow the rest of the body.
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def _strip_code_constructs(text: str) -> str:
    """Blank out Markdown code spans/blocks before keyword matching.

    Fenced blocks (```...```) first, then blank-line-preceded indented
    blocks (4+ spaces/tab after a blank line), then inline `spans`. Each
    construct is replaced by a single space so neighbouring prose can
    never fuse into a new keyword. Unterminated/pathological input
    degrades to scanning the (partially) stripped text — never raises.
    """
    try:
        text = _blank_fenced_blocks(text)
        # Indented blocks next (before unterminated-fence blanking, so
        # a fence run inside an indented block cannot swallow following
        # prose, and before inline spans, so a leading span cannot
        # push a 1-3-space prose line to 4 spaces).
        text = _INDENTED_BLOCK_RE.sub(" ", text)
        # Unterminated fences run to end-of-text: blank them before the
        # inline pass (which would mangle stray ``` into single-backtick
        # spans and leak their contents). Non-opener runs are left as
        # literal prose (see helper).
        text = _blank_unterminated_fences(text)
        text = _blank_inline_spans(text)
        # Run HTML-comment stripping last (#3059) so an unmatched `<!--`
        # inside a code fence, indented block, or inline span is already
        # blanked and cannot pair with a later `-->` across prose.
        text = _HTML_COMMENT_RE.sub(" ", text)
    except Exception:  # noqa: BLE001 — best-effort sanitize, scan raw on failure
        return text
    return text


def _fit_json_field(entry: dict, field: str, text: str, budget: int) -> int:
    """Set entry[field] to the longest UTF-8 byte-prefix of text whose
    serialized entry stays within budget; return the serialized byte
    length (#2094).  Monotonic in the byte cap, so binary search instead
    of a shrink loop that can stall or overshoot on multi-byte text.
    """
    lo, hi = 0, _utf8_len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        entry[field] = _utf8_prefix(text, mid)
        if _utf8_len(json.dumps(entry, ensure_ascii=False)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    entry[field] = _utf8_prefix(text, lo)
    return _utf8_len(json.dumps(entry, ensure_ascii=False))


def parse_linked_issue_refs(text: str) -> list[tuple[str | None, int]]:
    """(repo, number) references from Closes/Fixes/Refs-style keywords.

    Handles keyword lists ("Closes #1, #2 and #3") and qualified
    cross-repo references ("Fixes other-org/other-repo#7"), is
    case-insensitive, dedupes preserving first-seen order, and ignores
    bare mentions without a linking keyword. ``repo`` is the literal
    ``owner/repo`` qualifier, or None for a same-repo reference. The
    duplicate key is (repo, number) so the same number in two repos is
    kept distinct. At most ``MAX_LINKED_ISSUES`` refs are returned
    (fetch cap applies too).
    """
    if not isinstance(text, str) or not text:
        return []
    text = _strip_code_constructs(text)
    refs: list[tuple[str | None, int]] = []
    seen: set[tuple[str | None, int]] = set()
    for keyword in _KEYWORD_RE.finditer(text):
        tail = _NUMBER_LIST_RE.match(text, keyword.end())
        if tail is None:
            continue
        for part in _REF_IN_LIST_RE.finditer(tail.group(0)):
            match = _REF_PART_RE.fullmatch(part.group(0))
            if match is None:
                continue
            repo, digits = match.group(1), match.group(2)
            if repo is not None and not _valid_repo_qualifier(repo):
                continue
            # Check the full digit run so a mixed reference like #12٣
            # cannot be mistaken for either #12 or #123.
            if not digits.isascii():
                continue
            # Cap the run before int() (#1238): GitHub issue numbers
            # are far smaller than 10 digits, and a >4300-digit run
            # raises ValueError from Python's int-string limit,
            # escaping the worker's best-effort context entirely.
            if len(digits) > 10:
                continue
            number = int(digits)
            if number <= 0:
                continue
            ref_repo = repo if repo else None
            key = (ref_repo.lower() if ref_repo else None, number)
            if key in seen:
                continue
            seen.add(key)
            refs.append((ref_repo, number))
            if len(refs) >= MAX_LINKED_ISSUES:
                return refs
    return refs


def parse_linked_issue_numbers(text: str) -> list[int]:
    """Issue numbers referenced by Closes/Fixes/Refs-style keywords.

    Numbers-only view of :func:`parse_linked_issue_refs` kept for
    callers that need just the numbers (same-repo and qualified refs;
    qualified refs carry their repo in the refs API, #366). Dedupes
    numbers preserving first-seen order; capped at MAX_LINKED_ISSUES.
    """
    numbers: list[int] = []
    seen: set[int] = set()
    for _repo, number in parse_linked_issue_refs(text):
        if number not in seen:
            seen.add(number)
            numbers.append(number)
            if len(numbers) >= MAX_LINKED_ISSUES:
                break
    return numbers


def fetch_linked_issues(
    github,
    repo: str,
    numbers: list[int],
    installation_id: int,
    *,
    max_issues: int = MAX_LINKED_ISSUES,
    per_issue_chars: int = MAX_ISSUE_BODY_CHARS,
    total_chars: int = MAX_LINKED_TOTAL_CHARS,
) -> list[dict]:
    """Fetch capped {number, title, body[, state]} dicts for `numbers`.

    Per-issue failures (404, forbidden, client without get_issue,
    malformed payload, number mismatch) skip that issue only; the
    remaining context is still returned. Total serialized payload bytes
    across all issues (titles, bodies, state, and JSON overhead) never
    exceed ``total_chars``.
    """
    # #1370: the three budget params were used directly as slice bounds
    # and arithmetic: floats/strings raised TypeError and a negative
    # max_issues silently mis-sliced. Validate them like the numbers list.
    for _name, _value in (
        ("max_issues", max_issues),
        ("per_issue_chars", per_issue_chars),
        ("total_chars", total_chars),
    ):
        if isinstance(_value, bool) or not isinstance(_value, int) or _value < 0:
            raise ValueError(f"{_name} must be a non-negative integer")
    # A bytes/bytearray container iterates as ints (49, 50, ...), so
    # every byte value would become a "requested" issue number and
    # silently fetch unrelated issues (#1722). It never means that --
    # mirrors the str outcome below (no numbers -> no context).
    # A non-iterable container (int/None/object) previously escaped raw
    # TypeError at the loop below (#1439): anything that cannot be
    # iterated means no numbers -> no context. Keep accepting arbitrary
    # iterables (generators, dict_keys, range, custom sequences), not
    # just concrete collections (Pascal review).
    if isinstance(numbers, (str, bytes, bytearray)) or not numbers:
        return []
    try:
        iterator = iter(numbers)
    except TypeError:
        return []
    # Input hygiene (#1251): only real positive ints, deduped in
    # order — bools (True == 1), floats and duplicates previously
    # passed straight through, triple-charging the total budget.
<<<<<<< HEAD
    # #366: entries may also be (repo, number) refs from
    # parse_linked_issue_refs; None repo means the default `repo`.
    # The duplicate key is (repo, number) so the same number in two
    # repos is distinct. Malformed repo qualifiers are skipped.
    seen: set[tuple[str, int]] = set()
    cleaned: list[tuple[str, int]] = []
    for item in numbers:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            ref_repo, n = item
            if ref_repo is None:
                target_repo = repo
            elif _valid_repo_qualifier(ref_repo):
                target_repo = ref_repo
            else:
                continue
        else:
            target_repo, n = repo, item
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
=======
    seen: set[int] = set()
    cleaned: list[int] = []
    for n in iterator:
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0 or n in seen:
>>>>>>> origin/main
            continue
        key = (target_repo.lower(), n)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append((target_repo, n))
    selected = cleaned[:max_issues]
    if not selected:
        return []

    def fetch_one(target_repo, number):
        try:
            return github.get_issue(target_repo, number, installation_id)
        except Exception:  # noqa: BLE001 — linked context is best-effort
            logger.debug("linked issue %s#%s skipped", target_repo, number)
            return None

    # Fetch concurrently under one overall deadline (#584), like the
    # worker's repo-context burst (#384): caps and the total budget are
    # applied afterwards in `numbers` order, so results (including
    # budget truncation) are identical to the old serial loop.
    deadline = time.monotonic() + _FETCH_DEADLINE_S
<<<<<<< HEAD
    by_ref: dict[tuple[str, int], object] = {}
    ex = ThreadPoolExecutor(max_workers=min(len(selected), MAX_LINKED_ISSUES))
    futures = {}
    try:
        futures = {ex.submit(fetch_one, r, n): (r, n) for r, n in selected}
        try:
            for fut in as_completed(futures, timeout=_FETCH_DEADLINE_S):
                if time.monotonic() > deadline:
                    break
                try:
                    by_ref[futures[fut]] = fut.result()
                except Exception:  # noqa: BLE001 — fetch_one already swallows
                    by_ref[futures[fut]] = None
        except FuturesTimeoutError:
            # Deadline passed with futures outstanding: degrade to the
            # results collected so far; missing numbers skip below.
            pass
    finally:
        # Cancel what never started and do NOT wait for in-flight calls:
        # shutdown(wait=True) would drain a hung fetch and defeat the
        # deadline. In-flight threads end on their own client timeout;
        # their results are simply unused.
        for fut in futures:
            fut.cancel()
        ex.shutdown(wait=False, cancel_futures=True)
=======
    lock = threading.Lock()

    # Daemon worker threads (#1436): a ThreadPoolExecutor's non-daemon
    # workers persist until the client call returns and join at
    # interpreter exit, so deadline-expired fetches accumulated and
    # could block exit. Daemon threads let the caller return at the
    # deadline and never hold up exit; results land in ``collected``
    # under a lock and are snapshotted after the joins. ``collected``
    # is never rebound, so a late worker can only write into the
    # internal dict, never into the snapshot the caller reads (#2683).
    collected: dict[int, object] = {}
    pending: deque[int] = deque(selected)  # popleft is thread-safe

    def worker() -> None:
        while True:
            try:
                number = pending.popleft()
            except IndexError:
                return
            if time.monotonic() > deadline:
                return
            result = fetch_one(number)
            with lock:
                collected[number] = result

    # Cap concurrent fetches at MAX_LINKED_ISSUES (#2683 finding), like
    # the old pool's max_workers=min(len(selected), MAX_LINKED_ISSUES):
    # selected can exceed the cap when max_issues is raised, and one
    # thread per number would burst the API and spawn unbounded threads.
    worker_count = min(len(selected), MAX_LINKED_ISSUES)
    threads: list[threading.Thread] = [
        threading.Thread(
            target=worker,
            name=f"linked-issue-worker-{i}",
            daemon=True,
        )
        for i in range(worker_count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if thread.is_alive():
            thread.join(remaining)
    with lock:
        by_number = dict(collected)
>>>>>>> origin/main

    fetched: list[dict] = []
    budget = total_chars
    for target_repo, number in selected:
        if budget <= 0:
            break
        issue = by_ref.get((target_repo, number))
        # Response identity is type-strict (#1721): True == 1 and
        # 1.0 == 1 under loose equality, so a bool/float "number" would
        # pass as the requested issue and be re-emitted under it.
        if (
            not isinstance(issue, dict)
            or type(issue.get("number")) is not int
            or issue["number"] != number
        ):
            continue
        title = issue.get("title") if isinstance(issue.get("title"), str) else ""
        body = issue.get("body") if isinstance(issue.get("body"), str) else ""
        state = issue.get("state")
        # Charge the title and JSON overhead against the total budget
        # too (#2094 review): an uncapped title could otherwise ship
        # arbitrary bytes beside the budgeted body.
        entry: dict = {"number": number, "title": "", "body": ""}
        if target_repo != repo:
            # #366: cross-repo context carries the qualified repo so the
            # prompt can tell it apart from a same-numbered PR-repo issue.
            entry["repo"] = target_repo
        if isinstance(state, str) and state:
            # Cap the free-form API `state` too (#2094 review): every
            # field is bounded so the serialized payload cannot exceed
            # the budget through an oversized state string. GitHub
            # states are short enums, so a small fixed byte cap is safe.
            entry["state"] = _utf8_prefix(state, min(_MAX_STATE_BYTES, budget))
        # Not even an empty-title/body entry fits in what remains.
        if _utf8_len(json.dumps(entry, ensure_ascii=False)) > budget:
            break
        shell = _fit_json_field(entry, "title", title, budget)
        body = _utf8_prefix(body, min(per_issue_chars, max(budget - shell, 0)))
        size = _fit_json_field(entry, "body", body, budget)
        budget -= size
        fetched.append(entry)
    return fetched
