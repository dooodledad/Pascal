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

import re
from collections.abc import Iterable
from pathlib import PurePosixPath

from .schema import Comment

NIT_CATEGORIES = {"style"}
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def changed_right_lines(patch: str | None) -> set[int]:
    """Return new-side added lines from a unified diff patch."""
    if not isinstance(patch, str) or not patch:
        return set()
    added: set[int] = set()
    right_line: int | None = None
    for line in patch.splitlines():
        if line.startswith("@@"):
            match = _HUNK.match(line)
            right_line = int(match.group(1)) if match else None
            continue
        if right_line is None or line.startswith("\\"):
            continue
        if line.startswith("+"):
            added.add(right_line)
            right_line += 1
        elif line.startswith("-"):
            continue
        elif line.startswith(" "):
            right_line += 1
    return added


def filter_added_line_comments(
    comments: Iterable[Comment],
    files: Iterable[dict],
) -> tuple[list[Comment], list[dict[str, str]]]:
    """Keep comments on added lines in changed, repository-relative paths.

    A comment is kept only if its line is an added line (derived from
    the patch hunks by `changed_right_lines`) in a changed file.
    """
    added_by_path = {}
    for file in files:
        if not isinstance(file, dict):
            continue
        path = file.get("filename") or file.get("path")
        if isinstance(path, str) and path:
            patch = file.get("patch")
            if patch:
                added_by_path[path] = changed_right_lines(patch)

    valid = []
    rejected = []
    for comment in comments:
        path = comment.path
        if not isinstance(path, str) or not path:
            reason = "invalid_path"
        else:
            pure_path = PurePosixPath(path)
            if pure_path.is_absolute() or ".." in pure_path.parts:
                reason = "invalid_path"
            elif path not in added_by_path:
                reason = "file_not_changed"
            elif comment.line not in added_by_path[path]:
                reason = "line_not_added"
            else:
                valid.append(comment)
                continue
        rejected.append({"title": comment.title, "reason": reason})
    return valid, rejected


def passes_gate(
    comment: Comment,
    min_confidence: float,
    allow_nits: bool,
    category_thresholds: dict[str, float] | None = None,
) -> bool:
    if comment.confidence < min_confidence:
        return False
    if comment.severity == "nit":
        return allow_nits and comment.confidence >= 0.9
    if comment.category in NIT_CATEGORIES and comment.confidence < 0.9:
        return False
    # Per-category confidence thresholds (e.g., style/formatting can be lower)
    if category_thresholds is not None:
        cat_thresh = category_thresholds.get(comment.category)
        if cat_thresh is not None and comment.confidence < cat_thresh:
            return False
    return True


def dedupe(comments: Iterable[Comment]) -> list[Comment]:
    """Same file + line within ±3, or identical title: keep the most confident."""
    kept: list[Comment] = []
    for c in sorted(comments, key=lambda c: -c.confidence):
        clash = any(
            o.path == c.path and abs(o.line - c.line) <= 3 for o in kept
        ) or any(o.title.strip().lower() == c.title.strip().lower() for o in kept)
        if not clash:
            kept.append(c)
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
    gated = dedupe(
        [c for c in comments if passes_gate(c, min_confidence, allow_nits, category_thresholds)]
    )
    if max_comments is not None and len(gated) > max_comments:
        gated = sorted(gated, key=lambda c: c.sort_key())[:max_comments]
    return gated


def filter_expert_agreement(comments: list[Comment], min_experts: int = 2) -> list[Comment]:
    """Require at least min_experts distinct experts to agree on a finding.

    Agreement = same file, and (line within ±3 or identical normalized
    title). The same-file requirement applies to both clauses: an
    identical title in a different file is a different finding. A comment
    is kept iff at least min_experts distinct experts directly agree with
    it (including itself) — agreement is not transitive, so a chain of
    pairwise agreements does not carry a finding over the threshold.
    Only comments with non-empty expert_origin are counted; unattributed
    comments pass through.
    """
    if min_experts <= 1:
        return list(comments)

    attributed = [c for c in comments if c.expert_origin]

    def agrees(a: Comment, b: Comment) -> bool:
        if a.path != b.path:
            return False
        if abs(a.line - b.line) <= 3:
            return True
        title_a = a.title.strip().lower()
        return bool(title_a) and title_a == b.title.strip().lower()

    result = [
        c
        for c in attributed
        if len({o.expert_origin for o in attributed if agrees(c, o)}) >= min_experts
    ]
    # Also keep comments without expert_origin (single-expert fallback)
    result.extend(c for c in comments if not c.expert_origin)
    # Dedupe result
    return dedupe(result)
