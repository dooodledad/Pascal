"""Shared parser for posted finding title headers (#991/#1263).

The emitter writes ``**[severity/category] Title**`` at the start of
every inline comment body. The worker's feedback memory/addressed
matching and the store's draft-rule clusters both read that header;
one parser keeps their notion of "the same finding" aligned.
"""

from __future__ import annotations

import re

# Full-body, severity/category-aware, blank-line-terminated header:
# the title may span lines (only LF, never a blank line ends it
# early), ``]`` inside the title does not truncate it, and ``**`` only
# closes the title when followed by end-of-line/end-of-text. A ``]``
# inside the *category* is unrecoverable for the reader — that half is
# fixed at the emitter (build_inline_comments strips ``]``).
FINDING_TITLE_RE = re.compile(
    r"^\*\*\[(blocker|major|minor|nit)/[^\]]*\][^\S\n]*"
    r"((?:(?!\n\s*\n).)*?)\*\*[^\S\n]*(?=\n|\Z)",
    re.DOTALL,
)


def parse_finding_header(body: object) -> tuple[str, str] | None:
    """Return ``(severity, title)`` for a posted finding header, else None."""
    if not isinstance(body, str):
        return None
    match = FINDING_TITLE_RE.match(body)
    if match is None:
        return None
    severity, title = match.group(1), match.group(2).strip()
    if not title:
        return None
    return severity, title


def strip_finding_header(body: str) -> str:
    """Body text after a valid finding header, or ``body`` unchanged."""
    match = FINDING_TITLE_RE.match(body)
    if match is None:
        return body
    return body[match.end() :].lstrip("\r\n")
