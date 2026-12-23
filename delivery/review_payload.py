"""Validate model findings against changed lines before GitHub review creation."""

from __future__ import annotations

import re

from engine.gate import (
    changed_right_lines as changed_right_lines,
    filter_added_line_comments,
)
from engine.schema import SEVERITIES, Comment


def build_inline_comments(
    comments: list[Comment],
    files: list[dict],
) -> tuple[list[dict], list[dict[str, str]]]:
    """Keep only findings anchored to actual added lines in changed files."""
    anchored, rejected = filter_added_line_comments(comments, files)
    valid = []
    for comment in anchored:
        # Keep the bold title on its own first line (the worker's
        # _parsed_title depends on it for finding identity, #581);
        # body text below it is verbatim. Trim surrounding whitespace
        # so an empty model body does not leave a trailing blank
        # paragraph in the posted comment (#635).
        # A ] in the category would terminate the [severity/category]
        # header early for every reader (finding_clusters, metrics,
        # the worker's title parser), splitting one finding class into
        # a polluted title (#991). The reader cannot tell a ] in the
        # category from a ] in the title, so strip it at the emitter;
        # a non-string category degrades to the same fallback the
        # producer uses rather than stringifying junk into the header.
        category = comment.category
        # #1358: any whitespace character — including every Python
        # splitlines separator (\r, \x0b, \x85, U+2028/U+2029) — would
        # split the header line and break _parsed_title finding
        # identity; degrade to the default like a non-string instead.
        if not isinstance(category, str) or any(ch.isspace() for ch in category):
            category = "correctness"
        # Sanitise markdown-active characters at the emitter (#2053,
        # #991): a `]` terminates the header early, and `*`, `_`,
        # backtick, or `[` forge/break the bold title line every
        # reader parses (posted `**[minor/**x] t**` bolds only the
        # prefix and skews finding identity/metrics). Keep only
        # header-safe characters; an empty result falls back to the
        # producer's default so the canonical pattern still matches.
        # #2232: `\w` includes `_` in Python, so strip underscores
        # explicitly as well; otherwise `a_b` kept the markdown-active
        # underscore the comment above promises to remove.
        category = re.sub(r"[^\w. /-]", "", category).replace("_", "")
        category = category.strip() or "correctness"
        # Sanitise severity/title at the emitter too (#1281): a forged
        # severity with newlines/`**`/brackets could terminate the header
        # early or forge a second one, and a title with a newline/`**`
        # broke the bold title line every reader parses. Validate severity
        # against the canonical set (fallback minor like to_comment), and
        # collapse line breaks and `**` out of the title; a non-string
        # title degrades to empty instead of stringifying junk. Backticks
        # and brackets stay: titles quote code, and parse_finding_header
        # ends the title at the closing `**`, not at a bracket.
        severity = comment.severity
        if not isinstance(severity, str):
            severity = "minor"
        severity = re.sub(r"[^\w. /-]", "", severity).replace("_", "").strip().lower()
        if severity not in SEVERITIES:
            severity = "minor"
        title = comment.title
        if not isinstance(title, str):
            title = ""
        else:
            title = re.sub(r"[\r\n]+", " ", title).replace("**", "").strip()
        title_line = f"**[{severity}/{category}] {title}**"
        body_text = comment.body.strip() if isinstance(comment.body, str) else ""
        body = f"{title_line}\n\n{body_text}" if body_text else title_line
        # Enforce the suggestion contract at the emitter too (#609):
        # to_comment guards its own producer, but any Comment reaching
        # here (direct construction, stored-result rehydration) with a
        # fence-bearing suggestion would break out of the GitHub
        # suggestion block and post the remainder as raw comment text.
        # Drop such suggestions entirely. Length is not capped
        # (#1633/#1972): the producer keeps long suggestions and the
        # emitter must not silently discard them.
        suggestion = comment.suggestion
        if not isinstance(suggestion, str):
            suggestion = ""
        elif suggestion and "```" in suggestion:
            suggestion = ""
        # A whitespace-only suggestion is not a fix: emitting it as an
        # applyable block would blank/space the line on apply (#1522).
        # Do not strip non-blank suggestions — indentation is meaningful.
        if suggestion and not suggestion.strip():
            suggestion = ""
        if suggestion:
            body += f"\n\n```suggestion\n{suggestion}\n```"
        valid.append(
            {
                "path": comment.path,
                "line": comment.line,
                "side": "RIGHT",
                "body": body,
            }
        )
    return valid, rejected
