"""Validate model findings against changed lines before GitHub review creation."""

from __future__ import annotations

from engine.gate import (
    changed_right_lines as changed_right_lines,
    filter_added_line_comments,
)
from engine.schema import Comment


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
        title_line = f"**[{comment.severity}/{comment.category}] {comment.title}**"
        body_text = comment.body.strip() if isinstance(comment.body, str) else ""
        body = f"{title_line}\n\n{body_text}" if body_text else title_line
        # Enforce the suggestion contract at the emitter too (#609):
        # to_comment guards its own producer, but any Comment reaching
        # here (direct construction, stored-result rehydration) with a
        # fence-bearing or runaway suggestion would break out of the
        # GitHub suggestion block and post the remainder as raw
        # comment text. Drop such suggestions entirely.
        suggestion = comment.suggestion
        if suggestion and (len(suggestion) > 500 or "```" in suggestion):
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
