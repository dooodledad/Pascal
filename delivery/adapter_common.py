"""Input checks and content decoding shared by the GitHub and GitLab clients."""

from __future__ import annotations

import base64
import re

# Max bytes of one file's contents fetched for review source context; the
# prompt truncates context lines anyway, this bounds the fetch.
MAX_CONTENT_BYTES = 65536
SHA_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")


def validate_number(number: int) -> None:
    if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
        raise ValueError("PR number must be a positive integer")


def validate_ref(ref: str, what: str = "contents") -> None:
    if not isinstance(ref, str) or not SHA_RE.fullmatch(ref):
        raise ValueError(f"{what} ref must be a 40- or 64-character hex SHA")


def validate_content_path(path: str) -> None:
    if (
        not isinstance(path, str)
        or not path
        or path.startswith("/")
        or any(part in (".", "..") for part in path.split("/"))
    ):
        raise ValueError("contents path must be repository-relative")


def decode_file_content(result: dict) -> str | None:
    """Text of a ``{size, encoding, content}`` record, or None when unusable."""
    size = result.get("size")
    if (
        isinstance(size, int)
        and not isinstance(size, bool)
        and size > MAX_CONTENT_BYTES
    ):
        return None
    if result.get("encoding") != "base64":
        return None
    content = result.get("content")
    if not isinstance(content, str):
        return None
    try:
        # validate=True (#587): the default silently discards non-alphabet
        # bytes, turning garbage like "####" into a phantom empty file.
        # Both APIs wrap base64 in newlines, so strip whitespace first.
        raw = base64.b64decode("".join(content.split()), validate=True)
    except (ValueError, TypeError):
        return None
    if len(raw) > MAX_CONTENT_BYTES or b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def plain_names(entries: list, kind: str) -> list[str]:
    """Names of the ``kind`` entries, dropping anything that is not a bare name."""
    return [
        entry["name"]
        for entry in entries
        if isinstance(entry, dict)
        and entry.get("type") == kind
        and isinstance(entry.get("name"), str)
        and entry["name"]
        and "/" not in entry["name"]
        and entry["name"] not in (".", "..")
    ]
