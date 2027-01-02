"""Read-only fetch of a public GitHub pull request.

Anonymous on purpose: no token is ever attached, so a private PR cannot
be reached and its diff cannot end up at a model provider by accident.
"""

from __future__ import annotations

import http.client
import json
import re
import urllib.error
import urllib.request

from engine.providers import open_no_redirect, read_bounded

MAX_DIFF_BYTES = 16 * 1024 * 1024
_TIMEOUT_S = 30.0

_PR_URL = re.compile(
    r"https://github\.com/([A-Za-z0-9-]{1,100})/([A-Za-z0-9._-]{1,100})"
    r"/pull/([1-9][0-9]{0,9})(?:[/?#][^\s]*)?"
)


def parse_pr_url(url: str) -> tuple[str, str, int]:
    """(owner, repo, number) from a github.com pull request URL."""
    match = _PR_URL.fullmatch(url)
    if match is None or match[2] in (".", ".."):
        raise ValueError(
            "expected a URL like https://github.com/OWNER/REPO/pull/NUMBER"
        )
    return match[1], match[2], int(match[3])


def _http_error_text(code: int) -> str:
    if code in (301, 302, 307, 308):
        return "this repository has moved; use its current URL"
    if code == 404:
        return "PR not found (private PRs are not supported)"
    if code == 406:
        return "this PR is too large for GitHub to serve as a diff"
    if code in (403, 429):
        return "GitHub's anonymous rate limit was reached; try again later"
    return f"GitHub answered HTTP {code}"


def _get(path: str, accept: str) -> bytes:
    request = urllib.request.Request(
        f"https://api.github.com{path}",
        headers={"Accept": accept, "User-Agent": "pascal-review"},
    )
    try:
        with open_no_redirect(request, timeout=_TIMEOUT_S) as response:
            return read_bounded(response, cap=MAX_DIFF_BYTES, timeout_s=_TIMEOUT_S)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(_http_error_text(exc.code)) from exc
    except (OSError, http.client.HTTPException) as exc:
        raise RuntimeError(f"could not reach GitHub: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError("this PR is too large to review") from exc


def fetch_public_pr(owner: str, repo: str, number: int) -> dict:
    """{"title", "body", "diff"} of a public PR; RuntimeError on failure."""
    path = f"/repos/{owner}/{repo}/pulls/{number}"
    try:
        meta = json.loads(_get(path, "application/vnd.github+json"))
    except ValueError as exc:
        raise RuntimeError("unexpected response from GitHub") from exc
    if not isinstance(meta, dict) or not isinstance(meta.get("title"), str):
        raise RuntimeError("unexpected response from GitHub")
    body = meta.get("body")
    diff = _get(path, "application/vnd.github.diff")
    return {
        "title": meta["title"],
        "body": body if isinstance(body, str) else "",
        "diff": diff.decode("utf-8", "replace"),
    }
