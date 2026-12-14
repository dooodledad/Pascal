"""GitHub App JWT and short-lived installation-token handling."""

from __future__ import annotations

import base64
import json
import re
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlencode

import jwt

from engine.gate import path_skipped

GITHUB_API = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"
_TOKEN_SKEW_S = 60.0
_MAX_TOKEN_LOCKS = 256
_JWT_TTL_S = 540
# Max bytes of one file's contents fetched for review source context; the
# prompt truncates context lines anyway, this bounds the GitHub fetch.
MAX_CONTENT_BYTES = 65536
# Hard cap on one API response body (#144). Sizes are driven by
# PR/MR-controlled data — list_pull_files paginates 100 files/page
# (each with a patch), notes/discussions carry history, file contents
# carry the base64 payload (capped at MAX_CONTENT_BYTES decoded,
# ~4/3x on the wire). One large page must not balloon worker memory:
# 16 MiB covers a full 100-file page of generous patches and a
# contents response for the largest accepted file with headroom,
# while refusing anything beyond that as a malformed/hostile
# response. The token fetch uses the same cap (its body is a few
# hundred bytes; the cap is a transport bound, not a size estimate).
MAX_RESPONSE_BYTES = 16 * 1024 * 1024


def _read_bounded(response, *, cap: int = MAX_RESPONSE_BYTES,
                  timeout_s: float | None = None) -> bytes:
    """Read at most `cap`+1 bytes; raise ValueError on overflow (#144).

    `response.read(n)` on a real HTTPResponse returns up to n bytes
    per call and may return fewer without EOF, so loop in chunks
    rather than trusting a single read(cap) to return the whole
    body (a single read(cap+1) would work for urllib but the loop
    also bounds the *retained* bytes for chunked streams). Overflow
    degrades through the callers' existing ValueError handling —
    the worker treats transport/shape errors as best-effort where
    the endpoint is context, and fails the review cleanly where
    TimeoutError past `timeout_s` seconds of total read time
    (#547 twin): the socket timeout is per-recv inactivity only,
    so a slow-drip body would otherwise hold the call forever.
    """
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = response.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > cap:
            raise ValueError(f"API response exceeds {cap} byte cap")
        chunks.append(chunk)
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(
                f"API response exceeded {timeout_s}s total read deadline"
            )
    return b"".join(chunks)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Never forward an app JWT or installation token through a redirect."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class GitHubApp:
    """Mint RS256 app JWTs and cache scoped installation tokens in memory."""

    def __init__(
        self,
        *,
        app_id: str,
        private_key_path: str | Path,
        timeout_s: float = 10.0,
    ):
        if (
            not isinstance(app_id, str)
            or not re.fullmatch(r"[0-9]+", app_id)
            or int(app_id) <= 0
        ):
            raise ValueError("GitHub App ID must be a positive decimal string")
        if not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        # expanduser (#583): the README suggests saving the key under
        # ~/.config/... — a leading ~/ must resolve, not crash startup.
        key = Path(private_key_path).expanduser().read_bytes()
        if not key:
            raise ValueError("GitHub App private key file is empty")
        self.app_id = app_id
        self._private_key = key
        self._timeout_s = float(timeout_s)
        self._opener = urllib.request.build_opener(_NoRedirectHandler())
        self._tokens: dict[int, tuple[str, float]] = {}
        self._lock = threading.Lock()
        # Per-installation fetch locks (#59): refreshing one
        # installation's token must never stall another's API calls
        # behind a slow network fetch held under the global lock.
        # Bounded like every other cache (#111): on overflow both
        # registries clear — a dropped lock held by a concurrent
        # caller is only referenced locally by that caller, and the
        # double-checked token cache re-validates after acquisition,
        # so the worst case is one duplicate fetch.
        self._token_locks: dict[int, threading.Lock] = {}

    def _make_jwt(self) -> str:
        now = int(time.time())
        return jwt.encode(
            {"iat": now - 60, "exp": now + _JWT_TTL_S, "iss": self.app_id},
            self._private_key,
            algorithm="RS256",
        )

    def installation_token(self, installation_id: int) -> str:
        if (
            isinstance(installation_id, bool)
            or not isinstance(installation_id, int)
            or installation_id <= 0
        ):
            raise ValueError("installation_id must be a positive integer")
        now = time.time()
        with self._lock:
            cached = self._tokens.get(installation_id)
            if cached and cached[1] > now + _TOKEN_SKEW_S:
                return cached[0]
            install_lock = self._token_locks.get(installation_id)
            if install_lock is None:
                if len(self._token_locks) >= _MAX_TOKEN_LOCKS:
                    self._token_locks.clear()
                    self._tokens.clear()
                install_lock = threading.Lock()
                self._token_locks[installation_id] = install_lock
        # Fetch under only this installation's lock: same-installation
        # callers dedup onto one fetch, other installations proceed.
        with install_lock:
            with self._lock:
                cached = self._tokens.get(installation_id)
                if cached and cached[1] > now + _TOKEN_SKEW_S:
                    return cached[0]
            request = urllib.request.Request(
                f"{GITHUB_API}/app/installations/{installation_id}/access_tokens",
                data=json.dumps(
                    {
                        "permissions": {
                            "contents": "read",
                            "pull_requests": "write",
                        }
                    }
                ).encode("utf-8"),
                method="POST",
                headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {self._make_jwt()}",
                    "Content-Type": "application/json",
                    "X-GitHub-Api-Version": GITHUB_API_VERSION,
                },
            )
            with self._opener.open(request, timeout=self._timeout_s) as response:
                payload = json.loads(_read_bounded(response, timeout_s=self._timeout_s))
            token = payload.get("token") if isinstance(payload, dict) else None
            expires = payload.get("expires_at") if isinstance(payload, dict) else None
            if not isinstance(token, str) or not token:
                raise ValueError("GitHub returned no installation token")
            if not isinstance(expires, str):
                raise ValueError("GitHub returned no installation-token expiry")
            try:
                expiry_dt = datetime.fromisoformat(expires.replace("Z", "+00:00"))
                if expiry_dt.tzinfo is None:
                    raise ValueError("expiry has no timezone")
                expiry = expiry_dt.timestamp()
            except (ValueError, OverflowError) as exc:
                raise ValueError("GitHub returned an invalid token expiry") from exc
            if expiry <= now + _TOKEN_SKEW_S:
                raise ValueError("GitHub returned a token that is already expiring")
            with self._lock:
                self._tokens[installation_id] = (token, expiry)
            return token

    @staticmethod
    def _repo_path(repo: str) -> str:
        parts = repo.split("/") if isinstance(repo, str) else []
        if (
            len(parts) != 2
            or any(p in (".", "..") or not p for p in parts)
            or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", p) for p in parts)
        ):
            raise ValueError("repo must be an owner/name pair")
        return "/repos/" + "/".join(quote(part, safe="") for part in parts)

    @staticmethod
    def _validate_pr_number(number: int) -> None:
        if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
            raise ValueError("PR number must be a positive integer")

    def _api_json(
        self,
        method: str,
        path: str,
        installation_id: int,
        payload: dict | None = None,
        accept: str = "application/vnd.github+json",
    ):
        token = self.installation_token(installation_id)
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            f"{GITHUB_API}{path}",
            data=body,
            method=method,
            headers={
                "Accept": accept,
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": GITHUB_API_VERSION,
                **({"Content-Type": "application/json"} if body is not None else {}),
            },
        )
        with self._opener.open(request, timeout=self._timeout_s) as response:
            raw = _read_bounded(response, timeout_s=self._timeout_s)
        if not raw:
            return None
        return json.loads(raw)

    def get_pull_request(self, repo: str, number: int, installation_id: int) -> dict:
        """Fetch current PR metadata, including the current head SHA."""
        self._validate_pr_number(number)
        result = self._api_json(
            "GET", f"{self._repo_path(repo)}/pulls/{number}", installation_id
        )
        if not isinstance(result, dict):
            raise ValueError("GitHub returned an invalid pull-request record")
        return result

    def list_pull_files(
        self, repo: str, number: int, installation_id: int,
        skip_globs: tuple[str, ...] = (),
    ) -> list[dict]:
        """Fetch every changed file, failing rather than silently truncating."""
        self._validate_pr_number(number)
        base = f"{self._repo_path(repo)}/pulls/{number}/files"
        files = []
        for page in range(1, 31):
            query = urlencode({"per_page": 100, "page": page})
            result = self._api_json("GET", f"{base}?{query}", installation_id)
            if not isinstance(result, list) or any(
                not isinstance(f, dict) for f in result
            ):
                raise ValueError("GitHub returned invalid pull-request files")
            # #968: GitHub omits patch (None/missing) not only for
            # binary files but past its per-response diff-size limit,
            # while leaving accurate additions/deletions. Passing it
            # through raw makes the prompt silently skip the file and
            # the review can false-clean APPROVE despite a real change.
            # Fail closed when a counted change has no patch; legit
            # patchless entries (binary/rename/mode-only) have zero
            # counts and pass, with patch normalized to "".
            # Files the repo's skip_globs exclude are never reviewed, so
            # their withheld patch cannot make the diff incomplete (#186).
            for f in result:
                patch = f.get("patch")
                if isinstance(patch, str):
                    continue
                def _count(key, _f=f):
                    v = _f.get(key)
                    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0
                if _count("additions") + _count("deletions") > 0 and not path_skipped(
                    f, skip_globs
                ):
                    raise ValueError(
                        "GitHub omitted patch for a changed text file "
                        f"({f.get('filename')!r}): additions/deletions > 0 "
                        "with no patch — refusing to review an incomplete diff"
                    )
                f["patch"] = ""
            files.extend(result)
            if len(result) < 100:
                return files
        raise ValueError("pull request exceeds the supported 3000-file page bound")

    def compare_pull_files(
        self, repo: str, number: int, installation_id: int,
        prev_head_sha: str, head_sha: str,
    ) -> list[dict]:
        """Changed files between two pinned heads (incremental diff, #634).

        Uses the compare endpoint; both SHAs are validated hex refs so
        a stored or crafted value cannot wander the URL path.
        """
        self._validate_pr_number(number)
        for sha in (prev_head_sha, head_sha):
            if not isinstance(sha, str) or not re.fullmatch(
                r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", sha
            ):
                raise ValueError("compare ref must be a 40- or 64-character hex SHA")
        result = self._api_json(
            "GET",
            f"{self._repo_path(repo)}/compare/{prev_head_sha}...{head_sha}",
            installation_id,
        )
        if not isinstance(result, dict) or not isinstance(result.get("files"), list):
            raise ValueError("GitHub returned an invalid compare record")
        files = []
        for f in result["files"]:
            if not isinstance(f, dict):
                raise ValueError("GitHub returned an invalid compare record")
            patch = f.get("patch")
            if not isinstance(patch, str):
                # #1331 (the #968 twin — list_pull_files failed closed,
                # compare didn't): GitHub omits patch not only for
                # binary/rename entries but past its per-response
                # diff-size limit on real text changes, and mapping
                # those to "" makes the prompt skip the file (a
                # false-clean follow-up scope that can annotate
                # findings as addressed). Refuse when the counted
                # additions/deletions say a real change has no patch;
                # legitimately patchless zero-count entries map to "".
                def _count(key, _f=f):
                    v = _f.get(key)
                    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0
                if _count("additions") + _count("deletions") > 0:
                    raise ValueError(
                        "GitHub omitted patch for a changed text file "
                        f"({f.get('filename')!r}): additions/deletions > 0 "
                        "with no patch — refusing to review an incomplete compare"
                    )
            files.append({
                "filename": f.get("filename") if isinstance(f.get("filename"), str) else "",
                "patch": patch if isinstance(patch, str) else "",
            })
        return files

    def get_file_contents(
        self, repo: str, path: str, ref: str, installation_id: int
    ) -> str | None:
        """Fetch one file's text at a pinned ref for review source context.

        Returns None when the content is unusable for the prompt (not a
        plain file, binary, oversized, or undecodable). Transport errors
        propagate; the caller treats context as best-effort.
        """
        if (
            not isinstance(path, str)
            or not path
            or path.startswith("/")
            or any(part in (".", "..") for part in path.split("/"))
        ):
            raise ValueError("contents path must be repository-relative")
        if not isinstance(ref, str) or not re.fullmatch(
            r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", ref
        ):
            raise ValueError("contents ref must be a 40- or 64-character hex SHA")
        result = self._api_json(
            "GET",
            f"{self._repo_path(repo)}/contents/{quote(path, safe='')}"
            + "?" + urlencode({"ref": ref}),
            installation_id,
        )
        if not isinstance(result, dict) or result.get("type") != "file":
            return None
        size = result.get("size")
        if isinstance(size, int) and not isinstance(size, bool) and size > MAX_CONTENT_BYTES:
            return None
        if result.get("encoding") != "base64":
            return None
        content = result.get("content")
        if not isinstance(content, str):
            return None
        try:
            # validate=True (#587): the default silently discards
            # non-alphabet bytes, turning garbage like "####" into a
            # phantom empty file. GitHub wraps base64 in newlines, so
            # strip whitespace first; violations raise -> None.
            raw = base64.b64decode("".join(content.split()), validate=True)
        except (ValueError, TypeError):
            return None
        if len(raw) > MAX_CONTENT_BYTES or b"\x00" in raw:
            return None
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return None

    def list_directory(
        self, repo: str, path: str, ref: str, installation_id: int
    ) -> list[str]:
        """List file names directly under a directory at a pinned ref.

        Returns [] for a non-directory response; transport errors (e.g. a
        missing directory's 404) propagate so the caller can treat the
        listing as best-effort. Entry names are validated to be plain
        file names — never paths — since callers join them under ``path``.
        """
        if (
            not isinstance(path, str)
            or not path
            or path.startswith("/")
            or any(part in (".", "..") for part in path.split("/"))
        ):
            raise ValueError("contents path must be repository-relative")
        if not isinstance(ref, str) or not re.fullmatch(
            r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", ref
        ):
            raise ValueError("contents ref must be a 40- or 64-character hex SHA")
        result = self._api_json(
            "GET",
            f"{self._repo_path(repo)}/contents/{quote(path, safe='')}"
            + "?" + urlencode({"ref": ref}),
            installation_id,
        )
        if not isinstance(result, list):
            return []
        return [
            entry["name"]
            for entry in result
            if isinstance(entry, dict)
            and entry.get("type") == "file"
            and isinstance(entry.get("name"), str)
            and entry["name"]
            and "/" not in entry["name"]
            and entry["name"] not in (".", "..")
        ]
    def get_issue(self, repo: str, number: int, installation_id: int) -> dict:
        """Fetch one issue (for linked-issue context, issue #19).

        Transport errors (e.g. 404 for a missing issue) propagate; the
        caller treats linked context as best-effort.
        """
        self._validate_pr_number(number)
        result = self._api_json(
            "GET", f"{self._repo_path(repo)}/issues/{number}", installation_id
        )
        if not isinstance(result, dict):
            raise ValueError("GitHub returned an invalid issue record")
        return result

    def search_code(
        self, repo: str, query: str, installation_id: int
    ) -> list[dict]:
        """Search code in a repo (GitHub code search API) for #30 context.

        Returns [{path, snippet}] from text_matches fragments, capped
        by the caller. Transport/shape errors propagate ValueError for
        malformed payloads; HTTP errors propagate for the caller to
        treat as best-effort.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search query is required")
        search_query = f"{query.strip()} repo:{repo}"
        # text_matches fragments are only returned with this media type.
        result = self._api_json(
            "GET",
            "/search/code?" + urlencode({"q": search_query, "per_page": 10}),
            installation_id,
            accept="application/vnd.github.text-match+json",
        )
        if not isinstance(result, dict):
            raise ValueError("GitHub returned an invalid code-search record")
        items = result.get("items")
        if not isinstance(items, list):
            return []
        hits = []
        for item in items:
            if not isinstance(item, dict):
                continue
            path = item.get("path")
            snippet = ""
            matches = item.get("text_matches")
            if isinstance(matches, list) and matches and isinstance(matches[0], dict):
                fragment = matches[0].get("fragment")
                snippet = fragment if isinstance(fragment, str) else ""
            hits.append({
                "path": path if isinstance(path, str) else "",
                "snippet": snippet[:500],
            })
        return hits

    def list_reviews(self, repo: str, number: int, installation_id: int) -> list[dict]:
        """List all reviews for idempotent recovery after an uncertain POST."""
        self._validate_pr_number(number)
        base = f"{self._repo_path(repo)}/pulls/{number}/reviews"
        reviews = []
        for page in range(1, 31):
            query = urlencode({"per_page": 100, "page": page})
            result = self._api_json("GET", f"{base}?{query}", installation_id)
            if not isinstance(result, list) or any(
                not isinstance(r, dict) for r in result
            ):
                raise ValueError("GitHub returned invalid pull-request reviews")
            # Normalize body to str (#700, mirroring the GitLab
            # adapter): the worker's marker scan requires the
            # {id, body:str} platform contract on every record.
            reviews.extend(
                {
                    **r,
                    "body": r.get("body") if isinstance(r.get("body"), str) else "",
                }
                for r in result
            )
            if len(result) < 100:
                return reviews
        raise ValueError("pull request exceeds the supported 3000-review page bound")

    def create_review(
        self,
        repo: str,
        number: int,
        installation_id: int,
        *,
        commit_id: str,
        body: str,
        comments: list[dict],
        event: str = "COMMENT",
    ) -> int:
        """Submit one review; COMMENT carries inline findings, APPROVE is the clean-PR LGTM."""
        self._validate_pr_number(number)
        if not isinstance(commit_id, str) or not re.fullmatch(
            r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", commit_id
        ):
            raise ValueError("commit_id must be a 40- or 64-character hex SHA")
        if not isinstance(body, str) or not body.strip():
            raise ValueError("review body is required for the idempotency marker")
        if event not in ("COMMENT", "APPROVE"):
            raise ValueError("review event must be COMMENT or APPROVE")
        if not isinstance(comments, list):
            raise ValueError("comments must be a list")
        if not comments and event != "APPROVE":
            raise ValueError("a COMMENT review requires at least one inline comment")
        for comment in comments:
            # A non-dict entry is the one malformed shape every other
            # field refuses with the named ValueError below — without
            # this guard the .get() escapes as a raw AttributeError
            # (#1332). Refuse before any access, so nothing is posted.
            if not isinstance(comment, dict):
                raise ValueError("inline comment must be an object")
            path = comment.get("path")
            line = comment.get("line")
            if (
                not isinstance(path, str)
                or not path
                or path.startswith("/")
                or any(part in (".", "..") for part in path.split("/"))
            ):
                raise ValueError(
                    "inline comment path must be a repository-relative path"
                )
            if isinstance(line, bool) or not isinstance(line, int) or line <= 0:
                raise ValueError("inline comment line must be a positive integer")
            if comment.get("side") != "RIGHT" or not isinstance(
                comment.get("body"), str
            ):
                raise ValueError("inline comment requires a RIGHT side and body")
        result = self._api_json(
            "POST",
            f"{self._repo_path(repo)}/pulls/{number}/reviews",
            installation_id,
            {
                "commit_id": commit_id,
                "body": body,
                "event": event,
                "comments": comments,
            },
        )
        if not isinstance(result, dict):
            raise ValueError("GitHub returned an invalid review record")
        review_id = result.get("id")
        if (
            isinstance(review_id, bool)
            or not isinstance(review_id, int)
            or review_id <= 0
        ):
            raise ValueError("GitHub review response has no valid id")
        return review_id

    def create_status(
        self,
        repo: str,
        sha: str,
        installation_id: int,
        state: str,
        description: str,
        *,
        context: str = "pascal/review",
        target_url: str | None = None,
    ) -> None:
        """Post a commit status (issue #15) so review progress is visible
        on the PR itself while queued/running/blocked — a blocked job
        must not fail silently.

        ``state`` is the job state (pending/success/failure/error), not a
        verdict on the code: success means the review job completed.
        Descriptions are truncated to GitHub's 140-char limit.
        """
        if not isinstance(sha, str) or not re.fullmatch(
            r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", sha
        ):
            raise ValueError("status sha must be a 40- or 64-character hex SHA")
        if state not in ("pending", "success", "error", "failure"):
            raise ValueError("status state must be pending, success, error, or failure")
        if not isinstance(context, str) or not context:
            raise ValueError("status context is required")
        if not isinstance(description, str):
            raise ValueError("status description must be a string")
        if target_url is not None and not isinstance(target_url, str):
            raise ValueError("status target_url must be a string or None")
        payload: dict = {
            "state": state,
            "context": context,
            "description": description[:140],
        }
        if target_url:
            payload["target_url"] = target_url
        self._api_json(
            "POST",
            f"{self._repo_path(repo)}/statuses/{sha}",
            installation_id,
            payload,
        )
    def create_issue_comment(
        self, repo: str, number: int, installation_id: int, body: str
    ) -> int:
        """Post a conversation comment on a PR (e.g. `@pascal explain` replies)."""
        self._validate_pr_number(number)
        if not isinstance(body, str) or not body.strip():
            raise ValueError("comment body is required")
        result = self._api_json(
            "POST",
            f"{self._repo_path(repo)}/issues/{number}/comments",
            installation_id,
            {"body": body},
        )
        if not isinstance(result, dict):
            raise ValueError("GitHub returned an invalid comment record")
        comment_id = result.get("id")
        if (
            isinstance(comment_id, bool)
            or not isinstance(comment_id, int)
            or comment_id <= 0
        ):
            raise ValueError("GitHub comment response has no valid id")
        return comment_id

    def list_review_comments(
        self, repo: str, number: int, installation_id: int
    ) -> list[dict]:
        """List review (inline) comments, incl. reaction summaries.

        Used to poll 👍/👎 counts on Pascal's posted findings into the
        feedback store (GitHub sends no reaction webhooks).
        """
        self._validate_pr_number(number)
        base = f"{self._repo_path(repo)}/pulls/{number}/comments"
        comments = []
        for page in range(1, 31):
            query = urlencode({"per_page": 100, "page": page})
            result = self._api_json("GET", f"{base}?{query}", installation_id)
            if not isinstance(result, list) or any(
                not isinstance(c, dict) for c in result
            ):
                raise ValueError("GitHub returned invalid review comments")
            # Normalize body to str (#805, the #700 list_reviews
            # twin): the reaction-feedback poll keys on
            # (path, line, body), so a raw non-string body (a list
            # is unhashable) would crash it outside its guard.
            comments.extend(
                {
                    **c,
                    "body": c.get("body")
                    if isinstance(c.get("body"), str)
                    else "",
                }
                for c in result
            )
            if len(result) < 100:
                return comments
        raise ValueError("pull request exceeds the supported 3000-comment page bound")
