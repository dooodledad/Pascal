"""GitLab delivery adapter (issue #23).

Implements the normalized `DeliveryClient` protocol over the GitLab
REST API: merge requests map to pull requests, MR diffs to changed
files, discussions to inline review comments, and the summary note
carries the idempotency marker exactly like a GitHub review body.

Auth is a single API token (`PRIVATE-TOKEN` header) for the whole
instance — GitLab has no installation/JWT dance, so the
`installation_id` parameter (the queue's tenancy key, populated from
the webhook's project id) is accepted and ignored here.

Known v1 limits (follow-ons, not silent gaps):
- `@pascal review/explain` comment commands are GitHub-webhook only
  for now; GitLab MR intake covers the lifecycle events.
- Reaction summaries aren't in discussion payloads (separate award
  endpoint), so feedback polling records nothing on GitLab yet.
- `create_review` posts the marker summary note first, then
  discussions and the optional approval; a per-discussion or
  approve failure raises out of `create_review` after the marker
  note is posted (#412), so the worker never records a partial
  post as complete. Recovery finds the marker note via notes.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import re
import sqlite3
import urllib.error
import urllib.request
import ipaddress
from collections.abc import Callable
from datetime import datetime, timezone
from urllib.parse import quote, urlencode, urlsplit

from engine.gate import path_skipped
from engine.prompt import PROMPT_VERSION
from engine.providers import _NoRedirectHandler
from engine.safe_repr import log_safe

from .github import MAX_CONTENT_BYTES, _is_lfs_pointer, _read_bounded
from .platform import PageBoundExceeded
from .store import RESERVED_DELIVERY_PREFIXES, DeliveryConflict
from .webhook import (
    MAX_BODY_BYTES,
    allowed_installations,
    clean_header_value,
    installation_authorized,
)

logger = logging.getLogger(__name__)

_MAX_PAGES = 30
_SHA_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")
_PROJECT_PART_RE = re.compile(r"[A-Za-z0-9_.-]+")


def _first_str(*values: object) -> str:
    """First non-empty str among `values`, else "" (#310)."""
    for value in values:
        if isinstance(value, str) and value:
            return value
    return ""


def _is_loopback_host(hostname: str | None) -> bool:
    """Whether ``hostname`` is loopback for the plaintext-http guard (#1501).

    Accepts the ``localhost`` name (with optional trailing dot), any
    address in 127.0.0.0/8 and ``::1``, and IPv4-mapped IPv6 loopback such
    as ``[::ffff:127.0.0.1]`` — the literal triple was too narrow and
    rejected legitimate local-dev URLs.
    """
    if not isinstance(hostname, str) or not hostname:
        return False
    name = hostname.rstrip(".").lower()
    if name == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(name)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


class GitLabClient:
    """GitLab REST client satisfying the DeliveryClient protocol."""

    def __init__(
        self,
        token: str,
        *,
        base_url: str = "https://gitlab.com/api/v4",
        timeout_s: float = 10.0,
    ):
        if not isinstance(token, str) or not token.strip():
            raise ValueError("GitLab token is required")
        # #2233: validation stripped surrounding whitespace but the raw
        # token was stored, sending `PRIVATE-TOKEN: <tok>\n` in the
        # request headers (InvalidHeader / 401). Store the trimmed form.
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            # #252: GitLabClient stored float(timeout_s) unchecked —
            # NaN/inf/negative/zero and None/str (raw TypeError) all
            # escaped the constructor; mirror GitHubApp's guard.
            raise ValueError("timeout_s must be a finite positive number")
        trimmed = token.strip()
        # #1360: interior whitespace/control chars, non-latin-1 chars
        # (e.g. lone surrogates) and NULs poison every request with a
        # deferred ValueError/UnicodeEncodeError. Fail at construction.
        if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in trimmed):
            raise ValueError("GitLab token contains invalid characters")
        try:
            trimmed.encode("latin-1")
        except UnicodeEncodeError as exc:
            raise ValueError("GitLab token contains invalid characters") from exc
        self._token = trimmed
        # #309: validate the base URL at construction like the worker's
        # env check (#1595) — an empty/scheme-less/whitespace value used
        # to construct fine and then fail every call with a transport
        # "unknown url type", poisoning every job after a healthy boot.
        if not isinstance(base_url, str) or any(c.isspace() for c in base_url):
            raise ValueError("GitLab base_url must be an http(s) URL with a host")
        try:
            parts = urlsplit(base_url)
            parts.port  # noqa: B018 — property raises on a malformed port
        except ValueError as exc:
            raise ValueError(
                "GitLab base_url must be an http(s) URL with a valid host and port"
            ) from exc
        if (
            parts.scheme not in ("http", "https")
            or not parts.netloc
            or not parts.hostname
        ):
            raise ValueError("GitLab base_url must be an http(s) URL with a host")
        # #1360: a query or fragment would swallow every appended API path.
        if parts.query or parts.fragment:
            raise ValueError(
                "GitLab base_url must be an http(s) URL without query or fragment"
            )
        self._base = base_url.rstrip("/")
        # #1501: never send the instance-wide PRIVATE-TOKEN in plaintext to
        # a non-loopback http host. Loopback http stays for local dev.
        parts = urlsplit(self._base)
        if parts.scheme.lower() == "http" and not _is_loopback_host(parts.hostname):
            raise ValueError(
                "GitLab base_url refuses plaintext http on a non-loopback host; "
                "use https (or http on localhost/loopback for local dev)"
            )
        self._timeout_s = float(timeout_s)
        self._opener = urllib.request.build_opener(_NoRedirectHandler())
        self._username: str | None = None

    # ── HTTP plumbing ──────────────────────────────────────────────────

    def _api_json(self, method: str, path: str, payload: dict | None = None):
        request = urllib.request.Request(
            f"{self._base}{path}",
            data=json.dumps(payload).encode("utf-8") if payload is not None else None,
            method=method,
            headers={
                "Accept": "application/json",
                "PRIVATE-TOKEN": self._token,
                **({"Content-Type": "application/json"} if payload is not None else {}),
            },
        )
        try:
            with self._opener.open(request, timeout=self._timeout_s) as response:
                raw = _read_bounded(response)  # capped transport read (#144)
        except urllib.error.HTTPError as exc:
            exc.close()  # #789
            raise
        if not raw:
            return None
        try:
            return json.loads(raw)
        except (ValueError, RecursionError) as exc:
            # #821: deeply nested JSON raises RecursionError; callers
            # rely on ValueError for malformed API payloads.
            raise ValueError("GitLab returned invalid JSON") from exc

    @staticmethod
    def _project_path(repo: str) -> str:
        parts = repo.split("/") if isinstance(repo, str) else []
        if len(parts) < 2 or any(
            p in (".", "..") or not p or not _PROJECT_PART_RE.fullmatch(p)
            for p in parts
        ):
            raise ValueError("repo must be a group/project path")
        return quote(repo, safe="")

    @staticmethod
    def _validate_number(number: int) -> None:
        if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
            raise ValueError("PR number must be a positive integer")

    def _paged_dicts(self, path: str, params: dict) -> list[dict]:
        results: list[dict] = []

        def fetch(page: int) -> list[dict]:
            query = urlencode({**params, "per_page": 100, "page": page})
            result = self._api_json("GET", f"{path}?{query}")
            if not isinstance(result, list) or any(
                not isinstance(item, dict) for item in result
            ):
                raise ValueError("GitLab returned an invalid list response")
            return result

        for page in range(1, _MAX_PAGES + 1):
            result = fetch(page)
            results.extend(result)
            if len(result) < 100:
                return results
        # Exactly _MAX_PAGES full pages: only an EMPTY probe page
        # confirms "exactly at the bound"; a partial probe page means
        # >3000 records and must raise instead of overshooting (#1806,
        # #2039).
        if fetch(_MAX_PAGES + 1):
            raise PageBoundExceeded("GitLab response exceeds the supported page bound")
        return results

    def _get_mr(self, repo: str, number: int) -> dict:
        self._validate_number(number)
        result = self._api_json(
            "GET",
            f"/projects/{self._project_path(repo)}/merge_requests/{number}",
        )
        if not isinstance(result, dict):
            raise ValueError("GitLab returned an invalid merge request record")
        return result

    def _get_mr_changes(self, repo: str, number: int) -> list:
        """Fetch the MR's file diffs for rename lookups (#214, #2235).

        Uses the paginated ``/diffs`` endpoint (the unpaginated
        ``/changes`` endpoint is deprecated since GitLab 15.7 and its
        single response can exceed the 16 MiB cap on large MRs,
        silently dropping every rename mapping). Missing/non-list
        payloads and lookup failures yield an empty list so positions
        fall back to ``old_path == new_path``.
        """
        self._validate_number(number)
        try:
            return self._paged_dicts(
                f"/projects/{self._project_path(repo)}/merge_requests/{number}/diffs",
                {},
            )
        except Exception:  # noqa: BLE001 — auxiliary lookup: fall back to new_path
            return []

    # ── DeliveryClient protocol ────────────────────────────────────────

    @staticmethod
    def _mr_to_pr(mr: dict) -> dict:
        diff_refs = mr.get("diff_refs") if isinstance(mr.get("diff_refs"), dict) else {}
        labels = mr.get("labels") if isinstance(mr.get("labels"), list) else []
        state = mr.get("state") if isinstance(mr.get("state"), str) else ""
        # #310: keep the protocol field types. A wrong-typed iid (str,
        # bool, float, non-positive) is an invalid record rather than a
        # silently wrong `number`, and non-str shas/ref normalize to ""
        # instead of leaking ints/lists into the worker's strict
        # equality checks (which would false-block the job).
        iid = mr.get("iid")
        if isinstance(iid, bool) or not isinstance(iid, int) or iid <= 0:
            raise ValueError("GitLab returned an invalid merge request record")
        return {
            "number": iid,
            "title": mr.get("title") if isinstance(mr.get("title"), str) else "",
            "body": mr.get("description")
            if isinstance(mr.get("description"), str)
            else "",
            "state": {"opened": "open"}.get(state, state),
            "draft": mr.get("draft") is True or mr.get("work_in_progress") is True,
            "head": {
                "sha": _first_str(diff_refs.get("head_sha"), mr.get("sha")),
            },
            "base": {
                "sha": _first_str(diff_refs.get("base_sha")),
                "ref": _first_str(mr.get("target_branch")),
            },
            "labels": [{"name": label} for label in labels if isinstance(label, str)],
        }

    def get_pull_request(self, repo: str, number: int, installation_id: int) -> dict:
        return self._mr_to_pr(self._get_mr(repo, number))

    def list_open_pull_requests(
        self,
        repo: str,
        installation_id: int,
        *,
        on_page: Callable[[], None] | None = None,
    ) -> list[dict]:
        """Fetch every opened MR (#1772 reconciliation), protocol-shaped.

        Paging is inline rather than via `_paged_dicts` so the query
        rides in the same literal as the path: a bare .../merge_requests
        literal is the MR-creation shape the capability boundary bans
        (#1772 review). ``on_page`` runs before each page fetch so the
        worker can enforce its pass deadline mid-listing (#1782).
        """
        project = self._project_path(repo)
        mrs: list[dict] = []

        def fetch(page: int) -> list[dict]:
            query = urlencode({"state": "opened", "per_page": 100, "page": page})
            result = self._api_json(
                "GET", f"/projects/{project}/merge_requests?{query}"
            )
            if not isinstance(result, list) or any(
                not isinstance(item, dict) for item in result
            ):
                raise ValueError("GitLab returned an invalid list response")
            return result

        for page in range(1, _MAX_PAGES + 1):
            if on_page is not None:
                on_page()
            result = fetch(page)
            mrs.extend(result)
            if len(result) < 100:
                return [self._mr_to_pr(mr) for mr in mrs]
        # Exactly _MAX_PAGES full pages: only an EMPTY probe page confirms
        # "exactly at the bound"; a partial probe page means >3000 records
        # and must raise instead of overshooting (#1806).
        if on_page is not None:
            on_page()
        if fetch(_MAX_PAGES + 1):
            raise PageBoundExceeded("GitLab response exceeds the supported page bound")
        return [self._mr_to_pr(mr) for mr in mrs]

    @staticmethod
    def _diffs_to_files(
        diffs: list[dict],
        skip_globs: tuple[str, ...] = (),
        mark_omitted: bool = True,
    ) -> list[dict]:
        files = []
        for diff in diffs:
            # #967/#1218: too_large/collapsed mean GitLab withheld
            # this file's diff content; mapping it to "" would review
            # an oversized text change as clean. Fail closed (strict
            # True only, mirroring compare_timeout #804); binary files
            # (diff None, flags absent) still map to "". Listing marks
            # the row patch_omitted so the worker blocks at once
            # (raising burned every attempt as transient); compare
            # passes mark_omitted=False and keeps raising, since the
            # worker degrades to full-PR scope on a compare failure.
            # Skipped paths are never reviewed, so their withheld diff
            # must not block the fetch (#186, the GitHub twin).
            withheld = (
                diff.get("too_large") is True or diff.get("collapsed") is True
            ) and not path_skipped(
                {"filename": diff.get("new_path"), "path": diff.get("old_path")},
                skip_globs,
            )
            # #1731 (#1685 _project_file twin): only a non-empty str
            # filename may pass; a truthy non-str would vanish (or,
            # for a list, crash unhashable consumers) downstream.
            new_path = diff.get("new_path")
            old_path = diff.get("old_path")
            filename = (
                new_path
                if isinstance(new_path, str) and new_path
                else old_path
                if isinstance(old_path, str) and old_path
                else ""
            )
            patch = diff.get("diff")
            if isinstance(patch, str):
                # GitLab diffs include ---/+++ file headers; the protocol
                # (and the gate's patch parser) expects GitHub-shaped
                # patches starting at the first hunk header. Combined
                # (diff --cc) headers start with @@@ and never matched
                # "@@ ", dropping the whole change to an empty patch
                # reviewed as clean (#1473); the gate already reads
                # @@@ hunks, so carry them through unchanged.
                # Split on \n only (#1934, matching the GitHub twin
                # #1882): str.splitlines() also breaks on U+2028/U+2029,
                # VT/FF/NEL, FS/GS/RS, which a path may contain — a
                # header carrying one would mint a fake hunk header.
                lines = [
                    line[:-1] if line.endswith("\r") else line
                    for line in patch.split("\n")
                ]
                first_hunk = next(
                    (
                        i
                        for i, line in enumerate(lines)
                        if re.match(r"@{2,} .+ @{2,}(?: |\r?$)", line)
                    ),
                    None,
                )
                patch = "\n".join(lines[first_hunk:]) if first_hunk is not None else ""
            else:
                patch = ""
            record = {"filename": filename, "patch": patch}
            if diff.get("deleted_file") is True:
                # #1227: mirror GitHub's status so a removed file cannot
                # take a repo-context slot the worker would 404 on.
                record["status"] = "removed"
            if withheld:
                if not mark_omitted:
                    raise ValueError(
                        "GitLab diff incomplete for "
                        f"{filename!r} "
                        "(too_large/collapsed): refusing empty patch"
                    )
                record["patch_omitted"] = True
            files.append(record)
        return files

    def list_pull_files(
        self,
        repo: str,
        number: int,
        installation_id: int,
        skip_globs: tuple[str, ...] = (),
    ) -> list[dict]:
        self._validate_number(number)
        diffs = self._paged_dicts(
            f"/projects/{self._project_path(repo)}/merge_requests/{number}/diffs",
            {},
        )
        return self._diffs_to_files(diffs, skip_globs)

    def compare_pull_files(
        self,
        repo: str,
        number: int,
        installation_id: int,
        prev_head_sha: str,
        head_sha: str,
    ) -> list[dict]:
        """Diffs between two pinned refs (incremental diff, #634)."""
        self._validate_number(number)
        for sha in (prev_head_sha, head_sha):
            if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
                raise ValueError("compare ref must be a 40- or 64-character hex SHA")
        result = self._api_json(
            "GET",
            f"/projects/{self._project_path(repo)}/repository/compare?"
            + urlencode({"from": prev_head_sha, "to": head_sha}),
        )
        if not isinstance(result, dict) or not isinstance(result.get("diffs"), list):
            raise ValueError("GitLab returned an invalid compare record")
        # compare_timeout (#804): GitLab flags a timed-out compare
        # whose diffs array "might be incomplete" (files silently
        # cut, individual diffs possibly empty). Returning the
        # partial list as the authoritative increment would scope
        # the follow-up summary to a lie; raise instead and let the
        # worker's compare-failure fallback use full-PR scope.
        # Strict True only (the JSON boolean shape): a False/missing
        # flag — or a non-bool oddity from a hand-rolled payload —
        # follows the normal mapping below unchanged.
        if result.get("compare_timeout") is True:
            raise ValueError("GitLab compare result incomplete (compare_timeout)")
        if any(not isinstance(d, dict) for d in result["diffs"]):
            raise ValueError("GitLab returned an invalid compare record")
        # #745: compare(prev, head) after a force-push rewind has no
        # commits reachable from head that are not in prev, yet returns
        # the reversed tree diff. Treat a non-empty diffs list with an
        # empty commits list as non-forward so the worker degrades to
        # full-PR scope instead of narrating removed code as new work.
        commits = result.get("commits")
        if isinstance(commits, list) and not commits and result["diffs"]:
            raise ValueError(
                "GitLab compare is not forward (no commits from prior head)"
            )
        return self._diffs_to_files(result["diffs"], mark_omitted=False)

    def get_file_contents(
        self, repo: str, path: str, ref: str, installation_id: int
    ) -> str | None:
        if (
            not isinstance(path, str)
            or not path
            or path.startswith("/")
            or any(part in (".", "..") for part in path.split("/"))
        ):
            raise ValueError("contents path must be repository-relative")
        if not isinstance(ref, str) or not _SHA_RE.fullmatch(ref):
            raise ValueError("contents ref must be a 40- or 64-character hex SHA")
        try:
            result = self._api_json(
                "GET",
                f"/projects/{self._project_path(repo)}/repository/files/"
                f"{quote(path, safe='')}" + "?" + urlencode({"ref": ref}),
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
        if not isinstance(result, dict):
            return None
        # #459: GitLab reports symlinks with mode 120000; the blob content
        # is the link target path, not file text.
        mode = result.get("mode")
        if mode == "120000" or (
            isinstance(mode, int) and not isinstance(mode, bool) and mode == 0o120000
        ):
            return None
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
            # validate=True (#587): the default silently discards
            # non-alphabet bytes, turning garbage like "####" into a
            # phantom empty file. Strip whitespace first (twin of the
            # GitHub adapter); violations raise -> None.
            raw = base64.b64decode("".join(content.split()), validate=True)
        except (ValueError, TypeError):
            return None
        if len(raw) > MAX_CONTENT_BYTES or b"\x00" in raw:
            return None
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
        # #459: a Git-LFS pointer stub is not the file's content.
        if _is_lfs_pointer(text):
            return None
        return text

    def list_directory(
        self, repo: str, path: str, ref: str, installation_id: int
    ) -> list[str]:
        if (
            not isinstance(path, str)
            or not path
            or path.startswith("/")
            or any(part in (".", "..") for part in path.split("/"))
        ):
            raise ValueError("contents path must be repository-relative")
        if not isinstance(ref, str) or not _SHA_RE.fullmatch(ref):
            raise ValueError("contents ref must be a 40- or 64-character hex SHA")
        try:
            entries = self._paged_dicts(
                f"/projects/{self._project_path(repo)}/repository/tree",
                # #460: pin the non-recursive tree shape (consumer joins
                # plain basenames under this directory); string "false" —
                # urlencode renders Python False as "False".
                {"path": path, "ref": ref, "recursive": "false"},
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return []
            raise
        return [
            entry["name"]
            for entry in entries
            if entry.get("type") == "blob"
            and isinstance(entry.get("name"), str)
            and entry["name"]
            and "/" not in entry["name"]
            and entry["name"] not in (".", "..")
        ]

    def get_issue(self, repo: str, number: int, installation_id: int) -> dict:
        # `number` is an ISSUE iid (linked-issue fetch), deliberately
        # not the MR iid every PR-scoped method here takes: GitLab
        # issues and merge requests have independent iid sequences.
        self._validate_number(number)
        result = self._api_json(
            "GET",
            f"/projects/{self._project_path(repo)}/issues/{number}",
        )
        if not isinstance(result, dict):
            raise ValueError("GitLab returned an invalid issue record")
        iid = result.get("iid")
        if isinstance(iid, bool) or not isinstance(iid, int) or iid <= 0:
            raise ValueError("GitLab returned an invalid issue record")
        return {
            "number": iid,
            "title": result.get("title")
            if isinstance(result.get("title"), str)
            else "",
            "body": (
                result.get("description")
                if isinstance(result.get("description"), str)
                else ""
            ),
            "state": {"opened": "open"}.get(result.get("state"), result.get("state"))
            if isinstance(result.get("state"), str)
            else "",
        }

    def _mr_notes(self, repo: str, number: int) -> list[dict]:
        return self._paged_dicts(
            f"/projects/{self._project_path(repo)}/merge_requests/{number}/notes",
            {"sort": "asc", "order_by": "created_at"},
        )

    def current_username(self) -> str:
        """Username of the token's own GitLab user (cached, #274).

        The worker needs this identity to tell Pascal's own marker notes
        from another user's planted marker. Raises ValueError on a
        malformed /user response; the worker treats a lookup failure as
        unknown identity (fail closed)."""
        if self._username is None:
            user = self._api_json("GET", "/user")
            username = user.get("username") if isinstance(user, dict) else None
            if not isinstance(username, str) or not username.strip():
                raise ValueError("GitLab returned an invalid user record")
            self._username = username.strip()
        return self._username

    def list_reviews(self, repo: str, number: int, installation_id: int) -> list[dict]:
        self._validate_number(number)
        reviews: list[dict] = []
        for note in self._mr_notes(repo, number):
            if note.get("system"):
                continue
            note_id = note.get("id")
            if (
                not isinstance(note_id, int)
                or isinstance(note_id, bool)
                or note_id <= 0
            ):
                continue
            author = note.get("author")
            username = author.get("username") if isinstance(author, dict) else None
            reviews.append(
                {
                    "id": note_id,
                    "body": (
                        note.get("body") if isinstance(note.get("body"), str) else ""
                    ),
                    # #274: surface the note author and a non-dismissed
                    # state so the worker's marker scan can require
                    # Pascal's own review (fail closed on malformed
                    # author data). Notes have no approval state; the
                    # pre-review LGTM scan stays GitHub-only (#2332).
                    "user": (
                        {"login": username.strip()}
                        if isinstance(username, str) and username.strip()
                        else None
                    ),
                    "state": "COMMENTED",
                }
            )
        return reviews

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
        self._validate_number(number)
        if not isinstance(commit_id, str) or not _SHA_RE.fullmatch(commit_id):
            raise ValueError("commit_id must be a 40- or 64-character hex SHA")
        if not isinstance(body, str) or not body.strip():
            raise ValueError("review body is required for the idempotency marker")
        if event not in ("COMMENT", "APPROVE", "REQUEST_CHANGES"):
            raise ValueError(
                "review event must be COMMENT, APPROVE, or REQUEST_CHANGES"
            )
        # #302: mirror the GitHub container guard. Without it `None`
        # fell through `if comments:` and posted a marker-only review
        # the worker marked posted (findings silently lost), while
        # non-iterables escaped as TypeError/AttributeError.
        if not isinstance(comments, list):
            raise ValueError("comments must be a list")
        # Zero inline comments is a legitimate summary-only review (e.g.
        # every diff degraded to an empty patch): the summary note alone
        # carries the idempotency marker, so post it regardless. GitLab
        # has no request-changes event — that maps to a plain note too.
        project = self._project_path(repo)
        # Validate every comment (and fetch diff refs) BEFORE posting
        # anything, so a malformed payload fails clean with no partials.
        positions: list[dict] = []
        if comments:
            # Fetch changes before the single-MR record so the diff_refs
            # validation below runs against a fresh read; a mid-fetch
            # advancement then fails the head_sha check cleanly (#214).
            changes = self._get_mr_changes(repo, number)
            mr = self._get_mr(repo, number)
            diff_refs = mr.get("diff_refs")
            old_paths: dict[str, str] = {}
            for change in changes:
                if not isinstance(change, dict):
                    continue
                old_p = change.get("old_path")
                new_p = change.get("new_path")
                if (
                    isinstance(old_p, str)
                    and old_p
                    and isinstance(new_p, str)
                    and new_p
                    and old_p != new_p
                ):
                    old_paths[new_p] = old_p
            # The refs must describe the reviewed commit (#351): if the
            # MR advanced between the worker head-check and this fetch,
            # base/start would come from the new version while head_sha
            # below is the old commit_id - an incoherent position tuple
            # GitLab rejects, after which the marker-first flow would
            # swallow the discussion failures and report success with
            # the findings lost. Refuse before posting anything.
            if not isinstance(diff_refs, dict):
                raise ValueError("GitLab merge request has no diff refs for positions")
            base_sha = diff_refs.get("base_sha")
            start_sha = diff_refs.get("start_sha")
            head_sha = diff_refs.get("head_sha")
            if not (
                isinstance(base_sha, str)
                and base_sha
                and isinstance(start_sha, str)
                and start_sha
                and head_sha == commit_id
            ):
                raise ValueError("GitLab merge request has no diff refs for positions")
            for comment in comments:
                # Same #1332 guard as the GitHub twin: a non-dict entry
                # refused with the loop's named ValueError before any
                # .get() — inside the pre-post validation loop, so the
                # marker note is never posted ahead of a clean failure.
                if not isinstance(comment, dict):
                    raise ValueError("inline comment is invalid for GitLab discussion")
                path = comment.get("path")
                line = comment.get("line")
                side = comment.get("side", "RIGHT")
                if (
                    not isinstance(path, str)
                    or not path
                    or path.startswith("/")
                    or any(part in (".", "..") for part in path.split("/"))
                    or isinstance(line, bool)
                    or not isinstance(line, int)
                    or line <= 0
                    or not isinstance(comment.get("body"), str)
                    or not comment.get("body").strip()
                    or side not in ("RIGHT", "LEFT")
                ):
                    raise ValueError("inline comment is invalid for GitLab discussion")
                position = {
                    "position_type": "text",
                    "base_sha": base_sha,
                    "head_sha": commit_id,
                    "start_sha": start_sha,
                    "old_path": old_paths.get(path, path),
                    "new_path": path,
                }
                # Deleted-line (LEFT) anchors reference the old version.
                position["old_line" if side == "LEFT" else "new_line"] = line
                positions.append({"body": comment["body"], "position": position})
        else:
            # #413: even a summary-only review or a clean-PR APPROVE must
            # be pinned to the reviewed commit. GitLab's approve endpoint
            # takes no commit, so checking the current head before posting
            # anything is the only guard against approving a moved head.
            diff_refs = self._get_mr(repo, number).get("diff_refs")
            if (
                not isinstance(diff_refs, dict)
                or diff_refs.get("head_sha") != commit_id
            ):
                raise ValueError("GitLab merge request has no diff refs for positions")
        # Marker note FIRST (#23 review): recovery detects partial posts
        # via this note, so one failed discussion can never orphan the
        # already-posted ones without a marker or duplicate on retry.
        note = self._api_json(
            "POST",
            f"/projects/{project}/merge_requests/{number}/notes",
            {"body": body},
        )
        # #304: ids <= 0 are refused here; the worker hands this id to
        # store.mark_review_posted outside its try, so a non-positive
        # id used to kill the run loop with the job stuck in posting.
        note_id = note.get("id") if isinstance(note, dict) else None
        if isinstance(note_id, bool) or not isinstance(note_id, int) or note_id <= 0:
            raise ValueError("GitLab note response has no valid id")
        # #412: GitLab posts are not atomic (marker note, then one
        # discussion per finding, then optional approve). Attempt every
        # piece so one bad position does not drop the later findings,
        # but never return success when any piece failed — raise the
        # first failure so the worker records the outcome as incomplete
        # rather than marking the MR fully reviewed.
        first_failure: Exception | None = None
        for payload in positions:
            try:
                self._api_json(
                    "POST",
                    f"/projects/{project}/merge_requests/{number}/discussions",
                    payload,
                )
            except Exception as exc:  # noqa: BLE001 — keep posting the rest
                logger.warning(
                    "GitLab discussion post failed (%s)",
                    type(exc).__name__,
                )
                if first_failure is None:
                    first_failure = exc
        if event == "APPROVE":
            try:
                self._api_json(
                    "POST",
                    f"/projects/{project}/merge_requests/{number}/approve",
                )
            except Exception as exc:  # noqa: BLE001 — note already posted
                logger.warning("GitLab MR approve failed (%s)", type(exc).__name__)
                if first_failure is None:
                    first_failure = exc
        if first_failure is not None:
            raise first_failure
        return note_id

    def search_code(self, repo: str, query: str, installation_id: int) -> list[dict]:
        """Blob search in a project for #30 context (best-effort shape).

        GitLab's search API returns matched blob lines in `data`;
        normalize to {path, snippet} like the GitHub adapter.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search query is required")
        # Single capped page (like the GitHub adapter's per_page=10):
        # blob search over a large repo must not paginate unboundedly
        # per symbol before the worker slices hits.
        query_string = urlencode(
            {"scope": "blobs", "search": query.strip(), "per_page": 10}
        )
        results = self._api_json(
            "GET",
            f"/projects/{self._project_path(repo)}/search?{query_string}",
        )
        if not isinstance(results, list):
            raise ValueError("GitLab returned an invalid search response")
        return [
            {
                "path": (
                    entry.get("path")[:500]
                    if isinstance(entry.get("path"), str)
                    else ""
                ),
                "snippet": (
                    entry["data"][:500] if isinstance(entry.get("data"), str) else ""
                ),
            }
            for entry in results[:10]  # #1676: enforce per_page=10 on the way in
            if isinstance(entry, dict)
            # #1732 (#1684 GitHub twin): skip path-less hits instead of
            # manufacturing {"path": ""} entries that spend the
            # worker's cross-repo budget/slots uncited.
            and isinstance(entry.get("path"), str)
            and entry["path"]
        ]

    def create_issue_comment(
        self, repo: str, number: int, installation_id: int, body: str
    ) -> int:
        self._validate_number(number)
        if not isinstance(body, str) or not body.strip():
            raise ValueError("comment body is required")
        result = self._api_json(
            "POST",
            f"/projects/{self._project_path(repo)}/merge_requests/{number}/notes",
            {"body": body},
        )
        note_id = result.get("id") if isinstance(result, dict) else None
        if isinstance(note_id, bool) or not isinstance(note_id, int) or note_id <= 0:
            raise ValueError("GitLab note response has no valid id")
        return note_id

    def list_review_comments(
        self,
        repo: str,
        number: int,
        installation_id: int,
        *,
        since: str | None = None,
    ) -> list[dict]:
        self._validate_number(number)
        # #369: the discussions endpoint has no server-side filter, so
        # apply `since` to each note's updated_at locally (notes without
        # a parseable updated_at are kept: fail-open, never drop valid
        # feedback context because a field was missing).
        cutoff: datetime | None = None
        if since is not None:
            if not isinstance(since, str) or not since.strip():
                raise ValueError("since must be a non-empty ISO-8601 timestamp")
            try:
                cutoff = datetime.fromisoformat(since.strip().replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("since must be an ISO-8601 timestamp") from exc
            if cutoff.tzinfo is None:
                cutoff = cutoff.replace(tzinfo=timezone.utc)
        discussions = self._paged_dicts(
            f"/projects/{self._project_path(repo)}/merge_requests/{number}/discussions",
            {},
        )
        comments = []
        for discussion in discussions:
            notes = (
                discussion.get("notes")
                if isinstance(discussion.get("notes"), list)
                else []
            )
            for note in notes:
                if not isinstance(note, dict) or note.get("system"):
                    continue
                if cutoff is not None:
                    updated = note.get("updated_at")
                    if isinstance(updated, str):
                        try:
                            when = datetime.fromisoformat(
                                updated.replace("Z", "+00:00")
                            )
                        except ValueError:
                            when = None
                        if when is not None:
                            if when.tzinfo is None:
                                when = when.replace(tzinfo=timezone.utc)
                            if when < cutoff:
                                continue
                position = note.get("position")
                if not isinstance(position, dict):
                    continue
                path, line = position.get("new_path"), position.get("new_line")
                if (
                    not isinstance(path, str)
                    or isinstance(line, bool)
                    or not isinstance(line, int)
                ):
                    continue
                comments.append(
                    {
                        "id": note.get("id"),
                        "path": path,
                        "line": line,
                        # Non-string bodies normalize to "" (#805, the
                        # #700 list_reviews twin): a list body is
                        # unhashable in the worker's reaction-poll key.
                        "body": note.get("body")
                        if isinstance(note.get("body"), str)
                        else "",
                        # GitLab reaction summaries live behind a separate
                        # award endpoint; v1 polls no reactions (see module doc).
                        "reactions": {},
                    }
                )
        return comments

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
        if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
            raise ValueError("status sha must be a 40- or 64-character hex SHA")
        state_map = {
            "pending": "pending",
            "success": "success",
            "failure": "failed",
            "error": "failed",
        }
        # Tuple membership (#871, mirroring the GitHub twin): it
        # compares by equality and never hashes, so an unhashable
        # state (list/dict) raises this ValueError instead of a
        # TypeError from the dict lookup below.
        if state not in ("pending", "success", "error", "failure"):
            raise ValueError("status state must be pending, success, error, or failure")
        # #551: mirror the GitHub twin's pre-flight validation. Without
        # it an empty/non-string context goes verbatim into `name` /
        # `context` and the API rejects it (or records an empty name),
        # so the best-effort status wrapper swallows a malformed POST
        # instead of the caller getting a local ValueError.
        if not isinstance(context, str) or not context:
            raise ValueError("status context is required")
        if not isinstance(description, str):
            raise ValueError("status description must be a string")
        if target_url is not None and not isinstance(target_url, str):
            raise ValueError("status target_url must be a string or None")
        # GitLab's statuses API label param is `name` or `context` (aliases
        # per the API docs); send both with the same value.
        payload: dict = {
            "state": state_map[state],
            "name": context,
            "context": context,
            "description": description[:140],
        }
        if target_url:
            payload["target_url"] = target_url
        self._api_json(
            "POST",
            f"/projects/{self._project_path(repo)}/statuses/{sha}",
            payload,
        )


# ── Webhook intake ─────────────────────────────────────────────────────

_GITLAB_ACTIONS = {"open": "opened", "reopen": "reopened", "update": "synchronize"}


_GITLAB_SINGLETON_HEADERS = frozenset(
    {"x-gitlab-token", "x-gitlab-event-uuid", "x-gitlab-event"}
)


def handle_gitlab_webhook(headers, body: bytes, secret: str, store) -> tuple[int, dict]:
    """Verify and queue one GitLab merge-request event (#23).

    Auth is the shared-secret token header (`X-Gitlab-Token`, constant-
    time compared as bytes), mirroring the GitHub HMAC boundary: no
    payload field is trusted before the check. Lifecycle actions map
    onto the same queue the GitHub path uses, with the GitLab project
    id as the tenancy key (`installation_id` — the GitLab client
    ignores it; the token is instance-wide).
    """
    # #1363: mirror the GitHub twin (#976): reject a whitespace-only
    # secret and strip surrounding OWS from a padded configured secret so
    # it matches the token the sender compares against.
    if not isinstance(secret, str) or not secret.strip():
        raise ValueError("GitLab webhook secret is required")
    secret = secret.strip()
    if not isinstance(body, bytes):
        return 400, {"status": "invalid_body"}
    if len(body) > MAX_BODY_BYTES:
        return 413, {"status": "body_too_large"}
    normalized: dict[str, str] = {}
    for key, value in headers.items():
        name = str(key).lower()
        cleaned = clean_header_value(value)
        if cleaned is None:
            if name in _GITLAB_SINGLETON_HEADERS:
                logger.warning("gitlab webhook rejected: obs-fold in %s header", name)
                return 400, {"status": "invalid_header"}
            cleaned = ""
        normalized[name] = cleaned
    provided = normalized.get("x-gitlab-token", "")
    try:
        authorized = hmac.compare_digest(
            provided.encode("latin-1"), secret.encode("utf-8")
        )
    except (UnicodeEncodeError, TypeError):
        authorized = False
    if not authorized:
        logger.warning("gitlab webhook rejected: invalid_token")
        return 401, {"status": "invalid_token"}
    delivery_id = normalized.get("x-gitlab-event-uuid", "").strip() or "unknown"
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, ValueError, RecursionError):
        # ValueError covers JSONDecodeError plus CPython's int_max_str_digits
        # rejection of over-long integers; RecursionError covers deeply
        # nested bodies. Both are deterministic 400s, not 500s (#389).
        return 400, {"status": "invalid_json"}
    if not isinstance(payload, dict):
        # A signed/token-valid non-object body is malformed, not an
        # ignorable event kind (#872, mirroring the GitHub twin at
        # delivery/webhook.py): 400 invalid_payload, not 202 ignored.
        logger.warning(
            "gitlab webhook %s rejected: invalid_payload", log_safe(delivery_id)
        )
        return 400, {"status": "invalid_payload"}
    if payload.get("object_kind") != "merge_request":
        return 202, {"status": "ignored"}
    attrs = payload.get("object_attributes")
    # #2267: the payload is untrusted JSON, so `action` can be a
    # list/dict — dict lookup hashes it and raises a raw TypeError out of
    # the handler (do_POST catches it as a 500, not this handler's
    # documented 202 ignored). Only a hashable string is an action.
    action = attrs.get("action") if isinstance(attrs, dict) else None
    if not isinstance(attrs, dict) or not isinstance(action, str):
        return 202, {"status": "ignored"}
    if _GITLAB_ACTIONS.get(action) is None:
        return 202, {"status": "ignored"}
    # #1630: any truthy draft signal ignores the MR — a draft must not
    # spend a billed review. Real GitLab sends booleans, but older or
    # proxied/stringly-typed payloads ("true", 1) still signal draft;
    # the fail-safe direction is to ignore.
    if attrs.get("draft") or attrs.get("work_in_progress"):
        return 202, {"status": "ignored"}
    # #414: GitLab `update` fires for closed/merged/locked MRs too
    # (label/title edits), which could only ever block downstream.
    state = attrs.get("state")
    if state is not None and state != "opened":
        return 202, {"status": "ignored"}
    # Delivery-id check below every ignore path (#806), mirroring the
    # GitHub twin (delivery/webhook.py): unsupported events 202
    # ignored even without a delivery header, while a queueable MR
    # with no X-Gitlab-Event-UUID still refuses (400) before enqueue.
    if delivery_id == "unknown":
        return 400, {"status": "missing_delivery_id"}
    if delivery_id.startswith(RESERVED_DELIVERY_PREFIXES):
        # #2234: the UUID header is caller-controlled; never let it
        # impersonate internal reconcile:/command:/takeover: deliveries.
        logger.warning(
            "gitlab webhook %s rejected: invalid_delivery_id", log_safe(delivery_id)
        )
        return 400, {"status": "invalid_delivery_id"}
    project = payload.get("project")
    repo = project.get("path_with_namespace") if isinstance(project, dict) else None
    number = attrs.get("iid")
    # #1217: GitLab's MR webhook never sends diff_refs (that is a REST
    # API field); the head commit arrives as object_attributes.
    # last_commit.id. Keep diff_refs.head_sha as a fallback for legacy
    # captured payloads.
    last_commit = attrs.get("last_commit")
    head_sha = last_commit.get("id") if isinstance(last_commit, dict) else None
    if not isinstance(head_sha, str) or not head_sha:
        diff_refs = attrs.get("diff_refs")
        head_sha = diff_refs.get("head_sha") if isinstance(diff_refs, dict) else None
    project_id = project.get("id") if isinstance(project, dict) else None
    if (
        not isinstance(repo, str)
        or isinstance(number, bool)
        or not isinstance(number, int)
        or number <= 0
        or not isinstance(head_sha, str)
        or isinstance(project_id, bool)
        or not isinstance(project_id, int)
        or project_id <= 0
    ):
        return 400, {"status": "invalid_payload"}
    # #1351: enforce the same deployment allowlist as the GitHub
    # handler before any project's MR is queued/billed. The GitLab
    # tenancy key is the project id, consistent with enqueue_review.
    allowed = allowed_installations()
    if not installation_authorized(allowed, project_id):
        logger.warning(
            "gitlab webhook %s rejected: installation_not_allowed id=%r",
            delivery_id,
            project_id,
        )
        return 403, {"status": "installation_not_allowed"}
    try:
        result = store.enqueue_review(
            delivery_id=delivery_id,
            payload_sha256=hashlib.sha256(body).hexdigest(),
            repo=repo,
            number=number,
            head_sha=head_sha,
            installation_id=project_id,
            prompt_version=PROMPT_VERSION,
            pass_mode="single",
            # #1304: reopen/open requeues a result-less blocked job for the
            # same head (mirrors the GitHub ready_for_review/reopened path).
            requeue_blocked=_GITLAB_ACTIONS.get(action) in ("opened", "reopened"),
        )
    except DeliveryConflict:
        return 409, {"status": "delivery_conflict"}
    except ValueError:
        return 400, {"status": "invalid_payload"}
    except sqlite3.Error:
        logger.error("gitlab webhook queue_unavailable", exc_info=True)
        return 503, {"status": "queue_unavailable"}
    if result.duplicate_delivery or not result.created:
        return 202, {"status": "duplicate"}
    return 202, {"status": "queued"}
