"""GitHub App JWT and short-lived installation-token handling."""

from __future__ import annotations

import copy
import http.client
import json
import logging
import math
import re
import stat
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlencode

import jwt
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from engine.gate import path_skipped
from engine.git_path import unquote_git_path
from engine.providers import (  # noqa: F401
    _NoRedirectHandler,  # noqa: F401 — re-exported for gitlab
    decode_content_encoding,
)

from .adapter_common import (
    SHA_RE,
    decode_file_content,
    plain_names,
    validate_content_path,
    validate_number,
    validate_ref,
)
from .platform import PageBoundExceeded

GITHUB_API = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"
_TOKEN_SKEW_S = 60.0
_MAX_TOKEN_LOCKS = 256


def _cached_token_valid(cached, now: float, monotonic_now: float) -> bool:
    """True when a cached installation token is usable in BOTH senses (#492).

    The wall expiry (``cached[1]``) rejects a forward clock step (GitHub
    may already consider the token expired), while the monotonic deadline
    (``cached[2]``) rejects a backward clock step: a wall clock moved back
    makes the wall comparison think a truly-expired token is still fresh,
    but elapsed monotonic time keeps advancing. Entries without the
    monotonic slot (legacy/hand-seeded tuples) fail closed and refetch.
    """
    return (
        cached is not None
        and len(cached) >= 3
        and cached[1] > now + _TOKEN_SKEW_S
        and cached[2] > monotonic_now + _TOKEN_SKEW_S
    )


_JWT_TTL_S = 540
_MAX_PAGES = 30
# Git-LFS pointer stubs start with this invariant header; the blob is a
# pointer, not the file's content (#459). Both adapters treat it as unusable.
LFS_POINTER_HEADER = "version https://git-lfs.github.com/spec/v1"


def _is_lfs_pointer(text: str) -> bool:
    return text.startswith(LFS_POINTER_HEADER)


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
# #1414: a GitHub search qualifier that sets the search scope (`repo:`,
# `-user:`, quoted forms) is dropped from caller-supplied search terms, so
# the validated repo: qualifier appended by search_code is the only one.
# Narrowing qualifiers (`path:`, `language:`) and plain code containing a
# colon are kept. Not anchored to the token start, so `(repo:evil/x)` and
# `repo:evil/x,` cannot slip through (Pascal review).
_SEARCH_QUALIFIER_RE = re.compile(
    r"""(?<![A-Za-z0-9_])(?:repo|user|org|enterprise|is)["']?:""", re.IGNORECASE
)
# #1499: real RSA/EC private-key PEMs are ~1-3 KiB; cap the startup read
# so an accidentally huge/wrong file is refused cleanly, never buffered.
MAX_PRIVATE_KEY_BYTES = 64 * 1024

# Installation-token permission sets (#198). The base token covers the
# review path only; commit statuses and linked-issue reads need their
# own permission and a GitHub App without that permission 422s the
# whole mint, so those operations ask for a scoped token and fall back
# to the base token on 422.
_BASE_TOKEN_PERMISSIONS = {"contents": "read", "pull_requests": "write"}
_STATUS_TOKEN_PERMISSIONS = {**_BASE_TOKEN_PERMISSIONS, "statuses": "write"}
_ISSUE_TOKEN_PERMISSIONS = {**_BASE_TOKEN_PERMISSIONS, "issues": "read"}


def _read_bounded(
    response, *, cap: int = MAX_RESPONSE_BYTES, timeout_s: float | None = None
) -> bytes:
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
        try:
            chunk = response.read(65536)
        except http.client.IncompleteRead as exc:
            # #1494: a chunked body missing only its terminating zero-
            # length chunk makes http.client raise IncompleteRead with
            # the fully decoded payload in .partial. Discarding it lost
            # complete JSON (and wedged an ambiguous-fate batch claim).
            # Keep the received bytes under the same cap/deadline.
            # #2674: a Content-Length body cut short ALSO raises
            # IncompleteRead, but .partial is then only a prefix of a
            # truncated body; accepting it silently returned corrupted
            # data to callers that do not json.loads the bytes. Only
            # chunked responses are recoverable; re-raise otherwise.
            if not getattr(response, "chunked", False):
                raise
            chunk = exc.partial or b""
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
            break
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
    headers = getattr(response, "headers", None)
    encoding = headers.get("Content-Encoding") if headers is not None else None
    return decode_content_encoding(b"".join(chunks), encoding, cap=cap, label="API")


def _stripped_copy(exc: BaseException) -> BaseException:
    """Traceback/context/cause-stripped copy of `exc` (#1663).

    copy.copy reconstructs exceptions via type(*args) for types
    without __copy__, which can itself raise for e.g. HTTPError /
    JSONDecodeError — fall back to type(exc).__new__ reconstruction
    (object.__new__(type(exc)) is unsafe for exception types and
    always raised, degrading every copy-failure fallback to a bare
    RuntimeError that dropped .code/.msg — #1714), then to
    RuntimeError(str(exc)). Never raises: the leader's own failure
    propagation must not be masked by the sharing machinery. The
    last-resort str(exc) is itself guarded (#1715): an exception
    with a broken __str__ must not let RuntimeError(str(exc)) raise
    and replace the leader's real error (skipping the failure record,
    reviving the #1663 herd) — fall back to the type name, and if
    even that is unavailable, a static message.
    """
    try:
        clone = copy.copy(exc)
    except Exception:
        try:
            clone = type(exc).__new__(type(exc))
            clone.args = exc.args
            clone.__dict__.update(getattr(exc, "__dict__", {}))
        except Exception:
            try:
                message = str(exc)
            except Exception:
                try:
                    message = type(exc).__name__
                except Exception:
                    message = "shared token fetch failure"
            return RuntimeError(message)
    clone.__traceback__ = None
    clone.__context__ = None
    clone.__cause__ = None
    clone.__suppress_context__ = True
    return clone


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
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            # #252: NaN slipped past <= 0, inf meant no timeout, and bool
            # is an int — reject all three with the constructor error.
            raise ValueError("timeout_s must be a finite positive number")
        # expanduser (#583): the README suggests saving the key under
        # ~/.config/... — a leading ~/ must resolve, not crash startup.
        key_path = Path(private_key_path).expanduser()
        # #1499: bounded read; real PEM keys are a few KiB, so cap the
        # startup read at MAX_PRIVATE_KEY_BYTES (+1 to detect overflow)
        # instead of buffering an arbitrarily large file for process life.
        try:
            with key_path.open("rb") as key_file:
                key = key_file.read(MAX_PRIVATE_KEY_BYTES + 1)
        except OSError as exc:
            # #1500: a directory or unreadable key path is a config error;
            # map the OSError to the documented ValueError cleanly.
            raise ValueError(
                f"GitHub App private key file could not be read: {exc}"
            ) from exc
        if len(key) > MAX_PRIVATE_KEY_BYTES:
            raise ValueError(
                f"GitHub App private key file exceeds {MAX_PRIVATE_KEY_BYTES} byte cap"
            )
        if not key:
            raise ValueError("GitHub App private key file is empty")
        # #1503: a group/world-readable signing key is a credential leak
        # on a shared box. Warn (never refuse: #416 — a 0600 host key is
        # unreadable by the container uid and GitHub downloads land 0644).
        try:
            mode = stat.S_IMODE(key_path.stat().st_mode)
        except OSError as exc:
            logging.getLogger(__name__).warning(
                "Could not stat GitHub App private key %s to verify "
                "permissions (%s); ensure it is mode 0600",
                key_path,
                exc,
            )
        else:
            if mode & 0o077:
                logging.getLogger(__name__).warning(
                    "GitHub App private key %s is group/world-accessible "
                    "(mode %04o); chmod 600 it so other local users cannot "
                    "read the signing credential",
                    key_path,
                    mode,
                )
        # #307: parse the key at construction so a garbage, truncated or
        # public-key file fails fast with a named ValueError instead of
        # crashing the first token mint with a PyJWT InvalidKeyError.
        try:
            parsed_key = load_pem_private_key(key, password=None)
        except (ValueError, TypeError, UnsupportedAlgorithm) as exc:
            raise ValueError(
                "GitHub App private key is not a valid PEM private key"
            ) from exc
        if not isinstance(parsed_key, rsa.RSAPrivateKey):
            raise ValueError("GitHub App private key must be an RSA private key")
        self.app_id = app_id
        self._private_key = key
        self._timeout_s = float(timeout_s)
        self._opener = urllib.request.build_opener(_NoRedirectHandler())
        self._tokens: dict[int, tuple[str, float]] = {}
        # Per-operation scoped tokens (#198), keyed by
        # (installation_id, scope name) with their own per-key locks.
        self._scoped_tokens: dict[tuple[int, str], tuple[str, float]] = {}
        self._scoped_locks: dict[tuple[int, str], threading.Lock] = {}
        # Callers holding or waiting for each scoped lock; only idle locks
        # may be evicted.
        self._scoped_lock_refs: dict[tuple[int, str], int] = {}
        self._lock = threading.Lock()
        # Per-installation fetch locks (#59): refreshing one
        # installation's token must never stall another's API calls
        # behind a slow network fetch held under the global lock.
        # Bounded like every other cache (#111): on overflow evict the
        # oldest IDLE per-installation lock (#798). A held lock is never
        # dropped, so an in-flight fetch keeps single-flight semantics;
        # unrelated cached tokens survive (bounded separately at store
        # time) instead of triggering a refetch storm.
        self._token_locks: dict[int, threading.Lock] = {}
        self._token_lock_refs: dict[int, int] = {}
        self._token_failures: dict[int, tuple[int, BaseException]] = {}
        self._token_generations: dict[int, int] = {}
        # Test seam (None in production): invoked just before a caller
        # blocks on its per-installation lock, i.e. AFTER its generation
        # snapshot — lets tests synchronize deterministically on
        # followers actually queued behind the leader (PR #1711 review).
        self._token_wait_hook = None

    def _make_jwt(self) -> str:
        now = int(time.time())
        try:
            return jwt.encode(
                {"iat": now - 60, "exp": now + _JWT_TTL_S, "iss": self.app_id},
                self._private_key,
                algorithm="RS256",
            )
        except ValueError:
            raise
        except (TypeError, AttributeError, jwt.exceptions.InvalidKeyError) as exc:
            # #1498: jwt.encode raises InvalidKeyError/TypeError/AttributeError
            # for bad keys; normalize to ValueError so the worker's terminal
            # blocked path fires instead of burning attempts to dead-letter.
            # Anything else keeps its existing retry semantics.
            raise ValueError(f"GitHub App private key is not usable: {exc}") from exc

    def _evict_idle_token_lock_locked(self) -> None:
        """Drop the oldest idle per-installation lock (#798).

        Caller holds ``self._lock``. Never evicts a lock with active
        holders/waiters (refs > 0): dropping one would let a second
        caller create a fresh lock and mint concurrently with the
        in-flight leader. If every lock is held the registry briefly
        exceeds the cap rather than breaking single-flight.
        """
        for candidate in list(self._token_locks):
            if self._token_lock_refs.get(candidate, 0) == 0:
                del self._token_locks[candidate]
                self._token_failures.pop(candidate, None)
                self._token_generations.pop(candidate, None)
                return

    def installation_token(self, installation_id: int) -> str:
        if (
            isinstance(installation_id, bool)
            or not isinstance(installation_id, int)
            or installation_id <= 0
        ):
            raise ValueError("installation_id must be a positive integer")
        now = time.time()
        monotonic_now = time.monotonic()
        with self._lock:
            cached = self._tokens.get(installation_id)
            if _cached_token_valid(cached, now, monotonic_now):
                return cached[0]
            install_lock = self._token_locks.get(installation_id)
            if install_lock is None:
                if len(self._token_locks) >= _MAX_TOKEN_LOCKS:
                    self._evict_idle_token_lock_locked()
                install_lock = threading.Lock()
                self._token_locks[installation_id] = install_lock
            self._token_lock_refs[installation_id] = (
                self._token_lock_refs.get(installation_id, 0) + 1
            )
            generation = self._token_generations.get(installation_id, 0)
        try:
            if self._token_wait_hook is not None:
                self._token_wait_hook(installation_id)
            with install_lock:
                # #797: the outer `now` was sampled before possibly waiting
                # behind a leader's fetch. Refresh it for the inner cache
                # recheck so a token that has entered its final skew window
                # during the wait is not handed out.
                now = time.time()
                # The monotonic clock too: after a backward wall step during the
                # wait it is the only one that shows the expiry (#492).
                monotonic_now = time.monotonic()
                waited = False
                with self._lock:
                    cached = self._tokens.get(installation_id)
                    if _cached_token_valid(cached, now, monotonic_now):
                        return cached[0]
                    failure = self._token_failures.get(installation_id)
                    if failure is not None and failure[0] == generation:
                        waited = True
                        shared_exc = failure[1]
                if waited:
                    # Fresh stripped copy per follower: type/args/__dict__
                    # preserved (no __init__ via copy.copy), but traceback,
                    # context AND cause cleared — the leader's cause chain
                    # retains _fetch frames with the Authorization header,
                    # and one shared instance would race raise-state.
                    raise _stripped_copy(shared_exc)
                try:
                    return self._fetch_installation_token(installation_id, now)
                except BaseException as exc:
                    with self._lock:
                        # Store a STRIPPED copy (live traceback frames keep
                        # _fetch locals incl. the Authorization header).
                        # Stamp with the CURRENT generation under _lock and
                        # bump it: using the leader's stale snapshot would
                        # regress the counter a newer leader already bumped
                        # and overwrite its failure record (PR #1711 review).
                        current = self._token_generations.get(installation_id, 0)
                        self._token_failures[installation_id] = (
                            current,
                            _stripped_copy(exc),
                        )
                        self._token_generations[installation_id] = current + 1
                    raise
        finally:
            with self._lock:
                remaining = self._token_lock_refs.get(installation_id, 0) - 1
                if remaining > 0:
                    self._token_lock_refs[installation_id] = remaining
                else:
                    self._token_lock_refs.pop(installation_id, None)

    def _mint_installation_token(
        self, installation_id: int, permissions: dict[str, str]
    ) -> tuple[str, float]:
        """Mint one installation token with the given permissions.

        The caller decides how to cache the returned (token, expiry).
        """
        request = urllib.request.Request(
            f"{GITHUB_API}/app/installations/{installation_id}/access_tokens",
            data=json.dumps({"permissions": dict(permissions)}).encode("utf-8"),
            method="POST",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self._make_jwt()}",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": GITHUB_API_VERSION,
            },
        )
        try:
            with self._opener.open(request, timeout=self._timeout_s) as response:
                raw = _read_bounded(response, timeout_s=self._timeout_s)
        except urllib.error.HTTPError as exc:
            # #789: open() raises before any with-block; close the error
            # response body, keeping code/headers for the caller.
            exc.close()
            raise
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            # #821: deeply nested JSON raises RecursionError, which
            # escapes the worker's ValueError terminal/retry split.
            raise ValueError(
                "GitHub returned invalid JSON for installation token"
            ) from exc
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
        return token, expiry

    def _fetch_installation_token(self, installation_id: int, now: float) -> str:
        token, expiry = self._mint_installation_token(
            installation_id, _BASE_TOKEN_PERMISSIONS
        )
        # #797: refresh the clock after the HTTP fetch so a slow fetch
        # cannot cache a token that is already inside the skew window.
        now = time.time()
        # #1628: the local clock is not authoritative for a token GitHub
        # just issued. After a forward wall-clock step, `now` can be past
        # GitHub's own expiry while GitHub still honors the token; raising
        # here turned that into a raw ValueError the worker blocked the
        # job on. Return such a token uncached instead — GitHub stays the
        # expiry authority and a genuinely dead token simply 401s on
        # first use.
        cacheable = expiry > now + _TOKEN_SKEW_S
        # #492: pair the wall expiry with a monotonic deadline so a
        # backward clock step cannot keep serving a token GitHub has
        # already expired; validity requires both checks.
        monotonic_deadline = time.monotonic() + (expiry - now)
        with self._lock:
            # Success clears any stale failure record for this
            # installation (#1711 review): a delayed follower holding
            # an old snapshot must fetch fresh, not match a record
            # from before a later success. Bump the generation too so
            # a delayed follower cannot match a LATER failure stamped
            # with the same (pre-success) generation.
            self._token_failures.pop(installation_id, None)
            self._token_generations[installation_id] = (
                self._token_generations.get(installation_id, 0) + 1
            )
            # #1664: store only if fresher — an evicted-generation
            # holder completing late must not overwrite a fresher
            # cached token with an earlier-expiring one.
            if cacheable:
                existing = self._tokens.get(installation_id)
                if existing is None or expiry > existing[1]:
                    if existing is None:
                        # Bound the token cache by oldest eviction (#798)
                        # instead of clearing every installation's token.
                        while len(self._tokens) >= _MAX_TOKEN_LOCKS:
                            self._tokens.pop(next(iter(self._tokens)))
                    self._tokens[installation_id] = (token, expiry, monotonic_deadline)
        return token

    def _evict_idle_scoped_lock_locked(self) -> None:
        """Drop the oldest idle scoped-token lock and its token (#198).

        Caller holds ``self._lock``. Same rule as
        ``_evict_idle_token_lock_locked``: a lock with holders or waiters
        stays, even if the registry then briefly exceeds the cap.
        """
        for candidate in list(self._scoped_locks):
            if self._scoped_lock_refs.get(candidate, 0) == 0:
                del self._scoped_locks[candidate]
                self._scoped_tokens.pop(candidate, None)
                return

    def _scoped_installation_token(
        self, installation_id: int, scope: str, permissions: dict[str, str]
    ) -> str:
        """Token with extra operation permissions, cached per scope (#198).

        A GitHub App that was not granted the extra permission rejects
        the whole mint with 422 ("permissions are too large"); fall back
        to the base token (so the operation degrades exactly as before
        instead of failing every call) and cache that fallback until the
        base token expires.
        """
        if (
            isinstance(installation_id, bool)
            or not isinstance(installation_id, int)
            or installation_id <= 0
        ):
            raise ValueError("installation_id must be a positive integer")
        key = (installation_id, scope)
        with self._lock:
            cached = self._scoped_tokens.get(key)
            if _cached_token_valid(cached, time.time(), time.monotonic()):
                return cached[0]
            scope_lock = self._scoped_locks.get(key)
            if scope_lock is None:
                if len(self._scoped_locks) >= _MAX_TOKEN_LOCKS:
                    self._evict_idle_scoped_lock_locked()
                scope_lock = threading.Lock()
                self._scoped_locks[key] = scope_lock
            self._scoped_lock_refs[key] = self._scoped_lock_refs.get(key, 0) + 1
        try:
            with scope_lock:
                with self._lock:
                    cached = self._scoped_tokens.get(key)
                    if _cached_token_valid(cached, time.time(), time.monotonic()):
                        return cached[0]
                try:
                    token, expiry = self._mint_installation_token(
                        installation_id, permissions
                    )
                except urllib.error.HTTPError as exc:
                    if exc.code != 422:
                        raise
                    # Not granted: use the base token. installation_token caches it
                    # unless it is already about to expire, and then this must
                    # not cache it either.
                    token = self.installation_token(installation_id)
                    with self._lock:
                        core = self._tokens.get(installation_id)
                    entry = core if core is not None and core[0] == token else None
                else:
                    # Wall clock first, then monotonic, both after the fetch, as the
                    # base token does (#797).
                    fetched_at = time.time()
                    entry = (token, expiry, time.monotonic() + (expiry - fetched_at))
                with self._lock:
                    if _cached_token_valid(entry, time.time(), time.monotonic()):
                        existing = self._scoped_tokens.get(key)
                        if existing is None or entry[1] > existing[1]:
                            self._scoped_tokens[key] = entry
                return token
        finally:
            with self._lock:
                remaining = self._scoped_lock_refs.get(key, 0) - 1
                if remaining > 0:
                    self._scoped_lock_refs[key] = remaining
                else:
                    self._scoped_lock_refs.pop(key, None)

    def _request_token(self, method: str, path: str, installation_id: int) -> str:
        """Pick the least-privileged token for this API operation (#198)."""
        if method == "POST" and re.fullmatch(
            r"/repos/[^/]+/[^/]+/statuses/[0-9a-fA-F]{40,64}", path
        ):
            return self._scoped_installation_token(
                installation_id, "statuses", _STATUS_TOKEN_PERMISSIONS
            )
        if method == "GET" and re.fullmatch(
            r"/repos/[^/]+/[^/]+/issues/[1-9][0-9]*", path
        ):
            return self._scoped_installation_token(
                installation_id, "issues", _ISSUE_TOKEN_PERMISSIONS
            )
        return self.installation_token(installation_id)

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
    def _project_file(f: dict, patch) -> dict:
        """Project one raw GitHub file record to the platform contract.

        Both list_pull_files and compare_pull_files emit exactly
        {"filename", "patch"} (#1685) — plus, from list_pull_files
        only, "patch_omitted": True on a counted file whose patch
        GitHub withheld (#1218; the worker blocks on it): a
        non-str/empty filename becomes "" (downstream drops it as
        unusable via file_path_key rather than mis-anchoring), a
        non-str patch becomes "".
        """
        filename = f.get("filename")
        return {
            "filename": filename if isinstance(filename, str) and filename else "",
            # A whitespace-only patch carries no hunks (#1382):
            # normalize like a missing one so "" always means unusable.
            "patch": patch if isinstance(patch, str) and patch.strip() else "",
        }

    def _app_api_json(self, path: str):
        """GET an app-level endpoint with the app JWT, not an installation token.

        #1780: GET /app/installations is JWT-only — installation tokens
        are rejected there. Same response cap/deadline as _api_json.
        """
        request = urllib.request.Request(
            f"{GITHUB_API}{path}",
            method="GET",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self._make_jwt()}",
                "X-GitHub-Api-Version": GITHUB_API_VERSION,
            },
        )
        with self._opener.open(request, timeout=self._timeout_s) as response:
            raw = _read_bounded(response, timeout_s=self._timeout_s)
        if not raw:
            return None
        return json.loads(raw)

    def _app_paged_list(
        self,
        base: str,
        *,
        what: str,
        envelope_key: str | None = None,
        installation_id: int | None = None,
    ) -> list[dict]:
        """Paginate a discovery endpoint (100/page, 30-page bound, probe 31).

        Authenticates with the app JWT, or with an installation's token
        when ``installation_id`` is given.

        Any malformed page (non-list, non-dict entry) raises ValueError so
        the worker's reconciliation sweep falls back to its ledger repos.
        Some GitHub endpoints (e.g. installation repositories) wrap the
        page in a ``{"total_count": N, <envelope_key>: [...]}`` object
        instead of a bare array (#1780 Pascal review); ``envelope_key``
        names the wrapped list key. Both shapes are accepted when set.
        """

        def fetch(page: int) -> list[dict]:
            query = urlencode({"per_page": 100, "page": page})
            path = f"{base}?{query}"
            if installation_id is None:
                result = self._app_api_json(path)
            else:
                result = self._api_json("GET", path, installation_id)
            if envelope_key is not None and isinstance(result, dict):
                result = result.get(envelope_key)
            if not isinstance(result, list) or any(
                not isinstance(item, dict) for item in result
            ):
                raise ValueError(f"GitHub returned invalid {what}")
            return result

        items: list[dict] = []
        for page in range(1, _MAX_PAGES + 1):
            page_items = fetch(page)
            items.extend(page_items)
            if len(page_items) < 100:
                return items
        if fetch(_MAX_PAGES + 1):
            raise PageBoundExceeded(
                f"{what} exceed the supported 3000-record page bound"
            )
        return items

    def list_installation_repos(self) -> list[tuple[str, int]]:
        """Every repo the app is installed on, as (full_name, installation_id)
        pairs (#1780).

        Lets the reconciliation sweep reach repos with ZERO ledger history
        (fresh install whose first webhook was lost). GET /app/installations
        with the app JWT, then GET /installation/repositories with each
        installation's own token, both paginated. The JWT cannot list
        repositories: /app/installations/{id}/repositories is a 404.
        Malformed responses raise ValueError.
        """
        installations = self._app_paged_list(
            "/app/installations", what="app installations"
        )
        pairs: list[tuple[str, int]] = []
        seen: set[tuple[str, int]] = set()
        for install in installations:
            installation_id = install.get("id")
            if (
                isinstance(installation_id, bool)
                or not isinstance(installation_id, int)
                or installation_id <= 0
            ):
                raise ValueError("GitHub returned invalid app installations")
            repos = self._app_paged_list(
                "/installation/repositories",
                what="installation repositories",
                envelope_key="repositories",
                installation_id=installation_id,
            )
            for repo in repos:
                full_name = repo.get("full_name")
                if not isinstance(full_name, str) or not full_name.strip():
                    raise ValueError(
                        "GitHub returned invalid installation repositories"
                    )
                pair = (full_name, installation_id)
                if pair not in seen:
                    seen.add(pair)
                    pairs.append(pair)
        return pairs

    def _evict_token(self, installation_id: int, rejected: str) -> None:
        """Drop a cached token only if it is still the rejected one (#308).

        Comparing against `rejected` keeps a concurrent fresh mint from
        being clobbered by the eviction of an older token. The recorded
        fetch failure is cleared too so the retry actually mints rather
        than replaying a failure stamped with the current generation.
        """
        with self._lock:
            cached = self._tokens.get(installation_id)
            if cached is not None and cached[0] == rejected:
                self._tokens.pop(installation_id, None)
                self._token_failures.pop(installation_id, None)
                self._token_generations[installation_id] = (
                    self._token_generations.get(installation_id, 0) + 1
                )

    def _send_authorized(
        self,
        request: urllib.request.Request,
        installation_id: int,
        token: str,
    ) -> bytes:
        """Open an authorized request; on a 401 evict the rejected cached
        token and retry exactly once with a freshly minted one (#308).

        A revoked or permission-changed token that is still time-valid
        otherwise failed every call until natural expiry (~1h). 401 is
        rejected before processing, so one retry is safe; a second 401
        propagates to the caller.
        """
        try:
            with self._opener.open(request, timeout=self._timeout_s) as response:
                return _read_bounded(response, timeout_s=self._timeout_s)
        except urllib.error.HTTPError as exc:
            exc.close()  # #789
            if exc.code != 401:
                raise
        self._evict_token(installation_id, token)
        fresh = self.installation_token(installation_id)
        headers = dict(request.header_items())
        headers["Authorization"] = f"Bearer {fresh}"
        retry = urllib.request.Request(
            request.full_url,
            data=request.data,
            method=request.get_method(),
            headers=headers,
        )
        try:
            with self._opener.open(retry, timeout=self._timeout_s) as response:
                return _read_bounded(response, timeout_s=self._timeout_s)
        except urllib.error.HTTPError as exc:
            exc.close()  # #789
            raise

    def _api_json(
        self,
        method: str,
        path: str,
        installation_id: int,
        payload: dict | None = None,
        accept: str = "application/vnd.github+json",
    ):
        token = self._request_token(method, path, installation_id)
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
        raw = self._send_authorized(request, installation_id, token)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise ValueError("GitHub returned invalid JSON") from exc

    def _api_text(
        self,
        method: str,
        path: str,
        installation_id: int,
        accept: str,
    ) -> str:
        """Bounded text twin of _api_json (the diff media type, #1840).

        Same token, timeout, and 16 MiB read cap; strict UTF-8 decode
        so an undecodable body fails the fetch (and the caller keeps
        the withheld-patch marking) instead of smuggling replacement
        characters into a reviewable patch."""
        token = self.installation_token(installation_id)
        request = urllib.request.Request(
            f"{GITHUB_API}{path}",
            method=method,
            headers={
                "Accept": accept,
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": GITHUB_API_VERSION,
            },
        )
        raw = self._send_authorized(request, installation_id, token)
        return raw.decode("utf-8")

    def _fetch_pull_diff(self, repo: str, number: int, installation_id: int) -> str:
        """The full unified PR diff via the diff media type (#1840):
        GitHub serves patches the files API withheld past its
        per-response diff-size limit here."""
        validate_number(number)
        return self._api_text(
            "GET",
            f"{self._repo_path(repo)}/pulls/{number}",
            installation_id,
            accept="application/vnd.github.diff",
        )

    def _fetch_compare_diff(
        self, repo: str, prev_head_sha: str, head_sha: str, installation_id: int
    ) -> str:
        """The compare diff via the diff media type (#1874), the #1840
        fallback twin for compare_pull_files."""
        return self._api_text(
            "GET",
            f"{self._repo_path(repo)}/compare/{prev_head_sha}...{head_sha}",
            installation_id,
            accept="application/vnd.github.diff",
        )

    @staticmethod
    def _diff_target_path(target: str, prefix: str) -> str:
        """Path from a '+++ b/<path>' / '--- a/<path>' diff header.

        Git C-quotes unusual paths ('"b/sp ace"', octal escapes for
        non-ASCII bytes, \\t/\\n for control characters, #1868); a
        path this cannot reproduce simply misses its files-API row
        and stays patch_omitted (fail-closed in the worker). A
        trailing tab+timestamp after the path is dropped."""
        # Split at the first tab only (#1872, #352): git tab-terminates
        # paths containing a space, and the filename's own
        # leading/trailing spaces are significant -- .strip() would
        # eat a trailing-space name so it never matches its
        # files-API row. CRLF line endings are already stripped from
        # every diff line by _split_diff_patches (#2073), the sole
        # caller, so no trailing-CR strip is needed here.
        target = target.split("\t", 1)[0]
        target = unquote_git_path(target)
        if target.startswith(prefix):
            target = target[len(prefix) :]
        return target

    @classmethod
    def _split_diff_patches(cls, diff: str) -> dict[str, str]:
        """Split a unified PR diff into per-file hunks keyed by path
        (#1840), in the files-API patch shape (first '@@' hunk to the
        next file's 'diff --git' header). Deletions key on the '---'
        path ('+++' is /dev/null); renames key on the '+++' (new)
        path, matching the files-API filename. Sections with no
        hunks (binary/mode-only) yield no entry."""
        patches: dict[str, str] = {}
        path: str | None = None
        fallback: str | None = None
        hunks: list[str] = []

        def flush() -> None:
            key = path if path is not None else fallback
            if key and hunks:
                patches[key] = "\n".join(hunks)

        # Split on \n only (#1882): str.splitlines() also breaks on
        # U+2028/U+2029, VT/FF/NEL, FS/GS/RS, which git emits verbatim
        # inside changed lines — splitting there tears a hunk or a
        # filename header apart.
        lines = diff.split("\n")
        if lines and lines[-1] == "":
            lines.pop()  # trailing-newline artifact, not a body line
        for raw_line in lines:
            line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
            if line.startswith(("diff --git ", "diff --cc ", "diff --combined ")):
                flush()
                path = fallback = None
                hunks = []
                if not line.startswith("diff --git "):
                    # Combined-diff section (#2095): ONE path token, no
                    # a/ b/ pair, so read the fallback from the header
                    # itself (mirrors scripts/review.py parse_unified_diff).
                    parts = line.split(" ", 2)
                    rest = parts[2] if len(parts) >= 3 else ""
                    if rest:
                        fallback = (
                            unquote_git_path(rest)
                            if rest.startswith('"')
                            else rest.strip('"')
                        )
            elif line.startswith("+++ ") and not hunks:
                target = cls._diff_target_path(line[4:], "b/")
                if target != "/dev/null":
                    path = target
            elif line.startswith("--- ") and not hunks:
                target = cls._diff_target_path(line[4:], "a/")
                if target != "/dev/null":
                    fallback = target
            elif line.startswith("@@") or hunks:
                hunks.append(line)
        flush()
        return patches

    def get_pull_request(self, repo: str, number: int, installation_id: int) -> dict:
        """Fetch current PR metadata, including the current head SHA."""
        validate_number(number)
        result = self._api_json(
            "GET", f"{self._repo_path(repo)}/pulls/{number}", installation_id
        )
        if not isinstance(result, dict):
            raise ValueError("GitHub returned an invalid pull-request record")
        return result

    def list_open_pull_requests(
        self,
        repo: str,
        installation_id: int,
        *,
        on_page: Callable[[], None] | None = None,
    ) -> list[dict]:
        """Fetch every open PR (#1772 reconciliation).

        Paginates like list_pull_files (100/page, 30-page bound) and
        probes page 31 so a list of exactly 3000 records succeeds like
        GitLab's; raw GitHub PR records already carry the protocol
        shape ({number, state, draft, head {sha}}) the sweep validates.
        ``on_page`` runs before each page fetch so the worker can enforce
        its pass deadline and refresh its heartbeat mid-listing (#1782).
        """

        def fetch(page: int) -> list[dict]:
            query = urlencode({"state": "open", "per_page": 100, "page": page})
            # Query in the same literal as the path: a bare .../pulls
            # literal is the PR-creation shape the capability boundary
            # bans (#1772 review).
            result = self._api_json(
                "GET", f"{self._repo_path(repo)}/pulls?{query}", installation_id
            )
            if not isinstance(result, list) or any(
                not isinstance(pr, dict) for pr in result
            ):
                raise ValueError("GitHub returned invalid open pull requests")
            return result

        pulls = []
        for page in range(1, _MAX_PAGES + 1):
            if on_page is not None:
                on_page()
            result = fetch(page)
            pulls.extend(result)
            if len(result) < 100:
                return pulls
        # Exactly _MAX_PAGES full pages: only an EMPTY probe page confirms
        # "exactly at the bound"; a partial probe page means >3000 records
        # and must raise instead of overshooting (#1806).
        if on_page is not None:
            on_page()
        if fetch(_MAX_PAGES + 1):
            raise PageBoundExceeded(
                "open pull requests exceed the supported 3000-record page bound"
            )
        return pulls

    def list_pull_files(
        self,
        repo: str,
        number: int,
        installation_id: int,
        skip_globs: tuple[str, ...] = (),
    ) -> list[dict]:
        """Fetch every changed file, failing rather than silently truncating.

        Probes page 31 after 30 full pages so exactly 3000 files succeeds
        (#1966), like list_open_pull_requests: only an EMPTY probe page
        confirms "exactly at the bound"; a partial probe page means
        >3000 files and raises instead of overshooting (#1806, #2039).
        """
        validate_number(number)
        base = f"{self._repo_path(repo)}/pulls/{number}/files"

        def fetch(page: int) -> list[dict]:
            query = urlencode({"per_page": 100, "page": page})
            result = self._api_json("GET", f"{base}?{query}", installation_id)
            if not isinstance(result, list) or any(
                not isinstance(f, dict) for f in result
            ):
                raise ValueError("GitHub returned invalid pull-request files")
            return result

        files = []
        for page in range(1, _MAX_PAGES + 1):
            result = fetch(page)
            # #968: GitHub omits patch (None/missing/empty) not only
            # for binary files but past its per-response diff-size
            # limit, while leaving accurate additions/deletions.
            # Passing it through raw makes the prompt silently skip
            # the file and the review can false-clean APPROVE despite
            # a real change. Mark a counted patchless change
            # patch_omitted (#1218: raising here burned every attempt
            # as transient on a permanent state; the worker blocks
            # deterministically naming the file); legit patchless
            # entries (binary/rename/mode-only) have zero counts and
            # pass unmarked, patch normalized to "". Files the repo's
            # skip_globs exclude are never reviewed, so their withheld
            # patch cannot make the diff incomplete (#186).
            for f in result:
                patch = f.get("patch")
                projected = self._project_file(f, patch)

                def _count(key, _f=f):
                    # #1575: absent counts mean a legitimately
                    # patchless entry (binary/rename/mode-only);
                    # a present but malformed count (float/str/
                    # bool/negative) must fail closed as counted.
                    if key not in _f:
                        return 0
                    v = _f.get(key)
                    if isinstance(v, int) and not isinstance(v, bool) and v == 0:
                        return 0
                    return 1

                counted = _count("additions") + _count("deletions") > 0 and (
                    not path_skipped(f, skip_globs)
                )
                # #1359: a counted change with a non-str/empty filename
                # used to pass through raw, project to "", and silently
                # vanish from the review. Fail closed like a withheld
                # patch (the worker blocks naming <unknown path>).
                filename_invalid = not isinstance(f.get("filename"), str) or not f.get(
                    "filename"
                )
                patch_missing = not isinstance(patch, str) or not patch.strip()
                if counted and (patch_missing or filename_invalid):
                    projected["patch_omitted"] = True
                files.append(projected)
            if len(result) < 100:
                break
        else:
            # Exactly _MAX_PAGES full pages: only an EMPTY probe page
            # confirms "exactly at the bound"; a partial probe page
            # means >3000 files and must raise instead of overshooting
            # (#1806).
            if fetch(_MAX_PAGES + 1):
                raise PageBoundExceeded(
                    "pull request exceeds the supported 3000-file page bound"
                )
        # #1840: a withheld patch (above) is usually just GitHub's
        # per-response diff-size limit, not an unreviewable file —
        # the diff media type still serves the full patch. Fill
        # omitted rows from one bounded fetch; on ANY failure keep
        # the marking and let the worker block deterministically
        # (fail-closed, never a silently incomplete review).
        if any(f.get("patch_omitted") for f in files):
            try:
                patches = self._split_diff_patches(
                    self._fetch_pull_diff(repo, number, installation_id)
                )
            except Exception:  # noqa: BLE001 — fallback only; marking stands
                patches = {}
            for f in files:
                if f.get("patch_omitted") and f["filename"] in patches:
                    f["patch"] = patches[f["filename"]]
                    del f["patch_omitted"]
        return files

    def compare_pull_files(
        self,
        repo: str,
        number: int,
        installation_id: int,
        prev_head_sha: str,
        head_sha: str,
    ) -> list[dict]:
        """Changed files between two pinned heads (incremental diff, #634).

        Uses the compare endpoint; both SHAs are validated hex refs so
        a stored or crafted value cannot wander the URL path.
        """
        validate_number(number)
        for sha in (prev_head_sha, head_sha):
            validate_ref(sha, "compare")
        result = self._api_json(
            "GET",
            f"{self._repo_path(repo)}/compare/{prev_head_sha}...{head_sha}",
            installation_id,
        )
        if not isinstance(result, dict) or not isinstance(result.get("files"), list):
            raise ValueError("GitHub returned an invalid compare record")
        # #745: compare(prev, head) can run backwards after a force-push
        # rewind — status=behind/diverged/identical returns the reverse
        # diff, which the follow-up summary would present as new work.
        # Only a forward comparison (head ahead of prev, merge base at
        # prev) is a valid "changes since last review" increment.
        status = result.get("status")
        if status is not None and status != "ahead":
            raise ValueError(f"GitHub compare is not forward (status={status!r})")
        merge_base = result.get("merge_base_commit")
        if isinstance(merge_base, dict):
            base_sha = merge_base.get("sha")
            if isinstance(base_sha, str) and base_sha and base_sha != prev_head_sha:
                raise ValueError(
                    "GitHub compare is not forward (merge base is not the prior head)"
                )
        # #725: GitHub's compare endpoint silently caps `files` at 300
        # with no truncation flag; `total_files` is the only signal.
        # Returning the partial list would make _update_scope treat it
        # as the authoritative incremental scope and miss every file
        # past the cap. Fail loud so the worker degrades to full-PR
        # scope; an absent/non-int total_files follows the old mapping.
        raw_files = result["files"]
        total_files = result.get("total_files")
        if (
            isinstance(total_files, int)
            and not isinstance(total_files, bool)
            and total_files > len(raw_files)
        ):
            raise ValueError(
                f"GitHub compare result truncated at {len(raw_files)} of "
                f"{total_files} files"
            )
        files = []
        for f in raw_files:
            if not isinstance(f, dict):
                raise ValueError("GitHub returned an invalid compare record")
            filename = f.get("filename")
            if not isinstance(filename, str) or not filename:
                # #1576: a missing/non-string filename was sanitized to
                # "" and silently dropped downstream, shrinking the
                # incremental review scope.
                raise ValueError("GitHub returned an invalid compare record")
            patch = f.get("patch")
            projected = self._project_file(f, patch)
            if not isinstance(patch, str) or not patch.strip():
                # #1331 (the #968 twin — list_pull_files failed closed,
                # compare didn't; #1382: an empty/whitespace patch on a
                # counted change is the same withheld diff): GitHub
                # omits patch not only for
                # binary/rename entries but past its per-response
                # diff-size limit on real text changes, and mapping
                # those to "" makes the prompt skip the file (a
                # false-clean follow-up scope that can annotate
                # findings as addressed). Mark the counted row and let
                # the diff-media fallback below fill it (#1874);
                # legitimately patchless zero-count entries map to "".
                def _count(key, _f=f):
                    # #1575: absent counts mean a legitimately patchless
                    # entry; a present but malformed count (float/str/
                    # bool/negative) must fail closed as counted.
                    if key not in _f:
                        return 0
                    v = _f.get(key)
                    if isinstance(v, int) and not isinstance(v, bool) and v == 0:
                        return 0
                    return 1

                if _count("additions") + _count("deletions") > 0:
                    projected["patch_omitted"] = True
            files.append(projected)
        # #1874: mirror list_pull_files' #1840 recovery — a withheld
        # counted patch is filled from one bounded compare diff fetch.
        # On any failure or a row still missing its patch, raise as
        # before (fail-closed; the worker degrades to no follow-up
        # scope rather than reviewing an incomplete diff).
        if any(f.get("patch_omitted") for f in files):
            try:
                patches = self._split_diff_patches(
                    self._fetch_compare_diff(
                        repo, prev_head_sha, head_sha, installation_id
                    )
                )
            except Exception:  # noqa: BLE001 — fallback only; raise below
                patches = {}
            for f in files:
                if f.get("patch_omitted") and f["filename"] in patches:
                    f["patch"] = patches[f["filename"]]
                    del f["patch_omitted"]
        for f in files:
            if f.get("patch_omitted"):
                raise ValueError(
                    "GitHub omitted patch for a changed text file "
                    f"({f['filename']!r}): additions/deletions > 0 "
                    "with no patch — refusing to review an incomplete compare"
                )
        return files

    def get_file_contents(
        self, repo: str, path: str, ref: str, installation_id: int
    ) -> str | None:
        """Fetch one file's text at a pinned ref for review source context.

        Returns None when the content is unusable for the prompt (not a
        plain file, binary, oversized, or undecodable) or missing (404),
        matching the platform contract and the GitLab adapter (#742).
        Other transport errors propagate; the caller treats context as
        best-effort.
        """
        validate_content_path(path)
        validate_ref(ref)
        try:
            result = self._api_json(
                "GET",
                f"{self._repo_path(repo)}/contents/{quote(path, safe='')}"
                + "?"
                + urlencode({"ref": ref}),
                installation_id,
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
        if not isinstance(result, dict) or result.get("type") != "file":
            return None
        text = decode_file_content(result)
        # #459: a Git-LFS pointer stub is not the file's content.
        if text is None or _is_lfs_pointer(text):
            return None
        return text

    def list_directory(
        self, repo: str, path: str, ref: str, installation_id: int
    ) -> list[str]:
        """List file names directly under a directory at a pinned ref.

        Returns [] for a non-directory response or a missing directory
        (404), matching the platform contract and the GitLab adapter
        (#742); other transport errors propagate so the caller can treat
        the listing as best-effort. Entry names are validated to be plain
        file names — never paths — since callers join them under ``path``.
        """
        validate_content_path(path)
        validate_ref(ref)
        try:
            result = self._api_json(
                "GET",
                f"{self._repo_path(repo)}/contents/{quote(path, safe='')}"
                + "?"
                + urlencode({"ref": ref}),
                installation_id,
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return []
            raise
        if not isinstance(result, list):
            return []
        return plain_names(result, "file")

    def get_issue(self, repo: str, number: int, installation_id: int) -> dict:
        """Fetch one issue (for linked-issue context, issue #19).

        Transport errors (e.g. 404 for a missing issue) propagate; the
        caller treats linked context as best-effort.
        """
        validate_number(number)
        result = self._api_json(
            "GET", f"{self._repo_path(repo)}/issues/{number}", installation_id
        )
        if not isinstance(result, dict):
            raise ValueError("GitHub returned an invalid issue record")
        return result

    def search_code(self, repo: str, query: str, installation_id: int) -> list[dict]:
        """Search code in a repo (GitHub code search API) for #30 context.

        Returns [{path, snippet}] from text_matches fragments, capped
        by the caller. Transport/shape errors propagate ValueError for
        malformed payloads; HTTP errors propagate for the caller to
        treat as best-effort.

        Known limitation (#456): GitHub's code-search endpoint does not
        accept a minted installation access token and the App permission
        model has no grantable scope for it, so calls with this adapter's
        token can 403. Cross-repo context (``linked_repos``) is therefore
        unavailable on GitHub and the worker logs a warning when it
        degrades; the method remains for a future user-token path and for
        adapters/tests that support search.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search query is required")
        # #306: validate the repo like every sibling method before the
        # repo: qualifier is interpolated — an unvalidated string could
        # inject extra search qualifiers (e.g. "user:org") or silently
        # search the wrong repo ("None", non-owner/name strings).
        self._repo_path(repo)
        # #1414: the caller's query was interpolated verbatim into the
        # GitHub search string, so a query containing `repo:`/`user:`/
        # `org:` qualifiers (or a newline starting a new qualifier)
        # widened or redirected the search despite the validated repo=.
        # Build the query from plain search terms only and let the
        # adapter append the one authoritative repo: qualifier.
        # Quoted phrases stay quoted. Quotes that GitHub might pair up
        # differently (an odd one, an escaped one) are dropped, or the
        # repo: qualifier appended below could end up inside a phrase.
        if query.count('"') % 2 or '\\"' in query:
            query = query.replace('"', " ")
        raw_terms = re.findall(r'(?:"[^"]*"|[^\s"])+', query)
        terms = [
            term
            for term in raw_terms
            if term
            and not _SEARCH_QUALIFIER_RE.search(term)
            and not any(ch in term for ch in "\r\n\x00")
        ]
        if not terms:
            raise ValueError("search query is required")
        search_query = " ".join(terms) + f" repo:{repo}"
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
            # #1684: fail closed like every sibling list method — a
            # malformed 200 body must not read as "no matches" and
            # silently strip cross-repo context. The sole caller
            # (_cross_repo_context) already degrades on exception.
            raise ValueError("GitHub returned an invalid code-search record")
        hits = []
        # #1676: enforce on the way in the per_page=10 requested above —
        # a misbehaving/proxied/mocked transport returning 100k items
        # must not materialize 100k hit dicts (the worker uses only [:3]).
        for item in items[:10]:
            if not isinstance(item, dict):
                continue
            path = item.get("path")
            # A hit with no usable path cannot be cited; skip it
            # rather than emitting {"path": ""} into the worker's
            # context budget (#1684).
            if not isinstance(path, str) or not path:
                continue
            snippet = ""
            matches = item.get("text_matches")
            if isinstance(matches, list) and matches and isinstance(matches[0], dict):
                fragment = matches[0].get("fragment")
                snippet = fragment if isinstance(fragment, str) else ""
            hits.append(
                {
                    "path": path[:500],
                    "snippet": snippet[:500],
                }
            )
        return hits

    def list_reviews(self, repo: str, number: int, installation_id: int) -> list[dict]:
        """List all reviews for idempotent recovery after an uncertain POST.

        Probes page 31 after 30 full pages so exactly 3000 reviews
        succeeds (#1966): only an EMPTY probe page confirms "exactly at
        the bound"; a partial probe page means >3000 reviews and raises
        instead of overshooting (#1806, #2039).
        """
        validate_number(number)
        base = f"{self._repo_path(repo)}/pulls/{number}/reviews"

        def fetch(page: int) -> list[dict]:
            query = urlencode({"per_page": 100, "page": page})
            result = self._api_json("GET", f"{base}?{query}", installation_id)
            if not isinstance(result, list) or any(
                not isinstance(r, dict) for r in result
            ):
                raise ValueError("GitHub returned invalid pull-request reviews")
            return result

        reviews = []
        for page in range(1, _MAX_PAGES + 1):
            result = fetch(page)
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
        # Exactly _MAX_PAGES full pages: only an EMPTY probe page
        # confirms "exactly at the bound"; a partial probe page means
        # >3000 reviews and must raise instead of overshooting (#1806).
        if fetch(_MAX_PAGES + 1):
            raise PageBoundExceeded(
                "pull request exceeds the supported 3000-review page bound"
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
        """Submit one review; COMMENT carries inline findings, APPROVE is the clean-PR LGTM."""
        validate_number(number)
        if not isinstance(commit_id, str) or not SHA_RE.fullmatch(commit_id):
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
            if (
                comment.get("side") != "RIGHT"
                or not isinstance(comment.get("body"), str)
                or not comment["body"].strip()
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
        if not isinstance(sha, str) or not SHA_RE.fullmatch(sha):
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
        validate_number(number)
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
        self,
        repo: str,
        number: int,
        installation_id: int,
        *,
        since: str | None = None,
    ) -> list[dict]:
        """List review (inline) comments, incl. reaction summaries.

        Used to poll 👍/👎 counts on Pascal's posted findings into the
        feedback store (GitHub sends no reaction webhooks). Probes page
        31 after 30 full pages so exactly 3000 comments succeeds (#1966):
        only an EMPTY probe page confirms "exactly at the bound"; a
        partial probe page means >3000 comments and raises instead of
        overshooting (#1806, #2039). ``since`` (#369) is forwarded to
        GitHub's own ``since`` filter so feedback polling only fetches
        comments updated since the stored review instead of the whole
        history.
        """
        validate_number(number)
        if since is not None:
            if not isinstance(since, str) or not since.strip():
                raise ValueError("since must be a non-empty ISO-8601 timestamp")
            since = since.strip()
        base = f"{self._repo_path(repo)}/pulls/{number}/comments"

        def fetch(page: int) -> list[dict]:
            params = {"per_page": 100, "page": page}
            if since is not None:
                params["since"] = since
            query = urlencode(params)
            result = self._api_json("GET", f"{base}?{query}", installation_id)
            if not isinstance(result, list) or any(
                not isinstance(c, dict) for c in result
            ):
                raise ValueError("GitHub returned invalid review comments")
            return result

        def _normalize(c: dict) -> dict:
            entry = {
                **c,
                # Normalize body to str (#805, the #700 list_reviews
                # twin): the reaction-feedback poll keys on
                # (path, line, body), so a raw non-string body (a list
                # is unhashable) would crash it outside its guard.
                "body": c.get("body") if isinstance(c.get("body"), str) else "",
            }
            # #457: GitHub returns line=null (with original_line set)
            # for a comment whose diff line went outdated after a later
            # push. Substitute original_line so the reaction-feedback
            # poll's (path, line, body) key still matches stored findings.
            line = c.get("line")
            if not (isinstance(line, int) and not isinstance(line, bool) and line > 0):
                original = c.get("original_line")
                if (
                    isinstance(original, int)
                    and not isinstance(original, bool)
                    and original > 0
                ):
                    entry["line"] = original
            return entry

        comments = []
        for page in range(1, _MAX_PAGES + 1):
            result = fetch(page)
            comments.extend(_normalize(c) for c in result)
            if len(result) < 100:
                return comments
        # Exactly _MAX_PAGES full pages: only an EMPTY probe page
        # confirms "exactly at the bound"; a partial probe page means
        # >3000 comments and must raise instead of overshooting (#1806).
        if fetch(_MAX_PAGES + 1):
            raise PageBoundExceeded(
                "pull request exceeds the supported 3000-comment page bound"
            )
        return comments
