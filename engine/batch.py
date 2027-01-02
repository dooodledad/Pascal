"""OpenRouter Batch API: half-price inference for the cheap-slow tier.

A ``:batch`` model ref (e.g. ``anthropic/claude-haiku-5.5:batch``) cannot
be served by the synchronous chat/completions endpoint — OpenRouter 404s
it (verified live) — it is served by the asynchronous Batch API instead:
``POST /batches`` with a ``requests`` array returns ``202`` and a batch
id, results are polled via ``GET /batches/{id}`` and come back inline
keyed by ``custom_id`` — typically minutes, 24h at the latest, billed at
~50% of the per-token rate. The engine treats a ``:batch`` ref that wins
a group's price ranking exactly like a standard winner: client.chat
resolves targets identically and only branches here AFTER the cost cap,
so an over-cap batch is never submitted.

Never two submissions for one review request — the hard invariant:

- ``custom_id`` IS the response-cache key (engine.cache.cache_key), so
  request identity is the same string the cache already uses.
- Before submitting, a claim file (``data/batch/<key>.json``) is created
  atomically with O_EXCL — cross-process mutual exclusion. A claim with
  a recorded batch_id is adopted (polled), never resubmitted.
- The claim is written BEFORE the POST, recording ``batch_id: null``. If
  the process dies between the POST and recording the id, the batch is
  unfindable (the list endpoint does not expose custom_id — verified
  live), so an unresolved claim is NEVER auto-resubmitted: that one key
  permanently loses batch eligibility (the standard route chain still
  answers it; the orphaned batch, if any, was one tiny inference). The
  error message names the claim file so an operator who knows the POST
  failed can delete it deliberately.
- Definitive synchronous rejections (400/401/403/404/422/429 — nothing
  was created) clear the claim and allow a later resubmit; ambiguous
  failures (transport errors, 5xx) keep it. A batch whose inference
  failed (per-request error, failed/cancelled/expired status) also
  clears — it produced no answer, so a retry is not a repeat. A batch
  whose results were purged (410) keeps the claim: it billed, so
  submitting again WOULD be a repeat.

Completed answers are filed into the response cache under the same key,
so client.chat's member sweep serves them at $0 ever after — including
answers retrieved here after chat() had already fallen through to a
standard route. reconcile() runs at chat() entry and via
``python -m engine.batch`` (cron-able), so a paid answer never rots.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

try:
    import fcntl
except ImportError:  # #2633: fcntl is Unix-only; Windows must still import this module
    fcntl = None  # type: ignore[assignment]

from . import cache, providers
from .safe_repr import bounded_repr, log_safe
from .config import Settings

logger = logging.getLogger(__name__)

_DEFAULT_LEDGER_DIR = Path("data/batch")
# Kept as a module-level name so tests/internal callers can override it
# directly; production resolves through batch_dir() lazily (#217).
LEDGER_DIR = _DEFAULT_LEDGER_DIR


def batch_dir() -> Path:
    """The batch claim ledger directory, resolved lazily per use (#217).

    Claims, the response cache, and reconcile must agree across working
    directories: an explicit REVIEW_BATCH_DIR wins, otherwise the ledger
    is the sibling ``batch`` of the configured review cache dir (which
    itself defaults to cwd-relative ``data/cache`` → ``data/batch``).
    Like cache.cache_dir(), this is resolved at each use rather than at
    import so .env values loaded later still apply.
    """
    if LEDGER_DIR != _DEFAULT_LEDGER_DIR:
        return LEDGER_DIR
    override = (os.environ.get("REVIEW_BATCH_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    return cache.cache_dir().parent / "batch"


# Aged unique *.tmp temp files left by a crashed _record are swept by
# reconcile (#787); fresh ones may belong to an active writer, and a
# unique mkstemp name is never reopened by a later writer (#787 review).
TMP_ORPHAN_AGE_S = 3600.0
POLL_INTERVAL_S = 15.0
_TIMEOUT_S = 30.0
# Diagnostic slice for batch HTTPError bodies (#146): error payloads
# are small JSON messages; anything past this is truncated to None
# by the existing except path rather than buffered whole.
_ERROR_BODY_CAP = 65536
# Success-body cap (#146, reviewer round 1): inline batch results SCALE
# with batch contents (one answer per custom_id), unlike the fixed-size
# catalog/generation JSON the 4 MiB provider cap was sized for — a
# legitimate multi-result body must not become permanently unpollable.
# 32 MiB still bounds retained memory while comfortably fitting any
# Pascal batch (one request each; answers are review-sized JSON).
_MAX_BODY_BYTES = 32 * 1024 * 1024

# Batch statuses that mean the request will never produce an answer.
_FINAL_DEAD = ("failed", "cancelled", "expired")


class BatchError(Exception):
    """The batch route cannot answer this request — fall through the chain."""


class BatchPendingError(Exception):
    """The wait budget expired with the batch still open; the claim is kept."""


class BatchRequestError(BatchError):
    """The batch's inference for this request failed (no answer was
    produced) — the claim is cleared, so one later retry is allowed."""


class _BodyTooLarge(ValueError):
    """A success-path body exceeded _MAX_BODY_BYTES (#1497).

    Raised by _http instead of a bare ValueError so poll() can tell a
    deterministic oversize answer from a transient blip and fail fast
    instead of re-downloading it for the whole wait budget.
    """


def _http(
    method: str, base_url: str, api_key: str, path: str, body: dict | None = None
) -> tuple[int, dict | None]:
    """One Batch API call → (status, parsed body or None).

    Transport failures (URLError, OSError, timeouts) propagate to the
    caller — submit treats them as ambiguous (fate unknown), poll treats
    them as transient blips.
    """
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with providers.open_no_redirect(req, timeout=_TIMEOUT_S) as resp:
            # Bounded reads (#146): the batch body carries inline
            # results, so it gets its own larger cap (_MAX_BODY_BYTES);
            # the error path below is diagnostic only, 64 KiB slice.
            try:
                raw = providers.read_bounded(
                    resp, cap=_MAX_BODY_BYTES, timeout_s=_TIMEOUT_S
                )
            except providers.ContentEncodingError:
                # #1495: an undecodable encoding is deterministic too —
                # let the caller fail fast instead of mislabelling it.
                raise
            except ValueError as e:
                # #1497: a >cap success body is deterministic, not a blip.
                raise _BodyTooLarge(str(e)) from e
            # #1292: an unreadable success body (invalid JSON, deep
            # nesting, huge int) degrades to (status, None) like the
            # HTTPError path below instead of raising raw parse errors.
            try:
                parsed = json.loads(raw) if raw else None
            except (ValueError, RecursionError):
                parsed = None
            if not isinstance(parsed, dict):
                # A valid-JSON non-object body (e.g. a deep array that the
                # C decoder accepted under a raised recursion limit) is
                # just as unusable as a parse error: callers expect a
                # dict or None (#1292).
                parsed = None
            return resp.status, parsed
    except urllib.error.HTTPError as e:
        try:
            try:
                return e.code, json.loads(
                    providers.read_bounded(e, cap=_ERROR_BODY_CAP, timeout_s=_TIMEOUT_S)
                )
            except Exception:  # noqa: BLE001 — unreadable/oversized error body
                return e.code, None
        finally:
            # #789: open() raised before any with-block; close the error
            # response body so the socket is released now, not at GC.
            e.close()


def _batch_of(body) -> dict:
    """The batch object, whether wrapped in ``data`` or at the top level."""
    if isinstance(body, dict):
        inner = body.get("data")
        if isinstance(inner, dict):
            return inner
    return body if isinstance(body, dict) else {}


def _status_of(status: int, body) -> str | None:
    """The batch's status string, or None when unreadable/not-yet-ready.

    None covers the observed transient right after submit (an error body
    before the batch is readable) and any unexpected shape — the poller
    retries until the deadline; only statuses are definitive.
    """
    s = _batch_of(body).get("status")
    return s if isinstance(s, str) else None


def _claim_path(key: str) -> Path:
    return batch_dir() / f"{key}.json"


def _batch_path(batch_id: object) -> str:
    """URL path for one batch, with the id quoted as a single segment (#282).

    A corrupt or planted claim's ``../../generation?id=...`` must not escape
    ``/batches/``. Dots are encoded too, so that nothing on the way can
    collapse a ``..`` segment.
    """
    segment = urllib.parse.quote(str(batch_id), safe="")
    return "/batches/" + segment.replace(".", "%2E")


# A claimant creates its file and writes it straight after, so a file that
# still does not parse after this long was left by a crash.
_TORN_CLAIM_AGE_S = 600.0


def _clear_torn_claim(path: Path) -> None:
    """Remove an unreadable claim that no live claimant can be writing (#428).

    It names no batch, so keeping it would make every call for the key
    stand down forever. A fresh one is left alone: its owner may be between
    the O_EXCL create and the write. An mtime can only be compared with the
    wall clock; that write takes milliseconds, so the clock would have to
    jump ten minutes within them to mislead this.
    """
    try:
        if time.time() - path.stat().st_mtime >= _TORN_CLAIM_AGE_S:
            path.unlink()
            logger.warning("batch claim %s was torn — cleared it", path.name)
    except OSError:
        pass


def _owner_path(key: str) -> Path:
    return batch_dir() / "owners" / f"{key}.owner"


def _record_cached_owner(key: str, owner: str) -> None:
    """Remember which (base_url, pin) produced a cached batch answer (#1540).

    The batch key is pin-independent so a pin flip cannot double-bill,
    but the cached answer still belongs to the provider that ran it. The
    claim is cleared once the answer is filed, so this sidecar keeps the
    ownership check available to later sweeps."""
    path = _owner_path(key)
    # Unique per writer: a reconcile sweep and a call() may record the same
    # key at once.
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            tmp.write_text(owner, encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    except OSError as e:
        logger.warning("batch owner record failed for %s (%s)", key, e)


def _read_cached_owner(key: str) -> str | None:
    # #3156: a plain read_text leaks UnicodeDecodeError (a ValueError, not an
    # OSError) and blocks forever on a FIFO planted at the sidecar path.
    # read_regular_text opens O_NONBLOCK, fstat-checks S_ISREG and returns
    # None for missing, non-regular or non-UTF-8 entries; callers already
    # treat None as "no recorded owner" and fail closed.
    return cache.read_regular_text(_owner_path(key))


def cached_owner_allows(key: str, base_url: str, provider_only) -> bool:
    """True when the cached batch answer at `key` may serve this caller (#1540).

    A pin flip keeps the pin-independent key, so without this gate the
    member sweep would hand a caller pinned to provider B an answer that
    provider A produced (bypassing the #983 cross-pin refusal). Entries
    with no owner record are treated as unpinned-only."""
    recorded = _read_cached_owner(key)
    expected = _owner_identity(base_url, provider_only)
    if recorded is None:
        return expected.endswith("|")
    return recorded == expected


# A claim file holding valid JSON that is not an object (#172), as opposed
# to a missing or unreadable one (None).
_CORRUPT_CLAIM = object()


def _read_claim(key: str) -> dict | object | None:
    path = _claim_path(key)
    # #1590: never block on a non-regular file (FIFO, device); the
    # O_NONBLOCK open + fstat S_ISREG in cache.read_regular_text closes
    # the check-then-open race of Path.is_file() + read_text().
    text = cache.read_regular_text(path)
    if text is None:
        return None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        # #688: deeply nested JSON raises RecursionError (not ValueError);
        # treat it as an unreadable claim so call() stands down instead of
        # raising a raw RecursionError that escapes the BatchError contract.
        _clear_torn_claim(path)
        return None
    # #688 residual: a claim file must hold a JSON object, or claim.get(...)
    # escapes the BatchError contract as an AttributeError.
    if not isinstance(data, dict):
        _clear_torn_claim(path)
        return _CORRUPT_CLAIM
    return data


# #461: reconcile() runs at every chat() entry (and per route / per file),
# so re-reading and re-parsing every claim file each pass is a local tax
# that grows with ledger age. Parse results are memoized by stat identity
# (dev, ino, size, mtime_ns, ctime_ns): claim files are only written via
# O_EXCL create or os.replace (_record), so any real change gets a new
# identity and re-parses; untouched claims cost one stat per pass.
_CLAIM_PARSE_CACHE: dict[str, tuple[tuple[int, ...], object]] = {}
# Distinguishes an unreadable/unparseable claim file from valid JSON null
# so non-dict claim handling stays the caller's existing contract.
_UNREADABLE_CLAIM = object()
# Read fine but is not JSON; cleared once it is too old to be mid-write (#428).
_TORN_CLAIM = object()


def _claim_identity(path: Path) -> tuple[int, ...] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _parsed_claim(path: Path) -> object:
    """Claim JSON for a ledger file, memoized on its stat identity (#461)."""
    # Absolute, so it already includes the ledger directory. A replaced file,
    # or a symlink pointed at another one, has a new stat identity (stat()
    # follows links, and ctime covers a reused inode) and re-parses.
    cache_key = os.path.abspath(path)
    identity = _claim_identity(path)
    if identity is None:
        _CLAIM_PARSE_CACHE.pop(cache_key, None)
        return _UNREADABLE_CLAIM
    cached = _CLAIM_PARSE_CACHE.get(cache_key)
    if cached is not None and cached[0] == identity:
        return cached[1]
    # #1590: skip a non-regular entry (FIFO) without blocking;
    # read_regular_text opens O_NONBLOCK and fstat-checks S_ISREG
    # so a swap after the directory listing cannot wedge chat().
    text = cache.read_regular_text(path)
    if text is None:
        # Transient read failure (EMFILE/EIO/EACCES blip) must NOT be
        # memoized (#461 review): a write-once claim's stat identity
        # never changes, so one failed read would make it permanently
        # skippable for the life of the process.
        return _UNREADABLE_CLAIM
    try:
        claim = json.loads(text)
    except (ValueError, RecursionError):
        # Unparseable content (including a 0-byte file, #428) is stable
        # for this write-once file — safe to memoize. #688: deeply nested
        # JSON raises RecursionError, which must not abort the pass.
        logger.warning("batch reconcile: ignoring unreadable claim %s", path.name)
        claim = _TORN_CLAIM
    _CLAIM_PARSE_CACHE[cache_key] = (identity, claim)
    return claim


def _describe(value: object) -> str:
    """A short repr, so a huge int does not put 400 digits in the message.

    Shares engine.safe_repr.bounded_repr (#2048) with executor._describe
    (#1902): repr() raises instead of printing for an int past
    int_max_str_digits or deeply nested containers, and a refusal message
    must stay inside the documented BatchError family.
    """
    return bounded_repr(value, limit=40, fallback="<unrepresentable value>")


def _fsync_dir(directory: Path) -> None:
    """Best-effort directory fsync so a create/rename is durable (#1002)."""
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _owner_identity(base_url: str, provider_only) -> str:
    """Owner identity stored on a claim (#983).

    A claim created under one (base_url, provider pin) must not be
    silently adopted by a caller pinned to a different provider — the
    adoption would submit/poll under the wrong bill. Empty pin is a
    distinct identity from a pinned claim."""
    items = provider_only or ()
    if any(not isinstance(p, str) for p in items):
        raise TypeError("provider_only elements must be strings")
    pin = ",".join(items)
    return f"{base_url}|{pin}"


def _create_claim(key: str, owner: str = "") -> bool:
    """Atomically claim the key for a submission. False if already claimed.

    O_EXCL makes the create cross-process safe: exactly one caller ever
    submits for a key; every other caller adopts or stands down.
    """
    path = _claim_path(key)
    ledger = path.parent
    try:
        # #484: the claim holds the prompt's custom_id/batch_id; keep
        # the ledger directory and newly created claim file private.
        ledger.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError as exc:
        raise BatchError(f"failed to create batch claim for {key}: {exc}") from exc
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    except OSError as exc:
        raise BatchError(f"failed to create batch claim for {key}: {exc}") from exc
    fd_owned = True
    try:
        f = os.fdopen(fd, "w")
        fd_owned = False
        with f:
            f.write(
                json.dumps(
                    {
                        "custom_id": key,
                        "batch_id": None,
                        "created_at": time.time(),
                        "owner": owner,
                    }
                )
            )
            f.flush()
            os.fsync(f.fileno())
        _fsync_dir(ledger)
    except OSError as exc:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            path.unlink()
        except OSError:
            pass
        raise BatchError(f"failed to create batch claim for {key}: {exc}") from exc
    return True


def _record(key: str, batch_id: str, owner: str = "") -> None:
    """Record the batch id on OUR claim (atomic replace; the claimant is
    the only writer, and only between create and submit)."""
    # #787 review: a unique per-write temp name plus an exclusive flock
    # held from creation until replace. reconcile's aged sweep only
    # removes files it can lock non-blockingly, so even a writer paused
    # for over an hour keeps its temp file.
    path = _claim_path(key)
    ledger = path.parent
    fd, tmp_name = tempfile.mkstemp(prefix=f"{path.stem}-", suffix=".tmp", dir=ledger)
    tmp = Path(tmp_name)
    try:
        try:
            f = os.fdopen(fd, "w")
        except BaseException:
            os.close(fd)
            raise
        with f:
            # Lock inside the cleanup scope: if acquisition fails, the
            # with-block closes the descriptor and finally unlinks tmp.
            # On Windows there is no fcntl; the lock is defense-in-depth
            # only (#2633: the 1h age bound and unique mkstemp names still
            # keep fresh temp files safe).
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.write(
                json.dumps(
                    {
                        "custom_id": key,
                        "batch_id": batch_id,
                        "created_at": time.time(),
                        "owner": owner,
                    }
                )
            )
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
    finally:
        # #787: never leak a temp file on a failed write/replace.
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
    _fsync_dir(ledger)


def _clear(key: str, expect_batch_id: str | None = None) -> None:
    """Drop OUR claim file, never a fresh one for the same key (#637).

    The claim is the never-two-submissions invariant, so a clear must
    prove it is still the claim the caller worked on: re-read the file
    and unlink only when its ``batch_id`` equals ``expect_batch_id``
    (None for a claim this caller just created and never recorded). A
    slow reconcile poll of b1 that returns after another caller cleared
    the key and re-claimed it with b2 must not delete b2's claim — the
    next call() would then CREATE + POST a second billed batch.

    FS faults are logged, never raised (#657): a stuck claim is
    recoverable by reconcile (which drops claims whose answer is already
    cached), whereas a raw OSError escaping call() mid-completion would
    discard a filed answer and trigger a second synchronous spend on
    fallthrough.
    """
    path = _claim_path(key)
    # #3169: same non-blocking reader as the sibling readers (#1590): a
    # FIFO swapped in since the claim was read would block read_text()
    # forever. None is "cannot prove it is ours", so keep the file.
    text = cache.read_regular_text(path)
    if text is None:
        return
    try:
        claim = json.loads(text)
    except (ValueError, RecursionError):
        # Unreadable/corrupt claim (deeply nested JSON raises
        # RecursionError, #3169): we cannot prove it is ours, and
        # deleting blind is the very race this guards (reconcile skips
        # corrupt files too).
        return
    if not isinstance(claim, dict) or claim.get("batch_id") != expect_batch_id:
        logger.info(
            "batch claim clear skipped for %s — claim now holds %s, not %s",
            key,
            _describe(
                (claim or {}).get("batch_id") if isinstance(claim, dict) else None
            ),
            _describe(expect_batch_id),
        )
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning(
            "batch claim clear failed for %s (%s) — claim kept; reconcile will retry",
            key,
            log_safe(e),
        )


def _tombstone(key: str, claim: dict | None = None) -> None:
    """Mark a purged (410) claim dead in place, keeping the file (#179).

    The claim must stay so the never-resubmit invariant holds (the batch
    billed), but re-polling a 410 on every reconcile/chat pass grows
    without bound as the ledger ages. Record ``dead: true`` atomically;
    reconcile and call() skip dead claims without an HTTP poll. FS faults
    are logged and never raised: the claim stays, and the next pass
    retries the tombstone.
    """
    current = claim if isinstance(claim, dict) else _read_claim(key)
    data = dict(current) if isinstance(current, dict) else {}
    data.setdefault("custom_id", key)
    data["dead"] = True
    data["dead_at"] = time.time()
    try:
        LEDGER_DIR.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f"{_claim_path(key).stem}-", suffix=".tmp", dir=LEDGER_DIR
        )
        tmp = Path(tmp_name)
        try:
            try:
                f = os.fdopen(fd, "w")
            except BaseException:
                os.close(fd)
                raise
            with f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                f.write(json.dumps(data))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, _claim_path(key))
        finally:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
        _fsync_dir(LEDGER_DIR)
    except OSError as e:
        logger.warning(
            "batch claim tombstone failed for %s (%s) — next pass will retry",
            key,
            e,
        )


def _safe_id(value) -> str:
    """str() for a batch/custom id that cannot escape BatchError (#1952)."""
    try:
        return str(value)
    except (ValueError, RecursionError):
        return "<unrepresentable id>"


def _extract(body, batch_id: str, custom_id: str) -> str:
    """The assistant content for ``custom_id`` from a completed batch.

    BatchRequestError → the request ran and failed (claim clears, one
    retry allowed); plain BatchError → the completed batch has no result
    for us at all, a state that must not trigger a resubmit (claim kept).
    """
    batch_label = _safe_id(batch_id)
    custom_label = _safe_id(custom_id)
    results = _batch_of(body).get("results")
    # A malformed result set cannot establish whether an answer was billed.
    # Keep the claim and let reconciliation continue with the next batch.
    if not isinstance(results, list):
        results = []
    for r in results:
        if not isinstance(r, dict) or r.get("custom_id") != custom_id:
            continue
        if r.get("error"):
            try:
                detail = str(r["error"])
            except (ValueError, RecursionError):
                # A digit-limit int (or deep value) must not escape the
                # BatchError family its callers guard (#1899).
                detail = "<unrepresentable error>"
            raise BatchRequestError(f"batch {batch_label} request failed: {detail}")
        response = r.get("response")
        inner = response.get("body") if isinstance(response, dict) else None
        if not isinstance(inner, dict):
            raise BatchRequestError(
                f"batch {batch_label} returned a malformed response body "
                f"for {custom_label}"
            )
        choices = inner.get("choices")
        if not isinstance(choices, list) or not choices:
            raise BatchRequestError(
                f"batch {batch_label} returned no choices for {custom_label}"
            )
        choice = choices[0]
        if not isinstance(choice, dict):
            raise BatchRequestError(
                f"batch {batch_label} returned a malformed choice for {custom_label}"
            )
        # A length-truncated completion is a partial answer, never a
        # successful one (#1034): caching it would serve cut-off review
        # JSON from the ordinary cache forever. Plain BatchError keeps
        # the claim (the batch billed for this answer; a resubmit would
        # duplicate the spend) — reconcile retries next pass and the
        # caller falls through to the synchronous route.
        finish_reason = choice.get("finish_reason")
        if finish_reason == "length":
            raise BatchError(
                f"batch {batch_label} answer for {custom_label} was truncated "
                f"(finish_reason=length) — not cached; claim kept"
            )
        if finish_reason == "content_filter":
            # A filtered answer is not a clean review: caching "" would
            # pin a false-clean result to the key forever (#1536). Like
            # length, plain BatchError keeps the claim (the batch billed).
            raise BatchError(
                f"batch {batch_label} answer for {custom_label} was filtered "
                f"(finish_reason=content_filter) — not cached; claim kept"
            )
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            # `-> str` is a promise: an int or a list cached a payload that
            # cache.read then refuses, and broke the reviewer's parsers (#1293).
            raise BatchRequestError(
                f"batch {batch_label} returned no text content for {custom_label}"
            )
        if not content.strip():
            # An empty or whitespace-only answer is never a successful
            # review: caching "" (or "\n") served false-clean [] forever
            # for that key (#1536). Match the legacy client's
            # `not content.strip()` guard. Keep the claim like the other
            # completed-but-unusable shapes.
            raise BatchError(
                f"batch {batch_label} returned empty content for {custom_label} "
                f"— not cached; claim kept"
            )
        return content
    raise BatchError(f"completed batch {batch_label} has no result for {custom_label}")


def _owned_cached(custom_id: str, owner: str) -> str | None:
    """Cached answer for `custom_id`, refusing one owned by another pin (#1540)."""
    cached = cache.read(custom_id)
    if cached is None:
        return None
    recorded = _read_cached_owner(custom_id)
    if recorded is not None:
        if recorded != owner:
            raise BatchError(
                f"batch answer for {custom_id} belongs to {_describe(recorded)}, "
                f"not {_describe(owner)} — refusing cross-pin reuse; delete "
                f"{_owner_path(custom_id)} and {_claim_path(custom_id)} to reset "
                "if intended"
            )
        return cached
    if owner.endswith("|"):
        return cached
    raise BatchError(
        f"batch answer for {custom_id} has no recorded provider owner, not "
        f"{_describe(owner)} — refusing cross-pin reuse; delete "
        f"{_claim_path(custom_id)} to reset if intended"
    )


def call(
    base_url: str,
    api_key: str,
    model: str,
    custom_id: str,
    request_body: dict,
    provider_only: list[str] | None = None,
    wait_s: float = 1800.0,
) -> str:
    """Answer one request through the Batch API, durably and idempotently.

    Adopts an open claim for ``custom_id`` (never resubmits one), submits
    with the claim recorded first, polls until the batch is final or the
    wait budget expires, files the answer into the response cache, and
    returns it. BatchPendingError keeps the claim — a later reconcile()
    files the answer — while BatchError means this route should fall
    through to the next standard route.

    The batch-level model is the BASE slug (the ``:batch`` suffix selects
    the endpoint variant; verified live). ``request_body`` follows the
    chat-completions shape; it must NOT set ``model`` (it inherits the
    batch-level value) or ``stream`` (rejected in batch).
    """
    # #284: validate the wait budget before any claim/HTTP work. NaN/inf
    # never expire the poll deadline (status always in_progress) and a
    # negative wait was accepted; mirror providers._validate_deadline.
    wait_s = providers._validate_deadline(wait_s, "wait_s")
    # Reject str/bytes pins before iteration (#865): list("Slug")
    # would submit the pin char-by-char. Fail before any submit.
    if isinstance(provider_only, (str, bytes)):
        raise TypeError(
            "provider_only must be a sequence of provider slugs, not a string"
        )
    if provider_only is not None:
        provider_only = list(provider_only)
        if any(not isinstance(p, str) for p in provider_only):
            raise TypeError("provider_only elements must be strings")
    owner = _owner_identity(base_url, provider_only)
    cached = _owned_cached(custom_id, owner)
    if cached is not None:
        return cached
    claim = _read_claim(custom_id)
    if claim is _CORRUPT_CLAIM:
        # #172: valid JSON that is not an object (scalar/list/null, partial
        # or corrupt write) must not crash on .get(); treat it like an
        # unresolved claim and never resubmit.
        raise BatchError(
            f"unresolved batch claim for {custom_id} — the claim file is "
            f"corrupt (not a JSON object); refusing to resubmit. Delete "
            f"{_claim_path(custom_id)} to reset if you know it failed."
        )
    if claim is not None and claim.get("owner") not in (None, owner):
        # #983: a claim made under a different provider pin/base_url
        # must not be adopted — polling it would bill the wrong route.
        raise BatchError(
            f"batch claim for {custom_id} belongs to {_describe(claim.get('owner'))}, "
            f"not {_describe(owner)} — refusing cross-pin adoption; delete "
            f"{_claim_path(custom_id)} to reset if intended"
        )
    if claim is not None and claim.get("dead") is True:
        # #179: a purged (410) claim was tombstoned in place. Keep the
        # file (the batch billed — never resubmit) but never poll it
        # again; it can never produce an answer.
        raise BatchError(f"batch {claim.get('batch_id')} results are gone (410)")
    if claim is not None and not claim.get("batch_id"):
        # Unresolved crash window (or a concurrent claimant mid-submit):
        # the fate of a previous POST may be unknown, and the list
        # endpoint cannot find it — never resubmit. The chain answers.
        raise BatchError(
            f"unresolved batch claim for {custom_id} — a previous submit's "
            f"fate is unknown; refusing to resubmit. Delete "
            f"{_claim_path(custom_id)} to reset if you know it failed."
        )
    batch_id = (claim or {}).get("batch_id")
    if batch_id is None:
        if not isinstance(model, str):
            raise TypeError("model must be a string")
        # Field order is load-bearing: the API stream-parses and rejects
        # a body whose `requests` array appears before endpoint/model.
        payload: dict = {
            "endpoint": "/v1/chat/completions",
            "model": model.split(":", 1)[0],
        }
        if provider_only:
            # allow_fallbacks:false keeps the batch on the submit-time
            # provider: without it a capacity rejection silently moves
            # the batch to the next cheapest provider at THAT provider's
            # price — a different bill than the one that won the ranking.
            payload["provider"] = {
                "only": list(provider_only),
                "allow_fallbacks": False,
            }
        payload["requests"] = [{"custom_id": custom_id, "body": request_body}]
        # A local encoding error cannot have sent a request. Reject it
        # before reserving the key; transport failures still keep the claim.
        try:
            json.dumps(payload)
        except (TypeError, ValueError, RecursionError) as e:
            raise BatchError(f"invalid batch request payload: {e}") from e
        if not _create_claim(custom_id, owner):
            cached = _owned_cached(custom_id, owner)
            if cached is not None:
                return cached
            raise BatchError(
                f"another process just claimed {custom_id} — standing down"
            )
        # Another caller may have finished and filed this request after our
        # initial cache read but before we acquired the now-cleared claim.
        cached = _owned_cached(custom_id, owner)
        if cached is not None:
            _clear(custom_id)
            return cached
        try:
            status, body = _http("POST", base_url, api_key, "/batches", payload)
        except Exception as e:  # noqa: BLE001 — ambiguous fate: claim kept
            raise BatchError(f"batch submit failed ambiguously: {e}") from e
        if status in (400, 401, 403, 404, 422, 429):
            # Definitive synchronous rejection — nothing was persisted.
            # 429 belongs here too (#2219): the rate limiter refused the
            # submit before any batch existed, so keeping the null-id claim
            # would poison the key forever for no uncertainty to protect.
            # 401/403 (#343) likewise reject before any batch is created
            # (auth-before-handler); a bad/rotated-key window must not
            # permanently burn batch eligibility for every key it touched.
            _clear(custom_id)
            raise BatchError(
                f"batch submit rejected (HTTP {status}): {json.dumps(body)[:200]}"
            )
        batch_id = _batch_of(body).get("id") if body else None
        # #423: record the stripped id; a padded one would be interpolated
        # into the batch URL with whitespace.
        if isinstance(batch_id, str):
            batch_id = batch_id.strip()
        # A non-empty string id is the documented shape; positive numeric
        # ids were accepted by the old truthiness check on 202 and must
        # stay accepted (Pascal review: providers/gateways return them).
        usable_id = (isinstance(batch_id, str) and bool(batch_id)) or (
            isinstance(batch_id, int)
            and not isinstance(batch_id, bool)
            and batch_id > 0
        )
        if status not in (200, 201, 202) or not usable_id:
            # 200/201 are OR-compatible acceptances of a created batch
            # (#1537): accept them when a usable string id was returned,
            # record and poll it as with 202. Other statuses, or a body
            # without a usable string id, may still have created a batch
            # — keep the claim and let the chain answer this request.
            # Include any returned id so an operator can recover the
            # created batch without resubmitting.
            detail = (
                f" (returned id: {_safe_id(batch_id)[:200]})"
                if batch_id is not None
                else ""
            )
            raise BatchError(
                f"batch submit returned HTTP {status} without a usable id{detail}"
            )
        try:
            _record(custom_id, batch_id, owner)
        except OSError as e:
            # The submit SUCCEEDED (2xx) — this id is the only handle
            # to a billed batch. Log it at error level and carry it
            # in the ambiguous-fate BatchError so it survives even if
            # logs are lost (#657). The claim file stays with a null
            # batch_id: do NOT delete+resubmit (that duplicates the
            # billed batch); recover the handle from the log/message.
            logger.error(
                "batch %s submitted for %s but recording it failed "
                "(%s) — recover via this id; do not resubmit",
                batch_id,
                custom_id,
                log_safe(e),
            )
            raise BatchError(
                f"batch {batch_id} submitted for {custom_id} but "
                f"recording it failed ({e}); claim kept with null id "
                f"— recover via batch id {batch_id}, do not "
                f"delete+resubmit"
            ) from e
        logger.info("batch %s submitted for %s via %s", batch_id, custom_id, model)

    deadline = time.monotonic() + wait_s
    while True:
        try:
            status, body = _http("GET", base_url, api_key, _batch_path(batch_id))
        except _BodyTooLarge as e:
            # #1497: retrying the same oversize body cannot shrink it —
            # fail this route rather than re-downloading for the whole
            # wait budget. Claim is kept (the batch exists and billed).
            raise BatchError(
                f"batch {batch_id} response exceeds the size cap: {e}"
            ) from e
        except providers.ContentEncodingError as e:
            # #1495: the same undecodable body will not change on re-poll.
            raise BatchError(
                f"batch {batch_id} response could not be decoded: {e}"
            ) from e
        except Exception as e:  # noqa: BLE001 — poll blips are transient
            logger.warning(
                "batch %s poll failed (%s) — retrying", batch_id, log_safe(e)
            )
            status, body = 0, None  # 0 is never a real status
        if status in (401, 403):
            # #170: an auth rejection is definitive — retrying this poll
            # cannot succeed. Fail the route now instead of looping for
            # the whole wait budget; keep the claim because the batch
            # may exist and have billed.
            raise BatchError(
                f"batch {batch_id} poll rejected (HTTP {status}) — claim kept"
            )
        if status == 410:
            # Results purged after retention: the batch billed, so a
            # resubmit would be a repeat — keep the claim, tombstoned so
            # later passes stop polling it (#179).
            _tombstone(custom_id, claim)
            raise BatchError(f"batch {batch_id} results are gone (410)")
        s = _status_of(status, body)
        if s == "completed":
            try:
                content = _extract(body, batch_id, custom_id)
            except BatchRequestError:
                _clear(custom_id, batch_id)  # no answer produced — retry ok
                raise
            # #2113: only clear the claim when the answer was actually
            # persisted — a silently skipped write (unusable cache dir)
            # must keep the claim so the next call adopts this batch
            # instead of billing a second one. #670: a transient cache
            # OSError must not escape into route fallthrough (a second
            # billed call for an already-paid answer) — log, keep the
            # claim for reconcile, and still return the extracted answer.
            try:
                written = cache.write(custom_id, content)
            except OSError as e:
                logger.warning(
                    "batch %s answered %s but the response cache write failed "
                    "(%s) — claim kept; reconcile will retry",
                    batch_id,
                    custom_id,
                    e,
                )
                return content
            if written:
                _record_cached_owner(custom_id, owner)
                _clear(custom_id, batch_id)
            else:
                logger.warning(
                    "batch %s answered %s but the response cache write was "
                    "skipped — claim kept; reconcile will retry",
                    batch_id,
                    custom_id,
                )
            return content
        if s in _FINAL_DEAD:
            _clear(custom_id, batch_id)  # no answer will ever come
            raise BatchError(f"batch {batch_id} {s}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BatchPendingError(
                f"batch {batch_id} still open after {wait_s}s — claim kept; "
                f"a later reconcile files the answer when it lands"
            )
        # #242: never sleep past the wait budget — a small wait_s was
        # overshot by a full POLL_INTERVAL_S (15s). Once that sleep
        # lands at the deadline, fail without firing an extra poll.
        time.sleep(min(POLL_INTERVAL_S, remaining))
        if time.monotonic() >= deadline:
            raise BatchPendingError(
                f"batch {batch_id} still open after {wait_s}s — claim kept; "
                f"a later reconcile files the answer when it lands"
            )


def reconcile(base_url: str, api_key: str) -> list[str]:
    """Poll every open claim once; file completed answers into the cache.

    Returns the custom_ids filed this pass. Unresolved claims (no batch
    id) are skipped — never resubmitted. A claim whose answer is already
    cached is dropped. Runs at chat() entry (answers land before the
    member sweep can use them) and via ``python -m engine.batch``.

    Only ``*.json`` claims are scanned: ``_record`` writes its temp file
    as ``<key>.tmp``, which the glob excludes and which is never adopted
    (#1918). Aged ``*.tmp`` orphans left by a crashed process are swept
    here (#787).
    """
    filed = []
    ledger = batch_dir()
    ledger.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for p in sorted(ledger.glob("*.tmp")):
        try:
            if now - p.stat().st_mtime <= TMP_ORPHAN_AGE_S:
                continue
            if fcntl is None:
                # #2633 review: Windows refuses unlink while a handle to
                # the file is open, so close before removing; an active
                # _record's own temp file fails with PermissionError and
                # the OSError guard below skips it to the next sweep.
                os.unlink(p)
                continue
            # #787 review: an active _record holds LOCK_EX on its temp
            # file until replace, even if paused past the age bound.
            with p.open("rb") as f:
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                os.unlink(p)
        except OSError:
            continue
    claim_paths = sorted(ledger.glob("*.json"))
    for p in claim_paths:
        claim = _parsed_claim(p)
        if claim is _UNREADABLE_CLAIM:
            continue
        if claim is _TORN_CLAIM:
            _clear_torn_claim(p)
            continue
        if not isinstance(claim, dict):
            # #1292: a valid-JSON non-dict claim must not abort the pass.
            logger.warning("batch reconcile: ignoring non-object claim %s", p.name)
            _clear_torn_claim(p)
            continue
        # #424: the filename stem is the claim's identity (and the cache
        # key). An internal custom_id that disagrees is corrupt — skip it
        # rather than clearing/fileing a different key's claim.
        key = p.stem
        if claim.get("custom_id") != key:
            logger.warning(
                "batch claim %s has mismatched custom_id %r — skipped",
                p.name,
                _describe(claim.get("custom_id")),
            )
            continue
        batch_id = claim.get("batch_id")
        if not key or not batch_id:
            continue
        if not cache.is_cache_key(key):
            # #1296: cache.write raises for a non-40-hex key, and a claim
            # file is operator-writable storage — a corrupt claim must not
            # crash the whole sweep (every later claim stays unpolled).
            logger.warning("batch claim %s has a non-cache-key stem — skipped", p.name)
            continue
        owner = claim.get("owner")
        # #1352: a well-formed claim with a non-str owner (123/True/[]/…)
        # crashed the whole pass on .split; skip it like another route's
        # claim instead of wedging reconcile forever.
        if owner is not None and (
            not isinstance(owner, str) or owner.split("|", 1)[0] != base_url
        ):
            continue  # #983: another route's batch — its reconcile owns it
        if cache.read(key) is not None:
            _clear(key, batch_id)  # already filed — drop the claim
            continue
        if claim.get("dead") is True:
            # #179: a purged (410) claim tombstoned earlier can never
            # produce an answer; skip the poll forever.
            continue
        try:
            status, body = _http("GET", base_url, api_key, _batch_path(batch_id))
        except (_BodyTooLarge, providers.ContentEncodingError) as e:
            # #3170: like call()'s poll, these are deterministic — the
            # same oversize/undecodable body cannot shrink or change, so
            # re-downloading it every pass is pure waste. Tombstone the
            # claim (the batch billed; the file stays so it is never
            # resubmitted) and stop polling it, like the 410 arm below.
            logger.warning(
                "batch %s response unusable (%s) — claim tombstoned",
                batch_id,
                log_safe(e),
            )
            _tombstone(key, claim)
            continue
        except Exception as e:  # noqa: BLE001 — next pass retries
            logger.warning(
                "batch reconcile poll failed for %s (%s)", batch_id, log_safe(e)
            )
            continue
        if status in (401, 403):
            # #170: auth rejection is definitive for this pass; leave the
            # claim in place (the batch may have billed) and stop polling.
            logger.warning(
                "batch %s poll rejected (HTTP %s) — claim kept", batch_id, status
            )
            continue
        if status == 410:
            logger.warning(
                "batch %s results are gone (410) — claim tombstoned", batch_id
            )
            _tombstone(key, claim)
            continue
        s = _status_of(status, body)
        if s in _FINAL_DEAD:
            logger.warning("batch %s %s — claim cleared", batch_id, log_safe(s))
            _clear(key, batch_id)
            continue
        if s != "completed":
            continue
        try:
            content = _extract(body, batch_id, key)
        except BatchRequestError as e:
            logger.warning("batch %s: %s — claim cleared", batch_id, log_safe(e))
            _clear(key, batch_id)
            continue
        except BatchError as e:
            logger.warning("batch %s: %s — claim kept", batch_id, log_safe(e))
            continue
        # #2113: a skipped cache write means the answer was NOT filed —
        # keep the claim (and out of `filed`) so the next pass retries.
        # #670: a cache OSError here must keep this claim and let the
        # rest of the pass continue instead of aborting every later claim.
        try:
            written = cache.write(key, content)
        except OSError as e:
            logger.warning(
                "batch %s answered %s but the response cache write failed "
                "(%s) — claim kept",
                batch_id,
                key,
                e,
            )
            continue
        if not written:
            logger.warning(
                "batch %s answered %s but the response cache write was "
                "skipped — claim kept",
                batch_id,
                key,
            )
            continue
        if isinstance(owner, str):
            _record_cached_owner(key, owner)
        _clear(key, batch_id)
        filed.append(key)
        logger.info(
            "batch %s answered %s — filed into the response cache", batch_id, key
        )
    # Drop cache entries for claims that left the ledger so a long-lived
    # process does not retain stale parses forever (#461).
    live = {os.path.abspath(p) for p in claim_paths}
    for stale in [k for k in _CLAIM_PARSE_CACHE if k not in live]:
        _CLAIM_PARSE_CACHE.pop(stale, None)
    return filed


def main(argv=None) -> int:
    """``python -m engine.batch`` — reconcile every open claim once."""
    # --help prints usage (exit 0); any other flag is a usage error
    # (exit 2) — configuration is via environment/.env only (#1857).
    parser = argparse.ArgumentParser(
        description=__doc__ + " Configuration is via environment/.env only."
    )
    parser.parse_args([] if argv is None else argv)
    try:
        settings = Settings.from_env()
    except Exception as exc:  # noqa: BLE001 — clean CLI error, no traceback (#93)
        print(f"Error loading settings: {exc}", file=sys.stderr)
        return 1
    route = next(
        (
            r
            for r in settings.routes
            if providers.is_openrouter(r.base_url) and r.api_key
        ),
        None,
    )
    if route is None:
        print("no keyed OpenRouter route — nothing to reconcile")
        return 0
    try:
        filed = reconcile(route.base_url, route.api_key)
    except OSError as exc:
        print(f"Error reconciling batches: {exc}", file=sys.stderr)
        return 1
    print(f"reconciled: {len(filed)} answer(s) filed into the response cache")
    for k in filed:
        print(f"  filed {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
