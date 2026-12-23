"""The on-disk response cache: one owner for the key and the file format.

Cache key = sha1(model + prompt_version + reasoning + messages). Iterating
on the gate (min_confidence, allow_nits) or dedupe needs zero new API
calls; bumping PROMPT_VERSION or changing the model invalidates the
cache automatically. The key carries the model id, so a route that
answered is cached under its own model and a fallback answer is never
filed under the primary's id.

The batch pipeline (engine/batch.py) reuses the same key as its request
identity (``custom_id``), so a retrieved batch answer files under exactly
the key chat() would have used — the member sweep in client.chat then
serves it at $0, and no separate key space can drift.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
import tempfile
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# Destination shapes that can never accept a cache entry without the
# user fixing the filesystem: a directory/unwritable path (#1892).
_UNUSABLE_CACHE_DESTINATION = (
    IsADirectoryError,
    NotADirectoryError,
    PermissionError,
    FileExistsError,
)


_MAX_CACHE_FILES = 10_000_000
_MAX_CACHE_AGE_DAYS = 36500
# Aged cache temp files left by a crash between mkstemp and replace are
# swept by prune (#788); fresh ones may belong to an in-flight writer.
_TMP_ORPHAN_AGE_S = 3600.0
_TMP_SUFFIX_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789_"


def _env_positive_int(name: str, default: int, maximum: int | None = None) -> int:
    raw = os.environ.get(name, "")
    # #1270: plain ASCII decimal digits only (no underscores, "+",
    # whitespace or Unicode digits) and a sane magnitude ceiling, so
    # the enforced value matches what an operator sees in .env.
    if not raw or not raw.isascii() or not raw.isdecimal():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    if value <= 0:
        return default
    if maximum is not None and value > maximum:
        return default
    return value


# Configurable like the delivery DB path (REVIEW_DELIVERY_DB): deployments
# should be able to point the cache at their data volume explicitly
# instead of depending on the process cwd (#56). Resolved lazily at each
# use (#107): .env values are only loaded into os.environ by load_dotenv()
# long after this module is imported, so import-time constants would
# freeze the defaults and ignore .env configuration entirely.
def cache_dir() -> Path:
    # expanduser (#583): REVIEW_CACHE_DIR=~/... must not create a
    # literal ./~/ cache in the cwd.
    return Path(
        (os.environ.get("REVIEW_CACHE_DIR") or "").strip() or "data/cache"
    ).expanduser()


def max_cache_files() -> int:
    return _env_positive_int("REVIEW_CACHE_MAX_FILES", 1000, maximum=_MAX_CACHE_FILES)


def max_cache_age_s() -> int:
    return (
        _env_positive_int("REVIEW_CACHE_MAX_AGE_DAYS", 30, maximum=_MAX_CACHE_AGE_DAYS)
        * 86400
    )


def _is_cache_owned_name(name: str) -> bool:
    """Ownership check on a bare filename (no stat needed, #2258)."""
    stem, dot, ext = name.rpartition(".")
    return (
        dot == "."
        and ext == "json"
        and len(stem) == 40
        and all(c in "0123456789abcdef" for c in stem)
    )


def _is_cache_owned(path: Path) -> bool:
    """True iff `path` is a Pascal response-cache file (#1036).

    `cache.write` only ever emits `<40-hex-sha1>.json` (`cache_key`
    output), so pruning must neither delete nor even COUNT any other
    `*.json` in a shared REVIEW_CACHE_DIR (e.g. an operator's own
    settings.json): ownership is the exact 40-char lowercase-hex stem.
    """
    return _is_cache_owned_name(path.name)


def _is_cache_tmp_name(name: str) -> bool:
    """True iff `name` is a temp file cache.write could have left behind.

    cache.write uses mkstemp(prefix=f".{key}.", suffix=".tmp"), so only
    that exact shape is owned: `.<40-hex-key>.<random>.tmp` (#788).
    Unrelated *.tmp files in a shared REVIEW_CACHE_DIR are never touched.
    """
    if not (name.startswith(".") and name.endswith(".tmp")):
        return False
    stem, dot, suffix = name[1:-4].rpartition(".")
    return (
        dot == "."
        and len(stem) == 40
        and all(c in "0123456789abcdef" for c in stem)
        and bool(suffix)
        and all(c in _TMP_SUFFIX_CHARS for c in suffix)
    )


# A freshly written entry is never evicted by a prune running within this
# window, regardless of which process owns the prune (#690). The old
# per-process `keep` carve-out protected only the writing process's own
# entry: another worker pruning concurrently could still delete a
# just-written answer on a stale future-mtime ordering.
_CACHE_WRITE_GRACE_S = 1.0

# Snapshot of the stat fields used to decide whether an entry is still the
# same file observed during the scan (re-checked immediately before unlink).
_StatSnapshot = tuple[int, int, int, int]


def _stat_snapshot(st: os.stat_result) -> _StatSnapshot:
    return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)


def _entry_unchanged(path: Path, snapshot: _StatSnapshot) -> bool:
    """True iff `path` still matches the snapshot taken during the scan.

    Re-stat via open+fstat immediately before unlink (#690) so a file
    replaced with fresh content between scan and unlink is never deleted
    on the stale snapshot.
    """
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        st = os.fstat(fd)
    except OSError:
        return False
    finally:
        os.close(fd)
    return _stat_snapshot(st) == snapshot


def _unlink_unchanged(path: Path, snapshot: _StatSnapshot) -> bool:
    """Unlink `path` only if it is unchanged; True iff it was removed."""
    if not _entry_unchanged(path, snapshot):
        return False
    try:
        path.unlink()
    except OSError:
        return False
    return True


def _prune_cache_dir(
    directory: Path,
    max_files: int,
    max_age_s: float,
    now: float | None = None,
    keep: Path | None = None,
) -> None:
    """Delete aged/overflow cache files, oldest first. Best-effort.

    `keep` (the just-written entry, #611) is exempt from EXCESS
    eviction: under clock skew (backward NTP step, restored future
    mtimes) its mtime sorts oldest, so excess-eviction alone used
    to delete it in the same write() that stored it, and every
    repeat request re-billed silently. Age eviction still applies
    to it on later writes. Skipping keep does not consume an
    eviction slot (#1037): the required number of other oldest
    survivors is removed, so the directory still ends at max_files.

    Entries younger than the shared grace window are also protected from
    every process's prune (#690), and each candidate is re-stat'd right
    before unlink so a file replaced since the scan is left alone."""
    now_ref = time.time() if now is None else now
    cutoff = now_ref - max_age_s
    tmp_cutoff = now_ref - _TMP_ORPHAN_AGE_S
    aged: list[tuple[float, Path, _StatSnapshot]] = []
    tmp_orphans: list[Path] = []
    # os.scandir + filename-shape filter before any stat (#2258): the
    # old Path.glob("*.json") + is_file() + _is_cache_owned() path did
    # a stat() on every *.json (including non-Pascal files) and then
    # another stat() for the mtime on each owned entry. DirEntry caches
    # the stat result, and non-owned names are skipped by pure string
    # matching.
    try:
        with os.scandir(directory) as scanner:
            for entry in scanner:
                if _is_cache_tmp_name(entry.name):
                    # #788: unlink aged crash-window temp orphans; a
                    # concurrent writer's fresh tmp is inside the grace.
                    try:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        if entry.stat(follow_symlinks=False).st_mtime < tmp_cutoff:
                            tmp_orphans.append(Path(entry.path))
                    except OSError:
                        continue
                    continue
                if not _is_cache_owned_name(entry.name):
                    continue
                try:
                    if not entry.is_file(follow_symlinks=True):
                        continue
                    st = entry.stat(follow_symlinks=True)
                    aged.append((st.st_mtime, Path(entry.path), _stat_snapshot(st)))
                except OSError:
                    continue
    except OSError:
        return
    for orphan in tmp_orphans:
        try:
            orphan.unlink()
        except OSError:
            pass
    aged.sort(key=lambda item: item[0])
    # Count capacity against the SURVIVORS of age eviction, and never
    # award the newest/oldest slot to the protected `keep` entry and
    # then waste it (#1037): excess victims are the oldest eligible
    # (entry != keep) survivors, so a keep that sorts oldest is skipped
    # over rather than consuming a slot and leaving the directory
    # above max_files (the #611 guard protected keep but shorted the
    # eviction count by one).

    def _young(mtime: float) -> bool:
        # Symmetric window (#690): tolerate a writer whose clock is slightly
        # ahead, but not far-future/restored mtimes.
        return abs(now_ref - mtime) < _CACHE_WRITE_GRACE_S

    survivors = [item for item in aged if item[0] >= cutoff]
    for mtime, entry, snapshot in aged:
        if mtime < cutoff and not _young(mtime):
            _unlink_unchanged(entry, snapshot)
    excess = max(0, len(survivors) - max_files)
    for mtime, entry, snapshot in survivors:
        if excess <= 0:
            break
        if entry == keep or _young(mtime):
            continue
        if _unlink_unchanged(entry, snapshot):
            excess -= 1


# #368: pruning is best-effort housekeeping; scanning the whole cache
# directory on every write made the write pay ~20x at the 1000-file cap.
# Prune at most once per interval per cache directory (the first write
# always prunes), so cost no longer scales with write volume while the
# bounds are restored by the next pass.
_PRUNE_INTERVAL_S = 30.0
_PRUNE_THROTTLE: dict[Path, float] = {}
# write() is called from worker threads (batch filing), so the throttle
# bookkeeping (get, bounded clear, set) is guarded; the prune scan itself
# stays outside the lock because it touches the filesystem only.
_PRUNE_THROTTLE_LOCK = threading.Lock()
_MAX_PRUNE_THROTTLE_DIRS = 256

_MAX_CACHE_KEY_VISITS = 10_000


class UnkeyableMessages(ValueError):
    """Messages cannot be serialized into a cache key (#1243).

    Deeply-nested content (RecursionError) or non-JSON-serializable
    values (set/bytes/Decimal -> TypeError) escape json.dumps raw;
    callers treat this as a cache miss / route refusal instead of
    dying before any route handling. Fail-closed by construction:
    no key is ever fabricated for unkeyable input."""


def cache_key(
    model: str,
    prompt_version: str,
    reasoning: str | None,
    messages: list[dict],
    route: str = "",
    pin: str = "",
) -> str:
    # ``route`` (#982) distinguishes routes that would send different
    # request kwargs; ``pin`` (#981) is the resolved provider slug.
    # Both empty hashes exactly as legacy callers did, preserving
    # existing entries for default callers/tests.
    # Depth guard first (#1243 CI): iterative, cycle-safe, and
    # bounded — a recursive walk would itself blow the stack on the
    # hostile input it exists to refuse, and on high-recursion-limit
    # interpreters json.dumps alone happily serializes 3000-deep
    # structures. Legitimate chat messages nest a handful of levels.
    # #1277: a visit budget bounds shared-DAG expansion (2^depth node
    # visits before json.dumps itself would blow up), while the
    # per-branch `seen` keeps true-cycle detection.
    visits = 0
    stack = [(messages, 0, frozenset())]
    while stack:
        visits += 1
        if visits > _MAX_CACHE_KEY_VISITS:
            raise UnkeyableMessages(
                "messages are not JSON-keyable: too many shared nodes"
            )
        value, depth, seen = stack.pop()
        if depth > 100:
            raise UnkeyableMessages("messages are not JSON-keyable: too deeply nested")
        if isinstance(value, dict):
            # JSON coerces non-string keys to spellings ("1" for 1, "true"
            # for True, "null" for None, "NaN" for nan), colliding distinct
            # message structures under one key (#1520). Chat-message JSON
            # objects always have string keys; mixed-type dicts already
            # failed closed at json.dumps(sort_keys=True).
            if any(not isinstance(key, str) for key in value):
                raise UnkeyableMessages(
                    "messages are not JSON-keyable: non-string dict key"
                )
            if id(value) in seen:
                continue
            seen = seen | {id(value)}
            stack.extend((v, depth + 1, seen) for v in value.values())
        elif isinstance(value, (list, tuple)):
            if id(value) in seen:
                continue
            seen = seen | {id(value)}
            stack.extend((v, depth + 1, seen) for v in value)
    # Field-boundary-safe seed (#1301): hash a JSON array rather than
    # "::"-joining raw fields. The old join let a value containing "::"
    # shift a boundary (model="a::v", prompt_version="p" collided with
    # model="a", prompt_version="v::p"), and stringified reasoning=None
    # collided with reasoning="None". JSON encoding preserves types
    # (null vs "None") and escapes separators, so distinct requests
    # cannot collide by boundary-shifting. This changes every key once
    # (a one-time cache flush) — the #1301 fix direction's accepted
    # trade-off; route=""/pin="" still hash identically to omitting them.
    try:
        seed = json.dumps(
            [model, prompt_version, reasoning, route, pin, messages],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        # The encode must be inside the guard (#1347): with
        # ensure_ascii=False a lone surrogate passes dumps untouched
        # and explodes here; UnicodeEncodeError is a ValueError, so
        # the existing clause converts it to UnkeyableMessages.
        return hashlib.sha1(seed.encode("utf-8")).hexdigest()
    except (TypeError, ValueError, RecursionError) as exc:
        raise UnkeyableMessages(f"messages are not JSON-keyable: {exc}") from exc


def _is_cache_key(key: object) -> bool:
    """Cache keys are exactly the 40-char lowercase-hex sha1 stems
    cache_key emits (the same ownership rule pruning enforces, #1296)."""
    return (
        isinstance(key, str)
        and len(key) == 40
        and all(c in "0123456789abcdef" for c in key)
    )


# Public alias for callers that hold keys from untrusted storage (batch
# claim files, #424/#1296): cache.write raises for a non-key, so sweepers
# must be able to skip corrupt keys before filing under them.
is_cache_key = _is_cache_key


def read_regular_text(path: Path) -> str | None:
    """Read a regular file as UTF-8 without blocking on a FIFO (#1590).

    The O_NONBLOCK open plus fstat S_ISREG closes the check-then-open
    race of Path.is_file() + read_text(): a FIFO swapped in between the
    two syscalls can no longer block forever. Returns None for missing,
    non-regular, unreadable, or non-UTF-8 entries.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            data = handle.read()
    except OSError:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def read(key: str) -> str | None:
    if not _is_cache_key(key):
        return None
    cache_file = cache_dir() / f"{key}.json"
    # #1590: a FIFO at the cache path would block open/read forever;
    # read_regular_text opens O_NONBLOCK and verifies S_ISREG on the fd.
    # Missing, directory, or unreadable entries are a cache miss (#180).
    text = read_regular_text(cache_file)
    if text is None:
        return None
    try:
        payload = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        # #426: JSONDecodeError plus the int-digit-limit ValueError and
        # deeply-nested RecursionError are all corrupt-entry misses.
        return None
    if not isinstance(payload, dict):
        return None
    content = payload.get("content")
    return content if isinstance(content, str) else None


def write(key: str, content: str) -> bool:
    """Persist one cache entry; True iff the entry is readable back (#2113).

    A poisoned/unusable destination is a non-fatal skip (logged, returns
    False) so a billed answer is never lost (#1892); transient OSErrors
    (ENOSPC) still propagate so batch.call keeps its claim recoverable.
    Callers that delete a recovery claim after writing (batch call/
    reconcile) must only clear it when this returns True.
    """
    if not isinstance(content, str):
        # read() only ever returns str content; filing a non-str entry
        # creates a permanently unreadable cache entry (and bytes crash
        # json.dumps on the billed path). Symmetric miss semantics (#1523).
        logger.warning(
            "cache write skipped for %s: content is %s, not str",
            key,
            type(content).__name__,
        )
        return False
    if not _is_cache_key(key):
        raise ValueError("cache key must be a 40-character lowercase hex sha1")
    directory = cache_dir()
    cache_file = directory / f"{key}.json"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(
            dir=directory, prefix=f".{key}.", suffix=".tmp"
        )
    except _UNUSABLE_CACHE_DESTINATION as exc:
        # A poisoned cache destination must not break a billed answer
        # (#1892); transient OSErrors (ENOSPC) still propagate so
        # batch.call keeps its claim recoverable.
        logger.warning("cache write skipped for %s: %s", key, exc)
        return False
    try:
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as temp_file:
                temp_file.write(json.dumps({"content": content}))
                temp_file.flush()
                os.fsync(temp_file.fileno())
            os.replace(temp_path, cache_file)
        except _UNUSABLE_CACHE_DESTINATION as exc:
            logger.warning("cache write failed for %s: %s", key, exc)
            return False
        # fsync parent dir so the rename itself is durable (#1003),
        # mirroring delivery/server.py (#754); best-effort after commit.
        try:
            dir_fd = os.open(directory, os.O_RDONLY)
        except OSError:
            pass
        else:
            try:
                os.fsync(dir_fd)
            except OSError:
                pass
            finally:
                os.close(dir_fd)
        now = time.monotonic()
        with _PRUNE_THROTTLE_LOCK:
            last_prune = _PRUNE_THROTTLE.get(directory)
        if (
            last_prune is None
            or now - last_prune >= _PRUNE_INTERVAL_S
            or now < last_prune
        ):
            try:
                _prune_cache_dir(
                    directory, max_cache_files(), max_cache_age_s(), keep=cache_file
                )
            except Exception:  # noqa: BLE001 — pruning must never break a write
                pass
            else:
                with _PRUNE_THROTTLE_LOCK:
                    if len(_PRUNE_THROTTLE) >= _MAX_PRUNE_THROTTLE_DIRS:
                        # worst case: one extra prune each
                        _PRUNE_THROTTLE.clear()
                    _PRUNE_THROTTLE[directory] = now
    finally:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass
    return True
