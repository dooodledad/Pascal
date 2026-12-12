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
import os
import tempfile
import time
from pathlib import Path


def _env_positive_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


# Configurable like the delivery DB path (REVIEW_DELIVERY_DB): deployments
# should be able to point the cache at their data volume explicitly
# instead of depending on the process cwd (#56). Resolved lazily at each
# use (#107): .env values are only loaded into os.environ by load_dotenv()
# long after this module is imported, so import-time constants would
# freeze the defaults and ignore .env configuration entirely.
def cache_dir() -> Path:
    # expanduser (#583): REVIEW_CACHE_DIR=~/... must not create a
    # literal ./~/ cache in the cwd.
    return Path(os.environ.get("REVIEW_CACHE_DIR") or "data/cache").expanduser()


def max_cache_files() -> int:
    return _env_positive_int("REVIEW_CACHE_MAX_FILES", 1000)


def max_cache_age_s() -> int:
    return _env_positive_int("REVIEW_CACHE_MAX_AGE_DAYS", 30) * 86400


def _prune_cache_dir(directory: Path, max_files: int, max_age_s: float,
                     now: float | None = None,
                     keep: Path | None = None) -> None:
    """Delete aged/overflow cache files, oldest first. Best-effort.

    `keep` (the just-written entry, #611) is exempt from EXCESS
    eviction: under clock skew (backward NTP step, restored future
    mtimes) its mtime sorts oldest, so excess-eviction alone used
    to delete it in the same write() that stored it, and every
    repeat request re-billed silently. Age eviction still applies
    to it on later writes."""
    try:
        entries = [p for p in directory.glob("*.json") if p.is_file()]
    except OSError:
        return
    cutoff = (time.time() if now is None else now) - max_age_s
    aged: list[tuple[float, Path]] = []
    for entry in entries:
        try:
            aged.append((entry.stat().st_mtime, entry))
        except OSError:
            continue
    aged.sort(key=lambda item: item[0])
    excess = max(0, len(aged) - max_files)
    for index, (mtime, entry) in enumerate(aged):
        if mtime < cutoff or (index < excess and entry != keep):
            try:
                entry.unlink()
            except OSError:
                pass


def cache_key(model: str, prompt_version: str, reasoning: str | None,
              messages: list[dict]) -> str:
    payload = json.dumps(messages, sort_keys=True)
    return hashlib.sha1(
        f"{model}::{prompt_version}::{reasoning}::{payload}".encode()).hexdigest()


def read(key: str) -> str | None:
    cache_file = cache_dir() / f"{key}.json"
    try:
        payload = json.loads(cache_file.read_text())
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    content = payload.get("content")
    return content if isinstance(content, str) else None


def write(key: str, content: str) -> None:
    directory = cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    cache_file = directory / f"{key}.json"
    fd, temp_path = tempfile.mkstemp(dir=directory, prefix=f".{key}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as temp_file:
            temp_file.write(json.dumps({"content": content}))
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, cache_file)
        try:
            _prune_cache_dir(directory, max_cache_files(), max_cache_age_s(), keep=cache_file)
        except Exception:  # noqa: BLE001 — pruning must never break a write
            pass
    finally:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass
