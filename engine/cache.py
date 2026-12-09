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
# instead of depending on the process cwd (#56).
CACHE_DIR = Path(os.environ.get("REVIEW_CACHE_DIR") or "data/cache")
MAX_CACHE_FILES = _env_positive_int("REVIEW_CACHE_MAX_FILES", 1000)
MAX_CACHE_AGE_S = _env_positive_int("REVIEW_CACHE_MAX_AGE_DAYS", 30) * 86400


def _prune_cache_dir(directory: Path, max_files: int, max_age_s: float,
                     now: float | None = None) -> None:
    """Delete aged/overflow cache files, oldest first. Best-effort."""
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
        if mtime < cutoff or index < excess:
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
    cache_file = CACHE_DIR / f"{key}.json"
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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{key}.json"
    fd, temp_path = tempfile.mkstemp(dir=CACHE_DIR, prefix=f".{key}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as temp_file:
            temp_file.write(json.dumps({"content": content}))
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, cache_file)
        try:
            _prune_cache_dir(CACHE_DIR, MAX_CACHE_FILES, MAX_CACHE_AGE_S)
        except Exception:  # noqa: BLE001 — pruning must never break a write
            pass
    finally:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass
