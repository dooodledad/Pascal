"""TDD for engine.cache pruning/bounds (issue #56)."""
import os
import time

from engine import cache


def _write_file(directory, name, mtime):
    path = directory / name
    path.write_text("{}")
    os.utime(path, (mtime, mtime))
    return path


def test_prune_deletes_aged_and_overflow_oldest(tmp_path):
    now = 1_000_000.0
    fresh = _write_file(tmp_path, "fresh.json", now)
    aged = _write_file(tmp_path, "aged.json", now - 90000)
    middle = _write_file(tmp_path, "middle.json", now - 100)
    newest = _write_file(tmp_path, "newest.json", now - 10)
    other = _write_file(tmp_path, "keep.txt", now - 90000)

    # Age cap 1000s removes `aged`; file cap 2 then evicts the oldest
    # remaining (`middle`) — `other` is not a cache file and survives.
    cache._prune_cache_dir(tmp_path, max_files=2, max_age_s=1000, now=now)

    assert not aged.exists()
    assert not middle.exists()
    assert fresh.exists() and newest.exists() and other.exists()


def test_write_prunes_overflow(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(cache, "MAX_CACHE_FILES", 2)
    monkeypatch.setattr(cache, "MAX_CACHE_AGE_S", 10**9)
    old = _write_file(tmp_path, "old.json", time.time() - 100)
    cache.write("k1", "v1")
    cache.write("k2", "v2")
    # 3 files > cap 2: the oldest (`old`) is evicted, new writes kept.
    assert not old.exists()
    assert cache.read("k1") == "v1"
    assert cache.read("k2") == "v2"


def test_env_int_fallbacks(monkeypatch):
    monkeypatch.setenv("X_TEST_CACHE_INT", "not-a-number")
    assert cache._env_positive_int("X_TEST_CACHE_INT", 7) == 7
    monkeypatch.setenv("X_TEST_CACHE_INT", "0")
    assert cache._env_positive_int("X_TEST_CACHE_INT", 7) == 7
    monkeypatch.setenv("X_TEST_CACHE_INT", "42")
    assert cache._env_positive_int("X_TEST_CACHE_INT", 7) == 42
