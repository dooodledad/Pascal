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
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("REVIEW_CACHE_MAX_FILES", "2")
    monkeypatch.setenv("REVIEW_CACHE_MAX_AGE_DAYS", "1000000")
    old = _write_file(tmp_path, "old.json", time.time() - 100)
    cache.write("k1", "v1")
    cache.write("k2", "v2")
    # 3 files > cap 2: the oldest (`old`) is evicted, new writes kept.
    assert not old.exists()
    assert cache.read("k1") == "v1"
    assert cache.read("k2") == "v2"


def test_dotenv_values_take_effect_after_import(tmp_path, monkeypatch):
    """Regression #107: .env loaded after import must configure the cache."""
    from engine.config import load_dotenv

    monkeypatch.chdir(tmp_path)
    target = tmp_path / "custom-cache"
    (tmp_path / ".env").write_text(
        f"REVIEW_CACHE_DIR={target}\nREVIEW_CACHE_MAX_FILES=7\n"
    )
    # load_dotenv writes os.environ directly (monkeypatch can't undo
    # what it didn't set), so snapshot/restore both vars by hand.
    saved = {k: os.environ.get(k) for k in ("REVIEW_CACHE_DIR", "REVIEW_CACHE_MAX_FILES")}
    for key in saved:
        os.environ.pop(key, None)
    try:
        load_dotenv()
        assert cache.cache_dir() == target
        assert cache.max_cache_files() == 7
        cache.write("k-dotenv", "v")
        assert cache.read("k-dotenv") == "v"
        assert (target / "k-dotenv.json").exists()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_env_int_fallbacks(monkeypatch):
    monkeypatch.setenv("X_TEST_CACHE_INT", "not-a-number")
    assert cache._env_positive_int("X_TEST_CACHE_INT", 7) == 7
    monkeypatch.setenv("X_TEST_CACHE_INT", "0")
    assert cache._env_positive_int("X_TEST_CACHE_INT", 7) == 7
    monkeypatch.setenv("X_TEST_CACHE_INT", "42")
    assert cache._env_positive_int("X_TEST_CACHE_INT", 7) == 42


def test_cache_dir_expands_tilde(tmp_path, monkeypatch):
    """Regression #583: REVIEW_CACHE_DIR=~/... created a literal ./~/
    cache in the cwd instead of expanding to HOME."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("REVIEW_CACHE_DIR", "~/mycache")
    assert cache.cache_dir() == home / "mycache"


def test_write_prune_never_evicts_just_written_entry(tmp_path, monkeypatch):
    """Regression #611: prune sorted purely by mtime and evicted the
    oldest `excess` files regardless of age. Under clock skew
    (backward NTP step, restored future mtimes) the just-written
    entry has the OLDEST mtime, so the same write() that stored it
    deleted it — cache.read immediately returned None and every
    repeat request re-billed, silently, forever."""
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("REVIEW_CACHE_MAX_FILES", "3")
    for i in range(3):
        p = tmp_path / f"old{i}.json"
        p.write_text("{}")
        # Future mtimes: 2033. The fresh entry (wall clock, 2026)
        # sorts oldest and used to be the eviction victim.
        os.utime(p, (2_000_000_000, 2_000_000_000))

    cache.write("newkey", "hello")

    assert (tmp_path / "newkey.json").exists()
    assert cache.read("newkey") == "hello"
