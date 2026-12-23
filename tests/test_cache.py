"""TDD for engine.cache pruning/bounds (issue #56)."""

import pytest
import os
import time

from engine import cache


def _write_file(directory, name, mtime):
    path = directory / name
    path.write_text("{}")
    os.utime(path, (mtime, mtime))
    return path


def test_cache_key_route_identity_distinguishes_routes():
    """Regression #982: different routes must not collide."""
    msgs = [{"role": "user", "content": "hi"}]
    legacy = cache.cache_key("m", "v1", None, msgs)
    direct = cache.cache_key(
        "m", "v1", None, msgs, route="openai|https://api.openai.com/v1|temp=None"
    )
    orr = cache.cache_key(
        "m", "v1", None, msgs, route="openrouter|https://openrouter.ai/api/v1|temp=0"
    )
    assert legacy != direct != orr
    assert cache.cache_key("m", "v1", None, msgs, route="") == legacy


def test_cache_dir_whitespace_only_defaults(tmp_path, monkeypatch):
    """Regression #978: REVIEW_CACHE_DIR=" " must default, not create " /"."""
    monkeypatch.setenv("REVIEW_CACHE_DIR", "   ")
    assert cache.cache_dir() == __import__("pathlib").Path("data/cache")
    monkeypatch.setenv("REVIEW_CACHE_DIR", "  data/x  ")
    assert cache.cache_dir() == __import__("pathlib").Path("data/x")
    monkeypatch.setenv("REVIEW_CACHE_DIR", "")
    assert cache.cache_dir() == __import__("pathlib").Path("data/cache")


def test_prune_deletes_aged_and_overflow_oldest(tmp_path):
    now = 1_000_000.0
    # Fixture names are cache-owned (<40-hex>.json) since #1036:
    # pruning only owns files cache.write could have emitted.
    fresh = _write_file(tmp_path, "d" * 40 + ".json", now)
    aged = _write_file(tmp_path, "a" * 40 + ".json", now - 90000)
    middle = _write_file(tmp_path, "b" * 40 + ".json", now - 100)
    newest = _write_file(tmp_path, "c" * 40 + ".json", now - 10)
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
    old = _write_file(tmp_path, "e" * 40 + ".json", time.time() - 100)
    # Production writes use cache_key() (40-hex), the only names prune owns.
    k1 = cache.cache_key("m", "v6", None, [{"role": "user", "content": "1"}])
    k2 = cache.cache_key("m", "v6", None, [{"role": "user", "content": "2"}])
    cache.write(k1, "v1")
    # #368: pruning is time-throttled per directory; simulate the
    # interval having elapsed so this second write prunes again.
    cache._PRUNE_THROTTLE.clear()
    cache.write(k2, "v2")
    # 3 files > cap 2: the oldest (`old`) is evicted, new writes kept.
    assert not old.exists()
    assert cache.read(k1) == "v1"
    assert cache.read(k2) == "v2"


def test_write_throttles_prune_per_directory_368(tmp_path, monkeypatch):
    """Regression #368: every write re-scanned/statted/sorted the whole
    cache dir (~20x write cost at the 1000-file cap) even when nothing
    needed pruning. Pruning is now throttled per cache directory: the
    first write takes a pass, later writes within the interval skip the
    scan, and the next write after the interval prunes and restores the
    max_files bound. Different directories throttle independently."""
    import time as _time

    d1 = tmp_path / "one"
    d1.mkdir()
    d2 = tmp_path / "two"
    d2.mkdir()
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(d1))
    monkeypatch.setenv("REVIEW_CACHE_MAX_FILES", "2")
    monkeypatch.setenv("REVIEW_CACHE_MAX_AGE_DAYS", "1000000")
    calls = []
    real_prune = cache._prune_cache_dir

    def spy(*args, **kwargs):
        calls.append(args[0])
        return real_prune(*args, **kwargs)

    monkeypatch.setattr(cache, "_prune_cache_dir", spy)
    now = {"t": 1000.0}
    monkeypatch.setattr(cache.time, "monotonic", lambda: now["t"])
    cache._PRUNE_THROTTLE.clear()

    old = _write_file(d1, "e" * 40 + ".json", _time.time() - 100)
    keys = [
        cache.cache_key("m", "v6", None, [{"role": "user", "content": str(i)}])
        for i in range(6)
    ]
    for i in range(5):
        assert cache.write(keys[i], f"v{i}") is True
    # First write pruned; the four within the interval did not re-scan.
    assert len(calls) == 1
    assert old.exists()
    assert len(list(d1.iterdir())) == 6  # grew past cap between prunes

    # After the interval the next write prunes again and restores the cap.
    # Age the entries past the young-entry grace window (#690).
    for path in d1.iterdir():
        os.utime(path, (_time.time() - 7200,) * 2)
    now["t"] += cache._PRUNE_INTERVAL_S + 1.0
    assert cache.write(keys[5], "v5") is True
    assert len(calls) == 2
    assert not old.exists()
    assert len(list(d1.iterdir())) <= 2

    # A different directory throttles independently (prunes immediately).
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(d2))
    assert cache.write(keys[0], "other") is True
    assert len(calls) == 3


def test_write_prune_exception_is_swallowed_800(tmp_path, monkeypatch):
    """Regression #800: a prune failure after the entry was stored must
    never break write(). Mutation-verified: unwrapping the
    _prune_cache_dir try/except lets this OverflowError escape after a
    successful os.replace, losing the caller's billed answer."""
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(tmp_path))
    k = cache.cache_key("m", "v6", None, [{"role": "user", "content": "1"}])
    calls = []

    def boom(*args, **kwargs):
        calls.append((args, kwargs))
        raise OverflowError("int too large to convert to float")

    monkeypatch.setattr(cache, "_prune_cache_dir", boom)
    assert cache.write(k, "hello") is True
    assert cache.read(k) == "hello"
    assert calls


def test_write_directory_destination_degrades_without_raising(tmp_path, monkeypatch):
    """#1892: a directory at the entry path (or a file where the cache dir
    belongs) must not crash write() nor leak the temp file."""
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(tmp_path))
    (tmp_path / ("a" * 40 + ".json")).mkdir()
    cache.write("a" * 40, "hello")
    assert not list(tmp_path.glob(".*.tmp"))
    # Control: a normal entry still writes and reads.
    other_key = "b" * 40
    cache.write(other_key, "world")
    assert cache.read(other_key) == "world"
    # Unwritable destination: a regular file where the cache dir belongs.
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(blocker))
    cache.write("c" * 40, "v")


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
    saved = {
        k: os.environ.get(k) for k in ("REVIEW_CACHE_DIR", "REVIEW_CACHE_MAX_FILES")
    }
    for key in saved:
        os.environ.pop(key, None)
    try:
        load_dotenv()
        assert cache.cache_dir() == target
        assert cache.max_cache_files() == 7
        dotenv_key = "d" * 40
        cache.write(dotenv_key, "v")
        assert cache.read(dotenv_key) == "v"
        assert (target / f"{dotenv_key}.json").exists()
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


@pytest.mark.parametrize("raw", ["1_0", "+5", " 5 ", "٥", "5_000", "-5", "5.0"])
def test_env_positive_int_rejects_int_spellings_1270(monkeypatch, raw):
    """Regression #1270: Python int() spellings must not be reinterpreted."""
    monkeypatch.setenv("X_TEST_CACHE_INT", raw)
    assert cache._env_positive_int("X_TEST_CACHE_INT", 7) == 7


@pytest.mark.parametrize("raw", ["999999999999999999", "9" * 5000])
def test_env_positive_int_rejects_absurd_magnitudes_1270(monkeypatch, raw):
    monkeypatch.setenv("REVIEW_CACHE_MAX_FILES", raw)
    assert cache.max_cache_files() == 1000
    monkeypatch.setenv("REVIEW_CACHE_MAX_AGE_DAYS", raw)
    assert cache.max_cache_age_s() == 30 * 86400


def test_env_positive_int_ordinary_values_1270(monkeypatch):
    monkeypatch.setenv("REVIEW_CACHE_MAX_FILES", "1000")
    monkeypatch.setenv("REVIEW_CACHE_MAX_AGE_DAYS", "30")
    assert cache.max_cache_files() == 1000
    assert cache.max_cache_age_s() == 30 * 86400
    monkeypatch.delenv("REVIEW_CACHE_MAX_FILES")
    monkeypatch.delenv("REVIEW_CACHE_MAX_AGE_DAYS")
    assert cache.max_cache_files() == 1000
    assert cache.max_cache_age_s() == 30 * 86400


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
        p = tmp_path / (str(i) * 40 + ".json")
        p.write_text("{}")
        # Future mtimes: 2033. The fresh entry (wall clock, 2026)
        # sorts oldest and used to be the eviction victim.
        os.utime(p, (2_000_000_000, 2_000_000_000))

    newkey = "d" * 40
    cache.write(newkey, "hello")

    assert (tmp_path / f"{newkey}.json").exists()
    assert cache.read(newkey) == "hello"


@pytest.mark.parametrize(
    "payload",
    [[1, 2], {"content": 123}, {"content": None}, {"content": ["x"]}],
)
def test_read_rejects_non_dict_payload_and_non_string_content_777(
    tmp_path, monkeypatch, payload
):
    """Regression #777: a cache file holding a JSON list (or other non-dict)
    must read as a miss, not crash chat() with AttributeError; and a dict
    whose content is not a string (123, null, list) must also miss rather
    than return a non-str from the str-returning reader. Mutation-verified:
    deleting either the isinstance(payload, dict) or the isinstance(content,
    str) guard returns the bad value and fails."""
    import json as _json

    monkeypatch.setenv("REVIEW_CACHE_DIR", str(tmp_path))
    key = "a" * 40
    (tmp_path / f"{key}.json").write_text(_json.dumps(payload))
    assert cache.read(key) is None


def test_read_directory_entry_is_a_miss(tmp_path, monkeypatch):
    """#180: an entry path that is a directory (or otherwise unreadable)
    is a cache miss instead of raising out of read()."""
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(tmp_path))
    dirkey = "e" * 40
    (tmp_path / f"{dirkey}.json").mkdir()
    assert cache.read(dirkey) is None
    # Control: missing key stays a miss and a regular entry still reads.
    assert cache.read("f" * 40) is None
    goodkey = "1" * 40
    cache.write(goodkey, "hello")
    assert cache.read(goodkey) == "hello"


def test_write_fsyncs_parent_directory_after_replace(tmp_path, monkeypatch):
    """Regression #1003: the rename must be durable — parent dir fsynced."""
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(tmp_path))
    seen: list[object] = []
    real_fsync = os.fsync

    def spy(fd):
        seen.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy)
    fsync_key = "2" * 40
    cache.write(fsync_key, "hello")
    # File fsync + directory fsync = at least 2 calls.
    assert len(seen) >= 2
    assert cache.read(fsync_key) == "hello"


def test_prune_protected_entry_does_not_consume_an_eviction_slot(tmp_path):
    """Regression #1037: when the just-written `keep` entry sorts
    oldest (clock skew), excess eviction must skip OVER it and evict
    the next-oldest eligible survivor, ending exactly at max_files —
    not waste the slot on keep and leave the directory over capacity."""
    now = 100.0
    # 40-hex names: prune only owns cache-written files (#1036).
    keep = _write_file(tmp_path, "b" * 40 + ".json", 100)
    other = _write_file(tmp_path, "c" * 40 + ".json", 101)

    cache._prune_cache_dir(tmp_path, max_files=1, max_age_s=100, now=now, keep=keep)

    assert keep.exists()
    assert not other.exists()
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_prune_capacity_counts_survivors_after_age_eviction(tmp_path):
    """Age-evicted files must not count toward the excess: with an old
    file removed by age, only the remaining overflow is evicted."""
    now = 1000.0
    # 40-hex names: prune only owns cache-written files (#1036).
    ancient = _write_file(tmp_path, "a" * 40 + ".json", now - 5000)
    keep = _write_file(tmp_path, "b" * 40 + ".json", now - 10)
    newest = _write_file(tmp_path, "c" * 40 + ".json", now - 1)

    cache._prune_cache_dir(tmp_path, max_files=2, max_age_s=1000, now=now, keep=keep)

    assert not ancient.exists()
    assert keep.exists() and newest.exists()


def test_prune_ignores_unrelated_json_in_shared_cache_dir(tmp_path):
    """Regression #1036: pruning only owns <40-hex>.json cache files.
    An unrelated settings.json in a shared REVIEW_CACHE_DIR must
    neither be deleted (age or overflow) nor counted toward capacity,
    while aged/overflow cache-owned files are still pruned."""
    now = 1000.0
    settings = _write_file(tmp_path, "settings.json", 0)
    aged = _write_file(tmp_path, "a" * 40 + ".json", 0)
    fresh = _write_file(tmp_path, "b" * 40 + ".json", now)

    # Age eviction: the aged cache file goes, settings.json survives.
    cache._prune_cache_dir(tmp_path, max_files=10, max_age_s=100, now=now)
    assert settings.exists()
    assert not aged.exists()
    assert fresh.exists()

    # Overflow: capacity counts cache-owned files only (2 owned files,
    # cap 1 -> oldest owned evicted; settings.json untouched).
    second = _write_file(tmp_path, "c" * 40 + ".json", now - 1)
    cache._prune_cache_dir(tmp_path, max_files=1, max_age_s=10**9, now=now)
    assert settings.exists()
    owned = [p for p in tmp_path.glob("*.json") if cache._is_cache_owned(p)]
    assert len(owned) == 1
    assert fresh.exists() and not second.exists()


def test_prune_skips_stat_for_non_owned_json(tmp_path, monkeypatch):
    """Regression #2258: _prune_cache_dir used Path.glob + is_file() +
    stat() — stat()ing every *.json (including an unrelated
    settings.json) on every cache write. Filename-shape filtering via
    os.scandir must avoid os.stat() on non-owned entries entirely."""
    now = 1000.0
    owned_old = _write_file(tmp_path, "a" * 40 + ".json", 1)
    owned_new = _write_file(tmp_path, "b" * 40 + ".json", now)
    settings = _write_file(tmp_path, "settings.json", 1)
    statted = []
    real_stat = os.stat

    def spy_stat(path, *args, **kwargs):
        statted.append(str(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(cache.os, "stat", spy_stat)
    try:
        cache._prune_cache_dir(tmp_path, max_files=10, max_age_s=100, now=now)
    finally:
        monkeypatch.setattr(cache.os, "stat", real_stat)

    assert not owned_old.exists()
    assert owned_new.exists() and settings.exists()
    assert statted == []


@pytest.mark.parametrize(
    "raw",
    [
        "[" * 5000 + "]" * 5000,
        '{"content": ' + "9" * 5000 + "}",
        "{not json",
        "null",
    ],
    ids=["deep", "huge-int", "invalid", "null"],
)
def test_read_corrupt_entries_are_misses_1291(tmp_path, monkeypatch, raw):
    """Regression #1291: deep nesting, huge ints and other corrupt cache
    entries must read as a miss instead of raising out of read()."""
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(tmp_path))
    key = "a" * 40
    (tmp_path / f"{key}.json").write_text(raw)
    assert cache.read(key) is None


def test_prune_sweeps_aged_cache_tmp_orphans_only_788(tmp_path):
    """Regression #788: a crash between mkstemp and replace leaves
    .<40hex>.<random>.tmp orphans that pruning never saw (it only
    matched *.json). Aged cache-owned temps are swept; fresh temps
    (possibly from an in-flight write) and unrelated files survive."""
    now = 1_000_000.0
    key = "a" * 40
    aged_tmp = _write_file(tmp_path, f".{key}.abc12345.tmp", now - 7200)
    fresh_tmp = _write_file(tmp_path, f".{key}.def67890.tmp", now - 10)
    unrelated_tmp = _write_file(tmp_path, "operator.tmp", now - 7200)
    other_dot_tmp = _write_file(tmp_path, ".settings.abc12345.tmp", now - 7200)
    fresh_json = _write_file(tmp_path, "b" * 40 + ".json", now)

    cache._prune_cache_dir(tmp_path, max_files=10, max_age_s=10**9, now=now)

    assert not aged_tmp.exists()
    assert fresh_tmp.exists()
    assert unrelated_tmp.exists()
    assert other_dot_tmp.exists()
    assert fresh_json.exists()


def test_cache_key_lone_surrogates_raise_unkeyable_not_encode_error():
    """Regression #1347: with ensure_ascii=False a lone surrogate
    passes json.dumps untouched and exploded at seed.encode() —
    outside the guard — as a raw UnicodeEncodeError instead of the
    typed UnkeyableMessages every caller catches."""
    import pytest as _pytest

    with _pytest.raises(cache.UnkeyableMessages):
        cache.cache_key(
            "m",
            "v",
            None,
            [{"role": "user", "content": "bad \ud800 x"}],
        )
    with _pytest.raises(cache.UnkeyableMessages):
        cache.cache_key(
            "m\ud800",
            "v",
            None,
            [{"role": "user", "content": "ok"}],
        )


def test_cache_key_unkeyable_messages_raise_typed():
    """Regression #1243: deep/unserializable messages raised raw
    RecursionError/TypeError out of cache_key, killing chat() before
    any route handling. They now raise the typed UnkeyableMessages;
    well-formed messages key exactly as before."""
    deep = {}
    cur = deep
    for _ in range(3000):
        cur["a"] = {}
        cur = cur["a"]
    for msgs in ([{"content": deep}], [{"content": {1, 2}}], [{"content": b"\xff"}]):
        with pytest.raises(cache.UnkeyableMessages):
            cache.cache_key("m", "v1", None, msgs)
    assert cache.cache_key("m", "v1", None, [{"content": "hi"}])


def test_cache_key_shared_dag_hits_visit_budget_fast_1277():
    """Regression #1277: a shared DAG must raise UnkeyableMessages via
    the node-visit budget instead of exponentially re-walking 2^depth."""
    cur = ["x"]
    for _ in range(30):
        cur = [cur, cur]
    start = time.monotonic()
    with pytest.raises(cache.UnkeyableMessages):
        cache.cache_key("m", "v1", None, [{"content": cur}])
    assert time.monotonic() - start < 1.0
    # Legitimately shared small sublists still key identically to their
    # unshared equivalent (the guard never changes the hashed payload).
    shared = ["x"]
    assert cache.cache_key("m", "v1", None, [{"content": [shared, shared]}]) == (
        cache.cache_key("m", "v1", None, [{"content": [["x"], ["x"]]}])
    )


def test_cache_read_write_reject_non_40_hex_keys_1296(tmp_path, monkeypatch):
    """Regression #1296: read/write validate the 40-hex ownership rule
    at the module boundary before touching the filesystem."""
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(tmp_path))
    valid = "a" * 40
    cache.write(valid, "ok")
    for bad in ("../evil", "../../etc/passwd", "abc123", "A" * 40, "g" * 40, "a" * 39):
        assert cache.read(bad) is None
        with pytest.raises(ValueError):
            cache.write(bad, "x")
    assert cache.read(valid) == "ok"
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{valid}.json"]


def test_cache_key_seed_has_no_field_boundary_collisions():
    """#1301: the old "::"-joined seed let values containing "::"
    shift a field boundary and collide with a different request,
    and reasoning=None stringified to collide with "None"."""
    msgs = [{"content": "hi"}]
    assert cache.cache_key("a::v", "p", None, msgs) != cache.cache_key(
        "a", "v::p", None, msgs
    )
    assert cache.cache_key("m", "v", None, msgs) != cache.cache_key(
        "m", "v", "None", msgs
    )
    assert cache.cache_key("m", "v", None, msgs, route="r::pin=z") != cache.cache_key(
        "m", "v", None, msgs, route="r", pin="z"
    )
    assert cache.cache_key("m", "v", None, msgs, route="r::p") != cache.cache_key(
        "m", "v", None, msgs, pin="p"
    )
    # Defaults still hash identically whether omitted or explicit.
    assert cache.cache_key("m", "v1", None, msgs, route="", pin="") == cache.cache_key(
        "m", "v1", None, msgs
    )


def test_cache_key_rejects_non_string_dict_keys_1520():
    """Regression #1520: JSON seed coercion made int/bool/None/float/NaN
    dict keys collide with their string spellings. Non-string keys must
    raise UnkeyableMessages (fail closed) instead of fabricating a key."""
    from engine.cache import UnkeyableMessages

    for key in (1, True, None, 1.0, float("nan"), float("inf")):
        with pytest.raises(UnkeyableMessages):
            cache.cache_key("m", "p", None, [{key: "x"}])
    # Control: string keys still key normally and distinctly.
    a = cache.cache_key("m", "p", None, [{"1": "x"}])
    b = cache.cache_key("m", "p", None, [{"2": "x"}])
    assert a != b


def test_write_rejects_non_str_content_1523(tmp_path, monkeypatch):
    """Regression #1523: cache.write must not file entries read() can
    never return (int/list/dict) nor crash raw on bytes; it returns
    False, writes no file, and read() stays a miss."""
    directory = tmp_path / "cache"
    monkeypatch.setattr(cache, "cache_dir", lambda: directory)
    key = "a" * 40
    for value in (123, ["x"], {"a": 1}, b"x", None):
        assert cache.write(key, value) is False
        assert not (directory / f"{key}.json").exists()
        assert cache.read(key) is None
    assert cache.write(key, "ok") is True
    assert cache.read(key) == "ok"


def test_concurrent_cache_writes_same_key_never_corrupt_1309(tmp_path, monkeypatch):
    """Concurrent chat() passes (#1309) can write the same cache key;
    atomic temp+replace must leave a readable, complete entry."""
    from concurrent.futures import ThreadPoolExecutor

    directory = tmp_path / "cache"
    monkeypatch.setattr(cache, "cache_dir", lambda: directory)
    key = "a" * 40

    def write_and_read(n):
        assert cache.write(key, f"value-{n}") is True
        return cache.read(key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        readings = list(pool.map(write_and_read, range(16)))
    assert all(isinstance(r, str) and r.startswith("value-") for r in readings)
    assert cache.read(key) in {f"value-{n}" for n in range(16)}


def test_read_huge_int_and_deep_nesting_json_are_misses_426(tmp_path, monkeypatch):
    """Regression #426: int-digit ValueError and deep-nesting RecursionError
    from json.loads must be cache misses, not crashes."""
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(tmp_path))
    huge_key = "c" * 40
    deep_key = "d" * 40
    (tmp_path / f"{huge_key}.json").write_text('{"content": ' + "1" * 5000 + "}")
    assert cache.read(huge_key) is None
    (tmp_path / f"{deep_key}.json").write_text(
        '{"content": ' + "[" * 5000 + "]" * 5000 + "}"
    )
    assert cache.read(deep_key) is None
    # control
    ok_key = "e" * 40
    assert cache.write(ok_key, "answer") is True
    assert cache.read(ok_key) == "answer"


def test_prune_grace_protects_just_written_entry_across_processes_690(tmp_path):
    """Regression #690: `keep` only protected the writing process's own
    entry; another worker pruning concurrently evicted a just-written
    answer under clock-skew/future-mtime ordering. Entries younger than
    the small grace window must survive any process's prune."""
    now = 1000.0
    just_written = _write_file(tmp_path, "a" * 40 + ".json", now)
    future1 = _write_file(tmp_path, "b" * 40 + ".json", now + 1000)
    future2 = _write_file(tmp_path, "c" * 40 + ".json", now + 2000)

    # Another process prunes with its own keep entry (a future file).
    cache._prune_cache_dir(
        tmp_path, max_files=2, max_age_s=10**9, now=now, keep=future2
    )

    assert just_written.exists()
    assert future2.exists()
    assert not future1.exists()
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_prune_grace_protects_entry_whose_mtime_is_ahead_of_the_pruner_690(tmp_path):
    """Regression #690 review: the grace window required
    0.0 <= now - mtime, so an entry written by a process whose clock is
    slightly ahead of this pruner's was NOT young and was evicted by
    excess eviction — the very cross-process skew case the window is for.
    The window must be symmetric: small future skew protected, far-future
    / restored mtimes not."""
    now = 1000.0
    ahead = _write_file(tmp_path, "a" * 40 + ".json", now + 0.25)
    far = _write_file(tmp_path, "b" * 40 + ".json", now + 1000)

    cache._prune_cache_dir(tmp_path, max_files=1, max_age_s=10**9, now=now)

    assert ahead.exists()
    assert not far.exists()
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_prune_skips_candidate_replaced_after_scan_690(tmp_path, monkeypatch):
    """Regression #690 TOCTOU: a victim that was aged at scan time but
    replaced with fresh content before unlink must not be deleted on the
    stale snapshot (re-stat via open+fstat immediately before unlink)."""
    now = 1000.0
    victim = _write_file(tmp_path, "a" * 40 + ".json", 0)
    real_open = os.open
    replaced = []

    def swap_before_open(path, flags, *args, **kwargs):
        if str(path) == str(victim) and not replaced:
            replaced.append(True)
            fresh = tmp_path / "new.tmp"
            fresh.write_text('{"content": "fresh"}')
            os.utime(fresh, (now, now))
            os.replace(fresh, victim)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(cache.os, "open", swap_before_open)
    cache._prune_cache_dir(tmp_path, max_files=10, max_age_s=100, now=now)

    assert replaced
    assert victim.exists()
    assert victim.read_text() == '{"content": "fresh"}'
