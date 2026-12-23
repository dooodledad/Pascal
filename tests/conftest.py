"""Shared test isolation (#836, #3057).

An ambient ``REVIEW_CACHE_DIR`` exported in the developer shell (a
documented operator knob) silently re-points every cwd-isolated
cache test at one shared directory: ``engine.cache.cache_dir()``
resolves the env var before the cwd-relative ``data/cache``
default, so tmp-cwd isolation collapses and stale answers leak
across tests (the fixed batch key makes the collisions
deterministic). Scrub the cache-routing vars per test via
monkeypatch so the ambient environment cannot reach the suite;
tests that exercise env handling (test_cache) set their own values
through monkeypatch inside the test body, which still works
because monkeypatch records and restores around the test.

Code under test can also write straight to ``os.environ``:
``engine.config.load_dotenv`` uses ``os.environ.setdefault`` (which
monkeypatch does not record), and the CLI ``main()`` functions in
``scripts/report.py`` / ``scripts/draft_rules.py`` call it against
the checkout's real ``.env``. Every key of that file then stays in
``os.environ`` for the rest of the pytest process and reddens
unrelated webhook/server tests (#3057). Snapshot and restore the
whole environment around every test so no test can leak into the
next one.
"""

import os

import pytest

_CACHE_ENV_VARS = (
    "REVIEW_CACHE_DIR",
    "REVIEW_CACHE_MAX_FILES",
    "REVIEW_CACHE_MAX_AGE_DAYS",
)


def _snapshot_environ():
    """Return a copy of the current process environment."""
    return dict(os.environ)


def _restore_environ(snapshot):
    """Put ``os.environ`` back exactly to ``snapshot``."""
    for key in list(os.environ):
        if key not in snapshot:
            os.environ.pop(key, None)
    os.environ.update(snapshot)


@pytest.fixture(autouse=True)
def _scrub_ambient_cache_env(monkeypatch):
    for var in _CACHE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _restore_ambient_environ():
    snapshot = _snapshot_environ()
    try:
        yield
    finally:
        _restore_environ(snapshot)
