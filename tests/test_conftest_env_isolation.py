"""Regression #3057: tests must not leak os.environ into the session.

``engine.config.load_dotenv`` writes through ``os.environ.setdefault``
(not monkeypatch), so a CLI ``main()`` test that reads the checkout's
real ``.env`` leaves every key of that file in ``os.environ`` for the
rest of the pytest process and reddens unrelated tests.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

CONFTEST = Path(__file__).with_name("conftest.py")


def _load_conftest():
    spec = importlib.util.spec_from_file_location("_pascal_conftest", CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_restore_environ_undoes_added_changed_and_removed_keys(monkeypatch):
    conftest = _load_conftest()
    monkeypatch.setenv("PASCAL_TEST_KEEP_3057", "before")
    monkeypatch.setenv("PASCAL_TEST_REMOVED_3057", "before")
    snapshot = conftest._snapshot_environ()
    os.environ["PASCAL_TEST_LEAKED_3057"] = "1"
    os.environ["PASCAL_TEST_KEEP_3057"] = "after"
    del os.environ["PASCAL_TEST_REMOVED_3057"]
    conftest._restore_environ(snapshot)
    assert "PASCAL_TEST_LEAKED_3057" not in os.environ
    assert os.environ["PASCAL_TEST_KEEP_3057"] == "before"
    assert os.environ["PASCAL_TEST_REMOVED_3057"] == "before"


def test_autouse_fixture_isolates_env_between_tests(tmp_path):
    """A first test that mutates os.environ must not affect the next."""
    (tmp_path / "conftest.py").write_text(
        CONFTEST.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "test_a.py").write_text(
        "import os\n"
        "def test_leaks():\n"
        "    os.environ['PASCAL_LEAK_3057'] = '1'\n"
        "    assert os.environ['PASCAL_LEAK_3057'] == '1'\n",
        encoding="utf-8",
    )
    (tmp_path / "test_b.py").write_text(
        "import os\n"
        "def test_sees_no_leak():\n"
        "    assert 'PASCAL_LEAK_3057' not in os.environ\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env.pop("PASCAL_LEAK_3057", None)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "."],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "2 passed" in proc.stdout
