"""TDD for engine.executor bounded check execution (issue #25)."""
import sys

import pytest

from engine.executor import ephemeral_workspace, run_check


def test_run_check_executes_and_captures(tmp_path):
    result = run_check(
        [sys.executable, "-c", "print(sum(range(10)))"],
        workspace=tmp_path,
    )
    assert result.returncode == 0
    assert result.stdout_tail.strip() == "45"
    assert result.timed_out is False and result.error is None
    assert "exit 0" in result.evidence_text()


def test_run_check_env_is_scrubbed(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPER_SECRET_TOKEN", "leak-me-not")
    result = run_check(
        [sys.executable, "-c",
         "import os; print(os.environ.get('SUPER_SECRET_TOKEN', 'absent'))"],
        workspace=tmp_path,
    )
    assert result.stdout_tail.strip() == "absent"
    assert "leak-me-not" not in result.evidence_text()


def test_run_check_timeout_is_reported(tmp_path):
    result = run_check(
        [sys.executable, "-c",
         "import sys, time; print('progress', flush=True); time.sleep(5)"],
        workspace=tmp_path,
        timeout_s=0.3,
    )
    assert result.timed_out is True
    assert result.returncode is None
    assert "timed out" in result.evidence_text()
    # Output produced before the hang is preserved as evidence.
    assert "progress" in result.stdout_tail
    assert "progress" in result.evidence_text()


def test_run_check_timeout_kills_grandchildren(tmp_path):
    """Regression #25 review: timeout kills the whole process group."""
    import time

    marker = tmp_path / "grandchild-lived.txt"
    script = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', "
        f"\"import time; time.sleep(1.5); open({str(marker)!r}, 'w').write('x')\"])\n"
        "time.sleep(30)\n"
    )
    result = run_check(
        [sys.executable, "-c", script], workspace=tmp_path, timeout_s=0.3,
    )
    assert result.timed_out is True
    time.sleep(2.0)  # grandchild would have written by now if it survived
    assert not marker.exists()


def test_run_check_success_kills_lingering_grandchildren(tmp_path):
    """Regression #25 review: descendants must not outlive a successful check."""
    import time

    marker = tmp_path / "lingered.txt"
    script = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', "
        f"\"import time; time.sleep(1.5); open({str(marker)!r}, 'w').write('x')\"])\n"
        "print('done')\n"
    )
    started = time.time()
    result = run_check([sys.executable, "-c", script], workspace=tmp_path, timeout_s=10)
    elapsed = time.time() - started
    assert result.returncode == 0
    assert "done" in result.stdout_tail  # captured output not dropped
    assert elapsed < 5
    time.sleep(2.0)
    assert not marker.exists()


def test_run_check_stdin_is_devnull(tmp_path):
    """A stdin-reading check gets EOF immediately, not the worker's stdin."""
    result = run_check(
        [sys.executable, "-c",
         "import sys; print(repr(sys.stdin.read()))"],
        workspace=tmp_path, timeout_s=10,
    )
    assert result.returncode == 0
    assert result.stdout_tail.strip() == "''"
    assert result.timed_out is False


def test_run_check_spawn_failure_is_result_not_raise(tmp_path):
    result = run_check(["/definitely/not/a/real/binary-xyz"], workspace=tmp_path)
    assert result.returncode is None
    assert result.error


def test_run_check_output_is_capped(tmp_path):
    result = run_check(
        [sys.executable, "-c", "print('x' * 100000)"],
        workspace=tmp_path,
    )
    assert len(result.stdout_tail) <= 4000


def test_ephemeral_workspace_writes_and_cleans(tmp_path):
    with ephemeral_workspace({"src/a.py": "x = 1\n"}) as root:
        assert (root / "src" / "a.py").read_text() == "x = 1\n"
        workspace = root
    assert not workspace.exists()


def test_ephemeral_workspace_rejects_escaping_paths():
    with pytest.raises(ValueError):
        with ephemeral_workspace({"../evil.py": "x"}):
            pass
