"""TDD for engine.executor bounded check execution (issue #25)."""

import sys
from pathlib import Path

import pytest

from engine.executor import ephemeral_workspace, run_check


def test_evidence_text_never_includes_argv(tmp_path):
    """Regression #986: credential-bearing argv must not reach the LLM
    verify prompt via evidence_text."""
    result = run_check(
        [sys.executable, "-c", "print('ok')", "Bearer-SUPERSECRET-token"],
        workspace=tmp_path,
    )
    assert "SUPERSECRET" not in result.evidence_text()
    assert "argv=" not in result.evidence_text()
    assert "exit 0" in result.evidence_text()


def _kill_leftover(proc):
    """Test cleanup: never leak a check child when the regression fires."""
    import os
    import signal

    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001 — best-effort test cleanup
            pass


def _recording_popen(monkeypatch, wrapper_cls=None):
    """Patch executor's subprocess.Popen to record the real child procs."""

    from engine import executor as executor_mod

    real_popen = executor_mod.subprocess.Popen
    created = []

    if wrapper_cls is None:

        def popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            created.append(proc)
            return proc

    else:

        def popen(*args, **kwargs):
            wrapper = wrapper_cls(real_popen, *args, **kwargs)
            created.append(wrapper)
            return wrapper

    monkeypatch.setattr(executor_mod.subprocess, "Popen", popen)
    return created


def test_run_check_kills_child_on_keyboard_interrupt_during_wait_786(
    tmp_path, monkeypatch
):
    """Regression #786: KeyboardInterrupt during proc.wait() escaped with
    the check child still running in its own session (timeout gone)."""

    class InterruptingPopen:
        def __init__(self, real_popen, *args, **kwargs):
            self._proc = real_popen(*args, **kwargs)
            self._interrupted = False

        def __getattr__(self, name):
            return getattr(self._proc, name)

        def wait(self, timeout=None):
            if not self._interrupted:
                self._interrupted = True
                raise KeyboardInterrupt
            return self._proc.wait(timeout=timeout)

    created = _recording_popen(monkeypatch, InterruptingPopen)
    try:
        with pytest.raises(KeyboardInterrupt):
            run_check(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                workspace=tmp_path,
                timeout_s=30,
            )
        proc = created[0]._proc
        assert proc.poll() is not None, "check child orphaned after interrupt"
    finally:
        for wrapper in created:
            _kill_leftover(wrapper._proc)


def test_run_check_kills_child_on_reader_start_failure_786(tmp_path, monkeypatch):
    """Regression #786: a second reader Thread.start() raising RuntimeError
    escaped before cleanup and left the child running with no timeout."""
    import threading

    from engine import executor as executor_mod

    real_thread = threading.Thread
    starts = {"n": 0}

    class FailingSecondThread(real_thread):
        def start(self):
            starts["n"] += 1
            if starts["n"] == 2:
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(executor_mod.threading, "Thread", FailingSecondThread)
    created = _recording_popen(monkeypatch)
    try:
        with pytest.raises(RuntimeError, match="can't start new thread"):
            run_check(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                workspace=tmp_path,
                timeout_s=30,
            )
        assert created[0].poll() is not None, "check child orphaned after start failure"
    finally:
        for proc in created:
            _kill_leftover(proc)


def test_ephemeral_workspace_rejects_bad_content_as_valueerror_up_front_1273(
    tmp_path, monkeypatch
):
    """Regression #1273: non-str or lone-surrogate content must raise the
    documented ValueError before anything is written (no temp dir is even
    created, so a regression to mid-write validation fails)."""
    import tempfile

    from engine import executor as executor_mod

    created = []
    real_mkdtemp = tempfile.mkdtemp

    def tracking_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created.append(path)
        return path

    monkeypatch.setattr(executor_mod.tempfile, "mkdtemp", tracking_mkdtemp)
    for bad in (123, "x\ud800"):
        with pytest.raises(ValueError, match="workspace content"):
            with ephemeral_workspace({"a.py": "ok", "b.py": bad}):
                pass
    assert created == []
    # Control: valid content still populates the workspace.
    with ephemeral_workspace({"a.py": "ok"}) as root:
        assert (root / "a.py").read_text() == "ok"


def test_run_check_executes_and_captures(tmp_path):
    result = run_check(
        [sys.executable, "-c", "print(sum(range(10)))"],
        workspace=tmp_path,
    )
    assert result.returncode == 0
    assert result.stdout_tail.strip() == "45"
    assert result.timed_out is False and result.error is None
    assert "exit 0" in result.evidence_text()


def test_run_check_captures_stderr_tail_into_evidence(tmp_path):
    """#542: compilers/linters/make speak on stderr; the stderr tail
    must reach both stderr_tail and the verify evidence text on the
    normal-exit path (deleting the inclusion lines used to keep the
    whole suite green while losing the diagnostics)."""
    result = run_check(
        [
            sys.executable,
            "-c",
            "import sys; print('diag-err', file=sys.stderr); sys.exit(3)",
        ],
        workspace=tmp_path,
    )
    assert result.returncode == 3
    assert "diag-err" in result.stderr_tail
    assert "stderr (tail):" in result.evidence_text()
    assert "diag-err" in result.evidence_text()


def test_run_check_timeout_preserves_stderr_evidence(tmp_path):
    """#542: stderr emitted before a hang must survive into the
    timeout evidence, mirroring the stdout path."""
    result = run_check(
        [
            sys.executable,
            "-c",
            "import sys, time; "
            "print('pre-hang-diag', file=sys.stderr, flush=True); time.sleep(5)",
        ],
        workspace=tmp_path,
        # 1.0s (not 0.3s): the child must fork/exec a fresh
        # interpreter and flush stderr before the kill lands; on a
        # cold/loaded CI runner 0.3s can expire during startup (#542 review).
        timeout_s=1.0,
    )
    assert result.timed_out is True
    assert "pre-hang-diag" in result.stderr_tail
    assert "stderr (tail before timeout):" in result.evidence_text()
    assert "pre-hang-diag" in result.evidence_text()


def test_run_check_without_killpg_still_kills_and_returns(tmp_path, monkeypatch):
    """Regression #726: run_check called os.killpg unguarded on both the
    timeout and clean-exit kill paths. On Windows os.killpg does not
    exist, so every invocation raised AttributeError (breaking the
    never-raises contract on both paths). Simulate a build without
    killpg: both paths must fall back to killing the child and return a
    normal ExecutionResult."""
    from engine import executor as executor_mod

    monkeypatch.delattr(executor_mod.os, "killpg", raising=False)
    ok = run_check(
        [sys.executable, "-c", "print('ok')"], workspace=tmp_path, timeout_s=10
    )
    assert ok.returncode == 0
    assert ok.timed_out is False
    assert ok.error is None
    assert ok.stdout_tail.strip() == "ok"
    slow = run_check(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        workspace=tmp_path,
        timeout_s=0.3,
    )
    assert slow.timed_out is True
    assert slow.returncode is None


def test_run_check_env_is_scrubbed(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPER_SECRET_TOKEN", "leak-me-not")
    result = run_check(
        [
            sys.executable,
            "-c",
            "import os; print(os.environ.get('SUPER_SECRET_TOKEN', 'absent'))",
        ],
        workspace=tmp_path,
    )
    assert result.stdout_tail.strip() == "absent"
    assert "leak-me-not" not in result.evidence_text()


def test_run_check_timeout_is_reported(tmp_path):
    result = run_check(
        [
            sys.executable,
            "-c",
            "import sys, time; print('progress', flush=True); time.sleep(5)",
        ],
        workspace=tmp_path,
        timeout_s=0.3,
    )
    assert result.timed_out is True
    assert result.returncode is None
    assert "timed out" in result.evidence_text()
    # Output produced before the hang is preserved as evidence.
    assert "progress" in result.stdout_tail
    assert "progress" in result.evidence_text()


def _poll_absent(path, deadline: float) -> None:
    """Poll until *deadline*, failing immediately if the file appears.

    Replaces fixed proof-of-absence sleeps (#1647): a surviving
    descendant writes the marker quickly, so a failure is reported
    without waiting out the full grace window."""
    import time

    while time.monotonic() < deadline:
        assert not path.exists(), f"{path} was written by a surviving descendant"
        time.sleep(0.02)
    assert not path.exists()


def test_run_check_timeout_kills_grandchildren(tmp_path):
    """Regression #25 review: timeout kills the whole process group."""
    import time

    marker = tmp_path / "grandchild-lived.txt"
    script = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', "
        f"\"import time; time.sleep(0.4); open({str(marker)!r}, 'w').write('x')\"])\n"
        "time.sleep(30)\n"
    )
    result = run_check(
        [sys.executable, "-c", script],
        workspace=tmp_path,
        timeout_s=0.3,
    )
    assert result.timed_out is True
    _poll_absent(marker, time.monotonic() + 1.0)


def test_run_check_success_kills_lingering_grandchildren(tmp_path):
    """Regression #25 review: descendants must not outlive a successful check."""
    import time

    marker = tmp_path / "lingered.txt"
    script = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', "
        f"\"import time; time.sleep(0.4); open({str(marker)!r}, 'w').write('x')\"])\n"
        "print('done')\n"
    )
    started = time.time()
    result = run_check([sys.executable, "-c", script], workspace=tmp_path, timeout_s=10)
    elapsed = time.time() - started
    assert result.returncode == 0
    assert "done" in result.stdout_tail  # captured output not dropped
    assert elapsed < 5
    _poll_absent(marker, time.monotonic() + 1.0)


def test_run_check_forces_readers_off_pipes_held_by_escaped_descendant(tmp_path):
    """Regression #1329: a setsid descendant (new session, so the
    process-group kill cannot reach it) inheriting stdout/stderr
    keeps the pipes open after the child exits. run_check must not
    return with the reader threads still blocked in read() holding
    the pipe fds forever, and must flag the capture incomplete
    instead of silently dropping output. The escapee writes its pid
    to a marker so the test can clean it up."""
    import subprocess
    import threading
    import time

    marker = tmp_path / "escapee.pid"
    script = (
        "import subprocess, sys\n"
        f"gc = subprocess.Popen([sys.executable, '-c', "
        f"\"import os, time; open({str(marker)!r}, 'w').write(str(os.getpid())); time.sleep(6)\"], "
        "start_new_session=True)\n"
        "print('child-done', flush=True)\n"
    )
    started = time.time()
    result = run_check([sys.executable, "-c", script], workspace=tmp_path, timeout_s=20)
    elapsed = time.time() - started
    try:
        assert result.returncode == 0
        assert "child-done" in result.stdout_tail
        assert result.capture_incomplete is True
        assert "capture incomplete" in result.evidence_text()
        # Bounded by the join/close/re-join ladder, not by the
        # escapee's 30s life: run_check returned with readers dead
        # (asserted below) while the escapee was still asleep.
        assert marker.exists()
        # Bounded by the shared 5s join deadline + close/re-join ladder,
        # not by the escapee's lifetime (#1647): tight enough to catch a
        # regression to a sequential 10s join.
        assert elapsed < 8, elapsed
        time.sleep(0.5)
        leaked = [
            t
            for t in threading.enumerate()
            if t.is_alive() and "_drain_stream" in t.name
        ]
        assert leaked == []
    finally:
        # Clean up the escapee so CI does not leak a 30s sleeper.
        if marker.exists():
            try:
                pid = int(marker.read_text().strip())
                subprocess.run(["kill", "-9", str(pid)], capture_output=True)
            except (OSError, ValueError):
                pass


def test_run_check_close_is_bounded_by_escapee_1469(tmp_path):
    """Regression #1469: a silently-held pipe made stream.close() block
    in the reader's buffer lock for the escaped descendant's lifetime,
    so run_check was unbounded despite the join ladder. A long-lived
    (60s) escapee must not hold run_check past its ladder."""
    import subprocess
    import time

    marker = tmp_path / "escapee.pid"
    script = (
        "import subprocess, sys\n"
        f"subprocess.Popen([sys.executable, '-c', "
        f"\"import os, time; open({str(marker)!r}, 'w').write(str(os.getpid())); time.sleep(60)\"], "
        "start_new_session=True)\n"
        "print('child-done', flush=True)\n"
    )
    started = time.time()
    result = run_check([sys.executable, "-c", script], workspace=tmp_path, timeout_s=20)
    elapsed = time.time() - started
    try:
        assert result.returncode == 0
        assert result.capture_incomplete is True
        assert marker.exists()
        # 5s first join + ~0.1s stop poll + close/re-join; nowhere near
        # the 60s escapee (pre-fix this blocked the full 60s).
        assert elapsed < 15, f"run_check took {elapsed:.1f}s (unbounded close)"
    finally:
        if marker.exists():
            try:
                pid = int(marker.read_text().strip())
                subprocess.run(["kill", "-9", str(pid)], capture_output=True)
            except (OSError, ValueError):
                pass


def test_run_check_stdin_is_devnull(tmp_path):
    """A stdin-reading check gets EOF immediately, not the worker's stdin."""
    result = run_check(
        [sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))"],
        workspace=tmp_path,
        timeout_s=10,
    )
    assert result.returncode == 0
    assert result.stdout_tail.strip() == "''"
    assert result.timed_out is False


def test_evidence_text_spawn_failure_says_could_not_run(tmp_path):
    """Regression #974: spawn failure must say "could not run", not exit None."""
    result = run_check(["/definitely/not/a/real/binary-xyz"], workspace=tmp_path)
    assert result.error
    ev = result.evidence_text()
    assert "could not run" in ev
    assert result.error in ev
    assert "exit None" not in ev


def test_run_check_spawn_failure_is_result_not_raise(tmp_path):
    result = run_check(["/definitely/not/a/real/binary-xyz"], workspace=tmp_path)
    assert result.returncode is None
    assert result.error


def test_drain_stream_evicts_chunks_in_flight_779():
    """Regression #779: _drain_stream must evict chunks while reading so
    a chatty child's whole output is never buffered in memory; the final
    [-MAX_OUTPUT_CHARS:] slice alone would hide an unbounded buffer.
    Mutation-verified: deleting the while-eviction loop raises the
    tracemalloc peak from a few KB to ~20 MB."""
    import os
    import threading
    import tracemalloc

    from engine import executor as executor_mod

    # The reader polls a real descriptor, so feed it through a pipe.
    read_fd, write_fd = os.pipe()
    chunk = b"abcdefgh" * 512

    def _feed():
        with open(write_fd, "wb", buffering=0) as pipe:
            for _ in range(5120):  # ~20 MB total
                pipe.write(chunk)

    feeder = threading.Thread(target=_feed, daemon=True)
    sink: dict = {}
    tracemalloc.start()
    try:
        with open(read_fd, "rb", buffering=0) as stream:
            feeder.start()
            executor_mod._drain_stream(stream, sink, "out")
            feeder.join(timeout=10)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert sink["out"] == ("abcdefgh" * 500)[:4000]
    assert peak < 2_000_000, f"in-flight capture peak {peak} bytes"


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


def test_run_check_rejects_empty_or_invalid_argv(tmp_path):
    """#930: an empty argv (or one with empty/non-string items) returns
    an 'empty or invalid argv' result instead of raising."""
    result = run_check([], workspace=tmp_path)
    assert result.returncode is None
    assert result.error == "empty or invalid argv"
    for argv in ([""], ["true", ""], ["true", None]):
        result = run_check(argv, workspace=tmp_path)
        assert result.returncode is None
        assert result.error == "empty or invalid argv"
    # Control: a valid command still runs.
    ok = run_check([sys.executable, "-c", "print('ok')"], workspace=tmp_path)
    assert ok.returncode == 0 and ok.error is None


def test_scrubbed_env_drops_empty_and_relative_path_segments(tmp_path, monkeypatch):
    """Regression #879: _scrubbed_env preserved PATH verbatim. With
    PATH="" or a `.`/empty segment, execvp searches the ephemeral
    workspace — populated with PR-fetched files — so a bare-name
    check command (make/pytest) can be shadowed by a PR-planted
    executable of the same name in the workspace root, fabricating
    verification evidence. Empty and relative segments must be
    dropped; absolute segments kept; a sane absolute default pinned
    when nothing survives."""
    from engine.executor import _scrubbed_env

    cases = {
        "": "/usr/bin:/bin",
        ".": "/usr/bin:/bin",
        ".:/usr/bin": "/usr/bin",
        "bin:/usr/bin:/bin": "/usr/bin:/bin",
        "::/usr/bin:": "/usr/bin",
        "/usr/bin:/bin": "/usr/bin:/bin",
        "/opt/xustom/bin:/usr/bin": "/opt/xustom/bin:/usr/bin",
    }
    for given, expected in cases.items():
        monkeypatch.setenv("PATH", given)
        assert _scrubbed_env(tmp_path)["PATH"] == expected, given
    monkeypatch.delenv("PATH", raising=False)
    assert _scrubbed_env(tmp_path)["PATH"] == "/usr/bin:/bin"


def test_run_check_bare_name_not_shadowed_by_planted_workspace_binary(
    tmp_path, monkeypatch
):
    """Regression #879 (behavioral): with a broken worker PATH (""
    or "."-prefixed), a PR-planted executable in the workspace root
    must not resolve for a bare-name check command — execvp would
    otherwise search the workspace first."""
    import stat as _stat

    planted = tmp_path / "pascal-nonexistent-barecmd-879"
    planted.write_text("#!/bin/sh\necho PLANTED-EXECUTED\n")
    planted.chmod(planted.stat().st_mode | _stat.S_IWRITE | _stat.S_IXUSR)
    for broken in ("", ".", ".:/usr/bin"):
        monkeypatch.setenv("PATH", broken)
        result = run_check(["pascal-nonexistent-barecmd-879"], workspace=tmp_path)
        assert result.returncode is None, (broken, result)
        assert result.error, (broken, result)
        assert "PLANTED-EXECUTED" not in result.stdout_tail
        assert "PLANTED-EXECUTED" not in result.evidence_text()


def test_run_check_iterator_raising_mid_iteration_returns_error_1480(tmp_path):
    """Regression #1480: only TypeError was caught around tuple(argv), so
    an iterator raising RuntimeError mid-iteration escaped run_check's
    never-raises contract."""

    def badgen():
        yield "/bin/echo"
        raise RuntimeError("boom mid-iteration")

    result = run_check(badgen(), workspace=tmp_path)
    assert result.returncode is None
    assert result.error == "argv must be an iterable of strings"


def test_ephemeral_workspace_path_repr_refuses_unrepresentable_key():
    """#1627: a huge-int or deeply nested path key must raise the documented
    ValueError (via _describe), not a raw ValueError/RecursionError from repr."""
    nested = ()
    for _ in range(3000):
        nested = (nested,)
    for bad in (10**5000, nested):
        with pytest.raises(ValueError, match="unsafe workspace path"):
            with ephemeral_workspace({bad: "x"}):
                pass


def test_ephemeral_workspace_prefix_collision_raises_valueerror_before_write():
    """#1250: file/dir prefix collision ({"a","a/b"}) must raise the
    documented ValueError up front, not a raw FileExistsError mid-write."""
    for files in (
        {"a": "x", "a/b": "y"},
        {"a/b": "y", "a": "x"},
        {"a/b": "1", "a/b/c": "2"},
    ):
        with pytest.raises(ValueError):
            with ephemeral_workspace(files):
                pass


def test_ephemeral_workspace_rejects_case_folded_collisions_235(tmp_path):
    """Regression #235: on case-insensitive filesystems (APFS/NTFS)
    A.txt and a.txt are the same target, so write_text silently
    overwrote one file's content. Detect case-folded duplicates and
    file/dir prefix collisions up front as ValueError."""
    with pytest.raises(ValueError, match="collides"):
        with ephemeral_workspace({"A.txt": "one", "a.txt": "two"}):
            pass
    with pytest.raises(ValueError, match="collides"):
        with ephemeral_workspace({"pkg/Mod.py": "one", "PKG/mod.py": "two"}):
            pass
    # File/dir prefix collisions that differ only by case also collide.
    with pytest.raises(ValueError, match="collides"):
        with ephemeral_workspace({"Src/x.py": "one", "src": "two"}):
            pass
    # Distinct case-insensitive paths still work.
    with ephemeral_workspace({"A.txt": "one", "b.txt": "two"}) as root:
        assert (root / "A.txt").read_text() == "one"
        assert (root / "b.txt").read_text() == "two"


def test_ephemeral_workspace_collision_check_is_not_quadratic():
    """Regression #2257: collision validation used to compare every
    path against every prior path with startswith (O(N^2)). It must
    use directory-prefix tracking (set membership) instead — no
    pairwise startswith scan."""

    class CountingStr(str):
        collision_calls = 0

        def startswith(self, prefix, *args, **kwargs):
            # The absolute-path guard and pathlib join check "/";
            # collision comparisons pass a repo path prefix.
            if prefix != "/":
                CountingStr.collision_calls += 1
            return super().startswith(prefix, *args, **kwargs)

    files = {CountingStr(f"pkg{i}/mod{i}.py"): "x = 1\n" for i in range(40)}
    with ephemeral_workspace(files) as root:
        assert (root / "pkg39" / "mod39.py").read_text() == "x = 1\n"
    # Directory-prefix tracking uses set membership; the old pairwise
    # collision scan made N*(N-1) path-prefix startswith comparisons.
    assert CountingStr.collision_calls == 0


# ── #1284: bad input comes back as an ExecutionResult, never an exception ──


def test_bare_string_argv_is_refused(tmp_path):
    result = run_check("true", workspace=tmp_path)  # type: ignore[arg-type]
    assert result.returncode is None and result.timed_out is False
    assert result.error == "argv must be a list of strings, not one bare string"


def test_generator_argv_is_accepted(tmp_path):
    result = run_check(
        (part for part in [sys.executable, "-c", "print('gen')"]),
        workspace=tmp_path,
    )
    assert result.returncode == 0 and result.stdout_tail.strip() == "gen"


def test_non_iterable_argv_is_refused(tmp_path):
    result = run_check(42, workspace=tmp_path)  # type: ignore[arg-type]
    assert result.returncode is None
    assert result.error == "argv must be an iterable of strings"


def test_fraction_timeout_is_accepted_1481(tmp_path):
    """Regression #1481: Fraction timeouts worked pre-whitelist; accept
    numbers.Rational while keeping the finite/>0/overflow guards."""
    from fractions import Fraction

    result = run_check(
        [sys.executable, "-c", "print('ok')"],
        workspace=tmp_path,
        timeout_s=Fraction(5, 1),
    )
    assert result.returncode == 0 and result.stdout_tail.strip() == "ok"
    refused = run_check(["true"], workspace=tmp_path, timeout_s=Fraction(0, 1))
    assert refused.returncode is None
    assert "finite number above zero" in refused.error
    huge = run_check(["true"], workspace=tmp_path, timeout_s=Fraction(10**5000, 1))
    assert huge.returncode is None
    assert huge.error.startswith("timeout_s must be a finite number above zero")
    # The message embeds _describe(timeout_s) (bounded_repr limit=40),
    # never the 5000-digit Fraction repr.
    assert len(huge.error) < 200


@pytest.mark.parametrize(
    "timeout_s", ["5", float("nan"), float("inf"), None, 0, -1, True]
)
def test_unusable_timeout_is_refused(tmp_path, timeout_s):
    result = run_check(
        [sys.executable, "-c", "print('x')"], workspace=tmp_path, timeout_s=timeout_s
    )  # type: ignore[arg-type]
    assert result.returncode is None and result.timed_out is False
    assert (
        result.error
        == f"timeout_s must be a finite number above zero, got {timeout_s!r}"
    )


def test_run_check_refuses_a_timeout_too_nested_to_repr(tmp_path):
    """repr() of a deeply nested value raises RecursionError; run_check must not."""
    nested: list[object] = []
    for _ in range(10000):
        nested = [nested]
    result = run_check(["true"], workspace=tmp_path, timeout_s=nested)  # type: ignore[arg-type]
    assert result.returncode is None
    assert result.timed_out is False
    assert result.error == (
        "timeout_s must be a finite number above zero, got <unrepresentable value>"
    )


def test_a_positive_timeout_still_runs(tmp_path):
    result = run_check(
        [sys.executable, "-c", "print('ok')"], workspace=tmp_path, timeout_s=30
    )
    assert result.returncode == 0 and result.stdout_tail.strip() == "ok"


def test_run_check_refuses_a_timeout_too_large_for_a_float(tmp_path):
    """A huge int must be refused, not raise OverflowError out of run_check."""
    # 10**5000 is past int_max_str_digits, so even its repr raises ValueError.
    for value in (10**400, 10**1000, 10**5000):
        result = run_check(["true"], workspace=tmp_path, timeout_s=value)
        assert result.returncode is None
        assert result.timed_out is False
        assert "finite number above zero" in result.error
        assert len(result.error) < 200


def test_run_check_closes_streams_on_normal_path_1492(tmp_path):
    """Regression #1492: the normal-exit path must close stdout/stderr
    pipes, leaving no ResourceWarning after the result is GC'd."""
    import gc
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        result = run_check([sys.executable, "-c", "print('ok')"], workspace=tmp_path)
        del result
        gc.collect()
    leaked = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert leaked == []


def test_ephemeral_workspace_cleans_child_created_deep_tree_1435():
    """Regression #1435: a check command can create a 1200+ level nested
    directory tree via relative mkdir/chdir. Cleanup used shutil.rmtree,
    which recursed per level (RecursionError) or joined absolute paths
    past PATH_MAX (OSError ENAMETOOLONG), escaping the context exit and
    leaking the temp dir. Cleanup must be iterative and never raise."""
    import subprocess

    leaked = None
    with ephemeral_workspace({"seed.txt": "x = 1\n"}) as root:
        leaked = root
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import os\n"
                "for _ in range(1200):\n"
                "    os.mkdir('d')\n"
                "    os.chdir('d')\n",
            ],
            cwd=root,
            check=True,
            timeout=30,
        )
    assert not leaked.exists(), "deep tree temp dir leaked after context exit"


def test_ephemeral_workspace_cleanup_needs_few_descriptors_1435():
    """The deep tree must also be cleaned where `ulimit -n` is far below its
    depth, and with directories the check made inaccessible."""
    import os
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    here = os.open(".", os.O_RDONLY)
    # Leave room for the descriptors this process already has open.
    limit = max(int(fd) for fd in os.listdir("/dev/fd")) + 30
    try:
        with ephemeral_workspace({"seed.txt": "x = 1\n"}) as root:
            os.chdir(root)
            os.symlink("/", "link")
            for _ in range(400):
                os.mkdir("d")
                os.chdir("d")
            os.mkdir("locked", 0o000)
            os.fchdir(here)
            resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
        assert not root.exists()
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        os.fchdir(here)
        os.close(here)


def test_execution_result_has_no_write_only_argv_1602():
    """Regression #1602: ExecutionResult.argv had zero production readers."""
    from dataclasses import fields

    from engine.executor import ExecutionResult

    assert "argv" not in {field.name for field in fields(ExecutionResult)}


def test_run_check_decodes_child_output_as_utf8_under_ascii_locale_1484(tmp_path):
    """Regression #1484: under an ascii parent locale, UTF-8 child
    output was decoded with the parent locale and became U+FFFD; the
    Popen now pins encoding='utf-8' (matching the child's LANG)."""
    import os
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        LC_ALL="C",
        PYTHONCOERCECLOCALE="0",
        PYTHONUTF8="0",
        PYTHONIOENCODING="ascii",
    )
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "from engine.executor import run_check\n"
        "r = run_check([sys.executable, '-c', "
        "\"import sys; sys.stdout.buffer.write(b'caf\\\\xc3\\\\xa9-\\\\xc3\\\\xbc')\"], "
        f"workspace={str(tmp_path)!r})\n"
        "print(r.stdout_tail.strip().encode('unicode_escape').decode('ascii'))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "caf\\xe9-\\xfc"


def test_run_check_rejects_invalid_workspace_shape_and_absolutises_home_1437(
    tmp_path, monkeypatch
):
    """Regression #1437: workspace=None silently ran in the worker cwd;
    int escaped the never-raises contract; bytes corrupted HOME/cwd;
    a relative Path made HOME resolve inside the child's cwd. All must
    be clean error results and HOME/cwd must be the resolved workspace."""
    import sys
    from pathlib import Path

    py = sys.executable
    for bad in (None, 123, b"/tmp"):
        result = run_check([py, "-c", "print('ran')"], workspace=bad)
        assert result.returncode is None, bad
        assert "workspace" in (result.error or ""), bad
    (tmp_path / "ws").mkdir()
    monkeypatch.chdir(tmp_path)
    result = run_check(
        [py, "-c", "import os;print(os.getcwd());print(os.environ['HOME'])"],
        workspace=Path("ws"),
    )
    assert result.error is None and result.returncode == 0
    lines = result.stdout_tail.strip().splitlines()
    assert lines == [str((tmp_path / "ws").resolve())] * 2, lines


def test_run_check_post_kill_wait_is_bounded_566(tmp_path, monkeypatch):
    """Regression #566: a refused SIGKILL (PermissionError against a
    uid-dropping check) must not leave the post-timeout wait unbounded —
    the scripts/review.py twin already caps it, the engine copy did not."""
    import io
    import subprocess

    from engine import executor as executor_mod

    class _StubProc:
        def __init__(self):
            self.pid = 999999
            self.returncode = None
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")
            self.wait_calls: list[float | None] = []

        def wait(self, timeout=None):
            self.wait_calls.append(timeout)
            raise subprocess.TimeoutExpired("cmd", timeout)

    stub = _StubProc()
    monkeypatch.setattr(executor_mod.subprocess, "Popen", lambda *a, **k: stub)
    monkeypatch.setattr(
        executor_mod.os,
        "killpg",
        lambda *a, **k: (_ for _ in ()).throw(PermissionError("uid-dropping")),
    )
    result = executor_mod.run_check(["x"], workspace=tmp_path, timeout_s=0.5)
    assert result.timed_out is True
    assert result.returncode is None
    # The second wait (after the kill attempt) must carry a finite bound,
    # never None (the old unbounded `proc.wait()`).
    assert stub.wait_calls[0] == 0.5
    assert stub.wait_calls[1] is not None
    assert 0 < stub.wait_calls[1] <= executor_mod.KILL_WAIT_TIMEOUT_S


def test_ephemeral_workspace_rejects_nfc_nfd_filename_collision_1438():
    """Regression #1438: APFS stores both spellings of a name as one file,
    so the check ran against whichever content was written last."""
    nfc, nfd = "caf\u00e9.py", "cafe\u0301.py"
    for files in (
        {nfc: "a", nfd: "b"},
        {nfd: "a", nfc: "b"},
        {nfc: "a", nfd + "/x.py": "b"},
        {nfd + "/x.py": "a", nfc: "b"},
    ):
        with pytest.raises(ValueError):
            with ephemeral_workspace(files):
                pass
    with ephemeral_workspace({nfd: "a", "b.py": "b"}) as root:
        assert (Path(root) / nfc).read_text() == "a"


def test_ephemeral_workspace_cleanup_survives_taken_names_1435():
    """A check that creates the names the cleanup used to move directories
    to must not leave its tree behind."""
    from pathlib import Path

    with ephemeral_workspace({"a.py": "x = 1\n"}) as root:
        for i in range(1, 6):
            taken = Path(root) / f".pascal-cleanup-{i}"
            (taken / "sub").mkdir(parents=True)
            (taken / "sub" / "f.txt").write_text("x")
        (Path(root) / "d" / "e" / "f").mkdir(parents=True)
    assert not Path(root).exists()
