"""End-to-end entrypoint boot test: delivery/entrypoint.sh.

Spins the real shell wrapper in a subprocess (server + worker as background
children of the shell), asserts /healthz comes up, then SIGTERMs the shell and
confirms the worker and server are both reaped (no orphans). This is the
contract a Docker deploy relies on, verified without a Docker host.

Children are tracked by parent PID, never by process name, so a long-running
delivery.server/worker daemon outside the test (e.g. a dev shell or the
production tunnel process) never interferes with the boot/reap assertions.
"""

import http.client
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ENTRYPOINT = REPO_ROOT / "delivery" / "entrypoint.sh"


def _free_port() -> int:
    """Ask the OS for an ephemeral port; close it so the server can bind it.

    Note: There's a theoretical race between closing the socket and the server
    binding the port. In practice this is extremely unlikely in a test environment.
    If it does happen, the test will fail with "Address already in use" and can be retried.
    """
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture()
def _boot_env(tmp_path):
    """Scratch ledger + test webhook secret + a real (nonempty) GitHub App
    private key so the worker can start and loop on an empty queue."""
    key_file = tmp_path / "app.pem"
    key_file.write_text("not-a-real-key-but-nonempty\n")
    port = _free_port()
    env = dict(os.environ)
    env.update(
        {
            "GITHUB_WEBHOOK_SECRET": "boot-test-secret",
            "GITHUB_WEBHOOK_HOST": "127.0.0.1",
            "GITHUB_WEBHOOK_PORT": str(port),
            "REVIEW_DELIVERY_DB": str(tmp_path / "delivery.sqlite3"),
            # worker vars (entrypoint's worker child reads these)
            "GITHUB_APP_ID": "1",
            "GITHUB_APP_PRIVATE_KEY_PATH": str(key_file),
                                    "REVIEW_MAX_REVIEW_COST_USD": "1.0",
            "REVIEW_MAX_COMPLETION_TOKENS": "1000",
            # The worker's ctor validates provider routes and refuses to
            # start keyless (engine.config.model_routes). CI has no real
            # keys in the environment — pin a dummy so the worker boots
            # and loops on the empty queue; REVIEW_DRY_RUN means it is
            # never used for a live call.
            "OPENROUTER_API_KEY": "boot-test-dummy-key",
            # pin dry-run: this boot test must never attempt a live GitHub POST
            "REVIEW_DRY_RUN": "true",
            # keep PYTHONPATH to the repo so `-m delivery.*` resolves
            "PYTHONPATH": str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
        }
    )
    return env, port


def _wait_healthz(port: int, timeout_s: float = 30.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/healthz")
            resp = conn.getresponse()
            ok = resp.status == 200
            conn.close()
            if ok:
                return True
        except (ConnectionRefusedError, OSError):
            pass
        time.sleep(0.5)
    return False


def _child_pids(parent: int) -> set[int]:
    """Direct children of `parent` (the entrypoint shell). Scoped by parent
    PID rather than process name, so unrelated delivery daemons are ignored."""
    out = subprocess.run(
        ["pgrep", "-P", str(parent)], capture_output=True, text=True
    ).stdout
    return {int(p) for p in out.split() if p.strip()}


def _pid_alive(pid: int) -> bool:
    """True if a process with this PID still exists (signal 0 probes only)."""
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _wait_until(predicate, timeout_s: float = 10.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.2)
    return predicate()


def test_entrypoint_exits_promptly_with_dead_server_code(tmp_path):
    """Regression #94: a server dying at startup ends the wait at once."""
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/bin/sh\nexit 42\n")
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())

    started = time.time()
    proc = subprocess.run(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    elapsed = time.time() - started
    assert proc.returncode == 42
    assert elapsed < 10, f"waited {elapsed:.1f}s for a dead server"
    assert "webhook server exited during startup (exit 42)" in proc.stderr


def test_entrypoint_surfaces_crash_signal_not_graceful(tmp_path):
    """Regression #94 review: SIGSEGV during boot must exit 139, not 0."""
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/bin/sh\nkill -SEGV $$\n")
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())

    proc = subprocess.run(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 139
    assert "exit 139" in proc.stderr


def test_entrypoint_server_termed_before_health_is_failure(tmp_path):
    """Regression #94 round 3: SIGTERM to the server child alone during
    startup is a failure (143), not a graceful 0 — only the entrypoint's
    own trap path is graceful."""
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/bin/sh\nkill -TERM $$\n")
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())

    proc = subprocess.run(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 143
    assert "exit 143" in proc.stderr


def test_entrypoint_clean_exit_before_health_is_failure(tmp_path):
    """Regression #94 round 2: server exiting 0 pre-health must exit 1."""
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/bin/sh\nexit 0\n")
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())

    started = time.time()
    proc = subprocess.run(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 1
    assert time.time() - started < 10
    assert "webhook server exited during startup (exit 0)" in proc.stderr


def _child_with(parent: int, needle: str) -> int | None:
    """Direct child of `parent` whose command line contains `needle`."""
    for pid in _child_pids(parent):
        out = subprocess.run(
            ["ps", "-o", "command=", "-p", str(pid)],
            capture_output=True, text=True,
        ).stdout
        if needle in out:
            return pid
    return None


def test_entrypoint_exits_when_server_dies_mid_run(_boot_env):
    """Regression #568/#200: if the server dies after startup, the
    entrypoint must notice, reap the worker, and exit — not sit
    foreground forever waiting only on the worker while /healthz is
    down and nothing restarts the container. The old script waited
    solely on WORKER_PID, so a dead server was silent."""
    env, port = _boot_env
    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert _wait_healthz(port), "webhook server did not become healthy"
        assert _wait_until(lambda: len(_child_pids(proc.pid)) >= 2), (
            "entrypoint did not spawn both server and worker children"
        )
                # Poll for BOTH children by cmdline instead of a fixed settle
        # sleep: CI spawn timing varies, the worker spawns only after
        # the server is healthy, and the supervision loop's transient
        # `sleep` child makes count/exclusion-based discovery unsound
        # (#588 review). If the entrypoint exits first (a child died at
        # startup), surface its stderr so the failure says why.
        server_pid = None
        worker_pid = None
        deadline = time.time() + 15.0
        while time.time() < deadline and (server_pid is None or worker_pid is None):
            if proc.poll() is not None:
                break
            if server_pid is None:
                server_pid = _child_with(proc.pid, "delivery.server")
            if worker_pid is None:
                worker_pid = _child_with(proc.pid, "delivery.worker")
            if server_pid is None or worker_pid is None:
                time.sleep(0.2)
        if server_pid is None or worker_pid is None:
            err = proc.stderr.read() if proc.poll() is not None else ""
            raise AssertionError(
                f"children not found (server={server_pid}, worker={worker_pid}, "
                f"entrypoint rc={proc.poll()}): {err[-2000:]}"
            )
        os.kill(server_pid, signal.SIGKILL)
        rc = proc.wait(timeout=15)
        assert rc != 0, "entrypoint exited 0 after the server was SIGKILLed"
        time.sleep(1.0)
        assert _wait_until(lambda: not _pid_alive(worker_pid)), (
            "worker survived the server's death"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_entrypoint_boots_and_reaps_children(_boot_env):
    env, port = _boot_env
    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert _wait_healthz(port), "webhook server did not become healthy"
        # The entrypoint spawns the server first, then (after healthz) the
        # worker — both as direct children of the shell. Poll for both.
        assert _wait_until(lambda: len(_child_pids(proc.pid)) >= 2), (
            "entrypoint did not spawn both server and worker children"
        )
        child_pids = _child_pids(proc.pid)

        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=15)
        assert rc == 0, f"entrypoint exited {rc}, want 0"

        # none of the entrypoint's children survive as orphans
        time.sleep(1.0)
        assert _wait_until(lambda: not any(
            _pid_alive(p) for p in child_pids
        )), "an entrypoint child survived SIGTERM"
        assert not _wait_healthz(port, timeout_s=2.0), "healthz still answering"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

def test_entrypoint_kills_term_ignoring_sibling(tmp_path):
    """Regression #588 review: sibling teardown sent SIGTERM then waited
    unboundedly — a worker that ignores/defers TERM (its mid-review
    path can run for minutes; #561) hung container exit forever with
    /healthz down. Teardown must escalate to SIGKILL after a grace."""
    # Fake curl: health probe passes instantly so the worker spawns.
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_curl = bindir / "curl"
    fake_curl.write_text("#!/bin/sh\nexit 0\n")
    fake_curl.chmod(0o755)
    # Fake python: server dies shortly after startup (exit 42) — delayed
    # so the worker reliably installs its TERM trap before teardown;
    # worker ignores TERM and loops forever, so only a KILL escalation
    # after the grace can reap it.
    fake_python = bindir / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        "  delivery.server) sleep 2; exit 42 ;;\n"
        "  delivery.worker) trap '' TERM; while :; do sleep 1; done ;;\n"
        "esac\n"
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())

    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
    )
    try:
        started = time.time()
        try:
            rc = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            raise AssertionError(
                "entrypoint hung in sibling teardown (no SIGKILL escalation)"
            ) from None
        elapsed = time.time() - started
        assert rc == 42, f"expected server's 42, got {rc}"
        # The worker ignores TERM, so exit is impossible before the
        # grace expires and the KILL lands — and must not hang past it.
        assert elapsed >= 9, f"teardown finished in {elapsed:.1f}s, before the grace"
        assert elapsed < 25, f"teardown took {elapsed:.1f}s"
        err = proc.stderr.read()
        assert "webhook server exited mid-run (exit 42)" in err
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=5)


def test_entrypoint_health_wait_bypasses_proxy(tmp_path):
    """Regression #701: in a proxied environment the loopback
    readiness probe must not be routed through http_proxy — curl
    honours the proxy env vars, so without --noproxy the entrypoint
    waits 30s and exits 1 against a healthy server (502 from the
    proxy, or forever against a hanging one).

    Pins both loopback curl callsites: the entrypoint health-wait
    here, and the Dockerfile HEALTHCHECK in
    test_delivery_deploy_boot."""
    server_py = tmp_path / "fake_server.py"
    server_py.write_text(
        "import os, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "port = int(os.environ.get('GITHUB_WEBHOOK_PORT', '0'))\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        if self.path == '/healthz':\n"
        "            self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
        "        else:\n"
        "            self.send_response(404); self.end_headers()\n"
        "    def log_message(self, *a): pass\n"
        "srv = HTTPServer(('127.0.0.1', port), H)\n"
        "open(os.environ['FAKE_MARKER'], 'w').close()\n"
        "srv.serve_forever()\n"
    )
    marker = tmp_path / "served"
    log = tmp_path / "calls.log"
    fake_python = tmp_path / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        f": >> {log}\n"
        f"if [ \"$1\" = \"-m\" ] && [ \"$2\" = \"delivery.server\" ]; then\n"
        f"  printf 'server\\n' >> {log}\n"
        f"  exec {sys.executable} \"$@\" > {tmp_path}/server-out.txt 2>&1\n"
        f"fi\n"
        f"printf 'other:%s\\n' \"$*\" >> {log}\n"
        f"printf '%s\\n' \"$*\" > {tmp_path}/other-args.txt\n"
        "exit 0\n"
    )
    fake_python.chmod(0o755)
    port = _free_port()
    env = dict(os.environ)
    env.update(
        {
            "PYTHON": str(fake_python),
            "GITHUB_WEBHOOK_PORT": str(port),
            "FAKE_MARKER": str(marker),
            # Blackhole proxy: anything routed here dies slowly.
            "http_proxy": "http://127.0.0.1:9",
            "https_proxy": "http://127.0.0.1:9",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "no_proxy": "",
            "NO_PROXY": "",
            "PYTHONPATH": str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
        }
    )
    # The fake server runs under the real interpreter; the entrypoint
    # spawns it via the PYTHON shim. Point the shim's re-exec at the
    # fake server script by overriding the -m module resolution is
    # overkill — instead make delivery.server importable as the fake
    # by putting the fake's directory first on PYTHONPATH with a
    # delivery/server.py shadow? Simpler: the shim execs real python
    # -m delivery.server, but we replace that module via sitecustomize-
    # free approach: write the fake into a temp package dir ahead of
    # the repo on PYTHONPATH.
    pkg = tmp_path / "fakepkg" / "delivery"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "server.py").write_text(server_py.read_text())
    env["PYTHONPATH"] = str(tmp_path / "fakepkg") + os.pathsep + env["PYTHONPATH"]

    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # The worker spawn line in the log proves the health wait
        # passed: without the proxy bypass the loop would wait ~30s
        # then exit 1 against a server that answered at once.
        ok = _wait_until(
            lambda: log.exists() and "other:-m delivery.worker" in log.read_text(),
            timeout_s=20,
        )
        assert ok, (
            "entrypoint never spawned the worker under a blackhole "
            "http_proxy; "
            f"log={log.read_text() if log.exists() else '<none>'!r} "
            f"server_out={(tmp_path / 'server-out.txt').read_text(errors='replace')[:500]!r}"
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
