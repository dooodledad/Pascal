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
import re
import shlex
import shutil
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


def _rsa_pem() -> bytes:
    """A real key: GitHubApp parses it at construction (#307)."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    return rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


@pytest.fixture()
def _boot_env(tmp_path):
    """Scratch ledger + test webhook secret + a real (nonempty) GitHub App
    private key so the worker can start and loop on an empty queue."""
    key_file = tmp_path / "app.pem"
    key_file.write_bytes(_rsa_pem())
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
            # #1648: 0.1s poll granularity instead of 1s so these boot
            # tests do not burn whole seconds per supervision poll.
            "POLL_S": "0.1",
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


def _healthz_answering(port: int) -> bool:
    """One-shot /healthz probe (no retry wait) — #1648."""
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        ok = resp.status == 200
        conn.close()
        return ok
    except (ConnectionRefusedError, OSError):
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
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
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
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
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
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 1
    assert time.time() - started < 10
    assert "webhook server exited during startup (exit 0)" in proc.stderr


def _child_with(parent: int, needle: str) -> int | None:
    """Direct child of `parent` whose command line contains `needle`."""
    for pid in _child_pids(parent):
        out = subprocess.run(
            ["ps", "-o", "command=", "-p", str(pid)],
            capture_output=True,
            text=True,
        ).stdout
        if needle in out:
            return pid
    return None


def test_entrypoint_reads_webhook_host_from_dotenv_526(_boot_env, tmp_path):
    """Regression #526: a GITHUB_WEBHOOK_HOST set only in .env must not be
    overridden by the entrypoint's container default (0.0.0.0). The
    effective host is exported to the server child and drives the
    readiness probe's address derivation (::1 probes [::1])."""
    env, port = _boot_env
    env.pop("GITHUB_WEBHOOK_HOST", None)
    env["GITHUB_WEBHOOK_PORT"] = str(port)
    env["HEALTH_WAIT_TRIES"] = "1"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    probe_log = tmp_path / "probes.log"
    fake_curl = bindir / "curl"
    fake_curl.write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{probe_log}"\nexit 0\n')
    fake_curl.chmod(0o755)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    (tmp_path / ".env").write_text("GITHUB_WEBHOOK_HOST=::1\n")
    # #319: the script runs from its own repo root, so install a copy under
    # tmp_path to make that directory (and its .env) the root.
    copy = tmp_path / "delivery" / "entrypoint.sh"
    copy.parent.mkdir()
    copy.write_text(ENTRYPOINT.read_text())
    proc = subprocess.Popen(
        ["sh", str(copy)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert _wait_until(
            lambda: (
                probe_log.exists() and f"[::1]:{port}/healthz" in probe_log.read_text()
            )
        ), (
            "entrypoint probed the container default 127.0.0.1 instead of the "
            f".env host: {probe_log.read_text() if probe_log.exists() else ''}"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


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
        # _wait_until already polls: no fixed settle sleep (#1648).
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
        # (#1648: _wait_until polls; no fixed settle sleep).
        assert _wait_until(lambda: not any(_pid_alive(p) for p in child_pids)), (
            "an entrypoint child survived SIGTERM"
        )
        # A single refused-connect probe proves the server is down (#1648):
        # polling to a 2s timeout only burned 2s proving the negative.
        assert not _healthz_answering(port), "healthz still answering"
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
        "  delivery.server) sleep 0.5; exit 42 ;;\n"
        "  delivery.worker) trap '' TERM; while :; do sleep 1; done ;;\n"
        "esac\n"
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())
    # #838: shrink the sibling-teardown grace so the test does not
    # burn the production 10s in real time; the script defaults to
    # 10 when TERM_GRACE_S is unset/invalid.
    env["TERM_GRACE_S"] = "1"

    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        started = time.time()
        try:
            rc = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            raise AssertionError(
                "entrypoint hung in sibling teardown (no SIGKILL escalation)"
            ) from None
        elapsed = time.time() - started
        assert rc == 42, f"expected server's 42, got {rc}"
        # The worker ignores TERM, so exit is impossible before the
        # grace expires and the KILL lands — and must not hang past it.
        # #1648: server child sleeps 0.5s before dying, then the 1s
        # grace runs out before the KILL (~1.5s total). Without the grace
        # loop (immediate KILL, the exact #588 harm) it ends at ~0.5s, so
        # a bound just under 1.5s still fails it (#1615).
        assert elapsed >= 1.4, f"teardown finished in {elapsed:.1f}s, before the grace"
        assert elapsed < 10, f"teardown took {elapsed:.1f}s"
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
        f'if [ "$1" = "-m" ] && [ "$2" = "delivery.server" ]; then\n'
        f"  printf 'server\\n' >> {log}\n"
        # Run the fake server SCRIPT directly: via -m, cwd (repo root)
        # shadows PYTHONPATH and the real delivery.server would run
        # instead of the fake (observed on CI: missing secret env).
        f"  exec {sys.executable} {server_py} > {tmp_path}/server-out.txt 2>&1\n"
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


def test_entrypoint_health_wait_curl_has_timeouts(tmp_path):
    """Regression #201: the readiness curl had no connect/max timeout, so
    a server that accepts connections but never answers blocked curl
    forever and the HEALTH_WAIT_TRIES cap never fired."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_log = tmp_path / "curl-args.txt"
    fake_curl = bin_dir / "curl"
    fake_curl.write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" > {args_log}\nexit 0\n')
    fake_curl.chmod(0o755)
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/bin/sh\nexit 0\n")
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env.update(
        {
            "PATH": str(bin_dir) + os.pathsep + env.get("PATH", ""),
            "PYTHON": str(fake_python),
            "GITHUB_WEBHOOK_PORT": str(_free_port()),
            "HEALTH_WAIT_TRIES": "2",
        }
    )
    proc = subprocess.run(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    args = args_log.read_text()
    assert "--connect-timeout 2" in args
    assert "--max-time 3" in args
    assert "--noproxy *" in args


def test_entrypoint_shutdown_waits_for_children_termed_grace_before_exit_318(tmp_path):
    """Regression #318: _shutdown sent TERM then exited 0 immediately.
    As PID 1 that SIGKILLs the namespace before children can flush WAL
    or finish cleanup. The trap must TERM both, wait a bounded grace
    (shared), escalate to KILL for survivors, then exit 0."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_curl = bindir / "curl"
    fake_curl.write_text("#!/bin/sh\nexit 0\n")
    fake_curl.chmod(0o755)
    server_marker = tmp_path / "server-cleaned"
    worker_pidfile = tmp_path / "worker.pid"
    fake_python = bindir / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        "  delivery.server)\n"
        f"    trap 'sleep 1; echo done > \"{server_marker}\"; exit 0' TERM\n"
        "    while :; do sleep 0.1; done ;;\n"
        "  delivery.worker)\n"
        f'    echo $$ > "{worker_pidfile}"\n'
        "    trap '' TERM\n"
        "    while :; do sleep 1; done ;;\n"
        "esac\n"
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())
    env["TERM_GRACE_S"] = "2"

    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert _wait_until(
            lambda: (
                worker_pidfile.exists() and worker_pidfile.read_text().strip().isdigit()
            ),
            timeout_s=10,
        ), "worker did not start"
        worker_pid = int(worker_pidfile.read_text().strip())
        started = time.time()
        proc.send_signal(signal.SIGTERM)
        try:
            rc = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            raise AssertionError("entrypoint hung waiting for children") from None
        elapsed = time.time() - started
        assert rc == 0, f"entrypoint exited {rc}, want 0"
        # The graceful server must have finished its TERM cleanup BEFORE
        # the entrypoint returned (PID 1 exit would SIGKILL it).
        assert server_marker.exists(), (
            "entrypoint exited before its TERM'd child finished cleanup"
        )
        assert elapsed >= 0.8, f"shutdown returned too early: {elapsed:.2f}s"
        assert elapsed < 6, f"shutdown ignored bounded grace: {elapsed:.2f}s"
        # TERM-ignoring worker still got KILL escalation and was reaped.
        assert _wait_until(lambda: not _pid_alive(worker_pid), timeout_s=3), (
            "TERM-ignoring child survived entrypoint shutdown"
        )
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=5)


def test_entrypoint_shutdown_terms_both_children_before_sharing_grace(tmp_path):
    """Review #3138: the trap used a per-child `_reap`, which serializes
    the grace — the server's reap could burn the whole TERM_GRACE_S
    before the worker was even signalled, doubling worst-case stop time
    and delaying the worker's graceful drain. TERM both first, then wait
    one shared grace.

    The fake server defers its TERM cleanup until a release file exists
    (a stand-in for a slow flush); the worker records its TERM at once.
    With a shared TERM the worker marker appears promptly, long before
    the grace expires; a sequential per-child reap only TERMs the worker
    after the server's full grace."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_curl = bindir / "curl"
    fake_curl.write_text("#!/bin/sh\nexit 0\n")
    fake_curl.chmod(0o755)
    # Avoid the entrypoint's real `python3 -c` import helpers.
    fake_python3 = bindir / "python3"
    fake_python3.write_text("#!/bin/sh\nexit 1\n")
    fake_python3.chmod(0o755)
    release = tmp_path / "release"
    server_termed = tmp_path / "server-termed"
    worker_termed = tmp_path / "worker-termed"
    worker_pidfile = tmp_path / "worker.pid"
    fake_python = bindir / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        "  delivery.server)\n"
        f"    trap 'touch {server_termed}; "
        f"_n=0; while [ ! -e {release} ] && [ $_n -lt 100 ]; do sleep 0.1; "
        "_n=$((_n + 1)); done; exit 0' TERM\n"
        "    while :; do sleep 0.1; done ;;\n"
        "  delivery.worker)\n"
        f'    echo $$ > "{worker_pidfile}"\n'
        f"    trap 'touch {worker_termed}; exit 0' TERM\n"
        "    while :; do sleep 0.1; done ;;\n"
        "esac\n"
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())
    # Long enough that a sequential reap cannot hide: the worker would
    # only be TERMed after this grace expires.
    env["TERM_GRACE_S"] = "5"

    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        # The worker starts after the (instantly healthy) server.
        assert _wait_until(
            lambda: (
                worker_pidfile.exists() and worker_pidfile.read_text().strip().isdigit()
            ),
            timeout_s=10,
        ), "worker did not start"
        proc.send_signal(signal.SIGTERM)
        assert _wait_until(lambda: server_termed.exists(), timeout_s=3), (
            "server was not TERMed by the shutdown trap"
        )
        assert _wait_until(lambda: worker_termed.exists(), timeout_s=2), (
            "worker was not TERMed until the server's grace expired "
            "(serialized per-child reap)"
        )
        release.write_text("go\n")
        try:
            rc = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            raise AssertionError("entrypoint hung after shared-grace TERM") from None
        assert rc == 0, f"entrypoint exited {rc}, want 0"
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=5)


def test_entrypoint_shutdown_survives_term_failure_and_still_reaps_children(tmp_path):
    """Review #3138: the SIGTERM trap called `_term` guarded by `|| true`
    under `set -e`. A non-zero `_term` must not abort `_shutdown` mid-
    cleanup, exiting non-zero and skipping the sibling/grace/KILL
    escalation. It must tolerate the failure and still reap both children
    and exit 0."""
    src = ENTRYPOINT.read_text()
    patched_src = src.replace(
        "_term() {\n",
        "_term() {\n    # Simulated failure: return non-zero without signalling.\n"
        "    return 1\n",
        1,
    )
    assert patched_src != src
    # Hold the script in the `set -e` window between capturing the worker
    # PID and the post-startup `set +e`; a signal there runs _shutdown with
    # both PIDs set while errexit is still active. Use a loop of short
    # foreground sleeps (not a blocking FIFO read): the shell runs the
    # pending trap once the current short sleep returns.
    marker = tmp_path / "pre-supervise.marker"
    pause = (
        f"touch {shlex.quote(str(marker))}\n"
        "_pre_n=0\n"
        'while [ "$_pre_n" -lt 300 ]; do sleep 0.1; _pre_n=$((_pre_n + 1)); done\n'
    )
    assert patched_src.count("set +e\n") == 1
    patched_src = patched_src.replace("set +e\n", pause + "set +e\n", 1)
    copy = tmp_path / "delivery" / "entrypoint.sh"
    copy.parent.mkdir()
    copy.write_text(patched_src)

    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_curl = bindir / "curl"
    fake_curl.write_text("#!/bin/sh\nexit 0\n")
    fake_curl.chmod(0o755)
    # Avoid the entrypoint's real `python3 -c` import helpers (slow under
    # load); a failure just keeps the safe defaults.
    fake_python3 = bindir / "python3"
    fake_python3.write_text("#!/bin/sh\nexit 1\n")
    fake_python3.chmod(0o755)
    server_pidfile = tmp_path / "server.pid"
    worker_pidfile = tmp_path / "worker.pid"
    fake_python = bindir / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        f"  delivery.server) echo $$ > {server_pidfile}; "
        "trap '' TERM; while :; do sleep 1; done ;;\n"
        f"  delivery.worker) echo $$ > {worker_pidfile}; "
        "trap '' TERM; while :; do sleep 1; done ;;\n"
        "esac\n"
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())
    env["TERM_GRACE_S"] = "1"

    proc = subprocess.Popen(
        ["sh", str(copy)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert _wait_until(
            lambda: (
                server_pidfile.exists()
                and server_pidfile.read_text().strip().isdigit()
                and worker_pidfile.exists()
                and worker_pidfile.read_text().strip().isdigit()
                and marker.exists()
            ),
            timeout_s=10,
        ), "children did not start"
        server_pid = int(server_pidfile.read_text().strip())
        worker_pid = int(worker_pidfile.read_text().strip())
        proc.send_signal(signal.SIGTERM)
        try:
            rc = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            raise AssertionError("entrypoint hung on reap failure") from None
        assert rc == 0, f"entrypoint exited {rc}, want 0"
        assert _wait_until(
            lambda: not _pid_alive(server_pid) and not _pid_alive(worker_pid),
            timeout_s=3,
        ), "a child survived entrypoint shutdown after _reap failure"
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=5)


def test_entrypoint_health_timeout_reaps_term_ignoring_server(tmp_path):
    """Regression #1000: the health-wait timeout path TERM-killed the
    server and exited immediately — no wait, no grace/KILL escalation —
    orphaning a TERM-ignoring server. It must reuse _reap (bounded
    TERM_GRACE_S, then KILL, then wait)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    curl_log = tmp_path / "curl.log"
    alive_marker = tmp_path / "server.alive"
    fake_curl = bindir / "curl"
    # The wait keeps the now-fast health loop from reaching _reap before
    # the fake server has installed its TERM trap.
    fake_curl.write_text(
        "#!/bin/sh\n"
        f"while [ ! -e {alive_marker} ]; do /bin/sleep 0.01; done\n"
        f"echo probe >> {curl_log}\nexit 7\n"
    )
    fake_curl.chmod(0o755)
    # Every `sleep N` the entrypoint asks for is recorded, not served.
    sleep_log = tmp_path / "sleep.log"
    fake_sleep = bindir / "sleep"
    fake_sleep.write_text(
        f'#!/bin/sh\necho "$1" >> {sleep_log}\nexec /bin/sleep 0.01\n'
    )
    fake_sleep.chmod(0o755)
    # Server ignores TERM and loops; only the _reap KILL escalation
    # after TERM_GRACE_S can reap it. Records its PID for the orphan check.
    pidfile = tmp_path / "server.pid"
    fake_python = bindir / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        f"echo $$ > {pidfile}\n"
        "trap '' TERM\n"
        f"touch {alive_marker}\n"
        "while :; do /bin/sleep 1; done\n"
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())
    env["TERM_GRACE_S"] = "1"

    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        try:
            rc = proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            raise AssertionError(
                "entrypoint hung on the health-timeout path (no bounded reap)"
            ) from None
        assert rc == 1, f"expected 1, got {rc}"
        # The health budget is 30 probes one second apart; the reap then
        # waits TERM_GRACE_S (1) more second before KILL.
        assert len(curl_log.read_text().splitlines()) == 30
        assert sleep_log.read_text().split() == ["1"] * 30
        err = proc.stderr.read()
        assert "did not become healthy" in err
        # The TERM-ignoring server must not survive as an orphan.
        server_pid = int(pidfile.read_text().strip())
        assert _wait_until(lambda: not _pid_alive(server_pid), timeout_s=5), (
            "TERM-ignoring server orphaned on the health-timeout path"
        )
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=5)


def test_entrypoint_runs_from_any_cwd_and_dockerfile_is_absolute_319(tmp_path):
    """Regression #319: the entrypoint shell script assumed cwd == repo
    root (`python -m delivery.*`), and the Dockerfile used a relative
    ENTRYPOINT path. The script must cd to the repo root derived from
    its own location, and the Dockerfile must invoke the absolute path."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_curl = bindir / "curl"
    fake_curl.write_text("#!/bin/sh\nexit 0\n")
    fake_curl.chmod(0o755)
    pwd_log = tmp_path / "pwd.log"
    fake_python = bindir / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        f'pwd >> "{pwd_log}"\n'
        'case "$2" in\n'
        "  delivery.server) sleep 0.2; exit 42 ;;\n"
        "  delivery.worker) exit 0 ;;\n"
        "esac\n"
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())
    env["TERM_GRACE_S"] = "1"

    proc = subprocess.run(
        ["sh", str(ENTRYPOINT)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 42, proc.stderr
    logged = pwd_log.read_text().splitlines()
    assert logged, "entrypoint never spawned its children"
    assert all(
        os.path.realpath(line) == os.path.realpath(REPO_ROOT) for line in logged
    ), logged

    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    assert 'ENTRYPOINT ["sh", "/app/delivery/entrypoint.sh"]' in dockerfile


def test_entrypoint_midrun_child_sigterm_is_failure_not_graceful(tmp_path):
    """Regression #999: a child SIGTERMed mid-run (143) is a failure,
    not a graceful exit 0 — genuine entrypoint shutdowns go through
    the _shutdown trap (exit 0) and never reach the post-health
    mapping, so masking 143/130 as 0 hid independent child deaths
    from restart=on-failure supervisors."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_curl = bindir / "curl"
    fake_curl.write_text("#!/bin/sh\nexit 0\n")
    fake_curl.chmod(0o755)
    fake_python = bindir / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        "  delivery.server) sleep 0.5; kill -TERM $$ ;;\n"
        "  delivery.worker) trap '' TERM; while :; do sleep 1; done ;;\n"
        "esac\n"
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())
    env["TERM_GRACE_S"] = "1"

    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        try:
            rc = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            raise AssertionError("entrypoint hung after mid-run SIGTERM") from None
        assert rc == 143, f"expected 143, got {rc}"
        err = proc.stderr.read()
        assert "webhook server exited mid-run (exit 143)" in err
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=5)


@pytest.mark.parametrize(
    ("worker_body", "expected_rc"),
    [
        ("sleep 2; kill -TERM $$", 143),
        ("sleep 2; exit 3", 3),
    ],
)
def test_entrypoint_worker_exit_after_health_propagates_439(
    tmp_path, worker_body, expected_rc
):
    """Regression #439: after the worker is spawned post-health, its exit
    code must propagate (and its sibling be reaped). The old stale issue
    text described a 143/130->0 mapping, but #999 removed that mapping:
    a child signalled mid-run is a failure, never a clean exit 0."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_curl = bindir / "curl"
    fake_curl.write_text("#!/bin/sh\nexit 0\n")
    fake_curl.chmod(0o755)
    pidfile = tmp_path / "server.pid"
    fake_python = bindir / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        f"  delivery.server) echo $$ > {pidfile}; "
        "trap '' TERM; while :; do sleep 1; done ;;\n"
        f"  delivery.worker) {worker_body} ;;\n"
        "esac\n"
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())
    env["TERM_GRACE_S"] = "1"

    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        try:
            rc = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            raise AssertionError("entrypoint hung after worker exited") from None
        assert rc == expected_rc, f"expected {expected_rc}, got {rc}"
        err = proc.stderr.read()
        assert f"delivery worker exited mid-run (exit {expected_rc})" in err, (
            f"missing worker exit diagnostic: {err!r}"
        )
        assert pidfile.exists(), "server never recorded its pid"
        assert _wait_until(
            lambda: not _pid_alive(int(pidfile.read_text().strip())), timeout_s=5
        ), "server sibling orphaned after worker exited"
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=5)


@pytest.mark.parametrize(
    ("role", "var"),
    [("delivery.server", "SERVER_PID"), ("delivery.worker", "WORKER_PID")],
)
def test_entrypoint_sigterm_between_spawn_and_pid_capture_reaps_child(
    tmp_path, role, var
):
    """Regression #1613: a SIGTERM landing after the fork (`cmd &`) but
    before the PID capture (`PID=$!`) ran _shutdown with an empty PID and
    exited 0, orphaning the just-forked child. Make the race deterministic
    by inserting a blocking FIFO `read` between the spawn and the capture:
    the signal interrupts the read (POSIX trap handling) while `_SPAWNING`
    is set, so the trap runs inside the exact window. Without the deferral
    the trap would exit 0 and orphan the child; with it, the pending
    shutdown reaps the child once the PID is captured."""
    src = ENTRYPOINT.read_text()
    fifo = tmp_path / "spawn-window.fifo"
    os.mkfifo(fifo)
    spawn_line = f'"$PYTHON" -m {role} &'
    pattern = re.compile(rf"({re.escape(spawn_line)})\n( *){var}=\$!")
    assert pattern.search(src), f"spawn/capture pair for {var} not found"
    fifo_read = f"read _spawn_window < {shlex.quote(str(fifo))} || true"
    patched_src = pattern.sub(
        lambda m: f"{m.group(1)}\n{m.group(2)}{fifo_read}\n{m.group(2)}{var}=$!",
        src,
        count=1,
    )
    patched = tmp_path / "entrypoint.sh"
    patched.write_text(patched_src)
    patched.chmod(0o755)

    pidfile = tmp_path / "pids"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_curl = bindir / "curl"
    fake_curl.write_text("#!/bin/sh\nexit 0\n")
    fake_curl.chmod(0o755)
    fake_python = bindir / "python"
    fake_python.write_text(
        f'#!/bin/sh\necho "$2 $$" >> {pidfile}\nwhile :; do sleep 0.1; done\n'
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())

    proc = subprocess.Popen(
        ["sh", str(patched)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        # Wait until the target child has recorded its PID (it is running,
        # fork has happened) — the parent is still inside the widened
        # window before capturing $!. Signal now, in that window.
        assert _wait_until(
            lambda: pidfile.exists() and role in pidfile.read_text(), timeout_s=5
        ), "target child did not start"
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=10)
        assert rc == 0, f"entrypoint exited {rc}, want 0"
        child_pids = [
            int(line.split()[-1]) for line in pidfile.read_text().splitlines()
        ]
        assert child_pids, "child PID was not recorded"
        assert _wait_until(
            lambda: not any(_pid_alive(p) for p in child_pids), timeout_s=5
        ), "a child spawned before PID capture survived as an orphan"
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=5)


@pytest.mark.parametrize("grace", ["9999", "999999999", "99999999999999999999999999"])
def test_entrypoint_huge_term_grace_falls_back_to_default(tmp_path, grace):
    """Regression #851: TERM_GRACE_S accepted all-digit values at any
    magnitude — a moderate-huge typo (e.g. '999999999') made _reap's
    [ -lt ] loop effectively unbounded (teardown hang, #588 harm),
    and an overflow-length digit string made test error rc=2, exiting
    the loop immediately and zeroing the grace (mid-review SIGKILL).
    #1617: '9999' is 4 digits, so it passes the case statement's length
    arm (?????* handles >=5 chars) and actually reaches the magnitude
    clamp; without it, deleting the clamp kept these tests green.
    All must fall back to the 10s default, and no 'integer expression
    expected' leaks to stderr.

    #1317: the old version proved the fallback by waiting the real 10s
    grace twice (~26s of suite). Instead, a patched copy of the
    entrypoint records each _reap grace iteration to a file (same
    source-patching style as the spawn-window race test above): the
    fallback yields exactly 10 recorded iterations almost instantly
    (zeroed -> 0; unclamped huge -> far more and the test times out)."""
    real_sleep = shutil.which("sleep") or "/bin/sleep"
    sleep_log = tmp_path / "reap-sleeps.log"
    source = ENTRYPOINT.read_text()
    # The _reap loop and the signal handler's shared grace loop (#318).
    for delay in ('"$POLL_S"', "1"):
        loop = f"        sleep {delay}\n        _i=$((_i + 1))"
        assert source.count(loop) == 1, f"expected one grace loop sleeping {delay}"
        source = source.replace(
            loop,
            f"        echo 1 >> {shlex.quote(str(sleep_log))}\n        _i=$((_i + 1))",
        )
    # Supervisor poll uses a short real sleep (server exits once the
    # worker signals READY); the health wait is not reached (curl ok).
    sup = '    else\n        sleep "$POLL_S"\n        continue'
    assert source.count(sup) == 1
    source = source.replace(
        sup, f"    else\n        {shlex.quote(real_sleep)} 0.05\n        continue"
    )
    patched = tmp_path / "entrypoint.sh"
    patched.write_text(source)
    patched.chmod(0o755)

    ready = tmp_path / "worker-ready"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_curl = bindir / "curl"
    fake_curl.write_text("#!/bin/sh\nexit 0\n")
    fake_curl.chmod(0o755)
    fake_python = bindir / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        "  delivery.server)\n"
        "    _i=0\n"
        f'    while [ ! -f {shlex.quote(str(ready))} ] && [ "$_i" -lt 500 ]; do\n'
        f"      {shlex.quote(real_sleep)} 0.01\n"
        "      _i=$((_i + 1))\n"
        "    done\n"
        "    exit 42 ;;\n"
        "  delivery.worker)\n"
        "    trap '' TERM\n"
        f"    : > {shlex.quote(str(ready))}\n"
        f"    exec {shlex.quote(real_sleep)} 100 ;;\n"
        "esac\n"
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())
    env["TERM_GRACE_S"] = grace

    proc = subprocess.Popen(
        ["sh", str(patched)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        try:
            rc = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            raise AssertionError(
                "entrypoint hung in sibling teardown with huge TERM_GRACE_S"
            ) from None
        assert rc == 42, f"expected server's 42, got {rc}"
        sleeps = sleep_log.read_text().split()
        assert sleeps == ["1"] * 10, (
            "grace fell back to the wrong value: expected the 10s default "
            f"(10 grace iterations), recorded {len(sleeps)}"
        )
        err = proc.stderr.read()
        assert "integer expression expected" not in err
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=5)


def test_entrypoint_probes_ipv6_loopback_bind(_boot_env):
    """Regression #2187: with GITHUB_WEBHOOK_HOST=::1 the server binds
    IPv6-only, so the hardcoded 127.0.0.1 readiness probe refused a healthy
    server and the entrypoint reaped it. The probe must follow the bind."""
    import http.client

    env, port = _boot_env
    env["GITHUB_WEBHOOK_HOST"] = "::1"

    def _wait_healthz_v6(port: int, timeout_s: float = 30.0) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                conn = http.client.HTTPConnection("::1", port, timeout=2)
                conn.request("GET", "/healthz")
                ok = conn.getresponse().status == 200
                conn.close()
                if ok:
                    return True
            except OSError:
                pass
            time.sleep(0.5)
        return False

    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert _wait_healthz_v6(port), "::1-bound server never answered /healthz"
        assert _wait_until(lambda: len(_child_pids(proc.pid)) >= 2), (
            "entrypoint reaped a healthy ::1-bound server instead of starting the worker"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_entrypoint_sigterm_during_reap_preserves_child_failure_code(tmp_path):
    """Regression #1505: a SIGTERM to the entrypoint while _reap was
    draining a TERM-ignoring sibling hit _shutdown (unconditional exit 0),
    masking the already-committed child failure exit 42, dropping the
    diagnostic and abandoning KILL escalation. The trap now defers to the
    in-progress teardown."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_curl = bindir / "curl"
    fake_curl.write_text("#!/bin/sh\nexit 0\n")
    fake_curl.chmod(0o755)
    termfile = tmp_path / "worker-term"
    worker_pidfile = tmp_path / "worker-pid"
    fake_python = bindir / "python"
    fake_python.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        "  delivery.server) sleep 1; exit 42 ;;\n"
        "  delivery.worker)\n"
        f'    echo $$ > "{worker_pidfile}"\n'
        f"    trap 'echo term >> \"{termfile}\"' TERM\n"
        "    while :; do sleep 0.1; done ;;\n"
        "esac\n"
    )
    fake_python.chmod(0o755)
    env = dict(os.environ)
    env["PYTHON"] = str(fake_python)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["GITHUB_WEBHOOK_PORT"] = str(_free_port())
    env["TERM_GRACE_S"] = "1"

    proc = subprocess.Popen(
        ["sh", str(ENTRYPOINT)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        # Wait until _reap has TERMed the sibling: the entrypoint is then
        # inside the grace window.
        assert _wait_until(
            lambda: termfile.exists() and termfile.read_text().strip() != "",
            timeout_s=15,
        ), "entrypoint never started reaping the sibling"
        proc.send_signal(signal.SIGTERM)
        try:
            rc = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            raise AssertionError("entrypoint hung after SIGTERM during reap") from None
        assert rc == 42, f"expected failure exit 42, got {rc}"
        err = proc.stderr.read()
        assert "webhook server exited mid-run (exit 42)" in err
        worker_pid = int(worker_pidfile.read_text().strip())
        assert _wait_until(lambda: not _pid_alive(worker_pid), timeout_s=5), (
            "worker survived: KILL escalation abandoned"
        )
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=5)


@pytest.mark.parametrize(
    ("given", "want"),
    [
        ("0.1", "0.1"),
        ("0.05", "0.05"),
        ("0.99", "0.99"),
        ("0.10", "0.10"),
        ("0.50", "0.50"),
        ("1", "1"),
        ("", "1"),  # empty -> default
        ("0", "1"),  # zero poll would busy-spin
        ("0.0", "1"),
        ("abc", "1"),
        ("1; rm -rf /", "1"),
        ("100", "1"),  # stretch the poll interval -> default
    ],
)
def test_entrypoint_poll_s_validation(given, want):
    """Regression #1648: POLL_S is the supervision/health/reap poll
    granularity. Only 1 or 0.01-0.99 may pass; anything else falls back
    to 1 so a typo can never busy-spin or stretch the poll interval."""
    src = ENTRYPOINT.read_text()
    start = src.index('case "${POLL_S:-1}" in')
    end = src.index("esac", start) + len("esac")
    snippet = src[start:end]
    env = dict(os.environ)
    env["POLL_S"] = given
    out = subprocess.run(
        ["sh", "-c", snippet + '\nprintf %s "$POLL_S"'],
        capture_output=True,
        text=True,
        env=env,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout == want


def test_entrypoint_reads_webhook_port_from_dotenv_415(_boot_env, tmp_path):
    """Regression #415: a port set only in .env (not process env) must be
    resolved for the readiness probe and exported to the server child."""
    env, port = _boot_env
    env.pop("GITHUB_WEBHOOK_PORT", None)
    env["HEALTH_WAIT_TRIES"] = "1"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    probe_log = tmp_path / "probes.log"
    fake_curl = bindir / "curl"
    fake_curl.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{probe_log}"\n'
        f'case "$*" in *":{port}/healthz"*) exit 0 ;; *) exit 1 ;; esac\n'
    )
    fake_curl.chmod(0o755)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    (tmp_path / ".env").write_text(f"GITHUB_WEBHOOK_PORT={port}\n")
    # #319: the script runs from its own repo root, so install a copy under
    # tmp_path to make that directory (and its .env) the root.
    copy = tmp_path / "delivery" / "entrypoint.sh"
    copy.parent.mkdir()
    copy.write_text(ENTRYPOINT.read_text())
    proc = subprocess.Popen(
        ["sh", str(copy)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert _wait_until(
            lambda: probe_log.exists() and f":{port}/healthz" in probe_log.read_text()
        ), (
            f"entrypoint probed the wrong port: {probe_log.read_text() if probe_log.exists() else ''}"
        )
        assert _wait_until(
            lambda: _child_with(proc.pid, "delivery.worker") is not None
        ), "entrypoint never reached the worker: health wait failed on .env port"
        assert proc.poll() is None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
