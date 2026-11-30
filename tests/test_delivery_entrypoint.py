"""End-to-end entrypoint boot test: delivery/entrypoint.sh.

Spins the real shell wrapper in a subprocess (server + worker as background
children of the shell), asserts /healthz comes up, then SIGTERMs the shell and
confirms the worker and server are both reaped (no orphans). This is the
contract a Docker deploy relies on, verified without a Docker host.
"""

import http.client
import os
import signal
import socket
import subprocess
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


def _procs_named(needle: str) -> list[int]:
    out = subprocess.run(
        ["pgrep", "-f", needle], capture_output=True, text=True
    ).stdout
    return [int(p) for p in out.split() if p.strip()]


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
        # both children should be alive now (worker spawns after server is
        # healthy, so poll briefly for it)
        assert _procs_named("delivery.server"), "no delivery.server process found"
        deadline = time.time() + 10
        while not _procs_named("delivery.worker") and time.time() < deadline:
            time.sleep(0.2)
        assert _procs_named("delivery.worker"), "no delivery.worker process found"
        # Scope the reap assertion to the children this entrypoint spawned: a
        # delivery.server daemon running outside the test (e.g. a dev shell)
        # would otherwise false-fail the "no orphan" check below.
        server_pids = set(_procs_named("delivery.server"))
        worker_pids = set(_procs_named("delivery.worker"))

        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=15)
        assert rc == 0, f"entrypoint exited {rc}, want 0"

        # neither child survives as an orphan
        time.sleep(1.0)
        assert not (server_pids & set(_procs_named("delivery.server"))), (
            "server child survived SIGTERM"
        )
        assert not (worker_pids & set(_procs_named("delivery.worker"))), (
            "worker child survived SIGTERM"
        )
        assert not _wait_healthz(port, timeout_s=2.0), "healthz still answering"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)