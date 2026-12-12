"""Deploy-path boot contract: what delivery/entrypoint.sh wires together.

These tests pin the two processes the entrypoint starts — the webhook server
must answer /healthz and the worker must exit cleanly on an empty queue —
so a Docker deploy can trust the shell wrapper without a Docker host.
"""

import http.client
import threading
from typing import cast

from delivery.github import GitHubApp
from delivery.server import create_server
from delivery.store import DeliveryStore
from delivery.worker import DeliveryWorker
from engine.config import Settings

SECRET = "webhook-secret-for-tests"


def _serve(store):
    server = create_server(store=store, secret=SECRET, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_dockerfile_runs_nonroot_with_deps_split():
    """Regression #58: selective COPY, non-root USER, no pytest in image."""
    from pathlib import Path

    dockerfile = Path("Dockerfile").read_text()
    assert not any(
        line.strip().startswith("COPY . .")
        for line in dockerfile.splitlines()
    )
    for needed in ("COPY --chown=pascal:pascal engine/ engine/",
                   "COPY --chown=pascal:pascal delivery/ delivery/",
                   "COPY --chown=pascal:pascal scripts/ scripts/"):
        assert needed in dockerfile
    lines = [line.strip() for line in dockerfile.splitlines()]
    assert "USER pascal" in lines
    assert lines.index("USER pascal") < lines.index(
        'ENTRYPOINT ["sh", "delivery/entrypoint.sh"]'
    )
    assert "pytest" not in Path("requirements.txt").read_text()
    assert "pytest" in Path("requirements-dev.txt").read_text()
    # httpx2 is likewise test-only (#112): fakes in test_budgeted_client.
    assert "httpx2" not in Path("requirements.txt").read_text()
    assert "httpx2" in Path("requirements-dev.txt").read_text()


def test_both_loopback_curls_bypass_proxy():
    """Regression #701 (+ #531 follow-up): both loopback curl probes —
    the Dockerfile HEALTHCHECK and the entrypoint's readiness wait —
    must bypass any http_proxy from the environment, or a proxied
    deployment routes the health probe to the proxy and fails
    against a healthy server."""
    from pathlib import Path

    dockerfile = Path("Dockerfile").read_text()
    assert 'curl -fsS --noproxy "127.0.0.1" http://127.0.0.1:' in dockerfile
    entrypoint = Path("delivery/entrypoint.sh").read_text()
    assert 'curl -fsS --noproxy "127.0.0.1" http://127.0.0.1:' in entrypoint


def test_healthz_ok(tmp_path):
    """The health endpoint the entrypoint waits on returns 200."""
    store = DeliveryStore(str(tmp_path / "delivery.sqlite3"))
    server, _ = _serve(store)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        assert resp.status == 200
        conn.close()
    finally:
        server.server_close()


def test_worker_once_empty_queue_exits_cleanly(tmp_path, monkeypatch):
    """The worker (--once) with no queued jobs returns without error.

    This is the entrypoint's foreground process: on an empty ledger it must
    loop once, find nothing, and exit 0 — a fresh deploy should not spin or
    crash before the first webhook lands.
    """
    store = DeliveryStore(str(tmp_path / "delivery.sqlite3"))
    # empty queue: github/settings are never touched, so cast stands in for the
    # real GitHubApp/Settings the entrypoint would construct from env
    worker = DeliveryWorker(
        store,
        github=cast(GitHubApp, None),
        settings=cast(Settings, None),
        budget_usd="1.0",
        max_completion_tokens=1000,
        dry_run=True,
    )
    result = worker.run_once(worker_id="boot-check")
    assert result is None