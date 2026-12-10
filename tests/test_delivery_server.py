import hashlib
import hmac
import http.client
import json
import socket
import threading

from delivery import server as server_module
from delivery.server import create_server
from delivery.store import DeliveryStore
from delivery.webhook import MAX_BODY_BYTES

SECRET = "webhook-secret-for-tests"


def _request():
    payload = {
        "action": "opened",
        "installation": {"id": 3},
        "repository": {"full_name": "owner/repo"},
        "pull_request": {
            "number": 17,
            "draft": False,
            "head": {"sha": "a" * 40},
        },
    }
    body = json.dumps(payload, separators=(",", ":")).encode()
    signature = hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    headers = {
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": "delivery-1",
        "X-Hub-Signature-256": f"sha256={signature}",
    }
    return headers, body


def _serve(store, secret, **kwargs):
    server = create_server(store=store, secret=secret, port=0, **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _dashboard_settings():
    from engine.config import Route, Settings

    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="k",
        models=("model-a", "model-b"),
    )
    return Settings(
        base_url=route.base_url, api_key="k", model="model-a",
        min_confidence=0.7, allow_nits=False, routes=(route,),
    )


def _get(server, path, secret_header=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
    headers = {"X-Pascal-Secret": secret_header} if secret_header else {}
    connection.request("GET", path, headers=headers)
    response = connection.getresponse()
    body = response.read()
    connection.close()
    return response, body


def test_default_webhook_port_is_8765_everywhere(monkeypatch):
    """Regression #53: main() default must match create_server/entrypoint."""
    import inspect

    import pytest

    from delivery.server import DEFAULT_WEBHOOK_PORT, _env_port, create_server

    assert DEFAULT_WEBHOOK_PORT == 8765
    assert inspect.signature(create_server).parameters["port"].default == 8765
    monkeypatch.delenv("GITHUB_WEBHOOK_PORT", raising=False)
    assert _env_port() == 8765
    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "9999")
    assert _env_port() == 9999
    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "not-a-port")
    with pytest.raises(ValueError):
        _env_port()


def test_dashboard_status_and_history_require_secret_and_serialize(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="d1", payload_sha256="a" * 64, repo="owner/repo",
        number=17, head_sha="a" * 40, installation_id=3, prompt_version="v15",
    )
    store.save_review_result(
        job.job_id, "marker-1",
        {"comments": [
            {"path": "src/a.py", "line": i, "body": f"finding {i}"}
            for i in range(15)
        ]},
        state="dry_run",
    )
    server, _thread = _serve(store, SECRET, settings=_dashboard_settings())
    try:
        response, _ = _get(server, "/api/status")
        assert response.status == 401
        # Non-ASCII header bytes must 401, not crash the handler.
        response, _ = _get(server, "/api/status", "sécret-non-ascii")
        assert response.status == 401

        response, body = _get(server, "/api/status", SECRET)
        assert response.status == 200
        status = json.loads(body)
        assert status["jobs"] == {"queued": 1}
        assert status["routes"][0]["models"] == ["model-a", "model-b"]
        assert status["prompt_version"] == "v6"

        response, body = _get(server, "/api/history", SECRET)
        assert response.status == 200
        jobs = json.loads(body)["jobs"]
        assert jobs[0]["repo"] == "owner/repo" and jobs[0]["number"] == 17
        assert jobs[0]["comments"][0]["body"] == "finding 0"
        # List capped at 10, but comments_count keeps the full total (#141:
        # the handler used to recompute it from the truncated list, so a
        # 15-comment job reported 10). /api/status strips the list and
        # keeps the true count, so the endpoints must now agree.
        assert len(jobs[0]["comments"]) == 10
        assert jobs[0]["comments_count"] == 15
        status_recent = json.loads(_get(server, "/api/status", SECRET)[1])["recent"]
        assert status_recent[0]["comments_count"] == 15
        assert "comments" not in status_recent[0]

        response, body = _get(server, "/")
        assert response.status == 200
        assert b"Pascal Dashboard" in body and b"backup-model" in body
    finally:
        server.server_close()


def test_dashboard_backup_model_persists_to_env(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("OTHER=keep\nREVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store, SECRET, settings=_dashboard_settings(), env_path=env_path,
    )
    try:
        def post(model, secret_header=SECRET):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
            connection.request(
                "POST", "/api/backup-model",
                json.dumps({"model": model}),
                headers={"X-Pascal-Secret": secret_header,
                         "Content-Type": "application/json"},
            )
            response = connection.getresponse()
            body = response.read()
            connection.close()
            return response.status, json.loads(body)

        assert post("model-b", secret_header="wrong")[0] == 401
        assert post("not-a-route-model")[0] == 400
        # Non-UTF-8 .env: structured 500, not a dropped connection.
        env_path.write_bytes(b"# caf\xe9\nREVIEW_MODEL=model-a\n")
        assert post("model-b") == (500, {"status": "env_write_failed"})
        env_path.write_text("OTHER=keep\nREVIEW_MODEL=model-a\n")
        status, body = post("model-b")
        assert status == 200 and body["restart_required"] is True
        assert env_path.read_text() == "OTHER=keep\nREVIEW_MODEL=model-b\n"
        # Every active duplicate (incl. export-prefixed) is rewritten,
        # and the file's permissions survive the atomic replace.
        env_path.write_text(
            "REVIEW_MODEL=model-a\nexport REVIEW_MODEL=model-a\nOTHER=keep\n"
        )
        env_path.chmod(0o644)
        assert post("model-b")[0] == 200
        assert env_path.read_text() == (
            "REVIEW_MODEL=model-b\nREVIEW_MODEL=model-b\nOTHER=keep\n"
        )
        import stat as _stat

        assert _stat.S_IMODE(env_path.stat().st_mode) == 0o644
    finally:
        server.server_close()


def test_local_server_queues_signed_webhook_and_rejects_bad_signature(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, thread = _serve(store, SECRET)
    try:
        headers, body = _request()
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request("POST", "/github/webhook", body, headers=headers)
        response = connection.getresponse()
        assert response.status == 202
        assert json.loads(response.read()) == {"status": "queued"}
        connection.close()

        headers["X-Hub-Signature-256"] = "sha256=" + "0" * 64
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request("POST", "/github/webhook", body, headers=headers)
        response = connection.getresponse()
        assert response.status == 401
        assert json.loads(response.read()) == {"status": "invalid_signature"}
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_server_rejects_wrong_path(tmp_path):
    server, thread = _serve(DeliveryStore(tmp_path / "delivery.sqlite3"), SECRET)
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request("POST", "/anything", b"x")
        response = connection.getresponse()
        assert response.status == 404
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_server_handles_unexpected_exception_with_500(tmp_path, monkeypatch):
    """An unexpected handler exception must return 500 (GitHub retries) and
    not kill the listener or drop the request silently."""
    import delivery.server as server_module

    def boom(*args, **kwargs):
        raise RuntimeError("simulated handler failure")

    monkeypatch.setattr(server_module, "handle_webhook", boom)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, thread = _serve(store, SECRET)
    try:
        headers, body = _request()
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request("POST", "/github/webhook", body, headers=headers)
        response = connection.getresponse()
        assert response.status == 500
        assert json.loads(response.read()) == {"status": "handler_error"}
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_server_rejects_oversized_declared_body_without_reading_it(tmp_path):
    server, thread = _serve(DeliveryStore(tmp_path / "delivery.sqlite3"), SECRET)
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.putrequest("POST", "/github/webhook")
        connection.putheader("Content-Length", str(MAX_BODY_BYTES + 1))
        connection.endheaders()
        response = connection.getresponse()
        assert response.status == 413
        assert json.loads(response.read()) == {"status": "body_too_large"}
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_server_bounds_active_handler_threads(monkeypatch):
    monkeypatch.setattr(server_module, "_MAX_ACTIVE_REQUESTS", 1, raising=False)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    lock = threading.Lock()
    state = {"active": 0, "maximum": 0}

    class BlockingServer(server_module._DeliveryHTTPServer):
        def finish_request(self, request, client_address):
            with lock:
                state["active"] += 1
                state["maximum"] = max(state["maximum"], state["active"])
            started.set()
            try:
                release.wait(2)
            finally:
                with lock:
                    state["active"] -= 1
                finished.set()

    server = BlockingServer(("127.0.0.1", 0), server_module.BaseHTTPRequestHandler)
    first, first_peer = socket.socketpair()
    second, second_peer = socket.socketpair()
    try:
        server.process_request(first, ("local", 1))
        assert started.wait(1)
        server.process_request(second, ("local", 2))
        second_peer.settimeout(1)
        assert second_peer.recv(1) == b""
        assert state == {"active": 1, "maximum": 1}

        release.set()
        assert finished.wait(1)
    finally:
        release.set()
        server.server_close()
        first_peer.close()
        second_peer.close()
