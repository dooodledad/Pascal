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


def test_dashboard_backup_model_rejects_truncated_body(tmp_path):
    """Regression #348: Content-Length promises more than the client
    sends before half-closing; the route must 400 truncated_body
    (like the webhook route) and never rewrite .env."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store, SECRET, settings=_dashboard_settings(), env_path=env_path,
    )
    try:
        payload = json.dumps({"model": "model-b"}).encode()
        request = (
            f"POST /api/backup-model HTTP/1.1\r\n"
            f"Host: 127.0.0.1\r\n"
            f"X-Pascal-Secret: {SECRET}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: 9999\r\n"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode() + payload
        with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
            sock.sendall(request)
            sock.shutdown(socket.SHUT_WR)
            response = b""
            while chunk := sock.recv(4096):
                response += chunk
        head, _, body = response.partition(b"\r\n\r\n")
        assert b" 400 " in head
        assert json.loads(body) == {"status": "truncated_body"}
        assert env_path.read_text() == "REVIEW_MODEL=model-a\n"
    finally:
        server.server_close()


def _stalled_post(server, path, headers, declared, sent):
    """Send a partial body, then hold the socket open (no half-close).

    The handler's 10s read timeout must fire and the route must
    still answer 400 truncated_body instead of dropping the
    connection with an empty reply (#453).
    """
    lines = [f"POST {path} HTTP/1.1", "Host: 127.0.0.1"]
    lines += [f"{k}: {v}" for k, v in headers.items()]
    lines += [f"Content-Length: {declared}", "Connection: close", "", ""]
    with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
        sock.sendall("\r\n".join(lines).encode() + sent)
        sock.settimeout(15)
        response = b""
        while chunk := sock.recv(4096):
            response += chunk
    head, _, body = response.partition(b"\r\n\r\n")
    assert b" 400 " in head, response[:200]
    assert json.loads(body) == {"status": "truncated_body"}


def test_webhook_stalled_truncated_body_gets_400_not_empty_reply(tmp_path):
    """#453: a stalled (never half-closed) partial webhook body must
    get 400 truncated_body when the read timeout fires, not a
    silent empty close."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        _stalled_post(server, "/github/webhook", {}, declared=100, sent=b"0123456789")
    finally:
        server.server_close()


def test_backup_model_stalled_truncated_body_gets_400_not_empty_reply(tmp_path):
    """#453: same stall path on the backup-model route; .env untouched."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store, SECRET, settings=_dashboard_settings(), env_path=env_path,
    )
    try:
        _stalled_post(
            server, "/api/backup-model", {"X-Pascal-Secret": SECRET},
            declared=9999, sent=b'{"model": ',

        )
        assert env_path.read_text() == "REVIEW_MODEL=model-a\n"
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


def test_responses_hide_python_version_and_dashboard_is_unframeable(tmp_path):
    """No interpreter version in Server; nosniff everywhere, frame
    denial on the dashboard HTML (#387)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        response, _ = _get(server, "/healthz")
        assert "Python" not in response.getheader("Server")
        assert response.getheader("X-Content-Type-Options") == "nosniff"

        response, _ = _get(server, "/")
        assert "Python" not in response.getheader("Server")
        assert response.getheader("X-Content-Type-Options") == "nosniff"
        assert response.getheader("X-Frame-Options") == "DENY"
        assert "frame-ancestors 'none'" in response.getheader(
            "Content-Security-Policy", ""
        )
    finally:
        server.shutdown()
        server.server_close()


def test_status_surfaces_worker_liveness(tmp_path):
    """Regression #568: /api/status reports worker liveness so a dead
    worker is a first-class, alertable signal instead of silence."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        status = json.loads(_get(server, "/api/status", SECRET)[1])
        assert status["worker_alive"] is False
        assert status["worker_last_seen_age_s"] is None
        store.record_worker_heartbeat("worker-1")
        status = json.loads(_get(server, "/api/status", SECRET)[1])
        assert status["worker_alive"] is True
        assert status["worker_last_seen_at"] is not None
        assert 0 <= status["worker_last_seen_age_s"] < 60
    finally:
        server.shutdown()
        server.server_close()


def test_set_env_model_preserves_line_terminators_byte_for_byte(tmp_path):
    """Regression #755: _set_env_model promises every non-REVIEW_MODEL
    line byte-for-byte, but read_text().splitlines() rewrites CRLF, lone
    CR, VT, FF, FS, NEL, LS and PS terminators to \\n on write-back."""
    from delivery.server import _set_env_model

    separators = ["\n", "\r\n", "\r", "\x0b", "\x0c", "\x1c", "\x85", "\u2028", "\u2029"]
    for sep in separators:
        env_path = tmp_path / "env.bin"
        env_path.write_bytes(
            f"A=1{sep}REVIEW_MODEL=model-a{sep}".encode("utf-8")
        )
        _set_env_model(env_path, "model-b")
        assert env_path.read_bytes() == f"A=1{sep}REVIEW_MODEL=model-b{sep}".encode("utf-8"), repr(sep)
