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


def _serve(store, secret):
    server = create_server(store=store, secret=secret, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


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
    from delivery.webhook import handle_webhook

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
