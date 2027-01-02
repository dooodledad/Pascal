import hashlib
import hmac
import http.client
import json
import os
import socket
import threading
from urllib.parse import quote

import pytest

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
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    return server, thread


def _dashboard_settings():
    from engine.config import Route, Settings
    from engine.prompt import PROMPT_VERSION

    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="k",
        models=("model-a", "model-b"),
    )
    return Settings(
        base_url=route.base_url,
        api_key="k",
        model="model-a",
        min_confidence=0.7,
        allow_nits=False,
        routes=(route,),
        prompt_version=PROMPT_VERSION,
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
    # Regression #1242: out-of-range ports refused cleanly (0 would
    # bind an ephemeral port no healthcheck probes; >65535 raw socket
    # traceback; >4300 digits ValueError from int() stays clean).
    for bad in ("0", "-1", "65536", "99999999999999999999", "9" * 5000):
        monkeypatch.setenv("GITHUB_WEBHOOK_PORT", bad)
        with pytest.raises(ValueError):
            _env_port()
    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "65535")
    assert _env_port() == 65535


def test_env_port_rejects_non_strict_spellings_1274(monkeypatch):
    """Regression #1274: GITHUB_WEBHOOK_PORT accepts strict ASCII decimal
    spellings only; underscores, Unicode digits, "+" and padding are
    refused with the existing clean ValueError."""
    import pytest

    from delivery.server import _env_port

    for bad in (
        "8_765",
        "\u0668\u0667\u0666\u0665",
        "+8765",
        " 8765",
        "8765\n",
        "8765 ",
    ):
        monkeypatch.setenv("GITHUB_WEBHOOK_PORT", bad)
        with pytest.raises(ValueError, match="GITHUB_WEBHOOK_PORT"):
            _env_port()
    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "8765")
    assert _env_port() == 8765


def test_dashboard_status_and_history_require_secret_and_serialize(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="d1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v15",
    )
    store.save_review_result(
        job.job_id,
        "marker-1",
        {
            "comments": [
                {"path": "src/a.py", "line": i, "body": f"finding {i}"}
                for i in range(15)
            ]
        },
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
        from engine.prompt import PROMPT_VERSION

        assert status["prompt_version"] == PROMPT_VERSION

        response, body = _get(server, "/api/history", SECRET)
        assert response.status == 200
        jobs = json.loads(body)["jobs"]
        assert jobs[0]["repo"] == "owner/repo" and jobs[0]["number"] == 17
        assert jobs[0]["comments"][0]["body"] == "finding 0"
        # List capped at 10, but comments_count keeps the full total (#141:
        # the handler used to recompute it from the truncated list, so a
        # 15-comment job reported 10) — recent_jobs keeps the true count
        # even though the history handler truncates the list to 10.
        assert len(jobs[0]["comments"]) == 10
        assert jobs[0]["comments_count"] == 15
        # #1043: /api/status keeps the "recent" key (empty) for shape
        # compatibility but no longer computes it — History comes from
        # /api/history alone, so the duplicate recent_jobs call is gone.
        status_recent = json.loads(_get(server, "/api/status", SECRET)[1])["recent"]
        assert status_recent == []

        response, body = _get(server, "/")
        assert response.status == 200
        assert b"Pascal Dashboard" in body and b"backup-model" in body
        # #1677: the dashboard history line must surface verify_failed
        # (the JS reads job.verify_failed from /api/history rows).
        assert b"verify_failed" in body
        # #1775: the sibling verify_skipped flag is surfaced too.
        assert b"verify_skipped" in body
    finally:
        server.server_close()


def test_dashboard_backup_model_persists_to_env(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("OTHER=keep\nREVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store,
        SECRET,
        settings=_dashboard_settings(),
        env_path=env_path,
    )
    try:

        def post(model, secret_header=SECRET):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
            connection.request(
                "POST",
                "/api/backup-model",
                json.dumps({"model": model}),
                headers={
                    "X-Pascal-Secret": secret_header,
                    "Content-Type": "application/json",
                },
            )
            response = connection.getresponse()
            body = response.read()
            connection.close()
            return response.status, json.loads(body)

        assert post("model-b", secret_header="wrong")[0] == 401
        assert post("not-a-route-model")[0] == 400
        # Non-UTF-8 .env: distinct 422 naming the cause, not a dropped
        # connection or a generic write failure (#2052).
        env_path.write_bytes(b"# caf\xe9\nREVIEW_MODEL=model-a\n")
        assert post("model-b") == (422, {"status": "env_not_utf8"})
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


def test_backup_model_settings_none_returns_503_settings_unavailable(tmp_path):
    """#541: main() deliberately supports a degraded mode where
    Settings.from_env() failed (dashboard_settings=None); an
    authenticated, well-formed backup-model POST must then answer a
    structured 503 settings_unavailable instead of reaching
    settings.routes and dropping the connection on an AttributeError,
    and .env must stay untouched."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(store, SECRET, env_path=env_path, settings=None)
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request(
            "POST",
            "/api/backup-model",
            json.dumps({"model": "model-b"}),
            headers={
                "X-Pascal-Secret": SECRET,
                "Content-Type": "application/json",
            },
        )
        response = connection.getresponse()
        body = response.read()
        connection.close()
        assert response.status == 503, (response.status, body)
        assert json.loads(body) == {"status": "settings_unavailable"}
        assert env_path.read_text() == "REVIEW_MODEL=model-a\n"
    finally:
        server.server_close()


def test_post_routes_accept_query_strings_277(tmp_path):
    """Regression #277: do_POST compared raw self.path, so any query
    string 404ed the webhook and backup-model routes."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store, SECRET, settings=_dashboard_settings(), env_path=env_path
    )
    try:
        headers, body = _request()
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request("POST", "/github/webhook?x=1", body=body, headers=headers)
        response = connection.getresponse()
        payload = response.read()
        connection.close()
        assert response.status == 202, payload
        assert json.loads(payload) == {"status": "queued"}

        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request(
            "POST",
            "/api/backup-model?x=1",
            json.dumps({"model": "model-b"}),
            headers={
                "X-Pascal-Secret": SECRET,
                "Content-Type": "application/json",
            },
        )
        response = connection.getresponse()
        payload = response.read()
        connection.close()
        assert response.status == 200, payload
        assert env_path.read_text() == "REVIEW_MODEL=model-b\n"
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
        store,
        SECRET,
        settings=_dashboard_settings(),
        env_path=env_path,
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


def test_duplicate_singleton_headers_rejected_in_server_path_1411(tmp_path):
    """Regression #1411: duplicate X-Pascal-Secret authenticated first-wins
    over HTTP (200 with s3cr3t then wrong, 401 reversed), and a duplicate
    webhook signature/event was accepted first-wins (202 / 202 ignored)
    while direct calls were last-wins. All duplicates must be rejected."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET, settings=_dashboard_settings())
    try:

        def raw(payload):
            with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
                sock.sendall(payload)
                sock.shutdown(socket.SHUT_WR)
                data = b""
                while chunk := sock.recv(4096):
                    data += chunk
            head, _, body = data.partition(b"\r\n\r\n")
            return int(head.split(b" ", 2)[1]), json.loads(body)

        # Duplicate dashboard secret: rejected in both orders.
        for first, second in ((SECRET, "wrong"), ("wrong", SECRET)):
            status, data = raw(
                f"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"X-Pascal-Secret: {first}\r\nX-Pascal-Secret: {second}\r\n"
                f"Connection: close\r\n\r\n".encode()
            )
            assert (status, data) == (400, {"status": "duplicate_header"})

        # A locked-out peer still gets the lockout answer, not the 400.
        def status_with(*secrets):
            sent = "".join(f"X-Pascal-Secret: {value}\r\n" for value in secrets)
            return raw(
                f"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n{sent}"
                f"Connection: close\r\n\r\n".encode()
            )[0]

        assert 429 in [status_with("wrong") for _ in range(20)]
        assert status_with(SECRET, "wrong") == 429

        def webhook_request(headers, body, extra=()):
            lines = ["POST /github/webhook HTTP/1.1", "Host: 127.0.0.1"]
            for key, value in headers.items():
                lines.append(f"{key}: {value}")
            lines.extend(extra)
            lines += [f"Content-Length: {len(body)}", "Connection: close", "", ""]
            return "\r\n".join(lines).encode() + body

        headers, body = _request()
        for first, second in (
            (headers["X-Hub-Signature-256"], "sha256=" + "0" * 64),
            ("sha256=" + "0" * 64, headers["X-Hub-Signature-256"]),
        ):
            request = webhook_request(
                {
                    "X-GitHub-Event": headers["X-GitHub-Event"],
                    "X-GitHub-Delivery": "dup-sig-1411",
                    "X-Hub-Signature-256": first,
                },
                body,
                extra=[f"X-Hub-Signature-256: {second}"],
            )
            status, data = raw(request)
            assert (status, data) == (400, {"status": "duplicate_header"})

        # Duplicate event header: 400, not a silently ignored 202.
        request = webhook_request(
            {
                "X-GitHub-Event": "ping",
                "X-GitHub-Delivery": "dup-event-1411",
                "X-Hub-Signature-256": headers["X-Hub-Signature-256"],
            },
            body,
            extra=[f"X-GitHub-Event: {headers['X-GitHub-Event']}"],
        )
        status, data = raw(request)
        assert (status, data) == (400, {"status": "duplicate_header"})
    finally:
        server.server_close()


def test_trailing_ows_headers_accepted_and_obs_fold_rejected_1412(tmp_path):
    """Regression #1412: raw HTTP — trailing OWS on X-Pascal-Secret and
    webhook signature/event headers must be tolerated (trimmed), while
    an obs-folded secret is rejected (401) and an obs-folded webhook
    event is a 400 invalid_header, not a silent 202 drop."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET, settings=_dashboard_settings())
    try:

        def raw(payload):
            with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
                sock.sendall(payload)
                sock.shutdown(socket.SHUT_WR)
                data = b""
                while chunk := sock.recv(4096):
                    data += chunk
            head, _, body = data.partition(b"\r\n\r\n")
            return int(head.split(b" ", 2)[1]), json.loads(body)

        status, _ = raw(
            f"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"X-Pascal-Secret: {SECRET} \r\nConnection: close\r\n\r\n".encode()
        )
        assert status == 200
        status, _ = raw(
            f"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"X-Pascal-Secret:\r\n {SECRET}\r\nConnection: close\r\n\r\n".encode()
        )
        assert status == 401
        # A folded header is not a guess: repeating it never locks the peer out.
        for _ in range(12):
            status, _ = raw(
                f"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"X-Pascal-Secret:\r\n {SECRET}\r\nConnection: close\r\n\r\n".encode()
            )
            assert status == 401

        headers, body = _request()
        lines = ["POST /github/webhook HTTP/1.1", "Host: 127.0.0.1"]
        for k, v in headers.items():
            if k == "X-GitHub-Event":
                v = v + "\t"
            elif k == "X-Hub-Signature-256":
                v = v + " "
            lines.append(f"{k}: {v}")
        lines += [f"Content-Length: {len(body)}", "Connection: close", "", ""]
        status, data = raw("\r\n".join(lines).encode() + body)
        assert (status, data) == (202, {"status": "queued"})

        headers, body = _request()
        lines = ["POST /github/webhook HTTP/1.1", "Host: 127.0.0.1"]
        for k, v in headers.items():
            if k == "X-GitHub-Event":
                lines.append(f"{k}:")
                lines.append(" pull_request")
            else:
                lines.append(f"{k}: {v}")
        lines += [f"Content-Length: {len(body)}", "Connection: close", "", ""]
        status, data = raw("\r\n".join(lines).encode() + body)
        assert (status, data) == (400, {"status": "invalid_header"})
    finally:
        server.server_close()


@pytest.fixture
def short_read_timeout(monkeypatch):
    monkeypatch.setattr(server_module, "_READ_TIMEOUT_S", 1.0)


def test_read_timeout_is_finite_by_default():
    assert 0 < server_module._READ_TIMEOUT_S <= 30


def _stalled_post(server, path, headers, declared, sent):
    """Send a partial body, then hold the socket open (no half-close).

    The handler's read timeout must fire and the route must
    still answer 400 truncated_body instead of dropping the
    connection with an empty reply (#453).
    """
    lines = [f"POST {path} HTTP/1.1", "Host: 127.0.0.1"]
    lines += [f"{k}: {v}" for k, v in headers.items()]
    lines += [f"Content-Length: {declared}", "Connection: close", "", ""]
    with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
        sock.sendall("\r\n".join(lines).encode() + sent)
        sock.settimeout(5)  # fails if the server ignores the shortened timeout
        response = b""
        while chunk := sock.recv(4096):
            response += chunk
    head, _, body = response.partition(b"\r\n\r\n")
    assert b" 400 " in head, response[:200]
    assert json.loads(body) == {"status": "truncated_body"}


def test_webhook_stalled_truncated_body_gets_400_not_empty_reply(
    tmp_path, short_read_timeout
):
    """#453: a stalled (never half-closed) partial webhook body must
    get 400 truncated_body when the read timeout fires, not a
    silent empty close."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        _stalled_post(server, "/github/webhook", {}, declared=100, sent=b"0123456789")
    finally:
        server.server_close()


def test_backup_model_stalled_truncated_body_gets_400_not_empty_reply(
    tmp_path, short_read_timeout
):
    """#453: same stall path on the backup-model route; .env untouched."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store,
        SECRET,
        settings=_dashboard_settings(),
        env_path=env_path,
    )
    try:
        _stalled_post(
            server,
            "/api/backup-model",
            {"X-Pascal-Secret": SECRET},
            declared=9999,
            sent=b'{"model": ',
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


def test_api_get_store_error_returns_500_handler_error(tmp_path, monkeypatch):
    """Regression #2268: a store failure inside /api/status or /api/history
    used to escape do_GET and close the connection with NO HTTP response.
    It must answer 500 handler_error like do_POST's guard, keeping the 401
    and 400 paths unchanged."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def boom(*args, **kwargs):
        raise RuntimeError("simulated ledger failure")

    server, thread = _serve(
        store, SECRET, settings=_dashboard_settings(), env_path=tmp_path / ".env"
    )
    try:
        monkeypatch.setattr(store, "recent_jobs", boom)
        response, body = _get(server, "/api/history", SECRET)
        assert response.status == 500, response.status
        assert json.loads(body) == {"status": "handler_error"}

        monkeypatch.setattr(store, "job_state_counts", boom)
        response, body = _get(server, "/api/status", SECRET)
        assert response.status == 500, response.status
        assert json.loads(body) == {"status": "handler_error"}

        # Unchanged neighbours: auth still 401s before the guard runs, and
        # a non-numeric limit is still a 400.
        response, body = _get(server, "/api/history")
        assert response.status == 401, response.status
        response, body = _get(server, "/api/history?limit=nope", SECRET)
        assert response.status == 400, response.status
        assert json.loads(body) == {"status": "invalid_limit"}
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
        # #650: a shed connection gets a minimal 503 instead of a bare
        # TCP reset with no response.
        chunks = []
        while True:
            chunk = second_peer.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
        assert raw.startswith(b"HTTP/1.0 503 Service Unavailable\r\n")
        assert raw.endswith(b'{"status": "overloaded"}')
        assert b"Content-Length: 24\r\n" in raw
        assert state == {"active": 1, "maximum": 1}

        release.set()
        assert finished.wait(1)
    finally:
        release.set()
        server.server_close()
        first_peer.close()
        second_peer.close()


def test_shed_drains_unread_request_before_closing_650(monkeypatch):
    """#650 review: the shed path wrote the 503 and closed without reading
    the request the client had already sent, so a real sender got a RST
    (ECONNRESET/EPIPE) racing the 503. The unread request bytes must be
    drained from the receive queue before the close."""

    class RecordingSocket:
        def __init__(self, sock):
            self._sock = sock
            self.drained = b""
            self.recv_calls = 0

        def recv(self, n):
            self.recv_calls += 1
            data = self._sock.recv(n)
            self.drained += data
            return data

        def __getattr__(self, name):
            return getattr(self._sock, name)

    monkeypatch.setattr(server_module, "_MAX_ACTIVE_REQUESTS", 1, raising=False)
    release = threading.Event()
    started = threading.Event()

    class BlockingServer(server_module._DeliveryHTTPServer):
        def finish_request(self, request, client_address):
            started.set()
            release.wait(2)

    server = BlockingServer(("127.0.0.1", 0), server_module.BaseHTTPRequestHandler)
    first, first_peer = socket.socketpair()
    second, second_peer = socket.socketpair()
    recording = RecordingSocket(second)
    try:
        server.process_request(first, ("local", 1))
        assert started.wait(1)
        # The shedding client has already transmitted its request.
        request_bytes = (
            b"POST /github/webhook HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Content-Length: 2\r\n\r\n{}"
        )
        second_peer.sendall(request_bytes)
        server.process_request(recording, ("local", 2))
        second_peer.settimeout(1)
        raw = b""
        while True:
            chunk = second_peer.recv(4096)
            if not chunk:
                break
            raw += chunk
        assert raw.startswith(b"HTTP/1.0 503 Service Unavailable\r\n")
        assert recording.drained == request_bytes
    finally:
        release.set()
        server.server_close()
        first_peer.close()
        second_peer.close()


def test_saturated_request_logs_the_shed_650(monkeypatch, caplog):
    """Regression #650: when all request slots are busy the server used
    to close the socket with no response and no log line. It must warn
    about the shed and answer 503."""
    import logging

    monkeypatch.setattr(server_module, "_MAX_ACTIVE_REQUESTS", 1, raising=False)
    release = threading.Event()
    started = threading.Event()

    class BlockingServer(server_module._DeliveryHTTPServer):
        def finish_request(self, request, client_address):
            started.set()
            release.wait(2)

    server = BlockingServer(("127.0.0.1", 0), server_module.BaseHTTPRequestHandler)
    first, first_peer = socket.socketpair()
    second, second_peer = socket.socketpair()
    try:
        with caplog.at_level(logging.WARNING, logger=server_module.__name__):
            server.process_request(first, ("local", 1))
            assert started.wait(1)
            server.process_request(second, ("local", 2))
        second_peer.settimeout(1)
        raw = b""
        while True:
            chunk = second_peer.recv(4096)
            if not chunk:
                break
            raw += chunk
        assert raw.startswith(b"HTTP/1.0 503 Service Unavailable\r\n")
        assert any("request shed" in rec.getMessage() for rec in caplog.records)
    finally:
        release.set()
        server.server_close()
        first_peer.close()
        second_peer.close()


def test_process_request_releases_slot_on_spawn_failure_785(monkeypatch):
    """Regression #785: when thread.start() raises synchronously (e.g.
    can't start new thread under load), process_request must release the
    acquired request slot and forget the thread; otherwise 32 such
    failures leak every slot and the webhook is silently wedged.
    Mutation-verified: deleting the release() makes the slot check fail."""
    monkeypatch.setattr(server_module, "_MAX_ACTIVE_REQUESTS", 1, raising=False)
    server = server_module._DeliveryHTTPServer(
        ("127.0.0.1", 0), server_module.BaseHTTPRequestHandler
    )
    first, first_peer = socket.socketpair()
    real_start = threading.Thread.start

    def boom(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", boom)
    try:
        try:
            server.process_request(first, ("local", 1))
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected the spawn RuntimeError to propagate")
        # The slot is back: it can be acquired again, and no stale
        # thread stays tracked for drain_handlers.
        assert server._request_slots.acquire(blocking=False)
        server._request_slots.release()
        assert server._handler_threads == set()
    finally:
        monkeypatch.setattr(threading.Thread, "start", real_start)
        first_peer.close()
        first.close()
        server.server_close()


def test_shutdown_drains_inflight_handler_bounded(monkeypatch):
    """Regression #1665: daemon_threads=True keeps stdlib block_on_close
    from tracking handlers, so server_close() returned while a handler
    was still mid-request. drain_handlers() must wait for the in-flight
    handler up to the deadline, and return promptly once it finishes."""
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class SlowHandler(server_module.BaseHTTPRequestHandler):
        def do_GET(self):
            started.set()
            try:
                release.wait(5)
            finally:
                finished.set()

    server = server_module._DeliveryHTTPServer(("127.0.0.1", 0), SlowHandler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
            sock.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
            assert started.wait(1)
            # Run drain while the handler is still blocked: it must not
            # return until the handler finishes (proves drain actually
            # waits, rather than passing because the handler was already
            # released before the call).
            drain_done = threading.Event()

            def run_drain():
                server.drain_handlers(2.0)
                drain_done.set()

            drain_thread = threading.Thread(target=run_drain, daemon=True)
            drain_thread.start()
            assert not drain_done.wait(0.2)
            assert not finished.is_set()
            release.set()
            assert drain_done.wait(2)
            assert finished.is_set()
            drain_thread.join(2)
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(2)


def test_process_request_registers_thread_before_start(monkeypatch):
    """Regression #1665 review: the handler thread must be in
    _handler_threads BEFORE start(), so a KeyboardInterrupt landing
    right after start() cannot let drain_handlers observe an empty set
    and miss the in-flight handler."""
    server = server_module._DeliveryHTTPServer(
        ("127.0.0.1", 0), server_module.BaseHTTPRequestHandler
    )
    try:
        seen = {}

        class FakeThread:
            def __init__(self, target=None, args=(), **kwargs):
                self.daemon = False
                self.target = target
                self.args = args
                self.started = False

            def start(self):
                # At start() time the thread must already be tracked.
                with server._handler_threads_lock:
                    seen["tracked"] = self in server._handler_threads
                self.started = True

        monkeypatch.setattr(server_module.threading, "Thread", FakeThread)
        request = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            server.process_request(request, ("127.0.0.1", 1))
        finally:
            request.close()
        assert seen.get("tracked") is True
    finally:
        server.server_close()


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


def test_dashboard_load_has_sequence_guard(tmp_path):
    """Regression #996: stale load() resolutions must be ignored.

    The dashboard HTML is served at '/'; assert the sequence-token
    guard exists (a node DOM harness in the audit verified behavior;
    here we pin the shipped guard text so it cannot silently regress).
    """
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        _response, body = _get(server, "/")
        html = body.decode() if isinstance(body, (bytes, bytearray)) else str(body)
        assert "loadSeq" in html
        assert "seq !== loadSeq" in html or "seq!==loadSeq" in html.replace(" ", "")
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_auto_refreshes_while_visible_1322(tmp_path):
    """Regression #1322: the dashboard only fetched on manual Load, so
    an operator watching an incident saw a stale queue. It must poll
    periodically while the tab is visible (reusing the loadSeq guard)
    and keep the manual Load button."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        _response, body = _get(server, "/")
        html = body.decode() if isinstance(body, (bytes, bytearray)) else str(body)
        assert "setInterval(function () {" in html
        assert "document.visibilityState === 'visible'" in html
        assert "}, 20000);" in html
        # Pascal review: the tick must skip while a load is still in
        # flight, or a load slower than 20s is always superseded by the
        # next tick and its response discarded.
        assert "loadsInFlight === 0" in html
        assert "loadsInFlight += 1;" in html
        assert "loadsInFlight -= 1;" in html
        assert (
            "document.getElementById('reload').addEventListener('click', load);" in html
        )
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_api_handles_non_json_error_responses(tmp_path):
    """Regression #2241: api() called r.json() unconditionally, so a
    non-JSON proxy/server error (502 HTML, plain-text 404) surfaced a
    raw SyntaxError instead of HTTP <status>. Pin the defensive text +
    JSON.parse parse with an HTTP-status fallback."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        _response, body = _get(server, "/")
        html = body.decode() if isinstance(body, (bytes, bytearray)) else str(body)
        assert "r.text()" in html
        assert "JSON.parse(text)" in html
        assert "(data && data.status) || ('HTTP ' + r.status)" in html
        assert "if (r.ok) throw e" in html
        assert "r.json()" not in html
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_api_storage_and_fetch_sync_throws_530(tmp_path):
    """Regression #530: where sessionStorage throws SecurityError, the
    dashboard script must not abort (Load/Save handlers stay live) and
    api() must not throw synchronously — storage writes go through the
    best-effort writeSecret() memory fallback and fetch() construction
    is wrapped so a sync throw surfaces through the .catch handlers."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        _response, body = _get(server, "/")
        html = body.decode() if isinstance(body, (bytes, bytearray)) else str(body)
        assert "function writeSecret(value)" in html
        assert "if (storedSecret !== null) return storedSecret;" in html
        assert "catch (e) {}" in html
        # api() itself must never touch sessionStorage directly.
        api_body = html.split("function api(path, options) {", 1)[1].split("\n  }", 1)[
            0
        ]
        assert api_body.strip()
        assert "sessionStorage" not in api_body
        assert "writeSecret(secretInput.value)" in api_body
        assert "new Promise(function (resolve)" in api_body
        # Load/Save handlers are registered after the storage restore, so
        # the restore throws above would otherwise strand them.
        assert "getElementById('reload').addEventListener('click', load)" in html
        assert "getElementById('save-backup').addEventListener('click'" in html
    finally:
        server.shutdown()
        server.server_close()


def test_healthz_surfaces_worker_liveness_674(tmp_path):
    """Regression #674: /healthz (the unauthenticated endpoint used by
    Docker HEALTHCHECK, entrypoint probes and monitors) omitted the
    worker liveness signal, so a dead worker still read green. It must
    carry the liveness fields without requiring the dashboard secret."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        body = json.loads(_get(server, "/healthz")[1])
        assert body["status"] == "ok"
        assert body["worker_alive"] is False
        assert body["worker_last_seen_age_s"] is None
        assert body["worker_last_seen_at"] is None
        store.record_worker_heartbeat("worker-1")
        body = json.loads(_get(server, "/healthz")[1])
        assert body["status"] == "ok"
        assert body["worker_alive"] is True
        assert body["worker_last_seen_at"] is not None
        assert 0 <= body["worker_last_seen_age_s"] < 60
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_html_renders_worker_liveness_674(tmp_path):
    """Regression #674: the dashboard JS ignored the worker liveness
    fields from /api/status, so operators could not see a dead worker
    in the shipped HTML either. Pin the rendered panel + JS wiring."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        _response, body = _get(server, "/")
        html = body.decode() if isinstance(body, (bytes, bytearray)) else str(body)
        assert 'id="worker"' in html
        assert "status.worker_alive" in html
        assert "status.worker_last_seen_age_s" in html
        assert "Worker: alive" in html
        assert "Worker: dead" in html
        assert "is-dead" in html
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


def test_sweep_env_tmp_orphans_removes_only_aged_env_temps_788(tmp_path):
    """Regression #788: a crash between mkstemp and replace in
    _set_env_model leaves .env.<random>.tmp behind forever. The server
    startup sweep removes aged env-writer temps while keeping fresh
    (possibly in-flight) temps and unrelated files."""
    import time

    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=m\n")
    aged = tmp_path / ".env.abc12345.tmp"
    aged.write_text("old")
    fresh = tmp_path / ".env.def67890.tmp"
    fresh.write_text("fresh")
    unrelated = tmp_path / ".env.backup.tmp"
    unrelated.write_text("keep")
    other = tmp_path / ".other.abc12345.tmp"
    other.write_text("keep")

    now = time.time()
    for path, mtime in (
        (aged, now - 7200),
        (fresh, now),
        (unrelated, now - 7200),
        (other, now - 7200),
    ):
        os.utime(path, (mtime, mtime))

    server_module._sweep_env_tmp_orphans(env_path, now=now)

    assert not aged.exists()
    assert fresh.exists() and unrelated.exists() and other.exists()
    assert env_path.exists()


def test_main_sweeps_env_tmp_orphans_on_startup_788(tmp_path, monkeypatch):
    """Regression #788: main() must run the .env temp-orphan sweep
    before serving (after logging is configured)."""
    import pytest

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "test-secret-for-main")
    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "65342")
    monkeypatch.setenv("REVIEW_DELIVERY_DB", str(tmp_path / "delivery.sqlite3"))
    calls = []
    monkeypatch.setattr(
        server_module, "_sweep_env_tmp_orphans", lambda *a, **k: calls.append(1)
    )

    def stop(**kwargs):
        raise OSError(98, "Address already in use")

    monkeypatch.setattr(server_module, "create_server", stop)
    with pytest.raises(SystemExit):
        server_module.main()
    assert calls == [1]


def test_set_env_model_strips_bom_and_rewrites_first_line(tmp_path, monkeypatch):
    """Regression #2052: a BOM'd .env (the #345 shape load_dotenv
    supports) must have its first-line REVIEW_MODEL rewritten, not
    duplicated behind the BOM where the loader's first-wins rule would
    read the old value back."""
    from delivery.server import _set_env_model
    from engine.config import load_dotenv

    monkeypatch.delenv("REVIEW_MODEL", raising=False)
    monkeypatch.delenv("OTHER", raising=False)
    try:
        env_path = tmp_path / ".env"
        env_path.write_bytes(b"\xef\xbb\xbfREVIEW_MODEL=old-model\nOTHER=keep\n")
        _set_env_model(env_path, "new-model")
        assert env_path.read_text() == "REVIEW_MODEL=new-model\nOTHER=keep\n"
        load_dotenv(env_path)
        assert os.environ.get("REVIEW_MODEL") == "new-model"
    finally:
        os.environ.pop("REVIEW_MODEL", None)
        os.environ.pop("OTHER", None)


def test_set_env_model_rewrites_spaced_review_model_line(tmp_path, monkeypatch):
    """Regression #2207: load_dotenv accepts whitespace around `=`, so
    _set_env_model must recognise `REVIEW_MODEL = old` and rewrite it
    in place instead of appending a shadowed duplicate."""
    from delivery.server import _set_env_model
    from engine.config import load_dotenv

    monkeypatch.delenv("REVIEW_MODEL", raising=False)
    try:
        env_path = tmp_path / ".env"
        env_path.write_text("OPENROUTER_API_KEY=sk-x\nREVIEW_MODEL = old-model\n")
        _set_env_model(env_path, "new-model")
        assert env_path.read_text() == (
            "OPENROUTER_API_KEY=sk-x\nREVIEW_MODEL=new-model\n"
        )
        load_dotenv(env_path)
        assert os.environ.get("REVIEW_MODEL") == "new-model"
    finally:
        os.environ.pop("REVIEW_MODEL", None)


def test_set_env_model_preserves_line_terminators_byte_for_byte(tmp_path):
    """#755/#1873: _set_env_model splits only on "\n" like the #1814
    loader, preserving LF/CRLF byte-for-byte. Exotic separators are
    value content, not line boundaries, so a model written here is
    the model load_dotenv reads back (round-trip below)."""
    from delivery.server import _set_env_model

    for sep in ["\n", "\r\n"]:
        env_path = tmp_path / "env.bin"
        env_path.write_bytes(f"A=1{sep}REVIEW_MODEL=model-a{sep}".encode("utf-8"))
        _set_env_model(env_path, "model-b")
        assert env_path.read_bytes() == f"A=1{sep}REVIEW_MODEL=model-b{sep}".encode(
            "utf-8"
        ), repr(sep)
    # Append path (no REVIEW_MODEL line): an unterminated last line gets
    # the file's last terminator as the separator, not a hardcoded LF.
    for sep in ["\n", "\r\n"]:
        env_path.write_bytes(f"A=1{sep}B=2".encode("utf-8"))
        _set_env_model(env_path, "model-b")
        assert (
            env_path.read_bytes()
            == f"A=1{sep}B=2{sep}REVIEW_MODEL=model-b{sep}".encode("utf-8")
        ), repr(sep)
    # Unterminated last line defaults to LF.
    env_path.write_bytes(b"A=1")
    _set_env_model(env_path, "model-b")
    assert env_path.read_bytes() == b"A=1\nREVIEW_MODEL=model-b\n"


def test_entrypoint_children_restore_int_and_quit_dispositions_1504(monkeypatch):
    """Regression #1504: async shell children inherit SIGINT/SIGQUIT as
    SIG_IGN, so the server/worker mains' KeyboardInterrupt cleanup was
    dead code in the container deployment. The helper must restore
    Python's SIGINT default handler and SIG_DFL for SIGQUIT, and both
    mains must call it."""
    import subprocess
    import sys
    from pathlib import Path

    from delivery import server as server_mod
    from delivery import worker as worker_mod

    root = Path(__file__).resolve().parent.parent
    probe = (
        "import signal\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "signal.signal(signal.SIGQUIT, signal.SIG_IGN)\n"
        "from delivery import restore_child_signal_dispositions\n"
        "restore_child_signal_dispositions()\n"
        "print(signal.getsignal(signal.SIGINT) is signal.default_int_handler, "
        "signal.getsignal(signal.SIGQUIT) == signal.SIG_DFL)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=root,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "True True"

    calls = []

    def record():
        calls.append(True)

    monkeypatch.setattr(server_mod, "restore_child_signal_dispositions", record)
    monkeypatch.setattr(worker_mod, "restore_child_signal_dispositions", record)
    # Both mains call the helper first, before configuration validation
    # can raise SystemExit.
    monkeypatch.delenv("GITHUB_WEBHOOK_SECRET", raising=False)
    import pytest

    with pytest.raises(SystemExit):
        server_mod.main([])
    assert len(calls) == 1
    for var in (
        "GITHUB_APP_ID",
        "GITHUB_APP_PRIVATE_KEY_PATH",
        "REVIEW_MAX_REVIEW_COST_USD",
        "REVIEW_MAX_COMPLETION_TOKENS",
        "GITLAB_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PASCAL_PLATFORM", "github")
    with pytest.raises(SystemExit):
        worker_mod.main([])
    assert len(calls) == 2


def test_set_env_model_round_trips_through_load_dotenv(tmp_path, monkeypatch):
    """#1873: for every separator shape, the model _set_env_model
    persists is the model load_dotenv reads back. Exotic separators
    inside values stay value content (loader contract #1814).

    load_dotenv writes os.environ directly (setdefault), so the
    loaded keys are popped directly (never via monkeypatch.delenv
    after a load, whose recorded undo would restore the loaded
    value at teardown) and removed in a finally: leaking
    REVIEW_MODEL would poison later tests that build Settings."""
    from delivery.server import _set_env_model
    from engine.config import load_dotenv

    monkeypatch.delenv("REVIEW_MODEL", raising=False)
    monkeypatch.delenv("OTHER", raising=False)
    monkeypatch.delenv("B", raising=False)
    try:
        for sep in ["\n", "\r\n", "\u2028", "\x0c", "\x85"]:
            os.environ.pop("REVIEW_MODEL", None)
            env_path = tmp_path / "env.ini"
            env_path.write_bytes(
                f"OTHER=ok{sep}REVIEW_MODEL=old-model{sep}".encode("utf-8")
            )
            _set_env_model(env_path, "chosen-model")
            load_dotenv(env_path)
            assert os.environ.get("REVIEW_MODEL") == "chosen-model", repr(sep)
            os.environ.pop("REVIEW_MODEL", None)
            # Append path: no active REVIEW_MODEL line for the loader.
            env_path.write_bytes(f"OTHER=ok{sep}B=2".encode("utf-8"))
            _set_env_model(env_path, "chosen-model")
            load_dotenv(env_path)
            assert os.environ.get("REVIEW_MODEL") == "chosen-model", repr(sep)
            os.environ.pop("REVIEW_MODEL", None)
            os.environ.pop("B", None)
    finally:
        os.environ.pop("REVIEW_MODEL", None)
        os.environ.pop("OTHER", None)
        os.environ.pop("B", None)


def test_set_env_model_fsyncs_file_before_replace_and_dir_after(tmp_path, monkeypatch):
    """Regression #754: _set_env_model must flush+fsync the temp file
    before os.replace (like engine/cache.py) and fsync the parent
    directory after, so the rename is durable, not just atomic."""
    import delivery.server as server_module

    events = []
    real_fsync = server_module.os.fsync
    real_replace = server_module.os.replace

    def recording_fsync(fd):
        # Distinguish the temp-file fd from the directory fd by fstat.
        import stat as _stat

        kind = "dir" if _stat.S_ISDIR(server_module.os.fstat(fd).st_mode) else "file"
        events.append(f"fsync:{kind}")
        return real_fsync(fd)

    def recording_replace(src, dst):
        events.append("replace")
        return real_replace(src, dst)

    monkeypatch.setattr(server_module.os, "fsync", recording_fsync)
    monkeypatch.setattr(server_module.os, "replace", recording_replace)
    env_path = tmp_path / ".env"
    env_path.write_text("OTHER=keep\nREVIEW_MODEL=model-a\n")
    server_module._set_env_model(env_path, "model-b")
    assert env_path.read_text() == "OTHER=keep\nREVIEW_MODEL=model-b\n"
    # Ordering is the durability contract: file fsync before the rename,
    # directory fsync after it.
    assert events == ["fsync:file", "replace", "fsync:dir"], events


def test_set_env_model_chmod_precedes_file_fsync_818(tmp_path, monkeypatch):
    """Regression #818: the preserved-mode chmod ran after the temp
    file's fsync, so a crash could lose the mode (directory fsync only
    persists the rename). chmod must land before the file fsync so the
    mode is durable with the data."""
    import delivery.server as server_module

    events = []
    real_fsync = server_module.os.fsync
    real_chmod = server_module.os.chmod
    real_replace = server_module.os.replace

    def recording_fsync(fd):
        import stat as _stat

        kind = "dir" if _stat.S_ISDIR(server_module.os.fstat(fd).st_mode) else "file"
        events.append(f"fsync:{kind}")
        return real_fsync(fd)

    def recording_chmod(path, mode, *args, **kwargs):
        events.append(f"chmod:{oct(mode)}")
        return real_chmod(path, mode, *args, **kwargs)

    def recording_replace(src, dst):
        events.append("replace")
        return real_replace(src, dst)

    monkeypatch.setattr(server_module.os, "fsync", recording_fsync)
    monkeypatch.setattr(server_module.os, "chmod", recording_chmod)
    monkeypatch.setattr(server_module.os, "replace", recording_replace)
    env_path = tmp_path / ".env"
    env_path.write_text("OTHER=keep\nREVIEW_MODEL=model-a\n")
    env_path.chmod(0o640)
    events.clear()
    server_module._set_env_model(env_path, "model-b")
    assert env_path.read_text() == "OTHER=keep\nREVIEW_MODEL=model-b\n"
    assert events == ["chmod:0o640", "fsync:file", "replace", "fsync:dir"], events
    assert env_path.stat().st_mode & 0o777 == 0o640


def test_access_log_includes_request_line_and_splits_error_path(tmp_path):
    """Regression #753: log_message kept only args[1] (the status),
    discarding the request line, and send_error's reason text landed
    in the status slot ('webhook HTTP Unsupported method ...')."""
    import logging

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Capture(level=logging.INFO)
    logger = server_module.logger
    logger.addHandler(handler)
    old_level = logger.level
    logger.setLevel(logging.INFO)
    try:
        # Accepted request (404): log must carry the request line.
        _get(server, "/no-such-path")
        # PUT has no do_PUT -> send_error(501) path.
        import http.client as _hc

        conn = _hc.HTTPConnection("127.0.0.1", server.server_port)
        conn.request("PUT", "/healthz", body=b"x")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 501
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        server.server_close()
    joined = "\n".join(records)
    assert "GET /no-such-path" in joined, records
    assert "501" in joined, records
    # Reason text must not sit in the status slot on its own line.
    assert not any(
        r.strip() == "webhook HTTP Unsupported method ('PUT')" for r in records
    ), records
    assert "PUT /healthz" in joined, records


def test_zero_byte_connections_do_not_orphan_header_watchdogs_1491(tmp_path):
    """Regression #1491: the header-deadline Timer was cancelled only in
    parse_request()'s finally, but handle_one_request reads the request
    line before parse_request — a connect-then-close (FIN, empty readline)
    exited the handler without cancelling, orphaning a 10s Timer thread
    per connection. finish() must cancel the watchdog too."""
    import socket
    import time

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        before = sum(1 for t in threading.enumerate() if isinstance(t, threading.Timer))
        for _ in range(30):
            with socket.create_connection(("127.0.0.1", server.server_port), timeout=2):
                pass  # connect then close: FIN with zero request bytes
        time.sleep(0.5)
        after = sum(1 for t in threading.enumerate() if isinstance(t, threading.Timer))
        assert after - before <= 2, f"{after - before} orphaned header watchdog timers"
    finally:
        server.shutdown()
        server.server_close()


def test_history_limit_is_clamped_to_bounds(tmp_path):
    """Regression #950: /api/history clamps limit to [1, 100] —
    deleting the clamp dropped the connection on limit=0/-5 (store
    ValueError escaped do_GET) and returned unbounded rows for
    limit=500. Out-of-range limits must clamp, never error."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        # Seed a few jobs directly through the tested API path.
        headers, raw = _request()
        store.enqueue_review(
            delivery_id="d-seed",
            payload_sha256="a" * 64,
            repo="owner/repo",
            number=17,
            head_sha="a" * 40,
            installation_id=3,
            prompt_version="v1",
            pass_mode="single",
        )
        assert store.recent_jobs(limit=1)
        for raw_limit, expected_empty in (
            ("0", False),
            ("-5", False),
            ("500", False),
            ("1", False),
        ):
            response, body = _get(server, f"/api/history?limit={raw_limit}", SECRET)
            assert response.status == 200, (raw_limit, body)
            jobs = json.loads(body)["jobs"]
            if not expected_empty:
                assert len(jobs) == 1  # clamped to 1 when limit<1; 1 seeded
    finally:
        server.server_close()


def test_history_blank_limit_is_invalid_limit_not_default_1384(tmp_path):
    """Regression #1384: parse_qs dropped blank values, so ?limit= and
    bare ?limit returned 200 with the default instead of 400
    invalid_limit like ?limit=abc."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET, settings=_dashboard_settings())
    try:

        def get(path):
            conn = http.client.HTTPConnection(
                "127.0.0.1", server.server_port, timeout=5
            )
            conn.request("GET", path, headers={"X-Pascal-Secret": SECRET})
            resp = conn.getresponse()
            data = json.loads(resp.read())
            conn.close()
            return resp.status, data

        for path in ("/api/history?limit=", "/api/history?limit"):
            assert get(path) == (400, {"status": "invalid_limit"}), path
        assert get("/api/history?limit=5")[0] == 200
        assert get("/api/history")[0] == 200
    finally:
        server.server_close()


def test_create_server_rejects_empty_secret(tmp_path):
    """Regression #949: create_server rejects an empty/blank secret —
    deleting the guard served the dashboard unauthenticated (empty
    provided secret matched the empty configured secret)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    for bad_secret in ("", "   ", None):
        try:
            create_server(store=store, secret=bad_secret, port=0)
        except ValueError as exc:
            assert "secret is required" in str(exc)
        else:
            raise AssertionError(f"empty secret {bad_secret!r} accepted")


def test_webhook_route_rejects_overlong_content_length_header(tmp_path):
    """Regression #951: the `len(raw_length) > 10 -> 413` guard is
    load-bearing — deleting it dropped the connection on a
    5000-digit Content-Length (int() digit-limit ValueError escaped
    do_POST). An overlong-but-decimal header must 413 cleanly."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        request = (
            f"POST /github/webhook HTTP/1.1\r\n"
            f"Host: 127.0.0.1\r\n"
            f"Content-Length: {'9' * 5000}\r\n"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode()
        with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
            sock.sendall(request)
            sock.shutdown(socket.SHUT_WR)
            response = b""
            while chunk := sock.recv(4096):
                response += chunk
        head, _, body = response.partition(b"\r\n\r\n")
        assert b" 413 " in head
        assert json.loads(body) == {"status": "body_too_large"}
    finally:
        server.server_close()


def test_leading_blank_lines_before_request_line_are_ignored_1527(tmp_path):
    """Regression #1527: RFC 7230 §3.5 says servers SHOULD ignore a
    leading empty line; BaseHTTPRequestHandler closed with no response.
    Leading CRLF/LF lines now precede a normally served request."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        for prefix in (b"\r\n", b"\n", b"\r\n\r\n"):
            with socket.create_connection(
                ("127.0.0.1", server.server_port), timeout=5
            ) as sock:
                sock.sendall(
                    prefix + b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    b"Connection: close\r\n\r\n"
                )
                response = b""
                while chunk := sock.recv(4096):
                    response += chunk
            head, _, body = response.partition(b"\r\n\r\n")
            assert b" 200 " in head, response[:200]
            assert json.loads(body)["status"] == "ok"
    finally:
        server.server_close()


def test_set_env_model_refuses_model_with_line_breaks_or_quotes(tmp_path):
    """#889: _set_env_model must refuse a model containing line
    terminators/control chars, whitespace, or quotes. Interpolated
    verbatim into REVIEW_MODEL=<model>, such a value splits into new
    physical .env lines on reload (splitlines + first-wins loader),
    letting an injected line before the real key hijack it (e.g.
    REVIEW_API_KEY) on restart."""
    import pytest

    from delivery.server import _set_env_model

    env_path = tmp_path / ".env"
    original = "REVIEW_MODEL=model-a\nREVIEW_API_KEY=real-key\n"
    env_path.write_text(original)
    for bad in (
        "evil\nREVIEW_API_KEY=pwned-key",
        "evil\rINJECTED2=pwned2",
        "evil\x0bINJECTED3=pwned3",
        "evil\x1cINJECTED4=pwned4",
        "evil\x85INJECTED5=pwned5",
        "evil\u2028INJECTED6=pwned6",
        "gpt 6 luna",
        '"gpt-6-luna"',
        "'gpt-6-luna'",
        " gpt-6-luna",
        "gpt-6-luna ",
        "",
    ):
        with pytest.raises(ValueError, match="model"):
            _set_env_model(env_path, bad)
        assert env_path.read_text() == original
    # Control: a plain model slug still persists.
    _set_env_model(env_path, "gpt-6-luna")
    assert env_path.read_text() == (
        "REVIEW_MODEL=gpt-6-luna\nREVIEW_API_KEY=real-key\n"
    )


def test_dashboard_save_backup_has_sequence_guard_1547(tmp_path):
    """Regression #1547: the save-backup handler had no ordering guard
    (unlike load()'s loadSeq), so a slow first save overwrote a newer
    second save's result text. Pin the saveSeq guard and in-flight
    button disable, mirroring test_dashboard_load_has_sequence_guard."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        _response, body = _get(server, "/")
        html = body.decode() if isinstance(body, (bytes, bytearray)) else str(body)
        assert "saveSeq" in html
        assert "seq !== saveSeq" in html or "seq!==saveSeq" in html.replace(" ", "")
        assert "button.disabled = true" in html
        assert "button.disabled = false" in html
        # Ordering assertions (Pascal review): the guard must run before
        # the result text is written, and every completion path must
        # re-enable the button (finish()).
        handler = html.split("getElementById('save-backup')", 1)[1].split(
            "if (secretInput.value) load();", 1
        )[0]
        assert handler.index("var seq = ++saveSeq;") < handler.index(
            "api('/api/backup-model'"
        )
        guard = handler.index("if (seq !== saveSeq)")
        assert guard < handler.index("'Saved '")
        second_guard = handler.index("if (seq !== saveSeq)", guard + 1)
        assert second_guard < handler.index("'Failed: '")
        assert handler.count("finish();") >= 4
        assert "if (seq === saveSeq) finish();" in handler
        assert "}, 30000);" in handler
        assert "button.disabled = true;" in handler
    finally:
        server.shutdown()
        server.server_close()


def test_set_env_model_refuses_to_overwrite_non_plain_existing_value(tmp_path):
    """Regression #2047: an existing REVIEW_MODEL line whose value is not
    a plain token (contains a quote, whitespace, or line-separator
    character) must not be silently overwritten with the dashboard
    choice; the writer refuses and leaves the file untouched."""
    import pytest

    from delivery.server import _set_env_model

    for existing in (
        "/home/ops/'model'",
        '"/quoted/model"',
        "model with space",
        "model\ttab",
        "old-model\u2028b",
        "old-model\x0cb",
    ):
        env_path = tmp_path / ".env"
        original = f"A=1\nREVIEW_MODEL={existing}\n"
        env_path.write_text(original)
        with pytest.raises(ValueError, match="REVIEW_MODEL"):
            _set_env_model(env_path, "m")
        assert env_path.read_text() == original, existing

    # A plain-token line is still rewritten as before.
    env_path = tmp_path / ".env"
    env_path.write_text("A=1\nREVIEW_MODEL=model-a\n")
    _set_env_model(env_path, "model-b")
    assert env_path.read_text() == "A=1\nREVIEW_MODEL=model-b\n"

    # Exotic separators are value content, not line breaks (#1814): a
    # line glued to another assignment by U+2028/U+000C/U+0085 does not
    # start with REVIEW_MODEL= and must not trigger the refusal; the
    # writer appends a fresh active line instead, and the round-trip
    # test above continues to read the chosen model back.
    for sep in ("\u2028", "\x0c", "\x85"):
        env_path = tmp_path / ".env"
        original = f"OTHER=ok{sep}REVIEW_MODEL=old-model{sep}"
        env_path.write_text(original)
        _set_env_model(env_path, "model-b")
        assert env_path.read_text() == original + "\nREVIEW_MODEL=model-b\n", repr(sep)


def test_backup_model_content_length_statuses_mirror_webhook(tmp_path):
    """Regression #870: the backup-model route collapsed missing
    AND non-decimal Content-Length into 413 body_too_large,
    while the webhook route distinguishes them (411 missing /
    400 invalid / 413 oversize). Mirror the three-way split on
    the backup route (which keeps its own 65536 limit)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store,
        SECRET,
        settings=_dashboard_settings(),
        env_path=env_path,
    )
    try:

        def raw_post(extra_headers):
            lines = (
                [
                    "POST /api/backup-model HTTP/1.1",
                    "Host: 127.0.0.1",
                    f"X-Pascal-Secret: {SECRET}",
                    "Connection: close",
                ]
                + list(extra_headers)
                + ["", ""]
            )
            request = "\r\n".join(lines).encode()
            with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
                sock.sendall(request)
                sock.settimeout(10)
                response = b""
                while chunk := sock.recv(4096):
                    response += chunk
            head, _, body = response.partition(b"\r\n\r\n")
            return head, json.loads(body)

        # Missing Content-Length -> 411 (the webhook status).
        head, body = raw_post([])
        assert b" 411 " in head, head
        assert body == {"status": "content_length_required"}
        # Non-decimal Content-Length -> 400.
        head, body = raw_post(["Content-Length: abc"])
        assert b" 400 " in head, head
        assert body == {"status": "invalid_content_length"}
        head, body = raw_post(["Content-Length: -1"])
        assert b" 400 " in head, head
        assert body == {"status": "invalid_content_length"}
        # Oversize (but decimal) still 413s on the backup limit.
        head, body = raw_post(["Content-Length: 65537"])
        assert b" 413 " in head, head
        assert body == {"status": "body_too_large"}
        # .env never touched by any framing failure.
        assert env_path.read_text() == "REVIEW_MODEL=model-a\n"
    finally:
        server.server_close()


def test_dashboard_empty_states_render_messages_465(tmp_path):
    """Regression #465: an empty store / unconfigured routes rendered blank
    panels (indistinguishable from loading) and an empty backup select."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        _response, body = _get(server, "/")
        html = body.decode() if isinstance(body, (bytes, bytearray)) else str(body)
    finally:
        server.server_close()
    # Empty-state copy for all three panels.
    assert "No jobs yet" in html
    assert "No model route configured — set a provider API key" in html
    # Empty checks gate those messages (not just unused strings).
    assert "jobStates.length === 0" in html
    assert "status.routes.length === 0" in html
    assert "data.jobs.length === 0" in html
    # Backup Save starts disabled and is toggled off when no model exists.
    assert '<button id="save-backup" class="btn" type="button" disabled>' in html
    assert "save-backup').disabled = !hasModels" in html
    assert "hasModels = true" in html


def test_main_corrupt_store_exits_cleanly_before_listening_1515(tmp_path, monkeypatch):
    """Regression #1515: a corrupt ledger must fail server startup with
    a clean SystemExit before the listening socket is created."""
    import pytest

    import delivery.server as server_module
    from delivery.store import StoreCorruptionError

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "test-secret-for-main")
    monkeypatch.setenv("REVIEW_DELIVERY_DB", str(tmp_path / "delivery.sqlite3"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server_module, "load_dotenv", lambda: None)
    started = []
    monkeypatch.setattr(server_module, "create_server", lambda **kw: started.append(kw))

    def corrupt(*a, **k):
        raise StoreCorruptionError("delivery store failed integrity check: bad page")

    monkeypatch.setattr(server_module, "DeliveryStore", corrupt)
    with pytest.raises(SystemExit, match="integrity check"):
        server_module.main()
    assert started == []


def test_dashboard_maps_settings_unavailable_to_human_message_465(tmp_path):
    """Regression #465: Save on a key-less server showed raw
    'Failed: settings_unavailable'; map it to actionable text."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        _response, body = _get(server, "/")
        html = body.decode() if isinstance(body, (bytes, bytearray)) else str(body)
    finally:
        server.server_close()
    assert "err.message === 'settings_unavailable'" in html
    assert "Model routes unavailable — configure a provider key first." in html


def test_dashboard_discloses_truncated_history_comments_468(tmp_path):
    """Regression #468: /api/history caps comments at 10 while the summary
    shows the full comments_count; the UI must disclose the truncation."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        _response, body = _get(server, "/")
        html = body.decode() if isinstance(body, (bytes, bytearray)) else str(body)
    finally:
        server.server_close()
    # The browser renders the notice, so check the script the page carries.
    assert "job.comments_count > job.comments.length" in html
    assert "Showing first ' + job.comments.length" in html
    assert "' of ' + job.comments_count + ' comments.'" in html


def test_backup_model_malformed_json_depth_and_bigint_return_400_272(tmp_path):
    """Regression #272: deeply nested JSON and >4300-digit ints raise
    RecursionError/ValueError out of json.loads and escaped the route,
    dropping the connection instead of answering 400 invalid_json."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store, SECRET, settings=_dashboard_settings(), env_path=env_path
    )
    try:
        for payload in (
            b'{"model":' + b"[" * 20000 + b"]" * 20000 + b"}",
            b'{"model":' + b"9" * 5000 + b"}",
        ):
            request = (
                b"POST /api/backup-model HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"X-Pascal-Secret: " + SECRET.encode() + b"\r\n"
                b"Content-Length: " + str(len(payload)).encode() + b"\r\n"
                b"Connection: close\r\n\r\n" + payload
            )
            with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
                sock.sendall(request)
                sock.settimeout(10)
                response = b""
                while chunk := sock.recv(4096):
                    response += chunk
            assert response, "connection dropped with no response"
            head, _, body = response.partition(b"\r\n\r\n")
            assert b" 400 " in head, head
            assert json.loads(body) == {"status": "invalid_json"}
        assert env_path.read_text() == "REVIEW_MODEL=model-a\n"
    finally:
        server.server_close()


def test_error_pages_and_json_responses_carry_hardening_headers_535(tmp_path):
    """Regression #535: default send_error HTML (e.g. 501 for an
    unsupported method) lacked nosniff/frame-denial, and authenticated
    dashboard JSON lacked Cache-Control: no-store."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET, settings=_dashboard_settings())
    try:
        # JSON path: /healthz and the authenticated dashboard status.
        response, _ = _get(server, "/healthz")
        assert response.getheader("X-Content-Type-Options") == "nosniff"
        assert response.getheader("Cache-Control") == "no-store"
        response, _ = _get(server, "/api/status", secret_header=SECRET)
        assert response.status == 200
        assert response.getheader("Cache-Control") == "no-store"
        assert response.getheader("X-Content-Type-Options") == "nosniff"

        # send_error path (TRACE unsupported -> 501 HTML).
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port)
        conn.request("TRACE", "/healthz")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 501
        assert resp.getheader("X-Content-Type-Options") == "nosniff"
        assert resp.getheader("X-Frame-Options") == "DENY"
        assert resp.getheader("Content-Security-Policy") == "frame-ancestors 'none'"
    finally:
        server.shutdown()
        server.server_close()


def test_main_bad_wal_header_exits_cleanly_before_listening_1516(tmp_path, monkeypatch):
    """Regression #1516: server main must exit cleanly on an invalid WAL
    header before opening the listening socket."""
    import pytest

    import delivery.server as server_module
    from delivery.store import WALHeaderInvalidError

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "test-secret-for-main")
    monkeypatch.setenv("REVIEW_DELIVERY_DB", str(tmp_path / "delivery.sqlite3"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server_module, "load_dotenv", lambda: None)
    started = []
    monkeypatch.setattr(server_module, "create_server", lambda **kw: started.append(kw))

    def bad_wal(*a, **k):
        raise WALHeaderInvalidError("delivery store WAL header is invalid (bad magic)")

    monkeypatch.setattr(server_module, "DeliveryStore", bad_wal)
    with pytest.raises(SystemExit, match="WAL header"):
        server_module.main()
    assert started == []


def test_slow_drip_headers_are_closed_at_total_deadline(tmp_path, monkeypatch):
    """Regression #869: the 10s socket timeout is per-recv, so a
    client dripping bytes inside an unfinished request line /
    headers held one of the 32 unauthenticated slots forever
    (handlers aren't even invoked until headers complete, so a
    body-read deadline would not cover this phase). A total
    pre-dispatch deadline now closes such a connection even
    while bytes are still arriving; a fast complete request
    still works (controls)."""
    import select
    import time

    import delivery.server as server_mod

    monkeypatch.setattr(server_mod, "_HEADER_DEADLINE_S", 1.0)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        # Slow drip inside an unfinished header: 1 byte every 0.4s.
        # Without the total deadline the per-recv timeout never
        # fires and the slot is held indefinitely. The drip runs on
        # its own schedule independent of recv (#869 review): the
        # server sends nothing before headers complete, so a
        # recv-driven drip would never actually send past the
        # initial bytes and would only exercise an idle close that
        # a shortened per-recv timeout would also pass.
        with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
            sock.sendall(b"POST /github/webhook HTTP/1.1\r\nHost: 127.0.0")
            sock.settimeout(0.1)
            start = time.monotonic()
            closed = False
            drip = b".1\r\nX-GitHub-Event: pull\r\n"
            sent = 0
            next_drip = start + 0.4
            while time.monotonic() - start < 8:
                now = time.monotonic()
                if sent < len(drip) and now >= next_drip:
                    try:
                        sock.sendall(drip[sent : sent + 1])
                    except (ConnectionResetError, BrokenPipeError):
                        closed = True
                        break
                    sent += 1
                    next_drip = now + 0.4
                    continue
                # Poll for close without a blocking recv: a blocking
                # recv(1s timeout) would starve the drip schedule
                # above (the server closes at ~1s, before the recv
                # returns, so no byte is ever sent on slow runners).
                timeout = 0.05
                if sent < len(drip):
                    timeout = max(0.0, min(timeout, next_drip - now))
                readable, _, _ = select.select([sock], [], [], timeout)
                if not readable:
                    continue
                try:
                    chunk = sock.recv(4096)
                except (ConnectionResetError, BrokenPipeError):
                    closed = True
                    break
                except socket.timeout:
                    continue
                if chunk == b"":
                    closed = True
                    break
                # The server sends nothing before headers complete;
                # any unexpected bytes are not part of this scenario.
            elapsed = time.monotonic() - start
        assert closed, "slow-drip connection was never closed by the server"
        # The drip really was in flight (server never saw a complete
        # header block), so only the total deadline could close it.
        assert sent >= 1, sent
        # Closed at ~the deadline (1s), far inside the 8s drip window.
        assert elapsed < 6, elapsed
        assert store.claim_next(worker_id="w") is None  # nothing enqueued

        # Control: a fast, complete request still works end to end.
        headers, body = _request()
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request("POST", "/github/webhook", body=body, headers=headers)
        response = connection.getresponse()
        assert response.status == 202, response.read()
        connection.close()
    finally:
        server.server_close()


def test_get_routing_rejects_lenient_wire_paths_1413(tmp_path):
    """Regression #1413: GET routing via urlparse accepted `;params`,
    `#fragment` and stdlib-collapsed `//` paths for the same endpoint. Non-canonical wire paths
    must 404; canonical ones (with a query string) still work."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:

        def raw_get(target, path="/api/status"):
            lines = [
                f"GET {target} HTTP/1.1",
                "Host: 127.0.0.1",
                f"X-Pascal-Secret: {SECRET}",
                "Connection: close",
                "",
                "",
            ]
            with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
                sock.sendall("\r\n".join(lines).encode())
                response = b""
                while chunk := sock.recv(4096):
                    response += chunk
            head, _, body = response.partition(b"\r\n\r\n")
            return head.split(b" ", 2)[1], body

        for target in (
            "/api/status;.js",
            "/api/status#frag",
            "//api/status",
            "/healthz;foo",
        ):
            status, _body = raw_get(target)
            assert status == b"404", (target, status)
        status, body = raw_get("/api/status")
        assert status == b"200" and b"routes" in body
        status, body = raw_get("/api/history?limit=1")
        assert status == b"200" and b"jobs" in body
        absolute = f"http://127.0.0.1:{server.server_port}/api/status"
        assert raw_get(absolute)[0] == b"200"  # valid, proxy-emitted (#1512)
        status, _body = raw_get("/healthz?probe=1")
        assert status == b"200"
    finally:
        server.server_close()


def test_slow_drip_bodies_are_closed_at_total_deadline(tmp_path, monkeypatch):
    """Regression #1933: the per-recv socket timeout is reset by every
    body byte, so a slow-drip POST body held one of the 32 slots (and
    a handler thread) for days. Both body-reading routes must arm a
    total deadline around the read and answer the structured 400 once
    it expires."""
    import select
    import time

    import delivery.server as server_mod

    monkeypatch.setattr(server_mod, "_BODY_DEADLINE_S", 1.0, raising=False)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store,
        SECRET,
        settings=_dashboard_settings(),
        env_path=env_path,
    )

    def drip(path, extra_headers, declared):
        lines = (
            [
                f"POST {path} HTTP/1.1",
                "Host: 127.0.0.1",
                "Connection: close",
            ]
            + [f"{k}: {v}" for k, v in extra_headers]
            + [f"Content-Length: {declared}", "", ""]
        )
        with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
            sock.sendall("\r\n".join(lines).encode())
            sock.settimeout(0.1)
            sock.sendall(b"x")
            start = time.monotonic()
            sent = 1
            send_broken = False
            next_drip = start + 0.4
            response = b""
            closed = False
            while time.monotonic() - start < 8:
                now = time.monotonic()
                if not send_broken and sent < declared and now >= next_drip:
                    try:
                        sock.sendall(b"x")
                        sent += 1
                    except (ConnectionResetError, BrokenPipeError):
                        send_broken = True
                    next_drip = now + 0.4
                timeout = max(0.0, min(0.05, next_drip - now))
                readable, _, _ = select.select([sock], [], [], timeout)
                if not readable:
                    continue
                try:
                    chunk = sock.recv(4096)
                except (ConnectionResetError, BrokenPipeError):
                    closed = True
                    break
                except socket.timeout:
                    continue
                if chunk == b"":
                    closed = True
                    break
                response += chunk
            elapsed = time.monotonic() - start
        assert closed, "slow-drip body was never closed by the server"
        assert sent >= 1, sent
        assert elapsed < 6, elapsed
        head, _, body = response.partition(b"\r\n\r\n")
        assert b" 400 " in head, head
        assert json.loads(body) == {"status": "truncated_body"}

    try:
        drip("/github/webhook", [], 65536)
        drip("/api/backup-model", [("X-Pascal-Secret", SECRET)], 65536)
        assert env_path.read_text() == "REVIEW_MODEL=model-a\n"
        assert store.claim_next(worker_id="w") is None
    finally:
        server.server_close()


def _raw_post_734(server, lines, body=b""):
    request = ("\r\n".join(lines) + "\r\n\r\n").encode() + body
    with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
        sock.sendall(request)
        sock.shutdown(socket.SHUT_WR)
        response = b""
        while chunk := sock.recv(4096):
            response += chunk
    head, _, payload = response.partition(b"\r\n\r\n")
    return head, json.loads(payload)


def test_content_length_tolerates_trailing_ows_734(tmp_path):
    """Regression #734: trailing optional whitespace on Content-Length
    is legal (RFC 9110 OWS around field value) and must be stripped
    before isdecimal(), on both the backup and webhook routes."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store, SECRET, settings=_dashboard_settings(), env_path=env_path
    )
    try:
        body = json.dumps({"model": "model-b"}).encode()
        head, payload = _raw_post_734(
            server,
            [
                "POST /api/backup-model HTTP/1.1",
                "Host: 127.0.0.1",
                f"X-Pascal-Secret: {SECRET}",
                "Content-Type: application/json",
                f"Content-Length: {len(body)} \t ",
                "Connection: close",
            ],
            body,
        )
        assert b" 200 " in head, head
        assert payload == {"status": "ok", "model": "model-b", "restart_required": True}
        assert env_path.read_text() == "REVIEW_MODEL=model-b\n"

        headers, webhook_body = _request()
        lines = [
            "POST /github/webhook HTTP/1.1",
            "Host: 127.0.0.1",
            f"Content-Length: {len(webhook_body)}   ",
            "Connection: close",
        ] + [f"{k}: {v}" for k, v in headers.items()]
        head, payload = _raw_post_734(server, lines, webhook_body)
        assert b" 202 " in head, head
        assert payload == {"status": "queued"}
    finally:
        server.server_close()


def test_duplicate_content_length_headers_rejected_734(tmp_path):
    """Regression #734: duplicate Content-Length headers were silently
    first-wins (smuggling-adjacent). Any duplicate must be rejected as
    ambiguous framing with the connection closed, on both routes, even
    when the two values agree."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store, SECRET, settings=_dashboard_settings(), env_path=env_path
    )
    try:
        body = json.dumps({"model": "model-b"}).encode()
        for lengths in (
            [len(body), len(body)],
            [len(body), len(body) + 5],
        ):
            lines = (
                [
                    "POST /api/backup-model HTTP/1.1",
                    "Host: 127.0.0.1",
                    f"X-Pascal-Secret: {SECRET}",
                    "Content-Type: application/json",
                ]
                + [f"Content-Length: {n}" for n in lengths]
                + ["Connection: close"]
            )
            head, payload = _raw_post_734(server, lines, body)
            assert b" 400 " in head, head
            assert payload == {"status": "ambiguous_framing"}
            assert env_path.read_text() == "REVIEW_MODEL=model-a\n"

        headers, webhook_body = _request()
        for lengths in (
            [len(webhook_body), len(webhook_body)],
            [len(webhook_body), len(webhook_body) + 5],
        ):
            lines = (
                [
                    "POST /github/webhook HTTP/1.1",
                    "Host: 127.0.0.1",
                ]
                + [f"Content-Length: {n}" for n in lengths]
                + ["Connection: close"]
                + [f"{k}: {v}" for k, v in headers.items()]
            )
            head, payload = _raw_post_734(server, lines, webhook_body)
            assert b" 400 " in head, head
            assert payload == {"status": "ambiguous_framing"}
        # #734 review: the single-header comma-list form (`Content-Length:
        # N, N`) is the same duplicate-value ambiguity per RFC 7230 §3.3.2
        # and must take the ambiguous_framing close path, not just fail
        # isdecimal() on a keep-alive connection.
        n = len(webhook_body)
        lines = [
            "POST /github/webhook HTTP/1.1",
            "Host: 127.0.0.1",
            f"Content-Length: {n}, {n}",
            "Connection: keep-alive",
        ] + [f"{k}: {v}" for k, v in headers.items()]
        head, payload = _raw_post_734(server, lines, webhook_body)
        assert b" 400 " in head, head
        assert payload == {"status": "ambiguous_framing"}
        assert store.recent_jobs(limit=5) == []
    finally:
        server.server_close()


def test_server_level_gitlab_dispatch_on_shared_webhook_path_324(tmp_path):
    """Regression #324: server-level GitLab dispatch (platform='gitlab'
    through create_server) was untested and the shared webhook URL path
    was undocumented. GitLab posts to the same /github/webhook path;
    /gitlab/webhook is 404."""
    from pathlib import Path

    store = DeliveryStore(tmp_path / "gitlab.sqlite3")
    server, _thread = _serve(store, SECRET, platform="gitlab")
    payload = {
        "object_kind": "merge_request",
        "project": {"id": 42, "path_with_namespace": "group/proj"},
        "object_attributes": {
            "iid": 7,
            "action": "open",
            "draft": False,
            "work_in_progress": False,
            "diff_refs": {"head_sha": "a" * 40, "base_sha": "b" * 40},
        },
    }
    body = json.dumps(payload).encode()

    def post(path, token):
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.server_port, timeout=5
        )
        connection.request(
            "POST",
            path,
            body,
            headers={
                "X-Gitlab-Token": token,
                "X-Gitlab-Event-UUID": "evt-324",
                "Content-Type": "application/json",
            },
        )
        response = connection.getresponse()
        parsed = json.loads(response.read())
        status = response.status
        connection.close()
        return status, parsed

    try:
        assert post("/gitlab/webhook", SECRET) == (404, {"status": "not_found"})
        assert post("/github/webhook", "wrong") == (401, {"status": "invalid_token"})
        assert post("/github/webhook", SECRET) == (202, {"status": "queued"})
        claim = store.claim_next(worker_id="w")
        assert claim is not None
        assert (claim.repo, claim.number, claim.head_sha, claim.installation_id) == (
            "group/proj",
            7,
            "a" * 40,
            42,
        )
    finally:
        server.shutdown()
        server.server_close()

    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    section = readme.split("### GitLab mode", 1)[1].split("\n### ", 1)[0]
    assert "/github/webhook" in section
    assert "/gitlab/webhook" in section


def test_create_server_normalizes_and_validates_platform_1361(tmp_path):
    """Regression #1361: create_server(platform=...) silently routed any
    non-exact-'gitlab' value (e.g. 'GitLab', ' gitlab ') to the GitHub
    handler. Normalize str values like main() and reject anything not
    github/gitlab with ValueError."""
    import pytest

    from delivery.server import create_server

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    for bad in ("bitbucket", "", "  ", None, 3):
        with pytest.raises(ValueError, match="platform"):
            create_server(store=store, secret=SECRET, port=0, platform=bad)

    server, _thread = _serve(store, SECRET, platform=" GitLab ")
    try:
        payload = {
            "object_kind": "merge_request",
            "project": {"id": 42, "path_with_namespace": "group/proj"},
            "object_attributes": {
                "iid": 7,
                "action": "open",
                "draft": False,
                "diff_refs": {"head_sha": "a" * 40, "base_sha": "b" * 40},
            },
        }
        body = json.dumps(payload).encode()
        request = (
            "POST /github/webhook HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "X-Gitlab-Token: webhook-secret-for-tests\r\n"
            "X-Gitlab-Event-UUID: evt-1361\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode() + body
        with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
            sock.settimeout(5)
            sock.sendall(request)
            sock.shutdown(socket.SHUT_WR)
            data = b""
            while chunk := sock.recv(4096):
                data += chunk
        head, _, resp_body = data.partition(b"\r\n\r\n")
        assert b" 202 " in head
        assert json.loads(resp_body) == {"status": "queued"}
    finally:
        server.server_close()


def test_watchdog_killed_connection_logs_one_line_no_traceback(
    tmp_path, monkeypatch, capsys
):
    """Regression #1666: a watchdog-killed partial request line makes
    stdlib send_error raise BrokenPipeError on the shut-down socket;
    the server must log one line, not a full traceback per slow-drip
    connection. Non-connection errors still delegate to super()."""
    import logging
    import socket as _socket
    import time

    import delivery.server as server_mod

    monkeypatch.setattr(server_mod, "_HEADER_DEADLINE_S", 0.5)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = Capture(level=logging.WARNING)
    logger = server_mod.logger
    logger.addHandler(handler)
    old_level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        with _socket.create_connection(("127.0.0.1", server.server_port)) as sock:
            sock.sendall(b"G")  # partial request line, hold open
            sock.settimeout(3)
            try:
                while sock.recv(4096):
                    pass
            except OSError:
                pass
        time.sleep(0.3)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        server.shutdown()
        server.server_close()
    messages = [r.getMessage() for r in records]
    assert any(
        "request handler ended early" in m and "BrokenPipeError" in m for m in messages
    ), messages
    assert "Traceback" not in capsys.readouterr().err
    # Delegation control: a non-connection error still traceback-logs.
    store2 = DeliveryStore(tmp_path / "delivery2.sqlite3")
    server2 = create_server(store=store2, secret=SECRET, port=0)
    try:
        try:
            raise RuntimeError("boom-control")
        except RuntimeError:
            server2.handle_error(None, ("127.0.0.1", 1))
        err = capsys.readouterr().err
        assert "Traceback" in err and "boom-control" in err
    finally:
        server2.server_close()


# ── IPv6 bind (#1333) ────────────────────────────────────────────────


def test_create_server_binds_ipv6_loopback(tmp_path):
    """Regression #1333: GITHUB_WEBHOOK_HOST=::1 is a valid resolvable
    loopback host. ThreadingHTTPServer is AF_INET-only, so it
    tracebacked at bind with a raw gaierror. create_server now
    selects the family from the resolved host and serves on IPv6."""
    import socket as _socket
    import threading

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server = create_server(store=store, secret="test-secret", host="::1", port=0)
    try:
        assert server.address_family == _socket.AF_INET6
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        try:
            conn = http.client.HTTPConnection(
                "::1", server.server_address[1], timeout=5
            )
            conn.request("GET", "/healthz")
            resp = conn.getresponse()
            assert resp.status == 200
            body = json.loads(resp.read())
            # #674: /healthz now also carries worker liveness fields.
            assert body["status"] == "ok"
            assert body["worker_alive"] is False
            conn.close()
        finally:
            server.shutdown()
    finally:
        server.server_close()


def test_resolve_bind_address_localhost_prefers_ipv4_over_ipv6_first(monkeypatch):
    """Regression #1626: on a ::1-first resolver, binding ``localhost``
    as the first getaddrinfo result made the server IPv6-only, so the
    entrypoint's 127.0.0.1 /healthz probe was refused. A non-literal
    host must prefer its AF_INET result when one exists."""
    real_getaddrinfo = socket.getaddrinfo

    def ipv6_first_getaddrinfo(host, port, type=None):
        if host == "localhost":
            return [
                (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::1", port, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", port)),
            ]
        return real_getaddrinfo(host, port, type=type)

    monkeypatch.setattr(socket, "getaddrinfo", ipv6_first_getaddrinfo)
    cls, addr = server_module._resolve_bind_address("localhost", 8765)
    assert cls is server_module._DeliveryHTTPServer
    assert addr[0] == "127.0.0.1"


def test_delivery_http_server_listen_backlog_covers_request_slots():
    """Regression #735: _DeliveryHTTPServer inherited socketserver.TCPServer's
    request_queue_size of 5 while the handler semaphore admits 32 requests,
    so a burst overflowed the kernel accept queue (RST, no log line) before
    the semaphore was consulted. The listen backlog must be at least the
    semaphore capacity."""
    for cls in (
        server_module._DeliveryHTTPServer,
        server_module._DeliveryHTTPServerV6,
    ):
        assert cls.request_queue_size >= server_module._MAX_ACTIVE_REQUESTS


def test_resolve_bind_address_ipv6_literal_stays_ipv6():
    """Guard for #1333/#1626: an explicit IPv6 literal still binds
    AF_INET6 — the IPv4 preference only applies to resolved names."""
    cls, addr = server_module._resolve_bind_address("::1", 8765)
    assert cls is server_module._DeliveryHTTPServerV6
    assert addr[0] == "::1"


def test_create_server_ipv4_host_stays_ipv4(tmp_path):
    """Guard for #1333: an IPv4 host keeps the plain AF_INET server —
    family selection follows the resolved host, IPv6 only when the
    host actually resolves there."""
    import socket as _socket

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server = create_server(store=store, secret="test-secret", host="127.0.0.1", port=0)
    try:
        assert server.address_family == _socket.AF_INET
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.server_close()


def test_effective_webhook_host_reads_dotenv_526(tmp_path, monkeypatch):
    """Regression #526: effective_webhook_host resolves GITHUB_WEBHOOK_HOST
    through the same .env loader as main(), falling back to the caller's
    default only when neither the process env nor .env sets it."""
    from delivery.server import effective_webhook_host

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_WEBHOOK_HOST", raising=False)
    (tmp_path / ".env").write_text("GITHUB_WEBHOOK_HOST=127.0.0.1\n")
    assert effective_webhook_host("0.0.0.0") == "127.0.0.1"

    # Real process env still wins over .env (loader contract, #50).
    monkeypatch.setenv("GITHUB_WEBHOOK_HOST", "10.0.0.5")
    assert effective_webhook_host("0.0.0.0") == "10.0.0.5"

    # Neither set: the caller's default (the container's 0.0.0.0) applies;
    # a blank value is treated as unset rather than as a bind target.
    monkeypatch.delenv("GITHUB_WEBHOOK_HOST", raising=False)
    (tmp_path / ".env").write_text("GITHUB_WEBHOOK_HOST=\n")
    assert effective_webhook_host("0.0.0.0") == "0.0.0.0"
    assert effective_webhook_host() == "127.0.0.1"


def test_main_occupied_port_exits_cleanly_not_traceback(tmp_path, monkeypatch):
    """Regression #1622: a second instance on an occupied port must
    exit cleanly (SystemExit naming host:port), not traceback a raw
    OSError from the socket bind. Monkeypatched create_server raises
    the OSError the constructor bind would raise."""
    import pytest

    import delivery.server as server_module

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "test-secret-for-main")
    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "65341")
    monkeypatch.setenv("REVIEW_DELIVERY_DB", str(tmp_path / "delivery.sqlite3"))

    def occupied(**kwargs):
        raise OSError(98, "Address already in use")

    monkeypatch.setattr(server_module, "create_server", occupied)
    with pytest.raises(SystemExit) as excinfo:
        server_module.main()
    message = str(excinfo.value)
    assert "127.0.0.1:65341" in message, message
    assert "Address already in use" in message, message


def test_main_loads_dotenv_before_resolving_log_file(tmp_path, monkeypatch):
    """REVIEW_DELIVERY_DB may be defined only in .env: resolving
    log_file() before load_dotenv() anchored server.log beside the
    default DB path instead of the configured ledger's directory."""
    import pytest

    import delivery.server as server_module

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "test-secret-for-main")
    monkeypatch.setenv("REVIEW_DELIVERY_DB", str(tmp_path / "delivery.sqlite3"))
    seen = {}

    def fake_load_dotenv():
        monkeypatch.setenv(
            "REVIEW_DELIVERY_DB", str(tmp_path / "envdb" / "delivery.sqlite3")
        )

    monkeypatch.setattr(server_module, "load_dotenv", fake_load_dotenv)
    monkeypatch.setattr(
        server_module,
        "configure_logging",
        lambda log_to=None: seen.__setitem__("log_to", log_to),
    )

    def occupied(**kwargs):
        raise OSError(98, "Address already in use")

    monkeypatch.setattr(server_module, "create_server", occupied)
    with pytest.raises(SystemExit):
        server_module.main()
    assert seen["log_to"] == tmp_path / "envdb" / "logs" / "server.log"


@pytest.mark.parametrize(
    "raw_limit", ["1_0", "\u0661\u0662", "+5", " 20", "20 ", "20\n"]
)
def test_history_limit_rejects_non_strict_integer_spellings_1278(tmp_path, raw_limit):
    """Regression #1278: /api/history?limit= accepts only strict ASCII
    integer spellings (optional leading -); underscores, Unicode digits,
    + signs and padding all return 400 invalid_limit."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        response, body = _get(
            server, f"/api/history?limit={quote(raw_limit, safe='')}", SECRET
        )
        assert response.status == 400, (raw_limit, body)
        assert json.loads(body) == {"status": "invalid_limit"}
        response, body = _get(server, "/api/history?limit=20", SECRET)
        assert response.status == 200
    finally:
        server.server_close()


@pytest.mark.parametrize(
    "raw_limit",
    [
        "9" * 5000,
        "-" + "9" * 5000,
        "9" * 4301,
        "0" * 4301 + "9" * 4301,
    ],
)
def test_history_limit_with_oversized_digit_run_is_invalid_limit_3116(
    tmp_path, raw_limit
):
    """Regression #3116: a limit whose digit run exceeds int()'s
    4300-digit cap used to escape validation, raise ValueError inside
    the handler and answer 500 handler_error. Oversized limits must
    answer the same 400 invalid_limit as other bad values. The guard
    counts significant digits, so leading zeros alone never reject."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        response, body = _get(server, f"/api/history?limit={raw_limit}", SECRET)
        assert response.status == 400, (len(raw_limit), body)
        assert json.loads(body) == {"status": "invalid_limit"}
        # Unchanged neighbours: sane limits and padded spellings (sign
        # plus arbitrarily many leading zeros included) still clamp and
        # serve instead of being rejected as oversized.
        for ok_limit in (
            "20",
            "0000000020",
            "0" * 5000 + "20",
            "0" * 4301,
            "-" + "0" * 5000 + "5",
            "500",
        ):
            response, body = _get(server, f"/api/history?limit={ok_limit}", SECRET)
            assert response.status == 200, (ok_limit, body)
    finally:
        server.server_close()


def test_main_dashboard_settings_default_to_prompt_version(tmp_path, monkeypatch):
    """Regression #2328: server runtime settings must default the
    prompt version to the code's PROMPT_VERSION, not Settings' legacy v6."""
    import pytest

    import delivery.server as server_module
    from engine.prompt import PROMPT_VERSION

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "test-secret-for-main")
    monkeypatch.setenv("REVIEW_DELIVERY_DB", str(tmp_path / "delivery.sqlite3"))
    monkeypatch.setenv("REVIEW_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("REVIEW_API_KEY", "dummy-key")
    monkeypatch.delenv("REVIEW_PROMPT_VERSION", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server_module, "load_dotenv", lambda: None)
    seen = {}

    def capture(**kwargs):
        seen["settings"] = kwargs["settings"]
        raise OSError(98, "Address already in use")

    monkeypatch.setattr(server_module, "create_server", capture)
    with pytest.raises(SystemExit):
        server_module.main()
    assert seen["settings"] is not None
    assert seen["settings"].prompt_version == PROMPT_VERSION


def test_main_rejects_args_before_starting_server_1857(monkeypatch, capsys):
    """Regression #1857: --help prints usage (exit 0) and any other
    flag is a usage error (exit 2), instead of starting the server."""
    import pytest

    import delivery.server as server_module

    started = []
    monkeypatch.setattr(server_module, "create_server", lambda **kw: started.append(kw))
    for argv, code in ((["--help"], 0), (["--port", "9999"], 2), (["--bogus"], 2)):
        with pytest.raises(SystemExit) as exc:
            server_module.main(argv)
        assert exc.value.code == code, argv
    out = capsys.readouterr().out
    assert "environment" in out.lower() or "usage" in out.lower()
    assert started == []


def test_set_env_model_preserves_hardlinked_env_inode(tmp_path):
    """Regression #1632: os.replace severed a hardlinked .env, so the
    other link name kept the old REVIEW_MODEL while the save reported
    success. A hardlinked file must be rewritten in place on the same
    inode."""
    import os as _os

    from delivery.server import _set_env_model

    env_path = tmp_path / ".env"
    link_path = tmp_path / ".env.other"
    env_path.write_text("REVIEW_MODEL=old\n")
    _os.link(env_path, link_path)
    inode_before = env_path.stat().st_ino
    assert env_path.stat().st_nlink == 2

    _set_env_model(env_path, "m_hard")

    assert env_path.stat().st_ino == inode_before
    assert link_path.stat().st_ino == inode_before
    assert env_path.stat().st_nlink == 2
    assert env_path.read_text() == "REVIEW_MODEL=m_hard\n"
    assert link_path.read_text() == "REVIEW_MODEL=m_hard\n"


def test_history_endpoint_survives_blob_and_invalid_utf8_rows(tmp_path):
    """Regression #1643: /api/history dropped the connection with no
    HTTP response when a row carried BLOB or invalid-UTF-8 text values."""
    import sqlite3

    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = store.enqueue_review(
        delivery_id="d1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v15",
    )
    store.save_review_result(job.job_id, "marker-1", {"comments": []})
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_jobs SET repo = ?, head_sha = CAST(x'fffe' AS TEXT), "
            "prompt_version = ? WHERE job_id = ?",
            (sqlite3.Binary(b"\xffbin"), sqlite3.Binary(b"v\xff"), job.job_id),
        )
        conn.execute(
            "UPDATE review_results SET result_json = ? WHERE job_id = ?",
            (sqlite3.Binary(b"\xffnot-json"), job.job_id),
        )
        conn.commit()

    server, _thread = _serve(store, SECRET, settings=_dashboard_settings())
    try:
        response, body = _get(server, "/api/history", SECRET)
        assert response.status == 200
        payload = json.loads(body)
        assert len(payload["jobs"]) == 1
        assert isinstance(payload["jobs"][0]["repo"], str)
        assert isinstance(payload["jobs"][0]["head_sha"], str)
    finally:
        server.server_close()


def test_history_unserializable_response_returns_structured_500(tmp_path, monkeypatch):
    """Regression #1643 backstop: json.dumps used to run outside _send's
    try, dropping the connection. An unserializable handler value must
    still produce a structured 500 response."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET, settings=_dashboard_settings())
    try:
        monkeypatch.setattr(store, "recent_jobs", lambda **kw: [{"bad": object()}])
        response, body = _get(server, "/api/history", SECRET)
        assert response.status == 500
        assert json.loads(body) == {"status": "handler_error"}
    finally:
        server.server_close()


def test_early_error_responses_survive_large_unread_body_1525(tmp_path):
    """Regression #1525: early 404/413/401 responses were sent and the
    socket closed with the large request body still unread, so the kernel
    sent RST and a sequential send-then-read client got BrokenPipe/
    ConnectionReset instead of the JSON status. Early exits now shut the
    write half and drain the declared body under a short deadline."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, thread = _serve(store, SECRET)
    body = b"x" * 2_000_000
    cases = [
        ("/unknown", {}, 404, {"status": "not_found"}),
        ("/github/webhook", {}, 413, {"status": "body_too_large"}),
        ("/api/backup-model", {}, 401, {"status": "unauthorized"}),
    ]
    try:
        for path, headers, status, payload in cases:
            connection = http.client.HTTPConnection(
                "127.0.0.1", server.server_port, timeout=10
            )
            try:
                try:
                    connection.request("POST", path, body=body, headers=headers)
                    response = connection.getresponse()
                    data = response.read()
                except (BrokenPipeError, ConnectionResetError) as exc:
                    raise AssertionError(f"{path}: status lost to {exc!r}") from exc
                assert response.status == status, (path, response.status)
                assert json.loads(data) == payload, (path, data)
            finally:
                connection.close()
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_auth_throttles_wrong_secret_and_recovers_after_lockout(
    tmp_path, monkeypatch
):
    """Regression #1594: wrong X-Pascal-Secret guesses were unlimited at
    line rate. After 5 consecutive failures the peer gets 429 with
    Retry-After, exponential lockout applies, and a good secret clears
    the counter once the lockout has expired."""
    clock = {"t": 1000.0}
    monkeypatch.setattr(server_module.time, "monotonic", lambda: clock["t"])
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store,
        SECRET,
        settings=_dashboard_settings(),
        env_path=env_path,
    )
    try:
        for _ in range(4):
            assert _get(server, "/api/status", "wrong")[0].status == 401
        # 5th consecutive failure crosses the threshold -> 429.
        response, body = _get(server, "/api/status", "wrong")
        assert response.status == 429
        assert response.getheader("Retry-After") == "1"
        assert json.loads(body)["status"] == "too_many_attempts"
        # Correct secret stays locked out until the cooldown expires, and
        # the backup-model POST is gated by the same per-peer lockout.
        assert _get(server, "/api/status", SECRET)[0].status == 429
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request(
            "POST",
            "/api/backup-model",
            json.dumps({"model": "model-b"}),
            headers={
                "X-Pascal-Secret": SECRET,
                "Content-Type": "application/json",
            },
        )
        post_response = connection.getresponse()
        post_response.read()
        connection.close()
        assert post_response.status == 429
        assert env_path.read_text() == "REVIEW_MODEL=model-a\n"

        # After the 1s lockout, a correct secret succeeds and clears state.
        clock["t"] += 1.01
        assert _get(server, "/api/history", SECRET)[0].status == 200
        assert _get(server, "/api/status", "wrong")[0].status == 401
        # Failures 2-4 stay 401; failure 5 crosses the threshold again.
        for _ in range(3):
            assert _get(server, "/api/status", "wrong")[0].status == 401
        assert _get(server, "/api/status", "wrong")[0].status == 429
        clock["t"] += 1.01
        # Sixth consecutive failure doubles the lockout to 2s.
        assert _get(server, "/api/status", "wrong")[0].status == 429
        clock["t"] += 1.5
        assert _get(server, "/api/status", SECRET)[0].status == 429
        clock["t"] += 0.6
        assert _get(server, "/api/status", SECRET)[0].status == 200
    finally:
        server.server_close()


def test_dashboard_auth_success_clears_failure_count(tmp_path):
    """A successful auth resets the per-peer failure counter so unrelated
    later typos do not accumulate into a lockout."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET, settings=_dashboard_settings())
    try:
        for _ in range(4):
            assert _get(server, "/api/status", "wrong")[0].status == 401
        assert _get(server, "/api/status", SECRET)[0].status == 200
        for _ in range(4):
            assert _get(server, "/api/status", "wrong")[0].status == 401
    finally:
        server.server_close()


def test_pre_request_log_methods_do_not_crash_without_requestline(tmp_path, caplog):
    """Regression #816: log_error/log_message/log_request dereferenced
    self.requestline, which is unset when a socket times out before the
    request line is parsed. They must fall back to '-' instead of raising
    AttributeError inside the handler's error path."""
    import logging

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server = create_server(store=store, secret=SECRET, port=0)
    try:
        Handler = server.RequestHandlerClass

        class PreRequest:
            log_request = Handler.log_request
            log_error = Handler.log_error
            log_message = Handler.log_message

        handler = PreRequest()
        assert not hasattr(handler, "requestline")
        with caplog.at_level(logging.INFO, logger="delivery.server"):
            handler.log_error("Request timed out")
            handler.log_message("some message %s", "x")
            handler.log_request("400", "-")
        messages = [
            rec.getMessage() for rec in caplog.records if rec.name == "delivery.server"
        ]
        assert any("webhook - Request timed out" in m for m in messages), messages
        assert any("webhook - some message x" in m for m in messages), messages
        assert any("webhook - 400" in m for m in messages), messages
    finally:
        server.server_close()


def test_main_startup_error_paths_exit_cleanly_naming_variable_438(
    tmp_path, monkeypatch
):
    """Regression #438: missing secret, non-integer port and bad platform
    must raise SystemExit with operator-facing messages, not tracebacks."""
    import pytest

    from delivery import server as server_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("GITHUB_WEBHOOK_PORT", raising=False)
    monkeypatch.delenv("PASCAL_PLATFORM", raising=False)

    with pytest.raises(
        SystemExit, match="GITHUB_WEBHOOK_SECRET is required"
    ) as missing_secret:
        server_mod.main([])
    assert missing_secret.value.code not in (0, None)

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "s")
    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "abc")
    with pytest.raises(
        SystemExit, match="GITHUB_WEBHOOK_PORT must be an integer"
    ) as bad_port:
        server_mod.main([])
    assert bad_port.value.code not in (0, None)

    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "9999")
    monkeypatch.setenv("PASCAL_PLATFORM", "bitbucket")
    with pytest.raises(SystemExit, match="PASCAL_PLATFORM must be") as bad_platform:
        server_mod.main([])
    assert bad_platform.value.code not in (0, None)


def test_server_sanitizes_control_chars_in_logged_requestline(tmp_path, caplog):
    """Regression #1513: raw ESC/NUL/newlines in the HTTP request line
    must be sanitized before logging in log_request/log_error."""
    import logging
    import socket

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET, settings=_dashboard_settings())
    try:
        host, port = server.server_address[:2]
        with caplog.at_level(logging.INFO, logger="delivery.server"):
            with socket.create_connection((host, port), timeout=5) as sock:
                sock.sendall(
                    b"GET /\x1b[31mRED\x1b[0m HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
                )
                sock.recv(4096)
            with socket.create_connection((host, port), timeout=5) as sock:
                sock.sendall(
                    b"BAD\x00METHOD / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
                )
                sock.recv(4096)
        messages = [
            rec.getMessage() for rec in caplog.records if rec.name == "delivery.server"
        ]
        assert any("RED" in m for m in messages)
        assert any("BAD" in m for m in messages)
        for m in messages:
            assert "\x1b" not in m
            assert "\x00" not in m
            assert "\n" not in m
            assert "\r" not in m
    finally:
        server.server_close()


def test_content_length_with_many_leading_zeros_accepted_both_post_routes_1385(
    tmp_path,
):
    """Regression #1385: a small Content-Length padded with >10 leading
    zeros was 413'd before parsing although its value was tiny. The
    significant-digit check must accept it on both POST routes while
    the overlong-digit 413 guard stays intact."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET, settings=_dashboard_settings())
    try:

        def raw(payload):
            with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
                sock.sendall(payload)
                sock.shutdown(socket.SHUT_WR)
                sock.settimeout(10)
                data = b""
                while chunk := sock.recv(4096):
                    data += chunk
            head, _, body = data.partition(b"\r\n\r\n")
            return int(head.split(b" ", 2)[1]), json.loads(body)

        body = b"{}"
        # Webhook route: 2-byte body with 11-character padded length
        # reaches the signature check (401), not 413.
        request = (
            "POST /github/webhook HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Length: 00000000002\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode() + body
        assert raw(request) == (401, {"status": "invalid_signature"})

        # Backup-model route: reaches the model check. A body with no model
        # is an unsavable token (#1646), so 400 invalid_model.
        request = (
            "POST /api/backup-model HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            f"X-Pascal-Secret: {SECRET}\r\n"
            "Content-Length: 00000000002\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode() + body
        assert raw(request) == (400, {"status": "invalid_model"})

        # Still 413 for a genuinely huge significant value / digit run.
        request = (
            "POST /github/webhook HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            f"Content-Length: {'9' * 5000}\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode()
        assert raw(request)[0] == 413

        # All-zero Content-Length (any width) is a legal zero-length body
        # (#1385 Pascal review): it must not 413; both routes reach their
        # normal empty-body answer.
        request = (
            "POST /github/webhook HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Length: 00000000000000000000\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode()
        assert raw(request) == (401, {"status": "invalid_signature"})
        request = (
            "POST /api/backup-model HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            f"X-Pascal-Secret: {SECRET}\r\n"
            "Content-Length: 00000000000000000000\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode()
        assert raw(request) == (400, {"status": "invalid_json"})
    finally:
        server.server_close()


@pytest.mark.parametrize("raw", ["", "   ", " 127.0.0.1 "])
def test_main_empty_host_falls_back_to_loopback_default_417(tmp_path, monkeypatch, raw):
    """Regression #417: present-but-empty GITHUB_WEBHOOK_HOST must not
    bind 0.0.0.0; it falls back to the documented loopback default."""
    import delivery.server as server_module

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "test-secret-for-main")
    monkeypatch.setenv("GITHUB_WEBHOOK_HOST", raw)
    monkeypatch.setenv("REVIEW_DELIVERY_DB", str(tmp_path / "delivery.sqlite3"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server_module, "load_dotenv", lambda: None)
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        raise OSError(98, "Address already in use")

    monkeypatch.setattr(server_module, "create_server", capture)
    with pytest.raises(SystemExit):
        server_module.main()
    assert seen["host"] == "127.0.0.1"


def test_set_env_model_preserves_symlinked_env(tmp_path):
    """Regression #2176: os.replace replaced a symlinked .env with a
    regular file and left the link target's REVIEW_MODEL stale; the save
    must write through the link instead."""
    from delivery.server import _set_env_model

    real = tmp_path / "real.env"
    real.write_text("REVIEW_MODEL=old-model\n")
    link = tmp_path / ".env"
    link.symlink_to(real)

    _set_env_model(link, "new-model")

    assert link.is_symlink()
    assert real.read_text() == "REVIEW_MODEL=new-model\n"


def test_server_sanitizes_unverified_delivery_header_in_handler_error_log(
    tmp_path, caplog, monkeypatch
):
    """Regression #2252: the handler-error path logged the UNVERIFIED
    X-GitHub-Delivery / X-Gitlab-Event-UUID header verbatim, so ANSI/NUL
    bytes from an unauthenticated request reached the server log."""
    import logging
    import socket

    import delivery.server as server_module

    def boom(*args, **kwargs):
        raise RuntimeError("simulated handler failure")

    monkeypatch.setattr(server_module, "handle_webhook", boom)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET, settings=_dashboard_settings())
    try:
        host, port = server.server_address[:2]
        body = b'{"action":"opened"}'
        with caplog.at_level(logging.ERROR, logger="delivery.server"):
            with socket.create_connection((host, port), timeout=5) as sock:
                sock.sendall(
                    b"POST /github/webhook HTTP/1.1\r\n"
                    b"Host: localhost\r\n"
                    b"Content-Length: " + str(len(body)).encode() + b"\r\n"
                    b"X-GitHub-Event: pull_request\r\n"
                    b"X-GitHub-Delivery: dl\x1b[31mRED\x1b[0m\x00x\r\n"
                    b"X-Hub-Signature-256: sha256=" + b"0" * 64 + b"\r\n"
                    b"Connection: close\r\n\r\n" + body
                )
                sock.recv(4096)
        messages = [
            rec.getMessage() for rec in caplog.records if rec.name == "delivery.server"
        ]
        assert any("handler raised" in m for m in messages), messages
        for m in messages:
            assert "\x1b" not in m
            assert "\x00" not in m
    finally:
        server.server_close()


def _raw_request_1510(port, data):
    with socket.create_connection(("127.0.0.1", port)) as sock:
        sock.sendall(data)
        sock.shutdown(socket.SHUT_WR)
        response = b""
        while chunk := sock.recv(4096):
            response += chunk
    return response.partition(b"\r\n\r\n")


def test_access_log_warns_on_error_statuses_752(tmp_path):
    """Regression #752: every access-log line (200/401/404) was emitted
    at INFO, so auth failures and path probes were indistinguishable
    from successful intake by severity. Status >= 400 must log at
    WARNING while routine 2xx/3xx stays INFO."""
    import logging

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append((record.levelno, record.getMessage()))

    handler = Capture(level=logging.INFO)
    logger = server_module.logger
    logger.addHandler(handler)
    old_level = logger.level
    logger.setLevel(logging.INFO)
    try:
        ok, _ = _get(server, "/api/status", secret_header=SECRET)
        missing, _ = _get(server, "/no-such-path")
        bad, _ = _get(server, "/api/status", secret_header="wrong-secret")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        server.server_close()
    assert (ok.status, missing.status, bad.status) == (200, 404, 401)

    ok_lines = [
        (level, message)
        for level, message in records
        if "/api/status" in message and "200" in message
    ]
    assert ok_lines, records
    assert all(level == logging.INFO for level, _ in ok_lines), ok_lines
    for status in ("404", "401"):
        error_lines = [
            (level, message)
            for level, message in records
            if status in message and "webhook" in message
        ]
        assert error_lines, records
        assert all(level >= logging.WARNING for level, _ in error_lines), (
            status,
            error_lines,
        )
    assert not any(
        level == logging.INFO and ("401" in message or "404" in message)
        for level, message in records
    ), records


def test_post_transfer_encoding_with_content_length_rejected_1510(tmp_path):
    """Regression #1510: TE + CL together was processed (CL wins);
    RFC 7230 §3.3.3 requires 400 + close on both POST routes."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store, SECRET, settings=_dashboard_settings(), env_path=env_path
    )
    try:
        payload = json.dumps({"model": "model-b"}).encode()
        raw = (
            "POST /api/backup-model HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            f"X-Pascal-Secret: {SECRET}\r\n"
            "Transfer-Encoding: chunked\r\n"
            f"Content-Length: {len(payload)}\r\n"
            "Content-Type: application/json\r\n"
            "Connection: close\r\n\r\n"
        ).encode() + payload
        head, _, body = _raw_request_1510(server.server_port, raw)
        assert b" 400 " in head, head
        assert json.loads(body) == {"status": "ambiguous_framing"}
        assert env_path.read_text() == "REVIEW_MODEL=model-a\n"

        headers, wbody = _request()
        lines = [
            "POST /github/webhook HTTP/1.1",
            "Host: 127.0.0.1",
            "Transfer-Encoding: chunked",
            f"Content-Length: {len(wbody)}",
            "Connection: close",
        ] + [f"{k}: {v}" for k, v in headers.items()]
        raw = ("\r\n".join(lines) + "\r\n\r\n").encode() + wbody
        head, _, body = _raw_request_1510(server.server_port, raw)
        assert b" 400 " in head, head
        assert json.loads(body) == {"status": "ambiguous_framing"}
        assert store.recent_jobs(limit=5) == []
    finally:
        server.server_close()


def _raw_request_1511(port, data):
    with socket.create_connection(("127.0.0.1", port)) as sock:
        sock.sendall(data)
        sock.shutdown(socket.SHUT_WR)
        response = b""
        while chunk := sock.recv(4096):
            response += chunk
    return response.partition(b"\r\n\r\n")


def test_http11_requests_require_one_valid_host_header_1511(tmp_path):
    """Regression #1511: HTTP/1.1 requests with missing, duplicate, empty
    or invalid Host were accepted; RFC 7230 §5.4 requires 400."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        port = server.server_port
        bad_requests = [
            b"GET /healthz HTTP/1.1\r\nConnection: close\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: a\r\nHost: b\r\nConnection: close\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost:\r\nConnection: close\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: bad host_name\r\nConnection: close\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: a:99999\r\nConnection: close\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: a:0\r\nConnection: close\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: [....]\r\nConnection: close\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: [12345::1]\r\nConnection: close\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: [1:2:3:4:5:6:7:8:9]\r\nConnection: close\r\n\r\n",
        ]
        for raw in bad_requests:
            head, _, body = _raw_request_1511(port, raw)
            assert b" 400 " in head, (raw, head)
            assert json.loads(body) == {"status": "invalid_host"}
        for good in (
            b"Host: 127.0.0.1\r\n",
            b"Host: localhost:8080\r\n",
            b"Host: [::1]\r\n",
            b"Host: [::1]:8080\r\n",
        ):
            raw = b"GET /healthz HTTP/1.1\r\n" + good + b"Connection: close\r\n\r\n"
            head, _, body = _raw_request_1511(port, raw)
            assert b" 200 " in head, (good, head)
    finally:
        server.server_close()


def test_host_header_oversized_port_digit_run_is_400_3115(tmp_path):
    """Regression #3115: a Host port beyond int()'s 4300-digit cap used
    to escape validation with ValueError, drop the connection without an
    HTTP response and log a traceback. Judge significant digits first so
    both reg-name and IPv6-literal hosts answer 400 invalid_host."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        port = server.server_port
        bad_hosts = [
            b"example.com:" + b"9" * 5000,
            b"[::1]:" + b"9" * 5000,
            b"example.com:" + b"0" * 5000 + b"9" * 6,
            b"[::1]:" + b"0" * 5000 + b"9" * 6,
        ]
        for host in bad_hosts:
            raw = (
                b"GET /healthz HTTP/1.1\r\nHost: "
                + host
                + (b"\r\nConnection: close\r\n\r\n")
            )
            head, _, body = _raw_request_1511(port, raw)
            assert b" 400 " in head, (len(host), head)
            assert json.loads(body) == {"status": "invalid_host"}
        for good in (
            b"example.com:0000008080",
            b"[::1]:0000008080",
        ):
            raw = (
                b"GET /healthz HTTP/1.1\r\nHost: "
                + good
                + (b"\r\nConnection: close\r\n\r\n")
            )
            head, _, body = _raw_request_1511(port, raw)
            assert b" 200 " in head, (good, head)
    finally:
        server.server_close()


def test_dashboard_authorized_non_latin1_header_returns_false_1410(tmp_path):
    """Regression #1410: a header value whose latin-1 encode raises
    (direct handler call with a stub header mapping carrying a non-latin-1
    char) must yield False, not raise UnicodeEncodeError and drop the
    connection instead of answering 401."""
    import types
    from email.message import Message

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server = create_server(store=store, secret=SECRET, port=0)
    try:
        handler_cls = server.RequestHandlerClass
        # #1594: _authorized also consults the per-peer throttle.
        throttle = {
            "_auth_remaining": lambda: 0.0,
            "_clear_auth_failures": lambda: None,
            "_record_auth_failure": lambda: None,
        }

        def headers(*values):
            message = Message()
            for value in values:
                message["X-Pascal-Secret"] = value
            return message

        bad = types.SimpleNamespace(headers=headers("\u0100"), **throttle)
        assert handler_cls._authorized(bad) is False
        # Control: the real secret still authenticates.
        good = types.SimpleNamespace(headers=headers(SECRET), **throttle)
        assert handler_cls._authorized(good) is True
        missing = types.SimpleNamespace(headers=headers(), **throttle)
        assert handler_cls._authorized(missing) is False
    finally:
        server.server_close()


def test_send_handlers_swallow_write_timeout_error_1383(tmp_path):
    """Regression #1383: _send/_send_html caught only ConnectionError,
    so a socket-write TimeoutError (OSError sibling, not a
    ConnectionError subclass) on a stalled peer escaped raw."""
    from types import SimpleNamespace

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        handler_cls = server.RequestHandlerClass
        for method, args in (
            ("_send", (200, {"status": "ok"})),
            ("_send_html", (200, "<html></html>")),
        ):
            # Instance-level stubs only (Pascal review): never mutate the
            # shared RequestHandlerClass here.
            handler = object.__new__(handler_cls)

            def raise_timeout(*_a, **_k):
                raise TimeoutError("write timed out")

            handler.send_response = raise_timeout
            handler.send_header = lambda *a, **k: None
            handler.end_headers = lambda *a, **k: None
            handler.wfile = SimpleNamespace(write=raise_timeout)
            getattr(handler, method)(*args)  # must not raise

            # A non-peer OSError is a server bug and must propagate
            # instead of being swallowed (#1383 Pascal review).
            handler2 = object.__new__(handler_cls)

            def raise_badfd(*_a, **_k):
                raise OSError("bad file descriptor")

            handler2.send_response = lambda *a, **k: None
            handler2.send_header = lambda *a, **k: None
            handler2.end_headers = lambda *a, **k: None
            handler2.wfile = SimpleNamespace(write=raise_badfd)
            with pytest.raises(OSError, match="bad file descriptor"):
                getattr(handler2, method)(*args)
    finally:
        server.server_close()


def test_dashboard_status_filters_unsavable_models_1646(tmp_path):
    """Regression #1646: the dashboard picker was built from every
    routes[].models entry, including models the token writer can never
    persist; unsavable entries must be filtered out of /api/status."""
    from types import SimpleNamespace

    from delivery.server import _dashboard_status

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    route = SimpleNamespace(
        provider="local",
        base_url="http://127.0.0.1/v1",
        models=(
            "good-model",
            "a b",
            'a"b',
            "line1\nline2",
            "\udcffsur",
            "",
        ),
        allowed_providers=(),
    )
    settings = SimpleNamespace(
        routes=(route,),
        pass_mode="single",
        prompt_version="v16",
        min_confidence=0.7,
        allow_nits=False,
    )
    status = _dashboard_status(store, settings)
    assert status["routes"][0]["models"] == ["good-model"]


def test_backup_model_unsavable_token_returns_400_invalid_model_1646(tmp_path):
    """Regression #1646: selecting an unsavable model returned a
    misleading 500 env_write_failed; it must now be 400 invalid_model
    and leave .env untouched."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    env_path = tmp_path / ".env"
    env_path.write_text("REVIEW_MODEL=model-a\n")
    server, _thread = _serve(
        store, SECRET, settings=_dashboard_settings(), env_path=env_path
    )
    try:
        for model in ("a b", 'a"b', "line1\nline2", "\udcffsur", ""):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
            connection.request(
                "POST",
                "/api/backup-model",
                json.dumps({"model": model}),
                headers={
                    "X-Pascal-Secret": SECRET,
                    "Content-Type": "application/json",
                },
            )
            response = connection.getresponse()
            body = response.read()
            connection.close()
            assert response.status == 400, (model, response.status, body)
            assert json.loads(body) == {"status": "invalid_model"}, model
        assert env_path.read_text() == "REVIEW_MODEL=model-a\n"
    finally:
        server.server_close()


def test_post_absolute_form_target_routes_like_origin_form_1512(tmp_path):
    """Regression #1512: RFC 7230 §5.3.1 absolute-form POST targets hit
    exact-string comparisons and 404'd; both GET and POST now parse the
    target path identically, and malformed absolutes answer a clean 404."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        headers, body = _request()
        head_lines = [
            "POST http://127.0.0.1/github/webhook HTTP/1.1",
            "Host: 127.0.0.1",
            f"Content-Length: {len(body)}",
            "Connection: close",
        ] + [f"{k}: {v}" for k, v in headers.items()]
        raw = ("\r\n".join(head_lines) + "\r\n\r\n").encode() + body
        head, _, rbody = _raw_request_1510(server.server_port, raw)
        assert b" 202 " in head, head
        assert json.loads(rbody) == {"status": "queued"}

        malformed = (
            b"POST http://[::1/github/webhook HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
        head, _, rbody = _raw_request_1510(server.server_port, malformed)
        assert b" 404 " in head, head
        assert json.loads(rbody) == {"status": "not_found"}
    finally:
        server.server_close()


def test_head_healthz_returns_200_headers_without_body(tmp_path):
    """Regression #418: HEAD /healthz must answer 200 (headers only)
    so external HEAD health monitors see a healthy server."""
    import http.client as _hc

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        conn = _hc.HTTPConnection("127.0.0.1", server.server_port)
        conn.request("HEAD", "/healthz")
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        assert resp.status == 200
        assert body == b""
        assert resp.getheader("Content-Type") == "application/json"
        head_length = int(resp.getheader("Content-Length"))
        assert resp.getheader("X-Content-Type-Options") == "nosniff"

        get_resp, get_body = _get(server, "/healthz")
        assert get_resp.status == 200
        # #674: the probe body carries worker liveness next to the ok.
        assert json.loads(get_body) == {
            "status": "ok",
            "worker_alive": False,
            "worker_last_seen_at": None,
            "worker_last_seen_age_s": None,
        }
        # #2856: HEAD advertises the byte length GET answers with.
        assert head_length == len(get_body)

        conn = _hc.HTTPConnection("127.0.0.1", server.server_port)
        conn.request("HEAD", "/no-such-path")
        other = conn.getresponse()
        other_body = other.read()
        conn.close()
        assert other.status == 404 and other_body == b""
    finally:
        server.server_close()


def test_main_out_of_range_port_keeps_accurate_message_1310(tmp_path, monkeypatch):
    """Regression #1310: GITHUB_WEBHOOK_PORT=70000 exited with 'must be
    an integer', discarding _env_port's 'must be in 1..65535, got 70000'.
    Non-integers keep the integer message."""
    import pytest

    import delivery.server as server_module

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "test-secret-for-main")
    monkeypatch.setenv("REVIEW_DELIVERY_DB", str(tmp_path / "delivery.sqlite3"))
    monkeypatch.setattr(server_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(server_module, "configure_logging", lambda log_to=None: None)

    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "70000")
    with pytest.raises(SystemExit) as excinfo:
        server_module.main()
    message = str(excinfo.value)
    assert "1..65535" in message and "70000" in message, message

    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "not-a-port")
    with pytest.raises(SystemExit) as excinfo:
        server_module.main()
    assert str(excinfo.value) == "GITHUB_WEBHOOK_PORT must be an integer"


def test_main_corrupt_ledger_exits_cleanly_not_sqlite_traceback(tmp_path, monkeypatch):
    """Regression #1514: a corrupt delivery DB must map to server
    main()'s clean SystemExit naming the store."""
    import pytest

    import delivery.server as server_module

    db = tmp_path / "delivery.sqlite3"
    db.write_bytes(b"not a sqlite database" * 20)
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "test-secret-for-main")
    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "65342")
    monkeypatch.setenv("REVIEW_DELIVERY_DB", str(db))
    monkeypatch.setattr(server_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(server_module, "configure_logging", lambda log_to=None: None)
    with pytest.raises(SystemExit, match="delivery store"):
        server_module.main()


def test_webhook_port_rejects_loose_int_spellings_probe_cannot_use_1448(monkeypatch):
    """Regression #1448: int() accepted whitespace/'+'/'_'/unicode-digit
    spellings that the shell health probe interpolates raw and fails on,
    so the server exited healthy-looking then got killed. Strict ASCII
    decimal is the one contract both sides share."""
    import pytest

    from delivery.server import _env_port

    for bad in (
        " 8765",
        "8765 ",
        "+8765",
        "8_765",
        "8765\n",
        "\u0668\u0667\u0666\u0665",
    ):
        monkeypatch.setenv("GITHUB_WEBHOOK_PORT", bad)
        with pytest.raises(ValueError, match="decimal integer"):
            _env_port()
    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "08765")
    assert _env_port() == 8765
    monkeypatch.setenv("GITHUB_WEBHOOK_PORT", "8765")
    assert _env_port() == 8765


def test_do_get_malformed_absolute_form_target_returns_400_555(tmp_path):
    """Regression #555: a malformed absolute-form request-target makes
    urlparse raise Invalid IPv6 URL before dispatch; do_GET must answer a
    structured 400 instead of letting the exception drop the connection
    with zero bytes (and must not take /healthz down with it)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    server, _thread = _serve(store, SECRET)
    try:
        with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
            sock.sendall(b"GET http://[::1/api/status HTTP/1.1\r\nHost: x\r\n\r\n")
            sock.settimeout(5)
            data = b""
            while True:
                try:
                    chunk = sock.recv(4096)
                except OSError:
                    break
                if not chunk:
                    break
                data += chunk
        assert data, "server dropped the connection with no response"
        head, _, body = data.partition(b"\r\n\r\n")
        assert b"400" in head.split(b"\r\n")[0], data
        assert json.loads(body) == {"status": "invalid_path"}
        # A valid request on the same server still works.
        with socket.create_connection(("127.0.0.1", server.server_port)) as sock:
            sock.sendall(b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n")
            sock.settimeout(5)
            ok = sock.recv(4096)
        assert b"200" in ok.split(b"\r\n")[0], ok
    finally:
        server.shutdown()
        server.server_close()
