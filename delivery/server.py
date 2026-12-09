"""Local HTTP ingress for GitHub pull-request webhooks."""

from __future__ import annotations

import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from engine.config import load_dotenv

from .store import DeliveryStore
from .webhook import MAX_BODY_BYTES, handle_webhook

logger = logging.getLogger(__name__)
WEBHOOK_PATH = "/github/webhook"
_MAX_ACTIVE_REQUESTS = 32


class _DeliveryHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, RequestHandlerClass, bind_and_activate=True):
        self._request_slots = threading.BoundedSemaphore(_MAX_ACTIVE_REQUESTS)
        super().__init__(server_address, RequestHandlerClass, bind_and_activate)

    def process_request(self, request, client_address):
        if not self._request_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._request_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()


# Single source for the webhook port default: entrypoint.sh's readiness
# wait, the Dockerfile EXPOSE/HEALTHCHECK, README, and .env.example all
# assume 8765, so main() must default to the same value (#53).
DEFAULT_WEBHOOK_PORT = 8765


def _env_port() -> int:
    return int(os.environ.get("GITHUB_WEBHOOK_PORT", str(DEFAULT_WEBHOOK_PORT)))


def create_server(
    *,
    store: DeliveryStore,
    secret: str,
    host: str = "127.0.0.1",
    port: int = DEFAULT_WEBHOOK_PORT,
) -> ThreadingHTTPServer:
    """Create an HTTP listener; loopback-only by default, TLS belongs upstream."""
    if not secret:
        raise ValueError("GitHub webhook secret is required")

    class Handler(BaseHTTPRequestHandler):
        server_version = "ReviewAgentDelivery/1"

        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(10.0)

        def _send(self, status: int, value: dict[str, str]) -> None:
            raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"status": "not_found"})

        def do_POST(self) -> None:
            if self.path != WEBHOOK_PATH:
                self._send(404, {"status": "not_found"})
                return
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                self._send(411, {"status": "content_length_required"})
                return
            if not raw_length.isdecimal():
                self._send(400, {"status": "invalid_content_length"})
                return
            if len(raw_length) > 10:
                self._send(413, {"status": "body_too_large"})
                return
            length = int(raw_length)
            if length > MAX_BODY_BYTES:
                self._send(413, {"status": "body_too_large"})
                return
            body = self.rfile.read(length)
            if len(body) != length:
                self._send(400, {"status": "truncated_body"})
                return
            headers = {
                name: self.headers.get(name, "")
                for name in (
                    "X-GitHub-Event",
                    "X-GitHub-Delivery",
                    "X-Hub-Signature-256",
                )
            }
            try:
                status, value = handle_webhook(headers, body, secret, store)
            except Exception:
                # Never let one delivery kill the listener or drop the request
                # silently: return a 500 so GitHub knows to retry alerts, and
                # log the traceback so the failure is actually debuggable.
                delivery = headers.get("X-GitHub-Delivery", "unknown")
                logger.exception("webhook %s handler raised", delivery)
                status, value = 500, {"status": "handler_error"}
            self._send(status, value)

        def log_message(self, format: str, *args) -> None:
            # Request bodies, signatures, and credentials are never logged.
            logger.info("webhook HTTP %s", args[1] if len(args) > 1 else "request")

    return _DeliveryHTTPServer((host, port), Handler)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    load_dotenv()
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
    if not secret:
        raise SystemExit("GITHUB_WEBHOOK_SECRET is required")
    host = os.environ.get("GITHUB_WEBHOOK_HOST", "127.0.0.1")
    try:
        port = _env_port()
    except ValueError as exc:
        raise SystemExit("GITHUB_WEBHOOK_PORT must be an integer") from exc
    store = DeliveryStore(os.environ.get("REVIEW_DELIVERY_DB", "data/delivery.sqlite3"))
    server = create_server(store=store, secret=secret, host=host, port=port)
    logger.info("webhook server listening at http://%s:%s%s", host, port, WEBHOOK_PATH)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
