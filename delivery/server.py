"""Local HTTP ingress for GitHub pull-request webhooks."""

from __future__ import annotations

import hmac
import json
import logging
import os
import stat
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from engine.config import Settings, configure_logging, load_dotenv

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


def _set_env_model(env_path: str | Path, model: str) -> None:
    """Persist REVIEW_MODEL=<model> in the .env file (backup selection, #76).

    Rewrites every active REVIEW_MODEL line (including `export ` prefixed
    ones, so no stale duplicate can win on reload), preserving every other
    line byte-for-byte; appends one when absent. Atomic via temp+replace.
    A running worker/server picks the change up on restart (settings are
    resolved at process start) — callers surface that honestly.
    """
    path = Path(env_path)
    raw_pieces = (
        path.read_bytes().decode("utf-8").splitlines(keepends=True)
        if path.exists()
        else []
    )
    out: list[str] = []
    replaced = False
    last_terminator = "\n"
    for piece in raw_pieces:
        if piece.endswith("\r\n"):
            content, terminator = piece[:-2], "\r\n"
        elif piece and piece[-1] in "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029":
            content, terminator = piece[:-1], piece[-1]
        else:
            content, terminator = piece, ""
        if terminator:
            last_terminator = terminator
        stripped = content.strip()
        if stripped.startswith("export "):
            stripped = stripped[len("export "):].lstrip()
        if stripped.startswith("REVIEW_MODEL="):
            out.append(f"REVIEW_MODEL={model}{terminator}")
            replaced = True
        else:
            out.append(piece)
    if not replaced:
        if out and not out[-1].endswith(
            ("\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")
        ):
            out[-1] += "\n"
        out.append(f"REVIEW_MODEL={model}{last_terminator}" if out[:-1] or raw_pieces else f"REVIEW_MODEL={model}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    # mkstemp creates 0600; preserve the existing file's mode so other
    # principals that read .env (e.g. the worker) keep working (#76 review).
    existing_mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".env.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write("".join(out))
        if existing_mode is not None:
            os.chmod(tmp, existing_mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _dashboard_status(store: DeliveryStore, settings) -> dict:
    routes = []
    if settings is not None:
        for route in settings.routes:
            routes.append({
                "provider": route.provider,
                "base_url": route.base_url,
                "models": list(route.models),
                "allowed_providers": list(route.allowed_providers),
            })
    recent = []
    for job in store.recent_jobs(limit=10):
        recent.append({k: v for k, v in job.items() if k != "comments"})
    return {
        "jobs": store.job_state_counts(),
        **store.worker_liveness(),
        "routes": routes,
        "pass_mode": settings.pass_mode if settings else None,
        "prompt_version": settings.prompt_version if settings else None,
        "min_confidence": settings.min_confidence if settings else None,
        "allow_nits": settings.allow_nits if settings else None,
        "recent": recent,
    }


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#020617">
<title>Pascal Dashboard</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%230f172a' stroke='%23334155'/%3E%3Cpath d='M10 24V8h7a5 5 0 010 10h-7' fill='none' stroke='%2322d3ee' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E">
<style>
/* Theme tokens, taken from assets/pascal-hero.svg (navy bg, cyan->emerald
   accent, JetBrains Mono wordmark). No web fonts: the dashboard is a
   local-first tool and must work offline. */
:root{
  --bg:#020617; --bg2:#0b1220; --panel:#0f172a; --line:#1e293b; --line2:#334155;
  --ink:#f8fafc; --muted:#94a3b8; --accent:#22d3ee; --accent2:#34d399;
  --amber:#fbbf24; --danger:#fb7185; --accent-ink:#031018;
  --sans:system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
  color-scheme:dark;
}
*{box-sizing:border-box}
body{
  margin:0;min-height:100vh;color:var(--ink);font:400 16px/1.55 var(--sans);-webkit-font-smoothing:antialiased;
  background:
    radial-gradient(55% 40% at 12% 0%,rgba(34,211,238,.14),transparent 70%),
    linear-gradient(rgba(30,41,59,.45) 1px,transparent 1px),
    linear-gradient(90deg,rgba(30,41,59,.45) 1px,transparent 1px),
    linear-gradient(180deg,var(--bg2),var(--bg));
  background-size:auto,40px 40px,40px 40px,auto;
}
.wrap{max-width:960px;margin:0 auto;padding:32px 24px 64px}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}

header.top{margin-bottom:28px}
.brand{display:flex;align-items:center;gap:14px}
.brand svg{width:40px;height:40px;flex:none}
h1{font:700 clamp(26px,4vw,38px)/1.1 var(--mono);letter-spacing:-.04em;margin:0}
h1::after{content:"";display:block;width:132px;height:5px;margin-top:12px;border-radius:3px;background:linear-gradient(90deg,var(--accent),var(--accent2))}
.tag{margin:12px 0 0;color:var(--accent);font:600 14px var(--mono)}

h2{font:700 19px var(--mono);letter-spacing:-.02em;margin:0 0 14px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px 22px;margin:0 0 22px}

.auth{display:flex;flex-wrap:wrap;gap:10px;align-items:end;margin-bottom:18px}
.auth label,.backup label{display:flex;flex-direction:column;gap:6px;font-size:14px;color:var(--muted)}
.auth label{flex:1 1 280px}
input,select{background:var(--bg);color:var(--ink);border:1px solid var(--line2);border-radius:8px;padding:9px 12px;font:400 15px var(--sans)}
input:focus,select:focus{border-color:var(--accent)}
.btn{padding:10px 18px;border-radius:8px;font:600 15px var(--sans);cursor:pointer;border:1px solid var(--line2);background:var(--panel);color:var(--ink)}
.btn.primary{background:linear-gradient(90deg,var(--accent),var(--accent2));border-color:transparent;color:var(--accent-ink)}
.btn:hover{filter:brightness(1.1)}
.btn:active{filter:brightness(.95)}

#error{margin:0 0 18px}
#error:not(:empty){padding:12px 16px;border:1px solid rgba(251,113,133,.5);border-radius:8px;background:rgba(251,113,133,.1);color:#fda4af}

.counts{display:flex;flex-wrap:wrap;gap:8px}
.count{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border:1px solid var(--line2);border-radius:999px;background:var(--bg2);font:500 14px var(--mono)}
.count::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--accent)}
.count.is-complete::before{background:var(--accent2)}
.count.is-processing::before,.count.is-blocked::before{background:var(--amber)}
.count.is-failed::before{background:var(--danger)}

#routes{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{font:600 12px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
tr:hover td{background:rgba(34,211,238,.05)}

.backup{display:flex;flex-wrap:wrap;align-items:end;gap:10px;margin:16px 0 0}
#backup-result{font-size:14px;color:var(--muted);padding-bottom:10px}

.job{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--line2);border-radius:10px;margin:0 0 10px}
.job.is-queued{border-left-color:var(--accent)}
.job.is-complete{border-left-color:var(--accent2)}
.job.is-processing,.job.is-blocked{border-left-color:var(--amber)}
.job.is-failed{border-left-color:var(--danger)}
.job summary{cursor:pointer;padding:12px 16px;font:500 14px var(--mono)}
.job summary:hover{color:var(--accent)}
.job p{margin:0;padding:0 16px 12px;color:var(--muted)}
.job pre{margin:0 12px 12px;padding:12px 14px;background:var(--bg);border:1px solid var(--line);border-radius:8px;overflow-x:auto;font:400 13px/1.6 var(--mono);white-space:pre-wrap;word-break:break-word}

@media (max-width:640px){
  .wrap{padding:24px 16px 48px}
  .panel{padding:16px}
  .auth .btn{flex:1 1 100%}
}
</style>
</head>
<body>
<div class="wrap">
<header class="top">
  <div class="brand">
    <svg viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="7" fill="#0f172a" stroke="#334155"/><path d="M10 24V8h7a5 5 0 010 10h-7" fill="none" stroke="#22d3ee" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>
    <h1>Pascal Dashboard</h1>
  </div>
  <p class="tag">Precision-first AI code review</p>
</header>
<div class="auth">
  <label>Webhook secret <input id="secret" type="password" autocomplete="current-password"></label>
  <button id="reload" class="btn primary" type="button">Load</button>
</div>
<p id="error" role="alert"></p>
<section class="panel">
  <h2>Pipeline</h2>
  <div id="counts" class="counts"></div>
</section>
<section class="panel">
  <h2>Model / provider chain</h2>
  <div id="routes"></div>
  <p class="backup"><label>Backup model
  <select id="backup-model"></select></label>
  <button id="save-backup" class="btn" type="button">Save backup model</button>
  <span id="backup-result"></span></p>
</section>
<section>
  <h2>History</h2>
  <div id="history"></div>
</section>
</div>
<script>
(function () {
  var secretInput = document.getElementById('secret');
  secretInput.value = sessionStorage.getItem('pascal-secret') || '';
  function el(tag, text) {
    var node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function api(path, options) {
    sessionStorage.setItem('pascal-secret', secretInput.value);
    var headers = Object.assign(
      {'X-Pascal-Secret': secretInput.value}, (options && options.headers) || {});
    return fetch(path, Object.assign({}, options, {headers: headers}))
      .then(function (r) {
        return r.json().then(function (data) {
          if (!r.ok) throw new Error(data.status || ('HTTP ' + r.status));
          return data;
        });
      });
  }
  function renderTable(rows, columns) {
    var table = el('table');
    var head = el('tr');
    columns.forEach(function (c) { head.appendChild(el('th', c)); });
    table.appendChild(head);
    rows.forEach(function (row) {
      var tr = el('tr');
      columns.forEach(function (c) { tr.appendChild(el('td', String(row[c] ?? ''))); });
      table.appendChild(tr);
    });
    return table;
  }
  function load() {
    document.getElementById('error').textContent = '';
    api('/api/status').then(function (status) {
      var counts = document.getElementById('counts');
      counts.textContent = '';
      Object.keys(status.jobs).sort().forEach(function (state) {
        var pill = el('span', state + ': ' + status.jobs[state]);
        pill.className = 'count is-' + state;
        counts.appendChild(pill);
      });
      var routes = document.getElementById('routes');
      routes.textContent = '';
      routes.appendChild(renderTable(status.routes, ['provider', 'base_url', 'models']));
      var select = document.getElementById('backup-model');
      select.textContent = '';
      status.routes.forEach(function (route) {
        route.models.forEach(function (model) {
          var option = el('option', model);
          option.value = model;
          select.appendChild(option);
        });
      });
      return api('/api/history?limit=20');
    }).then(function (data) {
      var history = document.getElementById('history');
      history.textContent = '';
      data.jobs.forEach(function (job) {
        var details = el('details');
        details.className = 'job is-' + job.state;
        details.appendChild(el('summary',
          job.repo + '#' + job.number + ' [' + job.state + '] ' +
          (job.head_sha || '').slice(0, 7) + ' — ' + job.comments_count + ' comment(s)'));
        if (job.comments_count === 0) {
          details.appendChild(el('p', 'No comments.'));
        }
        job.comments.forEach(function (comment) {
          var pre = el('pre', (comment.path || '?') + ':' + (comment.line ?? '?') +
            '\\n' + (comment.body || ''));
          details.appendChild(pre);
        });
        history.appendChild(details);
      });
    }).catch(function (err) {
      document.getElementById('error').textContent = 'Failed to load: ' + err.message;
    });
  }
  document.getElementById('reload').addEventListener('click', load);
  document.getElementById('save-backup').addEventListener('click', function () {
    var model = document.getElementById('backup-model').value;
    api('/api/backup-model', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model: model})
    }).then(function () {
      document.getElementById('backup-result').textContent =
        'Saved ' + model + ' (restart server/worker to apply).';
    }).catch(function (err) {
      document.getElementById('backup-result').textContent = 'Failed: ' + err.message;
    });
  });
  if (secretInput.value) load();
})();
</script>
</body>
</html>
"""


def create_server(
    *,
    store: DeliveryStore,
    secret: str,
    host: str = "127.0.0.1",
    port: int = DEFAULT_WEBHOOK_PORT,
    settings: Settings | None = None,
    env_path: str | Path = ".env",
    platform: str = "github",
) -> ThreadingHTTPServer:
    """Create an HTTP listener; loopback-only by default, TLS belongs upstream."""
    if not secret:
        raise ValueError("GitHub webhook secret is required")

    class Handler(BaseHTTPRequestHandler):
        server_version = "ReviewAgentDelivery/1"
        # version_string() appends " " + sys_version; blanking it keeps
        # the interpreter version out of every Server header (#387).
        sys_version = ""

        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(10.0)

        def _send(self, status: int, value: dict) -> None:
            raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, status: int, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("X-Content-Type-Options", "nosniff")
            # The dashboard asks operators to type the webhook secret:
            # never frameable or sniffable (#387).
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy", "frame-ancestors 'none'"
            )
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self) -> bool:
            provided = self.headers.get("X-Pascal-Secret", "")
            # Compare as bytes: str compare_digest raises TypeError on
            # non-ASCII headers (latin-1 decoded by http.server).
            try:
                return hmac.compare_digest(
                    provided.encode("latin-1"), secret.encode("utf-8")
                )
            except (UnicodeEncodeError, TypeError):
                return False

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/healthz":
                self._send(200, {"status": "ok"})
            elif parsed.path == "/":
                self._send_html(200, DASHBOARD_HTML)
            elif parsed.path in ("/api/status", "/api/history"):
                if not self._authorized():
                    self._send(401, {"status": "unauthorized"})
                elif parsed.path == "/api/status":
                    self._send(200, _dashboard_status(store, settings))
                else:
                    params = parse_qs(parsed.query)
                    try:
                        limit = int(params.get("limit", ["20"])[0])
                    except ValueError:
                        self._send(400, {"status": "invalid_limit"})
                        return
                    limit = max(1, min(limit, 100))
                    jobs = store.recent_jobs(limit=limit)
                    for job in jobs:
                        # recent_jobs sets comments_count to the full total;
                        # truncating here must not recompute it from the
                        # capped list (#141).
                        job["comments"] = job["comments"][:10]
                    self._send(200, {"jobs": jobs})
            else:
                self._send(404, {"status": "not_found"})

        def _handle_backup_model(self) -> None:
            if not self._authorized():
                self._send(401, {"status": "unauthorized"})
                return
            raw_length = self.headers.get("Content-Length")
            if raw_length is None or not raw_length.isdecimal() or int(raw_length) > 65536:
                self._send(413, {"status": "body_too_large"})
                return
            length = int(raw_length)
            try:
                body = self.rfile.read(length)
            except OSError:
                # Stalled sender: the 10s read timeout raises
                # TimeoutError (an OSError) instead of returning a
                # short body. Answer the same structured 400 as the
                # half-closed case rather than dropping the
                # connection silently (#453).
                self._send(400, {"status": "truncated_body"})
                return
            if len(body) != length:
                # Same framing guard as the webhook route (#348): a
                # mid-body disconnect must not parse as a valid short
                # body and rewrite .env behind a 200.
                self._send(400, {"status": "truncated_body"})
                return
            try:
                payload = json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send(400, {"status": "invalid_json"})
                return
            model = payload.get("model") if isinstance(payload, dict) else None
            if settings is None:
                self._send(503, {"status": "settings_unavailable"})
                return
            known_models = {
                m for route in settings.routes for m in route.models
            }
            if not isinstance(model, str) or model not in known_models:
                self._send(400, {"status": "unknown_model"})
                return
            try:
                _set_env_model(env_path, model)
            except (OSError, ValueError):
                # ValueError covers UnicodeDecodeError from a non-UTF-8 .env.
                logger.exception("backup model env write failed")
                self._send(500, {"status": "env_write_failed"})
                return
            self._send(
                200, {"status": "ok", "model": model, "restart_required": True}
            )

        def do_POST(self) -> None:
            if self.path == "/api/backup-model":
                self._handle_backup_model()
                return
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
            try:
                body = self.rfile.read(length)
            except OSError:
                # Stalled sender (read timeout fires TimeoutError,
                # an OSError): same structured 400 as half-closed
                # truncation, not a silent empty close (#453).
                self._send(400, {"status": "truncated_body"})
                return
            if len(body) != length:
                self._send(400, {"status": "truncated_body"})
                return
            headers = {
                name: self.headers.get(name, "")
                for name in (
                    "X-GitHub-Event",
                    "X-GitHub-Delivery",
                    "X-Hub-Signature-256",
                    "X-Gitlab-Token",
                    "X-Gitlab-Event-UUID",
                    "X-Gitlab-Event",
                )
            }
            try:
                if platform == "gitlab":
                    from .gitlab import handle_gitlab_webhook

                    status, value = handle_gitlab_webhook(headers, body, secret, store)
                else:
                    status, value = handle_webhook(headers, body, secret, store)
            except Exception:
                # Never let one delivery kill the listener or drop the request
                # silently: return a 500 so GitHub knows to retry alerts, and
                # log the traceback so the failure is actually debuggable.
                delivery = (
                    headers.get("X-GitHub-Delivery")
                    or headers.get("X-Gitlab-Event-UUID")
                    or "unknown"
                )
                logger.exception("webhook %s handler raised", delivery)
                status, value = 500, {"status": "handler_error"}
            self._send(status, value)

        def log_message(self, format: str, *args) -> None:
            # Request bodies, signatures, and credentials are never logged.
            logger.info("webhook HTTP %s", args[1] if len(args) > 1 else "request")

    return _DeliveryHTTPServer((host, port), Handler)


def main() -> int:
    configure_logging()
    load_dotenv()
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
    if not secret:
        raise SystemExit("GITHUB_WEBHOOK_SECRET is required")
    host = os.environ.get("GITHUB_WEBHOOK_HOST", "127.0.0.1")
    try:
        port = _env_port()
    except ValueError as exc:
        raise SystemExit("GITHUB_WEBHOOK_PORT must be an integer") from exc
    platform = os.environ.get("PASCAL_PLATFORM", "github").lower()
    if platform not in ("github", "gitlab"):
        raise SystemExit("PASCAL_PLATFORM must be 'github' or 'gitlab'")
    store = DeliveryStore(os.environ.get("REVIEW_DELIVERY_DB", "data/delivery.sqlite3"))
    # Dashboard model display (#76) is best-effort: a keyless/misconfigured
    # environment must not stop webhook intake.
    try:
        dashboard_settings = Settings.from_env()
    except Exception:  # noqa: BLE001 — dashboard degrades to no route info
        logger.warning("dashboard settings unavailable; routes will be empty")
        dashboard_settings = None
    server = create_server(
        store=store, secret=secret, host=host, port=port,
        settings=dashboard_settings, platform=platform,
    )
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
