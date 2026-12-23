"""Local HTTP ingress for GitHub pull-request webhooks."""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import socket
import stat
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import ParseResult, parse_qs, urlparse

from engine.config import (
    Settings,
    configure_logging,
    is_strict_int,
    load_dotenv,
    log_file,
)
from engine.prompt import PROMPT_VERSION

from . import restore_child_signal_dispositions
from .store import DeliveryStore, StoreCorruptionError
from .webhook import MAX_BODY_BYTES, clean_header_value, handle_webhook

logger = logging.getLogger(__name__)
WEBHOOK_PATH = "/github/webhook"
# #1511: RFC 7230 §5.4 Host = uri-host [ ":" port ]; IP-literal or reg-name.
_HOST_NAME_RE = re.compile(r"^[A-Za-z0-9._~!$&'()*+,;=%-]+$")


def _valid_host_header(host: str) -> bool:
    """One valid Host header value: IPv6 literal or reg-name, with an
    optional numeric port in 1..65535."""
    if not host:
        return False
    if host.startswith("["):
        end = host.find("]")
        if end == -1:
            return False
        try:
            ipaddress.IPv6Address(host[1:end])
        except ValueError:
            return False
        rest = host[end + 1 :]
        if not rest:
            return True
        if not rest.startswith(":"):
            return False
        port_text = rest[1:]
    else:
        name, sep, port_text = host.partition(":")
        if not _HOST_NAME_RE.fullmatch(name):
            return False
        if not sep:
            return True
    if not port_text or not port_text.isascii() or not port_text.isdigit():
        return False
    return 1 <= int(port_text) <= 65535


_MAX_ACTIVE_REQUESTS = 32
# Total pre-dispatch deadline (#869): the 10s socket timeout in
# Handler.setup() is per-recv, so a client dripping bytes inside
# an unfinished request line/headers kept resetting it and held
# one of the _MAX_ACTIVE_REQUESTS slots forever (handlers are
# not invoked until headers complete, so a body-read deadline
# cannot cover this phase). The watchdog started in setup()
# closes the connection if parse_request() has not completed
# within this total budget; parse_request cancels it once the
# headers are in.
_HEADER_DEADLINE_S = 10.0
# Total body-read deadline (#1933): the per-recv socket timeout is
# reset by every byte, so a client dripping one byte every <10s kept
# one of the _MAX_ACTIVE_REQUESTS slots (and a handler thread) held
# for days. This watchdog starts right before the body read and is
# cancelled once it returns; on expiry it shuts down only the read
# half so the blocked recv unwinds and the handler can still answer
# the existing structured 400 truncated_body.
_BODY_DEADLINE_S = 10.0
# Short total deadline for draining an unread request body after an
# early error response (#1525), so close() does not send RST.
_EARLY_DRAIN_DEADLINE_S = 0.5
# Bounded shutdown drain for in-flight handler threads (#1665).
# daemon_threads=True keeps stdlib block_on_close from tracking
# handlers, so server_close() alone returns while a handler is still
# mid-request; main() joins tracked handlers up to this fixed deadline
# so in-flight writes finish without hanging shutdown on a slow client.
_HANDLER_DRAIN_TIMEOUT_S = 2.0
# Bounded receive drain for a shed connection (#650): the client has
# usually already written its request head/body into our receive queue,
# and closing with unread data makes the kernel answer with an RST that
# races the 503 we just wrote. Drain what is already queued (bounded in
# bytes) so real senders parse the 503 instead of ECONNRESET.
_SHED_DRAIN_MAX_BYTES = 1 << 20
# Dashboard auth throttling (#1594): the X-Pascal-Secret header is the
# only gate for /api/* and the backup-model POST, and it doubles as the
# webhook HMAC key. Unlimited wrong guesses could dictionary-attack a
# human-chosen secret at line rate. After this many consecutive failures
# from one peer, deny with 429 until an exponentially growing lockout
# (capped) expires; a successful auth clears the counter.
_AUTH_FAILURE_THRESHOLD = 5
_AUTH_LOCKOUT_BASE_S = 1.0
_AUTH_LOCKOUT_MAX_S = 60.0
_AUTH_RETRY_AFTER_MAX_S = 60
# Bound the per-IP failure map so unauthenticated churn cannot grow it
# without limit (no auth needed to reach the endpoint).
_AUTH_STATE_MAX_IPS = 1024


class _DeliveryHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    # #735: TCPServer's default listen backlog is 5, far below the
    # _MAX_ACTIVE_REQUESTS (32) handler semaphore; a burst overflowed the
    # kernel accept queue and got RSTs with no log line before admission
    # control ever ran. Let the semaphore, not the kernel queue, be the limit.
    request_queue_size = 64

    def __init__(self, server_address, RequestHandlerClass, bind_and_activate=True):
        self._request_slots = threading.BoundedSemaphore(_MAX_ACTIVE_REQUESTS)
        self._handler_threads: set[threading.Thread] = set()
        self._handler_threads_lock = threading.Lock()
        super().__init__(server_address, RequestHandlerClass, bind_and_activate)

    def process_request(self, request, client_address):
        if not self._request_slots.acquire(blocking=False):
            # #650: shedding must be observable — return a minimal 503
            # so senders can retry-classify the overload, and log the
            # drop so operators can see intake shedding happening.
            logger.warning(
                "request shed: all %d handler slots busy (peer %s)",
                _MAX_ACTIVE_REQUESTS,
                client_address,
            )
            self._send_overloaded(request)
            self._drain_shed_request(request)
            self.shutdown_request(request)
            return
        # #1665 review: register the thread BEFORE start() so a
        # KeyboardInterrupt landing between start() and the thread's
        # first instruction cannot let drain_handlers observe an empty
        # set and miss the in-flight handler.
        thread = threading.Thread(
            target=self.process_request_thread,
            args=(request, client_address),
        )
        thread.daemon = self.daemon_threads
        with self._handler_threads_lock:
            self._handler_threads.add(thread)
        try:
            thread.start()
        except Exception:
            with self._handler_threads_lock:
                self._handler_threads.discard(thread)
            self._request_slots.release()
            raise

    @staticmethod
    def _send_overloaded(request) -> None:
        """Best-effort minimal 503 for a shed connection (#650)."""
        body = b'{"status": "overloaded"}'
        response = (
            b"HTTP/1.0 503 Service Unavailable\r\n"
            b"Content-Type: application/json\r\n"
            b"Retry-After: 1\r\n"
            b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
            b"Connection: close\r\n"
            b"\r\n" + body
        )
        try:
            request.sendall(response)
        except OSError:
            pass

    @staticmethod
    def _drain_shed_request(request) -> None:
        """Half-close and discard already-received bytes before closing (#650).

        Closing a socket that still has unread data in its receive queue
        makes the kernel emit an RST, which can beat the 503 to the client
        and surface as ECONNRESET/EPIPE instead of the status. Shut down
        our write half (the peer sees EOF after the 503) and discard what
        the client already sent. This runs on the accept thread, so it
        never waits for more: a slow peer must not stall intake.
        """
        try:
            request.shutdown(socket.SHUT_WR)
            request.setblocking(False)
            drained = 0
            while drained < _SHED_DRAIN_MAX_BYTES:
                chunk = request.recv(65536)
                if not chunk:
                    break
                drained += len(chunk)
        except OSError:
            pass  # nothing left to read (BlockingIOError) or the peer is gone

    def process_request_thread(self, request, client_address):
        thread = threading.current_thread()
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._handler_threads_lock:
                self._handler_threads.discard(thread)
            self._request_slots.release()

    def drain_handlers(self, timeout: float) -> None:
        """Bounded-join in-flight handler threads (#1665).

        Handlers are daemon threads so stdlib block_on_close never
        tracks them; join the tracked set up to ``timeout`` so normal
        in-flight work finishes before process exit without letting a
        slow-drip client hold shutdown past the deadline.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        attempted: set[threading.Thread] = set()
        while True:
            with self._handler_threads_lock:
                threads = [t for t in self._handler_threads if t not in attempted]
            if not threads:
                return
            for thread in threads:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                # #1665 review: track attempted threads so a still-alive
                # one is not re-joined in a spin loop; the deadline
                # bounds it either way.
                thread.join(remaining)
                attempted.add(thread)
            if time.monotonic() >= deadline:
                return

    def handle_error(self, request, client_address):
        # #1666: a watchdog-killed partial request line makes stdlib
        # send_error() raise BrokenPipeError on the shut-down socket;
        # the default handler prints a full traceback per slow-drip
        # connection (unbounded log flood). Connection/timeout errors
        # are expected peer-gone noise — log one line, no traceback.
        exc_type = sys.exc_info()[0]
        if exc_type is not None and issubclass(
            exc_type, (ConnectionError, TimeoutError)
        ):
            logger.warning(
                "request handler ended early for %s (%s)",
                client_address,
                exc_type.__name__,
            )
            return
        super().handle_error(request, client_address)


class _DeliveryHTTPServerV6(_DeliveryHTTPServer):
    """IPv6 twin of _DeliveryHTTPServer (AF_INET6 by default).

    ThreadingHTTPServer is IPv4-only, so a resolvable IPv6 loopback
    host such as ``::1`` (the natural IPv6 spelling of the documented
    loopback default) tracebacked at bind with a raw ``gaierror``
    (#1333). ``create_server`` picks this class when the resolved
    host family is AF_INET6.
    """

    address_family = socket.AF_INET6


def _resolve_bind_address(
    host: str, port: int
) -> tuple[type[_DeliveryHTTPServer], tuple]:
    """Resolve ``host`` to (server class, bind address) by family (#1333).

    ``getaddrinfo`` with ``SOCK_STREAM`` picks the family the host
    actually resolves to, so IPv4 hosts keep today's AF_INET behavior
    and an explicit IPv6 literal (``::1``) binds on AF_INET6 instead
    of tracebacking. For a name that resolves to both families (a
    ``localhost`` whose resolver answers ``::1`` first), prefer the
    AF_INET answer when one exists: the entrypoint healthcheck probes
    ``127.0.0.1``, which an IPv6-only ``::1`` listener refuses
    (#1626). The returned address is the canonical sockaddr tuple for
    the family — for AF_INET6 that is the 4-tuple http.server expects.
    An unresolvable host still raises ``socket.gaierror`` from here
    (the #563 clean-exit surface); that is a genuinely unknown host,
    not a wrong-family one.
    """
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    chosen = infos[0]
    if ":" not in host:
        for info in infos:
            if info[0] == socket.AF_INET:
                chosen = info
                break
    family, _type, _proto, _canon, sockaddr = chosen
    if family == socket.AF_INET6:
        return _DeliveryHTTPServerV6, sockaddr
    return _DeliveryHTTPServer, sockaddr


# Single source for the webhook port default: entrypoint.sh's readiness
# wait, the Dockerfile EXPOSE/HEALTHCHECK, README, and .env.example all
# assume 8765, so main() must default to the same value (#53).
DEFAULT_WEBHOOK_PORT = 8765


def _env_port() -> int:
    raw = os.environ.get("GITHUB_WEBHOOK_PORT", str(DEFAULT_WEBHOOK_PORT))
    # #1448: strict ASCII-decimal only. int() also accepts surrounding
    # whitespace, a leading '+', and underscore separators, which the
    # shell probes (entrypoint.sh / Dockerfile HEALTHCHECK) interpolate
    # raw into a curl URL and reject — killing a healthy server after
    # the readiness loop. One contract both sides agree on.
    if not raw or not raw.isascii() or not raw.isdigit():
        raise ValueError(f"GITHUB_WEBHOOK_PORT must be a decimal integer, got {raw!r}")
    port = int(raw)
    # Out-of-range values passed straight to the socket bind: 0 binds
    # an ephemeral port the entrypoint/healthcheck never probes (a
    # healthy-looking process that is permanently "unhealthy"), and
    # negatives/huge values surface as raw socket tracebacks (#1242).
    # main() already converts ValueError to a clean SystemExit.
    if not 1 <= port <= 65535:
        raise ValueError(f"GITHUB_WEBHOOK_PORT must be in 1..65535, got {port}")
    return port


def effective_webhook_host(default: str = "127.0.0.1") -> str:
    """The bind host the server will listen on, including .env (#526).

    Reads .env through the same loader as main() so the entrypoint can
    apply its container default (0.0.0.0) only when neither the process
    environment nor .env sets GITHUB_WEBHOOK_HOST: an explicit loopback
    host in .env (a co-located reverse proxy) must not be overridden by
    the entrypoint's export, because the loader's real-env precedence
    would then pin 0.0.0.0 for the whole run.
    """
    load_dotenv()
    host = (os.environ.get("GITHUB_WEBHOOK_HOST") or "").strip()
    return host or default


def effective_webhook_port() -> int:
    """The port the server will listen on, including .env (#415).

    Reads .env through the same loader as main() so the entrypoint and
    Docker HEALTHCHECK probe the address the server actually binds.
    """
    load_dotenv()
    return _env_port()


_ENV_TMP_ORPHAN_AGE_S = 3600.0
_ENV_TMP_SUFFIX_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789_"


def _is_env_tmp_orphan_name(name: str) -> bool:
    """True iff `name` matches a temp file _set_env_model can leave.

    mkstemp(prefix=".env.", suffix=".tmp") emits `.env.<8 random>.tmp`
    (#788); only that exact shape is swept, never operator files like
    `.env.backup.tmp`.
    """
    if not (name.startswith(".env.") and name.endswith(".tmp")):
        return False
    middle = name[len(".env.") : -len(".tmp")]
    return len(middle) == 8 and all(c in _ENV_TMP_SUFFIX_CHARS for c in middle)


def _sweep_env_tmp_orphans(
    env_path: str | Path = ".env",
    *,
    now: float | None = None,
    max_age_s: float = _ENV_TMP_ORPHAN_AGE_S,
) -> None:
    """Remove aged ``.env.<random>.tmp`` orphans left by a crash (#788).

    _set_env_model unlinks its temp file on exceptions, but kill -9 or
    power loss between mkstemp and replace leaves it behind forever.
    Only writer-shaped names older than a grace cutoff are removed, so
    a concurrent dashboard save's in-flight temp file is safe. Best-effort:
    an unreadable directory must never block server startup.
    """
    path = Path(env_path)
    directories = {path.parent}
    try:
        if path.is_symlink():
            # A symlinked .env is replaced at its resolved target (#2176),
            # so its temp file lives in the target's directory.
            directories.add(path.resolve().parent)
    except OSError:
        pass
    cutoff = (time.time() if now is None else now) - max_age_s
    for directory in directories:
        try:
            with os.scandir(directory) as scanner:
                for entry in scanner:
                    if not _is_env_tmp_orphan_name(entry.name):
                        continue
                    try:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        if entry.stat(follow_symlinks=False).st_mtime >= cutoff:
                            continue
                        os.unlink(entry.path)
                    except OSError:
                        continue
        except OSError:
            continue


def _is_savable_model_token(model: object) -> bool:
    """True when ``model`` can be persisted as one REVIEW_MODEL token (#1646).

    Mirrors the writer's #889 guard: a non-empty single token with no
    whitespace, control characters, quotes, or un-encodable surrogates.
    """
    if (
        not isinstance(model, str)
        or not model
        or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in model)
        or '"' in model
        or "'" in model
    ):
        return False
    try:
        model.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _set_env_model(env_path: str | Path, model: str) -> None:
    """Persist REVIEW_MODEL=<model> in the .env file (backup selection, #76).

    Rewrites every active REVIEW_MODEL line (including `export ` prefixed
    ones, so no stale duplicate can win on reload), preserving every other
    line byte-for-byte; appends one when absent. Atomic and durable via
    temp+replace with file and directory fsyncs (#754).
    A running worker/server picks the change up on restart (settings are
    resolved at process start) — callers surface that honestly.
    """
    # #889: the model is interpolated verbatim into REVIEW_MODEL=<model>.
    # A model carrying a line terminator/control char, whitespace, or a
    # quote would split into extra physical .env lines on reload — and
    # the first-wins loader means an injected line placed before the
    # real key (e.g. REVIEW_API_KEY) hijacks it on restart. Refuse such
    # values at the writer, before touching the file.
    if not _is_savable_model_token(model):
        raise ValueError("model must be a single token without whitespace or quotes")
    path = Path(env_path)
    # Split ONLY on "\n" (#1873, #1814): the loader splits on "\n"
    # alone, so exotic separators (\x0b/\x0c/\x85/U+2028...) are
    # value content here too. A trailing "\r" is part of a CRLF
    # terminator, preserved byte-for-byte.
    # Decode with utf-8-sig like load_dotenv (#345, #2052): a BOM'd
    # .env must not leave "\ufeff" on the first key, hiding an active
    # REVIEW_MODEL line and appending a duplicate the loader's
    # first-wins rule then ignores. Non-UTF-8 files raise
    # UnicodeDecodeError, surfaced as a distinct status by the route.
    raw_text = path.read_bytes().decode("utf-8-sig") if path.exists() else ""
    raw_pieces: list[str] = []
    if raw_text:
        parts = raw_text.split("\n")
        raw_pieces = [part + "\n" for part in parts[:-1]]
        if parts[-1]:
            raw_pieces.append(parts[-1])
    out: list[str] = []
    replaced = False
    last_terminator = "\n"
    for line_number, piece in enumerate(raw_pieces, start=1):
        if piece.endswith("\r\n"):
            content, terminator = piece[:-2], "\r\n"
        elif piece.endswith("\n"):
            content, terminator = piece[:-1], "\n"
        else:
            content, terminator = piece, ""
        if terminator:
            last_terminator = terminator
        stripped = content.strip()
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, has_eq, raw_existing = stripped.partition("=")
        if has_eq and key.strip() == "REVIEW_MODEL":
            # #2047: the existing value must be a plain token before we
            # replace the line. The -<model> guard above protects the
            # new value; without the same check on the old value, an
            # operator's quoted/whitespace line (e.g. /home/ops/'model')
            # was silently overwritten with the dashboard choice. Refuse
            # and leave the file untouched rather than corrupt a line we
            # did not author. Exotic separators (e.g. U+2028) never split
            # a line here because the file was split on "\n" only above.
            # Match the key the way load_dotenv reads it (#2207), so
            # `REVIEW_MODEL = old` is rewritten instead of duplicated.
            existing = raw_existing.strip()
            if any(
                ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F or ch in "\"'"
                for ch in existing
            ):
                raise ValueError(
                    f"existing REVIEW_MODEL line {line_number} is not a plain "
                    f"token; refusing to overwrite: {stripped!r}"
                )
            out.append(f"REVIEW_MODEL={model}{terminator}")
            replaced = True
        else:
            out.append(piece)
    if not replaced:
        if out and not out[-1].endswith("\n"):
            out[-1] += last_terminator
        out.append(f"REVIEW_MODEL={model}{last_terminator}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # #1632: os.replace below severs hardlinks, so another link name to
    # the same .env inode would silently keep the old REVIEW_MODEL
    # while this save reported success. A hardlinked file cannot be
    # swapped atomically without breaking the link, so overwrite the
    # inode in place (truncate + write + fsync) to preserve the link.
    try:
        hardlinked = path.exists() and path.stat().st_nlink > 1
    except OSError:
        hardlinked = False
    if hardlinked:
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write("".join(out))
            fh.flush()
            os.fsync(fh.fileno())
        return
    # #2176: a symlinked .env must stay a symlink, and the linked target
    # is what the worker reads — resolve it and atomically replace THAT
    # file instead of renaming over the symlink and leaving the target
    # stale.
    try:
        symlinked = path.is_symlink()
    except OSError:
        symlinked = False
    target = path.resolve() if symlinked else path
    # mkstemp creates 0600; preserve the existing file's mode so other
    # principals that read .env (e.g. the worker) keep working (#76 review).
    existing_mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".env.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write("".join(out))
            fh.flush()
            # #818: chmod BEFORE the file fsync so the preserved mode is
            # durable with the data; a chmod after fsync is metadata the
            # directory fsync does not cover.
            if existing_mode is not None:
                os.chmod(tmp, existing_mode)
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        # fsync the parent directory so the rename itself is durable
        # (#754), mirroring engine/cache.py's flush+fsync-before-replace.
        try:
            dir_fd = os.open(target.parent, os.O_RDONLY)
        except OSError:
            pass
        else:
            try:
                os.fsync(dir_fd)
            except OSError:
                pass  # best-effort: the rename already committed (#754 review)
            finally:
                os.close(dir_fd)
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
            routes.append(
                {
                    "provider": route.provider,
                    "base_url": route.base_url,
                    "models": [m for m in route.models if _is_savable_model_token(m)],
                    "allowed_providers": list(route.allowed_providers),
                }
            )
    # "recent" stays as an empty list for payload-shape compatibility
    # (#1043): the dashboard renders History solely from /api/history,
    # and computing recent_jobs(limit=10) here ran the full scan+parse
    # a second time per page load for data no client read.
    return {
        "jobs": store.job_state_counts(),
        **store.worker_liveness(),
        "routes": routes,
        "pass_mode": settings.pass_mode if settings else None,
        "prompt_version": settings.prompt_version if settings else None,
        "min_confidence": settings.min_confidence if settings else None,
        "allow_nits": settings.allow_nits if settings else None,
        "recent": [],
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
.empty{color:var(--muted);margin:0}
.btn:disabled{opacity:.5;cursor:not-allowed}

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
  <p id="worker" class="worker"></p>
</section>
<section class="panel">
  <h2>Model / provider chain</h2>
  <div id="routes"></div>
  <p class="backup"><label>Backup model
  <select id="backup-model"></select></label>
  <button id="save-backup" class="btn" type="button" disabled>Save backup model</button>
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
  // #530: sessionStorage access throws SecurityError where site data is
  // blocked (sandboxed/third-party contexts). Storage is a convenience
  // only, so every access is best-effort with an in-memory fallback —
  // a throw here must never abort the IIFE and leave Load/Save inert.
  var storedSecret = null;
  function readSecret() {
    // The value typed on this page wins: storage may have refused it.
    if (storedSecret !== null) return storedSecret;
    try { return sessionStorage.getItem('pascal-secret'); } catch (e) { return null; }
  }
  function writeSecret(value) {
    storedSecret = value;
    try { sessionStorage.setItem('pascal-secret', value); } catch (e) {}
  }
  secretInput.value = readSecret() || '';
  function el(tag, text) {
    var node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function api(path, options) {
    writeSecret(secretInput.value);
    var headers = Object.assign(
      {'X-Pascal-Secret': secretInput.value}, (options && options.headers) || {});
    // #530: fetch() can also throw synchronously (e.g. a malformed
    // request in a locked-down context); route that through a rejected
    // promise so the existing .catch handlers still display it.
    return new Promise(function (resolve) {
      resolve(fetch(path, Object.assign({}, options, {headers: headers})));
    })
      .then(function (r) {
        return r.text().then(function (text) {
          var data = null;
          try { data = JSON.parse(text); } catch (e) { if (r.ok) throw e; data = null; }
          if (!r.ok) throw new Error((data && data.status) || ('HTTP ' + r.status));
          return data;
        });
      });
  }
  function emptyNote(text) {
    var note = el('p', text);
    note.className = 'empty';
    return note;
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
  var loadSeq = 0;
  var loadsInFlight = 0;
  function load() {
    // Sequence guard (#996): a slow first load must not overwrite a
    // second load's fresher snapshot when responses reorder.
    var seq = ++loadSeq;
    loadsInFlight += 1;
    document.getElementById('error').textContent = '';
    api('/api/status').then(function (status) {
      if (seq !== loadSeq) return null;
      var counts = document.getElementById('counts');
      counts.textContent = '';
      var jobStates = Object.keys(status.jobs).sort();
      if (jobStates.length === 0) {
        counts.appendChild(emptyNote('No jobs yet'));
      }
      jobStates.forEach(function (state) {
        var pill = el('span', state + ': ' + status.jobs[state]);
        pill.className = 'count is-' + state;
        counts.appendChild(pill);
      });
      // #674: render worker liveness in the shipped dashboard, not just
      // in the secret-authenticated /api/status payload.
      var workerPanel = document.getElementById('worker');
      var age = status.worker_last_seen_age_s;
      var ageText = age == null
        ? ''
        : ' (last heartbeat ' + Math.round(age) + 's ago)';
      workerPanel.textContent = status.worker_alive
        ? 'Worker: alive' + ageText
        : 'Worker: dead' + (age == null ? ' (no heartbeat recorded)' : ageText);
      workerPanel.className = 'worker ' + (status.worker_alive ? 'is-alive' : 'is-dead');
      var routes = document.getElementById('routes');
      routes.textContent = '';
      if (status.routes.length === 0) {
        routes.appendChild(emptyNote(
          'No model route configured — set a provider API key.'));
      } else {
        routes.appendChild(renderTable(status.routes, ['provider', 'base_url', 'models']));
      }
      var select = document.getElementById('backup-model');
      select.textContent = '';
      var hasModels = false;
      status.routes.forEach(function (route) {
        route.models.forEach(function (model) {
          var option = el('option', model);
          option.value = model;
          select.appendChild(option);
          hasModels = true;
        });
      });
      document.getElementById('save-backup').disabled = !hasModels;
      return api('/api/history?limit=20');
    }).then(function (data) {
      if (!data || seq !== loadSeq) return;
      var history = document.getElementById('history');
      history.textContent = '';
      if (data.jobs.length === 0) {
        history.appendChild(emptyNote('No jobs yet'));
      }
      data.jobs.forEach(function (job) {
        var details = el('details');
        details.className = 'job is-' + job.state;
        details.appendChild(el('summary',
          job.repo + '#' + job.number + ' [' + job.state + '] ' +
          (job.head_sha || '').slice(0, 7) + ' — ' + job.comments_count + ' comment(s)' +
          (job.verify_failed ? ' — verify_failed' : '') +
          (job.verify_skipped ? ' — verify_skipped' : '')));
        if (job.comments_count === 0) {
          details.appendChild(el('p', 'No comments.'));
        }
        job.comments.forEach(function (comment) {
          var pre = el('pre', (comment.path || '?') + ':' + (comment.line ?? '?') +
            '\\n' + (comment.body || ''));
          details.appendChild(pre);
        });
        if (job.comments_count > job.comments.length) {
          details.appendChild(el('p', 'Showing first ' + job.comments.length +
            ' of ' + job.comments_count + ' comments.'));
        }
        history.appendChild(details);
      });
    }).catch(function (err) {
      if (seq !== loadSeq) return;
      document.getElementById('error').textContent = 'Failed to load: ' + err.message;
    }).finally(function () {
      loadsInFlight -= 1;
    });
  }
  document.getElementById('reload').addEventListener('click', load);
  var saveSeq = 0;
  document.getElementById('save-backup').addEventListener('click', function () {
    // Sequence guard (#1547, mirroring loadSeq/#996): a slow first
    // save must not overwrite a newer second save's result when the
    // POSTs resolve out of order. Disable the button while in flight
    // so a second click cannot send a stale POST at all; finish()
    // always re-enables it (including stale/unsettled completions,
    // via the fallback timer) so the control can never stay locked.
    var seq = ++saveSeq;
    var button = document.getElementById('save-backup');
    var model = document.getElementById('backup-model').value;
    if (!model) {
      document.getElementById('backup-result').textContent =
        'Model routes unavailable — configure a provider key first.';
      return;
    }
    button.disabled = true;
    var finished = false;
    var fallback = setTimeout(function () {
      // Only this save's own timer may re-enable the button: a stale
      // timer must not unlock a newer in-flight save (#1547 review).
      if (seq === saveSeq) finish();
    }, 30000);
    function finish() {
      if (finished) return;
      finished = true;
      clearTimeout(fallback);
      button.disabled = false;
    }
    api('/api/backup-model', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model: model})
    }).then(function () {
      if (seq !== saveSeq) {
        finish();
        return;
      }
      document.getElementById('backup-result').textContent =
        'Saved ' + model + ' (restart server/worker to apply).';
      finish();
    }).catch(function (err) {
      if (seq !== saveSeq) {
        finish();
        return;
      }
      var message = err.message === 'settings_unavailable'
        ? 'Model routes unavailable — configure a provider key first.'
        : 'Failed: ' + err.message;
      document.getElementById('backup-result').textContent = message;
      finish();
    });
  });
  if (secretInput.value) load();
  // Auto-refresh (#1322): poll while the tab is visible so queue and
  // liveness changes appear without clicking Load. Skip the tick while a
  // load is still in flight (Pascal review): a load slower than the
  // interval would always be superseded by the next tick's loadSeq and
  // every response would be discarded, piling fetches onto a hung server.
  setInterval(function () {
    if (document.visibilityState === 'visible' && secretInput.value &&
        loadsInFlight === 0) load();
  }, 20000);
})();
</script>
</body>
</html>
"""


def _access_log_level(code: object) -> int:
    """Severity for an HTTP access-log line: 4xx/5xx are WARNING (#752)."""
    try:
        status = int(code)
    except (TypeError, ValueError):
        return logging.INFO
    return logging.WARNING if status >= 400 else logging.INFO


def _sanitize_log_text(value: object) -> str:
    """Replace control characters (except tab) so untrusted request lines
    cannot inject ANSI escapes, NULs, or forged log lines (#486: shared
    with the webhook/worker/provider log sites)."""
    from engine.safe_repr import log_safe

    return log_safe(value)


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
    if not isinstance(secret, str) or not secret.strip():
        raise ValueError("GitHub webhook secret is required")
    secret = secret.strip()
    # #1361: normalize + validate the platform like main() does; any
    # near-miss used to fall through to the GitHub handler silently.
    if not isinstance(platform, str):
        raise ValueError("platform must be 'github' or 'gitlab'")
    platform = platform.strip().lower()
    if platform not in ("github", "gitlab"):
        raise ValueError("platform must be 'github' or 'gitlab'")
    # Per-peer auth-failure state shared by all handler threads.
    auth_state: dict[str, dict] = {}
    auth_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "ReviewAgentDelivery/1"
        # version_string() appends " " + sys_version; blanking it keeps
        # the interpreter version out of every Server header (#387).
        sys_version = ""

        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(10.0)
            # Total pre-dispatch deadline watchdog (#869): started
            # here, cancelled by parse_request() once the request
            # line + headers are parsed. On expiry the connection
            # is shut down so the blocked readline/parse unwinds
            # and the request slot is released.
            self._header_watchdog = threading.Timer(
                _HEADER_DEADLINE_S, self._expire_header_deadline
            )
            self._header_watchdog.daemon = True
            self._header_watchdog.start()

        def handle_one_request(self) -> None:
            # RFC 7230 §3.5: a server SHOULD ignore at least one empty
            # line received before the request-line (clients/proxies may
            # prepend CRLF on connection reuse). BaseHTTPRequestHandler
            # treats a blank first line as end-of-request and closes with
            # no response (#1527). Skip leading CRLF/LF lines before
            # dispatch; the rest matches the stdlib method, where
            # parse_request() decides close_connection from the protocol
            # version. The 65536 request-line bound still applies to the
            # request line, and the skipped blank lines get the same
            # cumulative bound so a stream of them cannot be used to
            # read past it; the setup() header watchdog also covers
            # their total time.
            try:
                skipped = 0
                while True:
                    self.raw_requestline = self.rfile.readline(65537)
                    if len(self.raw_requestline) > 65536:
                        self.requestline = ""
                        self.request_version = ""
                        self.command = ""
                        self.send_error(HTTPStatus.REQUEST_URI_TOO_LONG)
                        return
                    if not self.raw_requestline:
                        self.close_connection = True
                        return
                    if self.raw_requestline not in (b"\r\n", b"\n"):
                        break
                    skipped += len(self.raw_requestline)
                    if skipped > 65536:
                        self.requestline = ""
                        self.request_version = ""
                        self.command = ""
                        self.send_error(HTTPStatus.REQUEST_URI_TOO_LONG)
                        return
                if not self.parse_request():
                    # parse_request already sent the error response.
                    return
                mname = "do_" + self.command
                if not hasattr(self, mname):
                    self.send_error(
                        HTTPStatus.NOT_IMPLEMENTED,
                        "Unsupported method (%r)" % self.command,
                    )
                    return
                getattr(self, mname)()
                self.wfile.flush()
            except TimeoutError as exc:
                self.log_error("Request timed out: %r", exc)
                self.close_connection = True
                return

        def finish(self) -> None:
            # #1491: handle_one_request() reads the request line BEFORE
            # parse_request() runs; a connect-then-close (FIN -> empty
            # readline) or RST leaves the handler without ever reaching
            # parse_request's cancel, orphaning the 10s Timer thread per
            # connection. finish() always runs from BaseRequestHandler's
            # finally, so cancel here too.
            watchdog = getattr(self, "_header_watchdog", None)
            if watchdog is not None:
                watchdog.cancel()
            super().finish()

        def _expire_header_deadline(self) -> None:
            try:
                self.connection.shutdown(2)  # SHUT_RDWR
            except OSError:
                pass  # peer already gone

        def parse_request(self) -> bool:
            # The header block is read inside super().parse_request(),
            # so the watchdog must stay armed until it RETURNS — only
            # then are the headers complete (#869). Cancel in a
            # finally so a raising parse (timeout/reset) cannot leave
            # the Timer thread alive past the deadline, firing
            # shutdown on an already-closed connection and, repeated
            # over aborted connections, accumulating timer threads
            # beyond the handler slots (#869 review). The per-recv
            # socket timeout still guards the body read from here on.
            try:
                ok = super().parse_request()
                if ok and not self._valid_http11_host():
                    # #1511: RFC 7230 §5.4 requires exactly one valid,
                    # non-empty Host on HTTP/1.1 requests.
                    self.close_connection = True
                    self._send(400, {"status": "invalid_host"})
                    return False
                return ok
            finally:
                watchdog = getattr(self, "_header_watchdog", None)
                if watchdog is not None:
                    watchdog.cancel()

        def _valid_http11_host(self) -> bool:
            if self.request_version == "HTTP/1.0":
                return True
            hosts = self.headers.get_all("Host") if self.headers is not None else None
            if not hosts or len(hosts) != 1:
                return False
            host = hosts[0].strip()
            return _valid_host_header(host)

        def _expire_body_deadline(self) -> None:
            try:
                # Only the read half: the response still needs to be
                # written once the blocked recv returns short/EOF.
                self.connection.shutdown(socket.SHUT_RD)
            except OSError:
                pass  # peer already gone

        def _read_body(self, length: int) -> bytes | None:
            """Read ``length`` bytes under a total deadline (#1933).

            Returns None on an OSError (read timeout/reset); a short
            read is returned as-is. Callers answer both with the
            structured 400 truncated_body. Cancelling the watchdog in
            finally keeps timed-out/aborted requests from leaving timer
            threads behind.
            """
            watchdog = threading.Timer(_BODY_DEADLINE_S, self._expire_body_deadline)
            watchdog.daemon = True
            watchdog.start()
            try:
                return self.rfile.read(length)
            except OSError:
                return None
            finally:
                watchdog.cancel()

        def _send_early(
            self, status: int, value: dict, extra_headers: dict | None = None
        ) -> None:
            """Answer an early-exit path, then drain the unread body (#1525).

            Closing a socket that still has unread received bytes makes
            the kernel send RST, so a sequential send-then-read client
            loses the generated JSON status to BrokenPipe/Reset. Shut the
            write half so the client can read, then discard the declared
            Content-Length under a short total deadline before the
            handler returns. Only call this where the body was not read.
            """
            self._send(status, value, extra_headers)
            try:
                self.wfile.flush()
            except OSError:
                return
            try:
                self.connection.shutdown(socket.SHUT_WR)
            except OSError:
                return
            raw_length = self.headers.get("Content-Length")
            if raw_length is None or not raw_length.isdecimal() or len(raw_length) > 10:
                return
            remaining = int(raw_length)
            if remaining <= 0:
                return
            deadline = time.monotonic() + _EARLY_DRAIN_DEADLINE_S
            try:
                while remaining > 0:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    self.connection.settimeout(left)
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
            except OSError:
                pass

        def _send(
            self,
            status: int,
            value: dict,
            extra_headers: dict | None = None,
            *,
            head_only: bool = False,
        ) -> None:
            try:
                raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
            except (TypeError, ValueError, RecursionError):
                # #1643 backstop: an unserializable value must not
                # drop the connection with no HTTP response.
                logger.exception("response serialization failed")
                status = 500
                raw = b'{"status":"handler_error"}'
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-Content-Type-Options", "nosniff")
                # #535: authenticated dashboard/API JSON must never be
                # cached (shared proxies or back/forward cache).
                self.send_header("Cache-Control", "no-store")
                for name, header_value in (extra_headers or {}).items():
                    self.send_header(name, header_value)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                if not head_only:
                    self.wfile.write(raw)
            except (ConnectionError, TimeoutError):
                # #1383: peer gone (#987) OR a write timeout on a
                # stalled peer. Narrow on purpose (Pascal review): other
                # OSErrors (EBADF/EINVAL from a misused wfile, etc.)
                # are genuine server bugs and must surface.
                pass

        def _send_html(self, status: int, html: str) -> None:
            raw = html.encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("X-Content-Type-Options", "nosniff")
                # The dashboard asks operators to type the webhook secret:
                # never frameable or sniffable (#387).
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
            except (ConnectionError, TimeoutError):
                pass  # #1383: peer gone or write timeout; other OSErrors surface

        def _peer_ip(self) -> str:
            try:
                return str(self.client_address[0])
            except (IndexError, TypeError):
                return ""

        def _auth_remaining(self) -> float:
            """Seconds until this peer's lockout expires (0 when not locked)."""
            ip = self._peer_ip()
            now = time.monotonic()
            with auth_lock:
                entry = auth_state.get(ip)
                if not entry:
                    return 0.0
                remaining = entry["until"] - now
                return remaining if remaining > 0 else 0.0

        def _record_auth_failure(self) -> None:
            ip = self._peer_ip()
            now = time.monotonic()
            with auth_lock:
                entry = auth_state.get(ip)
                if entry is None:
                    if len(auth_state) >= _AUTH_STATE_MAX_IPS:
                        # Evict already-expired lockouts first; if still
                        # full, drop the oldest quarter so a flood of
                        # failing peers cannot grow memory unboundedly.
                        expired = [
                            key
                            for key, value in auth_state.items()
                            if value["until"] <= now
                        ]
                        for key in expired:
                            auth_state.pop(key, None)
                        if len(auth_state) >= _AUTH_STATE_MAX_IPS:
                            for key in list(auth_state)[: _AUTH_STATE_MAX_IPS // 4]:
                                auth_state.pop(key, None)
                    entry = {"failures": 0, "until": 0.0}
                    auth_state[ip] = entry
                entry["failures"] += 1
                if entry["failures"] >= _AUTH_FAILURE_THRESHOLD:
                    exponent = min(entry["failures"] - _AUTH_FAILURE_THRESHOLD, 6)
                    delay = min(
                        _AUTH_LOCKOUT_BASE_S * (2**exponent),
                        _AUTH_LOCKOUT_MAX_S,
                    )
                    entry["until"] = now + delay

        def _clear_auth_failures(self) -> None:
            ip = self._peer_ip()
            with auth_lock:
                auth_state.pop(ip, None)

        def _reject_unauthorized(self) -> None:
            """401, or 429 with Retry-After while a peer is locked out."""
            remaining = self._auth_remaining()
            if remaining > 0:
                retry_after = max(1, math.ceil(remaining))
                retry_after = min(retry_after, _AUTH_RETRY_AFTER_MAX_S)
                self._send_early(
                    429,
                    {
                        "status": "too_many_attempts",
                        "retry_after": retry_after,
                    },
                    extra_headers={"Retry-After": str(retry_after)},
                )
                return
            if len(self.headers.get_all("X-Pascal-Secret") or []) > 1:
                # #1411: malformed, like a duplicate webhook header.
                self._send_early(400, {"status": "duplicate_header"})
                return
            self._send_early(401, {"status": "unauthorized"})

        def _authorized(self) -> bool:
            # #1594: refuse while locked out before comparing the secret,
            # so a wrong guess at line rate is throttled.
            if self._auth_remaining() > 0:
                return False
<<<<<<< HEAD
            # #1411: a duplicated credential header is ambiguous between
            # front parsers (first-wins vs last-wins); reject rather than
            # authenticate on whichever occurrence email.message.get picks.
            values = self.headers.get_all("X-Pascal-Secret") or []
            if len(values) > 1:
                return False
            provided = values[0] if values else ""
=======
            raw = self.headers.get("X-Pascal-Secret", "")
            # #1412: legal trailing OWS is trimmed (stdlib strips only
            # leading OWS); an obs-folded/line-broken value is rejected.
            provided = clean_header_value(raw)
            if provided is None:
                # Malformed, not a guess: it can never match, so it must not
                # use up a real client's attempts.
                logger.warning("rejected a line-folded X-Pascal-Secret header")
                return False
>>>>>>> origin/main
            # Compare as bytes: str compare_digest raises TypeError on
            # non-ASCII headers (latin-1 decoded by http.server).
            try:
                ok = hmac.compare_digest(
                    provided.encode("latin-1"), secret.encode("utf-8")
                )
            except (UnicodeEncodeError, TypeError):
                ok = False
            if ok:
                self._clear_auth_failures()
                return True
            self._record_auth_failure()
            return False

        def _parsed_target(self) -> ParseResult | None:
            """Normalize the request target for every method (#1512).

            Absolute-form ("POST http://host/path") is proxy-emitted and
            valid per RFC 7230 §5.3.1; urlparse extracts its path. A
            malformed absolute (bad IPv6 literal) yields None so the
            caller answers a clean 404 instead of raising.
            """
            try:
                return urlparse(self.path)
            except ValueError:
                return None

        def _healthz_payload(self) -> dict:
            """The /healthz body shared by GET and HEAD.

            #674: the unauthenticated probe used by Docker
            HEALTHCHECK/entrypoint/monitors must expose worker liveness
            so a dead worker is visible outside the secret-protected
            /api/status payload. A ledger read failure must not drop
            the health response.
            """
            try:
                liveness = store.worker_liveness()
            except Exception:
                logger.exception("/healthz liveness read failed")
                liveness = {
                    "worker_alive": False,
                    "worker_last_seen_at": None,
                    "worker_last_seen_age_s": None,
                }
            return {"status": "ok", **liveness}

        def do_HEAD(self) -> None:
            # #418: external HEAD health monitors must see 200 for
            # /healthz; headers only, and the advertised Content-Length
            # must be the one GET answers with (#2856: HEAD used to
            # advertise the pre-liveness body length). #1512: the target
            # is parsed like GET/POST so absolute-form probes route too.
            parsed = self._parsed_target()
            if parsed is not None and parsed.path == "/healthz":
                self._send(200, self._healthz_payload(), head_only=True)
            else:
                self._send(404, {"status": "not_found"}, head_only=True)

        def _strict_get_path(self, parsed: ParseResult) -> str:
            """The path GET routes on; "" (answered 404) if not canonical (#1413).

            ``urlparse`` drops ``;params`` and ``#fragment``, and stdlib
            ``parse_request`` collapses a leading ``//``, so one endpoint
            answered under several wire paths. Absolute-form targets are
            legitimate (#1512) and keep their path.
            """
            parts = self.requestline.split()
            target = parts[1] if len(parts) >= 2 else ""
            if target.startswith("//") or parsed.params or "#" in target:
                return ""
            return parsed.path

        def do_GET(self) -> None:
            parsed = self._parsed_target()
            if parsed is None:
                # #555: GET answers the same structured 400 as the other
                # bad-input paths.
                self._send(400, {"status": "invalid_path"})
                return
            strict_path = self._strict_get_path(parsed)
            if strict_path == "/healthz":
                self._send(200, self._healthz_payload())
            elif strict_path == "/":
                self._send_html(200, DASHBOARD_HTML)
            elif strict_path in ("/api/status", "/api/history"):
                if not self._authorized():
                    self._reject_unauthorized()
                    return
                try:
                    self._handle_api_get(parsed)
                except Exception:
                    # #2268: mirror do_POST's guard — never let one store
                    # failure (locked/corrupt ledger, a malformed row)
                    # drop the connection with no HTTP response at all.
                    logger.exception("%s handler raised", parsed.path)
                    self._send(500, {"status": "handler_error"})
            else:
                self._send(404, {"status": "not_found"})

        def _handle_api_get(self, parsed: ParseResult) -> None:
            if parsed.path == "/api/status":
                self._send(200, _dashboard_status(store, settings))
                return
            # #1384: keep present-but-blank values so ?limit= and
            # ?limit reach int() and 400 invalid_limit instead of
            # silently falling back to the default.
            params = parse_qs(parsed.query, keep_blank_values=True)
            raw_limit = params.get("limit", ["20"])[0]
            if not is_strict_int(raw_limit):
                # #1278: bare int() accepted "1_0", "+5", padding and
                # non-ASCII digits as valid limits.
                self._send(400, {"status": "invalid_limit"})
                return
            limit = int(raw_limit)
            limit = max(1, min(limit, 100))
            # Cap comments at parse time (#945): comments_count
            # is the full total from the store, the list itself
            # is capped to the 10 the dashboard serves (#141).
            jobs = store.recent_jobs(limit=limit, comments_limit=10)
            self._send(200, {"jobs": jobs})

        def _handle_backup_model(self) -> None:
            if not self._authorized():
                self._reject_unauthorized()
                return
            # Mirror the webhook route's three-way Content-Length
            # split (#870): missing -> 411, non-decimal -> 400,
            # oversize -> 413 (this route's own 65536 limit).
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                self._send_early(411, {"status": "content_length_required"})
                return
            # #734: RFC 9110 §8.6 permits OWS around the field value;
            # strip it the way http.client strips leading OWS so a
            # padded legal value is not a 400.
            raw_length = raw_length.strip(" \t")
            if not raw_length.isdecimal():
                self._send_early(400, {"status": "invalid_content_length"})
                return
            # #1385: leading zeros are legal decimal padding — judge the
            # significant digits, not the raw header width (a small value
            # padded past 10 chars was 413'd). The digit bound still
            # guards int()'s 4300-digit limit.
            significant = raw_length.lstrip("0") or "0"
            if len(significant) > 10 or int(significant) > 65536:
                self._send_early(413, {"status": "body_too_large"})
                return
            length = int(significant)
            body = self._read_body(length)
            # Stalled sender (#453), body-deadline expiry (#1933), and
            # half-closed framing (#348) all answer the same structured
            # 400 instead of dropping the connection silently or
            # parsing a short body and rewriting .env behind a 200.
            if body is None or len(body) != length:
                self._send(400, {"status": "truncated_body"})
                return
            try:
                payload = json.loads(body)
            except (UnicodeDecodeError, ValueError, RecursionError):
                # #272: ValueError covers JSONDecodeError and the
                # >4300-digit int limit; RecursionError covers deep
                # nesting — both must answer 400, not drop the socket.
                self._send(400, {"status": "invalid_json"})
                return
            if not isinstance(payload, dict):
                # A valid-JSON non-object body (e.g. a deep array the C
                # decoder accepted under a raised recursion limit) is
                # malformed input for this route, not an unknown model
                # (#1289).
                self._send(400, {"status": "invalid_json"})
                return
            model = payload.get("model")
            if not _is_savable_model_token(model):
                # #1646: unsavable tokens (whitespace/quotes/control/
                # surrogates) are not write failures; reject them before
                # membership so they never surface as 500 env_write_failed.
                self._send(400, {"status": "invalid_model"})
                return
            if settings is None:
                self._send(503, {"status": "settings_unavailable"})
                return
            known_models = {
                m
                for route in settings.routes
                for m in route.models
                if _is_savable_model_token(m)
            }
            if model not in known_models:
                self._send(400, {"status": "unknown_model"})
                return
            try:
                _set_env_model(env_path, model)
            except UnicodeDecodeError:
                # A non-UTF-8 .env is tolerated by load_dotenv (it
                # starts without it) but cannot be rewritten safely;
                # name the cause instead of the generic write failure
                # (#2052).
                logger.exception("backup model env file is not valid UTF-8")
                self._send(422, {"status": "env_not_utf8"})
                return
            except (OSError, ValueError):
                logger.exception("backup model env write failed")
                self._send(500, {"status": "env_write_failed"})
                return
            self._send(200, {"status": "ok", "model": model, "restart_required": True})

        def _reject_ambiguous_framing(self) -> bool:
            """RFC 7230 §3.3.3: Transfer-Encoding + Content-Length -> 400+close.

            #1510: an intermediary honoring TE and this origin honoring CL
            disagree on the body boundary (request-smuggling desync).
            """
            # #734: duplicate Content-Length headers are equally
            # ambiguous (first-wins lets two recipients disagree on the
            # body boundary, even when the values currently agree).
            # Transfer-Encoding on its own is refused later, with 411.
            content_lengths = self.headers.get_all("Content-Length") or []
            if (
                (self.headers.get("Transfer-Encoding") is not None and content_lengths)
                or len(content_lengths) > 1
                or any("," in v for v in content_lengths)
            ):
                self.close_connection = True
                self._send(400, {"status": "ambiguous_framing"})
                return True
            return False

        def do_POST(self) -> None:
            # #1512: parse the target like GET so an absolute-form
            # ("POST http://host/path", RFC 7230 §5.3.1) request routes to
            # the same handler; #277: the parsed path also drops any query
            # string proxies may append. A malformed absolute (bad IPv6
            # literal) parses to None and falls through to the 404 below.
            parsed = self._parsed_target()
            path = parsed.path if parsed is not None else None
            if path == "/api/backup-model":
                if self._reject_ambiguous_framing():
                    return
                self._handle_backup_model()
                return
            if path != WEBHOOK_PATH:
                self._send_early(404, {"status": "not_found"})
                return
            if self._reject_ambiguous_framing():
                return
            # Checked before Content-Length: a request whose headers disagree is
            # malformed whatever its body length says.
            singleton_names = (
                "X-GitHub-Event",
                "X-GitHub-Delivery",
                "X-Hub-Signature-256",
                "X-Gitlab-Token",
                "X-Gitlab-Event-UUID",
                "X-Gitlab-Event",
            )
            headers: dict[str, str] = {}
            for name in singleton_names:
                # #1411: duplicate singleton security/event headers are a
                # parser differential; reject the request outright (400)
                # instead of silently taking the first occurrence.
                values = self.headers.get_all(name) or []
                if len(values) > 1:
                    self._send_early(400, {"status": "duplicate_header"})
                    return
                headers[name] = values[0] if values else ""
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                self._send_early(411, {"status": "content_length_required"})
                return
            # #734: strip legal trailing OWS before validation.
            raw_length = raw_length.strip(" \t")
            if not raw_length.isdecimal():
                self._send_early(400, {"status": "invalid_content_length"})
                return
            # #1385: same leading-zero handling as the backup-model route.
            significant = raw_length.lstrip("0") or "0"
            if len(significant) > 10:
                self._send_early(413, {"status": "body_too_large"})
                return
            length = int(significant)
            if length > MAX_BODY_BYTES:
                self._send_early(413, {"status": "body_too_large"})
                return
            body = self._read_body(length)
            # Stalled sender (#453), body-deadline expiry (#1933), and
            # half-closed truncation all answer the same structured 400,
            # not a silent empty close.
            if body is None or len(body) != length:
                self._send(400, {"status": "truncated_body"})
                return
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
                # #2252: the delivery id is an UNVERIFIED request header
                # at this point — sanitize it like every other logged
                # HTTP input so ANSI/NUL/C1 bytes cannot reach the log.
                logger.exception(
                    "webhook %s handler raised",
                    _sanitize_log_text(delivery),
                )
                status, value = 500, {"status": "handler_error"}
            self._send(status, value)

        def send_error(self, code, message=None, explain=None):
            """stdlib send_error override: its default HTML error pages
            were the one response path without nosniff/frame-denial
            headers (#387/#535). Mirrors stdlib's logging + body shape
            with those headers added and escaped error text."""
            import html as _html

            try:
                short, long = self.responses[code]
            except KeyError:
                short, long = "???", "???"
            if message is None:
                message = short
            if explain is None:
                explain = long
            self.log_error("code %d, message %s", code, message)
            content = (
                "<!DOCTYPE HTML>\n"
                "<html lang=en>\n"
                f"<head><meta charset=utf-8><title>Error response</title></head>\n"
                f"<body><h1>Error response</h1>\n"
                f"<p>Error code: {code}</p>\n"
                f"<p>Message: {_html.escape(str(message))}.</p>\n"
                f"<p>Error code explanation: {code} - "
                f"{_html.escape(str(explain))}.</p></body>\n"
                "</html>\n"
            ).encode("utf-8")
            self.send_response(code, message)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD" and code >= 200 and code not in (204, 205, 304):
                self.wfile.write(content)
            self.close_connection = True

        def log_request(self, code="-", size="-") -> None:
            # #753: keep the request line; the old log_message kept only
            # args[1] (the status), making every entry identical.
            # Request bodies, signatures, and credentials are never logged.
            # #752: 4xx/5xx (401 auth failures, 404 path probes) log at
            # WARNING so they separate from routine intake by level.
            logger.log(
                _access_log_level(code),
                "webhook %s %s",
                _sanitize_log_text(getattr(self, "requestline", "-")),
                code,
            )

        def log_error(self, format, *args) -> None:
            # send_error routes here with (code, message) args; log the
            # formatted message with its real status instead of letting
            # reason text land in a status slot (#753). This is always an
            # error path, so log at WARNING (#752).
            try:
                text = format % args
            except Exception:
                text = format
            logger.warning(
                "webhook %s %s",
                _sanitize_log_text(getattr(self, "requestline", "-")),
                _sanitize_log_text(text),
            )

        def log_message(self, format, *args) -> None:
            # Fallback sink for any other stdlib caller: never guess a
            # status out of positional args (#753).
            try:
                text = format % args
            except Exception:
                text = format
            logger.info(
                "webhook %s %s",
                _sanitize_log_text(getattr(self, "requestline", "-")),
                _sanitize_log_text(text),
            )

    server_cls, bind_address = _resolve_bind_address(host, port)
    return server_cls(bind_address, Handler)


def main(argv=None) -> int:
    # #1504: the entrypoint spawns us as an async shell child, so
    # SIGINT/SIGQUIT inherit SIG_IGN; restore default handling first.
    restore_child_signal_dispositions()
    # --help prints usage (exit 0); any other flag is a usage error
    # (exit 2) — configuration is via environment/.env only (#1857).
    parser = argparse.ArgumentParser(
        description=__doc__ + " Configuration is via environment/.env only."
    )
    parser.parse_args([] if argv is None else argv)
    load_dotenv()
    configure_logging(log_to=log_file("server"))
    # #788: reclaim temp files left by a crash mid-.env rewrite.
    _sweep_env_tmp_orphans()
    secret = (os.environ.get("GITHUB_WEBHOOK_SECRET") or "").strip()
    if not secret:
        raise SystemExit("GITHUB_WEBHOOK_SECRET is required")
    # #417: present-but-empty must fall back to the documented loopback
    # default, not bind 0.0.0.0 (compose ${VAR:-} / blanked .env lines).
    host = (os.environ.get("GITHUB_WEBHOOK_HOST") or "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = _env_port()
    except ValueError as exc:
        # #1310: keep _env_port's accurate out-of-range message instead
        # of overwriting every ValueError with the integer text.
        if "must be in 1..65535" in str(exc):
            raise SystemExit(str(exc)) from exc
        raise SystemExit("GITHUB_WEBHOOK_PORT must be an integer") from exc
    platform = os.environ.get("PASCAL_PLATFORM", "github").lower()
    if platform not in ("github", "gitlab"):
        raise SystemExit("PASCAL_PLATFORM must be 'github' or 'gitlab'")
    try:
        store = DeliveryStore(
            os.environ.get("REVIEW_DELIVERY_DB", "data/delivery.sqlite3")
        )
    except (StoreCorruptionError, ValueError, TypeError, OSError) as exc:
        # #1514/#1515: a corrupt or unopenable ledger is a clean one-line exit
        # at startup, not a raw sqlite3 traceback later.
        raise SystemExit(str(exc)) from exc
    # Dashboard model display (#76) is best-effort: a keyless/misconfigured
    # environment must not stop webhook intake.
    try:
        dashboard_settings = Settings.from_env(default_prompt_version=PROMPT_VERSION)
    except Exception:  # noqa: BLE001 — dashboard degrades to no route info
        logger.warning("dashboard settings unavailable; routes will be empty")
        dashboard_settings = None
    try:
        server = create_server(
            store=store,
            secret=secret,
            host=host,
            port=port,
            settings=dashboard_settings,
            platform=platform,
        )
    except OSError as exc:
        # Occupied port / unresolvable host (#1622): clean one-line
        # exit naming the bind target, not a raw socket traceback.
        raise SystemExit(f"cannot bind webhook server at {host}:{port}: {exc}") from exc
    logger.info("webhook server listening at http://%s:%s%s", host, port, WEBHOOK_PATH)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # #1665: daemon handlers are excluded from stdlib block_on_close,
        # so bounded-join them before close to let in-flight requests
        # finish instead of being killed mid-write at interpreter exit.
        server.drain_handlers(_HANDLER_DRAIN_TIMEOUT_S)
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
