import base64
import json
from pathlib import Path
import pytest
from datetime import datetime, timezone
from urllib.parse import unquote, parse_qs, urlsplit

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from delivery import github
from delivery.github import GitHubApp


class _Response:
    def __init__(self, body, headers=None):
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.headers = headers or {}
        self._offset = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size=-1):
        # http.client.HTTPResponse.read(n) semantics: up to n bytes,
        # short reads allowed. The bounded reader (#144) chunks by
        # 64KiB, so honor size or tests would hang on b'' loops.
        if size is None or size < 0:
            out, self.body = self.body[self._offset :], b""
            return out
        out = self.body[self._offset : self._offset + size]
        self._offset += len(out)
        return out


def _key_file(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    path = tmp_path / "app.pem"
    path.write_bytes(pem)
    return path, key.public_key()


def _raise_no_diff(*args, **kwargs):
    """Diff-media-type fetch unavailable (#1840 tests that exercise
    the fail-closed marking must stub this: a real fetch would be
    network I/O, and failure keeps patch_omitted — the behavior
    those tests assert)."""
    raise RuntimeError("diff fetch unavailable")


def test_app_jwt_uses_rs256_and_github_claim_window(tmp_path, monkeypatch):
    path, public_key = _key_file(tmp_path)
    now = 1_800_000_000
    monkeypatch.setattr(github.time, "time", lambda: now)
    app = GitHubApp(app_id="12345", private_key_path=path)

    token = app._make_jwt()
    claims = jwt.decode(
        token,
        public_key,
        algorithms=["RS256"],
        issuer="12345",
        options={"verify_exp": False, "verify_iat": False},
    )

    assert claims["iat"] == now - 60
    assert claims["exp"] == now + 540


def test_read_bounded_enforces_cap_and_exact_boundary():
    """#144: chunked reader stops at cap+1 in retained bytes."""

    class _Chunky:
        def __init__(self, data, chunk=7):
            self._data, self._chunk, self._off = data, chunk, 0

        def read(self, size=-1):
            if self._off >= len(self._data):
                return b""
            n = self._chunk if size < 0 else min(size, self._chunk)
            out = self._data[self._off : self._off + n]
            self._off += len(out)
            return out

    cap = 100
    assert github._read_bounded(_Chunky(b"x" * cap), cap=cap) == b"x" * cap
    with pytest.raises(ValueError, match="exceeds 100 byte cap"):
        github._read_bounded(_Chunky(b"x" * (cap + 1)), cap=cap)
    # empty body is fine (callers map b'' -> None)
    assert github._read_bounded(_Chunky(b""), cap=cap) == b""


def test_read_bounded_keeps_partial_on_incomplete_chunked_read():
    """Regression #1494: github/gitlab _api_json uses the same reader;
    an IncompleteRead with a decoded .partial must yield those bytes
    (capped) instead of discarding a complete JSON body."""
    import http.client as _hc

    class _PartialReader:
        chunked = True

        def __init__(self, chunks, partial):
            self._chunks = list(chunks)
            self._partial = partial

        def read(self, size=-1):
            if self._chunks:
                return self._chunks.pop(0)
            raise _hc.IncompleteRead(self._partial)

    payload = b'{"ok": true}'
    assert github._read_bounded(_PartialReader([], payload), cap=100) == payload
    assert (
        github._read_bounded(_PartialReader([b'{"o'], b'k":1}'), cap=100) == b'{"ok":1}'
    )
    with pytest.raises(ValueError, match="exceeds 5 byte cap"):
        github._read_bounded(_PartialReader([], b"xxxxxx"), cap=5)


def test_read_bounded_reraise_incomplete_read_on_content_length_truncation():
    """Regression #2674 twin: only chunked responses may recover .partial;
    a Content-Length body cut short must still raise IncompleteRead."""
    import http.client as _hc

    class _CutShort:
        chunked = False

        def read(self, size=-1):
            raise _hc.IncompleteRead(b'{"ok": true}', 1000)

    with pytest.raises(_hc.IncompleteRead):
        github._read_bounded(_CutShort(), cap=1000)

    class _Bare:
        def read(self, size=-1):
            raise _hc.IncompleteRead(b"prefix", 1000)

    with pytest.raises(_hc.IncompleteRead):
        github._read_bounded(_Bare(), cap=1000)


def test_read_bounded_slow_drip_times_out():
    """#547: same total-deadline contract as providers.read_bounded.

    (github.py's own comment names this twin loop an aggravator.)"""
    import threading
    import time as _time

    class _Drip:
        def __init__(self):
            self._stop = threading.Event()
            self._n = 0

        def read(self, size=-1):
            if self._stop.wait(0.05):
                return b""
            self._n += 1
            # Self-terminate after 40 bytes so a broken deadline
            # fails DID NOT RAISE instead of hanging the suite (#547 review).
            return b"" if self._n > 40 else b"x"

    drip = _Drip()
    started = _time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            github._read_bounded(drip, timeout_s=0.2)
    finally:
        drip._stop.set()
    assert _time.monotonic() - started < 2.0


def test_github_api_closes_http_error_responses_789(tmp_path, monkeypatch):
    """Regression #789: an HTTPError raised by opener.open() is never
    entered as a with-block, so _api_json, _api_text and the token fetch
    must close its response body before propagating while keeping code
    and headers available to callers."""
    import email.message
    import io
    import urllib.error

    path, _ = _key_file(tmp_path)
    headers = email.message.Message()
    headers["X-Probe"] = "1"

    def make_app():
        fp = io.BytesIO(b'{"message":"Not Found"}')

        class Opener:
            def open(self, request, timeout):
                raise urllib.error.HTTPError(
                    request.full_url, 404, "Not Found", headers, fp
                )

        app = GitHubApp(app_id="12345", private_key_path=path)
        app._opener = Opener()
        return app, fp

    def check(call, *, patch_token=True):
        app, fp = make_app()
        if patch_token:
            monkeypatch.setattr(app, "installation_token", lambda _i: "tok")
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            call(app)
        assert excinfo.value.code == 404
        assert excinfo.value.headers["X-Probe"] == "1"
        assert fp.closed

    check(lambda app: app._api_json("GET", "/repos/o/r/pulls/1", 3))
    check(
        lambda app: app._api_text(
            "GET", "/repos/o/r/pulls/1", 3, accept="application/vnd.github.diff"
        )
    )
    check(lambda app: app.installation_token(3), patch_token=False)


def test_api_json_refuses_oversized_response(tmp_path, monkeypatch):
    """#144: GitHub _api_json must refuse an over-cap body."""
    path, _ = _key_file(tmp_path)
    oversized = b"x" * (github.MAX_RESPONSE_BYTES + 1)

    class FakeOpener:
        def open(self, request, timeout):
            return _Response(oversized)

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    monkeypatch.setattr(app, "installation_token", lambda _installation_id: "tok")
    with pytest.raises(ValueError, match="exceeds"):
        app._api_json("GET", "/repos/o/r/pulls/1", 3)


def test_api_json_decodes_gzipped_response_1495(tmp_path, monkeypatch):
    """Regression #1495: GitHub _api_json must decode Content-Encoding:
    gzip rather than failing json.loads with raw UnicodeDecodeError."""
    import gzip

    path, _ = _key_file(tmp_path)
    payload = json.dumps({"ok": True}).encode()

    class FakeOpener:
        def open(self, request, timeout):
            return _Response(gzip.compress(payload), {"Content-Encoding": "gzip"})

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    monkeypatch.setattr(app, "installation_token", lambda _installation_id: "tok")
    assert app._api_json("GET", "/repos/o/r/pulls/1", 3) == {"ok": True}


def test_adapter_json_recursion_is_value_error_821(tmp_path, monkeypatch):
    """Regression #821: deeply nested JSON made json.loads raise
    RecursionError out of the token mint and _api_json, escaping the
    worker's ValueError terminal/retry split. Both must raise ValueError.

    RecursionError is injected deterministically: whether a 5000-deep
    payload trips the C json scanner depends on the interpreter's C
    recursion budget/stack (it did NOT raise on the CI runner), so the
    adapter contract is pinned by making json.loads raise the error."""
    import json as _json

    path, _ = _key_file(tmp_path)

    class FakeOpener:
        def open(self, request, timeout):
            return _Response(b"{}")

    def bomb(*_args, **_kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    monkeypatch.setattr(_json, "loads", bomb)
    with pytest.raises(ValueError, match="invalid JSON"):
        app._fetch_installation_token(3, now=0.0)

    app2 = GitHubApp(app_id="12345", private_key_path=path)
    app2._opener = FakeOpener()
    monkeypatch.setattr(app2, "installation_token", lambda _installation_id: "tok")
    with pytest.raises(ValueError, match="invalid JSON"):
        app2._api_json("GET", "/repos/o/r/pulls/1", 3)


def test_api_text_sends_headers_and_decodes_strict_utf8(tmp_path, monkeypatch):
    """Regression #1983: the real _api_text twin was never executed —
    every diff test monkeypatched it. Drive it through a fake opener
    and pin the request method/headers, timeout, and UTF-8 decode."""
    path, _ = _key_file(tmp_path)
    seen = {}

    class FakeOpener:
        def open(self, request, timeout):
            seen["request"] = request
            seen["timeout"] = timeout
            return _Response("diff café".encode("utf-8"))

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    monkeypatch.setattr(app, "installation_token", lambda _installation_id: "tok")

    out = app._api_text(
        "GET", "/repos/o/r/pulls/1", 3, accept="application/vnd.github.diff"
    )

    assert out == "diff café"
    request = seen["request"]
    assert request.get_method() == "GET"
    assert request.full_url.endswith("/repos/o/r/pulls/1")
    assert request.get_header("Accept") == "application/vnd.github.diff"
    assert request.get_header("Authorization") == "Bearer tok"
    assert seen["timeout"] == app._timeout_s


def test_api_text_refuses_invalid_utf8_and_diff_keeps_withheld_marking(
    tmp_path, monkeypatch
):
    """Regression #1983: _api_text must decode strictly — decoding with
    errors='replace' would smuggle U+FFFD into a reviewable patch. Direct
    call raises UnicodeDecodeError, and list_pull_files' real diff
    fallback catches it and keeps patch_omitted (fail-closed)."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)

    class FakeOpener:
        def open(self, request, timeout):
            return _Response(b"diff --git a/a.py b/a.py\n\xff\xfe")

    app._opener = FakeOpener()
    monkeypatch.setattr(app, "installation_token", lambda _installation_id: "tok")
    with pytest.raises(UnicodeDecodeError):
        app._api_text(
            "GET", "/repos/o/r/pulls/1", 3, accept="application/vnd.github.diff"
        )

    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: [
            {"filename": "big.py", "additions": 5, "deletions": 0, "patch": None}
        ],
    )
    assert app.list_pull_files("owner/repo", 17, 3) == [
        {"filename": "big.py", "patch": "", "patch_omitted": True}
    ]


def test_api_text_refuses_oversized_response(tmp_path, monkeypatch):
    """Regression #1983: _api_text's bounded read (via _read_bounded)
    must refuse an over-cap body, same as _api_json."""
    path, _ = _key_file(tmp_path)
    oversized = b"x" * (github.MAX_RESPONSE_BYTES + 1)

    class FakeOpener:
        def open(self, request, timeout):
            return _Response(oversized)

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    monkeypatch.setattr(app, "installation_token", lambda _installation_id: "tok")
    with pytest.raises(ValueError, match="exceeds"):
        app._api_text(
            "GET", "/repos/o/r/pulls/1", 3, accept="application/vnd.github.diff"
        )


def test_installation_token_refuses_oversized_response(tmp_path, monkeypatch):
    """#144: the token fetch is bounded like every other read."""
    path, _ = _key_file(tmp_path)
    oversized = b"x" * (github.MAX_RESPONSE_BYTES + 1)

    class FakeOpener:
        def open(self, request, timeout):
            return _Response(oversized)

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    with pytest.raises(ValueError, match="exceeds"):
        app.installation_token(3)


def test_app_id_must_be_positive(tmp_path):
    path, _ = _key_file(tmp_path)
    with pytest.raises(ValueError, match="positive decimal"):
        GitHubApp(app_id="0", private_key_path=path)


def test_github_app_rejects_non_finite_bool_or_non_positive_timeout_252(tmp_path):
    """Regression #252: NaN passed `timeout_s <= 0`, inf meant no timeout,
    and bool is int. All non-finite/bool/non-positive values must raise
    the constructor's named ValueError."""
    path, _ = _key_file(tmp_path)
    for bad in (
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        0,
        -5.0,
        None,
        "10",
    ):
        with pytest.raises(ValueError, match="timeout_s"):
            GitHubApp(app_id="12345", private_key_path=path, timeout_s=bad)


def test_installation_token_is_cached_and_scoped_to_minimum_permissions(
    tmp_path, monkeypatch
):
    path, _ = _key_file(tmp_path)
    clock = {"now": 1_800_000_000}
    monkeypatch.setattr(github.time, "time", lambda: clock["now"])
    requests = []

    class FakeOpener:
        def open(self, request, timeout):
            requests.append(request)
            assert timeout > 0
            body = json.loads(request.data)
            assert body == {
                "permissions": {"contents": "read", "pull_requests": "write"}
            }
            assert request.get_method() == "POST"
            assert request.full_url.endswith("/app/installations/3/access_tokens")
            assert request.get_header("Authorization").startswith("Bearer ")
            return _Response(
                {
                    "token": f"installation-token-{len(requests)}",
                    "expires_at": datetime.fromtimestamp(
                        clock["now"] + 3600, timezone.utc
                    ).isoformat(),
                }
            )

    monkeypatch.setattr(github.urllib.request, "build_opener", lambda *_: FakeOpener())
    app = GitHubApp(app_id="12345", private_key_path=path)

    first = app.installation_token(3)
    second = app.installation_token(3)

    assert first == second == "installation-token-1"
    assert len(requests) == 1

    clock["now"] += 3600
    assert app.installation_token(3) == "installation-token-2"
    assert len(requests) == 2


def test_status_and_issue_use_scoped_tokens_with_422_fallback_198(
    tmp_path, monkeypatch
):
    """Regression #198: the base installation token only grants
    contents:read + pull_requests:write, so commit status POSTs and
    issues GETs need their own scoped tokens; a 422 mint (app lacks the
    requested permission) falls back to the base token instead of
    failing the call."""
    import urllib.error

    path, _ = _key_file(tmp_path)
    clock = {"now": 1_800_000_000}
    monkeypatch.setattr(github.time, "time", lambda: clock["now"])
    mints = []
    api = []

    class FakeOpener:
        def open(self, request, timeout):
            url = request.full_url
            if "/access_tokens" in url:
                perms = json.loads(request.data)["permissions"]
                mints.append(perms)
                token = "tok:" + ",".join(f"{k}={v}" for k, v in sorted(perms.items()))
                return _Response(
                    {
                        "token": token,
                        "expires_at": datetime.fromtimestamp(
                            clock["now"] + 3600, timezone.utc
                        ).isoformat(),
                    }
                )
            api.append((request.get_method(), url, request.get_header("Authorization")))
            if "/issues/42" in url:
                return _Response({"number": 42})
            return _Response({})

    monkeypatch.setattr(github.urllib.request, "build_opener", lambda *_: FakeOpener())
    app = GitHubApp(app_id="12345", private_key_path=path)
    app.create_status("owner/repo", "a" * 40, 3, "pending", "d")
    app.create_status("owner/repo", "a" * 40, 3, "success", "d")
    assert app.get_issue("owner/repo", 42, 3) == {"number": 42}
    app.get_issue("owner/repo", 42, 3)

    base = {"contents": "read", "pull_requests": "write"}
    status_perm = {**base, "statuses": "write"}
    issue_perm = {**base, "issues": "read"}
    assert mints.count(status_perm) == 1
    assert mints.count(issue_perm) == 1
    status_auth = [a for m, u, a in api if "/statuses/" in u]
    assert status_auth
    assert all(
        a == "Bearer tok:contents=read,pull_requests=write,statuses=write"
        for a in status_auth
    )
    issue_auth = [a for m, u, a in api if "/issues/42" in u]
    assert issue_auth
    assert all(
        a == "Bearer tok:contents=read,issues=read,pull_requests=write"
        for a in issue_auth
    )

    # 422 fallback: the app is not granted statuses:write. The scoped
    # mint is rejected, the base token is used, and the fallback is
    # cached (second status POST does not retry the rejected mint).
    mints.clear()
    api.clear()
    rejected = []

    class FallbackOpener:
        def open(self, request, timeout):
            url = request.full_url
            if "/access_tokens" in url:
                perms = json.loads(request.data)["permissions"]
                if "statuses" in perms:
                    rejected.append(perms)
                    raise urllib.error.HTTPError(
                        url, 422, "Unprocessable Entity", None, None
                    )
                mints.append(perms)
                return _Response(
                    {
                        "token": "base-token",
                        "expires_at": datetime.fromtimestamp(
                            clock["now"] + 3600, timezone.utc
                        ).isoformat(),
                    }
                )
            api.append((request.get_method(), url, request.get_header("Authorization")))
            return _Response({})

    monkeypatch.setattr(
        github.urllib.request, "build_opener", lambda *_: FallbackOpener()
    )
    app2 = GitHubApp(app_id="12345", private_key_path=path)
    app2.create_status("owner/repo", "a" * 40, 3, "pending", "d")
    app2.create_status("owner/repo", "a" * 40, 3, "success", "d")
    assert len(rejected) == 1
    assert mints == [{"contents": "read", "pull_requests": "write"}]
    assert api and all(a == "Bearer base-token" for m, u, a in api)


def test_installation_token_fetch_does_not_block_other_installation(
    tmp_path, monkeypatch
):
    """Regression #59: one slow fetch must not stall other installations."""
    import threading

    path, _ = _key_file(tmp_path)
    now = 1_800_000_000
    monkeypatch.setattr(github.time, "time", lambda: now)
    expires = (
        datetime.fromtimestamp(now + 3600, tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )
    slow_started = threading.Event()
    release_slow = threading.Event()

    class FakeOpener:
        def open(self, request, timeout):
            if "/installations/1/" in request.full_url:
                slow_started.set()
                assert release_slow.wait(timeout=10)
                return _Response({"token": "tok-1", "expires_at": expires})
            return _Response({"token": "tok-2", "expires_at": expires})

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    results: dict[int, str] = {}
    slow = threading.Thread(
        target=lambda: results.__setitem__(1, app.installation_token(1))
    )
    slow.start()
    assert slow_started.wait(timeout=5)
    fast = threading.Thread(
        target=lambda: results.__setitem__(2, app.installation_token(2))
    )
    fast.start()
    fast.join(timeout=5)
    try:
        assert not fast.is_alive(), "installation 2 blocked behind installation 1 fetch"
        assert results[2] == "tok-2"
    finally:
        release_slow.set()
        slow.join(timeout=5)
    assert results[1] == "tok-1"


def test_installation_token_concurrent_same_id_fetches_once(tmp_path, monkeypatch):
    import threading

    path, _ = _key_file(tmp_path)
    now = 1_800_000_000
    monkeypatch.setattr(github.time, "time", lambda: now)
    expires = (
        datetime.fromtimestamp(now + 3600, tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )
    started = threading.Event()
    release = threading.Event()
    calls = []

    class FakeOpener:
        def open(self, request, timeout):
            calls.append(request.full_url)
            started.set()
            assert release.wait(timeout=10)
            return _Response({"token": "tok-1", "expires_at": expires})

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    results: list[str] = []
    threads = [
        threading.Thread(target=lambda: results.append(app.installation_token(7)))
        for _ in range(2)
    ]
    threads[0].start()
    assert started.wait(timeout=5)
    threads[1].start()
    release.set()
    for thread in threads:
        thread.join(timeout=5)
    assert results == ["tok-1", "tok-1"]
    assert len(calls) == 1


@pytest.mark.parametrize("clock_name", ["time", "monotonic"])
def test_installation_token_follower_rechecks_with_fresh_now_797(
    tmp_path, monkeypatch, clock_name
):
    """Regression #797: a follower sampled `now` before waiting on the
    per-installation lock and reused it for the inner cache recheck, so a
    leader fetch that advanced the wall clock could hand it a token inside
    the final skew window. The inner recheck must refresh time.time(), and
    time.monotonic() for a wall clock that stepped back meanwhile."""
    import threading

    path, _ = _key_file(tmp_path)
    base = 1_800_000_000
    clock = {"now": base}
    follower_thread = [None]
    follower_calls = [0]

    def fake_time():
        if (
            follower_thread[0] is not None
            and threading.current_thread() is follower_thread[0]
        ):
            follower_calls[0] += 1
            if follower_calls[0] >= 2:
                return base + 20
            return base
        return clock["now"]

    for name in ("time", "monotonic"):
        monkeypatch.setattr(
            github.time, name, fake_time if name == clock_name else lambda: base
        )
    calls = []
    started = threading.Event()
    release = threading.Event()
    follower_queued = threading.Event()

    class FakeOpener:
        def open(self, request, timeout):
            calls.append(1)
            if len(calls) == 1:
                started.set()
                assert release.wait(timeout=10)
                # Token has 75s of true life at base, but by the time
                # the follower rechecks the clock is base+20 (55s < 60s skew).
                expiry = (
                    datetime.fromtimestamp(base + 75, tz=timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z")
                )
                return _Response({"token": "tok-leader", "expires_at": expiry})
            expiry = (
                datetime.fromtimestamp(base + 3600, tz=timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
            return _Response({"token": "tok-fresh", "expires_at": expiry})

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()

    def hook(_iid):
        if (
            follower_thread[0] is not None
            and threading.current_thread() is follower_thread[0]
        ):
            follower_queued.set()

    app._token_wait_hook = hook
    results = {}

    leader = threading.Thread(
        target=lambda: results.__setitem__(1, app.installation_token(7))
    )
    leader.start()
    assert started.wait(timeout=5)

    def follower():
        follower_thread[0] = threading.current_thread()
        results[2] = app.installation_token(7)

    follower_t = threading.Thread(target=follower)
    follower_t.start()
    assert follower_queued.wait(timeout=5)
    release.set()
    leader.join(timeout=5)
    follower_t.join(timeout=5)

    assert results == {1: "tok-leader", 2: "tok-fresh"}, results
    assert len(calls) == 2


def test_installation_token_post_fetch_guard_uses_fresh_now_797(tmp_path, monkeypatch):
    """Regression #797: the cacheability guard ran with the `now` sampled
    before the HTTP fetch, so a slow fetch could cache a token already
    inside the final skew window. Refresh now after the fetch."""
    path, _ = _key_file(tmp_path)
    base = 1_800_000_000
    clock = {"now": base}
    monkeypatch.setattr(github.time, "time", lambda: clock["now"])
    calls = []

    class FakeOpener:
        def open(self, request, timeout):
            calls.append(1)
            expiry = (
                datetime.fromtimestamp(base + 75, tz=timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
            # Slow fetch advances the wall clock 20s; only 55s remain.
            clock["now"] = base + 20
            return _Response({"token": "tok-slow", "expires_at": expiry})

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    assert app.installation_token(7) == "tok-slow"
    assert 7 not in app._tokens
    assert len(calls) == 1


def test_installation_token_registries_stay_bounded(tmp_path, monkeypatch):
    """Regression #111: lock/token registries clear on overflow."""
    path, _ = _key_file(tmp_path)
    now = 1_800_000_000
    monkeypatch.setattr(github.time, "time", lambda: now)
    expires = (
        datetime.fromtimestamp(now + 3600, tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )
    calls = []

    class FakeOpener:
        def open(self, request, timeout):
            calls.append(request.full_url)
            return _Response({"token": "tok", "expires_at": expires})

    import threading

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    cap = github._MAX_TOKEN_LOCKS
    # Prefill both registries at capacity (as if cap distinct
    # installations were seen), then one new installation overflows.
    app._token_locks.update({i: threading.Lock() for i in range(1, cap + 1)})
    app._tokens.update({i: ("stale", float(now + 3600)) for i in range(1, cap + 1)})
    assert app.installation_token(cap + 1) == "tok"
    # #798: overflow evicts only the oldest idle lock (and one old token),
    # never clears the whole registry, so cached tokens for other
    # installations survive instead of refetching.
    assert len(app._token_locks) == cap
    assert len(app._tokens) == cap
    assert 1 not in app._token_locks and 2 in app._token_locks
    assert app._tokens[2][0] == "stale"
    # The new installation is cached.
    assert app.installation_token(cap + 1) == "tok"
    assert len(calls) == 1


def test_installation_token_overflow_keeps_held_locks_and_cached_tokens_798(
    tmp_path, monkeypatch
):
    """Regression #798: overflow used to clear every lock and token, so
    an in-flight fetch lost its lock and a second caller minted
    concurrently, and every other installation's cached token vanished.
    Evict idle locks only; never drop a held lock, and keep unrelated
    cached tokens."""
    import threading

    path, _ = _key_file(tmp_path)
    now = 1_800_000_000
    monkeypatch.setattr(github.time, "time", lambda: now)
    expires = (
        datetime.fromtimestamp(now + 3600, tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )
    slow_started = threading.Event()
    release = threading.Event()
    calls = []

    class FakeOpener:
        def open(self, request, timeout):
            calls.append(request.full_url)
            if "/installations/999/" in request.full_url:
                slow_started.set()
                assert release.wait(timeout=10)
                return _Response({"token": "tok-999", "expires_at": expires})
            return _Response({"token": "tok-other", "expires_at": expires})

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    results = {}

    def fetch(key, install):
        results[key] = app.installation_token(install)

    leader = threading.Thread(target=fetch, args=(1, 999))
    leader.start()
    assert slow_started.wait(timeout=5)
    held = app._token_locks[999]

    cap = github._MAX_TOKEN_LOCKS
    # Fill the registry to the cap with idle locks + cached tokens; 999's
    # held lock is in the registry alongside cap-1 idle ones.
    app._token_locks.update({100000 + i: threading.Lock() for i in range(cap - 1)})
    app._tokens.update(
        {100000 + i: ("stale", float(now + 3600)) for i in range(cap - 1)}
    )
    assert app.installation_token(2000) == "tok-other"  # overflow
    # The held lock was not evicted and unrelated tokens were not cleared.
    assert app._token_locks[999] is held
    assert app._tokens[100001][0] == "stale"

    follower = threading.Thread(target=fetch, args=(2, 999))
    follower.start()
    release.set()
    leader.join(timeout=5)
    follower.join(timeout=5)
    assert results == {1: "tok-999", 2: "tok-999"}
    assert sum("/installations/999/" in url for url in calls) == 1
    assert len(app._token_locks) <= cap


def test_installation_token_late_store_does_not_regress_cache(tmp_path, monkeypatch):
    """Regression #1664: an evicted-generation holder completing late
    must not overwrite a fresher cached token with an earlier-expiring
    one. Store only when absent or expiry is newer."""
    import threading

    path, _ = _key_file(tmp_path)
    now = 1_800_000_000
    monkeypatch.setattr(github.time, "time", lambda: now)
    soon = datetime.fromtimestamp(now + 3600, tz=timezone.utc).isoformat()
    far = datetime.fromtimestamp(now + 7200, tz=timezone.utc).isoformat()
    slow_started = threading.Event()
    release = threading.Event()
    id1_calls = []

    class FakeOpener:
        def open(self, request, timeout):
            if "/installations/1/" in request.full_url:
                id1_calls.append(1)
                if len(id1_calls) == 1:
                    slow_started.set()
                    assert release.wait(timeout=10)
                    return _Response({"token": "OLD-token", "expires_at": soon})
                return _Response({"token": "NEW-token", "expires_at": far})
            return _Response({"token": "tok-other", "expires_at": far})

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    results = {}
    slow = threading.Thread(
        target=lambda: results.__setitem__(1, app.installation_token(1))
    )
    slow.start()
    assert slow_started.wait(timeout=5)
    cap = github._MAX_TOKEN_LOCKS
    app._token_locks.update({100000 + i: threading.Lock() for i in range(cap - 1)})
    # Overflow evicts an idle lock (not install 1's held lock), so evict
    # install 1's lock/token explicitly to exercise the late-store guard.
    assert app.installation_token(2) == "tok-other"
    with app._lock:
        app._token_locks.pop(1, None)
        app._token_lock_refs.pop(1, None)
    assert app.installation_token(1) == "NEW-token"
    assert app._tokens[1][0] == "NEW-token"
    release.set()
    slow.join(timeout=5)
    assert results[1] == "OLD-token"  # the evicted holder still returns its token
    assert app._tokens[1][0] == "NEW-token"  # ...but must not regress the cache


def test_installation_token_rejects_naive_expiry_783(tmp_path, monkeypatch):
    """Regression #783: an expires_at without a timezone must be refused
    with ValueError instead of being interpreted in local time (wrong
    cache expiry on non-UTC hosts). Mutation-verified: deleting the
    tzinfo check accepts the token."""
    path, _ = _key_file(tmp_path)
    monkeypatch.setattr(github.time, "time", lambda: 1_800_000_000)

    class FakeOpener:
        def open(self, request, timeout):
            return _Response(
                {"token": "tok-naive", "expires_at": "2030-01-01T00:00:00"}
            )

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    with pytest.raises(ValueError, match="invalid token expiry"):
        app.installation_token(3)


def test_installation_token_near_expiry_returned_uncached_783(tmp_path, monkeypatch):
    """Regression #783/#1628: a token minted with only seconds of life
    left is returned (GitHub is the expiry authority; #1628 replaced the
    old raise) but never cached — the cacheability guard must keep a
    token inside the skew window out of the cache, or later calls serve
    it past expiry. Mutation-verified: forcing cacheable=True caches it."""
    path, _ = _key_file(tmp_path)
    now = 1_800_000_000
    monkeypatch.setattr(github.time, "time", lambda: now)
    expires = (
        datetime.fromtimestamp(now + 5, tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )
    calls = []

    class FakeOpener:
        def open(self, request, timeout):
            calls.append(request.full_url)
            return _Response({"token": "tok-short", "expires_at": expires})

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    assert app.installation_token(3) == "tok-short"
    assert 3 not in app._tokens
    assert app.installation_token(3) == "tok-short"
    assert len(calls) == 2


def test_installation_token_mint_after_forward_clock_step_returns_uncached(
    tmp_path, monkeypatch
):
    """Regression #1628: after a forward wall-clock step the local `now`
    can be past GitHub's own expires_at for a freshly issued token. That
    must not raise a ValueError that blocks the job; return the token
    uncached (GitHub stays the expiry authority) and only validate a
    malformed expiry."""
    path, _ = _key_file(tmp_path)
    github_now = 1_800_000_000
    local_now = github_now + 3700  # local clock stepped ~1h ahead
    monkeypatch.setattr(github.time, "time", lambda: local_now)
    expires = (
        datetime.fromtimestamp(github_now + 3600, tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )
    calls = []

    class FakeOpener:
        def open(self, request, timeout):
            calls.append(request.full_url)
            return _Response({"token": "tok123", "expires_at": expires})

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    assert app.installation_token(7) == "tok123"
    # Returned uncached: a second call re-mints rather than serving a
    # locally-expired cache entry.
    assert 7 not in app._tokens
    assert app.installation_token(7) == "tok123"
    assert len(calls) == 2

    # Malformed expiry still raises.
    class BadOpener:
        def open(self, request, timeout):
            return _Response({"token": "tok", "expires_at": "not-a-date"})

    app._opener = BadOpener()
    with pytest.raises(ValueError, match="invalid token expiry"):
        app.installation_token(8)


def test_installation_token_failure_is_shared_by_queued_followers(
    tmp_path, monkeypatch
):
    """Regression #1663: concurrent followers queued behind a failed
    leader re-raise the failure instead of each serially re-minting;
    a fresh call after the failure retries. Followers synchronize on
    the _token_wait_hook, which fires AFTER each follower's generation
    snapshot and just before it blocks on the per-installation lock —
    deterministic, no sleep/barrier guessing (PR #1711 review)."""
    import threading

    path, _ = _key_file(tmp_path)
    calls = []
    started = threading.Event()
    release = threading.Event()
    queued = threading.Barrier(6)  # 5 followers + this thread

    class FakeOpener:
        def open(self, request, timeout):
            calls.append(1)
            started.set()
            assert release.wait(timeout=10)
            raise OSError("github down")

    app = GitHubApp(app_id="12345", private_key_path=path)
    _leader = []

    def _hook(_iid):
        # Leader passes straight through; followers rendezvous here.
        if threading.current_thread() is not _leader[0]:
            queued.wait(timeout=10)

    app._token_wait_hook = _hook
    app._opener = FakeOpener()
    errors = []

    def call():
        try:
            app.installation_token(7)
        except BaseException as exc:  # noqa: BLE001 - record every outcome
            errors.append(exc)

    leader = threading.Thread(target=call)
    _leader.append(leader)
    leader.start()
    assert started.wait(timeout=5)
    followers = [threading.Thread(target=call) for _ in range(5)]
    for t in followers:
        t.start()
    queued.wait(timeout=10)  # all followers snapshotted + about to block
    release.set()
    leader.join(timeout=5)
    for t in followers:
        t.join(timeout=5)
    assert len(errors) == 6
    assert all(isinstance(e, OSError) for e in errors), errors
    # Per-follower instances: no two followers share one exception object.
    assert len({id(e) for e in errors}) == 6, errors
    assert len(calls) == 1, calls
    app._token_wait_hook = None
    # A fresh call after the shared failure retries the fetch.
    now = 1_800_000_000
    monkeypatch.setattr(github.time, "time", lambda: now)
    expires = datetime.fromtimestamp(now + 3600, tz=timezone.utc).isoformat()

    class GoodOpener:
        def open(self, request, timeout):
            calls.append(1)
            return _Response({"token": "tok-retry", "expires_at": expires})

    app._opener = GoodOpener()
    assert app.installation_token(7) == "tok-retry"
    assert len(calls) == 2


def test_app_api_paginates_files_and_posts_one_review(tmp_path, monkeypatch):
    path, _ = _key_file(tmp_path)
    files = [
        {"filename": f"src/file-{i}.py", "patch": "@@ -1 +1 @@\n-x\n+y"}
        for i in range(100)
    ]
    requests = []

    class FakeOpener:
        def open(self, request, timeout):
            requests.append(request)
            assert request.get_header("Authorization") == "Bearer installation-token"
            if request.get_method() == "GET":
                if "/files?" not in request.full_url:
                    return _Response(
                        {
                            "number": 17,
                            "title": "T",
                            "body": "B",
                            "head": {"sha": "a" * 40},
                        }
                    )
                page = int(parse_qs(urlsplit(request.full_url).query)["page"][0])
                return _Response(
                    files
                    if page == 1
                    else [
                        {
                            "filename": "src/last.py",
                            "patch": "@@ -1 +1 @@\n-a\n+b",
                        }
                    ]
                )
            return _Response({"id": 42, "state": "COMMENTED"})

    monkeypatch.setattr(github.urllib.request, "build_opener", lambda *_: FakeOpener())
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(
        app, "installation_token", lambda _installation_id: "installation-token"
    )

    pull = app.get_pull_request("owner/repo", 17, 3)
    result = app.list_pull_files("owner/repo", 17, 3)
    review_id = app.create_review(
        "owner/repo",
        17,
        3,
        commit_id="a" * 40,
        body="<!-- pascal:stable-id -->",
        comments=[
            {"path": "src/file-1.py", "line": 1, "side": "RIGHT", "body": "finding"}
        ],
    )

    assert pull["head"]["sha"] == "a" * 40
    assert len(result) == 101
    assert review_id == 42
    assert [request.get_method() for request in requests] == [
        "GET",
        "GET",
        "GET",
        "POST",
    ]
    assert requests[-1].full_url.endswith("/repos/owner/repo/pulls/17/reviews")
    payload = json.loads(requests[-1].data)
    assert payload["commit_id"] == "a" * 40
    assert payload["event"] == "COMMENT"
    assert payload["comments"][0]["side"] == "RIGHT"


def test_list_pull_files_projects_platform_contract(tmp_path, monkeypatch):
    """Regression #1685: list_pull_files must emit exactly
    {"filename", "patch"} like compare_pull_files and GitLab, not
    raw GitHub records; non-str filename/patch normalize to ""."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    record = {
        "filename": "a.py",
        "patch": "@@ -1 +1 @@\n-a\n+b",
        "additions": 1,
        "deletions": 1,
        "changes": 2,
        "status": "modified",
        "sha": "x",
        "blob_url": "u",
        "raw_url": "u",
        "contents_url": "u",
        "previous_filename": "b.py",
    }
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: [dict(record)])
    out = app.list_pull_files("owner/repo", 17, 3)
    assert out == [{"filename": "a.py", "patch": record["patch"]}]
    # Malformed filename/patch normalize instead of passing through.
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: [
            {"filename": 42, "patch": None, "additions": 0, "deletions": 0}
        ],
    )
    assert app.list_pull_files("owner/repo", 17, 3) == [{"filename": "", "patch": ""}]
    # compare twin shares the projection (control).
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: {"files": [dict(record)]})
    assert app.compare_pull_files("owner/repo", 17, 3, "a" * 40, "b" * 40) == [
        {"filename": "a.py", "patch": record["patch"]}
    ]


def test_list_pull_files_marks_omitted_patch_with_changes(tmp_path, monkeypatch):
    """Regression #968/#1218: missing/None/empty patch with
    additions+deletions>0 must not pass through raw into a false-clean
    review — but raising burned every attempt as transient, so the
    row is marked patch_omitted for the worker to block on at once;
    patchless zero-count entries (binary) normalize to ""."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "_api_text", _raise_no_diff)
    payload = [
        {
            "filename": "img.png",
            "status": "added",
            "additions": 0,
            "deletions": 0,
            "changes": 0,
        },
        {
            "filename": "big.py",
            "status": "modified",
            "additions": 50,
            "deletions": 2,
            "changes": 52,
            "patch": None,
        },
    ]
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: list(payload))
    out = app.list_pull_files("owner/repo", 17, 3)
    assert out[0] == {"filename": "img.png", "patch": ""}
    assert out[1] == {"filename": "big.py", "patch": "", "patch_omitted": True}
    # Empty/whitespace patch on a counted change is the same withheld
    # diff (#1382), not a reviewable empty patch.
    for empty in ("", "  \n"):
        monkeypatch.setattr(
            app,
            "_api_json",
            lambda *a, _e=empty, **k: [
                {"filename": "big.py", "additions": 3, "deletions": 0, "patch": _e},
            ],
        )
        assert app.list_pull_files("owner/repo", 17, 3) == [
            {"filename": "big.py", "patch": "", "patch_omitted": True},
        ]
    # String patches pass through untouched and unmarked.
    good = [
        {
            "filename": "a.py",
            "additions": 1,
            "deletions": 0,
            "patch": "@@ -1 +1 @@\n-a\n+b",
        }
    ]
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: [dict(good[0])])
    assert app.list_pull_files("owner/repo", 17, 3) == [
        {"filename": "a.py", "patch": good[0]["patch"]},
    ]


def test_list_pull_files_exempts_skipped_paths_from_patch_guard(tmp_path, monkeypatch):
    """Regression #186: GitHub withholds the patch for large generated /
    vendored files. A panicking client would fail the whole PR even
    though `skip_paths` excludes those bytes from review entirely —
    the guard must only fail closed for files that WILL be reviewed."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "_api_text", _raise_no_diff)
    payload = [
        # Vendored bundle: counted change, no patch (the real #186 shape).
        {
            "filename": "web/assets/vendor/chart.min.js",
            "additions": 14,
            "deletions": 0,
            "changes": 14,
            "patch": None,
        },
        # A real source change that must still be reviewable.
        {
            "filename": "web/routes/assets.py",
            "additions": 22,
            "deletions": 0,
            "changes": 22,
            "patch": "@@ -1 +1 @@\n-a\n+b",
        },
    ]
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: list(payload))

    # Without the globs the row is marked for the worker (#968 intact).
    without_globs = app.list_pull_files("owner/repo", 17, 3)
    assert without_globs[0].get("patch_omitted") is True

    # With the file skipped the fetch succeeds; worker filters it later.
    out = app.list_pull_files("owner/repo", 17, 3, skip_globs=("web/assets/vendor/**",))
    assert [f["filename"] for f in out] == [
        "web/assets/vendor/chart.min.js",
        "web/routes/assets.py",
    ]
    # The skipped file is NOT marked: it never reaches the worker check.
    assert out[0] == {"filename": "web/assets/vendor/chart.min.js", "patch": ""}

    # The exemption is scoped to matching paths: a non-skipped patchless
    # text change still gets marked.
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: [
            {
                "filename": "src/big.py",
                "additions": 50,
                "deletions": 2,
                "changes": 52,
                "patch": None,
            },
        ],
    )
    still_marked = app.list_pull_files(
        "owner/repo", 17, 3, skip_globs=("web/assets/vendor/**",)
    )
    assert still_marked == [
        {"filename": "src/big.py", "patch": "", "patch_omitted": True}
    ]


def test_list_pull_files_fills_withheld_patch_from_diff_endpoint(tmp_path, monkeypatch):
    """#1840: a counted file whose patch the files API withheld is
    filled from the diff media type (one bounded fetch, split per
    file), so one oversized file no longer blocks the whole PR.
    Deletions key on the '---' path ('+++' is /dev/null); renames
    key on the new '+++' path."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    payload = [
        {"filename": "big.py", "additions": 50, "deletions": 2, "patch": None},
        {"filename": "gone.py", "additions": 0, "deletions": 9, "patch": None},
        {"filename": "new.py", "additions": 3, "deletions": 0, "patch": None},
        {
            "filename": "a.py",
            "additions": 1,
            "deletions": 0,
            "patch": "@@ -1 +1 @@\n-a\n+b",
        },
    ]
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: list(payload))
    diff = (
        "diff --git a/big.py b/big.py\n"
        "index 111..222 100644\n"
        "--- a/big.py\n"
        "+++ b/big.py\n"
        "@@ -1,2 +1,3 @@\n"
        " ctx\n"
        "-old\n"
        "--- not a header (removed line)\n"
        "+new\n"
        "diff --git a/gone.py b/gone.py\n"
        "deleted file mode 100644\n"
        "--- a/gone.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-x\n"
        "-y\n"
        "diff --git a/old.py b/new.py\n"
        "rename from old.py\n"
        "rename to new.py\n"
        "--- a/old.py\n"
        "+++ b/new.py\n"
        "@@ -1 +1,2 @@\n"
        " ctx\n"
        "+added\n"
    )
    seen = {}

    def fake_diff(method, api_path, installation_id, accept=None):
        seen.update(method=method, path=api_path, accept=accept)
        return diff

    monkeypatch.setattr(app, "_api_text", fake_diff)
    out = app.list_pull_files("owner/repo", 17, 3)
    assert seen == {
        "method": "GET",
        "path": "/repos/owner/repo/pulls/17",
        "accept": "application/vnd.github.diff",
    }
    assert out[0] == {
        "filename": "big.py",
        "patch": "@@ -1,2 +1,3 @@\n ctx\n-old\n--- not a header (removed line)\n+new",
    }
    assert out[1] == {"filename": "gone.py", "patch": "@@ -1,2 +0,0 @@\n-x\n-y"}
    assert out[2] == {"filename": "new.py", "patch": "@@ -1 +1,2 @@\n ctx\n+added"}
    assert out[3] == {"filename": "a.py", "patch": "@@ -1 +1 @@\n-a\n+b"}


def test_list_pull_files_keeps_marking_when_diff_fetch_fails_or_misses(
    tmp_path, monkeypatch
):
    """#1840 fail-closed: diff fetch raising, or returning a diff
    without the withheld file's hunks, keeps patch_omitted so the
    worker still blocks instead of reviewing a silently
    incomplete diff. No omitted rows -> no diff fetch at all."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: [
            {"filename": "big.py", "additions": 5, "deletions": 0, "patch": None}
        ],
    )
    monkeypatch.setattr(app, "_api_text", _raise_no_diff)
    assert app.list_pull_files("owner/repo", 17, 3) == [
        {"filename": "big.py", "patch": "", "patch_omitted": True}
    ]
    monkeypatch.setattr(
        app,
        "_api_text",
        lambda *a, **k: (
            "diff --git a/other.py b/other.py\n--- a/other.py\n+++ b/other.py\n@@ -1 +1 @@\n-a\n+b\n"
        ),
    )
    assert app.list_pull_files("owner/repo", 17, 3) == [
        {"filename": "big.py", "patch": "", "patch_omitted": True}
    ]
    calls = []
    monkeypatch.setattr(app, "_api_text", lambda *a, **k: calls.append(a) or "")
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: [
            {
                "filename": "a.py",
                "additions": 1,
                "deletions": 0,
                "patch": "@@ -1 +1 @@\n-a\n+b",
            }
        ],
    )
    assert app.list_pull_files("owner/repo", 17, 3) == [
        {"filename": "a.py", "patch": "@@ -1 +1 @@\n-a\n+b"}
    ]
    assert calls == []


def test_get_file_contents_decodes_base64_at_pinned_ref(tmp_path, monkeypatch):
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    sha = "a" * 40
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append(api_path)
        assert method == "GET"
        return {
            "type": "file",
            "encoding": "base64",
            "content": base64.b64encode(b"def f():\n    pass\n").decode(),
            "size": 19,
        }

    monkeypatch.setattr(app, "_api_json", fake_api)

    assert app.get_file_contents("owner/repo", "src/a.py", sha, 3) == (
        "def f():\n    pass\n"
    )

    assert unquote(calls[0]).endswith(f"/repos/owner/repo/contents/src/a.py?ref={sha}")


def test_get_file_contents_skips_unusable_content(tmp_path, monkeypatch):
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    responses = iter(
        [
            {
                "type": "file",
                "encoding": "base64",
                "content": base64.b64encode(b"a\x00b").decode(),
                "size": 3,
            },
            {
                "type": "dir",
                "encoding": "base64",
                "content": base64.b64encode(b"x").decode(),
                "size": 1,
            },
            {
                "type": "file",
                "encoding": "base64",
                "content": base64.b64encode(b"x").decode(),
                "size": 100000,
            },
            {"type": "file", "encoding": "text", "content": "abc", "size": 3},
        ]
    )

    def fake_api(method, api_path, installation_id, payload=None):
        return next(responses)

    monkeypatch.setattr(app, "_api_json", fake_api)

    assert app.get_file_contents("o/r", "a.py", "a" * 40, 3) is None  # binary
    assert app.get_file_contents("o/r", "b.py", "a" * 40, 3) is None  # not a file
    assert app.get_file_contents("o/r", "c.py", "a" * 40, 3) is None  # oversized
    assert app.get_file_contents("o/r", "d.py", "a" * 40, 3) is None  # not base64


def test_list_directory_returns_only_plain_file_names(tmp_path, monkeypatch):
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append(api_path)
        return [
            {"type": "file", "name": "a.md"},
            {"type": "dir", "name": "sub"},
            {"type": "file", "name": "evil/../escape.md"},
            {"type": "file", "name": ".."},
            {"type": "file"},
            "not-a-dict",
        ]

    monkeypatch.setattr(app, "_api_json", fake_api)
    assert app.list_directory("o/r", ".pascal/rules", "a" * 40, 3) == ["a.md"]
    assert ".pascal%2Frules" in calls[0] or "/contents/.pascal/rules" in calls[0]

    monkeypatch.setattr(app, "_api_json", lambda *a, **k: {"type": "file"})
    assert app.list_directory("o/r", ".pascal/rules", "a" * 40, 3) == []
    with pytest.raises(ValueError, match="hex SHA"):
        app.list_directory("o/r", ".pascal/rules", "not-a-sha", 3)


def test_github_contents_404_returns_missing_values_742(tmp_path, monkeypatch):
    """Regression #742: GitHub get_file_contents/list_directory must
    return None/[] on 404 like GitLab, not propagate HTTPError."""
    import urllib.error

    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "installation_token", lambda _id: "tok")

    class _ErrorOpener:
        def __init__(self, status):
            self.status = status

        def open(self, request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url, self.status, "error", {}, None
            )

    # Drive the 404 through the real _api_json/opener path, not a stub
    # that raises HTTPError directly, so the production exception
    # translation is exercised end to end.
    app._opener = _ErrorOpener(404)
    assert app.get_file_contents("o/r", "missing.py", "a" * 40, 3) is None
    assert app.list_directory("o/r", "missing-dir", "a" * 40, 3) == []

    app._opener = _ErrorOpener(500)
    with pytest.raises(urllib.error.HTTPError):
        app.get_file_contents("o/r", "a.py", "a" * 40, 3)
    with pytest.raises(urllib.error.HTTPError):
        app.list_directory("o/r", "dir", "a" * 40, 3)


def test_create_status_posts_to_statuses_api_with_truncated_description(
    tmp_path, monkeypatch
):
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append((method, api_path, installation_id, payload))
        return {"id": 1}

    monkeypatch.setattr(app, "_api_json", fake_api)
    app.create_status("owner/repo", "a" * 40, 3, "pending", "x" * 200)
    assert calls == [
        (
            "POST",
            f"/repos/owner/repo/statuses/{'a' * 40}",
            3,
            {"state": "pending", "context": "pascal/review", "description": "x" * 140},
        )
    ]
    with pytest.raises(ValueError, match="hex SHA"):
        app.create_status("o/r", "nope", 3, "success", "d")
    with pytest.raises(ValueError, match="state"):
        app.create_status("o/r", "a" * 40, 3, "green", "d")


def test_create_issue_comment_and_list_review_comments(tmp_path, monkeypatch):
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append((method, api_path, payload))
        if "/issues/" in api_path:
            return {"id": 777}
        return [{"id": 99, "reactions": {"+1": 2}}]

    monkeypatch.setattr(app, "_api_json", fake_api)
    assert app.create_issue_comment("owner/repo", 17, 3, "hello") == 777
    assert calls[0] == (
        "POST",
        "/repos/owner/repo/issues/17/comments",
        {"body": "hello"},
    )
    comments = app.list_review_comments("owner/repo", 17, 3)
    # Missing body normalizes to "" (#805, the #700 list_reviews twin).
    assert comments == [{"id": 99, "reactions": {"+1": 2}, "body": ""}]
    assert calls[1][0] == "GET" and "/pulls/17/comments?" in calls[1][1]
    with pytest.raises(ValueError, match="body"):
        app.create_issue_comment("owner/repo", 17, 3, "  ")


def test_get_issue_fetches_issue_record(tmp_path, monkeypatch):
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append((method, api_path, installation_id))
        return {"number": 42, "title": "Crash"}

    monkeypatch.setattr(app, "_api_json", fake_api)
    assert app.get_issue("owner/repo", 42, 3) == {"number": 42, "title": "Crash"}
    assert calls == [("GET", "/repos/owner/repo/issues/42", 3)]
    with pytest.raises(ValueError, match="positive integer"):
        app.get_issue("owner/repo", 0, 3)


@pytest.mark.parametrize(
    "payload",
    [
        {"message": "Validation Failed"},
        {"total_count": 0},
        {"items": {"path": "a.py"}},
        {"items": None},
    ],
)
def test_search_code_refuses_malformed_payload(tmp_path, monkeypatch, payload):
    """Regression #1684: a dict without a list `items` must raise
    ValueError like every sibling list method, not fail open to []
    (indistinguishable from "no matches")."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: payload)
    with pytest.raises(ValueError, match="invalid code-search record"):
        app.search_code("owner/sibling", "sym", 3)


def test_search_code_skips_hits_without_usable_path(tmp_path, monkeypatch):
    """Regression #1684: a hit whose path is not a non-empty string
    is skipped instead of emitting {"path": ""} into the worker's
    cross-repo context budget."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: {
            "items": [
                {"path": "src/ok.py", "text_matches": [{"fragment": "hit"}]},
                {"path": 7, "text_matches": [{"fragment": "bad"}]},
                {"path": "", "text_matches": [{"fragment": "bad2"}]},
                {"text_matches": [{"fragment": "bad3"}]},
            ]
        },
    )
    assert app.search_code("owner/sibling", "sym", 3) == [
        {"path": "src/ok.py", "snippet": "hit"}
    ]


def test_search_code_caps_hits_to_requested_page(tmp_path, monkeypatch):
    """Regression #1676: per_page=10 requested must be enforced on
    the way in — a 25-item response returns at most 10 hits, and an
    overlong path is capped like the snippet."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: {
            "items": [
                {"path": f"src/{i}.py", "text_matches": [{"fragment": "x"}]}
                for i in range(25)
            ]
        },
    )
    hits = app.search_code("owner/sibling", "sym", 3)
    assert len(hits) == 10
    assert hits[0]["path"] == "src/0.py" and hits[-1]["path"] == "src/9.py"
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: {
            "items": [{"path": "p" * 600, "text_matches": [{"fragment": "x" * 600}]}]
        },
    )
    hits = app.search_code("owner/sibling", "sym", 3)
    assert len(hits[0]["path"]) == 500 and len(hits[0]["snippet"]) == 500


def test_search_code_maps_items_and_fragments(tmp_path, monkeypatch):
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None, **kw):
        calls.append((method, api_path, installation_id, kw.get("accept")))
        return {
            "items": [
                {
                    "path": "src/caller.py",
                    "text_matches": [{"fragment": "helper() called here"}],
                },
                {"path": "src/other.py"},
                "not-a-dict",
            ]
        }

    monkeypatch.setattr(app, "_api_json", fake_api)
    hits = app.search_code("owner/sibling", "helper", 3)
    assert hits == [
        {"path": "src/caller.py", "snippet": "helper() called here"},
        {"path": "src/other.py", "snippet": ""},
    ]
    assert calls[0][0] == "GET"
    assert "helper" in calls[0][1] and "owner%2Fsibling" in calls[0][1]
    assert calls[0][3] == "application/vnd.github.text-match+json"


def test_get_file_contents_validates_path_and_ref(tmp_path):
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    with pytest.raises(ValueError, match="repository-relative"):
        app.get_file_contents("o/r", "../escape", "a" * 40, 3)
    with pytest.raises(ValueError, match="hex SHA"):
        app.get_file_contents("o/r", "a.py", "not-a-sha", 3)


def test_github_app_rejects_invalid_private_key_at_init_307(tmp_path):
    """Regression #307: construction only checked non-empty bytes, so a
    garbage/truncated key or a public-key mix-up constructed fine and
    failed on the first token mint with a PyJWT InvalidKeyError. Parse
    the PEM (and require RSA) at init with a named ValueError."""
    from cryptography.hazmat.primitives.asymmetric import ec

    path = tmp_path / "garbage.pem"
    path.write_bytes(b"not a pem at all")
    with pytest.raises(ValueError, match="not a valid PEM private key"):
        GitHubApp(app_id="12345", private_key_path=path)

    path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        GitHubApp(app_id="12345", private_key_path=path)

    _, public_key = _key_file(tmp_path)
    pub_path = tmp_path / "pub.pem"
    pub_path.write_bytes(
        public_key.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    with pytest.raises(ValueError, match="not a valid PEM private key"):
        GitHubApp(app_id="12345", private_key_path=pub_path)

    ec_key = ec.generate_private_key(ec.SECP256R1())
    ec_path = tmp_path / "ec.pem"
    ec_path.write_bytes(
        ec_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    with pytest.raises(ValueError, match="must be an RSA private key"):
        GitHubApp(app_id="12345", private_key_path=ec_path)

    # A valid RSA key still constructs and mints.
    valid_dir = tmp_path / "valid"
    valid_dir.mkdir()
    rsa_path, _ = _key_file(valid_dir)
    assert GitHubApp(app_id="12345", private_key_path=rsa_path).app_id == "12345"


def test_get_file_contents_rejects_alphabet_free_garbage_base64(tmp_path, monkeypatch):
    """Regression #587: b64decode(validate=False) discards non-alphabet
    bytes, so '####' decoded to a phantom empty file instead of None.
    Strict decoding must reject it, while a genuinely empty file and
    GitHub's newline-wrapped valid base64 still decode."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    wrapped = base64.b64encode(b"wrapped ok\n").decode()
    wrapped = wrapped[:4] + "\n" + wrapped[4:] + "\n"
    responses = iter(
        [
            {"type": "file", "encoding": "base64", "content": "####", "size": 4},
            {"type": "file", "encoding": "base64", "content": "!!!x!!!", "size": 7},
            {"type": "file", "encoding": "base64", "content": "", "size": 0},
            {"type": "file", "encoding": "base64", "content": wrapped, "size": 11},
        ]
    )

    def fake_api(method, api_path, installation_id, payload=None):
        return next(responses)

    monkeypatch.setattr(app, "_api_json", fake_api)

    assert app.get_file_contents("o/r", "a.py", "a" * 40, 3) is None  # garbage
    assert app.get_file_contents("o/r", "b.py", "a" * 40, 3) is None  # garbage+letter
    assert app.get_file_contents("o/r", "c.py", "a" * 40, 3) == ""  # genuinely empty
    assert app.get_file_contents("o/r", "d.py", "a" * 40, 3) == "wrapped ok\n"


def test_api_evicts_cached_token_and_retries_once_on_401_308(tmp_path, monkeypatch):
    """Regression #308: a revoked/time-valid-cached token 401'd every
    call until natural expiry. _api_json/_api_text must evict the
    rejected token and retry exactly once with a freshly minted one."""
    import urllib.error

    path, _ = _key_file(tmp_path)
    now = 1_800_000_000
    monkeypatch.setattr(github.time, "time", lambda: now)
    far = (
        datetime.fromtimestamp(now + 3600, tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )

    for method_name, api_body, expected in (
        ("_api_json", {"ok": True}, {"ok": True}),
        ("_api_text", b"diff-body", "diff-body"),
    ):
        token_calls = []
        api_auth = []

        class FakeOpener:
            def open(self, request, timeout):
                if "/access_tokens" in request.full_url:
                    token_calls.append(1)
                    return _Response(
                        {"token": f"tok-{len(token_calls)}", "expires_at": far}
                    )
                auth = request.get_header("Authorization")
                api_auth.append(auth)
                if auth == "Bearer tok-1":
                    raise urllib.error.HTTPError(
                        request.full_url, 401, "Bad credentials", {}, None
                    )
                return _Response(api_body)

        app = GitHubApp(app_id="12345", private_key_path=path)
        app._opener = FakeOpener()
        call = getattr(app, method_name)
        if method_name == "_api_json":
            got = call("GET", "/repos/o/r", 3)
        else:
            got = call("GET", "/repos/o/r", 3, "application/vnd.github.diff")
        assert got == expected, method_name
        assert len(token_calls) == 2, method_name
        assert api_auth == ["Bearer tok-1", "Bearer tok-2"], method_name
        assert app._tokens[3][0] == "tok-2", method_name
        # Healed: the next call reuses tok-2 without another mint.
        if method_name == "_api_json":
            assert app._api_json("GET", "/repos/o/r", 3) == expected
        else:
            assert (
                app._api_text("GET", "/repos/o/r", 3, "application/vnd.github.diff")
                == expected
            )
        assert len(token_calls) == 2 and api_auth[-1] == "Bearer tok-2"

    # A persistent 401 retries only once (two API attempts, two mints)
    # and propagates the HTTPError instead of looping.
    token_calls = []
    api_calls = []

    class Always401:
        def open(self, request, timeout):
            if "/access_tokens" in request.full_url:
                token_calls.append(1)
                return _Response(
                    {"token": f"tok-{len(token_calls)}", "expires_at": far}
                )
            api_calls.append(request.get_header("Authorization"))
            raise urllib.error.HTTPError(
                request.full_url, 401, "Bad credentials", {}, None
            )

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = Always401()
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        app._api_json("GET", "/repos/o/r", 3)
    assert excinfo.value.code == 401
    assert len(api_calls) == 2
    assert len(token_calls) == 2


def test_create_status_rejects_non_string_description_and_target_url(
    tmp_path, monkeypatch
):
    """Regression #585: str(description) coerced None->'None' and
    target_url was posted verbatim, so malformed payloads reached the
    API (422) and were swallowed downstream. Both must validate
    pre-flight like state/context/SHA already do."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append(payload)
        return {"id": 1}

    monkeypatch.setattr(app, "_api_json", fake_api)
    for bad_description in (None, b"desc", 123):
        with pytest.raises(ValueError, match="description"):
            app.create_status("o/r", "a" * 40, 3, "success", bad_description)
    for bad_url in (123, ["x"]):
        with pytest.raises(ValueError, match="target_url"):
            app.create_status("o/r", "a" * 40, 3, "success", "d", target_url=bad_url)
    assert calls == []  # nothing was posted
    # Valid string forms still post (target_url omitted when None/empty).
    app.create_status("o/r", "a" * 40, 3, "success", "d")
    app.create_status("o/r", "a" * 40, 3, "success", "d", target_url="https://x/y")
    assert calls[0] == {
        "state": "success",
        "context": "pascal/review",
        "description": "d",
    }
    assert calls[1]["target_url"] == "https://x/y"


def test_github_app_expands_tilde_in_private_key_path(tmp_path, monkeypatch):
    """Regression #583: ~/ private-key paths (the README's suggested
    ~/.config/pascal/private-key.pem) raised FileNotFoundError at
    startup because the tilde was never expanded."""
    home = tmp_path / "home"
    home.mkdir()
    # #307: the key is parsed at construction, so use a real RSA PEM.
    _key_file(home)
    monkeypatch.setenv("HOME", str(home))
    app = GitHubApp(app_id="123", private_key_path="~/app.pem")
    assert app._private_key == (home / "app.pem").read_bytes()


def test_github_compare_pull_files_maps_and_validates(tmp_path, monkeypatch):
    """Regression #634: incremental diff is the compare endpoint
    between the two pinned heads; invalid SHAs are rejected."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append(api_path)
        assert method == "GET"
        return {
            "files": [
                {"filename": "src/a.py", "patch": "@@ -1 +1 @@\n-x\n+y"},
                {"filename": "src/z.py", "patch": None},
            ]
        }

    monkeypatch.setattr(app, "_api_json", fake_api)
    files = app.compare_pull_files("owner/repo", 17, 3, "b" * 40, "a" * 40)
    assert files == [
        {"filename": "src/a.py", "patch": "@@ -1 +1 @@\n-x\n+y"},
        {"filename": "src/z.py", "patch": ""},
    ]
    assert calls == ["/repos/owner/repo/compare/" + "b" * 40 + "..." + "a" * 40]
    for bad in ("nope", "", None, 42):
        try:
            app.compare_pull_files("owner/repo", 17, 3, bad, "a" * 40)
            raised = False
        except ValueError:
            raised = True
        assert raised, bad


def test_github_compare_pull_files_refuses_non_forward_compare_745(
    tmp_path, monkeypatch
):
    """Regression #745: a force-push backwards makes compare(prev, head)
    return status=behind and the reverse diff. compare_pull_files must
    refuse non-forward comparisons instead of handing the reverse diff
    to the follow-up summary."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    diff = {"filename": "src/a.py", "patch": "@@ -1 +1 @@\n-x\n+y"}
    non_forward = [
        {"status": "behind", "merge_base_commit": {"sha": "a" * 40}, "files": [diff]},
        {"status": "diverged", "merge_base_commit": {"sha": "c" * 40}, "files": [diff]},
        {"status": "identical", "files": []},
        {"status": "ahead", "merge_base_commit": {"sha": "c" * 40}, "files": [diff]},
    ]
    for payload in non_forward:
        monkeypatch.setattr(app, "_api_json", lambda *a, _p=payload, **k: _p)
        with pytest.raises(ValueError, match="not forward|merge base"):
            app.compare_pull_files("owner/repo", 17, 3, "b" * 40, "a" * 40)
    forward = {
        "status": "ahead",
        "merge_base_commit": {"sha": "b" * 40},
        "files": [diff],
    }
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: forward)
    assert app.compare_pull_files("owner/repo", 17, 3, "b" * 40, "a" * 40) == [
        {"filename": "src/a.py", "patch": "@@ -1 +1 @@\n-x\n+y"}
    ]


def test_list_reviews_normalizes_nonstring_bodies(tmp_path):
    """Regression #700: GitHub list_reviews must normalize body to
    str (else "") like the GitLab adapter — raw pass-through breaks
    the worker's uniform {id, body:str} marker scan."""
    path, _ = _key_file(tmp_path)
    reviews = [
        {"id": 7, "body": 12345},
        {"id": 8, "body": ["<!-- pascal:abc -->"]},
        {"id": 9},
        {"id": 10, "body": "<!-- pascal:abc --> real"},
        {"id": 11, "body": None},
        {"id": 12, "body": {"nested": True}},
    ]

    class FakeOpener:
        def open(self, request, timeout=None):
            return _Response(reviews)

    app = GitHubApp(app_id="1", private_key_path=path)
    app._opener = FakeOpener()
    app.installation_token = lambda _installation_id: "tok"
    out = app.list_reviews("o/r", 7, 1)
    assert out == [
        {"id": 7, "body": ""},
        {"id": 8, "body": ""},
        {"id": 9, "body": ""},
        {"id": 10, "body": "<!-- pascal:abc --> real"},
        {"id": 11, "body": ""},
        {"id": 12, "body": ""},
    ]
    assert all(isinstance(r["body"], str) for r in out)


def test_list_review_comments_normalizes_nonstring_bodies(tmp_path):
    """Regression #805 (GitHub twin): list_review_comments must
    normalize body to str (else "") like list_reviews (#700) and the
    GitLab adapter — raw pass-through of truthy non-strings (a list
    body is unhashable) crashes the worker's reaction-feedback poll
    outside its best-effort guard."""
    path, _ = _key_file(tmp_path)
    comments = [
        {"id": 5, "body": ["x"], "reactions": {"+1": 2}},
        {"id": 6, "body": 12345},
        {"id": 7},
        {"id": 8, "body": "real finding"},
        {"id": 9, "body": None},
        {"id": 10, "body": {"nested": True}},
    ]

    class FakeOpener:
        def open(self, request, timeout=None):
            return _Response(comments)

    app = GitHubApp(app_id="1", private_key_path=path)
    app._opener = FakeOpener()
    app.installation_token = lambda _installation_id: "tok"
    out = app.list_review_comments("o/r", 7, 1)
    assert out == [
        {"id": 5, "body": "", "reactions": {"+1": 2}},
        {"id": 6, "body": ""},
        {"id": 7, "body": ""},
        {"id": 8, "body": "real finding"},
        {"id": 9, "body": ""},
        {"id": 10, "body": ""},
    ]
    assert all(isinstance(c["body"], str) for c in out)


def test_installation_token_refuses_missing_token_in_response(tmp_path, monkeypatch):
    """Regression #955: the mint-response token guard is load-bearing —
    deleting it cached None as a valid token (returns (None,
    (None, expiry))). A token-less/expiry-less mint response must
    raise ValueError and cache nothing."""
    path, _ = _key_file(tmp_path)
    clock = {"now": 1_800_000_000}
    monkeypatch.setattr(github.time, "time", lambda: clock["now"])
    future_expiry = datetime.fromtimestamp(
        clock["now"] + 3600, timezone.utc
    ).isoformat()

    bodies = [
        {"expires_at": future_expiry},  # token missing
        {"token": "", "expires_at": future_expiry},  # token empty
        {"token": 123, "expires_at": future_expiry},  # token non-str
        {"token": "installation-token"},  # expiry missing
        {"token": "installation-token", "expires_at": 123},  # expiry non-str
    ]
    for body in bodies:
        app = GitHubApp(app_id="12345", private_key_path=path)
        app._opener = type(
            "FakeOpener",
            (),
            {
                "open": lambda self, request, timeout, _body=body: _Response(_body),
            },
        )()
        with pytest.raises(ValueError, match="token"):
            app.installation_token(3)
        assert 3 not in app._tokens  # nothing cached


def test_get_file_contents_rejects_non_base64_encoding_with_valid_b64(
    tmp_path, monkeypatch
):
    """Regression #957: the `encoding != "base64"` guard was masked —
    the existing case used invalid-b64 "abc", which returns None via
    decode failure anyway. With VALID base64 content, only the guard
    itself rejects encoding="text"; deleting it returns decoded text."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "installation_token", lambda _installation_id: "tok")

    def fake_api(method, api_path, installation_id, payload=None):
        return {
            "type": "file",
            "encoding": "text",
            "content": base64.b64encode(b"hello").decode(),
            "size": 5,
        }

    monkeypatch.setattr(app, "_api_json", fake_api)
    assert app.get_file_contents("owner/repo", "src/a.py", "a" * 40, 3) is None


def test_create_status_rejects_missing_or_empty_context(tmp_path, monkeypatch):
    """Regression #959: create_status requires a non-empty string
    context — deleting the guard posted {"context": "", ...} to the
    statuses API. Empty/non-string contexts must raise ValueError
    pre-flight and post nothing."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append(payload)
        return {"id": 1}

    monkeypatch.setattr(app, "_api_json", fake_api)
    for bad_context in ("", None, 123):
        with pytest.raises(ValueError, match="context is required"):
            app.create_status("o/r", "a" * 40, 3, "success", "d", context=bad_context)
    assert calls == []  # nothing was posted


def test_repo_path_rejects_non_owner_name_pairs(tmp_path):
    """Regression #956: _repo_path validates owner/name — replacing
    the guard condition with `if False:` requested
    /repos/onlyone/pulls/17 for a bare "onlyone". Malformed repos
    must raise ValueError before any request is built."""
    for bad in (
        "onlyone",
        "a/b/c",
        "/repo",
        "owner/",
        "",
        ".",
        "..",
        "own er/repo",
        "owner/re po",
        None,
        123,
    ):
        with pytest.raises(ValueError, match="owner/name"):
            GitHubApp._repo_path(bad)
    assert GitHubApp._repo_path("owner/repo-1.x_y") == "/repos/owner/repo-1.x_y"


def test_create_review_rejects_events_outside_comment_approve(tmp_path, monkeypatch):
    """Regression #958: create_review only posts COMMENT/APPROVE —
    deleting the allowlist posted REQUEST_CHANGES and returned its
    id. Any other event must raise ValueError pre-flight."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append(payload)
        return {"id": 42}

    monkeypatch.setattr(app, "_api_json", fake_api)
    comment = {"path": "src/a.py", "line": 1, "side": "RIGHT", "body": "finding"}
    for bad_event in ("REQUEST_CHANGES", "DISMISS", "", None):
        with pytest.raises(ValueError, match="COMMENT or APPROVE"):
            app.create_review(
                "owner/repo",
                17,
                3,
                commit_id="a" * 40,
                body="b",
                comments=[comment],
                event=bad_event,
            )
    assert calls == []  # nothing was posted
    # The two allowed events still post.
    app.create_review(
        "owner/repo",
        17,
        3,
        commit_id="a" * 40,
        body="b",
        comments=[comment],
        event="COMMENT",
    )
    app.create_review(
        "owner/repo",
        17,
        3,
        commit_id="a" * 40,
        body="b",
        comments=[],
        event="APPROVE",
    )
    assert [c["event"] for c in calls] == ["COMMENT", "APPROVE"]


def test_create_review_rejects_non_list_comments_container_302(tmp_path, monkeypatch):
    """Regression #302 (GitHub twin): create_review's list guard must
    refuse None/non-list containers with the named ValueError before
    any API call, never AttributeError/TypeError."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append(payload)
        return {"id": 42}

    monkeypatch.setattr(app, "_api_json", fake_api)
    for bad in (
        None,
        123,
        {},
        "abc",
        ({"path": "src/a.py", "line": 1, "side": "RIGHT", "body": "finding"},),
    ):
        with pytest.raises(ValueError, match="comments must be a list"):
            app.create_review(
                "owner/repo",
                17,
                3,
                commit_id="a" * 40,
                body="b",
                comments=bad,
            )
    assert calls == []  # nothing was posted


def test_create_review_rejects_non_dict_inline_comments(tmp_path, monkeypatch):
    """Regression #1332: a non-dict inline comment escaped as a raw
    AttributeError ('int' has no 'get') while every other malformed
    field raises the named ValueError. Non-dict entries — alone or
    after a valid comment — must refuse pre-flight, posting nothing."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append(payload)
        return {"id": 42}

    monkeypatch.setattr(app, "_api_json", fake_api)
    valid = {"path": "src/a.py", "line": 1, "side": "RIGHT", "body": "finding"}
    for bad_comments in ([123], [None], ["x"], [[1]], [valid, 123], [valid, None]):
        with pytest.raises(ValueError, match="inline comment must be an object"):
            app.create_review(
                "owner/repo",
                17,
                3,
                commit_id="a" * 40,
                body="b",
                comments=bad_comments,
            )
    assert calls == []  # nothing was posted
    # A well-formed comment still posts.
    app.create_review(
        "owner/repo",
        17,
        3,
        commit_id="a" * 40,
        body="b",
        comments=[valid],
    )
    assert len(calls) == 1


def test_compare_pull_files_refuses_patchless_counted_files(tmp_path, monkeypatch):
    """Regression #1331 (the #968 twin): compare_pull_files mapped a
    patchless counted text file to \"\" — GitHub omits patches past its
    diff-size limit on real changes, and \"\" makes follow-up scoping
    skip the file (false-clean). Counted patchless entries must
    refuse like list_pull_files; zero-count patchless entries
    (binary/rename/mode-only) still map to \"\"."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "_api_text", _raise_no_diff)
    sha = "a" * 40

    def fake(payload):
        def _fake(method, api_path, installation_id, payload_arg=None):
            assert method == "GET"
            return {"files": payload}

        return _fake

    counted = {"filename": "a.py", "patch": None, "additions": 5, "deletions": 0}
    for bad in (
        counted,
        {k: v for k, v in counted.items() if k != "patch"},
        {**counted, "additions": 0, "deletions": 3},
        {**counted, "patch": ""},
        {**counted, "patch": "  \n"},
        # #1575: present-but-malformed counts (float/str/bool/negative)
        # must fail closed as counted, not be treated as zero.
        {**counted, "additions": 1.0},
        {**counted, "additions": "3"},
        {**counted, "additions": True},
        {**counted, "additions": -1},
        {**counted, "deletions": 2.5},
    ):
        monkeypatch.setattr(app, "_api_json", fake([bad]))
        with pytest.raises(ValueError, match="omitted patch"):
            app.compare_pull_files("owner/repo", 17, 3, "b" * 40, sha)
    # Zero-count patchless entries pass with patch normalized to "".
    monkeypatch.setattr(
        app,
        "_api_json",
        fake(
            [
                {"filename": "b.bin", "patch": None, "additions": 0, "deletions": 0},
                {
                    "filename": "c.py",
                    "patch": "@@ -1 +1 @@\n-x\n+y",
                    "additions": 1,
                    "deletions": 1,
                },
                {"filename": "d.py", "patch": None},
            ]
        ),
    )
    assert app.compare_pull_files("owner/repo", 17, 3, "b" * 40, sha) == [
        {"filename": "b.bin", "patch": ""},
        {"filename": "c.py", "patch": "@@ -1 +1 @@\n-x\n+y"},
        {"filename": "d.py", "patch": ""},
    ]


def test_compare_pull_files_refuses_missing_or_nonstring_filename_1576(
    tmp_path, monkeypatch
):
    """Regression #1576: compare_pull_files sanitized a non-string or
    missing filename to \"\", which downstream dropped from the
    incremental review scope with no signal. Refuse the invalid record."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    sha = "a" * 40
    for record in (
        {"filename": 123, "patch": "@@ -1 +1 @@\n-x\n+y", "additions": 1},
        {"patch": "@@ -1 +1 @@\n-x\n+y", "additions": 1},
        {"filename": "", "patch": "@@ -1 +1 @@\n-x\n+y", "additions": 1},
        {"filename": None, "patch": "@@ -1 +1 @@\n-x\n+y", "additions": 1},
    ):
        monkeypatch.setattr(
            app,
            "_api_json",
            lambda *a, _r=record, **k: {"files": [_r]},
        )
        with pytest.raises(ValueError, match="invalid compare record"):
            app.compare_pull_files("owner/repo", 17, 3, "b" * 40, sha)
    # Control: a valid record still maps.
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: {
            "files": [
                {"filename": "a.py", "patch": "@@ -1 +1 @@\n-x\n+y", "additions": 1}
            ]
        },
    )
    assert app.compare_pull_files("owner/repo", 17, 3, "b" * 40, sha) == [
        {"filename": "a.py", "patch": "@@ -1 +1 @@\n-x\n+y"}
    ]


def test_list_pull_files_malformed_counts_mark_patch_omitted_1575(
    tmp_path, monkeypatch
):
    """Regression #1575: list_pull_files' count helper treated any
    non-int count as 0, so a malformed API entry took the patchless
    path unmarked instead of failing closed."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "_api_text", _raise_no_diff)
    for bad in (1.0, "3", True, -1):
        record = {
            "filename": "a.py",
            "patch": None,
            "additions": bad,
            "deletions": 0,
        }
        monkeypatch.setattr(app, "_api_json", lambda *a, _r=record, **k: [_r])
        assert app.list_pull_files("owner/repo", 17, 3) == [
            {"filename": "a.py", "patch": "", "patch_omitted": True}
        ]
    # Absent counts remain legitimately patchless and pass unmarked.
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: [{"filename": "b.bin", "patch": None}],
    )
    assert app.list_pull_files("owner/repo", 17, 3) == [
        {"filename": "b.bin", "patch": ""}
    ]


def test_compare_pull_files_rejects_truncated_result_725(tmp_path, monkeypatch):
    """Regression #725: GitHub's compare endpoint caps the files array at
    300 with no truncation flag, reporting the true count only in
    total_files. A truncated result must fail loud so _update_scope
    falls back to full-PR scope rather than silently reviewing only the
    first 300 files; a complete result still maps."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    record = {
        "filename": "src/f.py",
        "patch": "@@ -1 +1 @@\n-a\n+b",
        "additions": 1,
        "deletions": 1,
        "changes": 2,
    }
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: {"files": [dict(record)] * 300, "total_files": 450},
    )
    with pytest.raises(ValueError, match="truncated at 300 of 450"):
        app.compare_pull_files("owner/repo", 17, 3, "b" * 40, "a" * 40)

    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: {"files": [dict(record)], "total_files": 1},
    )
    assert app.compare_pull_files("owner/repo", 17, 3, "b" * 40, "a" * 40) == [
        {"filename": "src/f.py", "patch": record["patch"]}
    ]


def test_compare_pull_files_fills_withheld_patch_from_diff_endpoint(
    tmp_path, monkeypatch
):
    """#1874: compare_pull_files mirrors list_pull_files' #1840 fallback —
    a counted patchless compare row is filled from the diff media type."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    prev, head = "b" * 40, "a" * 40
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: {
            "files": [
                {"filename": "big.py", "additions": 5, "deletions": 0, "patch": None},
                {"filename": "b.bin", "additions": 0, "deletions": 0, "patch": None},
            ]
        },
    )
    seen = {}

    def fake_diff(method, api_path, installation_id, accept=None):
        seen.update(method=method, path=api_path, accept=accept)
        return (
            "diff --git a/big.py b/big.py\n"
            "--- a/big.py\n"
            "+++ b/big.py\n"
            "@@ -1 +1,2 @@\n"
            " ctx\n"
            "+new\n"
        )

    monkeypatch.setattr(app, "_api_text", fake_diff)
    assert app.compare_pull_files("owner/repo", 17, 3, prev, head) == [
        {"filename": "big.py", "patch": "@@ -1 +1,2 @@\n ctx\n+new"},
        {"filename": "b.bin", "patch": ""},
    ]
    assert seen == {
        "method": "GET",
        "path": f"/repos/owner/repo/compare/{prev}...{head}",
        "accept": "application/vnd.github.diff",
    }


def test_compare_pull_files_fallback_still_fails_closed(tmp_path, monkeypatch):
    """#1874 fail-closed: a failed diff fetch, or a diff without the
    withheld file's hunks, still raises the #1331 ValueError."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    prev, head = "b" * 40, "a" * 40
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: {
            "files": [
                {"filename": "big.py", "additions": 5, "deletions": 0, "patch": None}
            ]
        },
    )
    monkeypatch.setattr(app, "_api_text", _raise_no_diff)
    with pytest.raises(ValueError, match="omitted patch"):
        app.compare_pull_files("owner/repo", 17, 3, prev, head)
    monkeypatch.setattr(
        app,
        "_api_text",
        lambda *a, **k: (
            "diff --git a/other.py b/other.py\n--- a/other.py\n+++ b/other.py\n"
            "@@ -1 +1 @@\n-a\n+b\n"
        ),
    )
    with pytest.raises(ValueError, match="omitted patch"):
        app.compare_pull_files("owner/repo", 17, 3, prev, head)


def test_stripped_copy_never_raises_on_broken_str():
    """Regression #1715: _stripped_copy promises never to raise, but
    its last-resort branch was RuntimeError(str(exc)) — an exception
    whose __str__ itself raises propagated out, masking the leader's
    real error, skipping the failure record, and reviving the #1663
    herd. The fallback must degrade to the type name / static message."""

    class Evil(Exception):
        def __copy__(self):
            raise RuntimeError("copy boom")

        def __str__(self):
            raise RuntimeError("str boom")

    clone = github._stripped_copy(Evil("x"))
    # The never-raises fallback may return a same-type reconstruction
    # (type.__new__, #1714) or the guarded RuntimeError; either way it
    # must not raise and must be traceback-stripped.
    assert isinstance(clone, (Evil, RuntimeError))
    assert clone.__traceback__ is None
    assert clone.__context__ is None
    assert clone.__cause__ is None


def test_stripped_copy_preserves_http_error_code_and_msg():
    """Regression #1714: copy.copy rejects HTTPError, and the fallback
    used object.__new__(type(exc)) — unsafe for exception types, so it
    always fell through to RuntimeError(str(exc)), stripping the
    .code/.msg every follower needs to classify the token failure
    (retryable 5xx vs fatal 401). Reconstruct via type.__new__ so the
    clone keeps its type and payload attributes."""
    import io
    import urllib.error

    err = urllib.error.HTTPError(
        "https://api.github.com/x",
        401,
        "unauth",
        hdrs={"X-Test": "1"},
        fp=io.BytesIO(b"body"),
    )
    clone = github._stripped_copy(err)
    assert isinstance(clone, urllib.error.HTTPError)
    assert clone.code == 401
    assert clone.msg == "unauth"
    assert clone.hdrs == {"X-Test": "1"}
    assert clone.__traceback__ is None
    assert clone.__context__ is None
    assert clone.__cause__ is None
    assert clone is not err


def test_list_open_pull_requests_paginates_and_maps(tmp_path, monkeypatch):
    """Regression #1772: GitHub adapter lists open PRs (state=open,
    paginated 100/page) for the missed-webhook reconciliation sweep."""
    path, _ = _key_file(tmp_path)
    requests = []

    class FakeOpener:
        def open(self, request, timeout):
            requests.append(request)
            page = int(parse_qs(urlsplit(request.full_url).query)["page"][0])
            assert "state=open" in request.full_url
            if page == 1:
                body = [
                    {
                        "number": i,
                        "state": "open",
                        "draft": False,
                        "head": {"sha": "a" * 40},
                    }
                    for i in range(1, 101)
                ]
            else:
                body = [
                    {
                        "number": 101,
                        "state": "open",
                        "draft": True,
                        "head": {"sha": "b" * 40},
                    }
                ]
            return _Response(body)

    monkeypatch.setattr(github.urllib.request, "build_opener", lambda *_: FakeOpener())
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "installation_token", lambda _id: "tok")
    pulls = app.list_open_pull_requests("owner/repo", 3)
    assert [p["number"] for p in pulls] == list(range(1, 102))
    assert all("/repos/owner/repo/pulls?" in r.full_url for r in requests)


def test_list_open_pull_requests_rejects_malformed(tmp_path, monkeypatch):
    path, _ = _key_file(tmp_path)

    class FakeOpener:
        def open(self, request, timeout):
            return _Response({"not": "a list"})

    monkeypatch.setattr(github.urllib.request, "build_opener", lambda *_: FakeOpener())
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "installation_token", lambda _id: "tok")
    with pytest.raises(ValueError, match="invalid open pull requests"):
        app.list_open_pull_requests("owner/repo", 3)


def test_list_review_comments_outdated_line_falls_back_to_original_line_457(
    tmp_path,
):
    """Regression #457: GitHub returns line=null (with original_line set)
    for comments whose diff line went outdated; pass original_line through
    so the reaction-feedback poll can match stored findings."""
    path, _ = _key_file(tmp_path)
    comments = [
        {
            "id": 1,
            "path": "a.py",
            "line": None,
            "original_line": 7,
            "body": "stored",
            "reactions": {"+1": 2},
        },
        {"id": 2, "path": "a.py", "line": 5, "original_line": 7, "body": "current"},
        {"id": 3, "path": "a.py", "line": 0, "original_line": 9, "body": "zero"},
        {"id": 4, "path": "a.py", "line": -1, "original_line": 9, "body": "neg"},
        {"id": 5, "path": "a.py", "line": True, "original_line": 9, "body": "bool"},
        {"id": 6, "path": "a.py", "line": "8", "original_line": 9, "body": "str"},
        {"id": 7, "path": "a.py", "line": None, "original_line": None, "body": "none"},
        {
            "id": 8,
            "path": "a.py",
            "line": None,
            "original_line": True,
            "body": "bad-orig",
        },
    ]

    class FakeOpener:
        def open(self, request, timeout=None):
            return _Response(comments)

    app = GitHubApp(app_id="1", private_key_path=path)
    app._opener = FakeOpener()
    app.installation_token = lambda _installation_id: "tok"
    out = app.list_review_comments("o/r", 7, 1)
    assert [c["line"] for c in out] == [7, 5, 9, 9, 9, 9, None, None]
    assert out[0]["original_line"] == 7
    assert out[0]["path"] == "a.py"
    assert out[0]["body"] == "stored"


def test_list_open_pull_requests_exactly_at_page_bound_succeeds(tmp_path, monkeypatch):
    """Pascal on #1774/#1806: exactly 30 full pages (3000 open PRs) is
    accepted via an EMPTY probe at page 31; any non-empty probe page
    (partial or full) means the list exceeds the supported bound."""
    path, _ = _key_file(tmp_path)

    def responder(total):
        def open_(request, timeout):
            page = int(parse_qs(urlsplit(request.full_url).query)["page"][0])
            start = (page - 1) * 100
            return _Response(
                [
                    {
                        "number": i,
                        "state": "open",
                        "draft": False,
                        "head": {"sha": "a" * 40},
                    }
                    for i in range(start + 1, min(start + 100, total) + 1)
                ]
            )

        return open_

    for total, should_raise in (
        (3000, False),
        (3050, True),
        (3099, True),
        (3100, True),
    ):

        class FakeOpener:
            def open(self, request, timeout):
                return responder(total)(request, timeout)

        monkeypatch.setattr(
            github.urllib.request, "build_opener", lambda *_: FakeOpener()
        )
        app = GitHubApp(app_id="12345", private_key_path=path)
        monkeypatch.setattr(app, "installation_token", lambda _id: "tok")
        if should_raise:
            with pytest.raises(ValueError, match="page bound"):
                app.list_open_pull_requests("owner/repo", 3)
        else:
            assert len(app.list_open_pull_requests("owner/repo", 3)) == 3000


def test_get_file_contents_rejects_git_lfs_pointer_459(tmp_path, monkeypatch):
    """Regression #459: a Git-LFS pointer stub is not file content."""
    import base64 as _b64

    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1234\n"
    responses = iter(
        [
            {
                "type": "file",
                "encoding": "base64",
                "content": _b64.b64encode(pointer).decode(),
                "size": len(pointer),
            },
            {
                "type": "file",
                "encoding": "base64",
                "content": _b64.b64encode(b"real content\n").decode(),
                "size": 13,
            },
        ]
    )
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: next(responses))
    assert app.get_file_contents("o/r", "a.py", "a" * 40, 3) is None
    assert app.get_file_contents("o/r", "b.py", "a" * 40, 3) == "real content\n"


@pytest.mark.parametrize(
    "method, record",
    [
        (
            "list_pull_files",
            lambda i: {
                "filename": f"f{i}.py",
                "patch": "@@ -1 +1 @@\n-a\n+b",
            },
        ),
        ("list_reviews", lambda i: {"id": i, "body": "review"}),
        ("list_review_comments", lambda i: {"id": i, "body": "comment"}),
    ],
)
def test_list_endpoints_accept_exactly_at_page_bound(method, record):
    """Regression #1966/#2039: all three GitHub paginators raised as soon
    as pages 1..30 were full (3000 records) without probing page 31, so a
    valid exactly-at-the-bound result was rejected. Mirror the #1806
    list_open_pull_requests probe: only an EMPTY probe page succeeds at
    exactly 3000; a partial probe page (3001-3099) or a full one (3100)
    raises instead of overshooting the bound."""

    def run(total):
        def fake_api_json(_http_method, path, _installation_id):
            page = int(parse_qs(urlsplit(path).query)["page"][0])
            start = (page - 1) * 100
            return [record(i) for i in range(start + 1, min(start + 100, total) + 1)]

        app = object.__new__(GitHubApp)
        app._api_json = fake_api_json
        return getattr(app, method)("owner/repo", 7, 1)

    assert len(run(3000)) == 3000
    for total in (3050, 3099, 3100):
        with pytest.raises(ValueError, match="page bound"):
            run(total)


def test_list_pull_files_fills_trailing_space_filename_from_diff(tmp_path, monkeypatch):
    """#1872: a withheld-patch row whose filename ends in a space is
    filled from the diff media type. Git tab-terminates the header
    path; _diff_target_path must not .strip() the significant
    trailing space away (#352 sibling)."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    filename = "trail.py "
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: [
            {"filename": filename, "additions": 5, "deletions": 0, "patch": None}
        ],
    )
    diff = (
        f"diff --git a/{filename} b/{filename}\n"
        f"--- a/{filename}\n"
        f"+++ b/{filename}\t\n"
        "@@ -0,0 +1 @@\n"
        "+x\n"
    )
    monkeypatch.setattr(app, "_api_text", lambda *a, **k: diff)
    assert app.list_pull_files("owner/repo", 17, 3) == [
        {"filename": filename, "patch": "@@ -0,0 +1 @@\n+x"}
    ]


def test_list_installation_repos_uses_installation_tokens_and_paginates_1780(
    tmp_path, monkeypatch
):
    """Regression #1780: repos with zero ledger history need discovery —
    GET /app/installations (app JWT), then GET /installation/repositories
    with each installation's own token (paginated 100/page), returning
    (full_name, id). GitHub has no /app/installations/{id}/repositories:
    calling it 404s and discovery silently never worked."""
    path, _ = _key_file(tmp_path)
    requests = []

    class FakeOpener:
        def open(self, request, timeout):
            requests.append(request)
            url = urlsplit(request.full_url)
            page = int(parse_qs(url.query)["page"][0])
            auth = request.get_header("Authorization")
            if url.path == "/app/installations":
                assert page == 1
                assert auth == "Bearer app-jwt"
                return _Response([{"id": 7}, {"id": 9}])
            if url.path == "/installation/repositories":
                if auth == "Bearer token-9":
                    return _Response(
                        {
                            "total_count": 1,
                            "repositories": [{"full_name": "other/repo"}],
                        }
                    )
                assert auth == "Bearer token-7"
                if page == 1:
                    repos = [{"full_name": f"owner/r{i}"} for i in range(100)]
                    return _Response({"total_count": 101, "repositories": repos})
                return _Response(
                    {"total_count": 101, "repositories": [{"full_name": "owner/last"}]}
                )
            raise github.urllib.error.HTTPError(
                request.full_url, 404, "Not Found", {}, None
            )

    monkeypatch.setattr(github.urllib.request, "build_opener", lambda *_: FakeOpener())
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "_make_jwt", lambda: "app-jwt")
    monkeypatch.setattr(app, "installation_token", lambda i: f"token-{i}")
    pairs = app.list_installation_repos()
    assert len(pairs) == 102
    assert pairs[0] == ("owner/r0", 7)
    assert pairs[100] == ("owner/last", 7)
    assert pairs[101] == ("other/repo", 9)
    assert all(r.method == "GET" for r in requests)


def test_list_installation_repos_rejects_malformed_pages_1780(tmp_path, monkeypatch):
    """Regression #1780: a malformed discovery page raises ValueError so
    the worker falls back to its ledger repos instead of crashing."""
    path, _ = _key_file(tmp_path)

    class FakeOpener:
        def open(self, request, timeout):
            return _Response({"not": "a list"})

    monkeypatch.setattr(github.urllib.request, "build_opener", lambda *_: FakeOpener())
    app = GitHubApp(app_id="12345", private_key_path=path)
    with pytest.raises(ValueError, match="invalid app installations"):
        app.list_installation_repos()

    class BadRepoOpener:
        def open(self, request, timeout):
            if "/repositories" in request.full_url:
                return _Response([{"full_name": ""}])
            return _Response([{"id": 7}])

    monkeypatch.setattr(
        github.urllib.request, "build_opener", lambda *_: BadRepoOpener()
    )
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "installation_token", lambda i: f"token-{i}")
    with pytest.raises(ValueError, match="invalid installation repositories"):
        app.list_installation_repos()


def test_list_installation_repos_rejects_malformed_envelope_1780(tmp_path, monkeypatch):
    """Regression #1780 (Pascal review): the repositories endpoint returns
    a {total_count, repositories} envelope; a missing/non-list wrapped
    value still raises ValueError (no silent empty result)."""
    path, _ = _key_file(tmp_path)

    class BadEnvelopeOpener:
        def open(self, request, timeout):
            if "/repositories" in request.full_url:
                return _Response({"total_count": 1, "repositories": "nope"})
            return _Response([{"id": 7}])

    monkeypatch.setattr(
        github.urllib.request, "build_opener", lambda *_: BadEnvelopeOpener()
    )
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "installation_token", lambda i: f"token-{i}")
    with pytest.raises(ValueError, match="invalid installation repositories"):
        app.list_installation_repos()


def test_list_pull_files_fills_cquoted_diff_filenames(tmp_path, monkeypatch):
    """#1868: git C-quotes non-ASCII bytes as octal escapes and control
    characters as \\t/\\n in diff headers; decode them so they match
    the files-API filename instead of staying patch_omitted."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    cafe = "café.py"
    tabbed = "with\ttab.py"
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: [
            {"filename": cafe, "additions": 1, "deletions": 0, "patch": None},
            {"filename": tabbed, "additions": 1, "deletions": 0, "patch": None},
        ],
    )
    diff = (
        'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\n'
        '--- "a/caf\\303\\251.py"\n'
        '+++ "b/caf\\303\\251.py"\n'
        "@@ -0,0 +1 @@\n"
        "+cafe\n"
        'diff --git "a/with\\ttab.py" "b/with\\ttab.py"\n'
        '--- "a/with\\ttab.py"\n'
        '+++ "b/with\\ttab.py"\n'
        "@@ -0,0 +1 @@\n"
        "+tab\n"
    )
    monkeypatch.setattr(app, "_api_text", lambda *a, **k: diff)
    assert app.list_pull_files("owner/repo", 17, 3) == [
        {"filename": cafe, "patch": "@@ -0,0 +1 @@\n+cafe"},
        {"filename": tabbed, "patch": "@@ -0,0 +1 @@\n+tab"},
    ]


def test_diff_target_path_decodes_cquoted_escapes():
    """#1868: full git C-quoting — octal UTF-8 bytes, \\t, escaped
    quote/backslash — reproduces the files-API path."""
    assert GitHubApp._diff_target_path('"b/caf\\303\\251.py"', "b/") == "café.py"
    assert (
        GitHubApp._diff_target_path('"b/weird\\342\\200\\250.py"', "b/")
        == "weird\u2028.py"
    )
    assert GitHubApp._diff_target_path('"b/with\\ttab.py"', "b/") == "with\ttab.py"
    assert (
        GitHubApp._diff_target_path('"b/with\\\\backslash.py"', "b/")
        == "with\\backslash.py"
    )
    assert GitHubApp._diff_target_path('"b/with\\"quote.py"', "b/") == 'with"quote.py'


def test_split_diff_patches_does_not_split_on_unicode_line_boundaries():
    """#1882: str.splitlines() breaks on U+2028 inside an added line,
    tearing the hunk and mistaking the tail for a new file header."""
    diff = (
        "diff --git a/one.py b/one.py\n"
        "--- a/one.py\n"
        "+++ b/one.py\n"
        "@@ -1,2 +1,3 @@\n"
        " ctx\n"
        "+added\u2028diff --git a/fake.py b/fake.py\n"
        "+real last line of one.py\n"
    )
    assert GitHubApp._split_diff_patches(diff) == {
        "one.py": (
            "@@ -1,2 +1,3 @@\n ctx\n"
            "+added\u2028diff --git a/fake.py b/fake.py\n"
            "+real last line of one.py"
        )
    }


def test_list_pull_files_fills_unicode_line_separator_filename(tmp_path, monkeypatch):
    """#1882: a filename containing U+2028 must keep its full header
    path so the diff-media fallback fills the withheld row."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    filename = "weird\u2028name.py"
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: [
            {"filename": filename, "additions": 1, "deletions": 0, "patch": None}
        ],
    )
    diff = (
        f"diff --git a/{filename} b/{filename}\n"
        f"--- a/{filename}\n"
        f"+++ b/{filename}\n"
        "@@ -0,0 +1 @@\n"
        "+x\n"
    )
    monkeypatch.setattr(app, "_api_text", lambda *a, **k: diff)
    assert app.list_pull_files("owner/repo", 17, 3) == [
        {"filename": filename, "patch": "@@ -0,0 +1 @@\n+x"}
    ]


def test_split_diff_patches_crlf_same_shape_as_lf():
    """#1882: dropping one trailing \\r per line keeps CRLF diffs in
    the same shape splitlines() produced before."""
    lf = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"
    assert GitHubApp._split_diff_patches(lf.replace("\n", "\r\n")) == {
        "x.py": "@@ -1 +1 @@\n-a\n+b"
    }


@pytest.mark.parametrize("header", ["diff --cc ", "diff --combined "])
def test_split_diff_patches_keys_combined_diff_sections(header):
    """Regression #2095: _split_diff_patches recognised only
    diff --git headers, so a diff --cc / diff --combined section was
    folded into the previous file's hunks and its own path was never
    keyed."""
    diff = (
        "diff --git a/one.py b/one.py\n"
        "--- a/one.py\n+++ b/one.py\n"
        "@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        f"{header}two.py\n"
        "index aaa,bbb..ccc\n"
        "--- a/two.py\n+++ b/two.py\n"
        "@@@ -1,1 -1,1 +1,2 @@@\n++y = 3\n"
    )
    assert GitHubApp._split_diff_patches(diff) == {
        "one.py": "@@ -1 +1 @@\n-x = 1\n+x = 2",
        "two.py": "@@@ -1,1 -1,1 +1,2 @@@\n++y = 3",
    }
    # Without ---/+++ headers the combined header's own path keys it.
    bare = (
        f"{header}dir/quoted name.py\n"
        "index aaa,bbb..ccc\n"
        "@@@ -1,1 -1,1 +1,2 @@@\n++y = 3\n"
    )
    assert GitHubApp._split_diff_patches(bare) == {
        "dir/quoted name.py": "@@@ -1,1 -1,1 +1,2 @@@\n++y = 3"
    }


def test_list_review_comments_passes_since_filter_369(tmp_path, monkeypatch):
    """Regression #369: an optional `since` keyword is forwarded as the
    GitHub `since` query parameter so reaction-feedback polling only
    fetches comments updated since the stored review instead of paging
    through the PR's entire history. Without `since` the URL is
    unchanged; malformed timestamps are rejected."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    urls = []

    def fake_api(method, api_path, installation_id, payload=None):
        urls.append(api_path)
        return [{"id": 99, "body": "b"}]

    monkeypatch.setattr(app, "_api_json", fake_api)
    app.list_review_comments("owner/repo", 17, 3)
    assert "since=" not in urls[-1]

    app.list_review_comments("owner/repo", 17, 3, since="2026-01-02T03:04:05Z")
    assert "since=2026-01-02T03%3A04%3A05Z" in urls[-1]
    assert "per_page=100" in urls[-1]

    with pytest.raises(ValueError, match="since"):
        app.list_review_comments("owner/repo", 17, 3, since="")
    with pytest.raises(ValueError, match="since"):
        app.list_review_comments("owner/repo", 17, 3, since=123)


def test_create_review_rejects_blank_inline_comment_body_1577(tmp_path, monkeypatch):
    """Regression #1577: empty/whitespace-only inline bodies were the only
    inline field without a strip check, sinking the atomic review POST
    with a GitHub 422 instead of refusing pre-flight with ValueError."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append(payload)
        return {"id": 42}

    monkeypatch.setattr(app, "_api_json", fake_api)
    for bad_body in ("", "   ", "\n\t "):
        with pytest.raises(ValueError, match="inline comment requires"):
            app.create_review(
                "owner/repo",
                17,
                3,
                commit_id="a" * 40,
                body="b",
                comments=[
                    {
                        "path": "src/a.py",
                        "line": 1,
                        "side": "RIGHT",
                        "body": bad_body,
                    }
                ],
            )
    assert calls == []
    app.create_review(
        "owner/repo",
        17,
        3,
        commit_id="a" * 40,
        body="b",
        comments=[{"path": "src/a.py", "line": 1, "side": "RIGHT", "body": "finding"}],
    )
    assert len(calls) == 1


def test_github_app_directory_key_path_raises_valueerror_1500(tmp_path):
    """Regression #1500: a directory as the private key path leaked a
    raw IsADirectoryError from the ctor; it now maps to ValueError."""
    key_dir = tmp_path / "keydir"
    key_dir.mkdir()
    with pytest.raises(ValueError, match="private key file could not be read"):
        GitHubApp(app_id="12345", private_key_path=key_dir)


def test_github_app_warns_on_loose_private_key_mode_1503(tmp_path, caplog):
    """Regression #1503: a group/world-readable private key constructed
    silently. Construction now logs a warning naming the path (never
    refuses: #416 depends on 0644 keys still working)."""
    import logging

    key_file, _public_key = _key_file(tmp_path)
    key_file.chmod(0o644)
    with caplog.at_level(logging.WARNING, logger="delivery.github"):
        GitHubApp(app_id="12345", private_key_path=key_file)
    assert any(
        "group/world-accessible" in rec.getMessage()
        and str(key_file) in rec.getMessage()
        for rec in caplog.records
    )

    caplog.clear()
    key_file.chmod(0o600)
    with caplog.at_level(logging.WARNING, logger="delivery.github"):
        GitHubApp(app_id="12345", private_key_path=key_file)
    assert not any(
        "group/world-accessible" in rec.getMessage() for rec in caplog.records
    )


def test_github_app_stat_failure_has_distinct_permission_warning_1503(
    tmp_path, caplog, monkeypatch
):
    """A failed stat must not claim the key has mode 0000."""
    import logging

    key_file, _public_key = _key_file(tmp_path)
    key_file.chmod(0o600)
    original_stat = Path.stat

    def fail_key_stat(path, *args, **kwargs):
        if path == key_file:
            raise OSError("permission denied")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fail_key_stat)
    with caplog.at_level(logging.WARNING, logger="delivery.github"):
        GitHubApp(app_id="12345", private_key_path=key_file)
    message = " ".join(rec.getMessage() for rec in caplog.records)
    assert "Could not stat" in message
    assert "permission denied" in message
    assert "group/world-accessible" not in message
    assert "mode 0000" not in message


def test_single_no_redirect_handler_definition_1456():
    """Regression #1456: _NoRedirectHandler was duplicated in delivery.github
    and engine.providers (and imported by gitlab through delivery.github).
    Both modules and gitlab must share the engine copy."""
    from engine import providers
    from delivery import github, gitlab

    assert github._NoRedirectHandler is providers._NoRedirectHandler
    assert gitlab._NoRedirectHandler is providers._NoRedirectHandler


def test_github_app_private_key_read_is_capped_1499(tmp_path):
    """Regression #1499: the startup key read had no bound, buffering a
    32MiB file and retaining it for process life; it is now capped at
    64 KiB with a named ValueError (exact cap still accepted)."""
    cap = github.MAX_PRIVATE_KEY_BYTES
    # A real PEM (#307 parses the key at construction); the accepted
    # case must retain the parsed key, not a size-capped blob.
    ok, _public_key = _key_file(tmp_path)
    app = GitHubApp(app_id="123", private_key_path=ok)
    assert app._private_key == ok.read_bytes()
    # The boundary is `> cap`, not `>= cap`: a real PEM padded with
    # trailing newlines to exactly the cap must still be accepted (and
    # parsed), so a future off-by-one cannot pass unnoticed.
    pem = ok.read_bytes()
    exact = tmp_path / "exact.pem"
    exact.write_bytes(pem + b"\n" * (cap - len(pem)))
    # #1503 warns (never refuses) on a group/world-accessible key, but the
    # fixture is a real credential: keep it 0600 so the boundary case
    # exercises only the size cap.
    exact.chmod(0o600)
    assert exact.stat().st_size == cap
    exact_app = GitHubApp(app_id="123", private_key_path=exact)
    assert exact_app._private_key == exact.read_bytes()
    huge = tmp_path / "huge.pem"
    huge.write_bytes(b"k" * (cap + 1))
    with pytest.raises(ValueError, match="exceeds"):
        GitHubApp(app_id="123", private_key_path=huge)


def test_installation_token_cache_expires_on_monotonic_clock_after_backward_step_492(
    tmp_path, monkeypatch
):
    """Regression #492: token-cache expiry was wall-clock only. After a
    backward clock step the wall comparison kept serving a token that
    GitHub had already expired (real elapsed time is tracked only by
    monotonic). The cache must also invalidate on the monotonic deadline
    recorded at fetch."""
    path, _ = _key_file(tmp_path)
    window = {"wall": 1_800_000_000.0, "mono": 1000.0}
    monkeypatch.setattr(github.time, "time", lambda: window["wall"])
    monkeypatch.setattr(github.time, "monotonic", lambda: window["mono"])
    calls = []

    class FakeOpener:
        def open(self, request, timeout):
            calls.append(request.full_url)
            expires = (
                datetime.fromtimestamp(window["wall"] + 3600, tz=timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
            return _Response({"token": f"tok-{len(calls)}", "expires_at": expires})

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    assert app.installation_token(7) == "tok-1"
    # Steady state serves from cache.
    window["mono"] += 10
    window["wall"] += 10
    assert app.installation_token(7) == "tok-1"
    assert len(calls) == 1
    # Real elapsed time passes the token's lifetime, AND the wall clock
    # steps backward 2h: the wall check alone would still say "fresh".
    window["mono"] += 4000
    window["wall"] -= 7200
    assert app.installation_token(7) == "tok-2"
    assert len(calls) == 2


def test_make_jwt_normalizes_key_parse_failures_to_valueerror_1498(tmp_path):
    """Regression #1498: a garbage/unsupported key surfaced raw
    InvalidKeyError/TypeError/AttributeError from jwt.encode, escaping
    the worker's ValueError blocked path; it is now a chained ValueError."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="123", private_key_path=path)
    # #307 rejects a garbage file at construction; corrupt the loaded key
    # so the signing-time guard is still exercised.
    app._private_key = b"not a pem key"
    with pytest.raises(ValueError, match="not usable") as excinfo:
        app._make_jwt()
    assert excinfo.value.__cause__ is not None


def test_make_jwt_does_not_masquerade_unrelated_exceptions_1498(tmp_path, monkeypatch):
    """Regression #1498 review: only key-related failures become
    ValueError; unrelated encode errors keep their retry semantics."""
    import delivery.github as github_mod

    path, _ = _key_file(tmp_path)
    app = github_mod.GitHubApp(app_id="123", private_key_path=path)

    def boom(*_args, **_kwargs):
        raise RuntimeError("transient signer failure")

    monkeypatch.setattr(github_mod.jwt, "encode", boom)
    with pytest.raises(RuntimeError, match="transient signer failure"):
        app._make_jwt()


def test_search_code_validates_repo_qualifier_306(tmp_path, monkeypatch):
    """Regression #306: search_code interpolated `repo` into the GitHub
    search query without validation, so a malformed repo searched
    'None'/wrong repos and an injected string added arbitrary search
    qualifiers. It must validate like every sibling method (via
    _repo_path) before any API call, and keep valid names untouched."""
    from urllib.parse import parse_qs, urlsplit

    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    seen = []

    def fake_api(method, api_path, installation_id, payload=None, **kw):
        seen.append(api_path)
        return {"items": []}

    monkeypatch.setattr(app, "_api_json", fake_api)
    for bad in (
        None,
        123,
        "not-a-pair",
        "a/b user:evil-org",
        "a/../b",
        "a/b/c",
        "owner/",
        "/name",
    ):
        with pytest.raises(ValueError, match="repo must be an owner/name pair"):
            app.search_code(bad, "sym", 3)
    assert seen == []  # nothing searched
    app.search_code("Own_er/re.po-name", "sym", 3)
    assert len(seen) == 1
    q = parse_qs(urlsplit(seen[0]).query)["q"][0]
    assert q == "sym repo:Own_er/re.po-name"
    assert seen[0].startswith("/search/code?")


def test_search_code_strips_query_side_qualifiers_1414(tmp_path, monkeypatch):
    """Regression #1414: a caller query containing `repo:`/`user:`/`org:`
    qualifiers was interpolated into the GitHub search string verbatim,
    so the validated repo did not constrain the search. Qualifier tokens
    must be dropped while plain terms and the authoritative repo: remain."""
    from delivery.github import GitHubApp

    key_path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=key_path)
    seen = {}

    def fake_api_json(method, path, installation_id, **kwargs):
        seen["path"] = path
        return {"items": []}

    monkeypatch.setattr(app, "_api_json", fake_api_json)
    assert app.search_code("owner/repo", "sym repo:evil/x user:evil", 3) == []
    from urllib.parse import parse_qs, urlparse

    q = parse_qs(urlparse(seen["path"]).query)["q"][0]
    assert q == "sym repo:owner/repo"
    # A qualifier-only query leaves no plain terms: fail closed.
    with pytest.raises(ValueError, match="search query is required"):
        app.search_code("owner/repo", "repo:evil/x", 3)
    with pytest.raises(ValueError, match="search query is required"):
        app.search_code("owner/repo", "   ", 3)
    # Punctuation-wrapped and quoted multi-word qualifiers must also be
    # dropped (Pascal review): a `^`-anchored match let `(repo:evil/x)`
    # and `repo:evil/x,` survive as plain terms.
    for hostile in (
        "(repo:evil/x) sym",
        "sym repo:evil/x,",
        'user:"evil org" sym',
        'sym "repo:evil/x"',
        "sym -repo:owner/repo -user:evil",
    ):
        assert app.search_code("owner/repo", hostile, 3) == []
        q = parse_qs(urlparse(seen["path"]).query)["q"][0]
        assert q == "sym repo:owner/repo", (hostile, q)
    with pytest.raises(ValueError, match="search query is required"):
        app.search_code("owner/repo", '(repo:evil/x), user:"evil org"', 3)
    # Qualifiers that only narrow the search, and code with colons, survive.
    app.search_code("owner/repo", "path:src language:python std::move", 3)
    q = parse_qs(urlparse(seen["path"]).query)["q"][0]
    assert q == "path:src language:python std::move repo:owner/repo"
    # Phrases and backslashes keep their meaning; quotes that do not pair up
    # cleanly go, so that they cannot swallow the appended qualifier.
    for query, expected in (
        ('"exact phrase" foo\\bar', '"exact phrase" foo\\bar'),
        ('sym "open', "sym open"),
        ('"a\\" sym', "a\\ sym"),
    ):
        app.search_code("owner/repo", query, 3)
        q = parse_qs(urlparse(seen["path"]).query)["q"][0]
        assert q == f"{expected} repo:owner/repo", query


def test_list_pull_files_invalid_filename_on_counted_change_is_omitted_1359(
    tmp_path, monkeypatch
):
    """Regression #1359: a counted change with a non-str/missing filename
    was passed through and normalized to "", then dropped downstream —
    a silently unreviewed change. It must fail closed like a withheld
    patch, while zero-count entries still normalize to "" unmarked."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(app, "_api_text", _raise_no_diff)
    malformed = [
        {"filename": 123, "additions": 1, "deletions": 0, "patch": "@@ -0,0 +1 @@\n+x"},
        {"additions": 2, "deletions": 0, "patch": "@@ -0,0 +1 @@\n+x"},
        {"filename": "", "additions": 0, "deletions": 1, "patch": "@@ -1 +0,0 @@\n-x"},
    ]
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: [dict(f) for f in malformed])
    out = app.list_pull_files("owner/repo", 17, 3)
    assert len(out) == 3, out
    for row in out:
        assert row["filename"] == ""
        assert row.get("patch_omitted") is True
    # Zero-count malformed filename stays unmarked (existing contract).
    monkeypatch.setattr(
        app,
        "_api_json",
        lambda *a, **k: [
            {"filename": 42, "patch": None, "additions": 0, "deletions": 0}
        ],
    )
    assert app.list_pull_files("owner/repo", 17, 3) == [{"filename": "", "patch": ""}]


def test_scoped_token_eviction_keeps_a_lock_in_use_198(tmp_path, monkeypatch):
    """Dropping a lock that a thread holds or waits for would let two threads
    mint for the same key. Idle locks still go, oldest first."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    monkeypatch.setattr(github, "_MAX_TOKEN_LOCKS", 2)
    seen_while_minting = {}

    def mint(installation_id, permissions):
        if installation_id == 1:
            # Installation 1 is being minted: 2 and 3 fill the registry.
            for other in (2, 3):
                app._scoped_installation_token(other, "issues", {})
            seen_while_minting["locks"] = list(app._scoped_locks)
            seen_while_minting["tokens"] = list(app._scoped_tokens)
        return f"tok-{installation_id}", github.time.time() + 3600

    monkeypatch.setattr(app, "_mint_installation_token", mint)
    assert app._scoped_installation_token(1, "issues", {}) == "tok-1"
    assert seen_while_minting == {
        "locks": [(1, "issues"), (3, "issues")],
        "tokens": [(3, "issues")],
    }
    # Nobody is left holding or waiting, also after a failed mint.
    assert app._scoped_lock_refs == {}

    def fail(installation_id, permissions):
        raise OSError("network down")

    monkeypatch.setattr(app, "_mint_installation_token", fail)
    with pytest.raises(OSError):
        app._scoped_installation_token(4, "issues", {})
    assert app._scoped_lock_refs == {}
