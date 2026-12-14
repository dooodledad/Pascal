import base64
import json
import pytest
from datetime import datetime, timezone
from urllib.parse import unquote, parse_qs, urlsplit

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from delivery import github
from delivery.github import GitHubApp


class _Response:
    def __init__(self, body):
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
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
            out, self.body = self.body[self._offset:], b""
            return out
        out = self.body[self._offset:self._offset + size]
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
            out = self._data[self._off:self._off + n]
            self._off += len(out)
            return out

    cap = 100
    assert github._read_bounded(_Chunky(b"x" * cap), cap=cap) == b"x" * cap
    with pytest.raises(ValueError, match="exceeds 100 byte cap"):
        github._read_bounded(_Chunky(b"x" * (cap + 1)), cap=cap)
    # empty body is fine (callers map b'' -> None)
    assert github._read_bounded(_Chunky(b""), cap=cap) == b""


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


def test_api_json_refuses_oversized_response(tmp_path, monkeypatch):
    """#144: GitHub _api_json must refuse an over-cap body."""
    path, _ = _key_file(tmp_path)
    oversized = b"x" * (github.MAX_RESPONSE_BYTES + 1)

    class FakeOpener:
        def open(self, request, timeout):
            return _Response(oversized)

    app = GitHubApp(app_id="12345", private_key_path=path)
    app._opener = FakeOpener()
    monkeypatch.setattr(
        app, "installation_token", lambda _installation_id: "tok"
    )
    with pytest.raises(ValueError, match="exceeds"):
        app._api_json("GET", "/repos/o/r/pulls/1", 3)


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


def test_installation_token_fetch_does_not_block_other_installation(
    tmp_path, monkeypatch
):
    """Regression #59: one slow fetch must not stall other installations."""
    import threading

    path, _ = _key_file(tmp_path)
    now = 1_800_000_000
    monkeypatch.setattr(github.time, "time", lambda: now)
    expires = datetime.fromtimestamp(now + 3600, tz=timezone.utc).isoformat().replace(
        "+00:00", "Z"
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
    expires = datetime.fromtimestamp(now + 3600, tz=timezone.utc).isoformat().replace(
        "+00:00", "Z"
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


def test_installation_token_registries_stay_bounded(tmp_path, monkeypatch):
    """Regression #111: lock/token registries clear on overflow."""
    path, _ = _key_file(tmp_path)
    now = 1_800_000_000
    monkeypatch.setattr(github.time, "time", lambda: now)
    expires = datetime.fromtimestamp(now + 3600, tz=timezone.utc).isoformat().replace(
        "+00:00", "Z"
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
    assert len(app._token_locks) == 1 and len(app._tokens) == 1
    # The new installation is cached after the clear.
    assert app.installation_token(cap + 1) == "tok"
    assert len(calls) == 1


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


def test_list_pull_files_rejects_omitted_patch_with_changes(tmp_path, monkeypatch):
    """Regression #968: missing/None patch with additions+deletions>0
    must fail closed, not pass through raw into a false-clean review;
    patchless zero-count entries (binary) normalize to ""."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    payload = [
        {"filename": "img.png", "status": "added", "additions": 0, "deletions": 0, "changes": 0},
        {"filename": "big.py", "status": "modified", "additions": 50, "deletions": 2, "changes": 52, "patch": None},
    ]
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: list(payload))
    with pytest.raises(ValueError, match="omitted patch"):
        app.list_pull_files("owner/repo", 17, 3)
    # Zero-count patchless entries pass with patch normalized to "".
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: [dict(payload[0])])
    out = app.list_pull_files("owner/repo", 17, 3)
    assert out[0]["patch"] == ""
    # String patches pass through untouched.
    good = [{"filename": "a.py", "additions": 1, "deletions": 0, "patch": "@@ -1 +1 @@\n-a\n+b"}]
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: [dict(good[0])])
    assert app.list_pull_files("owner/repo", 17, 3)[0]["patch"] == good[0]["patch"]


def test_list_pull_files_exempts_skipped_paths_from_patch_guard(tmp_path, monkeypatch):
    """Regression #186: GitHub withholds the patch for large generated /
    vendored files. A panicking client would fail the whole PR even
    though `skip_paths` excludes those bytes from review entirely —
    the guard must only fail closed for files that WILL be reviewed."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    payload = [
        # Vendored bundle: counted change, no patch (the real #186 shape).
        {"filename": "web/assets/vendor/chart.min.js", "additions": 14,
         "deletions": 0, "changes": 14, "patch": None},
        # A real source change that must still be reviewable.
        {"filename": "web/routes/assets.py", "additions": 22, "deletions": 0,
         "changes": 22, "patch": "@@ -1 +1 @@\n-a\n+b"},
    ]
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: list(payload))

    # Without the globs the guard still fails closed (#968 intact).
    with pytest.raises(ValueError, match="omitted patch"):
        app.list_pull_files("owner/repo", 17, 3)

    # With the file skipped the fetch succeeds; worker filters it later.
    out = app.list_pull_files(
        "owner/repo", 17, 3, skip_globs=("web/assets/vendor/**",)
    )
    assert [f["filename"] for f in out] == [
        "web/assets/vendor/chart.min.js",
        "web/routes/assets.py",
    ]

    # The exemption is scoped to matching paths: a non-skipped patchless
    # text change still refuses.
    monkeypatch.setattr(app, "_api_json", lambda *a, **k: [
        {"filename": "src/big.py", "additions": 50, "deletions": 2,
         "changes": 52, "patch": None},
    ])
    with pytest.raises(ValueError, match="omitted patch"):
        app.list_pull_files("owner/repo", 17, 3, skip_globs=("web/assets/vendor/**",))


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
            {"type": "file", "encoding": "base64", "content": base64.b64encode(b"a\x00b").decode(), "size": 3},
            {"type": "dir", "encoding": "base64", "content": base64.b64encode(b"x").decode(), "size": 1},
            {"type": "file", "encoding": "base64", "content": base64.b64encode(b"x").decode(), "size": 100000},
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


def test_create_status_posts_to_statuses_api_with_truncated_description(tmp_path, monkeypatch):
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append((method, api_path, installation_id, payload))
        return {"id": 1}

    monkeypatch.setattr(app, "_api_json", fake_api)
    app.create_status("owner/repo", "a" * 40, 3, "pending", "x" * 200)
    assert calls == [(
        "POST",
        f"/repos/owner/repo/statuses/{'a' * 40}",
        3,
        {"state": "pending", "context": "pascal/review", "description": "x" * 140},
    )]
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
        "POST", "/repos/owner/repo/issues/17/comments", {"body": "hello"},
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


def test_search_code_maps_items_and_fragments(tmp_path, monkeypatch):
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None, **kw):
        calls.append((method, api_path, installation_id, kw.get("accept")))
        return {"items": [
            {"path": "src/caller.py",
             "text_matches": [{"fragment": "helper() called here"}]},
            {"path": "src/other.py"},
            "not-a-dict",
        ]}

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


def test_create_status_rejects_non_string_description_and_target_url(tmp_path, monkeypatch):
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
            app.create_status(
                "o/r", "a" * 40, 3, "success", "d", target_url=bad_url)
    assert calls == []  # nothing was posted
    # Valid string forms still post (target_url omitted when None/empty).
    app.create_status("o/r", "a" * 40, 3, "success", "d")
    app.create_status("o/r", "a" * 40, 3, "success", "d", target_url="https://x/y")
    assert calls[0] == {
        "state": "success", "context": "pascal/review", "description": "d"}
    assert calls[1]["target_url"] == "https://x/y"


def test_github_app_expands_tilde_in_private_key_path(tmp_path, monkeypatch):
    """Regression #583: ~/ private-key paths (the README's suggested
    ~/.config/pascal/private-key.pem) raised FileNotFoundError at
    startup because the tilde was never expanded."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "key.pem").write_bytes(b"fake-key-bytes")
    monkeypatch.setenv("HOME", str(home))
    app = GitHubApp(app_id="123", private_key_path="~/key.pem")
    assert app._private_key == b"fake-key-bytes"


def test_github_compare_pull_files_maps_and_validates(tmp_path, monkeypatch):
    """Regression #634: incremental diff is the compare endpoint
    between the two pinned heads; invalid SHAs are rejected."""
    path, _ = _key_file(tmp_path)
    app = GitHubApp(app_id="12345", private_key_path=path)
    calls = []

    def fake_api(method, api_path, installation_id, payload=None):
        calls.append(api_path)
        assert method == "GET"
        return {"files": [
            {"filename": "src/a.py", "patch": "@@ -1 +1 @@\n-x\n+y"},
            {"filename": "src/z.py", "patch": None},
        ]}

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
    future_expiry = datetime.fromtimestamp(clock["now"] + 3600, timezone.utc).isoformat()

    bodies = [
        {"expires_at": future_expiry},                                  # token missing
        {"token": "", "expires_at": future_expiry},                    # token empty
        {"token": 123, "expires_at": future_expiry},                   # token non-str
        {"token": "installation-token"},                               # expiry missing
        {"token": "installation-token", "expires_at": 123},            # expiry non-str
    ]
    for body in bodies:
        app = GitHubApp(app_id="12345", private_key_path=path)
        app._opener = type("FakeOpener", (), {
            "open": lambda self, request, timeout, _body=body: _Response(_body),
        })()
        with pytest.raises(ValueError, match="token"):
            app.installation_token(3)
        assert 3 not in app._tokens  # nothing cached


def test_get_file_contents_rejects_non_base64_encoding_with_valid_b64(tmp_path, monkeypatch):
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
            app.create_status(
                "o/r", "a" * 40, 3, "success", "d", context=bad_context)
    assert calls == []  # nothing was posted


def test_repo_path_rejects_non_owner_name_pairs(tmp_path):
    """Regression #956: _repo_path validates owner/name — replacing
    the guard condition with `if False:` requested
    /repos/onlyone/pulls/17 for a bare "onlyone". Malformed repos
    must raise ValueError before any request is built."""
    for bad in ("onlyone", "a/b/c", "/repo", "owner/", "", ".", "..",
                "own er/repo", "owner/re po", None, 123):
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
                "owner/repo", 17, 3, commit_id="a" * 40, body="b",
                comments=[comment], event=bad_event,
            )
    assert calls == []  # nothing was posted
    # The two allowed events still post.
    app.create_review(
        "owner/repo", 17, 3, commit_id="a" * 40, body="b",
        comments=[comment], event="COMMENT",
    )
    app.create_review(
        "owner/repo", 17, 3, commit_id="a" * 40, body="b",
        comments=[], event="APPROVE",
    )
    assert [c["event"] for c in calls] == ["COMMENT", "APPROVE"]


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
                "owner/repo", 17, 3, commit_id="a" * 40, body="b",
                comments=bad_comments,
            )
    assert calls == []  # nothing was posted
    # A well-formed comment still posts.
    app.create_review(
        "owner/repo", 17, 3, commit_id="a" * 40, body="b", comments=[valid],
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
    sha = "a" * 40

    def fake(payload):
        def _fake(method, api_path, installation_id, payload_arg=None):
            assert method == "GET"
            return {"files": payload}
        return _fake

    counted = {"filename": "a.py", "patch": None, "additions": 5, "deletions": 0}
    for bad in (counted, {k: v for k, v in counted.items() if k != "patch"},
                {**counted, "additions": 0, "deletions": 3}):
        monkeypatch.setattr(app, "_api_json", fake([bad]))
        with pytest.raises(ValueError, match="omitted patch"):
            app.compare_pull_files("owner/repo", 17, 3, "b" * 40, sha)
    # Zero-count patchless entries pass with patch normalized to "".
    monkeypatch.setattr(app, "_api_json", fake([
        {"filename": "b.bin", "patch": None, "additions": 0, "deletions": 0},
        {"filename": "c.py", "patch": "@@ -1 +1 @@\n-x\n+y",
         "additions": 1, "deletions": 1},
        {"filename": "d.py", "patch": None, "additions": True, "deletions": 0},
    ]))
    assert app.compare_pull_files("owner/repo", 17, 3, "b" * 40, sha) == [
        {"filename": "b.bin", "patch": ""},
        {"filename": "c.py", "patch": "@@ -1 +1 @@\n-x\n+y"},
        {"filename": "d.py", "patch": ""},
    ]
