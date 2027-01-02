"""TDD for delivery/gitlab.py + platform protocol (issue #23)."""

import base64
import json
import sys
import urllib.error

import pytest

from delivery.gitlab import GitLabClient, handle_gitlab_webhook
from delivery.store import DeliveryStore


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
        # http.client.HTTPResponse.read(n) semantics (#144): up to n
        # bytes, short reads allowed; bounded reader chunks at 64KiB.
        if size is None or size < 0:
            out, self.body = self.body[self._offset :], b""
            return out
        out = self.body[self._offset : self._offset + size]
        self._offset += len(out)
        return out


class FakeOpener:
    """Scripted opener: routes are (substring, body-or-callable) pairs."""

    def __init__(self, routes):
        self.routes = routes
        self.requests = []

    def open(self, request, timeout):
        url = request.full_url
        self.requests.append(request)
        for needle, body in self.routes:
            if needle in url:
                if isinstance(body, Exception):
                    raise body
                if callable(body):
                    return _Response(body(request))
                return _Response(body)
        raise AssertionError(f"unmatched URL {url}")


def _client(routes):
    client = GitLabClient("tok")
    client._opener = FakeOpener(routes)
    return client


def test_gitlab_api_json_closes_http_error_response_789():
    """Regression #789: GitLabClient._api_json must close the HTTPError
    response body before propagating it; code and headers stay valid."""
    import email.message
    import io

    fp = io.BytesIO(b'{"message":"Not Found"}')
    headers = email.message.Message()
    headers["X-Probe"] = "1"

    class RaisingOpener:
        def open(self, request, timeout):
            raise urllib.error.HTTPError(
                request.full_url, 404, "Not Found", headers, fp
            )

    client = GitLabClient("tok")
    client._opener = RaisingOpener()
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        client._api_json("GET", "/projects/1/merge_requests/7")
    assert excinfo.value.code == 404
    assert excinfo.value.headers["X-Probe"] == "1"
    assert fp.closed


def test_api_json_decodes_gzipped_response_1495():
    """Regression #1495: GitLab _api_json shares GitHub's bounded reader
    and must decode gzipped JSON bodies."""
    import gzip

    payload = json.dumps({"ok": True}).encode()

    class Opener:
        def open(self, request, timeout):
            return _Response(gzip.compress(payload), {"Content-Encoding": "gzip"})

    client = GitLabClient("tok")
    client._opener = Opener()
    assert client._api_json("GET", "/user") == {"ok": True}


def test_gitlab_client_strips_token_before_storing_and_sending():
    """Regression #2233: __init__ validated token.strip() but stored
    the unstripped token, so a trailing newline (mounted secret/.env)
    produced an invalid PRIVATE-TOKEN header."""
    client = GitLabClient("  glpat-abc\n")
    assert client._token == "glpat-abc"
    opener = FakeOpener([("/user", {"ok": True})])
    client._opener = opener
    client._api_json("GET", "/user")
    header = opener.requests[0].get_header("Private-token")
    assert header == "glpat-abc"
    assert "\n" not in header


MR = {
    "iid": 7,
    "title": "Add thing",
    "description": "Closes #3",
    "state": "opened",
    "draft": False,
    "labels": ["bug"],
    "target_branch": "main",
    "diff_refs": {"base_sha": "b" * 40, "head_sha": "a" * 40, "start_sha": "c" * 40},
}


def test_gitlab_client_validates_timeout_252():
    """Regression #252: GitLabClient stored float(timeout_s) unvalidated,
    accepting NaN/inf/negative/zero and raising raw TypeError/ValueError
    for None/str instead of the constructor's named error."""
    for bad in (
        float("nan"),
        float("inf"),
        float("-inf"),
        -5,
        0,
        True,
        False,
        None,
        "10",
    ):
        with pytest.raises(ValueError, match="timeout_s"):
            GitLabClient("tok", timeout_s=bad)
    ok = GitLabClient("tok", timeout_s=2)
    assert ok._timeout_s == 2.0


def test_api_json_refuses_oversized_response():
    """#144: GitLab _api_json must refuse an over-cap body."""
    import pytest

    from delivery.github import MAX_RESPONSE_BYTES

    oversized = b"x" * (MAX_RESPONSE_BYTES + 1)
    client = _client([("/merge_requests/", oversized)])
    with pytest.raises(ValueError, match="exceeds"):
        client._api_json("GET", "/projects/o%2Fr/merge_requests/7")


def test_api_json_slow_drip_body_times_out_549():
    """Regression #549: GitLab _api_json passed no `timeout_s` to
    _read_bounded, so its total deadline was None while the socket
    timeout stayed per-recv. A (self-hosted) GitLab / proxy dripping
    1 byte every <timeout_s seconds never trips either bound and
    _api_json — and every caller, up to 31 pages — hangs forever."""
    import threading
    import time as _time

    class _Drip:
        """Body dripping 1 byte / 0.05s (cf. the #547 github twin)."""

        def __init__(self):
            self._stop = threading.Event()
            self._n = 0
            self.headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, size=-1):
            if self._stop.wait(0.05):
                return b""
            self._n += 1
            # Self-terminate so a broken deadline fails as
            # DID NOT RAISE instead of hanging the suite (#547 review).
            return b"" if self._n > 40 else b"x"

    client = GitLabClient("tok", timeout_s=0.2)
    drip = _Drip()

    class Opener:
        def open(self, request, timeout):
            return drip

    client._opener = Opener()
    started = _time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="total read deadline"):
            client._api_json("GET", "/user")
    finally:
        drip._stop.set()
    # Fails fast: no TimeoutError (pre-#549) means the body kept
    # dripping until the self-termination bound instead.
    assert _time.monotonic() - started < 2.0


def test_api_json_recursion_error_becomes_value_error_821(monkeypatch):
    """Regression #821: deeply nested JSON from a (self-hosted) GitLab
    made json.loads raise RecursionError instead of ValueError.

    RecursionError is injected deterministically: a 5000-deep payload
    did not trip the C json scanner on the CI interpreter, so the
    adapter contract is pinned by making json.loads raise the error."""
    import json as _json

    client = _client([("/user", b"{}")])

    def bomb(*_args, **_kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(_json, "loads", bomb)
    with pytest.raises(ValueError, match="invalid JSON"):
        client._api_json("GET", "/user")


def test_both_clients_satisfy_delivery_protocol(tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    from delivery.github import GitHubApp

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_path = tmp_path / "app.pem"
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    for client in (GitHubApp(app_id="1", private_key_path=key_path), GitLabClient("t")):
        for method in (
            "get_pull_request",
            "list_pull_files",
            "get_file_contents",
            "list_directory",
            "get_issue",
            "list_reviews",
            "create_review",
            "create_issue_comment",
            "list_review_comments",
            "create_status",
            "list_open_pull_requests",
        ):
            assert callable(getattr(client, method)), (type(client).__name__, method)


def test_paged_dicts_exactly_at_page_bound_succeeds():
    """Regression #23 review/#1966/#2039: exactly _MAX_PAGES*100 items is
    not overflow; only an EMPTY probe page succeeds at exactly 3000, and
    partial probe pages (3001-3099) raise instead of overshooting."""
    from urllib.parse import parse_qs, urlsplit

    def responder(total):
        def respond(request):
            page = int(parse_qs(urlsplit(request.full_url).query)["page"][0])
            start = (page - 1) * 100
            return [
                {"new_path": f"f{i}.py", "old_path": f"f{i}.py", "diff": ""}
                for i in range(start, min(start + 100, total))
            ]

        return respond

    for total, should_raise in (
        (3000, False),
        (3050, True),
        (3099, True),
        (3100, True),
    ):
        client = _client([("/diffs", responder(total))])
        if should_raise:
            try:
                client.list_pull_files("g/p", 7, 1)
            except ValueError as exc:
                assert "page bound" in str(exc)
            else:
                raise AssertionError("expected page-bound ValueError")
        else:
            assert len(client.list_pull_files("g/p", 7, 1)) == 3000


@pytest.mark.parametrize(
    "body",
    [
        {"size": 10, "encoding": "text", "content": "aGVsbG8K"},  # text encoding
        {"encoding": "base64", "content": 123},  # non-str content
        {"encoding": "base64", "content": "####"},  # bad base64
        {"encoding": "base64", "content": base64.b64encode(b"a\x00b").decode()},
        {"encoding": "base64", "content": base64.b64encode(b"\xff\xfe").decode()},
        {"size": 10_000_000, "encoding": "base64", "content": "aGVsbG8K"},
        ["not", "a", "dict"],
        {"encoding": "base64", "content": base64.b64encode(b"x" * 70_000).decode()},
    ],
)
def test_get_file_contents_skips_unusable_content_540(body):
    """Regression #540: every unusable-content guard in GitLab
    get_file_contents (declared oversize, wrong encoding, non-str
    content, bad base64, decoded oversize, NUL, non-UTF-8, non-dict
    result) must return None. Mutation-verified: deleting each guard
    lets that shape decode or raise instead of returning None."""
    client = _client([("/repository/files/", body)])
    assert client.get_file_contents("g/p", "a.py", "a" * 40, 1) is None


def test_get_pull_request_maps_merge_request():
    client = _client([("/merge_requests/7", MR)])
    pr = client.get_pull_request("group/sub/proj", 7, 99)
    assert pr["number"] == 7 and pr["state"] == "open" and pr["draft"] is False
    assert pr["head"]["sha"] == "a" * 40 and pr["base"]["ref"] == "main"
    assert pr["labels"] == [{"name": "bug"}]
    # Project path is URL-encoded as one segment.
    assert "group%2Fsub%2Fproj" in client._opener.requests[0].full_url


@pytest.mark.parametrize("number", [0, -1, True, False, "7"])
def test_get_pull_request_rejects_non_positive_or_non_int_number(number):
    """#1601: mirror the GitHub twin's _validate_pr_number test — an invalid
    MR number must raise before any HTTP request is made."""
    client = _client([("/merge_requests/", MR)])
    with pytest.raises(ValueError, match="positive integer"):
        client.get_pull_request("group/proj", number, 99)
    assert client._opener.requests == []


def test_list_pull_files_maps_diffs():
    client = _client(
        [
            (
                "/diffs",
                [
                    {
                        "new_path": "src/a.py",
                        "old_path": "src/a.py",
                        # Real GitLab shape: file headers precede the hunks.
                        "diff": "--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n+x\n",
                    },
                    {"new_path": "bin.png", "old_path": "bin.png", "diff": None},
                ],
            )
        ]
    )
    files = client.list_pull_files("g/p", 7, 1)
    assert files == [
        {"filename": "src/a.py", "patch": "@@ -1 +1 @@\n+x\n"},
        {"filename": "bin.png", "patch": ""},
    ]


def test_diffs_to_files_normalizes_non_string_filename():
    """Regression #1731 (#1685 GitLab twin): non-str/empty new_path
    falls back to a usable old_path, else "" — never passed through
    verbatim (int/list filenames vanished or crashed downstream)."""
    from delivery.gitlab import GitLabClient

    files = GitLabClient._diffs_to_files(
        [
            {"new_path": 123, "old_path": "old.py", "diff": "@@ -1 +1 @@\n+x"},
            {"new_path": ["x"], "diff": "@@ -1 +1 @@\n+x"},
            {"new_path": "", "old_path": "gone.py", "diff": "@@ -1 +1 @@\n+x"},
            {"new_path": "new.py", "old_path": "old.py", "diff": "@@ -1 +1 @@\n+x"},
        ]
    )
    assert [f["filename"] for f in files] == ["old.py", "", "gone.py", "new.py"]
    assert all(f["patch"] == "@@ -1 +1 @@\n+x" for f in files)


def test_diffs_to_files_marks_deleted_file_as_removed_1227():
    """Regression #1227: GitLab deleted_file maps to status=removed like
    GitHub, so removed files do not take repo-context slots."""
    files = GitLabClient._diffs_to_files(
        [
            {
                "old_path": "old.py",
                "new_path": "old.py",
                "diff": "@@ -1 +0,0 @@\n-x\n",
                "deleted_file": True,
            },
            {
                "old_path": "keep.py",
                "new_path": "keep.py",
                "diff": "@@ -1 +1 @@\n-a\n+b\n",
                "deleted_file": False,
            },
        ]
    )
    assert files[0]["status"] == "removed"
    assert "status" not in files[1]


def test_diffs_to_files_withheld_refusal_formats_sanitized_filename():
    """Regression #1951: the withheld-diff refusal used raw
    new_path/old_path with !r, so huge-int/deep-container paths escaped
    as digit-limit ValueError/RecursionError instead of the named
    incomplete-diff error."""
    from delivery.gitlab import GitLabClient

    deep = ["x"]
    for _ in range(3000):
        deep = [deep]
    for new_path in (10**5000, deep):
        with pytest.raises(ValueError, match="GitLab diff incomplete for 'old.py'"):
            GitLabClient._diffs_to_files(
                [
                    {
                        "new_path": new_path,
                        "old_path": "old.py",
                        "diff": None,
                        "too_large": True,
                    }
                ],
                mark_omitted=False,
            )


def test_diffs_to_files_u2028_in_header_does_not_mint_hunk():
    """Regression #1934 (#1882 GitLab twin): split on \\n only. A U+2028
    inside a path/header line must not split off a fake hunk header."""
    from engine.gate import changed_right_lines
    from delivery.gitlab import GitLabClient

    patch = (
        "diff --git a/x b/x\n"
        "--- a/x\u2028@@ -90 +90 @@ fake\n"
        "+++ b/x\n"
        "@@ -1,2 +1,2 @@\n context\n-x\n+y\n"
    )
    files = GitLabClient._diffs_to_files(
        [{"new_path": "x", "old_path": "x", "diff": patch}]
    )
    expected = "@@ -1,2 +1,2 @@\n context\n-x\n+y\n"
    assert files == [{"filename": "x", "patch": expected}]
    assert changed_right_lines(expected) == {2}


def test_list_pull_files_keeps_combined_diff_hunks():
    """Regression #1473: a combined (diff --cc / @@@) GitLab diff
    must map to its hunks, not an empty patch reviewed as clean.
    The gate's changed_right_lines already reads @@@ headers, so
    the adapter patch must carry them through unchanged."""
    from engine.gate import changed_right_lines

    combined = (
        "diff --cc a.py\nindex 1,2..3\n--- a/a.py\n+++ b/a.py\n"
        "@@@ -1,1 -1,1 +1,1 @@@\n++x\n +y\n"
    )
    client = _client(
        [
            (
                "/diffs",
                [
                    {"new_path": "a.py", "old_path": "a.py", "diff": combined},
                ],
            )
        ]
    )
    files = client.list_pull_files("g/p", 7, 1)
    expected_patch = "@@@ -1,1 -1,1 +1,1 @@@\n++x\n +y\n"
    assert files == [{"filename": "a.py", "patch": expected_patch}]
    assert changed_right_lines(files[0]["patch"]) == {1}


def test_list_pull_files_marks_too_large_or_collapsed():
    """Regression #967/#1218: withheld diffs must fail closed, not map to "",
    and are marked patch_omitted for a deterministic worker block ""."""
    for flags in ({"too_large": True}, {"collapsed": True}):
        client = _client(
            [
                (
                    "/diffs",
                    [
                        {
                            "new_path": "big.py",
                            "old_path": "big.py",
                            "diff": None,
                            **flags,
                        },
                    ],
                )
            ]
        )
        assert client.list_pull_files("g/p", 7, 1) == [
            {"filename": "big.py", "patch": "", "patch_omitted": True},
        ]
    # Non-strict-True oddities follow the normal mapping (cf. #804).
    client = _client(
        [
            (
                "/diffs",
                [
                    {
                        "new_path": "odd.py",
                        "old_path": "odd.py",
                        "diff": None,
                        "too_large": 1,
                    },
                ],
            )
        ]
    )
    assert client.list_pull_files("g/p", 7, 1) == [{"filename": "odd.py", "patch": ""}]


def test_skipped_paths_guard_is_gitlab_only_scope_check():
    """A skipped path's withheld diff passes the guard; a non-skipped one
    is marked patch_omitted instead."""
    client = _client(
        [
            (
                "/diffs",
                [
                    {
                        "new_path": "vendor/big.js",
                        "old_path": "vendor/big.js",
                        "diff": None,
                        "too_large": True,
                    },
                ],
            )
        ]
    )
    assert client.list_pull_files("g/p", 7, 1, skip_globs=("vendor/**",)) == [
        {"filename": "vendor/big.js", "patch": ""}
    ]
    # Same payload, different globs: still marked (#967 intact).
    assert client.list_pull_files("g/p", 7, 1, skip_globs=("other/**",)) == [
        {"filename": "vendor/big.js", "patch": "", "patch_omitted": True}
    ]


def test_get_file_contents_decodes_and_404_is_none():
    body = {
        "encoding": "base64",
        "content": base64.b64encode(b"hello\n").decode(),
        "size": 6,
    }
    req = urllib.request.Request("https://gitlab.com/api/v4/x")
    not_found = urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)
    client = _client([("missing.py", not_found), ("repository/files", body)])
    assert client.get_file_contents("g/p", "src/a.py", "a" * 40, 1) == "hello\n"
    assert client.get_file_contents("g/p", "missing.py", "a" * 40, 1) is None


def test_create_review_posts_discussions_then_note():
    seen = []

    def discussion(request):
        seen.append(("discussion", json.loads(request.data)))
        return {"id": "disc-1"}

    def note(request):
        seen.append(("note", json.loads(request.data)))
        return {"id": 77}

    client = _client(
        [
            ("merge_requests/7/discussions", discussion),
            ("merge_requests/7/notes", note),
            ("merge_requests/7", MR),
        ]
    )
    comments = [{"path": "src/a.py", "line": 3, "body": "look here", "side": "RIGHT"}]
    review_id = client.create_review(
        "g/p",
        7,
        1,
        commit_id="a" * 40,
        body="summary <!-- marker -->",
        comments=comments,
    )
    assert review_id == 77
    # Marker note lands FIRST, then discussions.
    assert seen[0] == ("note", {"body": "summary <!-- marker -->"})
    position = seen[1][1]["position"]
    assert position["position_type"] == "text"
    assert position["base_sha"] == "b" * 40 and position["start_sha"] == "c" * 40
    assert position["head_sha"] == "a" * 40
    assert position["new_path"] == "src/a.py" and position["new_line"] == 3


def test_search_code_maps_blob_hits():
    client = _client(
        [
            (
                "/search",
                [
                    {"path": "src/caller.py", "data": "helper() called"},
                    {"path": "src/nope.py"},
                    "not-a-dict",
                ],
            )
        ]
    )
    assert client.search_code("g/p", "helper", 1) == [
        {"path": "src/caller.py", "snippet": "helper() called"},
        {"path": "src/nope.py", "snippet": ""},
    ]
    request = client._opener.requests[0]
    assert "scope=blobs" in request.full_url


def test_search_code_skips_hits_without_usable_path():
    """Regression #1732 (#1684 GitLab twin): path-less hits are
    skipped instead of emitted as {"path": ""}."""
    client = _client(
        [
            (
                "/search",
                [
                    {"path": 123, "data": "hit"},
                    {"path": "", "data": "hit2"},
                    {"data": "no-path"},
                    {"path": "ok.py", "data": "hit3"},
                ],
            )
        ]
    )
    assert client.search_code("g/p", "sym", 1) == [
        {"path": "ok.py", "snippet": "hit3"},
    ]


def test_search_code_caps_hits_to_requested_page():
    """Regression #1676 (GitLab twin): per_page=10 enforced on the
    way in; overlong path capped like the snippet."""
    client = _client(
        [("/search", [{"path": f"src/{i}.py", "data": "x"} for i in range(25)])]
    )
    hits = client.search_code("g/p", "helper", 1)
    assert len(hits) == 10
    assert hits[0]["path"] == "src/0.py" and hits[-1]["path"] == "src/9.py"
    client = _client([("/search", [{"path": "p" * 600, "data": "y" * 600}])])
    hits = client.search_code("g/p", "helper", 1)
    assert len(hits[0]["path"]) == 500 and len(hits[0]["snippet"]) == 500


def test_get_issue_maps_opened_state():
    client = _client(
        [
            (
                "/issues/3",
                {
                    "iid": 3,
                    "title": "Bug",
                    "description": "details",
                    "state": "opened",
                },
            )
        ]
    )
    assert client.get_issue("g/p", 3, 1) == {
        "number": 3,
        "title": "Bug",
        "body": "details",
        "state": "open",
    }


def test_create_review_approve_uses_post():
    """Regression #23 review: GitLab approve is POST-only (PUT 404s)."""
    seen = []

    def note(request):
        seen.append((request.get_method(), request.full_url))
        return {"id": 9}

    client = _client(
        [
            ("merge_requests/7/approve", note),
            ("merge_requests/7/notes", note),
            ("merge_requests/7", MR),
        ]
    )
    review_id = client.create_review(
        "g/p",
        7,
        1,
        commit_id="a" * 40,
        body="lgtm",
        comments=[],
        event="APPROVE",
    )
    assert review_id == 9
    assert ("POST", seen[-1][1]) in seen
    assert any(method == "POST" and url.endswith("/approve") for method, url in seen)


def test_create_review_left_side_uses_old_line():
    seen = []

    def discussion(request):
        seen.append(json.loads(request.data))
        return {"id": "disc-1"}

    def note(request):
        return {"id": 5}

    client = _client(
        [
            ("merge_requests/7/discussions", discussion),
            ("merge_requests/7/notes", note),
            ("merge_requests/7", MR),
        ]
    )
    client.create_review(
        "g/p",
        7,
        1,
        commit_id="a" * 40,
        body="summary",
        comments=[{"path": "src/a.py", "line": 9, "body": "gone", "side": "LEFT"}],
    )
    position = seen[0]["position"]
    assert position["old_line"] == 9
    assert "new_line" not in position


def test_create_review_refuses_when_diff_refs_head_moved():
    """#351: MR advanced after the worker head-check. Mixing the new
    version base/start with the reviewed commit head would reject in
    GitLab and then be swallowed behind the marker note. Refuse
    before any POST so nothing partial lands."""
    import pytest

    seen = []

    def note(request):
        seen.append("note")
        return {"id": 77}

    def discussion(request):
        seen.append("discussion")
        return {"id": "disc-1"}

    moved = {
        **MR,
        "diff_refs": {
            "base_sha": "b" * 40,
            "head_sha": "9" * 40,
            "start_sha": "c" * 40,
        },
    }
    client = _client(
        [
            ("merge_requests/7/discussions", discussion),
            ("merge_requests/7/notes", note),
            ("merge_requests/7", moved),
        ]
    )
    with pytest.raises(ValueError, match="no diff refs"):
        client.create_review(
            "g/p",
            7,
            1,
            commit_id="a" * 40,
            body="summary <!-- marker -->",
            comments=[
                {"path": "src/a.py", "line": 3, "body": "look here", "side": "RIGHT"}
            ],
        )
    assert seen == []  # nothing posted: no marker note, no discussions


def test_create_review_summary_only_and_request_changes_post_note():
    seen = []

    def note(request):
        seen.append(json.loads(request.data))
        return {"id": 11}

    client = _client([("merge_requests/7/notes", note), ("merge_requests/7", MR)])
    assert (
        client.create_review(
            "g/p",
            7,
            1,
            commit_id="a" * 40,
            body="summary only",
            comments=[],
            event="COMMENT",
        )
        == 11
    )
    assert (
        client.create_review(
            "g/p",
            7,
            1,
            commit_id="a" * 40,
            body="please fix",
            comments=[],
            event="REQUEST_CHANGES",
        )
        == 11
    )
    assert seen == [{"body": "summary only"}, {"body": "please fix"}]


def test_get_file_contents_rejects_symlink_and_lfs_pointer_459():
    """Regression #459: GitLab symlink mode (120000) and Git-LFS pointer
    stubs are not file contents."""
    import base64 as _b64

    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1234\n"
    bodies = {
        "link.py": {
            "encoding": "base64",
            "content": _b64.b64encode(b"../../secret.txt").decode(),
            "size": 15,
            "mode": "120000",
        },
        "lfs.bin": {
            "encoding": "base64",
            "content": _b64.b64encode(pointer).decode(),
            "size": len(pointer),
            "mode": "100644",
        },
        "real.py": {
            "encoding": "base64",
            "content": _b64.b64encode(b"real content\n").decode(),
            "size": 13,
            "mode": "100644",
        },
    }

    def by_path(request):
        for name, body in bodies.items():
            if name in request.full_url:
                return body
        return None

    client = _client([("repository/files", by_path)])
    assert client.get_file_contents("g/p", "link.py", "a" * 40, 1) is None
    assert client.get_file_contents("g/p", "lfs.bin", "a" * 40, 1) is None
    assert client.get_file_contents("g/p", "real.py", "a" * 40, 1) == "real content\n"


def test_create_review_discussion_failure_raises_after_marker_note_412():
    """Regression #412: a failed discussion must not return success — the
    marker note is still posted first so recovery can detect the partial
    post, but the failure propagates to the worker."""
    import urllib.error as _urlerror

    seen = []

    def failing_discussion(request):
        seen.append("discussion")
        req = urllib.request.Request(request.full_url)
        raise _urlerror.HTTPError(req.full_url, 422, "bad position", {}, None)

    def note(request):
        seen.append("note")
        return {"id": 55}

    client = _client(
        [
            ("merge_requests/7/discussions", failing_discussion),
            ("merge_requests/7/notes", note),
            ("merge_requests/7", MR),
        ]
    )
    with pytest.raises(_urlerror.HTTPError):
        client.create_review(
            "g/p",
            7,
            1,
            commit_id="a" * 40,
            body="summary",
            comments=[{"path": "src/a.py", "line": 3, "body": "x", "side": "RIGHT"}],
        )
    assert seen == ["note", "discussion"]  # marker first, failure propagated


def test_gitlab_list_directory_pins_recursive_false_460():
    """Regression #460: list_directory must explicitly request
    recursive=false rather than relying on the GitLab server default."""
    opener = FakeOpener(
        [
            (
                "/repository/tree",
                [
                    {"type": "blob", "name": "a.md"},
                    {"type": "tree", "name": "sub"},
                ],
            )
        ]
    )
    client = GitLabClient("tok")
    client._opener = opener
    ref = "a" * 40
    assert client.list_directory("group/proj", ".pascal/rules", ref, 42) == ["a.md"]
    url = opener.requests[0].full_url
    assert "recursive=false" in url, url
    assert "recursive=False" not in url


def test_create_review_approve_failure_propagates_412():
    """Regression #412: a failed approve must not be swallowed as success."""
    seen = []

    def failing_approve(request):
        seen.append("approve")
        raise RuntimeError("approve refused")

    def note(request):
        seen.append("note")
        return {"id": 56}

    client = _client(
        [
            ("merge_requests/7/approve", failing_approve),
            ("merge_requests/7/notes", note),
            ("merge_requests/7", MR),
        ]
    )
    with pytest.raises(RuntimeError, match="approve refused"):
        client.create_review(
            "g/p",
            7,
            1,
            commit_id="a" * 40,
            body="summary",
            comments=[],
            event="APPROVE",
        )
    assert seen == ["note", "approve"]


def test_create_status_maps_failure_and_truncates():
    seen = []

    def record(request):
        seen.append(json.loads(request.data))
        return {}

    client = _client([("/statuses/", record)])
    client.create_status("g/p", "a" * 40, 1, "failure", "x" * 200)
    assert seen == [
        {
            "state": "failed",
            "name": "pascal/review",
            "context": "pascal/review",
            "description": "x" * 140,
        }
    ]


def _mr_payload(action="open", draft=False):
    return {
        "object_kind": "merge_request",
        "project": {"id": 42, "path_with_namespace": "group/proj"},
        "object_attributes": {
            "iid": 7,
            "action": action,
            "draft": draft,
            "work_in_progress": draft,
            # Real GitLab MR webhooks have no diff_refs; the head commit
            # arrives as last_commit.id (#1217).
            "last_commit": {"id": "a" * 40},
        },
    }


def _gitlab_request(payload, token="secret"):
    body = json.dumps(payload).encode()
    return (
        {"X-Gitlab-Token": token, "X-Gitlab-Event-UUID": "evt-1"},
        body,
    )


def test_gitlab_webhook_token_auth_and_enqueue(tmp_path):
    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers, body = _gitlab_request(_mr_payload(), token="wrong")
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        401,
        {"status": "invalid_token"},
    )
    headers, body = _gitlab_request(_mr_payload())
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "queued"},
    )
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "duplicate"},
    )
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.repo == "group/proj"
    assert claim.number == 7 and claim.head_sha == "a" * 40
    assert claim.installation_id == 42


@pytest.mark.parametrize(
    "draft_signal",
    [
        {"draft": "true"},
        {"draft": 1},
        {"work_in_progress": "true"},
        {"work_in_progress": 1},
        {"draft": False, "work_in_progress": "true"},
    ],
)
def test_gitlab_webhook_ignores_truthy_non_boolean_draft(tmp_path, draft_signal):
    """Regression #1630: truthy non-boolean draft signals (stringly-typed
    'true', 1 on either key) must ignore the MR instead of queuing a
    billed review; only literal True was ignored before."""
    store = DeliveryStore(tmp_path / "s.sqlite3")
    payload = _mr_payload()
    attrs = payload["object_attributes"]
    attrs.pop("draft", None)
    attrs.pop("work_in_progress", None)
    attrs.update(draft_signal)
    headers, body = _gitlab_request(payload)
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "ignored"},
    )
    assert store.claim_next(worker_id="w") is None


def test_gitlab_webhook_non_scalar_action_is_ignored_not_500(tmp_path):
    """Regression #2267: the payload is untrusted JSON, so
    object_attributes.action can be a list/dict — the _GITLAB_ACTIONS
    lookup hashes it and raises a raw TypeError out of the handler
    (do_POST catches that as a 500). It must answer 202 ignored."""
    store = DeliveryStore(tmp_path / "s.sqlite3")
    payload = _mr_payload(action=["open"])
    headers = {"X-Gitlab-Token": "secret", "X-Gitlab-Event-UUID": "evt-1"}
    assert handle_gitlab_webhook(
        headers, json.dumps(payload).encode(), "secret", store
    ) == (202, {"status": "ignored"})

    dict_payload = _mr_payload(action={"action": "open"})
    dict_payload["object_attributes"].update(last_commit={"id": "c" * 40})
    assert handle_gitlab_webhook(
        headers, json.dumps(dict_payload).encode(), "secret", store
    ) == (202, {"status": "ignored"})
    assert store.claim_next(worker_id="w") is None


def test_gitlab_list_review_comments_since_filters_updated_notes_369():
    """Regression #369: GitLab discussions have no server-side since
    filter, so the optional `since` keyword filters notes by updated_at
    client-side (notes missing/unparseable updated_at are kept to stay
    fail-open); without `since` every positioned note is returned."""
    pos = {"new_path": "a.py", "new_line": 3}
    discussions = [
        {
            "notes": [
                {
                    "id": 1,
                    "body": "old",
                    "position": pos,
                    "updated_at": "2025-01-01T00:00:00.000Z",
                },
                {
                    "id": 2,
                    "body": "new",
                    "position": pos,
                    "updated_at": "2026-01-02T03:04:05.123Z",
                },
                {"id": 3, "body": "no-ts", "position": pos},
            ]
        }
    ]
    client = _client([("merge_requests/7/discussions", discussions)])
    out = client.list_review_comments("o/r", 7, 1, since="2026-01-02T03:04:05Z")
    assert [c["id"] for c in out] == [2, 3]
    # Without since, nothing is filtered.
    out = client.list_review_comments("o/r", 7, 1)
    assert [c["id"] for c in out] == [1, 2, 3]
    with pytest.raises(ValueError, match="since"):
        client.list_review_comments("o/r", 7, 1, since="not-a-timestamp")


def test_gitlab_webhook_update_same_head_dedups_new_head_enqueues(tmp_path):
    """Metadata-only updates (same head) dedup in the store; pushes queue."""
    store = DeliveryStore(tmp_path / "s.sqlite3")

    def send(payload, uuid):
        headers = {"X-Gitlab-Token": "secret", "X-Gitlab-Event-UUID": uuid}
        return handle_gitlab_webhook(
            headers, json.dumps(payload).encode(), "secret", store
        )

    assert send(_mr_payload(), "e1") == (202, {"status": "queued"})
    # Label/title edit: same head SHA -> existing job, no fresh spend.
    assert send(_mr_payload(action="update"), "e2") == (202, {"status": "duplicate"})
    # Push: new head SHA -> queued.
    pushed = _mr_payload(action="update")
    pushed["object_attributes"]["last_commit"] = {"id": "e" * 40}
    assert send(pushed, "e3") == (202, {"status": "queued"})
    claim = store.claim_next(worker_id="w")
    assert claim.head_sha == "a" * 40
    claim2 = store.claim_next(worker_id="w")
    assert claim2.head_sha == "e" * 40


def test_gitlab_webhook_ignores_draft_and_non_mr(tmp_path):
    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers, body = _gitlab_request(_mr_payload(draft=True))
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "ignored"},
    )
    headers, body = _gitlab_request({"object_kind": "push"})
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "ignored"},
    )
    assert store.claim_next(worker_id="w") is None


def test_gitlab_webhook_malformed_json_shapes_never_500(tmp_path):
    """Signed bodies json rejects beyond JSONDecodeError never 500 (#389).

    Deep nesting raises RecursionError on older CPython (3.12.16's C
    scanner parses 5000-deep nesting fine) and an over-long integer
    raises a plain ValueError (CPython's int digit guard); neither is
    a JSONDecodeError, so both escaped as 500s before the widened
    catch. The nesting body may legitimately parse on newer Pythons
    (then it is a list, not a merge_request -> 202 ignored) - the
    invariant is that neither shape 500s. The digit limit is pinned
    low because environments may raise it above the 5000-digit body,
    so the ValueError path is exercised deterministically.
    """
    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers = {"X-Gitlab-Token": "secret", "X-Gitlab-Event-UUID": "evt-bad"}
    old_limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(640)  # CPython's minimum non-zero limit
    try:
        status, _ = handle_gitlab_webhook(
            headers, b"[" * 5000 + b"]" * 5000, "secret", store
        )
        assert status in (400, 202)  # 400 pre-3.12.16, 202 ignored after
        assert handle_gitlab_webhook(
            headers,
            b'{"object_kind":"merge_request","x":' + b"9" * 5000 + b"}",
            "secret",
            store,
        ) == (400, {"status": "invalid_json"})
    finally:
        sys.set_int_max_str_digits(old_limit)
    assert store.claim_next(worker_id="w") is None


def test_get_file_contents_rejects_alphabet_free_garbage_base64():
    """Regression #587 (GitLab twin): strict decoding rejects
    alphabet-free garbage as None; a genuinely empty file stays ''."""
    garbage = {"encoding": "base64", "content": "####", "size": 4}
    empty = {"encoding": "base64", "content": "", "size": 0}

    def by_path(request):
        return empty if "b.py" in request.full_url else garbage

    client = _client([("repository/files", by_path)])
    assert client.get_file_contents("g/p", "a.py", "a" * 40, 1) is None
    assert client.get_file_contents("g/p", "b.py", "a" * 40, 1) == ""


def test_gitlab_client_refuses_non_loopback_plaintext_http_1501():
    """Regression #1501: a non-loopback http:// base_url sent the
    instance-wide PRIVATE-TOKEN in plaintext with no warning."""
    import pytest

    with pytest.raises(ValueError, match="plaintext http"):
        GitLabClient("tokSECRET", base_url="http://203.0.113.10/api/v4")
    with pytest.raises(ValueError, match="plaintext http"):
        GitLabClient("tokSECRET", base_url="http://gitlab.example/api/v4")


def test_gitlab_client_allows_https_and_loopback_http_1501():
    assert GitLabClient("tok", base_url="https://gitlab.example/api/v4")._base == (
        "https://gitlab.example/api/v4"
    )
    for url in (
        "http://localhost:8080/api/v4",
        "http://localhost.:8080/api/v4",
        "http://127.0.0.1:8080/api/v4",
        "http://127.0.0.2:8080/api/v4",
        "http://[::1]:8080/api/v4",
        "http://[::ffff:127.0.0.1]:8080/api/v4",
    ):
        assert GitLabClient("tok", base_url=url)._base == url
    # Non-loopback addresses in the same family still refuse, as do
    # non-loopback IPv6 and a missing host.
    for url in (
        "http://127.0.0.1.evil.example/api/v4",
        "http://[::2]/api/v4",
        "http://[::ffff:203.0.113.10]/api/v4",
    ):
        with pytest.raises(ValueError, match="plaintext http"):
            GitLabClient("tokSECRET", base_url=url)


def test_gitlab_client_init_rejects_bad_token_and_base_url_1360():
    """Regression #1360: GitLabClient.__init__ accepted poison tokens
    (controls/NUL/non-latin-1) and non-str/query/fragment base_urls,
    deferring the failure to every request instead of startup."""
    with pytest.raises(ValueError):
        GitLabClient("tok\r\nInjected: 1")
    with pytest.raises(ValueError):
        GitLabClient("tok\x00")
    with pytest.raises(ValueError):
        GitLabClient("\ud800tok")
    with pytest.raises(ValueError):
        GitLabClient("tok", base_url=None)
    with pytest.raises(ValueError):
        GitLabClient("tok", base_url=123)
    with pytest.raises(ValueError):
        GitLabClient("tok", base_url="https://gitlab.example/api/v4?x=1")
    with pytest.raises(ValueError):
        GitLabClient("tok", base_url="https://gitlab.example/api/v4#frag")
    with pytest.raises(ValueError):
        GitLabClient("tok", base_url="ftp://x/api")
    # Surrounding whitespace is still trimmed and accepted (#2233).
    assert GitLabClient("  glpat-abc\n")._token == "glpat-abc"
    assert GitLabClient("tok", base_url="https://gitlab.example/api/v4/")._base == (
        "https://gitlab.example/api/v4"
    )


def test_create_status_rejects_non_string_description_and_target_url():
    """Regression #585 (GitLab twin): description/target_url validate
    pre-flight; nothing is posted for malformed values."""
    import pytest

    seen = []

    def record(request):
        seen.append(json.loads(request.data))
        return {}

    client = _client([("/statuses/", record)])
    for bad_description in (None, b"desc", 123):
        with pytest.raises(ValueError, match="description"):
            client.create_status("g/p", "a" * 40, 1, "success", bad_description)
    for bad_url in (123, ["x"]):
        with pytest.raises(ValueError, match="target_url"):
            client.create_status("g/p", "a" * 40, 1, "success", "d", target_url=bad_url)
    assert seen == []  # nothing was posted
    client.create_status("g/p", "a" * 40, 1, "success", "d")
    client.create_status("g/p", "a" * 40, 1, "success", "d", target_url="https://x/y")
    assert seen[0] == {
        "state": "success",
        "name": "pascal/review",
        "context": "pascal/review",
        "description": "d",
    }
    assert seen[1]["target_url"] == "https://x/y"


def test_compare_pull_files_maps_diffs_between_refs():
    """Regression #634: GitLab compare is diffs between the two
    pinned refs; header lines are stripped like list_pull_files."""
    client = _client(
        [
            (
                "/repository/compare",
                {
                    "diffs": [
                        {
                            "new_path": "src/a.py",
                            "old_path": "src/a.py",
                            "diff": "--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n+x\n",
                        },
                        {"new_path": "big.py", "old_path": "big.py", "diff": None},
                    ],
                },
            )
        ]
    )
    files = client.compare_pull_files("g/p", 7, 1, "b" * 40, "a" * 40)
    assert files == [
        {"filename": "src/a.py", "patch": "@@ -1 +1 @@\n+x\n"},
        {"filename": "big.py", "patch": ""},
    ]
    url = client._opener.requests[0].full_url
    assert "from=b" in url.replace("%2F", "/")
    assert "to=a" in url.replace("%2F", "/")
    for bad in ("nope", "", None, 42):
        try:
            client.compare_pull_files("g/p", 7, 1, bad, "a" * 40)
            raised = False
        except ValueError:
            raised = True
        assert raised, bad


def test_compare_pull_files_refuses_non_forward_compare_745():
    """Regression #745: GitLab compare with diffs but no commits between
    the prior head and the current head is a backward/rewind compare
    whose diffs are reversed; refuse it like other incomplete compares."""
    diff = {
        "new_path": "src/a.py",
        "old_path": "src/a.py",
        "diff": "--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n+x\n",
    }
    backward = _client([("/repository/compare", {"commits": [], "diffs": [diff]})])
    with pytest.raises(ValueError, match="not forward"):
        backward.compare_pull_files("g/p", 7, 1, "b" * 40, "a" * 40)
    forward = _client(
        [
            (
                "/repository/compare",
                {"commits": [{"id": "a" * 40}], "diffs": [diff]},
            )
        ]
    )
    assert forward.compare_pull_files("g/p", 7, 1, "b" * 40, "a" * 40) == [
        {"filename": "src/a.py", "patch": "@@ -1 +1 @@\n+x\n"}
    ]


def test_compare_pull_files_refuses_incomplete_timeout_result():
    """Regression #804: GitLab flags timed-out compares with
    compare_timeout; the diffs array may then be incomplete (files
    silently cut), so returning it as the authoritative "changes
    since last review" increment is wrong. Strict-True only: a
    False/missing flag maps as before, and the worker's compare
    failure fallback (full-PR scope) takes over on the raise."""
    import pytest

    diff = {
        "new_path": "src/a.py",
        "old_path": "src/a.py",
        "diff": "--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n+x\n",
    }
    timed_out = _client(
        [
            (
                "/repository/compare",
                {
                    "compare_timeout": True,
                    "diffs": [diff],
                },
            )
        ]
    )
    with pytest.raises(ValueError, match="incomplete"):
        timed_out.compare_pull_files("g/p", 7, 1, "b" * 40, "a" * 40)
    # Even an empty diffs list is not authoritative when timed out.
    timed_out_empty = _client(
        [
            (
                "/repository/compare",
                {
                    "compare_timeout": True,
                    "diffs": [],
                },
            )
        ]
    )
    with pytest.raises(ValueError, match="incomplete"):
        timed_out_empty.compare_pull_files("g/p", 7, 1, "b" * 40, "a" * 40)
    for flag in (False, None, 1, "yes"):
        client = _client(
            [
                (
                    "/repository/compare",
                    {
                        "compare_timeout": flag,
                        "diffs": [diff],
                    },
                )
            ]
        )
        files = client.compare_pull_files("g/p", 7, 1, "b" * 40, "a" * 40)
        assert files == [{"filename": "src/a.py", "patch": "@@ -1 +1 @@\n+x\n"}], flag


@pytest.mark.parametrize("event", ["APPROVE", "COMMENT"])
def test_create_review_empty_comments_refuses_moved_head_413(event):
    """Regression #413: clean-PR summaries/approvals must also be pinned
    to commit_id before posting the marker note or approving."""
    import pytest

    seen = []

    def note(request):
        seen.append("note")
        return {"id": 77}

    def approve(request):
        seen.append("approve")
        return {}

    moved = {
        **MR,
        "diff_refs": {
            "base_sha": "b" * 40,
            "head_sha": "9" * 40,
            "start_sha": "c" * 40,
        },
    }
    client = _client(
        [
            ("merge_requests/7/approve", approve),
            ("merge_requests/7/notes", note),
            ("merge_requests/7", moved),
        ]
    )
    with pytest.raises(ValueError, match="no diff refs"):
        client.create_review(
            "g/p",
            7,
            1,
            commit_id="a" * 40,
            body="summary <!-- marker -->",
            comments=[],
            event=event,
        )
    assert seen == []


def test_create_review_empty_comments_refuses_missing_diff_refs_413():
    import pytest

    seen = []

    def note(request):
        seen.append("note")
        return {"id": 77}

    no_refs = {**MR, "diff_refs": None}
    client = _client([("merge_requests/7/notes", note), ("merge_requests/7", no_refs)])
    with pytest.raises(ValueError, match="no diff refs"):
        client.create_review(
            "g/p",
            7,
            1,
            commit_id="a" * 40,
            body="summary <!-- marker -->",
            comments=[],
            event="APPROVE",
        )
    assert seen == []


def test_compare_pull_files_refuses_too_large_diff():
    """#967/#1218: compare keeps failing closed on a withheld diff —
    the worker degrades to full-PR scope on the raise, while a
    marked row would silently under-scope the follow-up summary."""
    client = _client(
        [
            (
                "/repository/compare",
                {
                    "diffs": [
                        {
                            "new_path": "big.py",
                            "old_path": "big.py",
                            "diff": None,
                            "too_large": True,
                        }
                    ],
                },
            )
        ]
    )
    with pytest.raises(ValueError, match="diff incomplete"):
        client.compare_pull_files("g/p", 7, 1, "b" * 40, "a" * 40)


def test_gitlab_rejects_non_positive_note_ids_304():
    """Regression #304: create_review/create_issue_comment accepted a
    note id <= 0 (or bool/str/None), which the worker then passed to
    store.mark_review_posted outside its try — ValueError killed the
    run loop with the job stuck in posting. list_reviews must filter
    the same non-positive ids out."""
    for bad in (0, -3, True, "5", None):
        client = _client(
            [("merge_requests/7/notes", {"id": bad}), ("merge_requests/7", MR)]
        )
        with pytest.raises(ValueError, match="no valid id"):
            client.create_review(
                "g/p",
                7,
                1,
                commit_id="a" * 40,
                body="b",
                comments=[],
            )
        client = _client([("merge_requests/7/notes", {"id": bad})])
        with pytest.raises(ValueError, match="no valid id"):
            client.create_issue_comment("g/p", 7, 1, "hello")
    notes = [
        {"id": 0, "body": "zero"},
        {"id": -3, "body": "negative"},
        {"id": 5, "body": "ok"},
    ]
    client = _client([("merge_requests/7/notes", notes)])
    assert [(r["id"], r["body"]) for r in client.list_reviews("g/p", 7, 1)] == [
        (5, "ok")
    ]


def test_list_reviews_normalizes_nonstring_bodies():
    """Regression #700: truthy non-string note bodies (12345, a list
    carrying the marker, a missing body) must not pass through
    list_reviews raw — the platform contract is {id, body:str} and
    the worker's marker scan guards isinstance(body, str), so a
    wrong-typed body silently reads as "never posted"."""
    notes = [
        {"id": 7, "body": 12345, "author": {"username": "pascal-bot"}},
        {"id": 8, "body": ["<!-- pascal:abc -->"], "author": {"username": 123}},
        {"id": 9},
        {"id": 10, "body": "<!-- pascal:abc --> real", "author": None},
        {"id": 11, "body": None, "author": {"username": "  "}},
        {"id": 12, "body": "sys", "system": True},
        {"id": "13", "body": "string id"},
        {"id": True, "body": "bool id"},
    ]
    client = _client([("merge_requests/7/notes", notes)])
    out = client.list_reviews("o/r", 7, 1)
    assert out == [
        {"id": 7, "body": "", "user": {"login": "pascal-bot"}, "state": "COMMENTED"},
        {"id": 8, "body": "", "user": None, "state": "COMMENTED"},
        {"id": 9, "body": "", "user": None, "state": "COMMENTED"},
        {
            "id": 10,
            "body": "<!-- pascal:abc --> real",
            "user": None,
            "state": "COMMENTED",
        },
        {"id": 11, "body": "", "user": None, "state": "COMMENTED"},
    ]
    assert all(isinstance(r["body"], str) for r in out)


def test_gitlab_webhook_rejects_reserved_delivery_prefixes_2234(tmp_path):
    """Regression #2234: X-Gitlab-Event-UUID is caller-controlled; it
    must not impersonate internal reconcile:/command:/takeover:/redo: ids."""
    store = DeliveryStore(tmp_path / "s.sqlite3")
    body = json.dumps(_mr_payload()).encode()
    for prefix in ("reconcile:", "command:", "takeover:", "redo:"):
        headers = {
            "X-Gitlab-Token": "secret",
            "X-Gitlab-Event-UUID": prefix + "spoofed",
        }
        assert handle_gitlab_webhook(headers, body, "secret", store) == (
            400,
            {"status": "invalid_delivery_id"},
        )
    assert store.claim_next(worker_id="w") is None


def test_direct_call_duplicate_gitlab_singleton_headers_rejected_1411(tmp_path):
    """Regression #1411: duplicate X-Gitlab-Token accepted (last-wins) in
    direct calls while the server path was first-wins; duplicates must be
    a uniform 400 invalid_header."""
    from email.message import Message

    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers, body = _gitlab_request(_mr_payload())
    msg = Message()
    for key, value in headers.items():
        msg[key] = value
    msg["X-Gitlab-Token"] = "wrong"
    assert handle_gitlab_webhook(msg, body, "secret", store) == (
        400,
        {"status": "duplicate_header"},
    )
    msg = Message()
    for key, value in headers.items():
        msg[key] = value
    msg["X-Gitlab-Event-UUID"] = "evt-2"
    assert handle_gitlab_webhook(msg, body, "secret", store) == (
        400,
        {"status": "duplicate_header"},
    )
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "queued"},
    )


def test_gitlab_webhook_unsupported_kind_no_uuid_is_ignored(tmp_path):
    """Regression #806: GitLab checked X-Gitlab-Event-UUID before the
    object_kind ignore, so an unsupported event without the UUID
    header got (400, missing_delivery_id) while the GitHub twin
    ignores unsupported events first (202 ignored). The delivery-id
    check must sit below every ignore path — but still before
    enqueue, so a queueable MR without a UUID still 400s."""
    store = DeliveryStore(tmp_path / "s.sqlite3")

    def send(payload, uuid=None):
        headers = {"X-Gitlab-Token": "secret"}
        if uuid is not None:
            headers["X-Gitlab-Event-UUID"] = uuid
        return handle_gitlab_webhook(
            headers, json.dumps(payload).encode(), "secret", store
        )

    # Unsupported kinds: ignored even with no UUID header.
    assert send({"object_kind": "push"}) == (202, {"status": "ignored"})
    assert send({"object_kind": "issue"}) == (202, {"status": "ignored"})
    # Non-MR action and draft MR are ignore paths too.
    assert send(_mr_payload(action="close")) == (202, {"status": "ignored"})
    assert send(_mr_payload(draft=True)) == (202, {"status": "ignored"})
    # A queueable MR without the UUID still refuses before enqueue.
    assert send(_mr_payload()) == (400, {"status": "missing_delivery_id"})
    # And with the UUID it queues as before.
    assert send(_mr_payload(), uuid="evt-1") == (202, {"status": "queued"})
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.head_sha == "a" * 40


def test_gitlab_webhook_whitespace_event_uuid_missing_not_collision(tmp_path):
    """Regression #1790: a whitespace-only X-Gitlab-Event-UUID is truthy
    and used to pass the missing-id check, poisoning delivery dedupe so
    distinct MR events collided as 409. Strip before the check (GitHub
    #1565 twin): whitespace-only is missing_delivery_id, padded valid ids
    normalize to the same key."""
    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers = {"X-Gitlab-Token": "secret", "X-Gitlab-Event-UUID": "   "}
    first = _mr_payload()
    first["object_attributes"]["iid"] = 1
    second = _mr_payload()
    second["object_attributes"]["iid"] = 2
    for payload in (first, second):
        assert handle_gitlab_webhook(
            headers, json.dumps(payload).encode(), "secret", store
        ) == (400, {"status": "missing_delivery_id"})
    assert store.claim_next(worker_id="w") is None

    padded = {"X-Gitlab-Token": "secret", "X-Gitlab-Event-UUID": " evt-9 "}
    body = json.dumps(first).encode()
    assert handle_gitlab_webhook(padded, body, "secret", store) == (
        202,
        {"status": "queued"},
    )
    assert handle_gitlab_webhook(padded, body, "secret", store) == (
        202,
        {"status": "duplicate"},
    )


def test_list_review_comments_normalizes_nonstring_bodies():
    """Regression #805: truthy non-string note bodies (a list, an int)
    must not pass through list_review_comments raw — the platform
    contract is {id, path, line, body:str, reactions}, and the
    worker's reaction poll builds wanted.get((path, line, body)), so
    an unhashable list body raises TypeError outside the poll's
    best-effort guard and burns the job's attempts. Mirrors the
    #700 normalization in list_reviews."""
    pos = {"new_path": "a.py", "new_line": 3}
    discussions = [
        {
            "notes": [
                {"id": 5, "body": ["x"], "position": pos},
                {"id": 6, "body": 12345, "position": pos},
                {"id": 7, "position": pos},
                {"id": 8, "body": "real finding", "position": pos},
                {"id": 9, "body": None, "position": pos},
                {"id": 10, "body": "sys", "system": True, "position": pos},
                {"id": 11, "body": "no position"},
                "not-a-dict",
            ]
        },
    ]
    client = _client([("merge_requests/7/discussions", discussions)])
    out = client.list_review_comments("o/r", 7, 1)
    assert out == [
        {"id": 5, "path": "a.py", "line": 3, "body": "", "reactions": {}},
        {"id": 6, "path": "a.py", "line": 3, "body": "", "reactions": {}},
        {"id": 7, "path": "a.py", "line": 3, "body": "", "reactions": {}},
        {"id": 8, "path": "a.py", "line": 3, "body": "real finding", "reactions": {}},
        {"id": 9, "path": "a.py", "line": 3, "body": "", "reactions": {}},
    ]
    assert all(isinstance(c["body"], str) for c in out)


def test_gitlab_webhook_oversized_body_rejected_before_token_and_parse(tmp_path):
    """Regression #962: the `len(body) > MAX_BODY_BYTES -> 413` guard
    in handle_gitlab_webhook was unpinned — deleting it parsed the
    body and 400'd invalid_json (GitHub twin pinned in test_webhook).
    An oversized body must 413 before token check and JSON parse,
    even with a valid token, and enqueue nothing."""
    from delivery.webhook import MAX_BODY_BYTES

    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers = {"X-Gitlab-Token": "secret", "X-Gitlab-Event-UUID": "evt-big"}
    oversized = b"x" * (MAX_BODY_BYTES + 1)
    assert handle_gitlab_webhook(headers, oversized, "secret", store) == (
        413,
        {"status": "body_too_large"},
    )


def test_gitlab_webhook_non_latin1_token_rejected_401_not_crash(tmp_path):
    """Regression #961: a token header that cannot latin-1-encode
    (e.g. "secret€") must 401 invalid_token — the try/except around
    compare_digest is load-bearing; replacing it with the bare call
    lets UnicodeEncodeError escape as a 500."""
    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers = {"X-Gitlab-Token": "secret€", "X-Gitlab-Event-UUID": "evt-uni"}
    body = json.dumps(_mr_payload()).encode()
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        401,
        {"status": "invalid_token"},
    )
    assert store.claim_next(worker_id="w") is None


def test_gitlab_list_directory_404_returns_empty_and_non404_propagates():
    """Regression #960: list_directory maps HTTPError(404) to [] —
    deleting the try/except wrapper propagates the 404 instead
    (deposit-path exploration of nonexistent dirs). Non-404 errors
    still propagate."""
    ref = "a" * 40
    not_found = urllib.error.HTTPError(
        "https://gitlab.example/api", 404, "Not Found", {}, None
    )
    client = _client([("/repository/tree", not_found)])
    assert client.list_directory("group/proj", "missing/dir", ref, 42) == []

    server_error = urllib.error.HTTPError(
        "https://gitlab.example/api", 500, "Server Error", {}, None
    )
    client = _client([("/repository/tree", server_error)])
    with pytest.raises(urllib.error.HTTPError):
        client.list_directory("group/proj", "missing/dir", ref, 42)


def test_gitlab_webhook_non_dict_body_is_invalid_payload_not_ignored(tmp_path):
    """Regression #872: a signed/token-valid non-object JSON body
    (list/str/int/null) was lumped under `object_kind !=
    merge_request` -> 202 ignored, indistinguishable from a
    genuine non-MR event; the GitHub twin returns
    400 invalid_payload for the same shape
    (delivery/webhook.py). Non-dict payloads now return
    400 invalid_payload before the object_kind test; a dict
    with a non-MR kind still 202s as ignored (control)."""
    store = DeliveryStore(tmp_path / "s.sqlite3")
    for body in (b"[1, 2]", b'"hello"', b"42", b"null", b"true"):
        headers = {"X-Gitlab-Token": "secret", "X-Gitlab-Event-UUID": "evt-x"}
        assert handle_gitlab_webhook(headers, body, "secret", store) == (
            400,
            {"status": "invalid_payload"},
        ), body
        assert store.claim_next(worker_id="w") is None
    # Control: a dict with a non-merge_request kind still ignores.
    headers, body = _gitlab_request({"object_kind": "push"})
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "ignored"},
    )


def test_gitlab_create_methods_reject_nonpositive_response_ids_1362():
    """Regression #1362: create_review/create_issue_comment accepted
    id <= 0 note ids while the GitHub twins require > 0; a bogus id then
    keyed later feedback/reaction matching."""
    import pytest

    # #413: a summary-only review reads the MR head before posting.
    client = _client([("merge_requests/7/notes", {"id": 0}), ("merge_requests/7", MR)])
    with pytest.raises(ValueError, match="no valid id"):
        client.create_review(
            "g/p", 7, 1, commit_id="a" * 40, body="summary", comments=[]
        )
    client = _client([("merge_requests/7/notes", {"id": -5})])
    with pytest.raises(ValueError, match="no valid id"):
        client.create_issue_comment("g/p", 7, 1, "hello")


def test_create_status_rejects_unhashable_state_with_value_error():
    """Regression #871: `state not in state_map` hashed the key,
    so a list/dict state raised TypeError: unhashable instead of
    the function's own ValueError; the GitHub twin uses tuple
    membership and raises ValueError for every shape. Every
    malformed state (unhashable, wrong type, wrong case) now
    raises the one ValueError, and nothing is posted.
    (Mutation-verified: restoring dict membership re-raises
    TypeError on the unhashable cases.)"""
    import pytest

    seen = []

    def record(request):
        seen.append(json.loads(request.data))
        return {}

    client = _client([("/statuses/", record)])
    bad_states = (
        ["success"],
        {"s": 1},
        123,
        None,
        True,
        "SUCCESS",
        b"success",
        "",
        1.5,
    )
    for bad in bad_states:
        with pytest.raises(
            ValueError, match="status state must be pending, success, error, or failure"
        ):
            client.create_status("g/p", "a" * 40, 1, bad, "d")
    assert seen == []  # nothing was posted
    # Controls: every valid state still posts with the mapped value.
    for state, mapped in (
        ("pending", "pending"),
        ("success", "success"),
        ("failure", "failed"),
        ("error", "failed"),
    ):
        client.create_status("g/p", "a" * 40, 1, state, "d")
        assert seen[-1]["state"] == mapped


def test_create_review_rejects_non_list_comments_container_302():
    """Regression #302: GitLab create_review had no container check on
    `comments` (`if comments:`), so None posted a marker-only review
    marked posted while non-iterables raised TypeError/AttributeError.
    Reject with the named ValueError before fetching or posting."""
    seen = []

    def record(body):
        def handler(request):
            seen.append(request)
            return body

        return handler

    client = _client(
        [
            ("merge_requests/7/changes", record({"changes": []})),
            ("merge_requests/7/notes", record({"id": 77})),
            ("merge_requests/7", record(MR)),
        ]
    )
    for bad in (None, 123, {}, "abc", ({"path": "src/a.py", "line": 3, "body": "x"},)):
        with pytest.raises(ValueError, match="comments must be a list"):
            client.create_review(
                "g/p",
                7,
                1,
                commit_id="a" * 40,
                body="summary <!-- marker -->",
                comments=bad,
            )
    assert seen == []  # nothing fetched or posted
    # An empty list remains a legitimate summary-only review.
    client.create_review(
        "g/p",
        7,
        1,
        commit_id="a" * 40,
        body="summary <!-- marker -->",
        comments=[],
    )
    assert len(seen) == 2  # #413: head check, then the marker note


def test_create_review_rejects_non_dict_inline_comments():
    """Regression #1332 (GitLab twin): a non-dict inline comment
    escaped as a raw AttributeError inside the pre-post validation
    loop — the one shape the "validate every comment before posting
    anything" promise did not cover. Must refuse with the loop's
    named ValueError before the marker note, posting nothing."""
    seen = []

    def note(request):
        seen.append("note")
        return {"id": 77}

    def discussion(request):
        seen.append("discussion")
        return {"id": "disc-1"}

    client = _client(
        [
            ("merge_requests/7/discussions", discussion),
            ("merge_requests/7/notes", note),
            ("merge_requests/7", MR),
        ]
    )
    valid = {"path": "src/a.py", "line": 3, "body": "look here", "side": "RIGHT"}
    for bad_comments in ([123], [None], ["x"], [[1]], [valid, 123], [valid, None]):
        with pytest.raises(
            ValueError, match="inline comment is invalid for GitLab discussion"
        ):
            client.create_review(
                "g/p",
                7,
                1,
                commit_id="a" * 40,
                body="summary <!-- marker -->",
                comments=bad_comments,
            )
    assert seen == []  # nothing posted: no marker note, no discussions


def test_get_pull_request_draft_fallback_and_precedence_436():
    """Regression #436: an old-shape MR payload with no `draft` key but
    `work_in_progress: true` must normalize as draft.

    Contract is OR semantics (updated by #1672, matching the webhook
    twin): either truthy signal makes the MR a draft, so `draft: false`
    with `work_in_progress: true` stays draft. This fail-safe choice
    skips the MR rather than reviewing a WIP one; the expression quoted
    in #436 (`mr.get("draft", mr.get("work_in_progress", False))`) had
    default-only fallback and is no longer the production code.
    """
    mr = dict(MR)
    mr.pop("draft", None)
    mr["work_in_progress"] = True
    client = _client([("/merge_requests/7", mr)])
    assert client.get_pull_request("group/sub/proj", 7, 99)["draft"] is True

    explicit = dict(MR)
    explicit["draft"] = False
    explicit["work_in_progress"] = True
    client2 = _client([("/merge_requests/7", explicit)])
    assert client2.get_pull_request("group/sub/proj", 7, 99)["draft"] is True

    neither = dict(MR)
    neither.pop("draft", None)
    neither["work_in_progress"] = False
    client3 = _client([("/merge_requests/7", neither)])
    assert client3.get_pull_request("group/sub/proj", 7, 99)["draft"] is False


@pytest.mark.parametrize("action", ["open", "update", "reopen"])
@pytest.mark.parametrize("state", ["closed", "merged", "locked"])
def test_gitlab_webhook_ignores_closed_merged_mrs_414(tmp_path, action, state):
    """Regression #414: update events on closed/merged MRs must not queue."""
    store = DeliveryStore(tmp_path / "s.sqlite3")
    payload = _mr_payload(action=action)
    payload["object_attributes"]["state"] = state
    headers, body = _gitlab_request(payload)
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "ignored"},
    )
    assert store.claim_next(worker_id="w") is None


def test_gitlab_webhook_real_payload_last_commit_without_diff_refs_1217(tmp_path):
    """Regression #1217: GitLab MR webhooks never include diff_refs;
    the head SHA is object_attributes.last_commit.id. A payload without
    diff_refs must queue, not 400 invalid_payload."""
    store = DeliveryStore(tmp_path / "s.sqlite3")
    payload = _mr_payload()
    assert "diff_refs" not in payload["object_attributes"]
    headers, body = _gitlab_request(payload)
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "queued"},
    )
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.head_sha == "a" * 40


def test_gitlab_webhook_last_commit_missing_or_non_dict_is_invalid_payload_1217(
    tmp_path,
):
    store = DeliveryStore(tmp_path / "s.sqlite3")
    for bad in (None, "a" * 40, {"id": 123}, {"id": ""}):
        payload = _mr_payload()
        if bad is None:
            payload["object_attributes"].pop("last_commit", None)
        else:
            payload["object_attributes"]["last_commit"] = bad
        headers, body = _gitlab_request(payload)
        assert handle_gitlab_webhook(headers, body, "secret", store) == (
            400,
            {"status": "invalid_payload"},
        )
    assert store.claim_next(worker_id="w") is None


def test_gitlab_webhook_queues_opened_mr_414(tmp_path):
    store = DeliveryStore(tmp_path / "s.sqlite3")
    payload = _mr_payload(action="update")
    payload["object_attributes"]["state"] = "opened"
    headers, body = _gitlab_request(payload)
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "queued"},
    )


def test_gitlab_trailing_ows_token_trimmed_and_obs_fold_rejected_1412(tmp_path):
    """Regression #1412: GitLab twin — trailing OWS on X-Gitlab-Token is
    legal and must authenticate; an obs-folded token/event is a 400."""
    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers, body = _gitlab_request(_mr_payload())
    headers["X-Gitlab-Token"] = "secret "
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "queued"},
    )
    headers, body = _gitlab_request(_mr_payload())
    headers["X-Gitlab-Token"] = "secret\r\n evil"
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        400,
        {"status": "invalid_header"},
    )


def test_get_pull_request_draft_precedence_honors_work_in_progress():
    """Regression #1672: draft=False + work_in_progress=True must
    normalize to draft=True (webhook twin at :654 semantics).
    dict.get's default only fires when the key is absent, so the
    old bool(mr.get('draft', ...)) ignored work_in_progress."""
    cases = [
        ({"draft": True}, True),
        ({"work_in_progress": True}, True),
        ({"draft": False, "work_in_progress": True}, True),
        ({"draft": True, "work_in_progress": False}, True),
        ({}, False),
        ({"draft": False, "work_in_progress": False}, False),
        ({"draft": "false", "work_in_progress": False}, False),
    ]
    for extra, expected in cases:
        mr = {k: v for k, v in MR.items() if k not in ("draft", "work_in_progress")}
        mr.update(extra)
        client = _client([("/merge_requests/7", mr)])
        pr = client.get_pull_request("group/sub/proj", 7, 99)
        assert pr["draft"] is expected, (extra, pr["draft"])


@pytest.mark.parametrize("blank_body", ["", "   ", "\n\t"])
def test_create_review_rejects_blank_inline_comment_bodies(blank_body):
    """Regression #1762 (#1577 GitLab twin): a blank inline body was
    accepted pre-flight; GitLab rejects the discussion, the failure
    is swallowed after the marker note, and the finding is silently
    lost while the job posts complete. Refuse pre-flight with the
    loop's named ValueError, posting nothing."""
    seen = []

    def note(request):
        seen.append("note")
        return {"id": 77}

    def discussion(request):
        seen.append("discussion")
        return {"id": "disc-1"}

    client = _client(
        [
            ("merge_requests/7/discussions", discussion),
            ("merge_requests/7/notes", note),
            ("merge_requests/7", MR),
        ]
    )
    comments = [{"path": "src/a.py", "line": 3, "body": blank_body, "side": "RIGHT"}]
    with pytest.raises(
        ValueError, match="inline comment is invalid for GitLab discussion"
    ):
        client.create_review(
            "g/p",
            7,
            1,
            commit_id="a" * 40,
            body="summary <!-- marker -->",
            comments=comments,
        )
    assert seen == []  # nothing posted: no marker note, no discussions


def test_create_status_rejects_empty_or_non_string_context_551():
    """Regression #551: empty/non-string `context` must fail pre-flight
    with the same ValueError the GitHub twin raises, never posting a
    malformed statuses payload with a blank/wrong-typed name."""
    import pytest

    seen = []

    def record(request):
        seen.append(json.loads(request.data))
        return {}

    client = _client([("/statuses/", record)])
    for bad_context in ("", None, 123, ["x"]):
        with pytest.raises(ValueError, match="status context is required"):
            client.create_status(
                "g/p", "a" * 40, 1, "success", "d", context=bad_context
            )
    assert seen == []  # nothing was posted
    client.create_status("g/p", "a" * 40, 1, "success", "d", context="pascal/review")
    assert seen == [
        {
            "state": "success",
            "name": "pascal/review",
            "context": "pascal/review",
            "description": "d",
        }
    ]


def test_list_open_pull_requests_maps_opened_mrs():
    """Regression #1772: GitLab adapter lists opened MRs in the
    protocol shape (state=open, draft bool, head sha) for the
    missed-webhook reconciliation sweep."""
    client = _client(
        [
            (
                "/merge_requests",
                [
                    {
                        "iid": 7,
                        "title": "t",
                        "state": "opened",
                        "draft": False,
                        "diff_refs": {"head_sha": "a" * 40, "base_sha": "b" * 40},
                        "target_branch": "main",
                        "labels": [],
                    },
                    {
                        "iid": 8,
                        "title": "d",
                        "state": "opened",
                        "work_in_progress": True,
                        "diff_refs": {"head_sha": "c" * 40},
                        "target_branch": "main",
                    },
                ],
            )
        ]
    )
    pulls = client.list_open_pull_requests("group/sub/proj", 99)
    assert pulls[0]["number"] == 7 and pulls[0]["state"] == "open"
    assert pulls[0]["draft"] is False and pulls[0]["head"]["sha"] == "a" * 40
    assert pulls[1]["draft"] is True
    assert "state=opened" in client._opener.requests[0].full_url


def test_list_open_pull_requests_rejects_partial_probe_page():
    """Regression #1806: 3001-3099 opened MRs returned a partial page 31
    that used to be appended past the 3000-record bound; only an empty
    probe page succeeds at exactly 3000."""
    from urllib.parse import parse_qs, urlsplit

    def responder(total):
        def respond(request):
            page = int(parse_qs(urlsplit(request.full_url).query)["page"][0])
            start = (page - 1) * 100
            return [
                {
                    "iid": i,
                    "title": "t",
                    "state": "opened",
                    "draft": False,
                    "diff_refs": {"head_sha": "a" * 40},
                    "target_branch": "main",
                    "labels": [],
                }
                for i in range(start + 1, min(start + 100, total) + 1)
            ]

        return respond

    for total, should_raise in (
        (3000, False),
        (3050, True),
        (3099, True),
        (3100, True),
    ):
        client = _client([("/merge_requests", responder(total))])
        if should_raise:
            with pytest.raises(ValueError, match="page bound"):
                client.list_open_pull_requests("g/p", 1)
        else:
            assert len(client.list_open_pull_requests("g/p", 1)) == 3000


def test_create_review_uses_real_old_path_for_renamed_file():
    """Regression #214: discussion positions for a renamed file must
    carry old_path=old.py, new_path=new.py (GitLab requires the real
    before/after paths)."""
    seen = []

    def discussion(request):
        seen.append(json.loads(request.data))
        return {"id": "disc-1"}

    def note(request):
        return {"id": 5}

    mr = MR
    client = _client(
        [
            ("merge_requests/7/discussions", discussion),
            ("merge_requests/7/notes", note),
            (
                "merge_requests/7/diffs",
                [
                    {
                        "old_path": "old.py",
                        "new_path": "new.py",
                        "diff": "@@ -1 +1 @@\n-a\n+b",
                    },
                    {
                        "old_path": "same.py",
                        "new_path": "same.py",
                        "diff": "@@ -1 +1 @@\n-a\n+b",
                    },
                ],
            ),
            ("merge_requests/7", mr),
        ]
    )
    client.create_review(
        "g/p",
        7,
        1,
        commit_id="a" * 40,
        body="summary",
        comments=[
            {"path": "new.py", "line": 1, "body": "renamed", "side": "RIGHT"},
            {"path": "same.py", "line": 1, "body": "unchanged", "side": "RIGHT"},
        ],
    )
    assert seen[0]["position"]["old_path"] == "old.py"
    assert seen[0]["position"]["new_path"] == "new.py"
    assert seen[1]["position"]["old_path"] == "same.py"
    assert seen[1]["position"]["new_path"] == "same.py"
    urls = [r.full_url for r in client._opener.requests]
    assert any("/merge_requests/7/diffs" in u for u in urls)
    assert not any(u.endswith("/merge_requests/7/changes") for u in urls)
    # changes lookup runs before the MR record (fresh diff_refs validation)
    changes_idx = next(i for i, u in enumerate(urls) if "/diffs" in u)
    mr_idx = next(i for i, u in enumerate(urls) if u.endswith("/merge_requests/7"))
    assert changes_idx < mr_idx


def test_create_review_paginates_diffs_for_rename_old_path_2235():
    """Regression #2235: create_review used the deprecated unpaginated
    /changes endpoint, so a large MR's rename mapping silently vanished
    when that single response overflowed. It now pages /diffs and maps
    a renamed path found on page 2."""
    from urllib.parse import parse_qs, urlsplit

    seen = []

    def discussion(request):
        seen.append(json.loads(request.data))
        return {"id": "disc-1"}

    def note(request):
        return {"id": 5}

    def diffs(request):
        page = int(parse_qs(urlsplit(request.full_url).query)["page"][0])
        if page == 1:
            return [
                {
                    "old_path": f"filler{i}.py",
                    "new_path": f"filler{i}.py",
                    "diff": "@@ -1 +1 @@\n-a\n+b",
                }
                for i in range(100)
            ]
        return [
            {
                "old_path": "old.py",
                "new_path": "new.py",
                "diff": "@@ -1 +1 @@\n-a\n+b",
            }
        ]

    client = _client(
        [
            ("merge_requests/7/discussions", discussion),
            ("merge_requests/7/notes", note),
            ("merge_requests/7/diffs", diffs),
            ("merge_requests/7", MR),
        ]
    )
    client.create_review(
        "g/p",
        7,
        1,
        commit_id="a" * 40,
        body="summary",
        comments=[{"path": "new.py", "line": 1, "body": "renamed", "side": "RIGHT"}],
    )
    assert seen[0]["position"]["old_path"] == "old.py"
    assert seen[0]["position"]["new_path"] == "new.py"
    urls = [r.full_url for r in client._opener.requests]
    assert sum("/merge_requests/7/diffs" in u for u in urls) == 2
    assert not any("/changes" in u for u in urls)


def test_create_review_changes_lookup_failure_falls_back_to_same_path():
    """#214: a failing /changes lookup must not abort the review; positions
    fall back to old_path == new_path for every comment."""
    seen = []

    def discussion(request):
        seen.append(json.loads(request.data))
        return {"id": "disc-1"}

    def note(request):
        return {"id": 5}

    client = _client(
        [
            ("merge_requests/7/discussions", discussion),
            ("merge_requests/7/notes", note),
            ("merge_requests/7/diffs", RuntimeError("500 diffs lookup failed")),
            ("merge_requests/7", MR),
        ]
    )
    client.create_review(
        "g/p",
        7,
        1,
        commit_id="a" * 40,
        body="summary",
        comments=[{"path": "same.py", "line": 1, "body": "finding", "side": "RIGHT"}],
    )
    assert seen[0]["position"]["old_path"] == "same.py"
    assert seen[0]["position"]["new_path"] == "same.py"


def test_gitlab_webhook_whitespace_secret_rejected_and_padded_stripped_1363(tmp_path):
    """Regression #1363: a whitespace-only secret was accepted as the
    credential (202 queued) and a padded configured secret never matched
    the token. Mirror the GitHub twin: strip then reject empty."""
    import pytest

    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers, body = _gitlab_request(_mr_payload(), token="   ")
    with pytest.raises(ValueError, match="secret is required"):
        handle_gitlab_webhook(headers, body, "   ", store)
    headers, body = _gitlab_request(_mr_payload(), token="tok124")
    assert handle_gitlab_webhook(headers, body, " tok124\n", store) == (
        202,
        {"status": "queued"},
    )


def test_gitlab_webhook_enforces_allowed_installations_1351(tmp_path, monkeypatch):
    """Regression #1351: PASCAL_ALLOWED_INSTALLATIONS was enforced only
    on the GitHub path; the GitLab handler queued any project id. It
    must reject non-allowlisted and unparsable (deny-all) values with
    403 installation_not_allowed before enqueue."""
    from delivery.webhook import ALLOWED_INSTALLATIONS_ENV

    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers, body = _gitlab_request(_mr_payload())  # project id 42
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "999")
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        403,
        {"status": "installation_not_allowed"},
    )
    assert store.claim_next(worker_id="w") is None
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "not-an-id")
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        403,
        {"status": "installation_not_allowed"},
    )
    assert store.claim_next(worker_id="w") is None
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "42")
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202,
        {"status": "queued"},
    )


def test_list_pull_files_keeps_octopus_combined_diff_hunks_1490():
    """Regression #1490: octopus (3+-parent) combined hunks begin with
    @@@@; the adapter only matched '@@ '/'@@@ ', erasing the patch."""
    octopus = (
        "diff --cc a.py\nindex 1,2,3..4\n--- a/a.py\n+++ b/a.py\n"
        "@@@@ -1,3 -1,3 -1,3 +1,3 @@@@\n+++x\n +++x\n  y\n"
    )
    client = _client(
        [
            (
                "/diffs",
                [
                    {"new_path": "a.py", "old_path": "a.py", "diff": octopus},
                ],
            )
        ]
    )
    files = client.list_pull_files("g/p", 7, 1)
    expected_patch = "@@@@ -1,3 -1,3 -1,3 +1,3 @@@@\n+++x\n +++x\n  y\n"
    assert files == [{"filename": "a.py", "patch": expected_patch}]


def test_list_pull_files_keeps_hunk_headers_with_section_headings_2458():
    """Pascal review of #2458: git appends the enclosing function/section
    after the closing @@ marker (and CRLF lines carry a trailing \\r).
    Matching endswith("@@") erased those patches; the header must allow a
    trailing section heading for both ordinary and octopus hunks."""
    patch = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
        "@@ -1,3 +1,3 @@ def foo():\n-x\n+y\n"
        "@@@@ -2,3 -2,3 -2,3 +2,3 @@@@ def bar():\n--z\n++w\n"
    )
    crlf = (
        "diff --git a/b.py b/b.py\r\n--- a/b.py\r\n+++ b/b.py\r\n"
        "@@ -1 +1 @@ class C:\r\n-x\r\n+y\r\n"
    )
    client = _client(
        [
            (
                "/diffs",
                [
                    {"new_path": "a.py", "old_path": "a.py", "diff": patch},
                    {"new_path": "b.py", "old_path": "b.py", "diff": crlf},
                ],
            )
        ]
    )
    files = client.list_pull_files("g/p", 7, 1)
    assert files[0]["patch"].startswith("@@ -1,3 +1,3 @@ def foo():\n")
    assert files[0]["patch"] == "\n".join(patch.split("\n")[3:])
    assert files[1]["patch"] == ("@@ -1 +1 @@ class C:\n-x\n+y\n")


def test_gitlab_webhook_accepts_subgroup_project_195(tmp_path):
    """Regression #195: GitLab nested-group projects
    (path_with_namespace="group/sub/proj") were rejected by the store's
    2-part repo validation (400 invalid_payload). The webhook must queue
    them like a 2-part group/proj project."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    payload = {
        "object_kind": "merge_request",
        "user": {"id": 1, "username": "dev"},
        "project": {
            "id": 42,
            "path_with_namespace": "group/sub/proj",
        },
        "object_attributes": {
            "iid": 7,
            "action": "open",
            "title": "t",
            "description": "",
            "draft": False,
            "state": "opened",
            "source_branch": "feat",
            "target_branch": "main",
            "source_project_id": 42,
            "target_project_id": 42,
            "url": "https://gitlab.example/group/sub/proj/-/merge_requests/7",
            "last_commit": {"id": "a" * 40},
            "diff_refs": {
                "base_sha": "b" * 40,
                "head_sha": "a" * 40,
                "start_sha": "c" * 40,
            },
        },
    }
    body = json.dumps(payload).encode()
    headers = {
        "X-Gitlab-Token": "tok",
        "X-Gitlab-Event-UUID": "uuid-1",
        "X-Gitlab-Event": "Merge Request Hook",
    }
    status, value = handle_gitlab_webhook(headers, body, "tok", store)
    assert status == 202 and value["status"] == "queued", (status, value)
    # The subgroup path is accepted by command validation too (the
    # scripts/draft_rules.py --repo surface).
    DeliveryStore._validate_command("group/sub/proj", 7)


def test_gitlab_client_validates_base_url_at_construction_309():
    """Regression #309: GitLabClient only did base_url.rstrip('/').
    None/int raised AttributeError, and empty/scheme-less URLs
    constructed fine then failed every call with 'unknown url type' —
    poisoning every job after a healthy-looking boot. Reject non-http(s)
    /host-less/whitespace URLs with a named ValueError up front."""
    for bad in (
        None,
        123,
        "",
        "   ",
        "gitlab.com/api/v4",
        "ftp://gitlab.com/api/v4",
        "https://",
        "https://:8080/api/v4",
        "https://gitlab.com/api/v4 x",
        "https://[bad/api/v4",
        "https://gitlab.com:notaport/api/v4",
    ):
        with pytest.raises(ValueError, match="base_url"):
            GitLabClient("tok", base_url=bad)
    # Valid URLs keep working; a trailing slash is still normalized.
    client = GitLabClient("tok", base_url="https://gitlab.example/api/v4/")
    seen = []

    def record(request):
        seen.append(request.full_url)
        return {"id": 1}

    client._opener = FakeOpener([("/user", record)])
    assert client._api_json("GET", "/user") == {"id": 1}
    assert seen == ["https://gitlab.example/api/v4/user"]


def test_gitlab_mr_normalization_guards_wrong_typed_fields_310():
    """Regression #310: _mr_to_pr passed a wrong-typed iid through as
    number, non-str shas/ref through as-is, and coerced string draft
    signals; get_issue passed a wrong-typed iid through too. Core
    protocol fields must keep their declared types (or reject)."""
    bad_mr = dict(MR)
    bad_mr.update(
        {
            "iid": "7",
            "draft": "false",
            "target_branch": 999,
            "diff_refs": {"head_sha": 12345, "base_sha": 678, "start_sha": "c" * 40},
        }
    )
    client = _client([("/merge_requests/7", bad_mr)])
    with pytest.raises(ValueError, match="invalid merge request record"):
        client.get_pull_request("group/sub/proj", 7, 99)

    coerced = dict(MR)
    coerced.update(
        {
            "draft": "false",
            "target_branch": 999,
            "diff_refs": {
                "head_sha": 12345,
                "base_sha": 678,
                "start_sha": "c" * 40,
            },
        }
    )
    client = _client([("/merge_requests/7", coerced)])
    pr = client.get_pull_request("group/sub/proj", 7, 99)
    assert pr["number"] == 7
    assert pr["draft"] is False
    assert pr["head"]["sha"] == ""
    assert pr["base"] == {"sha": "", "ref": ""}

    # Non-str sha fields fall back to a usable str when one exists.
    fallback = dict(MR)
    fallback.update({"sha": "d" * 40, "diff_refs": {"head_sha": 12345}})
    client = _client([("/merge_requests/7", fallback)])
    pr = client.get_pull_request("group/sub/proj", 7, 99)
    assert pr["head"]["sha"] == "d" * 40
    assert pr["base"]["sha"] == ""

    bad_issue = {"iid": "3", "title": "Bug", "description": "d", "state": "opened"}
    client = _client([("/issues/3", bad_issue)])
    with pytest.raises(ValueError, match="invalid issue record"):
        client.get_issue("g/p", 3, 1)


def test_gitlab_installation_not_allowed_logs_sanitized_delivery_id_3117(
    tmp_path, monkeypatch, caplog
):
    """Regression #3117: the installation_not_allowed log line (valid
    token, disallowed project) interpolated the sender-controlled
    delivery id raw, so it could carry ANSI escapes/forged lines. It must
    pass through log_safe like the sibling GitLab log sites."""
    import logging

    from delivery.webhook import ALLOWED_INSTALLATIONS_ENV

    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers, body = _gitlab_request(_mr_payload())
    headers["X-Gitlab-Event-UUID"] = "abc\x1b[31mRED-ALERT\x1b[0m\x85FAKE"
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "999")
    with caplog.at_level(logging.WARNING, logger="delivery.gitlab"):
        assert handle_gitlab_webhook(headers, body, "secret", store) == (
            403,
            {"status": "installation_not_allowed"},
        )
    msgs = [
        r.getMessage()
        for r in caplog.records
        if "installation_not_allowed" in r.getMessage()
    ]
    assert msgs, caplog.text
    msg = msgs[-1]
    for ch in ("\r", "\n", "\x1b", "\x85"):
        assert ch not in msg
    assert "RED-ALERT" in msg and "FAKE" in msg
