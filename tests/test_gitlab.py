"""TDD for delivery/gitlab.py + platform protocol (issue #23)."""
import base64
import json
import sys
import urllib.error

from delivery.gitlab import GitLabClient, handle_gitlab_webhook
from delivery.store import DeliveryStore


class _Response:
    def __init__(self, body):
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self._offset = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size=-1):
        # http.client.HTTPResponse.read(n) semantics (#144): up to n
        # bytes, short reads allowed; bounded reader chunks at 64KiB.
        if size is None or size < 0:
            out, self.body = self.body[self._offset:], b""
            return out
        out = self.body[self._offset:self._offset + size]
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


def test_api_json_refuses_oversized_response():
    """#144: GitLab _api_json must refuse an over-cap body."""
    import pytest

    from delivery.github import MAX_RESPONSE_BYTES

    oversized = b"x" * (MAX_RESPONSE_BYTES + 1)
    client = _client([("/merge_requests/", oversized)])
    with pytest.raises(ValueError, match="exceeds"):
        client._api_json("GET", "/projects/o%2Fr/merge_requests/7")


def test_both_clients_satisfy_delivery_protocol(tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    from delivery.github import GitHubApp

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_path = tmp_path / "app.pem"
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ))
    for client in (GitHubApp(app_id="1", private_key_path=key_path), GitLabClient("t")):
        for method in (
            "get_pull_request", "list_pull_files", "get_file_contents",
            "list_directory", "get_issue", "list_reviews", "create_review",
            "create_issue_comment", "list_review_comments", "create_status",
        ):
            assert callable(getattr(client, method)), (type(client).__name__, method)


def test_paged_dicts_exactly_at_page_bound_succeeds():
    """Regression #23 review: exactly _MAX_PAGES*100 items is not overflow."""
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

    for total, should_raise in ((3000, False), (3100, True)):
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


def test_get_pull_request_maps_merge_request():
    client = _client([("/merge_requests/7", MR)])
    pr = client.get_pull_request("group/sub/proj", 7, 99)
    assert pr["number"] == 7 and pr["state"] == "open" and pr["draft"] is False
    assert pr["head"]["sha"] == "a" * 40 and pr["base"]["ref"] == "main"
    assert pr["labels"] == [{"name": "bug"}]
    # Project path is URL-encoded as one segment.
    assert "group%2Fsub%2Fproj" in client._opener.requests[0].full_url


def test_list_pull_files_maps_diffs():
    client = _client([("/diffs", [
        {
            "new_path": "src/a.py", "old_path": "src/a.py",
            # Real GitLab shape: file headers precede the hunks.
            "diff": "--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n+x\n",
        },
        {"new_path": "big.py", "old_path": "big.py", "diff": None, "too_large": True},
    ])])
    files = client.list_pull_files("g/p", 7, 1)
    assert files == [
        {"filename": "src/a.py", "patch": "@@ -1 +1 @@\n+x\n"},
        {"filename": "big.py", "patch": ""},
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

    client = _client([
        ("merge_requests/7/discussions", discussion),
        ("merge_requests/7/notes", note),
        ("merge_requests/7", MR),
    ])
    comments = [{"path": "src/a.py", "line": 3, "body": "look here", "side": "RIGHT"}]
    review_id = client.create_review(
        "g/p", 7, 1, commit_id="a" * 40, body="summary <!-- marker -->",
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
    client = _client([("/search", [
        {"path": "src/caller.py", "data": "helper() called"},
        {"path": "src/nope.py"},
        "not-a-dict",
    ])])
    assert client.search_code("g/p", "helper", 1) == [
        {"path": "src/caller.py", "snippet": "helper() called"},
        {"path": "src/nope.py", "snippet": ""},
    ]
    request = client._opener.requests[0]
    assert "scope=blobs" in request.full_url


def test_get_issue_maps_opened_state():
    client = _client([("/issues/3", {
        "iid": 3, "title": "Bug", "description": "details", "state": "opened",
    })])
    assert client.get_issue("g/p", 3, 1) == {
        "number": 3, "title": "Bug", "body": "details", "state": "open",
    }


def test_create_review_approve_uses_post():
    """Regression #23 review: GitLab approve is POST-only (PUT 404s)."""
    seen = []

    def note(request):
        seen.append((request.get_method(), request.full_url))
        return {"id": 9}

    client = _client([
        ("merge_requests/7/approve", note),
        ("merge_requests/7/notes", note),
    ])
    review_id = client.create_review(
        "g/p", 7, 1, commit_id="a" * 40, body="lgtm", comments=[], event="APPROVE",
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

    client = _client([
        ("merge_requests/7/discussions", discussion),
        ("merge_requests/7/notes", note),
        ("merge_requests/7", MR),
    ])
    client.create_review(
        "g/p", 7, 1, commit_id="a" * 40, body="summary",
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
        "diff_refs": {"base_sha": "b" * 40, "head_sha": "9" * 40, "start_sha": "c" * 40},
    }
    client = _client([
        ("merge_requests/7/discussions", discussion),
        ("merge_requests/7/notes", note),
        ("merge_requests/7", moved),
    ])
    with pytest.raises(ValueError, match="no diff refs"):
        client.create_review(
            "g/p", 7, 1, commit_id="a" * 40, body="summary <!-- marker -->",
            comments=[{"path": "src/a.py", "line": 3, "body": "look here", "side": "RIGHT"}],
        )
    assert seen == []  # nothing posted: no marker note, no discussions


def test_create_review_summary_only_and_request_changes_post_note():
    seen = []

    def note(request):
        seen.append(json.loads(request.data))
        return {"id": 11}

    client = _client([("merge_requests/7/notes", note)])
    assert client.create_review(
        "g/p", 7, 1, commit_id="a" * 40, body="summary only",
        comments=[], event="COMMENT",
    ) == 11
    assert client.create_review(
        "g/p", 7, 1, commit_id="a" * 40, body="please fix",
        comments=[], event="REQUEST_CHANGES",
    ) == 11
    assert seen == [{"body": "summary only"}, {"body": "please fix"}]


def test_create_review_discussion_failure_still_lands_marker_note():
    """One bad discussion must not lose the review or duplicate on retry."""
    import urllib.error as _urlerror

    seen = []

    def failing_discussion(request):
        seen.append("discussion")
        req = urllib.request.Request(request.full_url)
        raise _urlerror.HTTPError(req.full_url, 422, "bad position", {}, None)

    def note(request):
        seen.append("note")
        return {"id": 55}

    client = _client([
        ("merge_requests/7/discussions", failing_discussion),
        ("merge_requests/7/notes", note),
        ("merge_requests/7", MR),
    ])
    review_id = client.create_review(
        "g/p", 7, 1, commit_id="a" * 40, body="summary",
        comments=[{"path": "src/a.py", "line": 3, "body": "x", "side": "RIGHT"}],
    )
    assert review_id == 55
    assert seen == ["note", "discussion"]  # marker first, failure tolerated


def test_create_status_maps_failure_and_truncates():
    seen = []

    def record(request):
        seen.append(json.loads(request.data))
        return {}

    client = _client([("/statuses/", record)])
    client.create_status("g/p", "a" * 40, 1, "failure", "x" * 200)
    assert seen == [{
        "state": "failed", "name": "pascal/review",
        "context": "pascal/review", "description": "x" * 140,
    }]


def _mr_payload(action="open", draft=False):
    return {
        "object_kind": "merge_request",
        "project": {"id": 42, "path_with_namespace": "group/proj"},
        "object_attributes": {
            "iid": 7,
            "action": action,
            "draft": draft,
            "work_in_progress": draft,
            "diff_refs": {"head_sha": "a" * 40, "base_sha": "b" * 40},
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
        401, {"status": "invalid_token"},
    )
    headers, body = _gitlab_request(_mr_payload())
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202, {"status": "queued"},
    )
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202, {"status": "duplicate"},
    )
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.repo == "group/proj"
    assert claim.number == 7 and claim.head_sha == "a" * 40
    assert claim.installation_id == 42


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
    pushed["object_attributes"]["diff_refs"] = {"head_sha": "e" * 40}
    assert send(pushed, "e3") == (202, {"status": "queued"})
    claim = store.claim_next(worker_id="w")
    assert claim.head_sha == "a" * 40
    claim2 = store.claim_next(worker_id="w")
    assert claim2.head_sha == "e" * 40


def test_gitlab_webhook_ignores_draft_and_non_mr(tmp_path):
    store = DeliveryStore(tmp_path / "s.sqlite3")
    headers, body = _gitlab_request(_mr_payload(draft=True))
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202, {"status": "ignored"},
    )
    headers, body = _gitlab_request({"object_kind": "push"})
    assert handle_gitlab_webhook(headers, body, "secret", store) == (
        202, {"status": "ignored"},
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
            client.create_status(
                "g/p", "a" * 40, 1, "success", "d", target_url=bad_url)
    assert seen == []  # nothing was posted
    client.create_status("g/p", "a" * 40, 1, "success", "d")
    client.create_status("g/p", "a" * 40, 1, "success", "d", target_url="https://x/y")
    assert seen[0] == {
        "state": "success", "name": "pascal/review",
        "context": "pascal/review", "description": "d"}
    assert seen[1]["target_url"] == "https://x/y"


def test_compare_pull_files_maps_diffs_between_refs():
    """Regression #634: GitLab compare is diffs between the two
    pinned refs; header lines are stripped like list_pull_files."""
    client = _client([("/repository/compare", {
        "diffs": [
            {
                "new_path": "src/a.py", "old_path": "src/a.py",
                "diff": "--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n+x\n",
            },
            {"new_path": "big.py", "old_path": "big.py", "diff": None},
        ],
    })])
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


def test_list_reviews_normalizes_nonstring_bodies():
    """Regression #700: truthy non-string note bodies (12345, a list
    carrying the marker, a missing body) must not pass through
    list_reviews raw — the platform contract is {id, body:str} and
    the worker's marker scan guards isinstance(body, str), so a
    wrong-typed body silently reads as "never posted"."""
    notes = [
        {"id": 7, "body": 12345},
        {"id": 8, "body": ["<!-- pascal:abc -->"]},
        {"id": 9},
        {"id": 10, "body": "<!-- pascal:abc --> real"},
        {"id": 11, "body": None},
        {"id": 12, "body": "sys", "system": True},
        {"id": "13", "body": "string id"},
        {"id": True, "body": "bool id"},
    ]
    client = _client([("merge_requests/7/notes", notes)])
    out = client.list_reviews("o/r", 7, 1)
    assert out == [
        {"id": 7, "body": ""},
        {"id": 8, "body": ""},
        {"id": 9, "body": ""},
        {"id": 10, "body": "<!-- pascal:abc --> real"},
        {"id": 11, "body": ""},
    ]
    assert all(isinstance(r["body"], str) for r in out)
