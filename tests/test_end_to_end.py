"""One webhook in, one posted review out.

Runs the real server, queue, worker, prompt builder, parser, gate and
platform client. Only the two external services are faked: the REST API
(a transport swapped into the client) and the model
(engine.reviewer.chat). Refactors anywhere in between must keep the
requests the platform receives the same.
"""

import hashlib
import hmac
import http.client
import io
import json
import threading
import urllib.error
import urllib.parse

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from delivery.github import GitHubApp
from delivery.gitlab import GitLabClient
from delivery.server import create_server
from delivery.store import DeliveryStore
from delivery.worker import DeliveryWorker
from engine.config import Route, Settings

SECRET = "e2e-webhook-secret"
HEAD, BASE = "a" * 40, "b" * 40
PATCH = "@@ -1,2 +1,3 @@\n def first(items):\n+    return items[0]\n     pass"
FINDING = {
    "path": "src/a.py",
    "line": 2,
    "severity": "major",
    "category": "correctness",
    "title": "Guard the empty list",
    "body": "`items[0]` raises IndexError when `items` is empty.",
    "confidence": 0.95,
}


GITHUB_RESPONSES = {
    ("POST", "/app/installations/3/access_tokens"): {
        "token": "installation-token",
        "expires_at": "2099-01-01T00:00:00Z",
    },
    ("GET", "/repos/owner/repo/pulls/17"): {
        "number": 17,
        "state": "open",
        "draft": False,
        "title": "Return the first item",
        "body": "Small helper.",
        "head": {"sha": HEAD},
        "base": {"sha": BASE},
        "labels": [],
    },
    ("GET", "/repos/owner/repo/pulls/17/files"): [
        {"filename": "src/a.py", "status": "modified", "patch": PATCH}
    ],
    ("GET", "/repos/owner/repo/pulls/17/reviews"): [],
    ("GET", "/repos/owner/repo/pulls/17/comments"): [],
    ("POST", f"/repos/owner/repo/statuses/{HEAD}"): {},
    ("POST", "/repos/owner/repo/pulls/17/reviews"): {"id": 99},
}
GITLAB_MR = "/api/v4/projects/owner%2Frepo/merge_requests/17"
GITLAB_STATUS = f"/api/v4/projects/owner%2Frepo/statuses/{HEAD}"
GITLAB_RESPONSES = {
    ("GET", GITLAB_MR): {
        "iid": 17,
        "state": "opened",
        "draft": False,
        "title": "Return the first item",
        "description": "Small helper.",
        "diff_refs": {"head_sha": HEAD, "base_sha": BASE, "start_sha": BASE},
        "target_branch": "main",
        "labels": [],
    },
    ("GET", f"{GITLAB_MR}/diffs"): [
        {"old_path": "src/a.py", "new_path": "src/a.py", "diff": PATCH}
    ],
    ("GET", f"{GITLAB_MR}/notes"): [],
    ("GET", f"{GITLAB_MR}/discussions"): [],
    ("POST", GITLAB_STATUS): {},
    ("POST", f"{GITLAB_MR}/notes"): {"id": 99},
    ("POST", f"{GITLAB_MR}/discussions"): {"id": "d1"},
}


class FakeAPI:
    """Stands in for the HTTPS transport; records every request."""

    def __init__(self, responses):
        self.responses = responses
        self.requests = []

    def open(self, request, timeout):
        method = request.get_method()
        path = urllib.parse.urlsplit(request.full_url).path
        payload = json.loads(request.data) if request.data else None
        self.requests.append((method, path, payload))
        if (method, path) in self.responses:
            return io.BytesIO(json.dumps(self.responses[method, path]).encode())
        if method == "GET":  # no .pascal config, rules or context files
            raise urllib.error.HTTPError(request.full_url, 404, "nope", None, None)
        raise AssertionError(f"unexpected {method} {path}")

    def posts_to(self, suffix):
        return [
            p for m, path, p in self.requests if m == "POST" and path.endswith(suffix)
        ]


def _fake_model(messages, settings, prompt_version, *, budget):
    """Answers like the model and records the spend the worker attests.

    engine.client, faked here, is what judges ``attestation_valid`` in real
    runs. The worker reads it back and posts nothing without it.
    """
    assert "return items[0]" in messages[1]["content"]
    budget.ledger.reserve_attempt(
        budget.job_id, "attempt-1", "0.001", lease_token=budget.lease_token
    )
    budget.ledger.settle_attempt(
        budget.job_id,
        "attempt-1",
        "0.0005",
        details={
            "actual_cost_usd": "0.0005",
            "attestation_valid": True,
            "model": "model-x",
            "provider": "openrouter",
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "max_prompt_tokens": 1000,
            "max_completion_tokens": 1000,
            "completion_limit_parameter": "max_tokens",
        },
        lease_token=budget.lease_token,
    )
    return json.dumps({"intent": "Adds a helper.", "findings": [FINDING]})


def _github(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = tmp_path / "app.pem"
    pem.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    app = GitHubApp(app_id="12345", private_key_path=pem)
    app._opener = FakeAPI(GITHUB_RESPONSES)
    return app


def _settings():
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="unused",
        models=("model-x",),
    )
    return Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )


def _deliver_webhook(store, payload, headers, platform):
    """POST one event to the real server; it must answer 202."""
    server = create_server(store=store, secret=SECRET, port=0, platform=platform)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        conn.request("POST", "/github/webhook", payload, headers)
        assert conn.getresponse().status == 202
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def _run_worker(store, app):
    worker = DeliveryWorker(
        store,
        app,
        _settings(),
        budget_usd="0.05",
        max_completion_tokens=1000,
        dry_run=False,
    )
    outcome = worker.run_once()
    assert worker.run_once() is None  # nothing left to do
    return outcome


def test_signed_webhook_becomes_one_posted_github_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("engine.reviewer.chat", _fake_model)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    body = json.dumps(
        {
            "action": "opened",
            "installation": {"id": 3},
            "repository": {"full_name": "owner/repo"},
            "pull_request": {"number": 17, "draft": False, "head": {"sha": HEAD}},
        }
    ).encode()
    signature = hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    _deliver_webhook(
        store,
        body,
        {
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "delivery-1",
            "X-Hub-Signature-256": f"sha256={signature}",
        },
        "github",
    )
    github = _github(tmp_path)

    outcome = _run_worker(store, github)

    assert outcome["status"] == "posted" and outcome["review_id"] == 99
    api = github._opener
    [review] = api.posts_to("/pulls/17/reviews")
    assert review["commit_id"] == HEAD
    assert review["event"] == "COMMENT"
    [comment] = review["comments"]
    assert (comment["path"], comment["line"], comment["side"]) == (
        "src/a.py",
        2,
        "RIGHT",
    )
    assert comment["body"].splitlines()[0] == (
        "**[major/correctness] Guard the empty list**"
    )
    assert review["body"].rstrip().endswith(f"<!-- pascal:{outcome['job_id']} -->")
    states = [p["state"] for p in api.posts_to(f"/statuses/{HEAD}")]
    assert states == ["pending", "success"]


def test_gitlab_event_becomes_one_summary_note_and_discussion(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("engine.reviewer.chat", _fake_model)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    body = json.dumps(
        {
            "object_kind": "merge_request",
            "object_attributes": {
                "action": "open",
                "iid": 17,
                "last_commit": {"id": HEAD},
            },
            "project": {"id": 3, "path_with_namespace": "owner/repo"},
        }
    ).encode()
    _deliver_webhook(
        store,
        body,
        {
            "X-Gitlab-Token": SECRET,
            "X-Gitlab-Event-UUID": "delivery-1",
        },
        "gitlab",
    )
    gitlab = GitLabClient("unused-token")
    gitlab._opener = FakeAPI(GITLAB_RESPONSES)

    outcome = _run_worker(store, gitlab)

    assert outcome["status"] == "posted" and outcome["review_id"] == 99
    api = gitlab._opener
    [note] = api.posts_to("/merge_requests/17/notes")
    assert note["body"].rstrip().endswith(f"<!-- pascal:{outcome['job_id']} -->")
    [discussion] = api.posts_to("/merge_requests/17/discussions")
    assert discussion["position"]["new_path"] == "src/a.py"
    assert discussion["position"]["new_line"] == 2
    assert discussion["position"]["head_sha"] == HEAD
    assert discussion["body"].splitlines()[0] == (
        "**[major/correctness] Guard the empty list**"
    )
    states = [p["state"] for p in api.posts_to(f"/statuses/{HEAD}")]
    assert states == ["pending", "success"]
