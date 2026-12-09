import hashlib
import hmac
import json
import time
from email.message import Message
from typing import cast
from urllib.error import HTTPError

import pytest

from delivery.github import GitHubApp
from delivery.store import DeliveryStore
from delivery.worker import DeliveryWorker, run_worker_loop
from engine.budget import SpendAttemptUnsettled
from engine.config import Route, Settings
from engine.prompt import PROMPT_VERSION
from engine.schema import Comment
from delivery.webhook import handle_webhook


def _job(store, *, prompt_version=PROMPT_VERSION):
    return store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version=prompt_version,
    )


def _settings(**kw):
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="model-key",
        models=("model-x",),
    )
    base = dict(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )
    base.update(kw)
    return Settings(**base)


class FakeGitHub:
    def __init__(self, head_sha="a" * 40):
        self.head_sha = head_sha
        self.reviews = []
        self.create_count = 0

    def get_pull_request(self, repo, number, installation_id):
        assert (repo, number, installation_id) == ("owner/repo", 17, 3)
        return {
            "number": 17,
            "title": "Fix",
            "body": "Description",
            "state": "open",
            "draft": False,
            "head": {"sha": self.head_sha},
        }

    def list_pull_files(self, repo, number, installation_id):
        return [{"filename": "src/a.py", "patch": "@@ -1 +1 @@\n-old\n+new"}]

    def list_reviews(self, repo, number, installation_id):
        return list(self.reviews)

    def create_review(
        self,
        repo,
        number,
        installation_id,
        *,
        commit_id,
        body,
        comments,
        event="COMMENT",
    ) -> int:
        self.create_count += 1
        self.reviews.append({"id": 42, "body": body, "commit_id": commit_id})
        raise TimeoutError("response lost after GitHub accepted review")


def _fake_review(store, head_sha="a" * 40):
    def review(_pr, _settings, *, budget):
        attempt_id = "model-attempt"
        store.reserve_attempt(budget.job_id, attempt_id, "0.001")
        store.record_attempt_response(
            budget.job_id,
            attempt_id,
            {"generation_id": "gen-test", "response_content": "[]"},
        )
        store.settle_attempt(
            budget.job_id,
            attempt_id,
            "0.0005",
            details={
                "model": "model-x",
                "provider": "ProviderX",
                "quantization": None,
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "max_prompt_tokens": 1000,
                "max_completion_tokens": budget.max_completion_tokens,
                "completion_limit_parameter": "max_completion_tokens",
                "actual_cost_usd": "0.0005",
                "attestation_valid": True,
            },
        )
        return [
            Comment(
                path="src/a.py",
                line=1,
                severity="major",
                category="correctness",
                title="Bug",
                body="Breaks.",
                confidence=0.9,
            )
        ]

    return review


def test_worker_dry_runs_by_default_and_persists_attested_valid_comments(
    tmp_path, monkeypatch
):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)
    github = FakeGitHub()
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store))
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None
    assert result["status"] == "dry_run"
    assert github.create_count == 0
    stored = store.get_review_result(job.job_id)
    assert stored["state"] == "dry_run"
    assert stored["result"]["head_sha"] == "a" * 40
    assert stored["result"]["comments"] == [
        {
            "path": "src/a.py",
            "line": 1,
            "side": "RIGHT",
            "body": "**[major/correctness] Bug**\n\nBreaks.",
        }
    ]
    assert stored["result"]["attestation"]["model"] == "model-x"
    assert stored["result"]["attestation"]["provider"] == "ProviderX"
    assert stored["result"]["attestation"]["cost_usd"] == "0.0005"


def test_worker_blocks_stale_head_before_any_model_call(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)
    github = FakeGitHub(head_sha="b" * 40)
    calls = []
    monkeypatch.setattr(
        "delivery.worker.review_pr", lambda *a, **kw: calls.append((a, kw))
    )
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None
    assert result["status"] == "blocked"
    assert calls == []
    assert store.spend_state(job.job_id)["charged_usd"] == "0"
    assert store.claim_next(worker_id="next") is None


def test_worker_blocks_queued_prompt_version_mismatch_before_model_call(
    tmp_path, monkeypatch
):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store, prompt_version="old-version")
    github = FakeGitHub()
    calls = []
    monkeypatch.setattr(
        "delivery.worker.review_pr", lambda *a, **kw: calls.append((a, kw))
    )
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None and result["status"] == "blocked"
    assert calls == []


def test_worker_blocks_malformed_cost_attestation_before_post(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)
    github = FakeGitHub()

    def invalid_cost_review(_pr, _settings, *, budget):
        store.reserve_attempt(budget.job_id, "model-attempt", "0.001")
        store.record_attempt_response(
            budget.job_id,
            "model-attempt",
            {"generation_id": "gen-test", "response_content": "[]"},
        )
        store.settle_attempt(
            budget.job_id,
            "model-attempt",
            "0.0005",
            details={
                "model": "model-x",
                "provider": "ProviderX",
                "quantization": None,
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "max_prompt_tokens": 1000,
                "max_completion_tokens": 100,
                "completion_limit_parameter": "max_completion_tokens",
                "actual_cost_usd": "not-a-number",
                "attestation_valid": True,
            },
        )
        return [
            Comment(
                path="src/a.py",
                line=1,
                severity="major",
                category="correctness",
                title="Bug",
                body="Breaks.",
                confidence=0.9,
            )
        ]

    monkeypatch.setattr("delivery.worker.review_pr", invalid_cost_review)
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
        dry_run=False,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None and result["status"] == "blocked"
    assert store.get_review_result(job.job_id)["state"] == "blocked"
    assert github.create_count == 0


def test_worker_blocks_unrecoverable_ambiguous_model_send(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)
    github = FakeGitHub()

    def timed_out_after_send(_pr, _settings, *, budget):
        store.reserve_attempt(budget.job_id, "ambiguous", "0.001")
        raise SpendAttemptUnsettled("request may have been accepted")

    monkeypatch.setattr("delivery.worker.review_pr", timed_out_after_send)
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None and result["status"] == "blocked"
    assert store.spend_state(job.job_id)["reserved_usd"] == "0.001"
    assert github.create_count == 0


def test_uncertain_review_post_is_reconciled_without_duplicate_post(
    tmp_path, monkeypatch
):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)
    github = FakeGitHub()
    review_calls = []

    def fake_review(*args, **kwargs):
        review_calls.append(1)
        return _fake_review(store)(*args, **kwargs)

    monkeypatch.setattr("delivery.worker.review_pr", fake_review)
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
        dry_run=False,
        lease_seconds=10,
    )
    now = time.time()

    first = worker.run_once(worker_id="first", now=now)
    assert first is not None
    assert first["status"] == "post_uncertain"
    assert store.get_review_result(job.job_id)["state"] == "posting"
    assert github.create_count == 1

    second = worker.run_once(worker_id="second", now=now + 11)

    assert second is not None
    assert second["status"] == "posted"
    assert store.get_review_result(job.job_id)["state"] == "posted"
    assert store.get_review_result(job.job_id)["review_id"] == 42
    assert github.create_count == 1
    assert len(review_calls) == 1


def test_definite_429_rejection_rearms_post_after_retry_after(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)
    rejected_at = []

    class RateLimitedGitHub(FakeGitHub):
        def create_review(
            self, repo, number, installation_id, *, commit_id, body, comments, event="COMMENT"
        ) -> int:
            self.create_count += 1
            if self.create_count == 1:
                time.sleep(0.2)
                rejected_at.append(time.time())
                headers = Message()
                headers["Retry-After"] = "1"
                raise HTTPError(
                    "https://api.github.com/reviews",
                    429,
                    "rate limited",
                    headers,
                    None,
                )
            self.reviews.append({"id": 43, "body": body, "commit_id": commit_id})
            return 43

    github = RateLimitedGitHub()
    review_calls = []

    def fake_review(*args, **kwargs):
        review_calls.append(1)
        return _fake_review(store)(*args, **kwargs)

    monkeypatch.setattr("delivery.worker.review_pr", fake_review)
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
        dry_run=False,
        lease_seconds=10,
    )

    rejected = worker.run_once(worker_id="first")

    assert rejected == {"job_id": job.job_id, "status": "retry_later"}
    assert store.get_review_result(job.job_id)["state"] == "ready"
    assert store.claim_next(worker_id="early", now=rejected_at[0] + 0.9) is None

    retried = worker.run_once(worker_id="second", now=rejected_at[0] + 1.1)

    assert retried == {"job_id": job.job_id, "status": "posted", "review_id": 43}
    assert store.get_review_result(job.job_id)["state"] == "posted"
    assert github.create_count == 2
    assert review_calls == [1]


def test_uncertain_post_without_remote_marker_is_blocked_not_retried(
    tmp_path, monkeypatch
):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)

    class NoCommitGitHub(FakeGitHub):
        def create_review(self, *args, **kwargs) -> int:
            self.create_count += 1
            raise TimeoutError("no response")

    github = NoCommitGitHub()
    review_calls = []

    def fake_review(*args, **kwargs):
        review_calls.append(1)
        return _fake_review(store)(*args, **kwargs)

    monkeypatch.setattr("delivery.worker.review_pr", fake_review)
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
        dry_run=False,
        lease_seconds=10,
    )
    now = time.time()

    first = worker.run_once(worker_id="first", now=now)
    assert first is not None and first["status"] == "post_uncertain"
    second = worker.run_once(worker_id="second", now=now + 11)

    assert second is not None
    assert second["status"] == "blocked"
    assert store.get_review_result(job.job_id)["state"] == "blocked"
    assert github.create_count == 1
    assert len(review_calls) == 1


def test_successful_live_post_records_remote_review_id(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)

    class SuccessfulGitHub(FakeGitHub):
        def create_review(
            self, repo, number, installation_id, *, commit_id, body, comments, event="COMMENT"
        ) -> int:
            self.create_count += 1
            self.reviews.append({"id": 43, "body": body, "commit_id": commit_id})
            return 43

    github = SuccessfulGitHub()
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store))
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
        dry_run=False,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None
    assert result == {"job_id": job.job_id, "status": "posted", "review_id": 43}
    assert store.get_review_result(job.job_id)["state"] == "posted"
    assert store.get_review_result(job.job_id)["review_id"] == 43
    assert github.create_count == 1


def _no_findings_review(store, head_sha="a" * 40):
    def review(_pr, _settings, *, budget):
        attempt_id = "model-attempt"
        store.reserve_attempt(budget.job_id, attempt_id, "0.001")
        store.record_attempt_response(
            budget.job_id,
            attempt_id,
            {"generation_id": "gen-test", "response_content": "[]"},
        )
        store.settle_attempt(
            budget.job_id,
            attempt_id,
            "0.0005",
            details={
                "model": "model-x",
                "provider": "ProviderX",
                "quantization": None,
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "max_prompt_tokens": 1000,
                "max_completion_tokens": budget.max_completion_tokens,
                "completion_limit_parameter": "max_completion_tokens",
                "actual_cost_usd": "0.0005",
                "attestation_valid": True,
            },
        )
        return []

    return review


def test_clean_pr_posts_approve_lgtm_without_comments(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)

    class ApprovingGitHub(FakeGitHub):
        def create_review(
            self, repo, number, installation_id, *, commit_id, body, comments, event="COMMENT"
        ) -> int:
            self.create_count += 1
            self.events.append(event)
            self.bodies.append(body)
            self.reviews.append({"id": 44, "body": body, "commit_id": commit_id})
            return 44

    github = ApprovingGitHub()
    github.events = []
    github.bodies = []
    monkeypatch.setattr("delivery.worker.review_pr", _no_findings_review(store))
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
        dry_run=False,
        review_body="Pascal approves this change 🐶\n\n",
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result == {"job_id": job.job_id, "status": "posted", "review_id": 44}
    assert github.create_count == 1
    assert github.events == ["APPROVE"]
    assert github.bodies[0].startswith("Pascal approves this change 🐶\n\n")
    assert store.get_review_result(job.job_id)["state"] == "posted"


def test_clean_pr_approve_is_deduped_when_lgtm_tag_already_posted(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)

    class ApprovingGitHub(FakeGitHub):
        def create_review(
            self, repo, number, installation_id, *, commit_id, body, comments, event="COMMENT"
        ) -> int:
            self.create_count += 1
            self.reviews.append({"id": 44, "body": body, "commit_id": commit_id})
            return 44

    github = ApprovingGitHub()
    # A prior APPROVE review already carries the head-stable LGTM tag.
    tag = "<!-- pascal:lgtm:owner/repo#17:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa -->"
    github.reviews.append(
        {"id": 99, "body": f"Pascal approves this change 🐶\n\n{tag}", "state": "APPROVED"}
    )
    monkeypatch.setattr("delivery.worker.review_pr", _no_findings_review(store))
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
        dry_run=False,
        lease_seconds=10,
        review_body="Pascal approves this change 🐶\n\n",
    )
    now = time.time()

    result = worker.run_once(worker_id="test", now=now)

    # Existing LGTM already on the PR head: no second APPROVE is posted.
    assert result is not None
    assert result["status"] == "posted"
    assert github.create_count == 0
    assert store.get_review_result(job.job_id)["state"] == "posted"


def test_worker_loop_polls_until_interrupted_and_one_shot_runs_once(monkeypatch):
    calls = []

    class FakeWorker:
        def run_once(self):
            calls.append(1)
            if len(calls) == 3:
                raise KeyboardInterrupt
            return None

    sleeps = []
    monkeypatch.setattr("delivery.worker.time.sleep", sleeps.append)
    worker = FakeWorker()

    run_worker_loop(worker, once=True)
    assert len(calls) == 1
    with pytest.raises(KeyboardInterrupt):
        run_worker_loop(worker, poll_seconds=0.25)
    assert len(calls) == 3
    assert sleeps == [0.25]


def test_worker_fetches_repo_context_when_flag_enabled(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)

    class ContextGitHub(FakeGitHub):
        def get_file_contents(self, repo, path, ref, installation_id):
            assert repo == "owner/repo" and installation_id == 3
            return f"// {path}@{ref[:8]}"

    github = ContextGitHub()
    captured = {}

    def context_review(pr, settings, *, budget):
        captured["files"] = pr["files"]
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", context_review)
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(repo_context=True),
        budget_usd="0.01",
        max_completion_tokens=100,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None and result["status"] == "dry_run"
    assert captured["files"][0]["context"] == "// src/a.py@aaaaaaaa"


def test_worker_skips_repo_context_when_flag_disabled(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)

    class NoContextGitHub(FakeGitHub):
        def get_file_contents(self, *a, **k):
            # Repo config/rules fetches (issue #14) are a separate,
            # always-on best-effort path; only repo *context* is gated
            # by the setting this test pins.
            path = a[1] if len(a) > 1 else ""
            if path in (".pascal/review.toml", "AGENTS.md", "CLAUDE.md", ".cursorrules") or str(path).startswith(".pascal/rules/"):
                return None
            raise AssertionError("context fetch must not run when disabled")

    github = NoContextGitHub()
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store))
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None and result["status"] == "dry_run"


class RepoRulesGitHub(FakeGitHub):
    """FakeGitHub + base/labels + .pascal files served at the BASE sha."""

    BASE_SHA = "b" * 40

    def __init__(self, files, *, labels=(), listing=("db.md",), pull_files=None):
        super().__init__()
        self.repo_files = files
        self._labels = [{"name": name} for name in labels]
        self._listing = list(listing)
        self._pull_files = pull_files
        self.refs = []

    def get_pull_request(self, repo, number, installation_id):
        pull = super().get_pull_request(repo, number, installation_id)
        pull["base"] = {"sha": self.BASE_SHA}
        pull["labels"] = self._labels
        return pull

    def list_pull_files(self, repo, number, installation_id):
        if self._pull_files is not None:
            return self._pull_files
        return super().list_pull_files(repo, number, installation_id)

    def get_file_contents(self, repo, path, ref, installation_id):
        self.refs.append(ref)
        return self.repo_files.get(path)

    def list_directory(self, repo, path, ref, installation_id):
        self.refs.append(ref)
        return list(self._listing)


def _repo_rules_worker(store, github, monkeypatch, captured):
    def capture_review(pr, settings, *, budget):
        captured["pr"] = pr
        captured["settings"] = settings
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", capture_review)
    return DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )


def test_worker_applies_repo_config_and_rules_from_base_sha(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)
    github = RepoRulesGitHub(
        files={
            ".pascal/review.toml": (
                "min_confidence = 0.9\nmax_comments = 2\n"
                'skip_paths = ["src/skip.py"]\n'
            ),
            ".pascal/rules/db.md": "---\npaths: [src/db/**]\n---\nNever raw SQL.\n",
            "AGENTS.md": "Always add tests.\n",
        },
        pull_files=[
            {"filename": "src/a.py", "patch": "@@ -1 +1 @@\n-old\n+new"},
            {"filename": "src/skip.py", "patch": "@@ -1 +1 @@\n-old\n+new"},
            {"filename": "src/db/q.py", "patch": "@@ -1 +1 @@\n-old\n+new"},
        ],
    )
    captured = {}
    worker = _repo_rules_worker(store, github, monkeypatch, captured)

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None and result["status"] == "dry_run"
    # Config + rules fetched at the base SHA, never the PR head ("a"*40).
    assert github.refs and all(ref == RepoRulesGitHub.BASE_SHA for ref in github.refs)
    # skip_paths filtered before review; rules filtered to applicable ones.
    assert [f["filename"] for f in captured["pr"]["files"]] == ["src/a.py", "src/db/q.py"]
    assert captured["pr"]["rules"] == [
        {"source": ".pascal/rules/db.md", "text": "Never raw SQL.", "paths": ["src/db/**"]},
        {"source": "AGENTS.md", "text": "Always add tests."},
    ]
    # Repo config overrides the corresponding env settings.
    assert captured["settings"].min_confidence == 0.9
    assert captured["settings"].max_comments == 2
    assert captured["settings"].allow_nits is False


def test_worker_skips_review_on_skip_label_unless_always_review(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)
    called = {}

    def fail_review(pr, settings, *, budget):
        called["yes"] = True
        raise AssertionError("label-skipped PR must not be reviewed")

    config_toml = 'skip_labels = ["skip-review"]\nalways_review_labels = ["must-review"]\n'
    monkeypatch.setattr("delivery.worker.review_pr", fail_review)
    github = RepoRulesGitHub(
        files={".pascal/review.toml": config_toml}, labels=["skip-review"]
    )
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "skipped"
    assert "yes" not in called

    # always_review wins when both labels are present.
    store2 = DeliveryStore(tmp_path / "second.sqlite3")
    _job(store2)
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store2))
    github2 = RepoRulesGitHub(
        files={".pascal/review.toml": config_toml},
        labels=["skip-review", "must-review"],
    )
    worker2 = DeliveryWorker(
        store2, cast(GitHubApp, github2), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result2 = worker2.run_once(worker_id="test", now=time.time())
    assert result2 is not None and result2["status"] == "dry_run"


def test_worker_skips_review_when_every_path_is_skipped(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)

    def fail_review(pr, settings, *, budget):
        raise AssertionError("fully-skipped PR must not be reviewed")

    monkeypatch.setattr("delivery.worker.review_pr", fail_review)
    github = RepoRulesGitHub(
        files={".pascal/review.toml": 'skip_paths = ["src/**"]\n'}
    )
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "skipped"


class StatusGitHub(FakeGitHub):
    def __init__(self, *, fail_status=False):
        super().__init__()
        self.statuses = []
        self.fail_status = fail_status

    def create_status(self, repo, sha, installation_id, state, description):
        self.statuses.append((repo, sha, installation_id, state, description))
        if self.fail_status:
            raise RuntimeError("statuses permission missing")


def test_worker_posts_pending_then_success_status(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)
    github = StatusGitHub()
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store))
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    assert github.statuses == [
        ("owner/repo", "a" * 40, 3, "pending", "Pascal review in progress"),
        ("owner/repo", "a" * 40, 3, "success", "Pascal review complete (dry run)"),
    ]


def test_worker_posts_failure_status_with_reason_when_blocked(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store, prompt_version="v-ancient")
    github = StatusGitHub()
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store))
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "blocked"
    assert result["reason"] == "unsupported prompt version"
    assert github.statuses == [
        ("owner/repo", "a" * 40, 3, "pending", "Pascal review in progress"),
        ("owner/repo", "a" * 40, 3, "failure",
         "Pascal review blocked: unsupported prompt version"),
    ]


def test_worker_status_failure_never_blocks_the_review(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)
    github = StatusGitHub(fail_status=True)
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store))
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    assert len(github.statuses) == 2  # both posts attempted, both swallowed


class ConversationalGitHub(FakeGitHub):
    def __init__(self, *, review_comments=()):
        super().__init__()
        self.issue_comments = []
        self._review_comments = list(review_comments)

    def create_issue_comment(self, repo, number, installation_id, body):
        self.issue_comments.append((repo, number, body))
        return 777

    def create_review(self, repo, number, installation_id, *, commit_id, body, comments, event="COMMENT"):
        self.create_count += 1
        self.reviews.append({"id": 44, "body": body, "commit_id": commit_id})
        return 44

    def list_review_comments(self, repo, number, installation_id):
        return list(self._review_comments)


_STORED_FINDING = {
    "path": "src/a.py", "line": 1, "side": "RIGHT",
    "body": "**[major/correctness] Bug**\n\nIt breaks.",
}


def _seed_stored_review(store, comments):
    """Persist a completed review result for PR 17 under a different head."""
    import hashlib as _hashlib

    seed = store.enqueue_review(
        delivery_id="seed-delivery",
        payload_sha256=_hashlib.sha256(b"seed").hexdigest(),
        repo="owner/repo", number=17, head_sha="c" * 40,
        installation_id=3, prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed")
    assert claim is not None and claim.job_id == seed.job_id
    store.save_review_result(
        claim.job_id, "seed-marker", {"comments": comments}, state="ready"
    )
    store.mark_review_posted(claim.job_id, "seed-marker", 42)
    store.finish(claim.job_id, claim.lease_token, now=time.time(), state="complete")


def test_worker_drains_explain_command_with_stored_finding_reply(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_stored_review(store, [_STORED_FINDING])
    store.record_command(
        repo="owner/repo", number=17, installation_id=3,
        command="explain", argument="1", actor="alice",
    )
    _job(store)
    github = ConversationalGitHub()
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store))
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100, dry_run=False,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "posted"
    assert len(github.issue_comments) == 1
    repo, number, body = github.issue_comments[0]
    assert (repo, number) == ("owner/repo", 17)
    assert body.startswith("@alice Finding #1 of 1 at `src/a.py:1`:")
    assert "**[major/correctness] Bug**" in body
    assert "push a new commit to re-run the review" in body
    assert store.pending_commands() == []


def test_worker_drains_review_command_and_enqueues_current_head(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.record_command(
        repo="owner/repo", number=17, installation_id=3, command="review", actor="alice",
    )
    github = ConversationalGitHub()
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store))
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    # No job was queued by the webhook: the drain enqueues at the current
    # head (FakeGitHub reports "a"*40) and this same run_once claims it.
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    assert store.pending_commands() == []


def test_worker_explain_replies_for_usage_and_out_of_range(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_stored_review(store, [_STORED_FINDING])
    store.record_command(repo="owner/repo", number=17, installation_id=3,
                         command="explain", argument="5", actor="bob")
    store.record_command(repo="owner/repo", number=17, installation_id=3,
                         command="explain", actor="bob")
    github = ConversationalGitHub()
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100, dry_run=False,
    )
    assert worker.run_once(worker_id="test", now=time.time()) is None
    bodies = [body for _, _, body in github.issue_comments]
    assert len(bodies) == 2
    assert "couldn't find finding #5" in bodies[0]
    assert "Usage: `@pascal explain <finding-number>`" in bodies[1]
    assert store.pending_commands() == []


def test_worker_explain_with_unicode_digit_argument_gets_usage_reply(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_stored_review(store, [_STORED_FINDING])
    store.record_command(repo="owner/repo", number=17, installation_id=3,
                         command="explain", argument="²", actor="bob")
    github = ConversationalGitHub()
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100, dry_run=False,
    )
    assert worker.run_once(worker_id="test", now=time.time()) is None
    assert len(github.issue_comments) == 1
    assert "Usage: `@pascal explain <finding-number>`" in github.issue_comments[0][2]
    assert store.pending_commands() == []


def test_worker_explain_dry_run_posts_nothing_but_consumes_command(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_stored_review(store, [_STORED_FINDING])
    store.record_command(repo="owner/repo", number=17, installation_id=3,
                         command="explain", argument="1", actor="alice")
    github = ConversationalGitHub()
    worker = DeliveryWorker(  # dry_run defaults to True: no GitHub POSTs
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    assert worker.run_once(worker_id="test", now=time.time()) is None
    assert github.issue_comments == []
    assert store.pending_commands() == []


def test_worker_retries_command_after_transient_failure(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_stored_review(store, [_STORED_FINDING])
    store.record_command(repo="owner/repo", number=17, installation_id=3,
                         command="explain", argument="1", actor="alice")

    class FlakyGitHub(ConversationalGitHub):
        def __init__(self):
            super().__init__()
            self.attempts = 0

        def create_issue_comment(self, repo, number, installation_id, body):
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("transient 502")
            return super().create_issue_comment(repo, number, installation_id, body)

    github = FlakyGitHub()
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100, dry_run=False,
    )
    assert worker.run_once(worker_id="test", now=time.time()) is None
    assert len(store.pending_commands()) == 1  # failure left it pending
    assert worker.run_once(worker_id="test", now=time.time()) is None
    assert github.attempts == 2
    assert store.pending_commands() == []


def test_worker_polls_reaction_feedback_for_stored_findings(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_stored_review(store, [_STORED_FINDING])
    _job(store)
    github = ConversationalGitHub(review_comments=[
        {"id": 99, "path": "src/a.py", "line": 1, "body": _STORED_FINDING["body"],
         "reactions": {"+1": 2, "-1": 1, "total_count": 3}},
        {"id": 100, "path": "src/other.py", "line": 1, "body": "not pascal's",
         "reactions": {"+1": 5}},
    ])
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store))
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    rows = store.feedback_for("owner/repo", 17)
    assert [(r["comment_id"], r["sentiment"], r["reaction_count"]) for r in rows] == [
        (99, "negative", 1), (99, "positive", 2),
    ]


class LinkedIssueGitHub(FakeGitHub):
    def __init__(self, *, body="Closes #42", issue=None, fail=False):
        super().__init__()
        self._body = body
        self._issue = issue
        self._fail = fail
        self.issue_calls = []

    def get_pull_request(self, repo, number, installation_id):
        pull = super().get_pull_request(repo, number, installation_id)
        pull["body"] = self._body
        return pull

    def get_issue(self, repo, number, installation_id):
        self.issue_calls.append((repo, number, installation_id))
        if self._fail:
            raise RuntimeError("404 Not Found")
        return self._issue


def test_worker_fetches_linked_issue_context_from_pr_body(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)
    github = LinkedIssueGitHub(issue={
        "number": 42, "title": "Crash on save", "body": "It crashes.", "state": "open",
    })
    captured = {}

    def capture_review(pr, settings, *, budget):
        captured["pr"] = pr
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", capture_review)
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    assert github.issue_calls == [("owner/repo", 42, 3)]
    assert captured["pr"]["linked_issues"] == [
        {"number": 42, "title": "Crash on save", "body": "It crashes.", "state": "open"},
    ]


def test_worker_linked_issue_failure_degrades_to_no_context(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)
    github = LinkedIssueGitHub(fail=True)
    captured = {}

    def capture_review(pr, settings, *, budget):
        captured["pr"] = pr
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", capture_review)
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    assert captured["pr"]["linked_issues"] == []


def test_worker_poll_records_finding_identity(tmp_path, monkeypatch):
    from delivery.worker import _finding_identity

    key, path, title = _finding_identity(_STORED_FINDING)
    assert (path, title) == ("src/a.py", "Bug")
    assert len(key) == 16
    # Stable across comments of the same finding kind, distinct otherwise.
    assert _finding_identity({**_STORED_FINDING, "line": 99})[0] == key
    assert _finding_identity({**_STORED_FINDING, "body": "**[minor] Other**\n\nx"})[0] != key


def test_worker_feeds_feedback_memory_into_review(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)

    def record(comment_id, sentiment, count, key, title):
        store.record_feedback(
            repo="owner/repo", number=17, comment_id=comment_id,
            sentiment=sentiment, reaction_count=count,
            finding_key=key, path="src/a.py", finding_title=title,
        )

    record(301, "positive", 3, "key-win", "Useful check")
    record(301, "negative", 1, "key-win", "Useful check")
    record(302, "negative", 4, "key-lose", "Noisy check")
    record(303, "positive", 2, "key-tie", "Tie check")
    record(303, "negative", 2, "key-tie", "Tie check")

    captured = {}

    def capture_review(pr, settings, *, budget):
        captured["pr"] = pr
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", capture_review)
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    assert captured["pr"]["feedback_memory"] == [
        {"path": "src/a.py", "finding_title": "Noisy check", "signal": "often-refuted",
         "positive": 0, "negative": 4},
        {"path": "src/a.py", "finding_title": "Useful check", "signal": "confirmed-useful",
         "positive": 3, "negative": 1},
    ]


def _stored(path, line, title):
    return {"path": path, "line": line,
            "body": f"**[major/correctness] {title}**\n\nbody text"}


def test_find_addressed_matches_by_location_or_title():
    from delivery.worker import find_addressed

    prior = [
        _stored("src/a.py", 10, "Bug"),
        _stored("src/a.py", 50, "Gone"),
        _stored("src/a.py", 100, "Moved"),
    ]
    new = [
        _stored("src/a.py", 12, "Retitled bug"),   # location match (±3)
        _stored("src/a.py", 80, "Moved"),          # title match, moved line
    ]
    assert find_addressed(prior, new, "a" * 40) == [
        {"path": "src/a.py", "line": 50, "title": "Gone", "head_sha": "a" * 40},
    ]
    assert find_addressed(prior, prior, "a" * 40) == []


def test_worker_annotates_addressed_prior_findings_in_result(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_stored_review(store, [_stored("src/a.py", 50, "Old bug")])
    job = _job(store)
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store))
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    stored = store.get_review_result(job.job_id)["result"]
    assert stored["addressed"] == [
        {"path": "src/a.py", "line": 50, "title": "Old bug", "head_sha": "a" * 40},
    ]


def test_review_body_includes_addressed_section_and_keeps_default(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
        comment_body="Pascal at your service 🐶\n\n",
    )
    addressed = [{"path": "src/a.py", "line": 50, "title": "Old bug",
                  "head_sha": "a" * 40}]
    body = worker._review_body(
        {"summary": "Update.", "addressed": addressed}, "COMMENT"
    )
    assert body == (
        "Update.\n\nAddressed in aaaaaaa:\n- `src/a.py:50` Old bug\n\n"
        "Pascal at your service 🐶\n\n"
    )
    # No addressed entries: body composition is unchanged.
    assert worker._review_body({"summary": "Update."}, "COMMENT") == (
        "Update.\n\nPascal at your service 🐶\n\n"
    )
    assert worker._review_body({}, "COMMENT") == "Pascal at your service 🐶\n\n"


def _enqueue_mode(store, pass_mode):
    return store.enqueue_review(
        delivery_id=f"delivery-{pass_mode}",
        payload_sha256="a" * 64,
        repo="owner/repo", number=17, head_sha="a" * 40,
        installation_id=3, prompt_version=PROMPT_VERSION, pass_mode=pass_mode,
    )


def test_worker_executes_claimed_pass_mode(tmp_path, monkeypatch):
    """Regression #48: enqueued pass_mode reaches review_pr via settings."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _enqueue_mode(store, "per_file")
    seen = {}

    def capture_review(pr, settings, *, budget):
        seen["pass_mode"] = settings.pass_mode
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", capture_review)
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(pass_mode="single"),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    assert seen["pass_mode"] == "per_file"


def test_worker_single_claim_falls_back_to_env_pass_mode(tmp_path, monkeypatch):
    """Webhook-stamped 'single' jobs keep the env-configured mode."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)  # pass_mode defaults to 'single' at enqueue
    seen = {}

    def capture_review(pr, settings, *, budget):
        seen["pass_mode"] = settings.pass_mode
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", capture_review)
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(pass_mode="experts"),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    assert seen["pass_mode"] == "experts"


def test_worker_blocks_unknown_claimed_pass_mode(tmp_path, monkeypatch):
    import sqlite3

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _enqueue_mode(store, "single")
    # Simulate a legacy row enqueued before enqueue-side validation (#70).
    with sqlite3.connect(tmp_path / "delivery.sqlite3") as conn:
        conn.execute("UPDATE review_jobs SET pass_mode = 'bogus-mode'")

    def fail_review(pr, settings, *, budget):
        raise AssertionError("unknown pass mode must not be reviewed")

    monkeypatch.setattr("delivery.worker.review_pr", fail_review)
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "blocked"


def _seed_ready_result(store, *, comments, rejected):
    job = _job(store)
    result = {
        "repo": "owner/repo", "number": 17, "head_sha": "a" * 40,
        "prompt_version": PROMPT_VERSION, "summary": "",
        "comments": comments, "rejected_comments": rejected,
        "attestation": {"valid": True}, "outcome": "ready",
    }
    store.save_review_result(job.job_id, f"marker-{job.job_id}", result, state="ready")
    return job


def test_worker_resume_never_approves_when_findings_were_rejected(
    tmp_path, monkeypatch
):
    """Regression #66: crash recovery must mirror the live no-approve path."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_ready_result(
        store, comments=[], rejected=[{"title": "noise", "reason": "line_not_added"}]
    )
    github = ConversationalGitHub()
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100, dry_run=False,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "no_comments"
    assert github.create_count == 0  # nothing posted, certainly no APPROVE


def test_worker_resume_approves_only_truly_clean_result(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_ready_result(store, comments=[], rejected=[])
    events = []

    class RecordingGitHub(ConversationalGitHub):
        def create_review(self, repo, number, installation_id, *, commit_id,
                          body, comments, event="COMMENT"):
            events.append(event)
            return super().create_review(
                repo, number, installation_id, commit_id=commit_id,
                body=body, comments=comments, event=event,
            )

    github = RecordingGitHub()
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100, dry_run=False,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "posted"
    assert events == ["APPROVE"]


def test_worker_renews_lease_during_long_review(tmp_path, monkeypatch):
    """Regression #67: a long review extends its lease instead of losing it."""
    import time as _time

    class CountingStore(DeliveryStore):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.renewals = 0

        def renew_lease(self, job_id, lease_token, **kw):
            renewed = super().renew_lease(job_id, lease_token, **kw)
            if renewed:
                self.renewals += 1
            return renewed

    store = CountingStore(tmp_path / "delivery.sqlite3")
    _job(store)
    real_review = _fake_review(store)

    def slow_review(pr, settings, *, budget):
        _time.sleep(0.4)
        return real_review(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", slow_review)
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(),
        budget_usd="0.01", max_completion_tokens=100, lease_seconds=0.3,
    )
    result = worker.run_once(worker_id="test", now=_time.time())
    assert result is not None and result["status"] == "dry_run"
    assert store.renewals >= 1


def test_lease_renewal_loop_stops_at_max_total_age(tmp_path, monkeypatch):
    """Regression #67 review: hung reviews must let the lease expire."""
    import threading
    import types as _types

    import delivery.worker as worker_mod

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    renewals = {"n": 0}

    def counting_renew(job_id, lease_token, **kw):
        renewals["n"] += 1
        return True

    store.renew_lease = counting_renew  # instance attr: called unbound
    monkeypatch.setattr(worker_mod, "_MAX_TOTAL_LEASE_S", 0.05)
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(),
        budget_usd="0.01", max_completion_tokens=100, lease_seconds=0.06,
    )
    claim = _types.SimpleNamespace(job_id="job-x", lease_token="tok")
    stop = threading.Event()
    thread = threading.Thread(
        target=worker._renew_lease_loop, args=(claim, stop), daemon=True
    )
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()  # gave up on its own, no stop signal
    assert 1 <= renewals["n"] < 50


def test_lease_renewal_loop_warns_on_persistent_failure(tmp_path, monkeypatch, caplog):
    import logging
    import threading
    import types as _types

    import delivery.worker as worker_mod

    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def always_fail(job_id, lease_token, **kw):
        raise RuntimeError("db gone")

    store.renew_lease = always_fail
    monkeypatch.setattr(worker_mod, "_MAX_TOTAL_LEASE_S", 0.05)
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(),
        budget_usd="0.01", max_completion_tokens=100, lease_seconds=0.06,
    )
    claim = _types.SimpleNamespace(job_id="job-x", lease_token="tok")
    stop = threading.Event()
    thread = threading.Thread(
        target=worker._renew_lease_loop, args=(claim, stop), daemon=True
    )
    with caplog.at_level(logging.WARNING, logger="delivery.worker"):
        thread.start()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert "failing repeatedly" in caplog.text


def test_worker_finish_reports_lease_lost_to_stale_worker(tmp_path, monkeypatch):
    """Regression #68: stale worker must not report posted/complete."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _seed_ready_result(store, comments=[], rejected=[])
    store.mark_review_posted(job.job_id, f"marker-{job.job_id}", 42)
    stale = store.claim_next(worker_id="w1", now=1000.0, lease_seconds=0.1)
    assert stale is not None and stale.job_id == job.job_id
    fresh = store.claim_next(worker_id="w2", now=1001.0, lease_seconds=1800.0)
    assert fresh is not None and fresh.lease_token != stale.lease_token

    github = ConversationalGitHub()
    worker = DeliveryWorker(
        store, cast(GitHubApp, github), _settings(),
        budget_usd="0.01", max_completion_tokens=100, dry_run=False,
    )
    prior = store.get_review_result(job.job_id)
    result = worker._resume(stale, prior, now=1002.0)
    assert result == {"job_id": job.job_id, "status": "lease_lost"}
    assert github.create_count == 0


def test_worker_finish_helper_true_for_current_owner(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)
    claim = store.claim_next(worker_id="w1", now=1000.0, lease_seconds=1800.0)
    assert claim is not None
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    assert worker._finish(claim, now=1001.0, state="complete") is True


def test_worker_records_verify_failed_in_result(tmp_path, monkeypatch):
    """Regression #69: the saved result carries the verify flag for audit."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)

    def flagging_review(pr, settings, *, budget):
        pr["verify_failed"] = True
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", flagging_review)
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
    )
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    assert store.get_review_result(job.job_id)["result"]["verify_failed"] is True


def test_worker_threads_rpc_cap_for_split_pass_modes(tmp_path, monkeypatch):
    """Regression #75: experts/per_file budgets carry a divisible RPC cap;
    single-pass keeps max_rpc_cost_usd=None (ledger limit still bounds)."""
    from decimal import Decimal

    for mode, expected_cap in (
        ("experts", Decimal("0.30")),
        ("per_file", Decimal("0.30")),
        ("single", None),
    ):
        store = DeliveryStore(tmp_path / f"{mode}.sqlite3")
        _job(store)
        seen = {}

        def capture_review(pr, settings, *, budget):
            seen["budget"] = budget
            seen["pass_mode"] = settings.pass_mode
            return _fake_review(store)(pr, settings, budget=budget)

        monkeypatch.setattr("delivery.worker.review_pr", capture_review)
        worker = DeliveryWorker(
            store, cast(GitHubApp, FakeGitHub()), _settings(pass_mode=mode),
            budget_usd="0.30", max_completion_tokens=100,
        )
        result = worker.run_once(worker_id="test", now=time.time())
        assert result is not None and result["status"] == "dry_run", mode
        assert seen["budget"].max_rpc_cost_usd == expected_cap, mode
        if expected_cap is not None:
            assert seen["budget"].for_batch(3).max_rpc_cost_usd == Decimal("0.10")


def test_worker_fetches_contract_context_from_base_sha(tmp_path, monkeypatch):
    """#27: config-named in-repo contracts ride along as prompt context."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)
    github = RepoRulesGitHub(files={
        ".pascal/review.toml": 'context_files = ["@file:openapi.yaml"]\n',
        "openapi.yaml": "openapi: 3.0.0\n",
    })
    captured = {}
    worker = _repo_rules_worker(store, github, monkeypatch, captured)
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    assert captured["pr"]["contracts"] == [
        {"source": "openapi.yaml", "text": "openapi: 3.0.0\n"},
    ]
    assert github.refs and all(ref == RepoRulesGitHub.BASE_SHA for ref in github.refs)


def test_review_body_renders_walkthrough_extras(tmp_path):
    """#28: effort/merge_risk render above findings; bogus values ignored."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    worker = DeliveryWorker(
        store, cast(GitHubApp, FakeGitHub()), _settings(),
        budget_usd="0.01", max_completion_tokens=100,
        comment_body="Pascal at your service 🐶\n\n",
    )
    body = worker._review_body(
        {"summary": "Update.", "effort": 3, "merge_risk": "HIGH"}, "COMMENT"
    )
    assert body == (
        "Update.\n\n**Review effort:** 3/5 · **Merge risk:** high\n\n"
        "Pascal at your service 🐶\n\n"
    )
    # Invalid stored values never render.
    body = worker._review_body(
        {"summary": "Update.", "effort": 9, "merge_risk": "scary"}, "COMMENT"
    )
    assert body == "Update.\n\nPascal at your service 🐶\n\n"
    body = worker._review_body(
        {"effort": True, "merge_risk": "low"}, "COMMENT"
    )
    assert body == "**Merge risk:** low\n\nPascal at your service 🐶\n\n"


class CrossRepoGitHub(RepoRulesGitHub):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.searches = []

    def search_code(self, repo, query, installation_id):
        self.searches.append((repo, query))
        return [{"path": "src/caller.py", "snippet": "helper() called"}]


def test_worker_fetches_cross_repo_call_sites(tmp_path, monkeypatch):
    """#30: symbols defined in the diff are searched in linked repos."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)
    github = CrossRepoGitHub(
        files={
            ".pascal/review.toml": 'linked_repos = ["owner/sibling"]\n',
            "openapi.yaml": "unused\n",
        },
        pull_files=[
            {
                "filename": "src/a.py",
                "patch": "@@ -1 +1,3 @@\n x = 1\n+def helper():\n+    return 1\n",
            },
        ],
    )
    captured = {}
    worker = _repo_rules_worker(store, github, monkeypatch, captured)
    result = worker.run_once(worker_id="test", now=time.time())
    assert result is not None and result["status"] == "dry_run"
    assert github.searches == [("owner/sibling", "helper")]
    contracts = captured["pr"]["contracts"]
    assert contracts and contracts[-1]["source"] == "owner/sibling:src/caller.py"
    assert "helper() called" in contracts[-1]["text"]


def test_worker_truncates_context_to_total_budget(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)
    # Shrink the caps so the test exercises truncation with small strings.
    monkeypatch.setattr("delivery.worker._CONTEXT_MAX_TOTAL_CHARS", 10)
    monkeypatch.setattr("delivery.worker._CONTEXT_MAX_FILES", 2)

    class BigContextGitHub(FakeGitHub):
        def get_file_contents(self, repo, path, ref, installation_id):
            return "x" * 100  # far larger than the remaining budget

    github = BigContextGitHub()
    captured = {}

    def context_review(pr, settings, *, budget):
        captured["files"] = pr["files"]
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", context_review)
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(repo_context=True),
        budget_usd="0.01",
        max_completion_tokens=100,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None and result["status"] == "dry_run"
    total = sum(len(f.get("context") or "") for f in captured["files"])
    assert total <= 10  # never exceeds the documented total cap


def test_worker_runs_review_with_queued_prompt_version(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)  # stamps PROMPT_VERSION, even if env defaults elsewhere
    github = FakeGitHub()
    seen = {}

    def capture_review(pr, settings, *, budget):
        seen["prompt_version"] = settings.prompt_version
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", capture_review)
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None and result["status"] == "dry_run"
    assert seen["prompt_version"] == PROMPT_VERSION


def test_worker_prepends_summary_to_posted_review_body(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _job(store)

    class SummarizingGitHub(FakeGitHub):
        def create_review(
            self, repo, number, installation_id, *, commit_id, body, comments, event="COMMENT"
        ) -> int:
            self.create_count += 1
            self.bodies.append(body)
            self.reviews.append({"id": 45, "body": body, "commit_id": commit_id})
            return 45

    github = SummarizingGitHub()
    github.bodies = []

    def summary_review(pr, settings, *, budget):
        pr["summary"] = "Adds the refund flow and tightens auth."
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", summary_review)
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
        dry_run=False,
        comment_body="Pascal at your service 🐶\n\n",
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None and result["status"] == "posted"
    body = github.bodies[0]
    assert body.startswith("Adds the refund flow and tightens auth.\n\n")
    assert "Pascal at your service 🐶\n\n" in body
    assert "<!-- pascal:" in body  # idempotency marker preserved


def test_worker_stores_summary_in_dry_run_result(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _job(store)

    def summary_review(pr, settings, *, budget):
        pr["summary"] = "Dry-run summary text."
        return _fake_review(store)(pr, settings, budget=budget)

    monkeypatch.setattr("delivery.worker.review_pr", summary_review)
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, FakeGitHub()),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None and result["status"] == "dry_run"
    assert store.get_review_result(job.job_id)["result"]["summary"] == "Dry-run summary text."



def test_signed_webhook_flows_through_queue_to_dry_run_result(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    secret = "test-webhook-secret"
    payload = {
        "action": "opened",
        "installation": {"id": 3},
        "repository": {"full_name": "owner/repo"},
        "pull_request": {"number": 17, "draft": False, "head": {"sha": "a" * 40}},
    }
    raw = json.dumps(payload, separators=(",", ":")).encode()
    signature = hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
    headers = {
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": "delivery-1",
        "X-Hub-Signature-256": f"sha256={signature}",
    }
    status, _ = handle_webhook(headers, raw, secret, store)
    assert status == 202

    github = FakeGitHub()
    monkeypatch.setattr("delivery.worker.review_pr", _fake_review(store))
    worker = DeliveryWorker(
        store,
        cast(GitHubApp, github),
        _settings(),
        budget_usd="0.01",
        max_completion_tokens=100,
    )

    result = worker.run_once(worker_id="test", now=time.time())

    assert result is not None and result["status"] == "dry_run"
    assert github.create_count == 0
    assert store.claim_next(worker_id="after") is None
