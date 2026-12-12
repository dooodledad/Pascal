from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import sqlite3

import pytest

from delivery.store import (
    BudgetExceeded,
    DeadLetter,
    DeliveryStore,
    SpendSettlementConflict,
    UnresolvedSpendAttempt,
)


def _enqueue(
    store,
    *,
    delivery_id="delivery-1",
    digest="a" * 64,
    repo="owner/repo",
    number=17,
    head_sha="a" * 40,
    installation_id=3,
    prompt_version="v5",
    pass_mode="single"
):
    return store.enqueue_review(
        delivery_id=delivery_id,
        payload_sha256=digest,
        repo=repo,
        number=number,
        head_sha=head_sha,
        installation_id=installation_id,
        prompt_version=prompt_version,
        pass_mode=pass_mode,
    )


def test_commands_are_recorded_drained_once_and_validated(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    command_id = store.record_command(
        repo="owner/repo", number=17, installation_id=3, command="explain",
        argument="2", actor="alice", source_comment_id=42,
    )
    pending = store.pending_commands()
    assert [c["command_id"] for c in pending] == [command_id]
    assert pending[0]["command"] == "explain" and pending[0]["argument"] == "2"
    assert store.mark_command_processed(command_id) is True
    assert store.mark_command_processed(command_id) is False  # already processed
    assert store.pending_commands() == []
    with pytest.raises(ValueError):
        store.record_command(repo="owner/repo", number=17, installation_id=3, command="merge")
    with pytest.raises(ValueError):
        store.record_command(repo="not-a-repo", number=17, installation_id=3, command="review")


@pytest.mark.parametrize("source_kind", [None, "issue_comment"])
def test_command_recording_is_idempotent_per_source_comment(tmp_path, source_kind):
    # Kindless rows never dedupe (#346: the partial unique index only
    # covers rows carrying both id and kind); kinded rows do.
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    kwargs = dict(repo="owner/repo", number=17, installation_id=3,
                  command="explain", argument="1", actor="alice",
                  source_comment_id=42, source_kind=source_kind)
    first = store.record_command(**kwargs)
    second = store.record_command(**kwargs)  # redelivered webhook
    if source_kind is None:
        assert second != first
        assert len(store.pending_commands(limit=5)) == 2
    else:
        assert second == first
        assert len(store.pending_commands()) == 1


def test_command_dedupe_scopes_to_comment_kind(tmp_path):
    """Regression #346: GitHub issues the same numeric id in both the
    issue-comment and review-comment sequences. Same id + different
    kind must queue TWO commands; same kind + same id dedupes."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    common = dict(repo="owner/repo", installation_id=3, source_comment_id=555)
    issue_cmd = store.record_command(
        number=17, command="review", source_kind="issue_comment", **common,
    )
    review_cmd = store.record_command(
        number=18, command="explain", argument="1",
        source_kind="pull_request_review_comment", **common,
    )
    assert review_cmd != issue_cmd
    pending = store.pending_commands(limit=5)
    # Order-insensitive: created_at ties break on the random command_id.
    assert sorted((p["number"], p["command"], p["source_kind"]) for p in pending) == [
        (17, "review", "issue_comment"),
        (18, "explain", "pull_request_review_comment"),
    ]
    # Redelivery of the same kind+id still returns the original id.
    assert store.record_command(
        number=17, command="review", source_kind="issue_comment", **common,
    ) == issue_cmd
    assert len(store.pending_commands(limit=5)) == 2
    with pytest.raises(ValueError, match="source comment kind"):
        store.record_command(
            number=17, command="review", source_kind="bogus", **common,
        )


def test_command_source_kind_migrates_legacy_rows(tmp_path):
    """Regression #346: a pre-kind DB gains the column backfilled to
    issue_comment and the kind-scoped unique index replaces the old
    (repo, source_comment_id) one."""
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE pascal_commands ("
            "command_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
            "number INTEGER NOT NULL, installation_id INTEGER NOT NULL, "
            "command TEXT NOT NULL, argument TEXT, actor TEXT, "
            "source_comment_id INTEGER, created_at REAL NOT NULL, "
            "processed_at REAL)"
        )
        conn.execute(
            "CREATE UNIQUE INDEX idx_pascal_commands_source "
            "ON pascal_commands(repo, source_comment_id) "
            "WHERE source_comment_id IS NOT NULL"
        )
        conn.execute(
            "INSERT INTO pascal_commands VALUES "
            "('legacy-1', 'owner/repo', 17, 3, 'review', NULL, 'alice', 555, 1.0, NULL)"
        )
        conn.commit()
    store = DeliveryStore(path)
    pending = store.pending_commands()
    assert [p["source_kind"] for p in pending] == ["issue_comment"]
    # The other namespace's id 555 now queues instead of colliding.
    assert store.record_command(
        repo="owner/repo", number=18, installation_id=3, command="explain",
        argument="1", source_comment_id=555,
        source_kind="pull_request_review_comment",
    ) != "legacy-1"
    # And the legacy row still dedupes within its backfilled kind.
    assert store.record_command(
        repo="owner/repo", number=17, installation_id=3, command="review",
        source_comment_id=555, source_kind="issue_comment",
    ) == "legacy-1"


def test_command_source_kind_migration_repairs_interrupted_swap(tmp_path):
    """Regression #346 review: an init interrupted after the ALTER but
    before the index swap leaves the column present with the OLD
    index in place; the next init must still finish the migration
    (the swap is gated on the index definition, not the column)."""
    path = tmp_path / "interrupted.sqlite3"
    # The hand-built table mirrors every column pending_commands()/
    # record_command() touch (incl. argument/actor), so the only
    # anomaly under test is source_kind present + OLD index in place.
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE pascal_commands ("
            "command_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
            "number INTEGER NOT NULL, installation_id INTEGER NOT NULL, "
            "command TEXT NOT NULL, argument TEXT, actor TEXT, "
            "source_comment_id INTEGER, source_kind TEXT, "
            "created_at REAL NOT NULL, processed_at REAL, "
            "claimed_at REAL, claim_token TEXT)"
        )
        conn.execute(
            "CREATE UNIQUE INDEX idx_pascal_commands_source "
            "ON pascal_commands(repo, source_comment_id) "
            "WHERE source_comment_id IS NOT NULL"
        )
        conn.execute(
            "INSERT INTO pascal_commands "
            "(command_id, repo, number, installation_id, command, "
            "source_comment_id, created_at) VALUES "
            "('legacy-1', 'owner/repo', 17, 3, 'review', 555, 1.0)"
        )
        conn.commit()
    store = DeliveryStore(path)
    # Backfill landed even though the column pre-existed.
    assert store.pending_commands()[0]["source_kind"] == "issue_comment"
    # The kind-scoped index replaced the old one: the other namespace
    # queues, and upserts stop erroring with an unmatched conflict target.
    assert store.record_command(
        repo="owner/repo", number=18, installation_id=3, command="explain",
        argument="1", source_comment_id=555,
        source_kind="pull_request_review_comment",
    ) != "legacy-1"
    assert store.record_command(
        repo="owner/repo", number=17, installation_id=3, command="review",
        source_comment_id=555, source_kind="issue_comment",
    ) == "legacy-1"
    # Re-running init on the repaired DB is a stable no-op.
    DeliveryStore(path)
    assert len(store.pending_commands(limit=5)) == 2


def test_command_claim_lease_excludes_concurrent_workers(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    command_id = store.record_command(
        repo="owner/repo", number=17, installation_id=3, command="review",
    )
    assert store.claim_command(command_id, "token-a", now=1000.0) is True
    assert store.claim_command(command_id, "token-b", now=1001.0) is False
    assert store.pending_commands(now=1001.0) == []  # leased: invisible
    # Wrong-token mark/release are no-ops; the owner can release for retry.
    assert store.mark_command_processed(command_id, claim_token="token-b") is False
    assert store.release_command(command_id, "token-a") is True
    assert store.claim_command(command_id, "token-b", now=1002.0) is True
    assert store.mark_command_processed(command_id, claim_token="token-b", now=1003.0) is True
    assert store.pending_commands(now=1004.0) == []
    # An expired lease (crashed worker) becomes reclaimable.
    other = store.record_command(
        repo="owner/repo", number=18, installation_id=3, command="review",
    )
    assert store.claim_command(other, "token-a", now=1000.0) is True
    assert store.claim_command(other, "token-b", now=1000.0 + 301.0) is True


def test_feedback_upserts_reaction_counts(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.record_feedback(repo="owner/repo", number=17, comment_id=9,
                          sentiment="positive", reaction_count=2)
    store.record_feedback(repo="owner/repo", number=17, comment_id=9,
                          sentiment="positive", reaction_count=5)
    store.record_feedback(repo="owner/repo", number=17, comment_id=9,
                          sentiment="negative", reaction_count=1)
    # feedback_for was deleted (#388): read the rows back via SQL.
    with sqlite3.connect(tmp_path / "delivery.sqlite3") as conn:
        rows = conn.execute(
            "SELECT comment_id, sentiment, reaction_count "
            "FROM comment_feedback WHERE repo = 'owner/repo' "
            "ORDER BY comment_id, sentiment"
        ).fetchall()
    assert rows == [(9, "negative", 1), (9, "positive", 5)]
    with pytest.raises(ValueError):
        store.record_feedback(repo="owner/repo", number=17, comment_id=9,
                              sentiment="meh", reaction_count=1)


def test_feedback_memory_aggregates_by_finding_key(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def record(number, comment_id, sentiment, count, key):
        store.record_feedback(
            repo="owner/repo", number=number, comment_id=comment_id,
            sentiment=sentiment, reaction_count=count,
            finding_key=key, path="src/a.py", finding_title="Bug",
        )

    # Same finding across two PRs/comments: 3 positive, 1 negative total.
    record(17, 201, "positive", 2, "key-a")
    record(19, 202, "positive", 1, "key-a")
    record(19, 202, "negative", 1, "key-a")
    # Below the min_total threshold: excluded.
    record(17, 203, "positive", 1, "key-b")
    # No finding identity (pre-#18 rows): never in the memory window.
    store.record_feedback(repo="owner/repo", number=17, comment_id=204,
                          sentiment="positive", reaction_count=9)

    memory = store.feedback_memory("owner/repo")
    assert memory == [{
        "finding_key": "key-a", "path": "src/a.py", "finding_title": "Bug",
        "positive": 3, "negative": 1,
    }]
    with pytest.raises(ValueError):
        store.record_feedback(
            repo="owner/repo", number=17, comment_id=205, sentiment="positive",
            reaction_count=1, finding_title="x" * 301,
        )


def _save_posted(store, job, marker, result):
    store.save_review_result(job.job_id, marker, result, state="ready")
    store.mark_review_posted(job.job_id, marker, 42)


def test_previous_review_result_excludes_current_head(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    old = _enqueue(store, delivery_id="d-old", digest="c" * 64, head_sha="c" * 40)
    new = _enqueue(store, delivery_id="d-new", digest="d" * 64, head_sha="d" * 40)
    _save_posted(store, old, "marker-old", {"comments": []})
    _save_posted(store, new, "marker-new", {"comments": [{"path": "x"}]})

    prior = store.previous_review_result("owner/repo", 17, exclude_head_sha="d" * 40)
    assert prior == {"head_sha": "c" * 40, "result": {"comments": []}}
    assert store.previous_review_result(
        "owner/repo", 17, exclude_head_sha="c" * 40
    )["head_sha"] == "d" * 40
    assert store.previous_review_result("owner/repo", 99, exclude_head_sha="d" * 40) is None
    with pytest.raises(ValueError):
        store.previous_review_result("owner/repo", 17, exclude_head_sha="nope")


def test_previous_review_result_skips_blocked_and_dry_run(tmp_path):
    """Regression #79: undelivered results are not the prior review."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    posted = _enqueue(store, delivery_id="d-posted", digest="b" * 64, head_sha="b" * 40)
    dry = _enqueue(store, delivery_id="d-dry", digest="c" * 64, head_sha="c" * 40)
    blocked = _enqueue(store, delivery_id="d-blocked", digest="d" * 64, head_sha="d" * 40)
    _save_posted(store, posted, "marker-posted", {"comments": [{"path": "real"}]})
    store.save_review_result(dry.job_id, "marker-dry", {"comments": [{"path": "dry"}]},
                             state="dry_run")
    store.save_review_result(blocked.job_id, "marker-blocked",
                             {"comments": [{"path": "blocked"}]}, state="blocked")

    # Newest different-head rows are blocked/dry-run: both skipped in
    # favor of the older posted review.
    prior = store.previous_review_result("owner/repo", 17, exclude_head_sha="d" * 40)
    assert prior == {"head_sha": "b" * 40, "result": {"comments": [{"path": "real"}]}}
    # Excluding the posted head too: nothing posted remains.
    assert store.previous_review_result(
        "owner/repo", 17, exclude_head_sha="b" * 40
    ) is None


def test_latest_review_comments_reads_newest_posted_result(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    comments = [{"path": "src/a.py", "line": 1, "body": "**[major] Bug**\n\nIt breaks."}]
    _save_posted(store, job, "marker-1", {"comments": comments})
    assert store.latest_review_comments("owner/repo", 17) == comments
    assert store.latest_review_comments("owner/repo", 99) == []


def test_latest_review_comments_skips_dry_run_and_blocked(tmp_path):
    """Regression #91: undelivered rows never shadow the posted review."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    posted = _enqueue(store, delivery_id="p1", digest="b" * 64, head_sha="b" * 40)
    dry = _enqueue(store, delivery_id="p2", digest="c" * 64, head_sha="c" * 40)
    blocked = _enqueue(store, delivery_id="p3", digest="d" * 64, head_sha="d" * 40)
    _save_posted(store, posted, "marker-posted", {"comments": [{"body": "posted"}]})
    store.save_review_result(
        dry.job_id, "marker-dry", {"comments": [{"body": "dry"}]}, state="dry_run"
    )
    store.save_review_result(
        blocked.job_id, "marker-blocked", {"comments": [{"body": "blocked"}]},
        state="blocked",
    )
    assert store.latest_review_comments("owner/repo", 17) == [{"body": "posted"}]


def test_pre_pass_mode_db_migrates_and_allows_two_pass_modes(tmp_path):
    """Regression #47: old 4-col TABLE unique must not survive migration."""
    path = tmp_path / "old.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE review_jobs ("
        "job_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
        "number INTEGER NOT NULL CHECK (number > 0), head_sha TEXT NOT NULL, "
        "installation_id INTEGER NOT NULL CHECK (installation_id > 0), "
        "prompt_version TEXT NOT NULL, "
        "state TEXT NOT NULL CHECK (state IN "
        "('queued', 'processing', 'complete', 'blocked', 'failed')), "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL, "
        "attempt_count INTEGER NOT NULL DEFAULT 0, "
        "lease_owner TEXT, lease_token TEXT, lease_until REAL, "
        "UNIQUE (repo, number, head_sha, prompt_version))"
    )
    conn.execute(
        "CREATE INDEX idx_review_jobs_claim "
        "ON review_jobs(state, lease_until, created_at)"
    )
    conn.execute(
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, "
        "installation_id, prompt_version, state, created_at, updated_at) "
        "VALUES ('legacy-job', 'owner/repo', 17, ?, 3, 'v5', 'queued', 1, 1)",
        ("a" * 40,),
    )
    conn.commit()
    conn.close()

    store = DeliveryStore(path)
    # Legacy row preserved, pass_mode defaulted.
    claim = store.claim_next(worker_id="migration-check")
    assert claim is not None and claim.job_id == "legacy-job"

    # Same head+version in two pass modes now coexist (the #47 scenario).
    single = store.enqueue_review(
        delivery_id="m1", payload_sha256="a" * 64, repo="owner/repo", number=17,
        head_sha="b" * 40, installation_id=3, prompt_version="v5", pass_mode="single",
    )
    per_file = store.enqueue_review(
        delivery_id="m2", payload_sha256="b" * 64, repo="owner/repo", number=17,
        head_sha="b" * 40, installation_id=3, prompt_version="v5", pass_mode="per_file",
    )
    assert single.created is True and per_file.created is True
    assert single.job_id != per_file.job_id
    # Same pass_mode again still dedups to the same job.
    again = store.enqueue_review(
        delivery_id="m3", payload_sha256="c" * 64, repo="owner/repo", number=17,
        head_sha="b" * 40, installation_id=3, prompt_version="v5", pass_mode="single",
    )
    assert again.job_id == single.job_id and again.created is False

    # Reopening the migrated DB is a no-op (detection under the lock
    # sees the already-migrated schema and changes nothing).
    store2 = DeliveryStore(path)
    reopened = store2.enqueue_review(
        delivery_id="m4", payload_sha256="d" * 64, repo="owner/repo", number=17,
        head_sha="b" * 40, installation_id=3, prompt_version="v5", pass_mode="per_file",
    )
    assert reopened.job_id == per_file.job_id and reopened.created is False


def test_claim_next_carries_pass_mode(tmp_path):
    """Regression #48: the claim must surface the enqueued pass_mode."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _enqueue(store, pass_mode="per_file")
    claim = store.claim_next(worker_id="test")
    assert claim is not None
    assert claim.pass_mode == "per_file"
    assert claim.prompt_version == "v5"


def test_benchmark_experiment_registration_and_binding(tmp_path):
    """Regression #51: register+bind against a store-created DB, no fixtures."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.register_spend_cap("campaign", "1.00")
    assert store.register_benchmark_experiment(
        "exp-1", "a" * 64, spend_cap_id="campaign"
    ) is True
    # Idempotent re-register; conflicting scope is immutable.
    assert store.register_benchmark_experiment(
        "exp-1", "a" * 64, spend_cap_id="campaign"
    ) is False
    with pytest.raises(SpendSettlementConflict):
        store.register_benchmark_experiment("exp-1", "b" * 64)
    with pytest.raises(KeyError):
        store.register_benchmark_experiment("exp-2", "a" * 64, spend_cap_id="nope")

    job = _enqueue(store)
    assert store.set_review_budget(
        job.job_id, "0.50", spend_cap_id="campaign", benchmark_experiment_id="exp-1"
    ) is True
    store.reserve_attempt(job.job_id, "attempt-1", "0.10")

    # Unregistered experiment fails closed with the precise error.
    job2 = _enqueue(store, delivery_id="d2", digest="b" * 64, head_sha="b" * 40)
    with pytest.raises(BudgetExceeded, match="not registered"):
        store.set_review_budget(job2.job_id, "0.50", benchmark_experiment_id="ghost")


def test_claim_next_dead_letters_after_max_attempts(tmp_path):
    """Regression #67: a poison job is terminally failed, not retried forever."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    for t in (100.0, 101.0, 102.0):
        claim = store.claim_next(
            worker_id="w", now=t, lease_seconds=0.1, max_attempts=3,
        )
        assert claim is not None and claim.job_id == job.job_id
    # Fourth claim: exhausted -> dead-lettered, never returned again.
    dead_lettered: list[DeadLetter] = []
    assert store.claim_next(
        worker_id="w", now=103.0, lease_seconds=0.1, max_attempts=3,
        dead_lettered=dead_lettered,
    ) is None
    assert [d.job_id for d in dead_lettered] == [job.job_id]
    with sqlite3.connect(path) as conn:
        state = conn.execute(
            "SELECT state FROM review_jobs WHERE job_id = ?", (job.job_id,)
        ).fetchone()[0]
    assert state == "failed"
    for bad in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="max_attempts"):
            store.claim_next(worker_id="w", max_attempts=bad)


def test_claim_next_dead_letter_unblocks_queue(tmp_path):
    """#359: the scan surfaces each dead-lettered job exactly once."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    poison = _enqueue(store, delivery_id="p1", digest="a" * 64, head_sha="a" * 40)
    good = _enqueue(store, delivery_id="p2", digest="b" * 64, head_sha="b" * 40)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_jobs SET attempt_count = 5 WHERE job_id = ?",
            (poison.job_id,),
        )
        conn.commit()
    dead_lettered: list[DeadLetter] = []
    claim = store.claim_next(
        worker_id="w", now=1000.0, max_attempts=5, dead_lettered=dead_lettered,
    )
    assert claim is not None and claim.job_id == good.job_id
    assert dead_lettered == [
        DeadLetter(poison.job_id, "owner/repo", 17, "a" * 40, 3),
    ]
    # A later scan never re-reports the same job (failed is terminal).
    again: list[DeadLetter] = []
    assert store.claim_next(worker_id="w", now=1002.0, dead_lettered=again) is None
    assert again == []
    with sqlite3.connect(path) as conn:
        state = conn.execute(
            "SELECT state FROM review_jobs WHERE job_id = ?", (poison.job_id,)
        ).fetchone()[0]
    assert state == "failed"


@pytest.mark.parametrize("result_kind,expected_job,expected_result,reported", [
    ("posted", "complete", "posted", False),
    ("dry_run", "complete", "dry_run", False),
    ("blocked", "blocked", "blocked", True),
    ("posting", "blocked", "blocked", True),
    ("ready", "blocked", "blocked", True),
    ("none", "failed", None, True),
])
def test_claim_next_exhausted_follows_result_state(tmp_path, result_kind, expected_job, expected_result, reported):
    """Regression #347: exhaustion must not stamp a posted review's job
    failed, nor strand a posting result forever."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    if result_kind != "none":
        state = "ready" if result_kind in ("posted", "posting") else result_kind
        assert store.save_review_result(job.job_id, "marker-347", {"ok": True}, state=state)
        if result_kind == "posting":
            assert store.begin_review_post(job.job_id, "marker-347")
        if result_kind == "posted":
            assert store.mark_review_posted(job.job_id, "marker-347", 42)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_jobs SET attempt_count = 5 WHERE job_id = ?", (job.job_id,)
        )
        conn.commit()
    dead_lettered: list[DeadLetter] = []
    assert store.claim_next(
        worker_id="w", now=600.0, max_attempts=5, dead_lettered=dead_lettered,
    ) is None
    assert [d.job_id for d in dead_lettered] == ([job.job_id] if reported else [])
    with sqlite3.connect(path) as conn:
        job_state = conn.execute(
            "SELECT state FROM review_jobs WHERE job_id = ?", (job.job_id,)
        ).fetchone()[0]
        result = conn.execute(
            "SELECT state, reason FROM review_results WHERE job_id = ?", (job.job_id,)
        ).fetchone()
    assert job_state == expected_job
    assert (result[0] if result else None) == expected_result
    if result_kind == "posting":
        assert result[1] == "attempts exhausted, POST outcome unresolved"
    # Terminal: a later scan never re-reports it.
    again: list[DeadLetter] = []
    assert store.claim_next(worker_id="w", now=700.0, dead_lettered=again) is None
    assert again == []


def test_enqueue_rejects_unknown_pass_mode(tmp_path):
    """Regression #70: bogus modes raise instead of silently downgrading."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    for bad in ("garbage", "", None, 42):
        with pytest.raises(ValueError, match="unknown pass_mode"):
            store.enqueue_review(
                delivery_id=f"bad-{bad}",
                payload_sha256="a" * 64, repo="owner/repo", number=17,
                head_sha="a" * 40, installation_id=3, prompt_version="v5",
                pass_mode=bad,
            )


def test_delivery_and_review_identity_are_idempotent(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    first = _enqueue(store)
    same_delivery = _enqueue(store)
    same_review_new_delivery = _enqueue(
        store, delivery_id="delivery-2", digest="b" * 64
    )

    assert first.job_id == same_delivery.job_id == same_review_new_delivery.job_id
    assert first.created is True
    assert same_delivery.created is False
    assert same_review_new_delivery.created is False


def test_duplicate_pr_head_refreshes_installation_id(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store, installation_id=3)
    redelivery = _enqueue(
        store,
        delivery_id="delivery-2",
        digest="b" * 64,
        installation_id=4,
    )

    assert redelivery.job_id == first.job_id
    assert redelivery.created is False
    claim = store.claim_next(worker_id="worker")
    assert claim is not None
    assert claim.installation_id == 4


def test_reused_delivery_id_with_different_payload_is_rejected(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _enqueue(store)

    with pytest.raises(ValueError, match="delivery id reused"):
        _enqueue(store, digest="b" * 64, number=18, head_sha="b" * 40)


def test_job_claim_survives_restart_and_reclaims_only_after_lease_expiry(tmp_path):
    path = tmp_path / "delivery.sqlite3"
    first_store = DeliveryStore(path)
    queued = _enqueue(first_store)

    claim1 = first_store.claim_next(worker_id="worker-a", now=100, lease_seconds=10)
    assert claim1.job_id == queued.job_id
    assert claim1.attempt == 1

    reopened = DeliveryStore(path)
    assert reopened.claim_next(worker_id="worker-b", now=109, lease_seconds=10) is None

    claim2 = reopened.claim_next(worker_id="worker-b", now=110, lease_seconds=10)
    assert claim2.job_id == queued.job_id
    assert claim2.attempt == 2
    assert claim2.lease_token != claim1.lease_token


def test_expired_worker_cannot_finish_reclaimed_job(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    queued = _enqueue(store)

    stale = store.claim_next(worker_id="worker-a", now=100, lease_seconds=1)
    current = store.claim_next(worker_id="worker-b", now=102, lease_seconds=10)

    assert store.finish(queued.job_id, stale.lease_token, now=103) is False
    assert store.finish(queued.job_id, current.lease_token, now=104) is True
    assert store.claim_next(worker_id="worker-c", now=200, lease_seconds=10) is None


def test_spend_settlement_atomically_replaces_reservation(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")

    assert store.reserve_attempt(job.job_id, "attempt-1", "0.40") is True
    assert (
        store.settle_attempt(job.job_id, "attempt-1", "0.20", details={"model": "m"})
        is True
    )
    assert (
        store.settle_attempt(job.job_id, "attempt-1", "0.20", details={"model": "m"})
        is False
    )
    assert store.reserve_attempt(job.job_id, "attempt-2", "0.30") is True
    with pytest.raises(UnresolvedSpendAttempt):
        store.reserve_attempt(job.job_id, "attempt-3", "0.01")

    state = store.spend_state(job.job_id)
    assert state == {
        "limit_usd": "0.50",
        "charged_usd": "0.20",
        "reserved_usd": "0.30",
        "blocked": False,
    }


def test_reservation_rejects_budget_overrun_after_settled_charges(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    store.reserve_attempt(job.job_id, "attempt-1", "0.30")
    store.settle_attempt(job.job_id, "attempt-1", "0.30", details={})

    with pytest.raises(BudgetExceeded):
        store.reserve_attempt(job.job_id, "attempt-2", "0.21")


def test_overrun_settlement_is_durable_and_idempotent(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    store.reserve_attempt(job.job_id, "attempt-1", "0.40")
    details = {"actual_cost_usd": "0.60", "model": "m"}

    with pytest.raises(BudgetExceeded):
        store.settle_attempt(job.job_id, "attempt-1", "0.60", details=details)
    assert (
        store.settle_attempt(job.job_id, "attempt-1", "0.60", details=details) is False
    )
    assert store.spend_state(job.job_id) == {
        "limit_usd": "0.50",
        "charged_usd": "0.60",
        "reserved_usd": "0",
        "blocked": True,
    }
    with pytest.raises(BudgetExceeded):
        store.reserve_attempt(job.job_id, "attempt-2", "0.01")


def test_zero_cost_route_still_has_a_durable_single_send_reservation(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")

    assert store.reserve_attempt(job.job_id, "free-attempt", "0") is True
    with pytest.raises(UnresolvedSpendAttempt):
        store.reserve_attempt(job.job_id, "duplicate-send", "0")


def test_unresolved_reservation_survives_restart_and_blocks_retry(tmp_path):
    path = tmp_path / "delivery.sqlite3"
    first = DeliveryStore(path)
    job = _enqueue(first)
    first.set_review_budget(job.job_id, "0.50")
    first.reserve_attempt(job.job_id, "attempt-1", "0.40")

    reopened = DeliveryStore(path)
    with pytest.raises(UnresolvedSpendAttempt):
        reopened.reserve_attempt(job.job_id, "attempt-2", "0.10")
    assert reopened.spend_state(job.job_id)["reserved_usd"] == "0.40"


def test_concurrent_attempt_reservations_cannot_overlap_one_review(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")

    def reserve(attempt_id):
        try:
            return store.reserve_attempt(job.job_id, attempt_id, "0.30")
        except (BudgetExceeded, UnresolvedSpendAttempt):
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, ("attempt-a", "attempt-b")))
    assert sum(results) == 1
    assert store.spend_state(job.job_id)["reserved_usd"] == "0.30"


def test_concurrent_review_jobs_share_one_durable_spend_cap(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.register_spend_cap("week35", "0.001")
    jobs = [
        _enqueue(store, delivery_id=f"delivery-{n}", number=n)
        for n in (1, 2)
    ]
    for job in jobs:
        store.set_review_budget(job.job_id, "0.01", spend_cap_id="week35")

    def reserve(job):
        try:
            return store.reserve_attempt(job.job_id, "attempt-1", "0.0006")
        except BudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, jobs))

    assert sum(results) == 1
    winner = jobs[results.index(True)]
    other = jobs[results.index(False)]
    store.settle_attempt(winner.job_id, "attempt-1", "0.0004", details={})
    assert store.reserve_attempt(other.job_id, "attempt-2", "0.0006") is True
    store.settle_attempt(other.job_id, "attempt-2", "0.0006", details={})
    with pytest.raises(BudgetExceeded, match="shared spend cap"):
        store.reserve_attempt(winner.job_id, "attempt-3", "0.0001")
    assert sum(
        Decimal(store.spend_state(job.job_id)["reserved_usd"]) for job in jobs
    ) == Decimal("0")
    assert store.spend_cap_state("week35") == {
        "limit_usd": "0.001",
        "charged_usd": "0.0010",
        "reserved_usd": "0",
        "blocked": True,
        "closed": False,
    }


def test_existing_spend_caps_migrate_to_open_status(tmp_path):
    path = tmp_path / "delivery.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE spend_caps (cap_id TEXT PRIMARY KEY, limit_usd TEXT NOT NULL)"
    )
    conn.execute("INSERT INTO spend_caps VALUES (?, ?)", ("legacy", "1.00"))
    conn.commit()
    conn.close()

    store = DeliveryStore(path)

    assert store.spend_cap_state("legacy")["closed"] is False
    assert store.register_spend_cap("legacy", "1.00") is False


def test_unbound_legacy_budget_cannot_reserve_on_benchmark_cap(tmp_path):
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    store.register_spend_cap("campaign", "1.00")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50", spend_cap_id="campaign")
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE review_budgets DROP COLUMN benchmark_experiment_id")
        # Tables are auto-created by current schema (#51); drop them to
        # recreate the legacy-shaped fixture this test simulates.
        conn.execute("DROP TABLE IF EXISTS benchmark_spend_experiment_caps")
        conn.execute("DROP TABLE IF EXISTS benchmark_spend_experiments")
        conn.execute(
            "CREATE TABLE benchmark_spend_experiments "
            "(experiment_id TEXT PRIMARY KEY, scope_sha256 TEXT NOT NULL, "
            "status TEXT NOT NULL DEFAULT 'open')"
        )
        conn.execute(
            "CREATE TABLE benchmark_spend_experiment_caps "
            "(experiment_id TEXT PRIMARY KEY, spend_cap_id TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO benchmark_spend_experiments VALUES (?, ?, 'closed')",
            ("closed-route-v1", "a" * 64),
        )
        conn.execute(
            "INSERT INTO benchmark_spend_experiment_caps VALUES (?, ?)",
            ("closed-route-v1", "campaign"),
        )
    migrated = DeliveryStore(path)
    with sqlite3.connect(path) as conn:
        migrated_binding = conn.execute(
            "SELECT benchmark_experiment_id FROM review_budgets WHERE job_id = ?",
            (job.job_id,),
        ).fetchone()
    assert migrated_binding == (None,)

    with pytest.raises(BudgetExceeded, match="route experiment binding"):
        migrated.reserve_attempt(job.job_id, "legacy-late-send", "0.01")

    assert migrated.spend_state(job.job_id)["reserved_usd"] == "0"


def test_only_proven_unsent_attempt_can_release_reservation(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    store.reserve_attempt(job.job_id, "attempt-1", "0.40")

    with pytest.raises(ValueError, match="proof"):
        store.release_attempt(job.job_id, "attempt-1", proof="")
    assert (
        store.release_attempt(
            job.job_id, "attempt-1", proof="request rejected before send"
        )
        is True
    )
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_response_identity_is_durable_before_cost_settlement(tmp_path):
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    store.reserve_attempt(job.job_id, "attempt-1", "0.40")
    response = {"generation_id": "gen-test", "model": "m"}

    assert store.record_attempt_response(job.job_id, "attempt-1", response) is True
    reopened = DeliveryStore(path)
    assert reopened.spend_attempts(job.job_id)[0]["details"] == response
    assert reopened.record_attempt_response(job.job_id, "attempt-1", response) is False
    with pytest.raises(SpendSettlementConflict):
        reopened.record_attempt_response(
            job.job_id, "attempt-1", {"generation_id": "gen-other"}
        )


def test_review_result_and_post_claim_are_durable_and_single_writer(tmp_path):
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    result = {"head_sha": "a" * 40, "comments": [], "attestation": {"model": "m"}}

    assert store.save_review_result(job.job_id, "marker-1", result) is True
    assert store.save_review_result(job.job_id, "marker-1", result) is False
    with pytest.raises(SpendSettlementConflict):
        store.save_review_result(job.job_id, "marker-1", result | {"comments": [1]})
    assert store.begin_review_post(job.job_id, "marker-1") is True
    assert store.begin_review_post(job.job_id, "marker-1") is False

    reopened = DeliveryStore(path)
    pending = reopened.get_review_result(job.job_id)
    assert pending["state"] == "posting"
    assert pending["result"] == result
    assert reopened.mark_review_posted(job.job_id, "marker-1", 42) is True
    assert reopened.mark_review_posted(job.job_id, "marker-1", 42) is False
    assert reopened.get_review_result(job.job_id)["review_id"] == 42


def test_dry_run_result_cannot_be_claimed_for_posting(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.save_review_result(job.job_id, "marker-1", {"comments": []}, state="dry_run")

    assert store.begin_review_post(job.job_id, "marker-1") is False


def _counts(store):
    conn = sqlite3.connect(store.path)
    try:
        return {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("webhook_deliveries", "pascal_commands")
        }
    finally:
        conn.close()


def test_prune_retention_deletes_only_stale_terminal_rows(tmp_path):
    """Retention prunes stale terminal dedupe + processed commands (#455).

    Rows that are still load-bearing must survive: deliveries for a
    live (queued) job, an unprocessed command, and a merely claimed
    one. review_jobs / review_results / spend_attempts are audit and
    explain/feedback surfaces and are never pruned by this sweep.
    """
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    now = 1_700_000_000.0
    day = 86400.0
    old = now - 40 * day

    # Terminal job (complete) delivered long ago -> dedupe row prunable.
    done = _enqueue(store, delivery_id="old-delivery")
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET state = 'complete', updated_at = ? WHERE job_id = ?",
        (old, done.job_id),
    )
    conn.execute(
        "UPDATE webhook_deliveries SET received_at = ? WHERE delivery_id = 'old-delivery'",
        (old,),
    )
    conn.execute(
        "UPDATE webhook_deliveries SET received_at = ? WHERE job_id = ?",
        (old, done.job_id),
    )
    conn.commit()
    conn.close()
    # Live job delivered long ago -> dedupe row must survive.
    live = _enqueue(store, delivery_id="live-delivery", head_sha="b" * 40)
    fresh = _enqueue(store, delivery_id="fresh-delivery", head_sha="c" * 40)
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE webhook_deliveries SET received_at = ? WHERE delivery_id = 'live-delivery'",
        (old,),
    )
    conn.execute(
        "UPDATE webhook_deliveries SET received_at = ? WHERE job_id = ?",
        (now - day, fresh.job_id),
    )
    conn.execute(
        "UPDATE review_jobs SET state = 'complete', updated_at = ? WHERE job_id = ?",
        (now - day, fresh.job_id),
    )
    conn.commit()
    conn.close()

    old_cmd = store.record_command(
        repo="owner/repo", number=17, installation_id=3, command="review",
        source_comment_id=101, source_kind="issue_comment",
    )
    assert store.mark_command_processed(old_cmd, now=old) is True
    pending_cmd = store.record_command(
        repo="owner/repo", number=17, installation_id=3, command="explain",
        argument="2", source_comment_id=102, source_kind="issue_comment",
    )
    claimed_cmd = store.record_command(
        repo="owner/repo", number=17, installation_id=3, command="review",
        source_comment_id=103, source_kind="issue_comment",
    )
    assert store.claim_command(claimed_cmd, "tok", now=old) is True
    conn = sqlite3.connect(store.path)
    conn.execute("UPDATE pascal_commands SET created_at = ? WHERE command_id = ?", (old, pending_cmd))
    conn.commit()
    conn.close()
    assert _counts(store) == {"webhook_deliveries": 3, "pascal_commands": 3}
    assert live.job_id  # live job exists; its delivery row is the one kept

    pruned = store.prune_retention(max_age_seconds=30 * day, now=now)
    assert pruned == {"webhook_deliveries": 1, "pascal_commands": 1}
    assert _counts(store) == {"webhook_deliveries": 2, "pascal_commands": 2}
    # Nothing left to prune on a second sweep.
    assert store.prune_retention(max_age_seconds=30 * day, now=now) == {
        "webhook_deliveries": 0, "pascal_commands": 0,
    }
    # Audit surfaces untouched.
    conn = sqlite3.connect(store.path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM review_jobs").fetchone()[0] == 3
    finally:
        conn.close()


@pytest.mark.parametrize("bad_age", [-1.0, float("inf"), float("nan"), True, "30"])
def test_prune_retention_rejects_bad_age(tmp_path, bad_age):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    with pytest.raises(ValueError):
        store.prune_retention(max_age_seconds=bad_age)


def test_prune_retention_huge_int_age_is_value_error_not_overflow(tmp_path):
    """#477: math.isfinite(10**400) raises OverflowError; the validator
    must map it to the documented ValueError."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    with pytest.raises(ValueError):
        store.prune_retention(max_age_seconds=10**400)


def test_prune_retention_huge_int_now_is_value_error_not_overflow(tmp_path):
    """#477: float(now) on a huge int overflows before the finite
    check; it must surface as ValueError, not OverflowError."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    with pytest.raises(ValueError):
        store.prune_retention(max_age_seconds=1.0, now=10**400)


def test_ambiguous_post_can_be_blocked_without_becoming_retryable(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.save_review_result(job.job_id, "marker-1", {"comments": [1]})
    assert store.begin_review_post(job.job_id, "marker-1") is True

    assert (
        store.block_review_result(job.job_id, "marker-1", "POST outcome unresolved")
        is True
    )
    assert store.get_review_result(job.job_id)["state"] == "blocked"
    assert store.begin_review_post(job.job_id, "marker-1") is False
    assert (
        store.block_review_result(job.job_id, "marker-1", "POST outcome unresolved")
        is False
    )


def test_worker_heartbeat_fresh_and_stale(tmp_path):
    """Regression #568: a dead worker must be detectable — the store
    carries the worker's last-seen timestamp, and liveness flips from
    alive to dead once the heartbeat ages past the threshold."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    assert store.worker_liveness(now=1000.0) == {
        "worker_alive": False,
        "worker_last_seen_at": None,
        "worker_last_seen_age_s": None,
    }
    store.record_worker_heartbeat("worker-1", now=1000.0)
    live = store.worker_liveness(now=1030.0)
    assert live["worker_alive"] is True
    assert live["worker_last_seen_at"] == 1000.0
    assert live["worker_last_seen_age_s"] == pytest.approx(30.0)
    dead = store.worker_liveness(now=2000.0)
    assert dead["worker_alive"] is False
    assert dead["worker_last_seen_at"] == 1000.0
    assert dead["worker_last_seen_age_s"] == pytest.approx(1000.0)


def test_worker_heartbeat_upserts_latest_and_validates(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.record_worker_heartbeat("worker-1", now=1000.0)
    store.record_worker_heartbeat("worker-1", now=1010.0)
    assert store.worker_liveness(now=1010.0)["worker_last_seen_at"] == 1010.0
    with pytest.raises(ValueError):
        store.record_worker_heartbeat("", now=1010.0)
    with pytest.raises(ValueError):
        store.record_worker_heartbeat("worker-1", now=float("nan"))


def test_delivery_store_expands_tilde_in_path(tmp_path, monkeypatch):
    """Regression #583: a ~/ ledger path was treated as a literal
    ./~/ directory in the cwd — server/worker from different cwds
    silently opened different ledgers. Tilde must expand to HOME."""
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(work)
    store = DeliveryStore("~/ledger.sqlite3")
    assert store.path == home / "ledger.sqlite3"
    assert (home / "ledger.sqlite3").is_file()
    assert not (work / "~" / "ledger.sqlite3").exists()


HUGE_INT = 10**400


def test_store_huge_int_timestamps_raise_value_error_not_overflow(tmp_path):
    """Regression #608 (sibling of #477): huge-int timestamps escaped
    as OverflowError from 11 DeliveryStore methods instead of the
    documented ValueError, escaping callers that catch ValueError.
    Every now/since/lease/retry parameter must map OverflowError
    to ValueError, like prune_retention already does."""
    import pytest as _pytest
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="d-huge", payload_sha256="a" * 64, repo="o/r", number=1,
        head_sha="a" * 40, installation_id=1, prompt_version="v1",
        received_at=1000.0,
    )
    with _pytest.raises(ValueError):
        store.enqueue_review(
            delivery_id="d2", payload_sha256="b" * 64, repo="o/r", number=2,
            head_sha="b" * 40, installation_id=1, prompt_version="v1",
            received_at=HUGE_INT,
        )
    with _pytest.raises(ValueError):
        store.claim_next(worker_id="w", now=HUGE_INT, lease_seconds=60)
    with _pytest.raises(ValueError):
        store.claim_next(worker_id="w", now=1000.0, lease_seconds=HUGE_INT)
    with _pytest.raises(ValueError):
        store.renew_lease(job.job_id, "tok", lease_seconds=60, now=HUGE_INT)
    with _pytest.raises(ValueError):
        store.finish(job.job_id, "tok", now=HUGE_INT)
    with _pytest.raises(ValueError):
        store.rearm_review_post(job.job_id, "m", "tok", now=HUGE_INT, retry_after_s=1.0)
    with _pytest.raises(ValueError):
        store.pending_commands(now=HUGE_INT)
    with _pytest.raises(ValueError):
        store.claim_command("c", "tok", now=HUGE_INT)
    with _pytest.raises(ValueError):
        store.mark_command_processed("c", claim_token="tok", now=HUGE_INT)
    with _pytest.raises(ValueError):
        store.record_feedback(
            repo="o/r", number=1, comment_id=1, sentiment="positive",
            reaction_count=1, finding_key="k", path="a.py",
            finding_title="t", now=HUGE_INT,
        )
    with _pytest.raises(ValueError):
        store.review_metrics(since=HUGE_INT)
    with _pytest.raises(ValueError):
        store.record_worker_heartbeat("w", now=HUGE_INT)
    with _pytest.raises(ValueError):
        store.worker_liveness(now=HUGE_INT)


def _legacy_pre_pass_mode_db(path, *, stale_scratch=False, orphan=False):
    """Build a pre-pass_mode DB (4-col UNIQUE) like the #47 test."""
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE review_jobs ("
        "job_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
        "number INTEGER NOT NULL CHECK (number > 0), head_sha TEXT NOT NULL, "
        "installation_id INTEGER NOT NULL CHECK (installation_id > 0), "
        "prompt_version TEXT NOT NULL, "
        "state TEXT NOT NULL CHECK (state IN "
        "('queued', 'processing', 'complete', 'blocked', 'failed')), "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL, "
        "attempt_count INTEGER NOT NULL DEFAULT 0, "
        "lease_owner TEXT, lease_token TEXT, lease_until REAL, "
        "UNIQUE (repo, number, head_sha, prompt_version))"
    )
    conn.execute(
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, "
        "installation_id, prompt_version, state, created_at, updated_at) "
        "VALUES ('legacy-job', 'owner/repo', 17, ?, 3, 'v5', 'queued', 1, 1)",
        ("a" * 40,),
    )
    if stale_scratch:
        # Interrupted legacy rebuild: scratch table matching the
        # rebuild target schema was left behind (pre-3.12 DDL commit).
        conn.execute(
            "CREATE TABLE review_jobs_new ("
            "job_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
            "number INTEGER NOT NULL, head_sha TEXT NOT NULL, "
            "installation_id INTEGER NOT NULL, prompt_version TEXT NOT NULL, "
            "pass_mode TEXT NOT NULL DEFAULT 'single', "
            "state TEXT NOT NULL, created_at REAL NOT NULL, "
            "updated_at REAL NOT NULL, attempt_count INTEGER NOT NULL DEFAULT 0, "
            "lease_owner TEXT, lease_token TEXT, lease_until REAL, "
            "UNIQUE (repo, number, head_sha, prompt_version, pass_mode))"
        )
    if orphan:
        # Real spend_attempts shape (the store's schema bootstrap
        # would otherwise no-op against a stub and fail on indexes).
        conn.execute(
            "CREATE TABLE spend_attempts ("
            "job_id TEXT NOT NULL REFERENCES review_jobs(job_id), "
            "attempt_id TEXT NOT NULL, reserved_usd TEXT NOT NULL, "
            "actual_usd TEXT, "
            "state TEXT NOT NULL CHECK (state IN "
            "('reserved', 'settled', 'not_sent', 'breach')), "
            "details_json TEXT NOT NULL, created_at REAL NOT NULL, "
            "settled_at REAL, PRIMARY KEY (job_id, attempt_id))"
        )
        conn.execute(
            "INSERT INTO spend_attempts (job_id, attempt_id, reserved_usd, "
            "state, details_json, created_at) "
            "VALUES ('ghost-job', 'att-1', '0.01', 'settled', '{}', 1)"
        )
    conn.commit()
    conn.close()
    return path


def test_pre_pass_mode_migration_drops_stale_scratch_table(tmp_path):
    """Regression #702: a leftover review_jobs_new from an interrupted
    legacy rebuild must not wedge DeliveryStore init forever."""
    path = _legacy_pre_pass_mode_db(
        tmp_path / "stale.sqlite3", stale_scratch=True
    )
    store = DeliveryStore(path)
    claim = store.claim_next(worker_id="migration-check")
    assert claim is not None and claim.job_id == "legacy-job"
    # Reopening is a no-op.
    DeliveryStore(path)


def test_pre_pass_mode_migration_tolerates_preexisting_fk_orphans(tmp_path, caplog):
    """Regression #702: a pre-existing unrelated FK orphan must not
    fail the whole init; only orphans the rebuild itself introduces
    are fatal."""
    import logging

    path = _legacy_pre_pass_mode_db(tmp_path / "orphan.sqlite3", orphan=True)
    with caplog.at_level(logging.WARNING, logger="delivery.store"):
        store = DeliveryStore(path)
    claim = store.claim_next(worker_id="migration-check")
    assert claim is not None and claim.job_id == "legacy-job"
    assert "foreign key" in caplog.text.lower()
    
    
    def test_read_only_store_rejects_every_write(tmp_path):
        """A store opened with read_only=True raises ValueError on every
        mutating method instead of leaking a raw sqlite OperationalError."""
        path = tmp_path / "delivery.sqlite3"
        DeliveryStore(path)
        store = DeliveryStore(path, read_only=True)
        with pytest.raises(ValueError):
            _enqueue(store)
    with pytest.raises(ValueError):
        store.claim_next(worker_id="worker-1")
    with pytest.raises(ValueError):
        store.begin_review_post("job-1", "marker-1")
    with pytest.raises(ValueError):
        store.record_command(repo="owner/repo", number=17, installation_id=3, command="explain", argument="2", actor="alice", source_comment_id=42)
    with pytest.raises(ValueError):
        store.prune_retention(max_age_seconds=3600)
    with pytest.raises(ValueError):
        store.record_feedback(repo="owner/repo", number=17, comment_id=1, sentiment="positive", reaction_count=1)
    with pytest.raises(ValueError):
        store.record_worker_heartbeat("worker-1")
        
        
