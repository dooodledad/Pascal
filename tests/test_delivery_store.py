from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
import sqlite3
import sys

import pytest

from delivery import store as _store_module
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
    pass_mode="single",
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
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="explain",
        argument="2",
        actor="alice",
        source_comment_id=42,
    )
    pending = store.pending_commands()
    assert [c["command_id"] for c in pending] == [command_id]
    assert pending[0]["command"] == "explain" and pending[0]["argument"] == "2"
    assert store.mark_command_processed(command_id) is True
    assert store.mark_command_processed(command_id) is False  # already processed
    assert store.pending_commands() == []
    with pytest.raises(ValueError):
        store.record_command(
            repo="owner/repo", number=17, installation_id=3, command="merge"
        )
    with pytest.raises(ValueError):
        store.record_command(
            repo="not-a-repo", number=17, installation_id=3, command="review"
        )


@pytest.mark.parametrize("source_kind", [None, "issue_comment"])
def test_command_recording_is_idempotent_per_source_comment(tmp_path, source_kind):
    # Kindless rows never dedupe (#346: the partial unique index only
    # covers rows carrying both id and kind); kinded rows do.
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    kwargs = dict(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="explain",
        argument="1",
        actor="alice",
        source_comment_id=42,
        source_kind=source_kind,
    )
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
        number=17,
        command="review",
        source_kind="issue_comment",
        **common,
    )
    review_cmd = store.record_command(
        number=18,
        command="explain",
        argument="1",
        source_kind="pull_request_review_comment",
        **common,
    )
    assert review_cmd != issue_cmd
    pending = store.pending_commands(limit=5)
    # Order-insensitive: created_at ties break on the random command_id.
    assert sorted((p["number"], p["command"], p["source_kind"]) for p in pending) == [
        (17, "review", "issue_comment"),
        (18, "explain", "pull_request_review_comment"),
    ]
    # Redelivery of the same kind+id still returns the original id.
    assert (
        store.record_command(
            number=17,
            command="review",
            source_kind="issue_comment",
            **common,
        )
        == issue_cmd
    )
    assert len(store.pending_commands(limit=5)) == 2
    with pytest.raises(ValueError, match="source comment kind"):
        store.record_command(
            number=17,
            command="review",
            source_kind="bogus",
            **common,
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
    assert (
        store.record_command(
            repo="owner/repo",
            number=18,
            installation_id=3,
            command="explain",
            argument="1",
            source_comment_id=555,
            source_kind="pull_request_review_comment",
        )
        != "legacy-1"
    )
    # And the legacy row still dedupes within its backfilled kind.
    assert (
        store.record_command(
            repo="owner/repo",
            number=17,
            installation_id=3,
            command="review",
            source_comment_id=555,
            source_kind="issue_comment",
        )
        == "legacy-1"
    )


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
    assert (
        store.record_command(
            repo="owner/repo",
            number=18,
            installation_id=3,
            command="explain",
            argument="1",
            source_comment_id=555,
            source_kind="pull_request_review_comment",
        )
        != "legacy-1"
    )
    assert (
        store.record_command(
            repo="owner/repo",
            number=17,
            installation_id=3,
            command="review",
            source_comment_id=555,
            source_kind="issue_comment",
        )
        == "legacy-1"
    )
    # Re-running init on the repaired DB is a stable no-op.
    DeliveryStore(path)
    assert len(store.pending_commands(limit=5)) == 2


def test_command_claim_lease_excludes_concurrent_workers(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    command_id = store.record_command(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="review",
    )
    assert store.claim_command(command_id, "token-a", now=1000.0) is True
    assert store.claim_command(command_id, "token-b", now=1001.0) is False
    assert store.pending_commands(now=1001.0) == []  # leased: invisible
    # Wrong-token mark/release are no-ops; the owner can release for retry.
    assert store.mark_command_processed(command_id, claim_token="token-b") is False
    assert store.release_command(command_id, "token-a") is True
    assert store.claim_command(command_id, "token-b", now=1002.0) is True
    assert (
        store.mark_command_processed(command_id, claim_token="token-b", now=1003.0)
        is True
    )
    assert store.pending_commands(now=1004.0) == []
    # An expired lease (crashed worker) becomes reclaimable.
    other = store.record_command(
        repo="owner/repo",
        number=18,
        installation_id=3,
        command="review",
    )
    assert store.claim_command(other, "token-a", now=1000.0) is True
    assert store.claim_command(other, "token-b", now=1000.0 + 301.0) is True


def test_feedback_upserts_reaction_counts(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.record_feedback(
        repo="owner/repo",
        number=17,
        comment_id=9,
        sentiment="positive",
        reaction_count=2,
    )
    store.record_feedback(
        repo="owner/repo",
        number=17,
        comment_id=9,
        sentiment="positive",
        reaction_count=5,
    )
    store.record_feedback(
        repo="owner/repo",
        number=17,
        comment_id=9,
        sentiment="negative",
        reaction_count=1,
    )
    # feedback_for was deleted (#388): read the rows back via SQL.
    with sqlite3.connect(tmp_path / "delivery.sqlite3") as conn:
        rows = conn.execute(
            "SELECT comment_id, sentiment, reaction_count "
            "FROM comment_feedback WHERE repo = 'owner/repo' "
            "ORDER BY comment_id, sentiment"
        ).fetchall()
    assert rows == [(9, "negative", 1), (9, "positive", 5)]
    with pytest.raises(ValueError):
        store.record_feedback(
            repo="owner/repo",
            number=17,
            comment_id=9,
            sentiment="meh",
            reaction_count=1,
        )


def test_feedback_memory_aggregates_by_finding_key(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def record(number, comment_id, sentiment, count, key):
        store.record_feedback(
            repo="owner/repo",
            number=number,
            comment_id=comment_id,
            sentiment=sentiment,
            reaction_count=count,
            finding_key=key,
            path="src/a.py",
            finding_title="Bug",
        )

    # Same finding across two PRs/comments: 3 positive, 1 negative total.
    record(17, 201, "positive", 2, "key-a")
    record(19, 202, "positive", 1, "key-a")
    record(19, 202, "negative", 1, "key-a")
    # Below the min_total threshold: excluded.
    record(17, 203, "positive", 1, "key-b")
    # No finding identity (pre-#18 rows): never in the memory window.
    store.record_feedback(
        repo="owner/repo",
        number=17,
        comment_id=204,
        sentiment="positive",
        reaction_count=9,
    )

    memory = store.feedback_memory("owner/repo")
    assert memory == [
        {
            "finding_key": "key-a",
            "path": "src/a.py",
            "finding_title": "Bug",
            "positive": 3,
            "negative": 1,
        }
    ]
    with pytest.raises(ValueError):
        store.record_feedback(
            repo="owner/repo",
            number=17,
            comment_id=205,
            sentiment="positive",
            reaction_count=1,
            finding_title="x" * 301,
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
    assert (
        store.previous_review_result("owner/repo", 17, exclude_head_sha="c" * 40)[
            "head_sha"
        ]
        == "d" * 40
    )
    assert (
        store.previous_review_result("owner/repo", 99, exclude_head_sha="d" * 40)
        is None
    )
    with pytest.raises(ValueError):
        store.previous_review_result("owner/repo", 17, exclude_head_sha="nope")


def test_previous_review_result_skips_blocked_and_dry_run(tmp_path):
    """Regression #79: undelivered results are not the prior review."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    posted = _enqueue(store, delivery_id="d-posted", digest="b" * 64, head_sha="b" * 40)
    dry = _enqueue(store, delivery_id="d-dry", digest="c" * 64, head_sha="c" * 40)
    blocked = _enqueue(
        store, delivery_id="d-blocked", digest="d" * 64, head_sha="d" * 40
    )
    _save_posted(store, posted, "marker-posted", {"comments": [{"path": "real"}]})
    store.save_review_result(
        dry.job_id, "marker-dry", {"comments": [{"path": "dry"}]}, state="dry_run"
    )
    store.save_review_result(
        blocked.job_id,
        "marker-blocked",
        {"comments": [{"path": "blocked"}]},
        state="blocked",
    )

    # Newest different-head rows are blocked/dry-run: both skipped in
    # favor of the older posted review.
    prior = store.previous_review_result("owner/repo", 17, exclude_head_sha="d" * 40)
    assert prior == {"head_sha": "b" * 40, "result": {"comments": [{"path": "real"}]}}
    # Excluding the posted head too: nothing posted remains.
    assert (
        store.previous_review_result("owner/repo", 17, exclude_head_sha="b" * 40)
        is None
    )


def test_latest_review_comments_reads_newest_posted_result(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    comments = [
        {"path": "src/a.py", "line": 1, "body": "**[major] Bug**\n\nIt breaks."}
    ]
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
        blocked.job_id,
        "marker-blocked",
        {"comments": [{"body": "blocked"}]},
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
        delivery_id="m1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=17,
        head_sha="b" * 40,
        installation_id=3,
        prompt_version="v5",
        pass_mode="single",
    )
    per_file = store.enqueue_review(
        delivery_id="m2",
        payload_sha256="b" * 64,
        repo="owner/repo",
        number=17,
        head_sha="b" * 40,
        installation_id=3,
        prompt_version="v5",
        pass_mode="per_file",
    )
    assert single.created is True and per_file.created is True
    assert single.job_id != per_file.job_id
    # Same pass_mode again still dedups to the same job.
    again = store.enqueue_review(
        delivery_id="m3",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=17,
        head_sha="b" * 40,
        installation_id=3,
        prompt_version="v5",
        pass_mode="single",
    )
    assert again.job_id == single.job_id and again.created is False

    # Reopening the migrated DB is a no-op (detection under the lock
    # sees the already-migrated schema and changes nothing).
    store2 = DeliveryStore(path)
    reopened = store2.enqueue_review(
        delivery_id="m4",
        payload_sha256="d" * 64,
        repo="owner/repo",
        number=17,
        head_sha="b" * 40,
        installation_id=3,
        prompt_version="v5",
        pass_mode="per_file",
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


def _dead_letter(store, job_id):
    """Claim+expire until the job dead-letters to failed (no result)."""
    import time

    now = time.time()
    for _ in range(10):
        if store.claim_next(worker_id="w", now=now, lease_seconds=10) is None:
            break
        now += 11
    conn = sqlite3.connect(store.path)
    row = conn.execute(
        "SELECT state, attempt_count FROM review_jobs WHERE job_id = ?",
        (job_id,),
    ).fetchone()
    conn.close()
    return row


def test_failed_job_resurrects_on_new_delivery(tmp_path):
    """#189: a dead-lettered job (failed, no result) resurrects on a
    new delivery_id with a fresh attempt budget — re-delivery/reopen
    of the same head is not a permanent no-op."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    assert _dead_letter(store, first.job_id) == ("failed", 5)
    # Exact replay (same delivery_id + digest) stays a duplicate.
    replay = _enqueue(store)
    assert replay.duplicate_delivery is True
    assert store.claim_next(worker_id="w") is None
    # A new delivery_id resurrects the same job row.
    again = _enqueue(store, delivery_id="delivery-2", digest="b" * 64)
    assert again.job_id == first.job_id and again.created is False
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == first.job_id
    assert claim.attempt == 1


def test_blocked_no_result_job_resurrects_only_on_explicit_retry(tmp_path):
    """#189 sibling: a blocked job with no stored result (deterministic
    pre-result refusal) resurrects only on an explicit retry, never
    on a plain webhook/reconcile redelivery."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 5 "
        "WHERE job_id = ?",
        (first.job_id,),
    )
    conn.commit()
    conn.close()
    plain = _enqueue(store, delivery_id="delivery-2", digest="b" * 64)
    assert plain.job_id == first.job_id
    assert store.claim_next(worker_id="w") is None
    explicit = store.enqueue_review(
        delivery_id="command:c1", payload_sha256="c" * 64,
        repo="owner/repo", number=17, head_sha="a" * 40,
        installation_id=3, prompt_version="v5", explicit_retry=True,
    )
    assert explicit.job_id == first.job_id and explicit.created is False
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == first.job_id
    assert claim.attempt == 1


def _block_with_orphan(store, job_id, *, aged, journalled=False):
    """Block a job (no result) leaving one fingerprint-only reserved
    spend attempt behind — the live #1818 shape (#1838)."""
    import time

    conn = sqlite3.connect(store.path)
    if aged:
        conn.execute(
            "UPDATE spend_attempts SET created_at = ? WHERE job_id = ?",
            (time.time() - 7200, job_id),
        )
    if journalled:
        conn.execute(
            "UPDATE spend_attempts SET details_json = ? WHERE job_id = ?",
            (
                json.dumps(
                    {
                        "request_fingerprint": "a" * 64,
                        "generation_id": "gen-1",
                        "response_content": "journalled answer",
                    }
                ),
                job_id,
            ),
        )
    conn.execute(
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 5 WHERE job_id = ?",
        (job_id,),
    )
    conn.commit()
    conn.close()


def _explicit_resurrect(store):
    return store.enqueue_review(
        delivery_id="command:c1",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=True,
    )


def test_resurrection_settles_aged_orphaned_reservation_at_bound(tmp_path):
    """#1838: resurrecting a blocked job whose block cause is an aged,
    identity-less reserved spend attempt settles that orphan at its
    reservation bound (money stays charged, fingerprint superseded),
    so the fresh incarnation can send again instead of re-blocking
    at the first reserve. A plain redelivery neither resurrects nor
    settles."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    fingerprint = "a" * 64
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint=fingerprint
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=True)
    _enqueue(store, delivery_id="delivery-2", digest="b" * 64)
    assert store.spend_attempts(first.job_id)[0]["state"] == "reserved"

    explicit = _explicit_resurrect(store)
    assert explicit.job_id == first.job_id and explicit.created is False
    attempts = store.spend_attempts(first.job_id)
    assert len(attempts) == 1
    orphan = attempts[0]
    assert orphan["state"] == "settled"
    assert orphan["actual_usd"] == "0.10"
    assert orphan["details"]["resurrection_superseded"] is True
    assert orphan["details"]["attestation_valid"] is False
    assert orphan["details"]["superseded_request_fingerprint"] == fingerprint
    assert "request_fingerprint" not in orphan["details"]
    assert store.spend_state(first.job_id)["charged_usd"] == "0.10"
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == first.job_id
    # The fresh incarnation re-sends under a new attempt — even the
    # identical request, whose fingerprint the orphan superseded.
    assert (
        store.reserve_attempt(
            first.job_id, "attempt-2", "0.10", request_fingerprint=fingerprint
        )
        is True
    )


def test_resurrection_leaves_fresh_reservation_untouched(tmp_path):
    """#1838 bound: a reservation younger than the orphan bound is
    untouched by resurrection and still refuses a second send."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=False)
    _explicit_resurrect(store)
    assert store.spend_attempts(first.job_id)[0]["state"] == "reserved"
    with pytest.raises(UnresolvedSpendAttempt):
        store.reserve_attempt(
            first.job_id, "attempt-2", "0.10", request_fingerprint="b" * 64
        )


def test_resurrection_leaves_journalled_reservation_for_recovery(tmp_path):
    """#1838 bound: an aged reserved attempt carrying a journalled
    response identity is NOT settled at resurrection — crash
    recovery settles it from the journal on the next send attempt."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=True, journalled=True)
    _explicit_resurrect(store)
    attempt = store.spend_attempts(first.job_id)[0]
    assert attempt["state"] == "reserved"
    assert attempt["details"]["generation_id"] == "gen-1"


def test_resurrection_supersedes_settled_invalid_attempt(tmp_path):
    """#1904 (live #1894/#1895): a settled-but-unattested attempt
    (money accounted, attestation refused) blocks an explicitly
    resurrected job at cached_response before any fresh send — the
    #1838 orphan supersede never covered it. Explicit resurrection
    supersedes it (fingerprint moved, charge kept); a plain
    redelivery neither resurrects nor supersedes, and a valid
    settled attempt underneath is untouched and recoverable. RED
    on base: the invalid attempt keeps its fingerprint and
    cached_response raises recoverable=False."""
    from engine.budget import ReviewBudget

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    valid_fp, invalid_fp = "a" * 64, "b" * 64
    assert store.reserve_attempt(
        first.job_id, "attempt-valid", "0.10", request_fingerprint=valid_fp
    )
    store.settle_attempt(
        first.job_id,
        "attempt-valid",
        "0.10",
        details={
            "request_fingerprint": valid_fp,
            "attestation_valid": True,
            "response_content": "older valid answer",
            "actual_cost_usd": "0.10",
        },
    )
    assert store.reserve_attempt(
        first.job_id, "attempt-invalid", "0.10", request_fingerprint=invalid_fp
    )
    store.settle_attempt(
        first.job_id,
        "attempt-invalid",
        "0.10",
        details={
            "request_fingerprint": invalid_fp,
            "attestation_valid": False,
            "response_content": "unattested answer",
            "actual_cost_usd": "0.10",
        },
    )
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 5 WHERE job_id = ?",
        (first.job_id,),
    )
    conn.commit()
    conn.close()
    # Plain redelivery: no resurrection, no supersede.
    _enqueue(store, delivery_id="delivery-2", digest="c" * 64)
    attempt = store.spend_attempts(first.job_id)[1]
    assert attempt["details"].get("resurrection_superseded") is not True
    assert attempt["details"]["request_fingerprint"] == invalid_fp
    # Explicit retry: supersede the settled-invalid attempt only.
    explicit = _explicit_resurrect(store)
    assert explicit.job_id == first.job_id and explicit.created is False
    attempts = store.spend_attempts(first.job_id)
    valid_attempt, invalid_attempt = attempts[0], attempts[1]
    assert valid_attempt["details"].get("resurrection_superseded") is not True
    assert valid_attempt["details"]["request_fingerprint"] == valid_fp
    assert invalid_attempt["state"] == "settled"
    assert invalid_attempt["actual_usd"] == "0.10"
    assert invalid_attempt["details"]["resurrection_superseded"] is True
    assert invalid_attempt["details"]["superseded_request_fingerprint"] == invalid_fp
    assert "request_fingerprint" not in invalid_attempt["details"]
    budget = ReviewBudget(
        ledger=store, job_id=first.job_id, max_completion_tokens=100
    )
    assert budget.cached_response() == "older valid answer"
    # The fresh incarnation may re-send the superseded request.
    assert store.reserve_attempt(
        first.job_id, "attempt-3", "0.10", request_fingerprint=invalid_fp
    )


def test_blocked_job_with_result_never_resurrects(tmp_path):
    """A blocked job with a stored result stays terminal even on an
    explicit retry: results are immutable and _resume would only
    re-block it (#1798)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.save_review_result(
        first.job_id, "marker-1", {"comments": []}, state="blocked"
    )
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 5 "
        "WHERE job_id = ?",
        (first.job_id,),
    )
    conn.commit()
    conn.close()
    store.enqueue_review(
        delivery_id="command:c1", payload_sha256="c" * 64,
        repo="owner/repo", number=17, head_sha="a" * 40,
        installation_id=3, prompt_version="v5", explicit_retry=True,
    )
    assert store.claim_next(worker_id="w") is None


def test_enqueue_rejects_non_bool_explicit_retry(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    with pytest.raises(ValueError):
        store.enqueue_review(
            delivery_id="d1", payload_sha256="a" * 64, repo="owner/repo",
            number=17, head_sha="a" * 40, installation_id=3,
            prompt_version="v5", explicit_retry=1,
        )


def test_benchmark_experiment_registration_and_binding(tmp_path):
    """Regression #51: register+bind against a store-created DB, no fixtures."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.register_spend_cap("campaign", "1.00")
    assert (
        store.register_benchmark_experiment("exp-1", "a" * 64, spend_cap_id="campaign")
        is True
    )
    # Idempotent re-register; conflicting scope is immutable.
    assert (
        store.register_benchmark_experiment("exp-1", "a" * 64, spend_cap_id="campaign")
        is False
    )
    with pytest.raises(SpendSettlementConflict):
        store.register_benchmark_experiment("exp-1", "b" * 64)
    with pytest.raises(KeyError):
        store.register_benchmark_experiment("exp-2", "a" * 64, spend_cap_id="nope")

    job = _enqueue(store)
    assert (
        store.set_review_budget(
            job.job_id, "0.50", spend_cap_id="campaign", benchmark_experiment_id="exp-1"
        )
        is True
    )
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
            worker_id="w",
            now=t,
            lease_seconds=0.1,
            max_attempts=3,
        )
        assert claim is not None and claim.job_id == job.job_id
    # Fourth claim: exhausted -> dead-lettered, never returned again.
    dead_lettered: list[DeadLetter] = []
    assert (
        store.claim_next(
            worker_id="w",
            now=103.0,
            lease_seconds=0.1,
            max_attempts=3,
            dead_lettered=dead_lettered,
        )
        is None
    )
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
        worker_id="w",
        now=1000.0,
        max_attempts=5,
        dead_lettered=dead_lettered,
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


@pytest.mark.parametrize(
    "result_kind,expected_job,expected_result,reported",
    [
        ("posted", "complete", "posted", False),
        ("dry_run", "complete", "dry_run", False),
        ("blocked", "blocked", "blocked", True),
        ("posting", "blocked", "blocked", True),
        ("ready", "blocked", "blocked", True),
        ("none", "failed", None, True),
    ],
)
def test_claim_next_exhausted_follows_result_state(
    tmp_path, result_kind, expected_job, expected_result, reported
):
    """Regression #347: exhaustion must not stamp a posted review's job
    failed, nor strand a posting result forever."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    if result_kind != "none":
        state = "ready" if result_kind in ("posted", "posting") else result_kind
        assert store.save_review_result(
            job.job_id, "marker-347", {"ok": True}, state=state
        )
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
    assert (
        store.claim_next(
            worker_id="w",
            now=600.0,
            max_attempts=5,
            dead_lettered=dead_lettered,
        )
        is None
    )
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
                payload_sha256="a" * 64,
                repo="owner/repo",
                number=17,
                head_sha="a" * 40,
                installation_id=3,
                prompt_version="v5",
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
    jobs = [_enqueue(store, delivery_id=f"delivery-{n}", number=n) for n in (1, 2)]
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


def test_spend_cap_null_status_backfilled_to_open(tmp_path):
    """Regression #1642: a pre-existing nullable status column can
    hold NULL rows (legacy/hand-migrated shape). Init only ALTERs
    when the column is absent, so NULL rows stayed wedged:
    register_spend_cap raised 'closed' and close_spend_cap raised
    'invalid status' forever. Init must backfill NULL -> 'open'."""
    path = tmp_path / "delivery.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE spend_caps ("
        "cap_id TEXT PRIMARY KEY, limit_usd TEXT NOT NULL, status TEXT)"
    )
    conn.execute("INSERT INTO spend_caps VALUES (?, ?, NULL)", ("legacy", "1.00"))
    conn.commit()
    conn.close()

    store = DeliveryStore(path)

    with sqlite3.connect(path) as conn:
        status = conn.execute(
            "SELECT status FROM spend_caps WHERE cap_id = 'legacy'"
        ).fetchone()[0]
    assert status == "open"
    assert store.spend_cap_state("legacy")["closed"] is False
    assert store.register_spend_cap("legacy", "1.00") is False
    assert store.close_spend_cap("legacy") is True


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
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="review",
        source_comment_id=101,
        source_kind="issue_comment",
    )
    assert store.mark_command_processed(old_cmd, now=old) is True
    pending_cmd = store.record_command(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="explain",
        argument="2",
        source_comment_id=102,
        source_kind="issue_comment",
    )
    claimed_cmd = store.record_command(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="review",
        source_comment_id=103,
        source_kind="issue_comment",
    )
    assert store.claim_command(claimed_cmd, "tok", now=old) is True
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE pascal_commands SET created_at = ? WHERE command_id = ?",
        (old, pending_cmd),
    )
    conn.commit()
    conn.close()
    assert _counts(store) == {"webhook_deliveries": 3, "pascal_commands": 3}
    assert live.job_id  # live job exists; its delivery row is the one kept

    pruned = store.prune_retention(max_age_seconds=30 * day, now=now)
    assert pruned == {"webhook_deliveries": 1, "pascal_commands": 1}
    assert _counts(store) == {"webhook_deliveries": 2, "pascal_commands": 2}
    # Nothing left to prune on a second sweep.
    assert store.prune_retention(max_age_seconds=30 * day, now=now) == {
        "webhook_deliveries": 0,
        "pascal_commands": 0,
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
        delivery_id="d-huge",
        payload_sha256="a" * 64,
        repo="o/r",
        number=1,
        head_sha="a" * 40,
        installation_id=1,
        prompt_version="v1",
        received_at=1000.0,
    )
    with _pytest.raises(ValueError):
        store.enqueue_review(
            delivery_id="d2",
            payload_sha256="b" * 64,
            repo="o/r",
            number=2,
            head_sha="b" * 40,
            installation_id=1,
            prompt_version="v1",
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
            repo="o/r",
            number=1,
            comment_id=1,
            sentiment="positive",
            reaction_count=1,
            finding_key="k",
            path="a.py",
            finding_title="t",
            now=HUGE_INT,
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


def test_pre_pass_mode_rebuild_detects_lowercase_unique(tmp_path):
    """Regression #971: lowercase 4-col UNIQUE must still trigger rebuild."""
    path = tmp_path / "lower.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        "create table review_jobs ("
        "job_id text primary key, repo text not null, "
        "number integer not null, head_sha text not null, "
        "installation_id integer not null, prompt_version text not null, "
        "state text not null, created_at real not null, "
        "updated_at real not null, attempt_count integer not null default 0, "
        "lease_owner text, lease_token text, lease_until real, "
        "unique (repo, number, head_sha, prompt_version))"
    )
    conn.execute(
        "insert into review_jobs (job_id, repo, number, head_sha, "
        "installation_id, prompt_version, state, created_at, updated_at) "
        "values ('legacy-job', 'owner/repo', 17, ?, 3, 'v5', 'queued', 1, 1)",
        ("a" * 40,),
    )
    conn.commit()
    conn.close()
    store = DeliveryStore(path)
    # pass_mode now part of the key: second pass_mode for same head queues.
    res1 = _enqueue(
        store, delivery_id="d1", digest="a" * 64, head_sha="a" * 40, pass_mode="single"
    )
    res2 = _enqueue(
        store,
        delivery_id="d2",
        digest="b" * 64,
        head_sha="a" * 40,
        pass_mode="per_file",
    )
    assert res1.job_id == "legacy-job"  # dedupe onto rebuilt row
    assert res2.created or res2.job_id != res1.job_id


def test_pascal_commands_column_order_not_contract(tmp_path):
    """Regression #972: ALTER-appended vs fresh order both serve queries."""
    # Fresh path (source_kind before created_at in _SCHEMA).
    fresh = DeliveryStore(tmp_path / "fresh.sqlite3")
    fresh.record_command(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="review",
        actor="alice",
        source_comment_id=99,
        source_kind="issue_comment",
    )
    assert fresh.pending_commands()
    # Migrated path: exact pre-kind shape from the #346 migration test
    # (ALTER appends source_kind after claim_token). Explicit-column
    # queries must work identically; source_kind backfills.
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
    legacy = DeliveryStore(path)
    legacy.record_command(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="explain",
        argument="2",
        actor="bob",
        source_comment_id=7,
        source_kind="issue_comment",
    )
    kinds = [p_["source_kind"] for p_ in legacy.pending_commands(limit=5)]
    assert kinds == ["issue_comment", "issue_comment"]


def test_pass_mode_table_without_uniqueness_gets_unique_restored(tmp_path):
    """Regression #970: pass_mode present but no uniqueness at all must
    not be a silent init no-op; the 5-col guarantee is restored."""
    path = tmp_path / "nounique.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE review_jobs ("
        "job_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
        "number INTEGER NOT NULL, head_sha TEXT NOT NULL, "
        "installation_id INTEGER NOT NULL, prompt_version TEXT NOT NULL, "
        "pass_mode TEXT NOT NULL DEFAULT 'single', "
        "state TEXT NOT NULL, created_at REAL NOT NULL, "
        "updated_at REAL NOT NULL, attempt_count INTEGER NOT NULL DEFAULT 0, "
        "lease_owner TEXT, lease_token TEXT, lease_until REAL)"
    )
    conn.execute(
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, "
        "installation_id, prompt_version, pass_mode, state, created_at, updated_at) "
        "VALUES ('legacy-job', 'owner/repo', 17, ?, 3, 'v5', 'single', 'queued', 1, 1)",
        ("a" * 40,),
    )
    conn.commit()
    conn.close()
    DeliveryStore(path)
    conn = sqlite3.connect(path)
    with __import__("pytest").raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO review_jobs (job_id, repo, number, head_sha, "
            "installation_id, prompt_version, pass_mode, state, created_at, updated_at) "
            "VALUES ('dupe-job', 'owner/repo', 17, ?, 3, 'v5', 'single', 'queued', 2, 2)",
            ("a" * 40,),
        )
    conn.close()
    # Reopen is a stable no-op.
    DeliveryStore(path)


def test_uq_review_jobs_unique_converges_with_fresh_schema(tmp_path):
    """Regression #969: redundant uq index beside table constraint drops."""
    src = tmp_path / "fresh.sqlite3"
    DeliveryStore(src)
    # Simulate an old-migrated DB: add the redundant standalone index.
    conn = sqlite3.connect(src)
    conn.execute(
        "CREATE UNIQUE INDEX uq_review_jobs_unique "
        "ON review_jobs(repo, number, head_sha, prompt_version, pass_mode)"
    )
    conn.commit()
    conn.close()
    DeliveryStore(src)  # reopen must drop the duplicate
    conn = sqlite3.connect(src)
    names = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='review_jobs'"
        )
    ]
    conn.close()
    assert "uq_review_jobs_unique" not in names
    # And #970-style duplicate insert still rejected by table constraint.
    store = DeliveryStore(src)
    _enqueue(store, delivery_id="d1", digest="a" * 64, head_sha="a" * 40)
    conn = sqlite3.connect(src)
    import pytest as _pt

    with _pt.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO review_jobs (job_id, repo, number, head_sha, "
            "installation_id, prompt_version, pass_mode, state, created_at, updated_at) "
            "VALUES ('dupe', 'owner/repo', 17, ?, 3, 'v5', 'single', 'queued', 2, 2)",
            ("a" * 40,),
        )
    conn.close()


def test_pre_pass_mode_migration_drops_stale_scratch_table(tmp_path):
    """Regression #702: a leftover review_jobs_new from an interrupted
    legacy rebuild must not wedge DeliveryStore init forever."""
    path = _legacy_pre_pass_mode_db(tmp_path / "stale.sqlite3", stale_scratch=True)
    store = DeliveryStore(path)
    claim = store.claim_next(worker_id="migration-check")
    assert claim is not None and claim.job_id == "legacy-job"
    # Reopening is a no-op.
    DeliveryStore(path)


def test_pre_pass_mode_rebuild_drops_extra_old_columns(tmp_path):
    """Regression #973: extra column in old table must not wedge rebuild."""
    path = tmp_path / "extra.sqlite3"
    _legacy_pre_pass_mode_db(path)
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE review_jobs ADD COLUMN future_col TEXT")
    conn.execute("UPDATE review_jobs SET future_col = 'x'")
    conn.commit()
    conn.close()
    store = DeliveryStore(path)  # must not raise OperationalError
    claim = store.claim_next(worker_id="migration-check")
    assert claim is not None and claim.job_id == "legacy-job"
    DeliveryStore(path)  # reopen is a no-op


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
        store.record_command(
            repo="owner/repo",
            number=17,
            installation_id=3,
            command="explain",
            argument="2",
            actor="alice",
            source_comment_id=42,
        )
    with pytest.raises(ValueError):
        store.prune_retention(max_age_seconds=3600)
    with pytest.raises(ValueError):
        store.record_feedback(
            repo="owner/repo",
            number=17,
            comment_id=1,
            sentiment="positive",
            reaction_count=1,
        )
    with pytest.raises(ValueError):
        store.record_worker_heartbeat("worker-1")


@pytest.mark.parametrize(
    "poison",
    [
        "NOT-JSON",
        '"junk"',
        "[1,2]",
        "42",
        "null",
        "[" * 3000 + "]" * 3000,
        '{"cost_usd": ' + "9" * 5000 + "}",
    ],
)
def test_corrupt_spend_details_do_not_wedge_spend_lifecycle(tmp_path, poison):
    """Regression #1042/#1245: a corrupt/non-dict persisted details_json reads
    as {} — reserve raises the typed unresolved error, settle/record
    self-heal with well-formed JSON, spend_attempts returns {}."""
    import json as _json

    def poisoned_store(name):
        path = tmp_path / name
        store = DeliveryStore(path)
        job = _enqueue(store, delivery_id=f"d-{name}", digest="b" * 64)
        store.set_review_budget(job.job_id, "0.50")
        store.reserve_attempt(job.job_id, "att1", "0.10")
        conn = sqlite3.connect(path)
        conn.execute(
            "UPDATE spend_attempts SET details_json=? WHERE attempt_id='att1'",
            (poison,),
        )
        conn.commit()
        conn.close()
        return store, job.job_id

    # Read paths: no raw JSONDecodeError/AttributeError/TypeError.
    store, job_id = poisoned_store("read.sqlite3")
    attempts = store.spend_attempts(job_id)
    assert attempts[0]["details"] == {}
    # No fingerprint matches {} -> None (the typed reserved-branch raise
    # only fires on an actual fingerprint match, as before).
    assert store.request_response(job_id, "a" * 64) is None
    # Fingerprinted reserve: reserved row still fails closed, typed.
    with pytest.raises(UnresolvedSpendAttempt):
        store.reserve_attempt(job_id, "att2", "0.10", request_fingerprint="c" * 64)

    # record_attempt_response self-heals the row.
    store, job_id = poisoned_store("record.sqlite3")
    assert (
        store.record_attempt_response(job_id, "att1", {"generation_id": "g1"}) is True
    )
    assert store.spend_attempts(job_id)[0]["details"]["generation_id"] == "g1"

    # settle_attempt self-heals and replays consistently.
    store, job_id = poisoned_store("settle.sqlite3")
    assert store.settle_attempt(job_id, "att1", "0.05", details={"model": "m"}) is True
    assert store.spend_attempts(job_id)[0]["details"] == {"model": "m"}
    assert store.settle_attempt(job_id, "att1", "0.05", details={"model": "m"}) is False
    # Row on disk is well-formed dict JSON again.
    conn = sqlite3.connect(tmp_path / "settle.sqlite3")
    raw = conn.execute(
        "SELECT details_json FROM spend_attempts WHERE attempt_id='att1'"
    ).fetchone()[0]
    conn.close()
    assert isinstance(_json.loads(raw), dict)


def test_recent_jobs_comments_limit_caps_list_but_keeps_true_count(tmp_path):
    """Regression #945: recent_jobs(comments_limit=N) caps the
    returned list at parse time while comments_count stays the true
    total; the default (None) still returns the full list."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="d1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v15",
    )
    comments = [
        {"path": "src/a.py", "line": i, "body": f"finding {i}"} for i in range(15)
    ]
    store.save_review_result(
        job.job_id, "marker-1", {"comments": comments}, state="dry_run"
    )

    capped = store.recent_jobs(limit=1, comments_limit=10)
    assert len(capped[0]["comments"]) == 10
    assert capped[0]["comments"][0]["body"] == "finding 0"
    assert capped[0]["comments_count"] == 15

    full = store.recent_jobs(limit=1)
    assert len(full[0]["comments"]) == 15
    assert full[0]["comments_count"] == 15

    zero = store.recent_jobs(limit=1, comments_limit=0)
    assert zero[0]["comments"] == []
    assert zero[0]["comments_count"] == 15

    for bad in (-1, True, "10", 1.5):
        try:
            store.recent_jobs(limit=1, comments_limit=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"comments_limit={bad!r} accepted")


def test_recent_jobs_surfaces_verify_failed(tmp_path):
    """Regression #1677: the worker persists verify_failed per result,
    but recent_jobs stripped it, so the operator surface (/api/history
    + dashboard) never showed a silently broken verifier."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="d1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v15",
    )
    store.save_review_result(
        job.job_id,
        "marker-1",
        {"comments": [], "verify_failed": True},
        state="dry_run",
    )
    assert store.recent_jobs(limit=1)[0]["verify_failed"] is True

    job2 = store.enqueue_review(
        delivery_id="d2",
        payload_sha256="b" * 64,
        repo="owner/repo",
        number=18,
        head_sha="b" * 40,
        installation_id=3,
        prompt_version="v15",
    )
    store.save_review_result(
        job2.job_id,
        "marker-2",
        {"comments": []},
        state="dry_run",
    )
    rows = {r["number"]: r for r in store.recent_jobs(limit=2)}
    assert rows[18]["verify_failed"] is False


def test_recent_jobs_reads_non_finite_columns_as_none(tmp_path):
    """#1629 / #1644: REAL infinity in number/attempt_count/created_at/
    updated_at (9e999, or a huge digit string that overflows INTEGER
    affinity) must not reach the response as literal Infinity — that is
    invalid JSON and the dashboard's history load dies on r.json()."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = store.enqueue_review(
        delivery_id="d1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v15",
    )
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_jobs SET number = ?, attempt_count = ?, "
            "created_at = ?, updated_at = ? WHERE job_id = ?",
            (9e999, 9e999, 9e999, 9e999, job.job_id),
        )
        conn.commit()

    row = store.recent_jobs(limit=1)[0]
    assert row["number"] is None
    assert row["attempt_count"] is None
    assert row["created_at"] is None
    assert row["updated_at"] is None
    # The response body the handler sends must stay strict JSON.
    json.dumps(row, allow_nan=False)

    # A normal job keeps its numbers.
    store.enqueue_review(
        delivery_id="d2",
        payload_sha256="b" * 64,
        repo="owner/repo",
        number=23,
        head_sha="b" * 40,
        installation_id=3,
        prompt_version="v15",
    )
    good = [r for r in store.recent_jobs(limit=2) if r["job_id"] != job.job_id][0]
    assert good["number"] == 23
    assert isinstance(good["attempt_count"], int)
    assert isinstance(good["created_at"], float)


def test_block_review_result_rejects_wrong_marker(tmp_path):
    """#916: block_review_result requires the caller's marker to match
    the stored one — a wrong-marker call refuses and leaves the
    live result untouched (not permanently unpostable)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.save_review_result(job.job_id, "marker-1", {"comments": []})

    with pytest.raises(SpendSettlementConflict, match="marker does not match"):
        store.block_review_result(job.job_id, "WRONG", "why")
    assert store.get_review_result(job.job_id)["state"] == "ready"

    # Control: the correct marker blocks.
    assert store.block_review_result(job.job_id, "marker-1", "why") is True
    assert store.get_review_result(job.job_id)["state"] == "blocked"


def test_finish_rejects_non_terminal_state(tmp_path):
    """#919: finish() only accepts terminal states — 'queued' (or any
    other state) raises instead of resurrecting a claimed job for
    reclaim by another worker."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    queued = _enqueue(store)
    claim = store.claim_next(worker_id="worker-a", now=100, lease_seconds=100)
    assert claim.job_id == queued.job_id

    for bad_state in ("queued", "processing", "bogus", ""):
        with pytest.raises(ValueError, match="terminal state"):
            store.finish(queued.job_id, claim.lease_token, now=110, state=bad_state)
    # The rejections left the lease intact: a terminal finish works
    # and the job is not reclaimable afterwards.
    assert (
        store.finish(queued.job_id, claim.lease_token, now=120, state="blocked") is True
    )
    assert store.claim_next(worker_id="worker-b", now=200, lease_seconds=10) is None


def test_begin_review_post_rejects_wrong_marker(tmp_path):
    """#914: begin_review_post requires the caller's marker to match
    the stored one — a wrong-marker call refuses instead of claiming
    the single POST slot (state stays ready)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.save_review_result(job.job_id, "marker-1", {"comments": []})

    with pytest.raises(SpendSettlementConflict, match="marker does not match"):
        store.begin_review_post(job.job_id, "WRONG")
    assert store.get_review_result(job.job_id)["state"] == "ready"

    # Control: the correct marker claims the POST slot.
    assert store.begin_review_post(job.job_id, "marker-1") is True
    assert store.get_review_result(job.job_id)["state"] == "posting"


def test_mark_review_posted_refuses_blocked_and_dry_run(tmp_path):
    """#917: mark_review_posted's state allowlist refuses states
    other than ready/posting — a blocked or dry_run result can
    never be marked posted (fabricating a live review id)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    # blocked: ready -> blocked, then mark-posted refuses.
    blocked_job = _enqueue(store, delivery_id="blocked-1", number=21)
    store.save_review_result(blocked_job.job_id, "marker-b", {"comments": []})
    assert store.block_review_result(blocked_job.job_id, "marker-b", "why") is True
    with pytest.raises(SpendSettlementConflict, match="cannot be marked posted"):
        store.mark_review_posted(blocked_job.job_id, "marker-b", 42)
    assert store.get_review_result(blocked_job.job_id)["state"] == "blocked"

    # dry_run: saved directly in dry_run state, mark-posted refuses.
    dry_job = _enqueue(store, delivery_id="dry-2", number=22)
    store.save_review_result(
        dry_job.job_id, "marker-d", {"comments": []}, state="dry_run"
    )
    with pytest.raises(SpendSettlementConflict, match="cannot be marked posted"):
        store.mark_review_posted(dry_job.job_id, "marker-d", 42)
    assert store.get_review_result(dry_job.job_id)["state"] == "dry_run"

    # Control: ready marks posted.
    ready_job = _enqueue(store, delivery_id="ready-2", number=23)
    store.save_review_result(ready_job.job_id, "marker-r", {"comments": []})
    assert store.mark_review_posted(ready_job.job_id, "marker-r", 42) is True
    assert store.get_review_result(ready_job.job_id)["state"] == "posted"


def test_reserve_attempt_refused_under_closed_spend_cap(tmp_path):
    """#911: reserve_attempt re-checks the bound shared cap at
    reserve time — closing the cap after binding refuses new
    reservations (closed-at-bind-time is checked elsewhere)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.register_spend_cap("cap-1", "1.00")
    assert store.set_review_budget(job.job_id, "0.50", spend_cap_id="cap-1") is True

    # Control: reserving under the open cap works; settle it so the
    # next reserve reaches the cap check, not the unresolved guard.
    assert store.reserve_attempt(job.job_id, "before-close", "0.10") is True
    assert (
        store.settle_attempt(job.job_id, "before-close", "0.05", details={"model": "m"})
        is True
    )

    assert store.close_spend_cap("cap-1") is True
    with pytest.raises(BudgetExceeded, match="shared spend cap is closed"):
        store.reserve_attempt(job.job_id, "after-close", "0.10")


def test_record_attempt_response_must_precede_settlement(tmp_path):
    """#912: record_attempt_response only works while the attempt is
    still reserved — recording response identity after settlement
    refuses instead of silently persisting nothing (the caller
    would believe the identity is durable for crash recovery)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    assert store.reserve_attempt(job.job_id, "attempt-1", "0.10") is True

    # Control: recording while reserved works.
    assert (
        store.record_attempt_response(
            job.job_id, "attempt-1", {"generation_id": "g1", "response_content": "[]"}
        )
        is True
    )
    assert (
        store.settle_attempt(job.job_id, "attempt-1", "0.05", details={"model": "m"})
        is True
    )

    # After settlement, a late record refuses.
    with pytest.raises(SpendSettlementConflict, match="must precede settlement"):
        store.record_attempt_response(
            job.job_id, "attempt-1", {"generation_id": "g2", "response_content": "[]"}
        )


def test_release_attempt_refuses_settled_attempt(tmp_path):
    """#909: release_attempt only works on an unresolved reservation —
    releasing a settled attempt refuses instead of erasing its
    charge to not_sent/$0 (a billed charge wiped by a late proof)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    assert store.reserve_attempt(job.job_id, "attempt-1", "0.20") is True
    store.record_attempt_response(
        job.job_id, "attempt-1", {"generation_id": "g1", "response_content": "[]"}
    )
    assert (
        store.settle_attempt(job.job_id, "attempt-1", "0.20", details={"model": "m"})
        is True
    )
    assert store.spend_state(job.job_id)["charged_usd"] == "0.20"

    with pytest.raises(SpendSettlementConflict, match="only an unresolved reservation"):
        store.release_attempt(job.job_id, "attempt-1", proof="never sent")
    assert store.spend_state(job.job_id)["charged_usd"] == "0.20"
    assert store.spend_attempts(job.job_id)[0]["state"] == "settled"

    # Control: releasing a still-reserved attempt works.
    assert store.reserve_attempt(job.job_id, "attempt-2", "0.10") is True
    assert store.release_attempt(job.job_id, "attempt-2", proof="never sent") is True


def test_reserve_attempt_refused_under_closed_benchmark_experiment(tmp_path):
    """#910: reserve_attempt re-checks the bound benchmark experiment
    at reserve time — closing the experiment after binding refuses
    new reservations (the bind-time check is a separate site)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.register_spend_cap("cap-1", "1.00")
    store.register_benchmark_experiment("exp-1", "a" * 64, spend_cap_id="cap-1")
    assert (
        store.set_review_budget(job.job_id, "0.50", benchmark_experiment_id="exp-1")
        is True
    )

    # Control: reserving under the open experiment works; settle it so
    # the next reserve reaches the experiment check.
    assert store.reserve_attempt(job.job_id, "before-close", "0.10") is True
    assert (
        store.settle_attempt(job.job_id, "before-close", "0.05", details={"model": "m"})
        is True
    )

    conn = store._connect()
    try:
        conn.execute(
            "UPDATE benchmark_spend_experiments SET status = 'closed' "
            "WHERE experiment_id = 'exp-1'"
        )
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(BudgetExceeded, match="benchmark experiment is closed"):
        store.reserve_attempt(job.job_id, "after-close", "0.10")


def test_save_review_result_rejects_non_initial_state(tmp_path):
    """#913: save_review_result only accepts initial states
    (ready/dry_run/blocked) — state='posted' (or any other) cannot
    fabricate a result as if a POST had already happened."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)

    for bad_state in ("posted", "posting", "bogus", ""):
        with pytest.raises(ValueError, match="initial result state"):
            store.save_review_result(
                job.job_id, f"m-{bad_state}", {"comments": []}, state=bad_state
            )

    # Control: an initial state saves.
    assert (
        store.save_review_result(job.job_id, "m-ok", {"comments": []}, state="ready")
        is True
    )
    assert store.get_review_result(job.job_id)["state"] == "ready"


def test_mark_review_posted_rejects_wrong_marker(tmp_path):
    """#915: mark_review_posted requires the caller's marker to match
    the stored one — a wrong-marker call refuses instead of recording
    the result posted under a foreign marker."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.save_review_result(job.job_id, "marker-1", {"comments": []})

    with pytest.raises(SpendSettlementConflict, match="marker does not match"):
        store.mark_review_posted(job.job_id, "WRONG", 42)
    assert store.get_review_result(job.job_id)["state"] == "ready"

    # Control: the correct marker marks posted.
    assert store.mark_review_posted(job.job_id, "marker-1", 42) is True
    result = store.get_review_result(job.job_id)
    assert result["state"] == "posted"
    assert result["review_id"] == 42


def test_block_review_result_refuses_posted_and_dry_run(tmp_path):
    """#918: block_review_result's state allowlist refuses states
    other than ready/posting — a posted result (live GitHub review)
    or a dry_run result can never be rewritten to blocked."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    # posted: ready -> posting -> posted (id 42), then block refuses.
    posted_job = _enqueue(store, delivery_id="posted-1", number=18)
    store.save_review_result(posted_job.job_id, "marker-p", {"comments": [1]})
    assert store.begin_review_post(posted_job.job_id, "marker-p") is True
    assert store.mark_review_posted(posted_job.job_id, "marker-p", 42) is True
    with pytest.raises(SpendSettlementConflict, match="cannot be blocked"):
        store.block_review_result(posted_job.job_id, "marker-p", "why")
    assert store.get_review_result(posted_job.job_id)["state"] == "posted"

    # dry_run: saved directly in dry_run state, block refuses.
    dry_job = _enqueue(store, delivery_id="dry-1", number=19)
    store.save_review_result(
        dry_job.job_id, "marker-d", {"comments": []}, state="dry_run"
    )
    with pytest.raises(SpendSettlementConflict, match="cannot be blocked"):
        store.block_review_result(dry_job.job_id, "marker-d", "why")
    assert store.get_review_result(dry_job.job_id)["state"] == "dry_run"

    # Controls: ready and posting still block.
    ready_job = _enqueue(store, delivery_id="ready-1", number=20)
    store.save_review_result(ready_job.job_id, "marker-r", {"comments": []})
    assert store.block_review_result(ready_job.job_id, "marker-r", "why") is True
    assert store.get_review_result(ready_job.job_id)["state"] == "blocked"


def test_claim_next_rejects_non_list_dead_lettered_up_front(tmp_path):
    """Regression #857 (follow-up to #401): a tuple/dict/str/int
    dead_lettered out-param crashed with AttributeError on
    .append mid-transaction, rolling back the dead-letter so
    every later claim re-selected the exhausted job and crashed
    again — the queue wedged. A non-list (non-None) dead_lettered
    is now rejected with ValueError before any transaction, and
    the exhausted job is untouched; a real list still dead-
    letters (control via the sibling tests).
    (Mutation-verified: dropping the validation re-raises
    AttributeError and leaves the job processing.)"""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    for t in (100.0, 101.0, 102.0):
        assert (
            store.claim_next(
                worker_id="w",
                now=t,
                lease_seconds=0.1,
                max_attempts=3,
            )
            is not None
        )
    for bad in ((), "x", 5, {"a": 1}):
        with pytest.raises(ValueError, match="dead_lettered"):
            store.claim_next(
                worker_id="w",
                now=103.0,
                lease_seconds=0.1,
                max_attempts=3,
                dead_lettered=bad,
            )
    with sqlite3.connect(path) as conn:
        state = conn.execute(
            "SELECT state FROM review_jobs WHERE job_id = ?", (job.job_id,)
        ).fetchone()[0]
    assert state == "processing"  # untouched: no partial dead-letter
    # Control: a real list dead-letters normally afterwards.
    out = []
    assert (
        store.claim_next(
            worker_id="w",
            now=103.0,
            lease_seconds=0.1,
            max_attempts=3,
            dead_lettered=out,
        )
        is None
    )
    assert [d.job_id for d in out] == [job.job_id]


def test_webhook_deliveries_received_at_index_covers_prune(tmp_path):
    """Regression #858: the retention sweep DELETE full-scanned
    webhook_deliveries (no received_at index existed; only the PK
    autoindex), so sweep cost grew with total deliveries ever
    received. The schema now carries
    idx_webhook_deliveries_received(received_at) — created at
    init for fresh AND existing DBs (CREATE INDEX IF NOT EXISTS
    in _SCHEMA) — and the prune DELETE plans as a SEARCH on it.
    (Mutation-verified: dropping the index line turns the plan
    back into a SCAN and fails this test.)"""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    conn = sqlite3.connect(store.path)
    try:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' "
            "AND name = 'idx_webhook_deliveries_received'"
        ).fetchone()
        assert row is not None
        assert "received_at" in row[0]
        plan = "\n".join(
            r[-1]
            for r in conn.execute(
                "EXPLAIN QUERY PLAN DELETE FROM webhook_deliveries "
                "WHERE received_at < 1700000000.0 AND job_id IN "
                "(SELECT job_id FROM review_jobs "
                "WHERE state IN ('complete', 'blocked', 'failed'))"
            )
        )
    finally:
        conn.close()
    assert "SCAN webhook_deliveries" not in plan
    assert "idx_webhook_deliveries_received" in plan


def test_unbindable_identity_params_take_unknown_id_surface(tmp_path):
    """Regression #854: job_id/attempt_id/command_id/lease-token
    params bound straight into sqlite3 in 19 methods, so a list
    raised sqlite3.ProgrammingError and a huge int OverflowError
    instead of each method's unknown-id surface (False / KeyError
    / [] / ValueError). Identity params now take that surface
    up front when not str; real ids are unaffected (sibling
    suites). #267/#677 exemplars spend_state / get_review_result
    / spend_cap_state included — they still leaked too.
    (Mutation-verified: removing a guard re-raises the raw
    sqlite error at that site.)"""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "1.00")
    store.reserve_attempt(job.job_id, "att-854", "0.10")
    bads = (["x"], 10**30)
    for bad in bads:
        # False-surface (lease/token commands)
        assert store.renew_lease(bad, "tok") is False
        assert store.renew_lease(job.job_id, bad) is False
        assert store.finish(bad, "tok") is False
        assert store.finish(job.job_id, bad) is False
        assert store.claim_command(bad, "tok") is False
        assert store.renew_command_claim(bad, "tok") is False
        assert store.release_command(bad, "tok") is False
        assert store.release_command("cmd-x", bad) is False
        assert store.mark_command_processed(bad) is False
        assert store.mark_command_processed("cmd-x", claim_token=bad) is False
        # []-surface
        assert store.spend_attempts(bad) == []
        # KeyError-surface
        for fn in (
            lambda b=bad: store.set_review_budget(b, "0.10"),
            lambda b=bad: store.settle_attempt(b, "att-854", "0.10", details={}),
            lambda b=bad: store.settle_attempt(job.job_id, b, "0.10", details={}),
            lambda b=bad: store.record_attempt_response(
                b, "att-854", details={"generation_id": "g"}
            ),
            lambda b=bad: store.record_attempt_response(
                job.job_id, b, details={"generation_id": "g"}
            ),
            lambda b=bad: store.spend_job_identity(b),
            lambda b=bad: store.release_attempt(b, "att-854", proof="p"),
            lambda b=bad: store.release_attempt(job.job_id, b, proof="p"),
            lambda b=bad: store.save_review_result(b, "m854", {}),
            lambda b=bad: store.begin_review_post(b, "m854"),
            lambda b=bad: store.rearm_review_post(b, "m854", "tok", retry_after_s=1.0),
            lambda b=bad: store.block_review_result(b, "m854", "r"),
            lambda b=bad: store.mark_review_posted(b, "m854", 1),
            lambda b=bad: store.get_review_result(b),
            lambda b=bad: store.spend_cap_state(b),
        ):
            with pytest.raises(KeyError):
                fn()
        # ValueError-surface
        with pytest.raises(ValueError):
            store.reserve_attempt(bad, "att-854z", "0.10")
        with pytest.raises(ValueError):
            store.spend_state(bad)
    # None claim_token on mark_command_processed stays valid.
    assert store.mark_command_processed("cmd-x", claim_token=None) is False


def test_int64_overflow_params_raise_value_error(tmp_path):
    """Regression #855 (follow-up to #266): the positive-int
    validators checked `> 0` with no upper bound, so values
    >= 2^63 bound raw OverflowError into sqlite instead of the
    documented ValueError — enqueue/record_command numbers and
    installation ids, source_comment_id, read-side PR numbers
    (latest_review_comments / previous_review_result /
    record_feedback number), and review_metrics(since=int).
    Validators now bound at signed-int64 max; `since` binds
    via float(). Int64-max values still work (controls).
    (Mutation-verified: dropping the upper bounds re-raises
    OverflowError.)"""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    big = 2**63
    top = 2**63 - 1
    # enqueue_review: number / installation_id
    for kw in ({"number": big}, {"installation_id": big}):
        with pytest.raises(ValueError):
            _enqueue(store, delivery_id=f"d-{kw}", **{k: v for k, v in kw.items()})
    ok = _enqueue(store, delivery_id="d-max", number=top, head_sha="b" * 40)
    assert ok.job_id
    # record_command: number / installation_id / source_comment_id
    base = {
        "repo": "owner/repo",
        "number": 17,
        "installation_id": 3,
        "command": "review",
    }
    for kw in (
        {"number": big},
        {"installation_id": big},
        {"source_comment_id": big},
    ):
        with pytest.raises(ValueError):
            store.record_command(**{**base, **kw})
    # Read-side PR numbers.
    with pytest.raises(ValueError):
        store.latest_review_comments("owner/repo", big)
    with pytest.raises(ValueError):
        store.previous_review_result("owner/repo", big, exclude_head_sha="a" * 40)
    with pytest.raises(ValueError):
        store.record_feedback(
            repo="owner/repo",
            number=big,
            comment_id=1,
            sentiment="positive",
            reaction_count=1,
        )
    # Int64-max read-side number is accepted (returns empty).
    assert store.latest_review_comments("owner/repo", top) == []
    # review_metrics(since): finite ints >= 2^63 pass the finite
    # check but overflowed the int64 bind; binding via float()
    # accepts them (the float(2**63) control always worked).
    # Ints too huge for float stay ValueError (#608 path).
    assert store.review_metrics(since=big) is not None
    assert store.review_metrics(since=10**30) is not None
    assert store.review_metrics(since=float(big)) is not None
    with pytest.raises(ValueError):
        store.review_metrics(since=10**400)


def test_save_review_result_wraps_serialization_errors_as_value_error(tmp_path):
    """Regression #856: save_review_result validated only the
    top-level dict, then let json.dumps leak raw TypeError
    (mixed int/str keys on sort, Decimal/set/object values)
    and RecursionError (deep nesting). The store contract
    is ValueError for malformed input: all unserializable
    results now raise ValueError and persist nothing.
    (Mutation-verified: unwrapping the dumps re-raises
    TypeError/RecursionError.)"""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    bad_results = [
        {1: "a", "b": 2},  # mixed keys: sort TypeError
        {"v": Decimal("1.0")},  # Decimal: not serializable
        {"v": {1, 2}},  # set: not serializable
        {"v": object()},  # object: not serializable
    ]
    for i, bad in enumerate(bad_results):
        with pytest.raises(ValueError):
            store.save_review_result(job.job_id, f"marker-856-{i}", bad)

    # Deep nesting: a 2000-deep structure must surface RecursionError
    # as ValueError. The depth is calibrated against the LIVE
    # recursion limit via a local round-trip (depth at which a bare
    # json.dumps of the same structure raises RecursionError), so the
    # leg is deterministic in any environment: capped-limit tricks do
    # not work because the CPython 3.12 C encoder ignores
    # sys.setrecursionlimit (probed: depth-150 under limit=120 encodes
    # fine), and a fixed extreme depth did not raise in CI either.
    def _raises_recursion(depth):
        probe = {}
        cursor = probe
        for _ in range(depth):
            cursor["n"] = {}
            cursor = cursor["n"]
        try:
            json.dumps({"v": probe}, sort_keys=True, allow_nan=False)
        except RecursionError:
            return True
        return False

    deep_depth = 50
    while not _raises_recursion(deep_depth):
        deep_depth *= 2
    probe = {}
    cursor = probe
    for _ in range(deep_depth):
        cursor["n"] = {}
        cursor = cursor["n"]
    with pytest.raises(ValueError):
        store.save_review_result(job.job_id, "marker-856-deep", {"v": probe})
    # Circular references already raised ValueError (control).
    circular = {}
    circular["self"] = circular
    with pytest.raises(ValueError):
        store.save_review_result(job.job_id, "marker-856-circ", circular)
    # Nothing was persisted by any rejected call.
    with pytest.raises(KeyError):
        store.get_review_result(job.job_id)
    # Control: a well-formed result still saves.
    assert store.save_review_result(job.job_id, "marker-856-ok", {"ok": True})


def test_store_json_helpers_huge_int_uses_documented_message(tmp_path):
    """Regression #1475: a >int-max-str-digits int (value or key)
    raised CPython's raw 4300-digit ValueError from _dumps_json /
    _normalize_detail_keys instead of the documented
    ValueError("value is not JSON serializable") both helpers
    promise (#856). The huge int is built from the live digit
    limit so the test is robust if that limit ever changes.
    The digit-limit ValueError is chained (from exc), so the
    exposed message is the documented one; tuple-key and
    non-finite-float rejection behaviour is unchanged."""
    huge = 10 ** (sys.get_int_max_str_digits() + 1)
    documented = "value is not JSON serializable"
    with pytest.raises(ValueError, match=documented):
        _store_module._dumps_json({"x": huge})
    with pytest.raises(ValueError, match=documented):
        _store_module._dumps_json({huge: "v"})
    with pytest.raises(ValueError, match=documented):
        _store_module._normalize_detail_keys({huge: "v"})
    with pytest.raises(ValueError, match=documented):
        _store_module._normalize_detail_keys({"m": {huge: "v"}})
    # Controls: tuple keys previously rejected with the documented
    # message stay rejected; a big-but-representable int still dumps.
    with pytest.raises(ValueError, match=documented):
        _store_module._dumps_json({(1, 2): 3})
    assert _store_module._dumps_json({"x": 10**100}) == ('{"x":1' + "0" * 100 + "}")
    # Store-level: a settle carrying a huge-int detail surfaces
    # the documented message and leaves the reservation intact.
    store = DeliveryStore(tmp_path / "huge.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    assert store.reserve_attempt(job.job_id, "attempt-1475", "0.40") is True
    with pytest.raises(ValueError, match=documented):
        store.settle_attempt(job.job_id, "attempt-1475", "0.20", details={"n": huge})
    assert store.spend_attempts(job.job_id)[0]["state"] == "reserved"


def test_settle_attempt_int_key_details_replay_idempotently(tmp_path):
    """Regression #856 (settle replay trap): settling with
    int-keyed details {7: "seven"} succeeded once (JSON coerces
    keys to "7"), but the idempotent replay merged the raw int
    key against the stored str key and crashed on sort.
    Detail keys are normalized to their stored (str) form
    before merging, so the replay returns False; unserializable
    detail values raise ValueError, not TypeError.
    (Mutation-verified: skipping normalization crashes the
    replay; unwrapping dumps leaks TypeError.)"""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    assert store.reserve_attempt(job.job_id, "attempt-856", "0.40") is True
    assert (
        store.settle_attempt(job.job_id, "attempt-856", "0.20", details={7: "seven"})
        is True
    )
    assert (
        store.settle_attempt(job.job_id, "attempt-856", "0.20", details={7: "seven"})
        is False
    )
    assert store.spend_attempts(job.job_id)[0]["details"] == {"7": "seven"}
    # Unserializable details values are ValueError on settle.
    assert store.reserve_attempt(job.job_id, "attempt-856b", "0.10") is True
    with pytest.raises(ValueError):
        store.settle_attempt(
            job.job_id, "attempt-856b", "0.10", details={"v": Decimal("1")}
        )
    # The failed settle left the reservation intact and settleable;
    # mixed int/str keys normalize to their stored str form (#856).
    assert (
        store.settle_attempt(
            job.job_id, "attempt-856b", "0.10", details={1: "a", "b": 2}
        )
        is True
    )
    assert (
        store.settle_attempt(
            job.job_id, "attempt-856b", "0.10", details={1: "a", "b": 2}
        )
        is False
    )


def test_settle_attempt_nested_int_key_details_normalize_recursively(tmp_path):
    """Regression #856 (review follow-up): _normalize_detail_keys
    only coerced top-level keys, so a nested {7: "seven"} value
    crashed the FIRST settle with TypeError on the mixed-key sort
    inside _dumps_json (surfaced as ValueError), and replays could
    never match the stored str-keyed rows. Nested dicts (also
    inside lists/tuples) normalize to the stored form, so the
    first settle persists and the identical replay returns False;
    a circular detail value still raises the documented
    ValueError from _dumps_json instead of recursing forever.
    (Mutation-verified: the pre-fix shallow walk fails the first
    settle leg with ValueError.)"""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    nested = {"meta": {7: "seven", "b": [{"n": {3: "three"}}]}, "top": 1}
    assert store.reserve_attempt(job.job_id, "attempt-856n", "0.40") is True
    assert (
        store.settle_attempt(job.job_id, "attempt-856n", "0.20", details=nested) is True
    )
    assert store.spend_attempts(job.job_id)[0]["details"] == {
        "meta": {"7": "seven", "b": [{"n": {"3": "three"}}]},
        "top": 1,
    }
    assert (
        store.settle_attempt(job.job_id, "attempt-856n", "0.20", details=nested)
        is False
    )
    # record_attempt_response merges nested details too (same walk).
    assert store.reserve_attempt(job.job_id, "attempt-856r", "0.10") is True
    response = {"generation_id": "gen-856", "meta": {7: "seven"}}
    assert store.record_attempt_response(job.job_id, "attempt-856r", response) is True
    assert store.record_attempt_response(job.job_id, "attempt-856r", response) is False
    # Tuple values persist as JSON arrays and reload as lists, so an
    # identical tuple-valued replay must compare equal and return
    # False instead of SpendSettlementConflict (#856 review).
    # Fresh store: attempt-856r above is still reserved (record does
    # not settle), which would block a new reserve on the same job.
    tuple_store = DeliveryStore(tmp_path / "tuple.sqlite3")
    tuple_job = _enqueue(tuple_store)
    tuple_store.set_review_budget(tuple_job.job_id, "0.50")
    assert tuple_store.reserve_attempt(tuple_job.job_id, "attempt-856t", "0.10") is True
    tuple_response = {"generation_id": "gen-856t", "v": (1, 2)}
    assert (
        tuple_store.record_attempt_response(
            tuple_job.job_id, "attempt-856t", tuple_response
        )
        is True
    )
    assert (
        tuple_store.record_attempt_response(
            tuple_job.job_id, "attempt-856t", tuple_response
        )
        is False
    )
    # Circular nested details: documented ValueError, not a hang.
    circular: dict = {}
    circular["self"] = circular
    case = DeliveryStore(tmp_path / "other.sqlite3")
    job2 = _enqueue(case)
    case.set_review_budget(job2.job_id, "0.50")
    assert case.reserve_attempt(job2.job_id, "attempt-856c", "0.10") is True
    with pytest.raises(ValueError):
        case.settle_attempt(
            job2.job_id, "attempt-856c", "0.10", details={"v": circular}
        )
    # Key restriction (#856 review): only JSON's own key forms
    # (str/int/float/bool/None) coerce to their stored forms;
    # illegal key types (tuple/Decimal/frozenset) take the
    # documented ValueError and leave the reservation intact,
    # instead of stringifying to garbage like "(1, 2)".
    restricted = DeliveryStore(tmp_path / "restricted.sqlite3")
    job3 = _enqueue(restricted)
    restricted.set_review_budget(job3.job_id, "99.00")
    legal = [
        ({"m": {None: "x"}}, {"m": {"null": "x"}}),
        ({"m": {True: "x", False: "y"}}, {"m": {"false": "y", "true": "x"}}),
        ({"m": {1.5: "x", "b": 2}}, {"m": {"1.5": "x", "b": 2}}),
    ]
    for index, (details, stored_details) in enumerate(legal):
        attempt = f"attempt-856-legal-{index}"
        # Settle each legal shape so no reserved row blocks the next
        # reserve; the replay-False leg runs inside settle_attempt's
        # own row. (Leaving one reserved would wedge later reserves
        # with UnresolvedSpendAttempt, per reserve_attempt's guard.)
        assert restricted.reserve_attempt(job3.job_id, attempt, "0.40") is True
        assert (
            restricted.settle_attempt(job3.job_id, attempt, "0.01", details=details)
            is True
        )
        assert (
            restricted.settle_attempt(job3.job_id, attempt, "0.01", details=details)
            is False
        )
        rows = [
            a
            for a in restricted.spend_attempts(job3.job_id)
            if a["attempt_id"] == attempt
        ][0]
        assert rows["details"] == stored_details
    illegal = [
        {"m": {(1, 2): "x"}},
        {"m": {Decimal("1.5"): "x"}},
        {"m": {frozenset({1}): "x"}},
        {"a": [{"b": {(9,): "z"}}]},
        {(1, 2): "x"},
        # Non-finite float keys (#856 review): json_key dumps with
        # allow_nan=False like _dumps_json, so NaN/Inf keys raise
        # ValueError instead of being stored as "NaN"/"Infinity".
        {"m": {float("nan"): "x"}},
        {"m": {float("inf"): "x"}},
        {float("-inf"): "x"},
    ]
    for index, details in enumerate(illegal):
        attempt = f"attempt-856-illegal-{index}"
        # Fresh store per illegal shape: the failed settle leaves
        # the row reserved, which would block later reserves on
        # the same job (UnresolvedSpendAttempt guard).
        illegal_store = DeliveryStore(tmp_path / f"illegal{index}.sqlite3")
        illegal_job = _enqueue(illegal_store)
        illegal_store.set_review_budget(illegal_job.job_id, "0.50")
        assert (
            illegal_store.reserve_attempt(illegal_job.job_id, attempt, "0.10") is True
        )
        with pytest.raises(ValueError):
            illegal_store.settle_attempt(
                illegal_job.job_id, attempt, "0.01", details=details
            )
        row = illegal_store.spend_attempts(illegal_job.job_id)[0]
        assert row["state"] == "reserved"
    # Deep nesting (#856 review): the normalize walk's own stack
    # must fail as the documented ValueError, not a raw
    # RecursionError, and leave the reservation intact. Run in a
    # subprocess with a controlled stack: a fixed in-process
    # recursion limit is host-dependent (baseline depth varies by
    # runner/coverage, and RecursionError could fire in
    # settle_attempt before the walk, unmapped). Depth-400 under
    # limit=200 overflows the walk deterministically in a fresh
    # interpreter; the child prints exactly one token.
    import subprocess
    import sys as _sys
    import textwrap

    deep: dict = {}
    cursor = deep
    for _ in range(400):
        nxt: dict = {}
        cursor["n"] = nxt
        cursor = nxt
    cursor[7] = "x"
    deep_store = DeliveryStore(tmp_path / "deep.sqlite3")
    deep_job = _enqueue(deep_store)
    deep_store.set_review_budget(deep_job.job_id, "0.50")
    assert (
        deep_store.reserve_attempt(deep_job.job_id, "attempt-856-deep", "0.10") is True
    )
    _REPO_ROOT = (
        __import__("pathlib").Path(_store_module.__file__).resolve().parent.parent
    )
    child_code = textwrap.dedent(
        """
        import sys
        sys.path.insert(0, {root!r})
        from delivery.store import _normalize_detail_keys
        sys.setrecursionlimit(200)
        deep = cur = {{}}
        for _ in range(400):
            nxt = {{}}; cur["n"] = nxt; cur = nxt
        cur[7] = "x"
        try:
            _normalize_detail_keys(deep)
            print("NO-RAISE")
        except ValueError:
            print("ValueError")
        except RecursionError:
            print("RecursionError")
        """
    ).format(root=str(_REPO_ROOT))
    completed = subprocess.run(
        [_sys.executable, "-c", child_code],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(_REPO_ROOT),
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ""},
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ValueError"
    # End-to-end surface: the same depth-400 details driven through
    # the store. On a host whose stack survives 400 walk frames the
    # settle legitimately succeeds (replay False); on a shallower
    # stack it raises the mapped ValueError with the row reserved.
    # Either way no raw RecursionError escapes settle_attempt —
    # that contract is what the subprocess leg above pins.
    try:
        settled = deep_store.settle_attempt(
            deep_job.job_id, "attempt-856-deep", "0.01", details=deep
        )
    except ValueError:
        assert deep_store.spend_attempts(deep_job.job_id)[0]["state"] == "reserved"
    else:
        assert settled is True
        assert (
            deep_store.settle_attempt(
                deep_job.job_id, "attempt-856-deep", "0.01", details=deep
            )
            is False
        )


def test_unhashable_enum_params_and_decimal_lease_take_value_error(tmp_path):
    """#853: `x not in {...}` hashes x, so unhashable enum values raised
    raw TypeError instead of the established ValueError at
    save_review_result(state) and record_command(source_kind); and
    renew_lease(lease_seconds=Decimal) crashed on
    `current + lease_seconds` like claim_next did pre-#267. All three
    must take the ValueError surface; hashable controls already did.
    (Mutation-verified per leg.)"""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store, number=853, head_sha="c" * 40, delivery_id="delivery-853")
    for bad_state in ([], {}, {"ready"}):
        with pytest.raises(ValueError):
            store.save_review_result(
                job.job_id, f"marker-853-{len(str(bad_state))}", {}, state=bad_state
            )
    with pytest.raises(ValueError):
        store.save_review_result(job.job_id, "marker-853-int", {}, state=123)
    base = dict(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="review",
    )
    with pytest.raises(ValueError):
        store.record_command(**base, source_kind=["issue_comment"])
    with pytest.raises(ValueError):
        store.record_command(**base, source_kind={"a": 1})
    with pytest.raises(ValueError):
        store.record_command(**base, source_kind=123)
    with pytest.raises(ValueError):
        store.renew_lease(job.job_id, "tok", now=100.0, lease_seconds=Decimal("10"))
    with pytest.raises(ValueError):
        store.renew_lease(job.job_id, "tok", now=100.0, lease_seconds="10")
    # Valid control: a real int/float lease still renews (False: the job
    # was never claimed, so no live lease row matches).
    assert store.renew_lease(job.job_id, "tok", now=100.0, lease_seconds=60.0) is False


def test_normalize_detail_keys_shared_tuple_dag_is_linear():
    """#1249: tuple arm had no memo, so shared tuples expanded 2**depth
    under BEGIN IMMEDIATE; cyclic list->tuple->list must stay a cycle."""
    import time
    from delivery.store import _normalize_detail_keys

    shared = (1, 2)
    nested = shared
    for _ in range(22):
        nested = (nested, nested)
    start = time.monotonic()
    out = _normalize_detail_keys({"x": nested})
    assert time.monotonic() - start < 1.0
    # Shared structure is one object, not rebuilt copies.
    assert out["x"][0] is out["x"][1]
    cyc = []
    tup = (cyc,)
    cyc.append(tup)
    out2 = _normalize_detail_keys({"x": tup})
    assert out2["x"][0][0] is out2["x"]


@pytest.mark.parametrize("poison", ["Infinity", "-Infinity", "NaN"])
def test_non_finite_money_text_never_poisons_spend_sums_or_gates(tmp_path, poison):
    """Regression #1713: Decimal() parses Infinity/NaN/-Infinity
    cleanly, so bare-Decimal sums over stored spend text poisoned:
    a -Infinity settled charge made reserve_attempt's budget gate
    pass forever (used+amount > limit was False), Infinity/NaN
    charged text landed verbatim in spend_state, and NaN raised a
    raw InvalidOperation. Every spend sum/comparison must refuse
    non-finite stored text with SpendError instead."""
    from delivery.store import SpendError

    def _poisoned_store(field, value):
        store = DeliveryStore(tmp_path / "delivery.sqlite3")
        job = _enqueue(store)
        store.set_review_budget(job.job_id, "0.50")
        store.reserve_attempt(job.job_id, "attempt-1", "0.40")
        store.settle_attempt(job.job_id, "attempt-1", "0.20", details={})
        conn = sqlite3.connect(store.path)
        conn.execute(
            f"UPDATE spend_attempts SET {field} = ? WHERE job_id = ?",
            (value, job.job_id),
        )
        conn.commit()
        conn.close()
        return store, job

    # settled actual_usd poisoned: spend_state and the reserve gate refuse.
    store, job = _poisoned_store("actual_usd", poison)
    with pytest.raises(SpendError):
        store.spend_state(job.job_id)
    with pytest.raises(SpendError):
        store.reserve_attempt(job.job_id, "attempt-2", "0.10")

    # Finite control on a clean store still reserves and reports.
    clean = DeliveryStore(tmp_path / "clean.sqlite3")
    cjob = _enqueue(clean)
    clean.set_review_budget(cjob.job_id, "0.50")
    clean.reserve_attempt(cjob.job_id, "attempt-1", "0.40")
    clean.settle_attempt(cjob.job_id, "attempt-1", "0.20", details={})
    assert clean.spend_state(cjob.job_id)["charged_usd"] == "0.20"
    assert clean.reserve_attempt(cjob.job_id, "attempt-2", "0.10") is True


@pytest.mark.parametrize("poison", ["Infinity", "NaN", "-Infinity"])
def test_non_finite_stored_limits_refuse_cleanly_not_as_conflicts(tmp_path, poison):
    """#1726: _finite_money_text (#1713) guarded the spend sums but
    missed every LIMIT read. A corrupt non-finite stored limit
    (a) masqueraded as an immutability conflict on
    register_spend_cap/set_review_budget replay (Infinity/NaN != any
    limit is True), wedging reclaim, and (b) via spend_state handed
    the worker 'Infinity' verbatim as an unbounded per-RPC budget.
    Every limit read now routes through _finite_money_text and
    refuses with SpendError (a ValueError) instead."""
    from delivery.store import SpendError

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.register_spend_cap("cap1", "5")
    store.set_review_budget(job.job_id, "5")

    def _poison(table, key_column, key):
        conn = sqlite3.connect(store.path)
        conn.execute(
            f"UPDATE {table} SET limit_usd = ? WHERE {key_column} = ?",
            (poison, key),
        )
        conn.commit()
        conn.close()

    _poison("spend_caps", "cap_id", "cap1")
    with pytest.raises(SpendError) as cap_exc:
        store.register_spend_cap("cap1", "5")
    assert not isinstance(cap_exc.value, SpendSettlementConflict)
    with pytest.raises(SpendError):
        store.spend_cap_state("cap1")

    _poison("review_budgets", "job_id", job.job_id)
    with pytest.raises(SpendError) as budget_exc:
        store.set_review_budget(job.job_id, "5")
    assert not isinstance(budget_exc.value, SpendSettlementConflict)
    with pytest.raises(SpendError):
        store.spend_state(job.job_id)

    # Finite control: an intact stored limit still replays and reads.
    clean = DeliveryStore(tmp_path / "clean.sqlite3")
    cjob = _enqueue(clean)
    clean.register_spend_cap("cap1", "5")
    assert clean.register_spend_cap("cap1", "5") is False
    clean.set_review_budget(cjob.job_id, "5")
    assert clean.set_review_budget(cjob.job_id, "5") is False
    assert clean.spend_state(cjob.job_id)["limit_usd"] == "5"
    assert clean.spend_cap_state("cap1")["limit_usd"] == "5"


@pytest.mark.parametrize("poison", ["1e999", "1e308", "9e308"])
def test_absurd_stored_limit_magnitude_refuses_cleanly(tmp_path, poison):
    """#1740: '1e999' is finite, so #1726's finiteness guard let a
    corrupt stored limit reclaim as an effectively infinite budget
    (worker _validate_budget rejects >=1e308 for env budgets, #977).
    The stored-read guard now bounds magnitude too: SpendError (a
    ValueError) on every limit read, sums included."""
    from delivery.store import SpendError

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.register_spend_cap("cap1", "5")
    store.set_review_budget(job.job_id, "5")
    store.reserve_attempt(job.job_id, "attempt-1", "0.40")
    store.settle_attempt(job.job_id, "attempt-1", "0.20", details={})

    def _poison(sql, params):
        conn = sqlite3.connect(store.path)
        conn.execute(sql, params)
        conn.commit()
        conn.close()

    _poison("UPDATE spend_caps SET limit_usd = ? WHERE cap_id = ?", (poison, "cap1"))
    with pytest.raises(SpendError):
        store.spend_cap_state("cap1")
    with pytest.raises(SpendError):
        store.register_spend_cap("cap1", "5")

    _poison(
        "UPDATE review_budgets SET limit_usd = ? WHERE job_id = ?", (poison, job.job_id)
    )
    with pytest.raises(SpendError):
        store.spend_state(job.job_id)
    with pytest.raises(SpendError):
        store.set_review_budget(job.job_id, "5")

    _poison(
        "UPDATE spend_attempts SET actual_usd = ? WHERE job_id = ?",
        (poison, job.job_id),
    )
    with pytest.raises(SpendError):
        store.spend_state(job.job_id)

    # Finite control below the bound still reads byte-identically.
    clean = DeliveryStore(tmp_path / "clean.sqlite3")
    cjob = _enqueue(clean)
    clean.register_spend_cap("cap1", "5")
    clean.set_review_budget(cjob.job_id, "5")
    assert clean.spend_state(cjob.job_id)["limit_usd"] == "5"
    assert clean.spend_cap_state("cap1")["limit_usd"] == "5"


def _seed_posted_numbers(store, entries):
    """Load synthetic review history without exercising the delivery path."""
    with sqlite3.connect(store.path) as conn:
        conn.executemany(
            "INSERT INTO review_jobs "
            "(job_id, repo, number, head_sha, installation_id, prompt_version, pass_mode, "
            "state, created_at, updated_at) VALUES (?, ?, ?, ?, 1, 'v1', 'single', 'complete', ?, ?)",
            (
                (str(i), repo, number, f"{i:040x}", at, at)
                for i, (repo, number, at, _) in enumerate(entries)
            ),
        )
        conn.executemany(
            "INSERT INTO review_results "
            "(job_id, marker, result_json, state, created_at, updated_at) "
            "VALUES (?, ?, '{}', ?, ?, ?)",
            (
                (str(i), str(i), state, at, at)
                for i, (_, _, at, state) in enumerate(entries)
            ),
        )


def test_recent_posted_numbers_stops_before_old_history(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_posted_numbers(
        store,
        [("owner/repo", i + 1, i, "posted") for i in range(8_000)]
        + [
            ("owner/repo", 8_000, 8_000, "posted"),
            ("owner/repo", 1, 8_001, "dry_run"),
            ("owner/else", 1, 8_002, "posted"),
        ],
    )
    connect = store._connect

    def limited_connect():
        conn = connect()
        # VM instructions, not wall time: scanning the history breaches this budget.
        conn.set_progress_handler(lambda: 1, 2_000)
        return conn

    monkeypatch.setattr(store, "_connect", limited_connect)
    assert store.recent_posted_numbers("owner/repo", limit=3) == [8_000, 7_999, 7_998]


def test_recent_posted_numbers_falls_back_when_other_repos_fill_window(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_posted_numbers(
        store,
        [("owner/else", i + 1, i + 100, "posted") for i in range(300)]
        + [
            ("owner/repo", 6, 10, "posted"),
            ("owner/repo", 5, 20, "posted"),
            ("owner/repo", 6, 20, "posted"),
            ("owner/repo", 1, 50, "ready"),
        ],
    )
    assert store.recent_posted_numbers("owner/repo", limit=1) == [5]
    assert store.recent_posted_numbers("owner/repo", limit=3) == [5, 6]
    assert store.recent_posted_numbers("owner/empty", limit=3) == []


def test_recent_posted_numbers_handles_ties_at_the_window_boundary(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _seed_posted_numbers(
        store,
        [("owner/repo", i, 10, "posted") for i in range(300, 0, -1)]
        + [("owner/repo", 301, 12, "posted"), ("owner/repo", 300, 5, "posted")],
    )
    assert store.recent_posted_numbers("owner/repo", limit=4) == [301, 1, 2, 3]


def test_money_write_validator_bounds_magnitude_1764(tmp_path):
    """Regression #1764: _money (write side) accepted >=1e308, writing
    rows the #1740 read guard then refuses forever — register_spend_cap
    and set_review_budget wedged, unrepairable through the API. The
    same 1e308 bound now applies on write; ordinary amounts and the
    just-below-bound control still pass."""
    from delivery.store import _money

    for huge in ("1e308", "1e999"):
        with pytest.raises(ValueError):
            _money(huge)
    assert _money("1e307")  # control: below the bound passes

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    with pytest.raises(ValueError):
        store.register_spend_cap("campaign", "1e999")
    job = store.enqueue_review(
        delivery_id="d1764",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v15",
        pass_mode="single",
    )
    with pytest.raises(ValueError):
        store.set_review_budget(job.job_id, "1e999")
    # Nothing poisoned: sane writes still work afterwards.
    assert store.register_spend_cap("campaign", "5") is True
    assert store.set_review_budget(job.job_id, "5") is True


@pytest.mark.parametrize("corrupt_created_at", ["garbage", b"blob-bytes"])
def test_resurrection_settles_orphan_with_corrupt_created_at(tmp_path, corrupt_created_at):
    """#1871: a non-numeric spend_attempts.created_at cannot prove a
    reservation fresh, so resurrection settles it at the bound
    (fail-closed) instead of raising TypeError out of enqueue_review
    and wedging the head unresurrectable (#1838 arm)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    fingerprint = "a" * 64
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint=fingerprint
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=True)
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE spend_attempts SET created_at = ? WHERE job_id = ?",
        (corrupt_created_at, first.job_id),
    )
    conn.commit()
    conn.close()
    explicit = _explicit_resurrect(store)
    assert explicit.job_id == first.job_id and explicit.created is False
    attempts = store.spend_attempts(first.job_id)
    assert len(attempts) == 1
    assert attempts[0]["state"] == "settled"
    assert attempts[0]["actual_usd"] == "0.10"
    assert attempts[0]["details"]["resurrection_superseded"] is True
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == first.job_id


def test_feedback_memory_drops_no_net_signal_before_limit(tmp_path):
    """Regression #1823: contested findings (equal 👍/👎) must not fill
    the LIMIT and crowd clear-signal findings out of the window; the
    strongest net signal ranks first."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def record(number, comment_id, sentiment, count, key):
        store.record_feedback(
            repo="owner/repo",
            number=number,
            comment_id=comment_id,
            sentiment=sentiment,
            reaction_count=count,
            finding_key=key,
            path="src/a.py",
            finding_title="Bug",
        )

    # Twelve contested findings, each with a 2/2 split: no net signal.
    for i in range(12):
        record(1, 100 + i, "positive", 2, f"noise-{i}")
        record(1, 100 + i, "negative", 2, f"noise-{i}")
    # One clear finding (3/0) and one lean-but-positive (5/4): total
    # ordering would put the lean one (9 reactions) first; net
    # ordering keeps the clear signal first.
    record(2, 500, "positive", 3, "useful")
    record(3, 600, "positive", 5, "lean")
    record(3, 600, "negative", 4, "lean")

    memory = store.feedback_memory("owner/repo")
    assert [m["finding_key"] for m in memory] == ["useful", "lean"]
    assert memory[0]["positive"] == 3 and memory[0]["negative"] == 0
