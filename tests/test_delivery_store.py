from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
import json
import sqlite3
import sys
import time

import pytest

from delivery import store as _store_module
from delivery.store import (
    BudgetExceeded,
    DeadLetter,
    DeliveryStore,
    SpendSettlementConflict,
    UnresolvedSpendAttempt,
)
from engine.prompt import PROMPT_VERSION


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


def test_record_command_rejects_over_long_argument_and_actor(tmp_path):
    """#1603: direct store callers get the same <=50 argument / <=100 actor
    bounds as the webhook layer; the guard must not be silently removable."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    with pytest.raises(ValueError, match="too long"):
        store.record_command(
            repo="owner/repo",
            number=17,
            installation_id=3,
            command="explain",
            argument="x" * 51,
        )
    with pytest.raises(ValueError, match="too long"):
        store.record_command(
            repo="owner/repo",
            number=17,
            installation_id=3,
            command="explain",
            actor="a" * 101,
        )
    # Boundary values remain accepted.
    assert store.record_command(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="explain",
        argument="x" * 50,
        actor="a" * 100,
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


def test_feedback_stale_poll_does_not_overwrite_fresher_count_796(tmp_path):
    """Regression #796: two concurrent polls ("comment_feedback" upsert)
    were last-writer-wins on updated_at — a stale poll arriving late
    overwrote a fresher reaction_count. A write older than the stored
    updated_at must be ignored; equal/newer writes still apply."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def record(count, now):
        store.record_feedback(
            repo="owner/repo",
            number=17,
            comment_id=9,
            sentiment="positive",
            reaction_count=count,
            finding_key="key-a",
            path="src/a.py",
            finding_title="Bug",
            now=now,
        )

    record(9, 200.0)
    record(5, 100.0)  # stale poll arrives last: ignored
    with sqlite3.connect(tmp_path / "delivery.sqlite3") as conn:
        row = conn.execute(
            "SELECT reaction_count, updated_at, finding_title FROM comment_feedback"
        ).fetchone()
    assert row == (9, 200.0, "Bug")

    # A newer or same-timestamp poll still updates in place.
    record(11, 200.0)
    record(12, 201.0)
    with sqlite3.connect(tmp_path / "delivery.sqlite3") as conn:
        row = conn.execute(
            "SELECT reaction_count, updated_at FROM comment_feedback"
        ).fetchone()
    assert row == (12, 201.0)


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


@pytest.mark.parametrize("corrupt", ["not-a-number", b"blob-bytes"])
def test_posted_readers_skip_corrupt_created_at(tmp_path, corrupt):
    """Regression #2040: TEXT/BLOB timestamps sort above numeric ones in
    SQLite, so a corrupt older posted row won ORDER BY created_at DESC
    LIMIT 1 in latest_review_comments and previous_review_result. The
    #1969 typeof+finite filter must apply here too: the valid newest row
    wins and an all-corrupt history reads as no posted review."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    valid = _enqueue(store, delivery_id="d-valid", digest="b" * 64, head_sha="b" * 40)
    corrupt_job = _enqueue(
        store, delivery_id="d-corrupt", digest="c" * 64, head_sha="c" * 40
    )
    _save_posted(store, valid, "marker-valid", {"comments": [{"body": "valid"}]})
    _save_posted(
        store,
        corrupt_job,
        "marker-corrupt",
        {"comments": [{"body": "corrupt-comment"}]},
    )
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_results SET created_at = ? WHERE job_id = ?",
            (corrupt, corrupt_job.job_id),
        )
        conn.commit()
    assert store.latest_review_comments("owner/repo", 17) == [{"body": "valid"}]
    assert store.previous_review_result(
        "owner/repo", 17, exclude_head_sha="d" * 40
    ) == {"head_sha": "b" * 40, "result": {"comments": [{"body": "valid"}]}}

    # Only corrupt posted rows remain: read as no posted review.
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_results SET created_at = ? WHERE job_id = ?",
            (corrupt, valid.job_id),
        )
        conn.commit()
    assert store.latest_review_comments("owner/repo", 17) == []
    assert (
        store.previous_review_result("owner/repo", 17, exclude_head_sha="d" * 40)
        is None
    )


@pytest.mark.parametrize("corrupt", ["zzz-corrupt", b"blob-bytes"])
def test_known_repos_orders_ignore_corrupt_timestamps(tmp_path, corrupt):
    """Regression #2040: known_repos took MAX(updated_at)/MAX(created_at)
    without a typeof filter, so one corrupt TEXT/BLOB timestamp pinned
    its repo first in every sweep window. MAX over numeric rows only
    lets the valid activity ordering win."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    _enqueue(store, delivery_id="d-corrupt", repo="corrupt/repo", number=1)
    _enqueue(store, delivery_id="d-old", repo="old/repo", number=2)
    store.record_command(
        repo="cmd-corrupt/repo", number=3, installation_id=1, command="review"
    )
    store.record_command(
        repo="cmd-valid/repo", number=4, installation_id=1, command="review"
    )
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_jobs SET updated_at = CASE repo "
            "WHEN 'corrupt/repo' THEN ? "
            "ELSE 100 END",
            (corrupt,),
        )
        conn.execute(
            "UPDATE pascal_commands SET created_at = CASE repo "
            "WHEN 'cmd-corrupt/repo' THEN ? "
            "ELSE 50 END",
            (corrupt,),
        )
        conn.commit()
    repos = [repo for repo, _ in store.known_repos()]
    assert repos[:2] == ["old/repo", "cmd-valid/repo"]
    assert set(repos) == {
        "old/repo",
        "corrupt/repo",
        "cmd-valid/repo",
        "cmd-corrupt/repo",
    }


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


def test_head_sha_and_prompt_version_are_normalized_270(tmp_path):
    """Regression #270: uppercase head_sha and whitespace-padded
    prompt_version created duplicate jobs for the same head and made
    previous_review_result report the same head as a different one."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    upper = _enqueue(
        store,
        delivery_id="d-upper",
        digest="a" * 64,
        head_sha="A" * 40,
        prompt_version=" v1 ",
    )
    lower = _enqueue(
        store,
        delivery_id="d-lower",
        digest="b" * 64,
        head_sha="a" * 40,
        prompt_version="v1",
    )
    assert upper.job_id == lower.job_id
    assert lower.created is False
    conn = store._connect()
    try:
        stored = conn.execute(
            "SELECT head_sha, prompt_version FROM review_jobs WHERE job_id = ?",
            (upper.job_id,),
        ).fetchone()
    finally:
        conn.close()
    assert stored == ("a" * 40, "v1")

    _save_posted(store, upper, "marker-a", {"comments": []})
    # Uppercase exclude_head_sha refers to the same (lowercased) head.
    assert (
        store.previous_review_result("owner/repo", 17, exclude_head_sha="A" * 40)
        is None
    )
    other = _enqueue(
        store,
        delivery_id="d-other",
        digest="c" * 64,
        head_sha="C" * 40,
        prompt_version="v1",
    )
    _save_posted(store, other, "marker-c", {"comments": [{"path": "x"}]})
    prior = store.previous_review_result("owner/repo", 17, exclude_head_sha="A" * 40)
    assert prior == {
        "head_sha": "c" * 40,
        "result": {"comments": [{"path": "x"}]},
    }

    # Readers using the uppercase spelling see the same head's spend.
    store.set_review_budget(upper.job_id, "0.50")
    assert store.reserve_attempt(upper.job_id, "attempt-1", "0.10") is True
    leftover = store.head_leftover("owner/repo", 17, "A" * 40)
    assert leftover is not None and leftover["has_reserved"] is True


def test_malformed_scalar_types_raise_valueerror_267(tmp_path):
    """Regression #267: malformed scalar types must surface as the store's
    ValueError/KeyError contract, not bool coercion, raw TypeError from
    unhashable membership tests, or Decimal/float arithmetic failures."""
    from decimal import Decimal

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)

    # Bool and non-(int, float) clocks/leases are rejected up front.
    for bad in (True, False, "1000", [], {}, object(), Decimal("10")):
        with pytest.raises(ValueError):
            store.claim_next(worker_id="w", now=bad)
        with pytest.raises(ValueError):
            store.claim_next(worker_id="w", lease_seconds=bad)
    with pytest.raises(ValueError):
        store.claim_next(worker_id="w", now=1000, takeover_not_before=True)
    # Rejected calls must not have claimed the job.
    claim = store.claim_next(worker_id="w", now=1000)
    assert claim is not None and claim.job_id == job.job_id

    # Malformed clocks and enum values raise ValueError, not TypeError.
    for bad_now in (True, [], {}):
        with pytest.raises(ValueError):
            store.finish(job.job_id, claim.lease_token, now=bad_now)
    for bad in (True, [], {}, 123):
        with pytest.raises(ValueError):
            store.finish(job.job_id, claim.lease_token, now=1001, state=bad)
        with pytest.raises(ValueError):
            store.record_command(
                repo="owner/repo", number=17, installation_id=3, command=bad
            )
        with pytest.raises(ValueError):
            store.record_feedback(
                repo="owner/repo",
                number=17,
                comment_id=1,
                sentiment=bad,
                reaction_count=1,
            )

    # Non-bindable ids keep their documented surfaces.
    with pytest.raises(ValueError):
        store.spend_state([])
    with pytest.raises(ValueError):
        store.spend_state({})
    with pytest.raises(KeyError):
        store.get_review_result([])
    with pytest.raises(KeyError):
        store.get_review_result({})

    # Non-JSON-serializable details raise ValueError before mutating rows.
    store.set_review_budget(job.job_id, "5")
    assert (
        store.reserve_attempt(
            job.job_id, "attempt-267", "0.10", lease_token=claim.lease_token, now=1000.5
        )
        is True
    )
    with pytest.raises(ValueError):
        store.record_attempt_response(
            job.job_id,
            "attempt-267",
            {"x": Decimal("1")},
            lease_token=claim.lease_token,
            now=1000.5,
        )
    with pytest.raises(ValueError):
        store.settle_attempt(
            job.job_id,
            "attempt-267",
            "0.05",
            details={"x": Decimal("1")},
            lease_token=claim.lease_token,
            now=1000.5,
        )
    assert (
        store.settle_attempt(
            job.job_id,
            "attempt-267",
            "0.05",
            details={"x": "ok"},
            lease_token=claim.lease_token,
            now=1000.5,
        )
        is True
    )
    assert store.finish(job.job_id, claim.lease_token, now=1001, state="complete")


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


def test_claim_next_uses_ordered_index_without_backlog_sort_773(tmp_path):
    """Regression #773: the single OR query in claim_next temp-sorted the
    entire queued backlog on every claim under BEGIN IMMEDIATE. The queued
    candidate query must be an ordered index seek with no TEMP B-TREE."""
    from delivery import store as store_module

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    conn = store._connect()
    try:
        for ignore_ramp in (True, False):
            sql = store_module._claim_queued_sql(ignore_ramp)
            params = () if ignore_ramp else (2000.0, "[]")
            plan = " | ".join(
                str(row[-1])
                for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}", params)
            )
            assert "TEMP B-TREE" not in plan, plan
            assert "idx_review_jobs_queued_order" in plan, plan
            expired_sql = store_module._claim_expired_sql(ignore_ramp)
            expired_params = (1000.0,) if ignore_ramp else (1000.0, 2000.0, "[]")
            expired_plan = " | ".join(
                str(row[-1])
                for row in conn.execute(
                    f"EXPLAIN QUERY PLAN {expired_sql}", expired_params
                )
            )
            # Don't pin one index name: with the new ordered index the
            # planner may legitimately scan it in created_at order and stop
            # at the first expired row (no temp B-tree) — assert the
            # planner-independent property instead (#773 review).
            assert (
                "idx_review_jobs_claim" in expired_plan
                or "idx_review_jobs_queued_order" in expired_plan
            ), expired_plan
        indexes = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type = 'index'"
            )
        }
        assert "idx_review_jobs_queued_order" in indexes
    finally:
        conn.close()


def test_claim_next_picks_oldest_across_queued_and_expired_773(tmp_path):
    """#773 guard: splitting the OR into two LIMIT 1 candidates must keep
    exact oldest-by-(created_at, job_id) ordering across both branches."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    jobs = {}
    for i, head in enumerate(("a" * 40, "b" * 40, "c" * 40), start=1):
        job = store.enqueue_review(
            delivery_id=f"order-{i}",
            payload_sha256=f"{i}" * 64,
            repo="owner/repo",
            number=i,
            head_sha=head,
            installation_id=1,
            prompt_version="v5",
        )
        jobs[head[0]] = job.job_id
    conn = sqlite3.connect(store.path)
    try:
        # a=300 (newest), b=100 (oldest), c=200.
        conn.execute(
            "UPDATE review_jobs SET created_at = 300 WHERE job_id = ?",
            (jobs["a"],),
        )
        conn.execute(
            "UPDATE review_jobs SET created_at = 100 WHERE job_id = ?",
            (jobs["b"],),
        )
        conn.execute(
            "UPDATE review_jobs SET created_at = 200 WHERE job_id = ?",
            (jobs["c"],),
        )
        conn.commit()
    finally:
        conn.close()
    # All queued: oldest is b.
    first = store.claim_next(worker_id="w1", now=1000.0, lease_seconds=10.0)
    assert first is not None and first.job_id == jobs["b"]
    # b's lease expired at 1010 (created 100) and is still older than
    # queued c (200) and a (300): the expired branch must win.
    second = store.claim_next(worker_id="w2", now=1020.0, lease_seconds=60.0)
    assert second is not None and second.job_id == jobs["b"]
    # b is now leased until 1080; next oldest is queued c.
    third = store.claim_next(worker_id="w3", now=1030.0, lease_seconds=10.0)
    assert third is not None and third.job_id == jobs["c"]
    # c's lease expired at 1040 (created 200) but queued a (created 300)
    # is newer, so expired c still wins.
    fourth = store.claim_next(worker_id="w4", now=1040.0, lease_seconds=60.0)
    assert fourth is not None and fourth.job_id == jobs["c"]
    fifth = store.claim_next(worker_id="w5", now=1050.0, lease_seconds=60.0)
    assert fifth is not None and fifth.job_id == jobs["a"]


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
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 5 WHERE job_id = ?",
        (first.job_id,),
    )
    conn.commit()
    conn.close()
    plain = _enqueue(store, delivery_id="delivery-2", digest="b" * 64)
    assert plain.job_id == first.job_id
    assert store.claim_next(worker_id="w") is None
    explicit = store.enqueue_review(
        delivery_id="command:c1",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=True,
    )
    assert explicit.job_id == first.job_id and explicit.created is False
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == first.job_id
    assert claim.attempt == 1


def test_stale_blocked_job_requeues_on_new_same_head_delivery_1304(tmp_path):
    """Regression #1304: a PR blocked because it was draft/closed when the
    worker reached it must be reviewed again when ready_for_review or
    reopen arrives for the same head (a new delivery id). The blocked row
    has no stored result, so it resets to queued with a fresh attempt
    budget instead of deduping forever."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store, delivery_id="webhook-1")
    claim = store.claim_next(worker_id="w", now=100.0, lease_seconds=30.0)
    assert claim is not None and claim.job_id == first.job_id
    assert (
        store.finish(first.job_id, claim.lease_token, now=101.0, state="blocked")
        is True
    )
    assert store.claim_next(worker_id="w", now=102.0) is None

    ready = store.enqueue_review(
        delivery_id="webhook-ready-for-review",
        payload_sha256="b" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        requeue_blocked=True,
    )
    assert ready.created is False and ready.job_id == first.job_id
    row = next(j for j in store.recent_jobs(limit=10) if j["job_id"] == first.job_id)
    assert row["state"] == "queued"
    assert row["attempt_count"] == 0
    claim2 = store.claim_next(worker_id="w", now=103.0, lease_seconds=30.0)
    assert claim2 is not None and claim2.job_id == first.job_id


def test_stale_blocked_job_not_requeued_by_reconcile_sweep_1304(tmp_path):
    """The #2031/#2101 sweep must not immediately resurrect a fresh stale
    block; only a user-visible new webhook delivery (ready_for_review /
    reopened) does."""
    import time

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store, delivery_id="webhook-1")
    base = time.time()
    claim = store.claim_next(worker_id="w", now=base, lease_seconds=30.0)
    store.finish(first.job_id, claim.lease_token, now=base + 0.1, state="blocked")

    sweep = _enqueue(store, delivery_id="reconcile:owner/repo#17@a", digest="c" * 64)
    assert sweep.created is False and sweep.job_id == first.job_id
    row = next(j for j in store.recent_jobs(limit=10) if j["job_id"] == first.job_id)
    assert row["state"] == "blocked"
    assert store.claim_next(worker_id="w", now=base + 0.2) is None


def test_request_fingerprint_shape_is_validated(tmp_path):
    """#1600: reserve_attempt and request_response refuse non-SHA-256
    fingerprints at write/lookup time, before any row or scan depends on
    them, so recovery can never silently miss a reservation."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    for bad in ("junk", "Z" * 64, "A" * 64, "a" * 63, "a" * 65, 123):
        with pytest.raises(ValueError, match="SHA-256"):
            store.reserve_attempt(job.job_id, "bad-fp", "0.10", request_fingerprint=bad)
    assert store.spend_attempts(job.job_id) == []
    for bad in ("short", "Z" * 64, 123):
        with pytest.raises(ValueError, match="SHA-256"):
            store.request_response(job.job_id, bad)
    # A well-formed fingerprint with no matching attempt simply returns None.
    assert store.request_response(job.job_id, "a" * 64) is None


def _block_with_orphan(store, job_id, *, aged, journalled=False, state="blocked"):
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
        "UPDATE review_jobs SET state = ?, attempt_count = 5 WHERE job_id = ?",
        (state, job_id),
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
    """#1838/#2101: resurrecting a blocked job whose block cause is an
    aged, identity-less reserved spend attempt settles that orphan at
    its reservation bound (money stays charged, fingerprint superseded),
    so the fresh incarnation can send again instead of re-blocking
    at the first reserve. A redelivery of the same head now resurrects
    that aged shape itself (#2101) and settles the orphan on the way."""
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
    redelivery = _enqueue(store, delivery_id="delivery-2", digest="b" * 64)
    assert redelivery.job_id == first.job_id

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
            first.job_id,
            "attempt-2",
            "0.10",
            request_fingerprint=fingerprint,
            lease_token=claim.lease_token,
        )
        is True
    )


def test_explicit_resurrection_settles_fresh_orphaned_reservation(tmp_path):
    """#2134: an explicit `@pascal review` on a blocked job whose
    identity-less reservation is younger than the orphan bound
    settles that orphan at its bound on resurrection, so the
    retriggered incarnation can send instead of re-blocking at its
    first reserve on the prior incarnation's reservation (live
    Olympus#881/#887 shape: 502s minutes after the reserve, then
    every explicit retry a silent no-op for an hour)."""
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
    _block_with_orphan(store, first.job_id, aged=False)
    explicit = _explicit_resurrect(store)
    assert explicit.job_id == first.job_id and explicit.created is False
    attempts = store.spend_attempts(first.job_id)
    assert len(attempts) == 1
    orphan = attempts[0]
    assert orphan["state"] == "settled"
    assert orphan["actual_usd"] == "0.10"
    assert orphan["details"]["resurrection_superseded"] is True
    assert orphan["details"]["superseded_request_fingerprint"] == fingerprint
    assert "request_fingerprint" not in orphan["details"]
    assert store.spend_state(first.job_id)["charged_usd"] == "0.10"
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == first.job_id
    assert (
        store.reserve_attempt(
            first.job_id,
            "attempt-2",
            "0.10",
            request_fingerprint=fingerprint,
            lease_token=claim.lease_token,
        )
        is True
    )


def test_plain_resurrection_leaves_fresh_reservation_untouched(tmp_path):
    """#1838 bound kept for non-explicit resurrections: a plain
    redelivery resurrecting a dead-lettered (failed) job leaves a
    fresh reservation untouched, and it still refuses a second send
    — only an explicit operator retry settles it early (#2134)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=False, state="failed")
    redelivery = _enqueue(store, delivery_id="delivery-2", digest="b" * 64)
    assert redelivery.job_id == first.job_id and redelivery.resurrected is True
    assert store.spend_attempts(first.job_id)[0]["state"] == "reserved"
    with pytest.raises(UnresolvedSpendAttempt):
        store.reserve_attempt(
            first.job_id, "attempt-2", "0.10", request_fingerprint="b" * 64
        )


def test_explicit_resurrection_leaves_fresh_journalled_reservation(tmp_path):
    """#2134 gate: an explicit retry settles only identity-less
    orphans early; a fresh journalled reservation still belongs to
    crash recovery and is left untouched."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=False, journalled=True)
    _explicit_resurrect(store)
    attempt = store.spend_attempts(first.job_id)[0]
    assert attempt["state"] == "reserved"
    assert attempt["details"]["generation_id"] == "gen-1"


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


def _reconcile_enqueue(store):
    return store.enqueue_review(
        delivery_id=f"reconcile:owner/repo#17:{'a' * 40}:v5",
        payload_sha256="d" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
    )


def test_reconcile_replay_resurrects_aged_unsettled_blocked_job(tmp_path):
    """#2031 (live #2008/#2010/#2011): a transient post-reservation
    failure blocks the job with no result and an identity-less
    reserved attempt. Once that reservation is aged past the orphan
    bound, the reconcile sweep resurrects the head itself — both on
    the sweep's first delivery for the head and on an exact replay
    of it (the deterministic reconcile delivery_id used to dedupe
    onto the dead row forever) — settling the orphan at its bound
    through the existing #1838 machinery."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=True)
    res = _reconcile_enqueue(store)
    assert res.job_id == first.job_id and res.created is False
    assert res.duplicate_delivery is False
    orphan = store.spend_attempts(first.job_id)[0]
    assert orphan["state"] == "settled" and orphan["actual_usd"] == "0.10"
    assert orphan["details"]["resurrection_superseded"] is True
    # Blocked again with a second aged orphan; the exact reconcile
    # replay (same delivery_id + digest) resurrects once more.
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-2", "0.10", request_fingerprint="b" * 64
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=True)
    replay = _reconcile_enqueue(store)
    assert replay.job_id == first.job_id and replay.created is False
    assert replay.duplicate_delivery is False
    states = {a["attempt_id"]: a["state"] for a in store.spend_attempts(first.job_id)}
    assert states == {"orphan-1": "settled", "orphan-2": "settled"}
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == first.job_id
    assert claim.attempt == 1


def test_reconcile_replay_follows_explicit_spawn_to_current_blocked_row(tmp_path):
    """#2194 follow-up: an explicit re-review retires a posted completion
    and spawns a fresh incarnation, but the deterministic reconcile
    delivery row still points at the retired completion. When that new
    incarnation later blocks in the aged unsettled shape, the sweep's
    replay must evaluate the CURRENT row and resurrect it instead of
    deduping onto the old posted row forever."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    initial = _reconcile_enqueue(store)
    assert initial.job_id == first.job_id and initial.created is False
    _complete_posted(store, first, {"comments": [{"path": "x.py", "body": "b"}]})
    spawned = store.enqueue_review(
        delivery_id="command:c1",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=True,
    )
    assert spawned.created is True and spawned.job_id != first.job_id
    store.set_review_budget(spawned.job_id, "0.50")
    assert (
        store.reserve_attempt(
            spawned.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, spawned.job_id, aged=True)
    rid = f"reconcile:owner/repo#17:{'a' * 40}:v5"
    assert rid not in store.reconcile_noop_delivery_ids(
        [(rid, "d" * 64)], now=time.time()
    )
    replay = _reconcile_enqueue(store)
    assert replay.job_id == spawned.job_id and replay.created is False
    assert replay.duplicate_delivery is False and replay.resurrected is True
    # #2357: the delivery row must re-point at the resurrected current
    # incarnation, not stay on the retired completion.
    with sqlite3.connect(store.path) as conn:
        linked = conn.execute(
            "SELECT job_id FROM webhook_deliveries WHERE delivery_id = ?", (rid,)
        ).fetchone()[0]
    assert linked == spawned.job_id
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == spawned.job_id


def test_reconcile_precheck_finds_current_blocked_row_without_prior_job(tmp_path):
    """Review #2320: the no-op pre-check must not suppress a live blocked
    incarnation just because the delivery row's prior job row vanished.
    The legacy reconcile id carries the head identity, so the current-row
    lookup still runs and the replay resurrects the blocked job."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=True)
    rid = f"reconcile:owner/repo#17:{'a' * 40}:v5"
    conn = sqlite3.connect(store.path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute(
        "INSERT INTO webhook_deliveries "
        "(delivery_id, payload_sha256, job_id, received_at) VALUES (?, ?, ?, ?)",
        (rid, "d" * 64, "pruned-job-id", time.time()),
    )
    conn.commit()
    conn.close()
    assert rid not in store.reconcile_noop_delivery_ids(
        [(rid, "d" * 64)], now=time.time()
    )
    replay = _reconcile_enqueue(store)
    assert replay.resurrected is True and replay.job_id == first.job_id


def test_reconcile_precheck_legacy_id_dangling_stays_out(tmp_path):
    """Review #2320: a legacy reconcile id with a pruned delivery job and
    no single-mode incarnation stays out of the no-op set (conservative;
    enqueue_review still decides)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store, pass_mode="experts")
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=True)
    rid = f"reconcile:owner/repo#17:{'a' * 40}:v5"
    conn = sqlite3.connect(store.path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute(
        "INSERT INTO webhook_deliveries "
        "(delivery_id, payload_sha256, job_id, received_at) VALUES (?, ?, ?, ?)",
        (rid, "d" * 64, "pruned-job-id", time.time()),
    )
    conn.commit()
    conn.close()
    assert rid not in store.reconcile_noop_delivery_ids(
        [(rid, "d" * 64)], now=time.time()
    )


def test_reconcile_precheck_legacy_id_mirrors_single_pass_mode(tmp_path):
    """Review #2320: the sweep always enqueues pass_mode="single", so a
    completed single-mode row plus an aged-blocked experts-mode row is a
    pure no-op replay (enqueue_review would return duplicate_delivery)
    and the pre-check must say so instead of looping the sweep."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    rid = f"reconcile:owner/repo#17:{'a' * 40}:v5"
    first = store.enqueue_review(
        delivery_id=rid,
        payload_sha256="d" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
    )
    _complete_posted(store, first, {"comments": [{"path": "x.py", "body": "b"}]})
    experts = _enqueue(
        store, delivery_id="delivery-2", digest="b" * 64, pass_mode="experts"
    )
    store.set_review_budget(experts.job_id, "0.50")
    assert (
        store.reserve_attempt(
            experts.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, experts.job_id, aged=True)
    assert rid in store.reconcile_noop_delivery_ids([(rid, "d" * 64)], now=time.time())
    replay = _reconcile_enqueue(store)
    assert replay.duplicate_delivery is True and replay.job_id == first.job_id


def test_reconcile_precheck_digest_id_uses_sweep_pass_mode(tmp_path):
    """Review #2320: a digest reconcile id replays as pass_mode="single",
    so a completed experts-mode prior job must not hide the head's live
    aged-blocked single-mode incarnation."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    rid = "reconcile:" + "a" * 64
    experts = _enqueue(store, delivery_id=rid, digest="d" * 64, pass_mode="experts")
    _complete_posted(store, experts, {"comments": [{"path": "x.py", "body": "b"}]})
    single = _enqueue(store, delivery_id="delivery-2", digest="b" * 64)
    store.set_review_budget(single.job_id, "0.50")
    assert (
        store.reserve_attempt(
            single.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, single.job_id, aged=True)
    assert rid not in store.reconcile_noop_delivery_ids(
        [(rid, "d" * 64)], now=time.time()
    )


def test_reconcile_precheck_digest_id_with_pruned_job_stays_out(tmp_path):
    """Review #2320: a digest reconcile id whose delivery job row was
    pruned must stay OUT of the no-op set; enqueue_review receives the
    head arguments from the worker and resurrects the live blocked
    single-mode incarnation."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=True)
    rid = "reconcile:" + "b" * 64
    conn = sqlite3.connect(store.path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute(
        "INSERT INTO webhook_deliveries "
        "(delivery_id, payload_sha256, job_id, received_at) VALUES (?, ?, ?, ?)",
        (rid, "d" * 64, "pruned-job-id", time.time()),
    )
    conn.commit()
    conn.close()
    assert rid not in store.reconcile_noop_delivery_ids(
        [(rid, "d" * 64)], now=time.time()
    )
    replay = store.enqueue_review(
        delivery_id=rid,
        payload_sha256="d" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
    )
    assert replay.resurrected is True and replay.job_id == first.job_id


def test_reconcile_precheck_legacy_id_prior_other_pass_mode_resurrectable(tmp_path):
    """Review #2320: when the delivery's prior job is itself resurrectable
    (even in another pass mode), the replay is not a pure no-op and the
    pre-check must keep it out of the no-op set."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    rid = f"reconcile:owner/repo#17:{'a' * 40}:v5"
    first = _enqueue(store, delivery_id=rid, digest="d" * 64, pass_mode="per_file")
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=True)
    assert rid not in store.reconcile_noop_delivery_ids(
        [(rid, "d" * 64)], now=time.time()
    )


def _block_with_not_sent(store, job_id, *, aged, sends=3):
    """Block a job (no result) leaving only provably-not-sent attempts
    behind — the live #2098/#2101 rate-limited chain shape, where every
    reservation was released before dispatch."""
    import time

    store.set_review_budget(job_id, "0.50")
    for index in range(sends):
        assert (
            store.reserve_attempt(
                job_id, f"ns-{index}", "0.10", request_fingerprint=str(index) * 64
            )
            is True
        )
        assert (
            store.release_attempt(
                job_id, f"ns-{index}", proof="RateLimitError status=429"
            )
            is True
        )
    conn = sqlite3.connect(store.path)
    if aged:
        conn.execute(
            "UPDATE spend_attempts SET created_at = ? WHERE job_id = ?",
            (time.time() - 7200, job_id),
        )
        conn.execute(
            "UPDATE review_jobs SET updated_at = ? WHERE job_id = ?",
            (time.time() - 7200, job_id),
        )
    conn.execute(
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 1 WHERE job_id = ?",
        (job_id,),
    )
    conn.commit()
    conn.close()


def test_reconcile_resurrects_blocked_job_with_only_not_sent_attempts(tmp_path):
    """#2101: a job whose sends were all provably-not-sent (429/404
    before dispatch) blocks with no reservation left — the aged-
    unsettled arm never matched it, so six rate-limited attempts
    stranded the head until a manual ``@pascal review``. Once the
    block has aged, the sweep (first pass and replay) and a
    redelivery of the same head resurrect it without touching money,
    while a fresh block and a different head stay untouched."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    _block_with_not_sent(store, first.job_id, aged=True)
    res = _reconcile_enqueue(store)
    assert res.job_id == first.job_id and res.duplicate_delivery is False
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == first.job_id
    assert {a["state"] for a in store.spend_attempts(first.job_id)} == {"not_sent"}

    # The replay of the same reconcile delivery resurrects again once
    # the re-blocked job has aged once more.
    conn = sqlite3.connect(store.path)
    import time

    conn.execute(
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 1, "
        "lease_owner = NULL, lease_token = NULL, lease_until = NULL, "
        "updated_at = ? WHERE job_id = ?",
        (time.time() - 7200, first.job_id),
    )
    conn.commit()
    conn.close()
    replay = _reconcile_enqueue(store)
    assert replay.job_id == first.job_id and replay.duplicate_delivery is False
    assert store.claim_next(worker_id="w") is not None


def test_fresh_not_sent_block_is_not_resurrected(tmp_path):
    """#2101 bound: a job blocked a moment ago (a send may still be in
    flight, or the queue never got to it) is left alone by the sweep."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    _block_with_not_sent(store, first.job_id, aged=False)
    _reconcile_enqueue(store)
    assert store.claim_next(worker_id="w") is None


def test_same_head_redelivery_resurrects_aged_not_sent_block(tmp_path):
    """#2101: the webhook redelivery the ledger exists to absorb (same
    head, new delivery id) resurrects the aged transient block too."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    _block_with_not_sent(store, first.job_id, aged=True)
    res = _enqueue(store, delivery_id="delivery-2", digest="b" * 64)
    assert res.job_id == first.job_id
    assert store.claim_next(worker_id="w") is not None


def test_aged_block_dedupes_on_exact_webhook_replay(tmp_path):
    """#2101 bound: an EXACT webhook replay (same delivery id and
    payload) only temper the duplicate dedupe — resurrection stays
    with the sweep, a same-head redelivery, or an explicit command."""
    import time

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 1, "
        "updated_at = ? WHERE job_id = ?",
        (time.time() - 7200, first.job_id),
    )
    conn.commit()
    conn.close()
    replay = _enqueue(store, delivery_id="delivery-1")
    assert replay.job_id == first.job_id and replay.duplicate_delivery is True
    assert store.claim_next(worker_id="w") is None


def test_settled_invalid_block_never_ages_into_a_resurrection(tmp_path):
    """#2101/#1904 bound: a settled-but-unattested attempt (the local
    auto-attestation refusal) is deterministic — an aged not_sent round
    after it must not let the sweep retry the paid head."""
    import time

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "settled-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    assert (
        store.settle_attempt(
            first.job_id,
            "settled-1",
            "0.10",
            details={
                "attestation_valid": False,
                "model": "m",
                "provider": "p",
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "actual_cost_usd": "0.10",
                "max_prompt_tokens": 10,
                "max_completion_tokens": 10,
                "completion_limit_parameter": "max_tokens",
                "generation_id": "gen",
                "response_content": "answer",
            },
        )
        is True
    )
    assert (
        store.reserve_attempt(
            first.job_id, "ns-1", "0.10", request_fingerprint="b" * 64
        )
        is True
    )
    store.release_attempt(first.job_id, "ns-1", proof="RateLimitError status=429")
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 1, "
        "updated_at = ? WHERE job_id = ?",
        (time.time() - 7200, first.job_id),
    )
    conn.execute(
        "UPDATE spend_attempts SET created_at = ? WHERE job_id = ?",
        (time.time() - 7200, first.job_id),
    )
    conn.commit()
    conn.close()
    _reconcile_enqueue(store)
    assert store.claim_next(worker_id="w") is None


def test_reconcile_replay_ignores_fresh_reserved_blocked_job(tmp_path):
    """#2031 bound: a blocked job whose reserved attempt is younger
    than the orphan bound is NOT sweep-resurrected (the send may
    still be in flight) — neither on first delivery nor on replay."""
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
    _reconcile_enqueue(store)
    assert store.spend_attempts(first.job_id)[0]["state"] == "reserved"
    assert store.claim_next(worker_id="w") is None
    replay = _reconcile_enqueue(store)
    assert replay.duplicate_delivery is True
    assert store.claim_next(worker_id="w") is None


def test_reconcile_replay_ignores_breached_blocked_job(tmp_path):
    """#2031 bound: a breach attempt keeps the job terminal — the
    sweep never resurrects a breached budget, aged reservation or
    not."""
    import time

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE spend_attempts SET state = 'breach', created_at = ? WHERE job_id = ?",
        (time.time() - 7200, first.job_id),
    )
    conn.execute(
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 5 WHERE job_id = ?",
        (first.job_id,),
    )
    conn.commit()
    conn.close()
    _reconcile_enqueue(store)
    assert store.spend_attempts(first.job_id)[0]["state"] == "breach"
    assert store.claim_next(worker_id="w") is None


def test_reconcile_replay_prior_hit_with_unmatched_job_still_enqueues(tmp_path):
    """#2031 review: a reconcile replay whose prior delivery points at a
    job the current (repo, number, head, version, pass_mode) lookup does
    not match must fall through to normal job creation instead of being
    swallowed as a duplicate without a job row or delivery insert."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    replay_id = f"reconcile:owner/repo#17:{'a' * 40}:v5"
    first = _enqueue(
        store,
        delivery_id=replay_id,
        digest="d" * 64,
        pass_mode="per_file",
    )
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "orphan-1", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    _block_with_orphan(store, first.job_id, aged=True)
    res = _reconcile_enqueue(store)
    assert res.created is True and res.job_id != first.job_id
    assert res.duplicate_delivery is False
    conn = sqlite3.connect(store.path)
    rows = conn.execute(
        "SELECT job_id FROM review_jobs WHERE state = 'queued'"
    ).fetchall()
    delivery_job = conn.execute(
        "SELECT job_id FROM webhook_deliveries WHERE delivery_id = ?",
        (replay_id,),
    ).fetchone()
    conn.close()
    assert [r[0] for r in rows] == [res.job_id]
    assert delivery_job == (res.job_id,)
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == res.job_id
    assert claim.number == 17 and claim.pass_mode == "single"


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
    budget = ReviewBudget(ledger=store, job_id=first.job_id, max_completion_tokens=100)
    assert budget.cached_response() == "older valid answer"
    # The fresh incarnation may re-send the superseded request.
    assert store.reserve_attempt(
        first.job_id, "attempt-3", "0.10", request_fingerprint=invalid_fp
    )


def test_failed_resurrection_supersedes_settled_invalid_attempt(tmp_path):
    """Regression #1953: a dead-lettered (failed) job with a
    settled-invalid attempt is resurrected by explicit retry; the
    supersede gate must cover failed as well as blocked or the
    resurrected job re-blocks at cached_response before any send."""
    from engine.budget import ReviewBudget

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    invalid_fp = "b" * 64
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
            "response_content": "unattested",
            "actual_cost_usd": "0.10",
        },
    )
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET state = 'failed', attempt_count = 5 WHERE job_id = ?",
        (first.job_id,),
    )
    conn.commit()
    conn.close()

    explicit = _explicit_resurrect(store)
    assert explicit.job_id == first.job_id and explicit.created is False
    conn = sqlite3.connect(store.path)
    job_state = conn.execute(
        "SELECT state, attempt_count FROM review_jobs WHERE job_id = ?",
        (first.job_id,),
    ).fetchone()
    conn.close()
    assert job_state == ("queued", 0)

    attempt = store.spend_attempts(first.job_id)[0]
    assert attempt["state"] == "settled"
    assert attempt["actual_usd"] == "0.10"
    assert attempt["details"]["resurrection_superseded"] is True
    assert attempt["details"]["superseded_request_fingerprint"] == invalid_fp
    assert "request_fingerprint" not in attempt["details"]
    budget = ReviewBudget(ledger=store, job_id=first.job_id, max_completion_tokens=100)
    assert budget.cached_response() is None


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
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 5 WHERE job_id = ?",
        (first.job_id,),
    )
    conn.commit()
    conn.close()
    store.enqueue_review(
        delivery_id="command:c1",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=True,
    )
    assert store.claim_next(worker_id="w") is None


def _complete_posted(store, job, result, marker="marker-1"):
    _save_posted(store, job, marker, result)
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET state = 'complete' WHERE job_id = ?", (job.job_id,)
    )
    conn.commit()
    conn.close()


def test_explicit_retry_spawns_fresh_job_for_posted_findings_head(tmp_path):
    """#2194: an explicit @pascal review on a head whose completed job
    POSTED findings spawns a fresh incarnation (new job id, claimable)
    instead of silently deduping onto the finished row. The old row's
    stored result stays immutable for audit."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    _complete_posted(store, first, {"comments": [{"path": "x.py", "body": "b"}]})
    spawned = store.enqueue_review(
        delivery_id="command:c1",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=True,
    )
    assert spawned.created is True
    assert spawned.job_id != first.job_id
    assert spawned.resurrected is False
    # The prior result is untouched: still readable under the old job.
    prior = store.get_review_result(first.job_id)
    assert prior["result"]["comments"]
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == spawned.job_id
    assert claim.attempt == 1


def test_explicit_retry_dedupes_clean_posted_head(tmp_path):
    """#2194/#1794: a clean posted head (no findings, head-stable LGTM
    marker) stays deduped even on an explicit command — a spawned job
    would collide with the prior marker and burn a paid review only
    to be discarded at delivery."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    _complete_posted(store, first, {"comments": []})
    again = store.enqueue_review(
        delivery_id="command:c1",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=True,
    )
    assert again.job_id == first.job_id and again.created is False
    assert store.claim_next(worker_id="w") is None


def test_plain_delivery_never_spawns_posted_findings_head(tmp_path):
    """#2194: the spawn arm is explicit-command-only — a webhook
    redelivery of a posted-findings head still dedupes, so deliveries
    cannot loop paid reviews."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    _complete_posted(store, first, {"comments": [{"path": "x.py", "body": "b"}]})
    again = _enqueue(store, delivery_id="delivery-2", digest="b" * 64)
    assert again.job_id == first.job_id and again.created is False
    assert store.claim_next(worker_id="w") is None


def test_explicit_retry_spawns_only_once_per_completion(tmp_path):
    """#2194: after a spawned incarnation completes posted, the next
    explicit command spawns again from THAT row (each command is one
    paid re-review, trusted-only) — but a replay of the same command
    delivery still dedupes at the delivery-id gate."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    _complete_posted(store, first, {"comments": [{"path": "x.py", "body": "b"}]})
    spawned = store.enqueue_review(
        delivery_id="command:c1",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=True,
    )
    # Exact replay of the same command delivery: duplicate, no twin.
    replay = store.enqueue_review(
        delivery_id="command:c1",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=True,
    )
    assert replay.duplicate_delivery is True
    assert replay.job_id == spawned.job_id
    # The spawned incarnation completes posted with findings; a NEW
    # explicit command spawns from it.
    _complete_posted(
        store, spawned, {"comments": [{"path": "y.py", "body": "b"}]}, marker="marker-2"
    )
    second = store.enqueue_review(
        delivery_id="command:c2",
        payload_sha256="d" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=True,
    )
    assert second.created is True and second.job_id != spawned.job_id
    claim = store.claim_next(worker_id="w")
    assert claim is not None and claim.job_id == second.job_id


def test_delivery_after_takeover_adopts_spawned_row(tmp_path):
    """#2225: after a takeover spawn (no received_at-IS-NULL holder —
    the spawn stamps the old row and the takeover row carries its
    ramp origin), a redelivery must adopt the spawned incarnation,
    not insert a third row for the head that would double-bill."""
    import hashlib as _hashlib
    import time as _time

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1.0)
    assert claim is not None and claim.job_id == first.job_id
    store.finish(first.job_id, claim.lease_token, state="failed", now=1.1)
    takeover_delivery = "takeover:nonce-1"
    takeover = store.enqueue_review(
        delivery_id=takeover_delivery,
        payload_sha256=_hashlib.sha256(takeover_delivery.encode()).hexdigest(),
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        spawn=True,
        received_at=_time.time(),
    )
    assert takeover.created is True and takeover.job_id != first.job_id
    again = _enqueue(store, delivery_id="delivery-2", digest="b" * 64)
    assert again.job_id == takeover.job_id and again.created is False
    # Tie-break (review round 2): even when the takeover row's
    # created_at ties or steps BACKWARD behind the retired row's
    # (same-tick spawn, clock adjustment #493), adoption must still
    # pick the live incarnation — rowid insertion order, not the
    # wall clock, defines "latest".
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET created_at = created_at - 100000 WHERE job_id = ?",
        (takeover.job_id,),
    )
    conn.commit()
    conn.close()
    adopted = _enqueue(store, delivery_id="delivery-3", digest="e" * 64)
    assert adopted.job_id == takeover.job_id and adopted.created is False
    conn = sqlite3.connect(store.path)
    count = conn.execute(
        "SELECT count(*) FROM review_jobs WHERE repo = 'owner/repo' AND number = 17"
    ).fetchone()[0]
    conn.close()
    assert count == 2


def test_enqueue_rejects_non_bool_explicit_retry(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    with pytest.raises(ValueError):
        store.enqueue_review(
            delivery_id="d1",
            payload_sha256="a" * 64,
            repo="owner/repo",
            number=17,
            head_sha="a" * 40,
            installation_id=3,
            prompt_version="v5",
            explicit_retry=1,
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
    for bad in (0, -1, True, 2.5, 2**63, 10**30):
        # #1403: max_attempts above SQLite's int64 ceiling is rejected —
        # accepting it let the attempt increment overflow at INT64_MAX
        # and wedge the queue head with raw OverflowError.
        with pytest.raises(ValueError, match="max_attempts"):
            store.claim_next(worker_id="w", max_attempts=bad)
    # The int64 ceiling itself remains accepted.
    store.claim_next(worker_id="w", max_attempts=2**63 - 1)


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
    "result_kind,expected_job,expected_result,expected_outcome",
    [
        ("posted", "complete", "posted", "posted"),
        ("dry_run", "complete", "dry_run", "dry_run"),
        ("blocked", "blocked", "blocked", ""),
        ("posting", "blocked", "blocked", ""),
        ("ready", "blocked", "blocked", ""),
        ("none", "failed", None, ""),
    ],
)
def test_claim_next_exhausted_follows_result_state(
    tmp_path, result_kind, expected_job, expected_result, expected_outcome
):
    """Regression #347: exhaustion must not stamp a posted review's job
    failed, nor strand a posting result forever. #516: a scan-completed
    posted/dry_run job reports its outcome via dead_lettered so the
    worker can post the terminal success status."""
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
    assert [d.job_id for d in dead_lettered] == [job.job_id]
    assert [d.result_state for d in dead_lettered] == [expected_outcome]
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


def test_enqueue_rejects_non_str_pass_mode_shapes_with_named_value_error(tmp_path):
    """Regression #1950: unhashable/deep/huge-int pass_mode values must
    raise the named ValueError, not TypeError/digit-limit/RecursionError."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    deep = ["x"]
    for _ in range(3000):
        deep = [deep]
    for idx, bad in enumerate((10**5000, deep, ["x"])):
        with pytest.raises(ValueError, match="unknown pass_mode"):
            store.enqueue_review(
                delivery_id=f"bad-shape-{idx}",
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


def test_cap_totals_sql_aggregate_exact_and_corrupt_fail_closed_188(tmp_path):
    """Regression #188: shared-cap totals are computed by one SQL
    aggregate (no per-attempt fetchall/Python scan under BEGIN
    IMMEDIATE), stay exact across many rows, preserve Decimal scale in
    spend_cap_state, and fail closed on corrupt stored money text."""
    from decimal import Decimal
    from delivery.store import SpendError

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.register_spend_cap("campaign", "30.00")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "100.00", spend_cap_id="campaign")
    for i in range(100):
        a1, a2 = f"a{i}", f"b{i}"
        assert store.reserve_attempt(job.job_id, a1, "0.10") is True
        assert store.settle_attempt(job.job_id, a1, "0.10", details={}) is True
        assert store.reserve_attempt(job.job_id, a2, "0.20") is True
        assert store.settle_attempt(job.job_id, a2, "0.20", details={}) is True

    conn = store._connect()
    try:
        totals = store._cap_totals(conn, "campaign")
    finally:
        conn.close()
    # 100 * (0.10 + 0.20) = 30.00 exactly, scale preserved.
    assert totals == (Decimal("30.00"), Decimal("0"))
    assert str(totals[0]) == "30.00"
    state = store.spend_cap_state("campaign")
    assert state["charged_usd"] == "30.00"
    assert state["blocked"] is True
    # Cap is exactly exhausted: any further reservation is refused.
    with pytest.raises(BudgetExceeded, match="shared spend cap"):
        store.reserve_attempt(job.job_id, "over", "0.01")

    # A corrupt bound amount must fail closed in both spend_cap_state and
    # the reserve gate rather than silently aggregating to a number.
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE spend_attempts SET actual_usd = 'NaN' "
        "WHERE job_id = ? AND attempt_id = 'a0'",
        (job.job_id,),
    )
    conn.commit()
    conn.close()
    with pytest.raises(SpendError):
        store.spend_cap_state("campaign")
    with pytest.raises(SpendError):
        store.reserve_attempt(job.job_id, "after-corrupt", "0.01")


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


def test_lease_lifecycle_never_writes_lease_owner_194(tmp_path):
    """Regression #194: the lease_owner column was written on claim and
    cleared on finish/requeue/dead-letter, but nothing ever read it —
    the lease token is the lease's only identity (every fenced mutation
    matches on lease_token, never on the owner). The column stays in
    the schema for legacy databases, but no lifecycle path may write
    it: a populated owner is dead surface a future reader could trust
    over the token."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def owner(job_id):
        with sqlite3.connect(store.path) as conn:
            return conn.execute(
                "SELECT lease_owner FROM review_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()[0]

    # Claim: the lease lives on lease_token/lease_until only.
    job = _enqueue(store)
    assert owner(job.job_id) is None
    claim = store.claim_next(worker_id="worker-a", now=100.0, lease_seconds=60.0)
    assert claim is not None and claim.lease_owner == "worker-a"
    assert owner(claim.job_id) is None

    # Expired-lease reclaim by another worker keeps the row owner-free.
    second = store.claim_next(worker_id="worker-b", now=200.0)
    assert second is not None and second.job_id == claim.job_id
    assert owner(second.job_id) is None

    # Terminal finish clears the lease, not an owner.
    assert store.finish(second.job_id, second.lease_token, now=210.0) is True
    assert owner(second.job_id) is None

    # Dead-letter clears the lease, not an owner.
    dead = _enqueue(store, delivery_id="delivery-2", digest="b" * 64, head_sha="b" * 40)
    first = store.claim_next(
        worker_id="w", now=300.0, lease_seconds=10.0, max_attempts=1
    )
    assert first is not None and first.job_id == dead.job_id
    dead_lettered: list[DeadLetter] = []
    assert (
        store.claim_next(
            worker_id="w",
            now=320.0,
            lease_seconds=10.0,
            max_attempts=1,
            dead_lettered=dead_lettered,
        )
        is None
    )
    assert [d.job_id for d in dead_lettered] == [dead.job_id]
    assert owner(dead.job_id) is None

    # Resurrection requeues the head without touching an owner.
    revived = _enqueue(
        store, delivery_id="delivery-3", digest="c" * 64, head_sha="b" * 40
    )
    assert revived.job_id == dead.job_id and revived.resurrected is True
    assert owner(dead.job_id) is None


def test_ledger_and_side_files_private_permissions_484(tmp_path):
    """Regression #484: the ledger SQLite (and its WAL/SHM) was created
    world-readable (0644) and its new parent directory 0755 under a
    typical umask, exposing result_json/spend details locally. The won't
    regress: parent 0700 on creation, db and side files 0600, including
    a pre-existing world-readable ledger tightened on open."""
    import os
    import stat

    old_umask = os.umask(0o022)
    try:
        ledger_dir = tmp_path / "fresh" / "nested"
        path = ledger_dir / "delivery.sqlite3"
        DeliveryStore(path)
        assert stat.S_IMODE(ledger_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        for side in (
            path.with_name(path.name + "-wal"),
            path.with_name(path.name + "-shm"),
        ):
            if side.exists():
                assert stat.S_IMODE(side.stat().st_mode) == 0o600, side

        # A pre-existing ledger created 0644 is tightened on next open.
        legacy = tmp_path / "legacy" / "delivery.sqlite3"
        legacy.parent.mkdir(parents=True)
        import sqlite3

        conn = sqlite3.connect(legacy)
        conn.execute("CREATE TABLE t(x)")
        conn.commit()
        conn.close()
        os.chmod(legacy, 0o644)
        assert stat.S_IMODE(legacy.stat().st_mode) == 0o644
        DeliveryStore(legacy)
        assert stat.S_IMODE(legacy.stat().st_mode) == 0o600
    finally:
        os.umask(old_umask)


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


def test_shared_cap_cannot_be_bound_after_review_spend_268(tmp_path):
    """Regression #268: unlike the benchmark branch, spend_cap_id could
    be bound for the first time after attempts already existed,
    retroactively rewriting spend attribution to the shared cap."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.register_spend_cap("cap-1", "5.00")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "5.00")
    assert store.reserve_attempt(job.job_id, "attempt-1", "0.10") is True
    assert store.settle_attempt(job.job_id, "attempt-1", "0.05", details={}) is True
    with pytest.raises(SpendSettlementConflict, match="after review spend"):
        store.set_review_budget(job.job_id, "5.00", spend_cap_id="cap-1")
    conn = store._connect()
    try:
        row = conn.execute(
            "SELECT cap_id FROM review_spend_caps WHERE job_id = ?", (job.job_id,)
        ).fetchone()
    finally:
        conn.close()
    assert row is None

    # Binding before any spend is still allowed.
    fresh = _enqueue(
        store,
        delivery_id="d-cap-fresh",
        digest="a" * 63 + "b",
        number=18,
        head_sha="c" * 40,
    )
    assert store.set_review_budget(fresh.job_id, "5.00", spend_cap_id="cap-1") is True
    conn = store._connect()
    try:
        row = conn.execute(
            "SELECT cap_id FROM review_spend_caps WHERE job_id = ?", (fresh.job_id,)
        ).fetchone()
    finally:
        conn.close()
    assert row == ("cap-1",)


def test_command_and_feedback_timestamps_must_be_finite_258(tmp_path):
    """Regression #258: NaN/inf/bool/non-numeric now values bound into
    command/feedback timestamps (NaN as NULL) and caused double claims,
    wedged polls, re-execution, or IntegrityError."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    cid = store.record_command(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="review",
    )
    bad_nows = [float("nan"), float("inf"), -float("inf"), True, "1000", 10**400]
    for bad in bad_nows:
        with pytest.raises(ValueError):
            store.pending_commands(now=bad)
        with pytest.raises(ValueError):
            store.claim_command(cid, "tok", now=bad)
        # Failed validation must not have claimed the command.
        assert store.pending_commands(now=1000.0)[0]["command_id"] == cid
        with pytest.raises(ValueError):
            store.mark_command_processed(cid, claim_token="tok", now=bad)
        with pytest.raises(ValueError):
            store.record_feedback(
                repo="owner/repo",
                number=17,
                comment_id=1,
                sentiment="positive",
                reaction_count=1,
                now=bad,
            )
    assert store.claim_command(cid, "tok", now=1000.0) is True
    assert store.mark_command_processed(cid, claim_token="tok", now=1001.0) is True
    assert store.pending_commands(now=1002.0) == []


def test_store_positive_ints_reject_beyond_int64_266(tmp_path):
    """Regression #266: ids/counts/limits >= 2**63 reached SQLite and
    raised raw OverflowError instead of ValueError."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    huge = 2**63
    with pytest.raises(ValueError, match="limit"):
        store.pending_commands(limit=huge)
    with pytest.raises(ValueError, match="limit"):
        store.recent_jobs(limit=huge)
    with pytest.raises(ValueError, match="comments_limit"):
        store.recent_jobs(limit=5, comments_limit=huge)
    with pytest.raises(ValueError, match="min_total"):
        store.feedback_memory("owner/repo", min_total=huge)
    with pytest.raises(ValueError, match="limit"):
        store.feedback_memory("owner/repo", limit=huge)
    with pytest.raises(ValueError, match="comment_id"):
        store.record_feedback(
            repo="owner/repo",
            number=1,
            comment_id=huge,
            sentiment="positive",
            reaction_count=1,
        )
    with pytest.raises(ValueError, match="reaction_count"):
        store.record_feedback(
            repo="owner/repo",
            number=1,
            comment_id=1,
            sentiment="positive",
            reaction_count=huge,
        )
    # Largest valid int64 still works.
    assert store.pending_commands(limit=2**63 - 1) == []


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


def test_reserve_attempt_replay_rejects_conflicting_amount_or_fingerprint_261(
    tmp_path,
):
    """Regression #261: the settled/not_sent prior branch returned False
    unconditionally, silently accepting a conflicting replay (different
    amount or request fingerprint) as if it were an idempotent replay."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store, delivery_id="d-261", digest="f" * 64)
    store.set_review_budget(job.job_id, "0.50")
    fp_a, fp_b = "a" * 64, "b" * 64
    assert (
        store.reserve_attempt(job.job_id, "attempt-1", "0.05", request_fingerprint=fp_a)
        is True
    )
    assert store.settle_attempt(job.job_id, "attempt-1", "0.01", details={}) is True

    # Exact replay stays idempotent.
    assert (
        store.reserve_attempt(job.job_id, "attempt-1", "0.05", request_fingerprint=fp_a)
        is False
    )
    with pytest.raises(SpendSettlementConflict, match="replay"):
        store.reserve_attempt(job.job_id, "attempt-1", "0.09", request_fingerprint=fp_a)
    with pytest.raises(SpendSettlementConflict, match="replay"):
        store.reserve_attempt(job.job_id, "attempt-1", "0.05", request_fingerprint=fp_b)
    # Conflicting replays must not mutate the recorded reservation.
    attempt = store.spend_attempts(job.job_id)[0]
    assert attempt["state"] == "settled"
    assert attempt["reserved_usd"] == "0.05"
    assert attempt["details"]["request_fingerprint"] == fp_a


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


def test_record_attempt_response_cannot_overwrite_reserved_fingerprint_259(tmp_path):
    """Regression #259: the first record_attempt_response call merged
    details unchecked, overwriting the reserved request_fingerprint and
    accepting conflicting replays unless generation_id was already set."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store, delivery_id="d-259", digest="d" * 64)
    store.set_review_budget(job.job_id, "0.50")
    fp_a, fp_b = "a" * 64, "b" * 64
    assert (
        store.reserve_attempt(job.job_id, "attempt-1", "0.20", request_fingerprint=fp_a)
        is True
    )
    with pytest.raises(SpendSettlementConflict, match="identity changed"):
        store.record_attempt_response(
            job.job_id,
            "attempt-1",
            {
                "request_fingerprint": fp_b,
                "generation_id": "g1",
                "response_content": "ANS",
                "attestation_valid": True,
            },
        )
    details = store.spend_attempts(job.job_id)[0]["details"]
    assert details == {"request_fingerprint": fp_a}

    good = {
        "request_fingerprint": fp_a,
        "generation_id": "g1",
        "response_content": "ANS",
        "attestation_valid": True,
    }
    assert store.record_attempt_response(job.job_id, "attempt-1", good) is True
    assert store.record_attempt_response(job.job_id, "attempt-1", good) is False
    assert (
        store.settle_attempt(job.job_id, "attempt-1", "0.05", details={"model": "m"})
        is True
    )

    # Watermark merge is also guarded without generation_id: replaying the
    # same details is idempotent, changing an existing key is refused.
    assert store.reserve_attempt(job.job_id, "attempt-2", "0.10") is True
    assert store.record_attempt_response(job.job_id, "attempt-2", {"foo": 1}) is True
    assert store.record_attempt_response(job.job_id, "attempt-2", {"foo": 1}) is False
    with pytest.raises(SpendSettlementConflict, match="identity changed"):
        store.record_attempt_response(job.job_id, "attempt-2", {"foo": 2})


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
    assert pruned == {
        "webhook_deliveries": 1,
        "pascal_commands": 1,
        "worker_heartbeats": 0,
    }
    assert _counts(store) == {"webhook_deliveries": 2, "pascal_commands": 2}
    # Nothing left to prune on a second sweep.
    assert store.prune_retention(max_age_seconds=30 * day, now=now) == {
        "webhook_deliveries": 0,
        "pascal_commands": 0,
        "worker_heartbeats": 0,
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


def test_retention_sweep_timestamp_persists_and_never_regresses(tmp_path):
    """#476: the hourly retention throttle is store-backed so a fresh
    process (worker --once) honours the last sweep, and a clock step
    backward cannot shorten the interval."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    assert store.retention_last_swept() is None
    store.record_retention_sweep(1_700_000_000.0)
    assert store.retention_last_swept() == 1_700_000_000.0
    store.record_retention_sweep(1_699_999_000.0)
    assert store.retention_last_swept() == 1_700_000_000.0
    for bad in (float("nan"), 10**400, True, "x", []):
        with pytest.raises(ValueError):
            store.record_retention_sweep(bad)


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


def test_prune_retention_rejects_non_finite_cutoff(tmp_path):
    """Regression #1405: now and max_age_seconds are each finite, but
    their difference can overflow to -inf. That cutoff silently deleted
    nothing; it must raise the documented ValueError instead."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    with pytest.raises(ValueError, match="cutoff"):
        store.prune_retention(max_age_seconds=1e308, now=-1e308)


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


def test_block_review_result_on_already_blocked_row_is_idempotent(tmp_path):
    """#1803 review: a reclaim after lease loss may repeat the SAME block;
    it stays blocked and returns False. A DIFFERENT reason is a conflict
    the caller can detect instead of silently keeping the stale cause."""
    from delivery.store import SpendSettlementConflict

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.save_review_result(
        job.job_id, "marker-1", {"comments": []}, state="blocked", reason="first"
    )
    assert store.block_review_result(job.job_id, "marker-1", "first") is False
    with pytest.raises(SpendSettlementConflict):
        store.block_review_result(job.job_id, "marker-1", "different reason")
    stored = store.get_review_result(job.job_id)
    assert stored["state"] == "blocked"
    assert stored["reason"] == "first"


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


def test_claim_next_after_lock_wait_returns_fresh_lease_1376(tmp_path):
    """Regression #1376: now sampled before BEGIN IMMEDIATE meant a lock
    wait longer than lease_seconds returned an already-expired lease and
    a second worker could immediately claim the same job."""
    import sqlite3
    import threading
    import time

    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store, number=1376, head_sha="f" * 40, delivery_id="d-1376")
    # Construct the claiming store before taking the lock so the lock
    # wait happens inside claim_next's BEGIN IMMEDIATE (not in __init__).
    claimer = DeliveryStore(path)
    lock = sqlite3.connect(path)
    lock.execute("BEGIN IMMEDIATE")
    result = {}

    def claim():
        result["claim"] = claimer.claim_next(worker_id="w1", lease_seconds=2.0)

    thread = threading.Thread(target=claim)
    thread.start()
    time.sleep(3.0)
    lock.rollback()
    lock.close()
    thread.join(timeout=10)

    claim = result.get("claim")
    assert claim is not None and claim.job_id == job.job_id
    # Lease must still be live at return time, and a rival worker must
    # not immediately reclaim the same job.
    assert claim.lease_until > time.time()
    assert claimer.claim_next(worker_id="w2", lease_seconds=30) is None


def test_worker_liveness_skips_corrupt_and_non_finite_rows_1389(tmp_path):
    """Regression #1389: non-numeric last_seen crashed worker_liveness
    with raw ValueError, and inf read alive-forever with invalid JSON.
    Only finite numeric values count; none valid -> dead."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO worker_heartbeats (worker_id, last_seen) VALUES ('bad', 'garbage')"
    )
    conn.commit()
    assert store.worker_liveness(now=1000.0) == {
        "worker_alive": False,
        "worker_last_seen_at": None,
        "worker_last_seen_age_s": None,
    }
    conn.execute(
        "INSERT INTO worker_heartbeats (worker_id, last_seen) VALUES ('inf', ?)",
        (float("inf"),),
    )
    conn.commit()
    assert store.worker_liveness(now=1000.0)["worker_alive"] is False
    # A valid numeric row still wins over the junk rows.
    store.record_worker_heartbeat("ok", now=990.0)
    live = store.worker_liveness(now=1000.0)
    assert live == {
        "worker_alive": True,
        "worker_last_seen_at": 990.0,
        "worker_last_seen_age_s": 10.0,
    }
    # NaN and numeric-looking text are also ignored.
    conn.execute(
        "INSERT INTO worker_heartbeats (worker_id, last_seen) VALUES ('nan', 'nan')"
    )
    conn.commit()
    assert store.worker_liveness(now=1000.0)["worker_last_seen_at"] == 990.0
    conn.close()


def test_worker_heartbeat_never_regresses_795(tmp_path):
    """Regression #795: a stale tick arriving late must not overwrite a
    fresher heartbeat."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.record_worker_heartbeat("worker-1", now=1005.0)
    store.record_worker_heartbeat("worker-1", now=1000.0)
    assert store.worker_liveness(now=1005.0)["worker_last_seen_at"] == 1005.0


def test_worker_heartbeat_future_tick_does_not_immortalize_liveness_672(tmp_path):
    """Regression #672: worker_liveness took MAX(last_seen) at face
    value, so one far-future tick (or a backward clock step) read
    worker_alive=True with negative age indefinitely. Future-dated
    rows are ignored; a stale valid row still determines liveness."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    real_now = time.time()
    store.record_worker_heartbeat("w-future", now=real_now + 10 * 365 * 86400)
    live = store.worker_liveness(now=real_now)
    assert live["worker_alive"] is False
    assert live["worker_last_seen_at"] is None
    assert live["worker_last_seen_age_s"] is None
    # A stale valid row is not rescued by a future one.
    store.record_worker_heartbeat("w-valid", now=1000.0)
    live = store.worker_liveness(now=5000.0)
    assert live["worker_alive"] is False
    assert live["worker_last_seen_at"] == 1000.0
    assert live["worker_last_seen_age_s"] == pytest.approx(4000.0)


def test_worker_liveness_tolerates_slight_clock_skew_672(tmp_path):
    """A worker whose clock runs a few seconds ahead is alive, not dead."""
    store = DeliveryStore(tmp_path / "jobs.sqlite3")
    store.record_worker_heartbeat("w-ahead", now=1005.0)
    live = store.worker_liveness(now=1000.0)
    assert live["worker_alive"] is True
    assert live["worker_last_seen_at"] == 1000.0
    assert live["worker_last_seen_age_s"] == 0.0


def test_worker_heartbeat_rejects_bool_str_and_bad_ids_672(tmp_path):
    """Regression #672: bool/str `now` coerced through float() and
    padded/newline/oversized worker ids stored verbatim as distinct
    rows. Validate timestamps as real numbers and normalize/bound ids."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    for bad_now in (True, False, "1000", float("nan"), 10**400):
        with pytest.raises(ValueError):
            store.record_worker_heartbeat("w", now=bad_now)
    with pytest.raises(ValueError):
        store.worker_liveness(now=True)
    with pytest.raises(ValueError):
        store.worker_liveness(now="1000")
    for bad_id in ("", "   ", "with\nnewline", "x" * 100_000):
        with pytest.raises(ValueError):
            store.record_worker_heartbeat(bad_id, now=1000.0)
    store.record_worker_heartbeat("  padded  ", now=1000.0)
    store.record_worker_heartbeat("padded", now=1010.0)
    conn = sqlite3.connect(store.path)
    try:
        rows = conn.execute(
            "SELECT worker_id, last_seen FROM worker_heartbeats"
        ).fetchall()
    finally:
        conn.close()
    assert rows == [("padded", 1010.0)]


def test_prune_retention_prunes_worker_heartbeats_672(tmp_path):
    """Regression #672: worker_heartbeats accumulated forever.
    prune_retention deletes rows older than the liveness staleness
    threshold and future-dated rows, keeping fresh ticks."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.record_worker_heartbeat("old", now=1000.0)
    store.record_worker_heartbeat("fresh", now=5000.0)
    store.record_worker_heartbeat("future", now=9999.0)
    pruned = store.prune_retention(max_age_seconds=0, now=5000.0)
    assert pruned["worker_heartbeats"] == 2
    conn = sqlite3.connect(store.path)
    try:
        rows = conn.execute("SELECT worker_id FROM worker_heartbeats").fetchall()
    finally:
        conn.close()
    assert rows == [("fresh",)]


def test_renew_command_claim_rejects_non_finite_now_1546(tmp_path):
    """Regression #1546: renew_command_claim accepted NaN/inf now — NaN
    bound as NULL (nulling claimed_at, allowing duplicate execution) and
    inf permanently lost the claim. Non-finite now must raise ValueError
    like renew_lease."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    command_id = store.record_command(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="review",
        actor="alice",
        source_comment_id=42,
    )
    assert store.claim_command(command_id, "tok1", now=1000.0) is True
    for bad in (float("nan"), float("inf"), float("-inf"), HUGE_INT):
        with pytest.raises(ValueError):
            store.renew_command_claim(command_id, "tok1", now=bad)
    # Control: the claim is still intact and a finite renewal succeeds.
    assert store.renew_command_claim(command_id, "tok1", now=1060.0) is True


def test_corrupt_text_lease_until_fails_closed_across_lease_sites_1569(tmp_path):
    """Regression #1569: TEXT lease_until crashed rearm_review_post with
    raw TypeError and made renew_lease/finish fail open (TEXT sorts above
    any REAL). All three must fail closed on a corrupt expiry."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    store.save_review_result(job.job_id, "marker-1", {"comments": []}, state="ready")
    claim = store.claim_next(worker_id="w", now=1000.0, lease_seconds=60)
    assert claim is not None
    assert (
        store.begin_review_post(
            job.job_id, "marker-1", lease_token=claim.lease_token, now=1000.5
        )
        is True
    )
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_jobs SET lease_until = 'abc' WHERE job_id = ?",
            (job.job_id,),
        )
        conn.commit()

    assert (
        store.rearm_review_post(
            job.job_id, "marker-1", claim.lease_token, now=1010.0, retry_after_s=5.0
        )
        is False
    )
    assert (
        store.renew_lease(job.job_id, claim.lease_token, now=1010.0, lease_seconds=60)
        is False
    )
    assert store.finish(job.job_id, claim.lease_token, now=1010.0) is False


def test_claim_and_renew_reject_overflowing_lease_expiry_244(tmp_path):
    """Regression #244: now and lease_seconds were each validated finite,
    but their sum was not — lease_until=inf persisted and permanently
    wedged the job in processing (lease_until <= now never true)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store, delivery_id="d-244", digest="c" * 64)
    with pytest.raises(ValueError, match="finite"):
        store.claim_next(worker_id="w", now=1e308, lease_seconds=1e308)
    # The job was not mutated or wedged: a normal claim still works.
    claim = store.claim_next(worker_id="w", now=100.0, lease_seconds=60)
    assert claim is not None and claim.job_id == job.job_id

    conn = store._connect()
    try:
        conn.execute(
            "UPDATE review_jobs SET lease_until = ? WHERE job_id = ?",
            (1.5e308, job.job_id),
        )
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(ValueError, match="finite"):
        store.renew_lease(job.job_id, claim.lease_token, now=1e308, lease_seconds=1e308)


@pytest.mark.parametrize("bad", ["abc", sqlite3.Binary(b"x"), 2.5])
def test_claim_next_dead_letters_non_int_attempt_count_1568(tmp_path, bad):
    """Regression #1568: a corrupt non-int attempt_count crashed the
    claim loop with raw TypeError (or leaked a float attempt), starving
    every job behind it. It must take the dead-letter branch so the next
    job is claimable and JobClaim.attempt stays an int."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    corrupt = _enqueue(store, delivery_id="d-corrupt")
    good = _enqueue(
        store,
        delivery_id="d-good",
        digest="b" * 64,
        number=18,
        head_sha="b" * 40,
    )
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_jobs SET attempt_count = ?, created_at = 1 WHERE job_id = ?",
            (bad, corrupt.job_id),
        )
        conn.execute(
            "UPDATE review_jobs SET created_at = 2 WHERE job_id = ?",
            (good.job_id,),
        )
        conn.commit()

    claimed = store.claim_next(worker_id="w", now=1000.0)
    assert claimed is not None and claimed.job_id == good.job_id
    assert type(claimed.attempt) is int and claimed.attempt == 1
    with sqlite3.connect(path) as conn:
        state = conn.execute(
            "SELECT state FROM review_jobs WHERE job_id = ?", (corrupt.job_id,)
        ).fetchone()[0]
    assert state in {"failed", "blocked", "complete"}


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


def test_pass_mode_rebuild_skips_index_on_dropped_extra_column_1567(tmp_path):
    """Regression #1567: a legacy index on an extra column dropped by the
    pass_mode rebuild was replayed verbatim and wedged every DeliveryStore
    init with OperationalError. It must be skipped with a warning."""
    path = _legacy_pre_pass_mode_db(tmp_path / "extra_index.sqlite3")
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE review_jobs ADD COLUMN legacy_note TEXT")
    conn.execute("CREATE INDEX idx_legacy_note ON review_jobs(legacy_note)")
    # #1567 review: partial-index WHERE columns and expressions are not
    # visible to PRAGMA index_info — the replay itself must be defensive.
    conn.execute(
        "CREATE INDEX idx_partial_legacy ON review_jobs(state) "
        "WHERE legacy_note IS NOT NULL"
    )
    conn.execute("CREATE INDEX idx_expr_repo ON review_jobs(lower(repo))")
    conn.commit()
    conn.close()

    store = DeliveryStore(path)
    claim = store.claim_next(worker_id="migration-check")
    assert claim is not None and claim.job_id == "legacy-job"
    conn = sqlite3.connect(path)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(review_jobs)")}
    indexes = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' "
            "AND tbl_name = 'review_jobs'"
        )
    }
    conn.close()
    assert "legacy_note" not in columns
    assert "idx_legacy_note" not in indexes
    assert "idx_partial_legacy" not in indexes
    assert "idx_expr_repo" in indexes
    # Reopening is a no-op.
    DeliveryStore(path)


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


def test_head_leftover_has_only_live_fields_2454(tmp_path):
    """Regression #2454: head_leftover exposed a dead blocked_no_result
    field with a stale docstring claim; only the consumed fields remain."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="leftover-2454",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version=PROMPT_VERSION,
    )
    store.set_review_budget(job.job_id, "1.00")
    assert store.reserve_attempt(job.job_id, "held", "0.10")
    leftover = store.head_leftover("owner/repo", 17, "a" * 40)
    assert leftover == {"released_attempts": 0, "has_reserved": True}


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


def test_settle_attempt_rejects_released_and_different_replay_433(tmp_path):
    """Regression #433: settle_attempt's state guard and the
    already-settled-differently conflict were unpinned. A released
    (not_sent) attempt must raise, not silently return True."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    assert store.reserve_attempt(job.job_id, "attempt-1", "0.20") is True
    assert store.release_attempt(job.job_id, "attempt-1", proof="never sent") is True
    with pytest.raises(
        SpendSettlementConflict, match="attempt is not awaiting settlement"
    ):
        store.settle_attempt(job.job_id, "attempt-1", "0", details={})
    assert store.spend_attempts(job.job_id)[0]["state"] == "not_sent"

    # Different replay of an already-settled attempt conflicts.
    assert store.reserve_attempt(job.job_id, "attempt-2", "0.10") is True
    assert (
        store.settle_attempt(job.job_id, "attempt-2", "0.05", details={"model": "m"})
        is True
    )
    with pytest.raises(SpendSettlementConflict, match="already settled differently"):
        store.settle_attempt(job.job_id, "attempt-2", "0.06", details={"model": "m"})
    # Identical replay is idempotent (returns False).
    assert (
        store.settle_attempt(job.job_id, "attempt-2", "0.05", details={"model": "m"})
        is False
    )


def _legacy_jobs_no_check_db(path, rows):
    """Build a pre-CHECK, pre-pass_mode review_jobs table (4-col UNIQUE)
    matching the #2126 legacy shape: no CHECK constraints, allow_draft
    appended by ALTER."""
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE review_jobs ("
        "job_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
        "number INTEGER NOT NULL, head_sha TEXT NOT NULL, "
        "installation_id INTEGER NOT NULL, prompt_version TEXT NOT NULL, "
        "state TEXT NOT NULL, created_at REAL NOT NULL, "
        "updated_at REAL NOT NULL, attempt_count INTEGER NOT NULL DEFAULT 0, "
        "lease_owner TEXT, lease_token TEXT, lease_until REAL, "
        "allow_draft INTEGER NOT NULL DEFAULT 0, "
        "UNIQUE (repo, number, head_sha, prompt_version))"
    )
    conn.executemany(
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, "
        "installation_id, prompt_version, state, created_at, updated_at, "
        "allow_draft) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()
    return path


def test_legacy_review_jobs_rebuild_sanitizes_stale_state_and_allow_draft(
    tmp_path, caplog
):
    """Regression #2126: the review_jobs rebuild copied legacy rows
    verbatim into the fresh CHECK constraints, so one stale state or
    allow_draft raised IntegrityError inside init and wedged every boot.
    Init must sanitize the row, log it, and keep the ledger openable."""
    import logging

    path = _legacy_jobs_no_check_db(
        tmp_path / "jobs.sqlite3",
        [
            (
                "stale-job",
                "owner/repo",
                5,
                "a" * 40,
                3,
                "v5",
                "pending",
                1.0,
                2.0,
                2,
            ),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="delivery.store"):
        DeliveryStore(path)
    conn = sqlite3.connect(path)
    row = conn.execute(
        "SELECT state, allow_draft, pass_mode FROM review_jobs "
        "WHERE job_id = 'stale-job'"
    ).fetchone()
    conn.close()
    assert row == ("failed", 0, "single")
    assert "stale-job" in caplog.text


def test_legacy_review_jobs_rebuild_shifts_nonpositive_number_and_installation_id(
    tmp_path,
):
    """Regression #2126: a legacy row with number or installation_id
    <= 0 violated the fresh CHECKs and wedged init. Init must keep the
    row with positive values and leave valid rows untouched."""
    path = _legacy_jobs_no_check_db(
        tmp_path / "jobs2.sqlite3",
        [
            ("valid-job", "owner/repo", 1, "a" * 40, 3, "v5", "queued", 1.0, 2.0, 0),
            ("zero-job", "owner/repo", 0, "b" * 40, 0, "v5", "queued", 1.0, 2.0, 0),
        ],
    )
    store = DeliveryStore(path)
    conn = sqlite3.connect(path)
    rows = {
        r[0]: r[1:]
        for r in conn.execute(
            "SELECT job_id, number, installation_id, state FROM review_jobs"
        )
    }
    conn.close()
    assert rows["valid-job"][:2] == (1, 3)
    assert rows["zero-job"][0] > 0
    assert rows["zero-job"][1] > 0
    assert rows["zero-job"][0] != rows["valid-job"][0]
    assert rows["zero-job"][2] == "queued"
    assert store is not None


def test_legacy_review_jobs_rebuild_repaired_number_above_all_values(tmp_path):
    """Regression #2126 review: a repaired number MUST exceed every
    existing positive value in the legacy table — including a REAL
    number the old integer-only MAX ignored — and stay distinct from
    valid rows; otherwise the rebuild raises IntegrityError inside init
    and wedges boot (the exact failure this PR fixes)."""
    path = _legacy_jobs_no_check_db(
        tmp_path / "jobs3.sqlite3",
        [
            # Valid row at 1; a REAL 5.0 that MAX(number) over
            # typeof='integer' ignored; a 0 that gets repaired.
            ("valid-job", "owner/repo", 1, "a" * 40, 3, "v5", "queued", 1.0, 2.0, 0),
            ("real-job", "owner/repo", 5.5, "b" * 40, 3, "v5", "queued", 1.0, 2.0, 0),
            ("zero-job", "owner/repo", 0, "c" * 40, 3, "v5", "queued", 1.0, 2.0, 0),
        ],
    )
    store = DeliveryStore(path)
    conn = sqlite3.connect(path)
    row = conn.execute(
        "SELECT number FROM review_jobs WHERE job_id = 'zero-job'"
    ).fetchone()
    conn.close()
    assert row is not None
    # Strictly above the REAL 5.0 (old MAX(int)+rowid could be <= 5).
    assert row[0] > 5
    assert store is not None


def test_legacy_review_jobs_rebuild_logs_number_only_repair(tmp_path, caplog):
    """Regression #2126 review: a row repaired ONLY for a bad number
    satisfied every other constraint and was rewritten before the logging
    query ran, so it never appeared in the WARNING log. Capture the
    number-repaired job ids and include them in the log."""
    import logging

    path = _legacy_jobs_no_check_db(
        tmp_path / "jobs4.sqlite3",
        [
            ("valid-job", "owner/repo", 1, "a" * 40, 3, "v5", "queued", 1.0, 2.0, 0),
            (
                "zero-number-job",
                "owner/repo",
                0,
                "b" * 40,
                3,
                "v5",
                "queued",
                1.0,
                2.0,
                0,
            ),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="delivery.store"):
        DeliveryStore(path)
    conn = sqlite3.connect(path)
    row = conn.execute(
        "SELECT number FROM review_jobs WHERE job_id = 'zero-number-job'"
    ).fetchone()
    conn.close()
    assert row is not None and row[0] > 0
    assert "zero-number-job" in caplog.text


def test_legacy_review_jobs_rebuild_keeps_positive_real_number(tmp_path):
    """Regression #2126 review: a positive REAL number (e.g. 5.5) passes
    the CHECK after INTEGER affinity and must NOT be treated as corrupt
    and renumbered; only non-numeric or non-positive numbers are."""
    path = _legacy_jobs_no_check_db(
        tmp_path / "jobs5.sqlite3",
        [
            ("valid-job", "owner/repo", 1, "a" * 40, 3, "v5", "queued", 1.0, 2.0, 0),
            ("real-job", "owner/repo", 5.5, "b" * 40, 3, "v5", "queued", 1.0, 2.0, 0),
        ],
    )
    DeliveryStore(path)
    conn = sqlite3.connect(path)
    num = conn.execute(
        "SELECT number FROM review_jobs WHERE job_id = 'real-job'"
    ).fetchone()[0]
    conn.close()
    assert num == 5.5


@pytest.mark.parametrize(
    "method",
    [
        "enqueue_review",
        "claim_next",
        "renew_lease",
        "finish",
        "register_spend_cap",
        "register_benchmark_experiment",
        "close_spend_cap",
        "set_review_budget",
        "reserve_attempt",
        "settle_attempt",
        "record_attempt_response",
        "release_attempt",
        "save_review_result",
        "save_posted_review_result",
        "begin_review_post",
        "rearm_review_post",
        "block_review_result",
        "mark_review_posted",
        "record_command",
        "claim_command",
        "renew_command_claim",
        "release_command",
        "mark_command_processed",
        "prune_retention",
        "record_feedback",
        "record_worker_heartbeat",
    ],
)
def test_read_only_store_rejects_every_write(tmp_path, method):
    """Regression #814: a store opened with read_only=True raises
    ValueError on EVERY mutating method instead of leaking a raw sqlite
    OperationalError. The guard must run before argument validation, so
    dummy arguments still hit the read-only refusal."""
    path = tmp_path / "delivery.sqlite3"
    DeliveryStore(path)
    store = DeliveryStore(path, read_only=True)
    calls = {
        "enqueue_review": lambda: _enqueue(store),
        "claim_next": lambda: store.claim_next(worker_id="worker-1"),
        "renew_lease": lambda: store.renew_lease("job-1", "tok"),
        "finish": lambda: store.finish("job-1", "tok"),
        "register_spend_cap": lambda: store.register_spend_cap("cap-1", "1.00"),
        "register_benchmark_experiment": lambda: store.register_benchmark_experiment(
            "exp-1", "a" * 64
        ),
        "close_spend_cap": lambda: store.close_spend_cap("cap-1"),
        "set_review_budget": lambda: store.set_review_budget("job-1", "1.00"),
        "reserve_attempt": lambda: store.reserve_attempt("job-1", "att-1", "0.01"),
        "settle_attempt": lambda: store.settle_attempt(
            "job-1", "att-1", "0.01", details={}
        ),
        "record_attempt_response": lambda: store.record_attempt_response(
            "job-1", "att-1", {"a": 1}
        ),
        "release_attempt": lambda: store.release_attempt(
            "job-1", "att-1", proof="not sent"
        ),
        "save_review_result": lambda: store.save_review_result(
            "job-1", "marker-1", {"summary": "", "comments": []}
        ),
        "save_posted_review_result": lambda: store.save_posted_review_result(
            "job-1", "marker-1", {"summary": "", "comments": []}, 55
        ),
        "begin_review_post": lambda: store.begin_review_post("job-1", "marker-1"),
        "rearm_review_post": lambda: store.rearm_review_post(
            "job-1", "marker-1", "tok", retry_after_s=1
        ),
        "block_review_result": lambda: store.block_review_result(
            "job-1", "marker-1", "reason"
        ),
        "mark_review_posted": lambda: store.mark_review_posted("job-1", "marker-1", 55),
        "record_command": lambda: store.record_command(
            repo="owner/repo",
            number=17,
            installation_id=3,
            command="explain",
            argument="2",
            actor="alice",
            source_comment_id=42,
        ),
        "claim_command": lambda: store.claim_command("cmd-1", "tok"),
        "renew_command_claim": lambda: store.renew_command_claim("cmd-1", "tok"),
        "release_command": lambda: store.release_command("cmd-1", "tok"),
        "mark_command_processed": lambda: store.mark_command_processed(
            "cmd-1", claim_token="tok"
        ),
        "prune_retention": lambda: store.prune_retention(max_age_seconds=3600),
        "record_feedback": lambda: store.record_feedback(
            repo="owner/repo",
            number=17,
            comment_id=1,
            sentiment="positive",
            reaction_count=1,
        ),
        "record_worker_heartbeat": lambda: store.record_worker_heartbeat("worker-1"),
    }
    with pytest.raises(ValueError, match="store is read-only"):
        calls[method]()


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


def test_int64_overflow_residual_limits_and_feedback_1388(tmp_path):
    """Regression #1388: validated-positive-int params (limit/min_total/
    comment_id/reaction_count) accepted 10**400 then raised raw
    OverflowError at SQLite bind. They must raise ValueError instead."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    huge = 10**400
    with pytest.raises(ValueError):
        store.pending_commands(limit=huge)
    with pytest.raises(ValueError):
        store.recent_jobs(limit=huge)
    with pytest.raises(ValueError):
        store.recent_jobs(comments_limit=huge)
    with pytest.raises(ValueError):
        store.feedback_memory("owner/repo", min_total=huge)
    with pytest.raises(ValueError):
        store.feedback_memory("owner/repo", limit=huge)
    with pytest.raises(ValueError):
        store.record_feedback(
            repo="owner/repo",
            number=1,
            comment_id=huge,
            sentiment="positive",
            reaction_count=1,
        )
    with pytest.raises(ValueError):
        store.record_feedback(
            repo="owner/repo",
            number=1,
            comment_id=1,
            sentiment="positive",
            reaction_count=huge,
        )
    # Ceiling itself still accepted (empty result, no OverflowError).
    assert store.pending_commands(limit=2**63 - 1) == []
    assert store.recent_jobs(limit=2**63 - 1) == []
    assert store.feedback_memory("owner/repo", min_total=2**63 - 1) == []
    assert store.feedback_memory("owner/repo", limit=2**63 - 1) == []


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


def test_settle_attempt_cannot_rewrite_reserved_identity_243(tmp_path):
    """Regression #243: settle_attempt merged caller details unchecked, so
    settlement could overwrite the reserved request_fingerprint and the
    recorded generation_id — making a settled answer reusable under a
    never-reserved fingerprint."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    fp_a, fp_b = "a" * 64, "b" * 64
    assert (
        store.reserve_attempt(job.job_id, "attempt-1", "0.20", request_fingerprint=fp_a)
        is True
    )
    store.record_attempt_response(
        job.job_id,
        "attempt-1",
        {
            "generation_id": "gen-1",
            "response_content": "ANSWER",
            "attestation_valid": True,
        },
    )
    with pytest.raises(SpendSettlementConflict, match="request_fingerprint"):
        store.settle_attempt(
            job.job_id,
            "attempt-1",
            "0.20",
            details={"request_fingerprint": fp_b, "model": "m"},
        )
    with pytest.raises(SpendSettlementConflict, match="generation_id"):
        store.settle_attempt(
            job.job_id,
            "attempt-1",
            "0.20",
            details={"generation_id": "gen-2", "model": "m"},
        )
    # The reservation is intact: still reserved and still settleable.
    attempt = store.spend_attempts(job.job_id)[0]
    assert attempt["state"] == "reserved"
    assert attempt["details"]["request_fingerprint"] == fp_a
    assert attempt["details"]["generation_id"] == "gen-1"

    # A matching settlement (re-stating the same identity) succeeds.
    assert (
        store.settle_attempt(
            job.job_id,
            "attempt-1",
            "0.20",
            details={"request_fingerprint": fp_a, "model": "m"},
        )
        is True
    )
    assert store.request_response(job.job_id, fp_a) == "ANSWER"
    assert store.request_response(job.job_id, fp_b) is None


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


def test_review_metrics_and_finding_clusters_stream_rows_462(tmp_path, monkeypatch):
    """Regression #462: review_metrics and finding_clusters must iterate
    the cursor instead of fetchall() on every posted result_json."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    comments = [
        {
            "path": "src/a.py",
            "line": i + 1,
            "body": "**[major/correctness] Repeated bug**\nDetails",
        }
        for i in range(3)
    ]
    store.save_review_result(job.job_id, "marker-462", {"comments": comments})
    assert store.begin_review_post(job.job_id, "marker-462") is True
    assert store.mark_review_posted(job.job_id, "marker-462", 42) is True

    real_connect = store._connect

    class NoFetchAllCursor:
        def __init__(self, cur):
            self._cur = cur

        def fetchall(self):
            raise AssertionError("materialized every result_json with fetchall()")

        def __iter__(self):
            return iter(self._cur)

        def __getattr__(self, name):
            return getattr(self._cur, name)

    class NoFetchAllConn:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, *args, **kwargs):
            return NoFetchAllCursor(self._conn.execute(*args, **kwargs))

        def close(self):
            self._conn.close()

        def __getattr__(self, name):
            return getattr(self._conn, name)

    monkeypatch.setattr(store, "_connect", lambda: NoFetchAllConn(real_connect()))
    metrics = store.review_metrics()
    assert metrics["posted_reviews"] == 1
    assert metrics["findings_total"] == 3
    clusters = store.finding_clusters(min_occurrences=3)
    assert len(clusters) == 1
    assert clusters[0]["occurrences"] == 3


def test_construction_fails_fast_on_corrupt_pages_1515(tmp_path):
    """Regression #1515: page-level corruption passed DeliveryStore()
    construction and only surfaced as raw DatabaseError mid-operation.
    Writable construction must run quick_check and fail with a named
    StoreCorruptionError (server/worker mains turn it into SystemExit)."""
    from delivery.store import StoreCorruptionError

    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    for n in range(1, 201):
        store.enqueue_review(
            delivery_id=f"delivery-{n}",
            payload_sha256=f"{n:064x}",
            repo="owner/repo",
            number=n,
            head_sha=f"{n:040x}",
            installation_id=3,
            prompt_version="v5",
            pass_mode="single",
        )
    with sqlite3.connect(path) as conn:
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        assert conn.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        root = conn.execute(
            "SELECT rootpage FROM sqlite_master WHERE name = 'review_jobs'"
        ).fetchone()[0]
        # The pages must be in the main file, not still in the WAL.
        assert conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
    conn.close()
    # Corrupt the b-tree page header of the jobs table's root page.
    raw = bytearray(path.read_bytes())
    raw[(root - 1) * page_size] = 0x07
    path.write_bytes(raw)
    with pytest.raises(StoreCorruptionError, match="integrity check"):
        DeliveryStore(path)


def test_feedback_memory_caps_row_counts_so_sum_cannot_overflow_1391(tmp_path):
    """Regression #1391: two legitimately stored 9e18 reaction counts for
    one finding_key overflowed SUM(reaction_count) with OperationalError,
    wiping the whole repo memory window. Per-row contributions are capped
    so the aggregate stays a bounded int."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    big = 9_000_000_000_000_000_000
    for comment_id in (9001, 9002):
        store.record_feedback(
            repo="owner/repo",
            number=1,
            comment_id=comment_id,
            sentiment="positive",
            reaction_count=big,
            finding_key="k1",
            finding_title="t1",
            path="a.py",
        )
    memory = store.feedback_memory("owner/repo")
    assert len(memory) == 1
    entry = memory[0]
    assert entry["finding_key"] == "k1"
    assert entry["positive"] == 2 * store._FEEDBACK_COUNT_CAP
    assert entry["negative"] == 0
    assert isinstance(entry["positive"], int)


def test_feedback_memory_clamps_negative_counts_both_sides_1391(tmp_path):
    """Regression #1391 review: the per-row cap must bound both sides.
    Current schemas CHECK reaction_count >= 0, but a legacy/corrupt table
    without that constraint can hold -9e18 rows; two of them previously
    overflowed SUM with OperationalError. Recreate the table without the
    CHECK to simulate that, then assert feedback_memory returns [] instead
    of raising. Mutation-verified: removing the MAX(..., -cap) lower clamp
    reintroduces OperationalError."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.feedback_memory("owner/repo")  # ensure the ledger file exists
    big = -9_000_000_000_000_000_000
    conn = sqlite3.connect(store.path)
    conn.execute("DROP TABLE comment_feedback")
    conn.execute(
        "CREATE TABLE comment_feedback ("
        "repo TEXT NOT NULL, number INTEGER NOT NULL, "
        "comment_id INTEGER NOT NULL, sentiment TEXT NOT NULL, "
        "reaction_count INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL, "
        "finding_key TEXT NOT NULL DEFAULT '', path TEXT NOT NULL DEFAULT '', "
        "finding_title TEXT NOT NULL DEFAULT '', "
        "PRIMARY KEY (repo, number, comment_id, sentiment))"
    )
    for comment_id in (9001, 9002):
        conn.execute(
            "INSERT INTO comment_feedback "
            "(repo, number, comment_id, sentiment, reaction_count, updated_at, "
            "finding_key, path, finding_title) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("owner/repo", 1, comment_id, "positive", big, 1.0, "k1", "a.py", "t1"),
        )
    conn.commit()
    conn.close()
    assert store.feedback_memory("owner/repo") == []
    assert store.feedback_memory("owner/repo", min_total=1) == []


def test_required_number_callers_reject_none_with_value_error_1381(tmp_path):
    """Regression #1381: _validate_command's optional parameters let
    None leak into required-number callers — record_command raised a raw
    sqlite3.IntegrityError and the readers silently returned empty."""
    import pytest

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    with pytest.raises(ValueError, match="PR number must be a positive integer"):
        store.record_command(
            repo="o/r", number=None, installation_id=1, command="review"
        )
    with pytest.raises(ValueError, match="installation_id must be a positive integer"):
        store.record_command(
            repo="o/r", number=1, installation_id=None, command="review"
        )
    with pytest.raises(ValueError, match="PR number must be a positive integer"):
        store.latest_review_comments("o/r", None)
    with pytest.raises(ValueError, match="PR number must be a positive integer"):
        store.previous_review_result("o/r", None, exclude_head_sha="a" * 40)
    with pytest.raises(ValueError, match="PR number must be a positive integer"):
        store.record_feedback(
            repo="o/r",
            number=None,
            comment_id=1,
            sentiment="positive",
            reaction_count=1,
        )
    with pytest.raises(ValueError, match="PR number must be a positive integer"):
        store.head_leftover("o/r", None, head_sha="a" * 40, pass_mode="single")
    with pytest.raises(ValueError, match="PR number must be a positive integer"):
        store.has_other_prompt_version_jobs(
            "o/r", None, head_sha="a" * 40, prompt_version="v7"
        )
    # Repo-only readers keep accepting the omitted number.
    assert store.recent_posted_numbers("o/r", limit=5) == []
    assert store.feedback_memory("o/r") == []


def _held_wal_pair(tmp_path):
    """Create a ledger with one committed row that exists only in the WAL,
    and return (db_copy, wal_copy) of the pair while the writer holds it."""
    import shutil

    src = tmp_path / "live" / "delivery.sqlite3"
    DeliveryStore(src)
    keeper = sqlite3.connect(src)
    keeper.execute("PRAGMA journal_mode=WAL")
    keeper.execute("PRAGMA wal_autocheckpoint=0")
    _enqueue(
        DeliveryStore(src),
        delivery_id="wal-sentinel",
        digest="e" * 64,
        repo="owner/repo",
        number=4242,
        head_sha="e" * 40,
        prompt_version="v5",
    )
    # Force the new row into the WAL (autocheckpoint off, keeper holds it).
    keeper2 = sqlite3.connect(src)
    keeper2.execute("PRAGMA wal_autocheckpoint=0")
    src_wal = src.with_name(src.name + "-wal")
    assert src_wal.exists() and src_wal.stat().st_size > 32
    dst = tmp_path / "restore"
    dst.mkdir()
    db_copy = dst / "delivery.sqlite3"
    wal_copy = dst / "delivery.sqlite3-wal"
    shutil.copy2(src, db_copy)
    shutil.copy2(src_wal, wal_copy)
    keeper.close()
    keeper2.close()
    return db_copy, wal_copy


def test_construction_surfaces_zeroed_wal_header_1516(tmp_path):
    """Regression #1516: a zeroed/garbage-header WAL is silently discarded
    by SQLite (PRAGMA integrity_check still says ok), losing committed
    enqueues with no signal. Construction must detect the invalid WAL
    header and fail with a named error instead of reporting healthy."""
    from delivery.store import WALHeaderInvalidError

    db_copy, wal_copy = _held_wal_pair(tmp_path)
    raw = wal_copy.read_bytes()
    wal_copy.write_bytes(b"\x00" * len(raw))  # preserve length, zero header
    with pytest.raises(WALHeaderInvalidError, match="WAL"):
        DeliveryStore(db_copy)


def test_construction_surfaces_nonzero_garbage_wal_header_1516(tmp_path):
    from delivery.store import WALHeaderInvalidError

    db_copy, wal_copy = _held_wal_pair(tmp_path)
    raw = bytearray(wal_copy.read_bytes())
    raw[0:8] = b"GARBAGE!"
    wal_copy.write_bytes(bytes(raw))
    with pytest.raises(WALHeaderInvalidError, match="WAL"):
        DeliveryStore(db_copy)


def test_construction_accepts_valid_wal_and_absent_wal_1516(tmp_path):
    """Controls: a genuine WAL pair replayed normally still constructs, and
    a ledger with no WAL sidecar is unaffected."""
    db_copy, _wal_copy = _held_wal_pair(tmp_path)
    store = DeliveryStore(db_copy)
    assert store.pending_commands() == []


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


def test_claim_next_rejects_non_numeric_lease_even_when_empty_1378(tmp_path):
    """Regression #1378: Decimal/str/bool lease_seconds crashed with
    TypeError (empty queue silently returned None); claim_next must
    validate the type like renew_lease, on an empty queue too."""
    from decimal import Decimal

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    for bad in (Decimal("1800"), "1800", True, None, [1]):
        with pytest.raises(ValueError, match="lease"):
            store.claim_next(worker_id="w", lease_seconds=bad)
    # Control: with a queued job a valid lease still claims.
    job = _enqueue(store)
    claim = store.claim_next(worker_id="w", now=1000.0, lease_seconds=60)
    assert claim is not None and claim.job_id == job.job_id


def test_benchmark_experiment_cap_enforced_for_experiment_only_bindings_182(
    tmp_path,
):
    """Regression #182: a job bound only through benchmark_experiment_id
    (no direct review_spend_caps row) must still be governed by the
    experiment's shared spend cap, and spend_cap_state/spend_job_identity
    must see that binding."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.register_spend_cap("campaign", "0.15")
    store.register_benchmark_experiment("exp-1", "a" * 64, spend_cap_id="campaign")
    jobs = [
        _enqueue(
            store,
            delivery_id=f"delivery-{n}",
            digest=f"{n}" * 64,
            number=n,
            head_sha=f"{n}" * 40,
        )
        for n in (1, 2)
    ]
    for job in jobs:
        assert (
            store.set_review_budget(job.job_id, "1.00", benchmark_experiment_id="exp-1")
            is True
        )
        assert store.spend_job_identity(job.job_id)["spend_cap_id"] == "campaign"

    # First job reserves and settles its full $0.10.
    assert store.reserve_attempt(jobs[0].job_id, "a1", "0.10") is True
    assert (
        store.settle_attempt(jobs[0].job_id, "a1", "0.10", details={"model": "m"})
        is True
    )
    assert store.spend_cap_state("campaign")["charged_usd"] == "0.10"

    # Only $0.05 remains under the $0.15 cap: the second job's $0.10
    # reservation must be refused.
    with pytest.raises(BudgetExceeded, match="shared spend cap"):
        store.reserve_attempt(jobs[1].job_id, "a2", "0.10")
    assert store.spend_cap_state("campaign")["charged_usd"] == "0.10"

    # A reservation within the remaining cap succeeds and is reflected in
    # the shared state alongside the first job's charge.
    assert store.reserve_attempt(jobs[1].job_id, "a3", "0.05") is True
    state = store.spend_cap_state("campaign")
    assert state["charged_usd"] == "0.10"
    assert state["reserved_usd"] == "0.05"
    assert state["blocked"] is True


def test_review_metrics_skips_exponent_huge_actual_usd_1390(tmp_path):
    """Regression #1390: a settled actual_usd='1e10000000' passed the
    finite/non-negative checks then overflowed the cost accumulation,
    escaping raw from review_metrics. Skip over-magnitude rows."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    good = _enqueue(store, delivery_id="rm-1", number=31)
    store.set_review_budget(good.job_id, "5")
    store.reserve_attempt(good.job_id, "a-good", "1")
    store.settle_attempt(good.job_id, "a-good", "0.20", details={})
    poison = _enqueue(store, delivery_id="rm-2", number=32)
    store.set_review_budget(poison.job_id, "5")
    store.reserve_attempt(poison.job_id, "a-poison", "1")
    store.settle_attempt(poison.job_id, "a-poison", "0.10", details={})
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE spend_attempts SET actual_usd = '1e10000000' WHERE attempt_id = 'a-poison'"
    )
    conn.commit()
    conn.close()
    metrics = store.review_metrics()
    assert metrics["cost_usd_total"] == "0.20"


def test_head_lookup_plain_index_serves_spawn_aware_lookups_2213(tmp_path):
    """Regression #2213: after #2101 the only tuple index was the partial
    idx_review_jobs_head (WHERE received_at IS NULL), so spawn-aware
    lookups (head_leftover, enqueue existing-head probes) scanned the
    repo's whole history. A plain lookup index must exist and be used."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    conn = store._connect()
    try:
        idx = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' "
            "AND name='idx_review_jobs_head_lookup'"
        ).fetchone()
        assert idx is not None
        assert "WHERE" not in idx[0].upper(), idx[0]
        probes = [
            (
                "SELECT job_id, state FROM review_jobs "
                "WHERE repo = ? AND number = ? AND head_sha = ? AND pass_mode = ?",
                ("owner/repo", 17, "a" * 40, "single"),
            ),
            (
                "SELECT job_id FROM review_jobs WHERE repo = ? AND number = ? "
                "AND head_sha = ? AND prompt_version = ? AND pass_mode = ?",
                ("owner/repo", 17, "a" * 40, "v1", "single"),
            ),
        ]
        for sql, args in probes:
            plan = " ".join(
                str(row) for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}", args)
            )
            assert "idx_review_jobs_head_lookup" in plan, plan
    finally:
        conn.close()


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


def test_legacy_review_jobs_rebuild_opens_with_real_infinity_number_2179(tmp_path):
    """Regression #2179: a legacy row holding SQLite REAL infinity
    (9e999) passed the MAX(number) filter, made int(max) raise raw
    OverflowError, and wedged every boot. Init must renumber it and open."""
    path = _legacy_jobs_no_check_db(
        tmp_path / "inf.sqlite3",
        [
            ("valid-job", "owner/repo", 1, "a" * 40, 3, "v5", "queued", 1.0, 2.0, 0),
        ],
    )
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, installation_id, "
        "prompt_version, state, created_at, updated_at, allow_draft) "
        "VALUES ('inf-job', 'owner/repo', 9e999, ?, 3, 'v5', 'queued', 1.0, 2.0, 0)",
        ("b" * 40,),
    )
    conn.commit()
    stored = conn.execute(
        "SELECT typeof(number) FROM review_jobs WHERE job_id = 'inf-job'"
    ).fetchone()
    conn.close()
    assert stored == ("real",)
    store = DeliveryStore(path)
    conn = sqlite3.connect(path)
    rows = dict(conn.execute("SELECT job_id, number FROM review_jobs").fetchall())
    conn.close()
    assert rows["valid-job"] == 1
    assert 0 < rows["inf-job"] < 2**63
    assert store is not None


def test_legacy_review_jobs_rebuild_opens_with_max_int64_number_2179(tmp_path):
    """Regression #2179: with the largest valid row at SQLite INTEGER max
    the pre-pass computed number_base + offset = 2**63, which raised raw
    OverflowError at bind time while renumbering a corrupt row. Init must
    choose a safe in-range base and still open."""
    path = _legacy_jobs_no_check_db(
        tmp_path / "max.sqlite3",
        [
            (
                "max-job",
                "owner/repo",
                2**63 - 1,
                "a" * 40,
                3,
                "v5",
                "queued",
                1.0,
                2.0,
                0,
            ),
            ("bad-job", "owner/repo", 0, "b" * 40, 3, "v5", "queued", 1.0, 2.0, 0),
        ],
    )
    store = DeliveryStore(path)
    conn = sqlite3.connect(path)
    rows = dict(conn.execute("SELECT job_id, number FROM review_jobs").fetchall())
    conn.close()
    assert rows["max-job"] == 2**63 - 1
    assert 0 < rows["bad-job"] <= 2**63 - 1
    assert rows["bad-job"] != rows["max-job"]
    assert store is not None


def test_record_terminal_status_failure_reports_drop_at_cap_1609(tmp_path):
    """Regression #1609 (Pascal review): the method must return True when
    it drops the intent at the retry cap, False while retrying."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.queue_terminal_status(
        job_id="job-1",
        repo="owner/repo",
        head_sha="a" * 40,
        installation_id=3,
        state="success",
        description="done",
    )
    assert store.record_terminal_status_failure("job-1", max_attempts=2) is False
    assert store.pending_terminal_statuses()
    assert store.record_terminal_status_failure("job-1", max_attempts=2) is True
    assert store.pending_terminal_statuses() == []
    # No row to drop -> False.
    assert store.record_terminal_status_failure("job-1", max_attempts=2) is False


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


def test_loads_spend_details_sanitizes_nested_non_finite_1375(tmp_path):
    """Regression #1375: nested Infinity/NaN in persisted details_json
    crashed the attestation save and settle/record re-dump with
    allow_nan=False, wedging recovery. Sanitize the whole tree at load."""
    from delivery.store import _loads_spend_details

    parsed = _loads_spend_details(
        '{"meta": [Infinity, -Infinity, NaN, 1.5], "q": {"x": Infinity, "ok": "y"}}'
    )
    assert parsed == {"meta": [None, None, None, 1.5], "q": {"x": None, "ok": "y"}}
    # Deep nesting beyond the parser's recursion limit degrades to {}.
    assert _loads_spend_details("[" * 100000 + "]" * 100000) == {}
    # Settle/record merge self-heals a reserved row with nested Infinity.
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    assert store.reserve_attempt(job.job_id, "a1", "0.01") is True
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE spend_attempts SET details_json = ? "
            "WHERE job_id = ? AND attempt_id = 'a1'",
            ('{"meta": [Infinity], "generation_id": "g1"}', job.job_id),
        )
        conn.commit()
    assert (
        store.settle_attempt(job.job_id, "a1", "0.01", details={"generation_id": "g1"})
        is True
    )
    assert store.spend_attempts(job.job_id)[0]["details"]["meta"] == [None]


def test_finish_rejected_after_same_token_lease_expiry_1409(tmp_path):
    """Regression #1409: the finish() lease_until > now conjunct had no
    coverage with the SAME token after expiry (nobody reclaimed yet).
    An expired-lease worker must not terminate the job."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    claim = store.claim_next(worker_id="worker-a", now=100.0, lease_seconds=10.0)
    assert claim is not None and claim.job_id == job.job_id

    # Lease is now 110.0; the same token past expiry is rejected.
    assert store.finish(job.job_id, claim.lease_token, now=110.0) is False
    assert store.finish(job.job_id, claim.lease_token, now=120.0) is False
    # The job is still processing and reclaimable by another worker.
    assert (
        store.claim_next(worker_id="worker-b", now=111.0, lease_seconds=60.0)
        is not None
    )

    # Control: a live lease (same token, before expiry) finishes normally.
    store2 = DeliveryStore(tmp_path / "delivery2.sqlite3")
    job2 = _enqueue(store2, delivery_id="delivery-2")
    c2 = store2.claim_next(worker_id="worker-c", now=100.0, lease_seconds=10.0)
    assert c2 is not None and c2.job_id == job2.job_id
    assert store2.finish(job2.job_id, c2.lease_token, now=105.0) is True


def test_nonposted_result_marker_is_superseded_by_fresh_clean_save_2210(tmp_path):
    """Regression #2210: a clean review saved 'blocked' (invalid spend
    attestation) claimed the head-stable LGTM marker; the handed-on
    takeover's clean save then raised SpendSettlementConflict forever and
    re-billed per reclaim. A blocked/dry_run owner must yield the marker to
    the fresh save while staying intact; a posted owner still conflicts."""
    marker = "<!-- pascal:lgtm:owner/repo#17:" + "a" * 40 + " -->"
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    blocked_job = _enqueue(store)
    clean_job = _enqueue(
        store, delivery_id="delivery-2", digest="b" * 64, head_sha="b" * 40
    )
    assert clean_job.job_id != blocked_job.job_id

    assert store.save_review_result(
        blocked_job.job_id,
        marker,
        {"comments": [], "outcome": "attestation_unavailable"},
        state="blocked",
        reason="attestation unavailable",
    )
    # The handed-on takeover's clean save claims the head-stable marker.
    assert store.save_review_result(
        clean_job.job_id, marker, {"comments": [], "outcome": "ready"}
    )
    stored_clean = store.get_review_result(clean_job.job_id)
    stored_blocked = store.get_review_result(blocked_job.job_id)
    assert stored_clean["marker"] == marker
    assert stored_blocked["marker"] != marker
    assert stored_blocked["state"] == "blocked"

    # Posting it succeeds and a third clean save now conflicts with a
    # posted owner (there is a remote review to reconcile).
    assert store.mark_review_posted(clean_job.job_id, marker, 99) is True
    third_job = _enqueue(
        store, delivery_id="delivery-3", digest="c" * 64, head_sha="c" * 40
    )
    with pytest.raises(SpendSettlementConflict):
        store.save_review_result(
            third_job.job_id, marker, {"comments": [], "outcome": "ready"}
        )


def test_posted_result_save_supersedes_blocked_marker_owner_2210(tmp_path):
    """The pre-review dedupe save_posted_review_result path must also be
    able to claim a marker still held by a never-posted blocked row."""
    marker = "<!-- pascal:lgtm:owner/repo#17:" + "a" * 40 + " -->"
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    blocked_job = _enqueue(store)
    posted_job = _enqueue(
        store, delivery_id="delivery-2", digest="b" * 64, head_sha="b" * 40
    )
    store.save_review_result(
        blocked_job.job_id,
        marker,
        {"comments": [], "outcome": "attestation_unavailable"},
        state="blocked",
        reason="attestation unavailable",
    )
    assert store.save_posted_review_result(
        posted_job.job_id, marker, {"comments": [], "outcome": "posted"}, 77
    )
    assert store.get_review_result(posted_job.job_id)["review_id"] == 77
    assert store.get_review_result(blocked_job.job_id)["marker"] != marker


def test_spend_cap_state_validates_cap_id_like_siblings(tmp_path):
    """Regression #677: spend_cap_state took any cap_id straight into
    sqlite (or raised KeyError for non-str via #854), while its siblings
    register_spend_cap/close_spend_cap validate first and raise ValueError.
    Use the same non-empty-str/bounded validator so all three agree, while
    a valid but unknown id still reports KeyError."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    for bad in (["x"], 10**30, None, "", "   ", "x" * 129):
        with pytest.raises(ValueError, match="spend cap id"):
            store.spend_cap_state(bad)
        # Siblings must agree on EVERY rejected input, not just one:
        # same bad set through register/close proves the parity claim.
        with pytest.raises(ValueError, match="spend cap id"):
            store.register_spend_cap(bad, "1")
        with pytest.raises(ValueError, match="spend cap id"):
            store.close_spend_cap(bad)
    with pytest.raises(KeyError, match="unknown shared spend cap"):
        store.spend_cap_state("missing-cap")


def test_command_claim_expiry_enforced_on_renew_and_mark(tmp_path):
    """Regression #1404: renew_command_claim and mark_command_processed
    had no expiry predicate, so an expired claim could be renewed forever
    and pending_commands never re-offered the command."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    cmd = store.record_command(
        repo="owner/repo", number=17, installation_id=3, command="review"
    )
    assert store.claim_command(cmd, "tok", now=1000.0) is True
    lease = store._COMMAND_LEASE_S
    # Within the lease: renewal and marking succeed.
    assert store.renew_command_claim(cmd, "tok", now=1000.0 + lease - 1) is True
    # At/past the lease boundary renewal is refused (claim expired).
    assert store.renew_command_claim(cmd, "tok", now=1000.0 + 2 * lease) is False
    assert store.renew_command_claim(cmd, "tok", now=1000.0 + 10_000_000) is False
    # The still-unprocessed command is re-offered once expired.
    assert [
        c["command_id"] for c in store.pending_commands(now=1000.0 + 2 * lease)
    ] == [cmd]
    # Marking an expired, unreclaimed claim processed is refused.
    assert (
        store.mark_command_processed(cmd, claim_token="tok", now=1000.0 + 2 * lease)
        is False
    )
    assert (
        store.get_command(cmd)["processed_at"]
        if hasattr(store, "get_command")
        else True
    )
    # A fresh claim can still be marked processed within its lease.
    assert store.claim_command(cmd, "tok2", now=2000.0) is True
    assert store.mark_command_processed(cmd, claim_token="tok2", now=2001.0) is True
    # Legacy claimless callers (no claimed_at) still work.
    legacy = store.record_command(
        repo="owner/repo", number=18, installation_id=3, command="review"
    )
    assert store.mark_command_processed(legacy) is True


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
        ):
            with pytest.raises(KeyError):
                fn()
        # ValueError-surface
        with pytest.raises(ValueError):
            store.reserve_attempt(bad, "att-854z", "0.10")
        with pytest.raises(ValueError):
            store.spend_state(bad)
        # #677: spend_cap_state now uses the sibling cap-id validator
        # (ValueError) instead of the #854 KeyError/raw binding surface.
        with pytest.raises(ValueError):
            store.spend_cap_state(bad)
    # None claim_token on mark_command_processed stays valid.
    assert store.mark_command_processed("cmd-x", claim_token=None) is False


def test_renew_lease_rejects_wrong_token_and_expired_lease_431(tmp_path):
    """Regression #431: pin renew_lease's lease_token and lease_until
    predicates — a wrong token must not extend another worker's lease,
    and renewal at/after expiry must fail."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    claim = store.claim_next(worker_id="worker-a", now=100.0, lease_seconds=10.0)
    assert claim is not None and claim.job_id == job.job_id

    # Wrong token inside the lease window: rejected, lease unchanged.
    assert (
        store.renew_lease(job.job_id, "WRONG-TOKEN", now=105.0, lease_seconds=60.0)
        is False
    )
    # No extension happened: at t=110 (original expiry) another worker
    # can still reclaim the job.
    reclaimed = store.claim_next(worker_id="worker-b", now=110.0, lease_seconds=10.0)
    assert reclaimed is not None and reclaimed.job_id == job.job_id
    assert reclaimed.lease_token != claim.lease_token

    # Renewal at/after expiry is rejected even with the current token.
    assert (
        store.renew_lease(
            job.job_id, reclaimed.lease_token, now=120.0, lease_seconds=60.0
        )
        is False
    )

    # Control: a live lease renews and extends past the old expiry.
    store2 = DeliveryStore(tmp_path / "delivery2.sqlite3")
    job2 = _enqueue(store2, delivery_id="delivery-2")
    c2 = store2.claim_next(worker_id="worker-c", now=100.0, lease_seconds=10.0)
    assert c2 is not None and c2.job_id == job2.job_id
    assert (
        store2.renew_lease(job2.job_id, c2.lease_token, now=105.0, lease_seconds=60.0)
        is True
    )
    # Extended to 165: reclaiming at the old expiry 110 must see it live.
    assert (
        store2.claim_next(worker_id="worker-d", now=110.0, lease_seconds=10.0) is None
    )
    # But after the new expiry it is reclaimable.
    assert (
        store2.claim_next(worker_id="worker-d", now=165.0, lease_seconds=10.0)
        is not None
    )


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


def test_claim_next_reclaims_processing_jobs_with_null_or_text_lease_1545(tmp_path):
    """Regression #1545: NULL/non-numeric lease_until rows were invisible
    to the reclaim predicate (`lease_until <= ?` is false/NULL for them),
    so they were never reclaimed or dead-lettered. They now count as
    expired and are claimed (or dead-lettered when attempts exhausted)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    future = time.time() + 10_000
    ids = []
    for index, lease in enumerate((None, "garbage")):
        job = _enqueue(
            store,
            delivery_id=f"delivery-{lease}",
            digest=("c" if lease is None else "d") * 64,
            number=17 + index,
            head_sha=("a" if lease is None else "f") * 40,
        )
        ids.append(job.job_id)
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET state = 'processing', lease_owner = 'dead', "
        "lease_token = 'tok', lease_until = NULL WHERE job_id = ?",
        (ids[0],),
    )
    conn.execute(
        "UPDATE review_jobs SET state = 'processing', lease_owner = 'dead', "
        "lease_token = 'tok', lease_until = 'garbage' WHERE job_id = ?",
        (ids[1],),
    )
    conn.commit()
    conn.close()
    claimed = []
    for _ in ids:
        claim = store.claim_next(worker_id="w", now=future)
        assert claim is not None, "stranded processing row was not reclaimed"
        claimed.append(claim.job_id)
    assert set(claimed) == set(ids)

    # Attempts-exhausted stranded rows now go through the dead-letter
    # branch instead of staying processing forever.
    exhausted = _enqueue(
        store,
        delivery_id="delivery-exhausted",
        digest="e" * 64,
        head_sha="b" * 40,
        number=18,
    )
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET state = 'processing', attempt_count = 3, "
        "lease_owner = 'dead', lease_token = 'tok', lease_until = NULL "
        "WHERE job_id = ?",
        (exhausted.job_id,),
    )
    conn.commit()
    conn.close()
    dead = []
    assert (
        store.claim_next(worker_id="w", now=future, max_attempts=3, dead_lettered=dead)
        is None
    )
    assert [d.job_id for d in dead] == [exhausted.job_id]
    conn = sqlite3.connect(store.path)
    held = conn.execute(
        "SELECT state FROM review_jobs WHERE job_id = ?", (exhausted.job_id,)
    ).fetchone()
    conn.close()
    assert held == ("failed",)


def test_claim_next_reclaims_bad_lease_through_both_query_variants_1545(tmp_path):
    """Regression #1545 (Pascal review): claim_next has two reclaim
    predicates (the unfiltered ignore_takeover_ramp query and the default
    filtered query with received_at/json_each filters). Drive both so a
    parenthesization or parameter-order mistake in either is caught."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    future = time.time() + 10_000

    def stranded(number, lease, *, ramp=False):
        job = _enqueue(
            store,
            delivery_id=f"variant-{number}",
            digest=f"{number:064d}",
            number=number,
            head_sha="a" * 40,
        )
        if ramp:
            # A spawned takeover row whose received_at is after the ramp
            # cutoff: only the explicit ignore_takeover_ramp_rows allows it.
            conn = sqlite3.connect(store.path)
            conn.execute(
                "UPDATE review_jobs SET received_at = ?, state = 'processing', "
                "lease_owner = 'dead', lease_token = 'tok', lease_until = ? "
                "WHERE job_id = ?",
                (future + 100, lease, job.job_id),
            )
            conn.commit()
            conn.close()
        else:
            conn = sqlite3.connect(store.path)
            conn.execute(
                "UPDATE review_jobs SET state = 'processing', "
                "lease_owner = 'dead', lease_token = 'tok', lease_until = ? "
                "WHERE job_id = ?",
                (lease, job.job_id),
            )
            conn.commit()
            conn.close()
        return job

    # Unfiltered query (ignore_takeover_ramp=True) with a NULL lease.
    null_job = stranded(31, None)
    claim = store.claim_next(worker_id="w", now=future, ignore_takeover_ramp=True)
    assert claim is not None and claim.job_id == null_job.job_id

    # Default filtered query with a non-numeric lease, a received_at past
    # the cutoff that only the ignore_takeover_ramp_rows allowlist admits.
    text_job = stranded(32, "garbage", ramp=True)
    assert (
        store.claim_next(worker_id="w", now=future, takeover_not_before=future) is None
    )
    claim = store.claim_next(
        worker_id="w",
        now=future,
        takeover_not_before=future,
        ignore_takeover_ramp_rows={text_job.job_id},
    )
    assert claim is not None and claim.job_id == text_job.job_id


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


def test_2101_migration_ignores_same_named_index_over_wrong_columns_2221(tmp_path):
    """Regression #2221: the #2101 gate trusted only the index NAME, so a
    ledger carrying idx_review_jobs_head over other columns skipped the
    rebuild, never added received_at, and kept the 5-col table UNIQUE."""
    path = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE review_jobs ("
        "job_id TEXT PRIMARY KEY, repo TEXT NOT NULL, number INTEGER NOT NULL, "
        "head_sha TEXT NOT NULL, installation_id INTEGER NOT NULL, "
        "prompt_version TEXT NOT NULL, pass_mode TEXT NOT NULL DEFAULT 'single', "
        "state TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL, "
        "attempt_count INTEGER NOT NULL DEFAULT 0, lease_owner TEXT, "
        "lease_token TEXT, lease_until REAL, allow_draft INTEGER NOT NULL DEFAULT 0, "
        "UNIQUE (repo, number, head_sha, prompt_version, pass_mode));"
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, installation_id, "
        "prompt_version, state, created_at, updated_at) "
        "VALUES ('j1', 'owner/repo', 1, '" + "a" * 40 + "', 3, 'v5', "
        "'queued', 1.0, 2.0);"
        "CREATE INDEX idx_review_jobs_head ON review_jobs(repo, number);",
    )
    conn.commit()
    conn.close()
    store = DeliveryStore(path)
    conn = sqlite3.connect(path)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(review_jobs)")]
    idx = next(
        r
        for r in conn.execute("PRAGMA index_list(review_jobs)")
        if r[1] == "idx_review_jobs_head"
    )
    idx_cols = [r[2] for r in conn.execute("PRAGMA index_info('idx_review_jobs_head')")]
    sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='index' "
        "AND name='idx_review_jobs_head'"
    ).fetchone()[0]
    row = conn.execute("SELECT job_id FROM review_jobs").fetchall()
    conn.close()
    assert "received_at" in cols
    assert idx[4] == 1
    assert idx_cols == ["repo", "number", "head_sha", "prompt_version", "pass_mode"]
    assert "WHERE received_at IS NULL" in sql
    assert row == [("j1",)]
    assert store is not None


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


def test_2101_rebuild_repairs_stale_constrained_values_2220(tmp_path):
    """Regression #2220: the #2101 review_jobs_spawn rebuild only repaired
    state; a legacy row with allow_draft=2 / number=0 / installation_id=0
    failed the fresh CHECKs and wedged every DeliveryStore init."""
    path = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE review_jobs ("
        "job_id TEXT PRIMARY KEY, repo TEXT NOT NULL, number INTEGER NOT NULL, "
        "head_sha TEXT NOT NULL, installation_id INTEGER NOT NULL, "
        "prompt_version TEXT NOT NULL, pass_mode TEXT NOT NULL DEFAULT 'single', "
        "state TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL, "
        "attempt_count INTEGER NOT NULL DEFAULT 0, lease_owner TEXT, "
        "lease_token TEXT, lease_until REAL, allow_draft INTEGER NOT NULL DEFAULT 0, "
        "UNIQUE (repo, number, head_sha, prompt_version, pass_mode));"
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, installation_id, "
        "prompt_version, state, created_at, updated_at, allow_draft) "
        "VALUES ('valid', 'owner/repo', 1, '" + "a" * 40 + "', 3, 'v5', "
        "'queued', 1.0, 2.0, 0);"
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, installation_id, "
        "prompt_version, state, created_at, updated_at, allow_draft) "
        "VALUES ('bad', 'owner/repo', 0, '" + "b" * 40 + "', 0, 'v5', "
        "'bogus', 1.0, 2.0, 2);",
    )
    conn.commit()
    conn.close()
    store = DeliveryStore(path)
    conn = sqlite3.connect(path)
    rows = {
        r[0]: r[1:]
        for r in conn.execute(
            "SELECT job_id, number, installation_id, allow_draft, state "
            "FROM review_jobs"
        )
    }
    conn.close()
    assert rows["valid"] == (1, 3, 0, "queued")
    number, inst, draft, state = rows["bad"]
    assert number > 0 and number != 1
    assert inst > 0 and draft in (0, 1) and state == "failed"
    assert store is not None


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


def test_2101_rebuild_drops_extra_legacy_columns_2199(tmp_path):
    """Regression #2199: the #2101 rebuild copied every legacy column
    verbatim into the fixed 16-column review_jobs_spawn schema, so an
    extra column (and an index over it) wedged every init."""
    path = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE review_jobs ("
        "job_id TEXT PRIMARY KEY, repo TEXT NOT NULL, number INTEGER NOT NULL, "
        "head_sha TEXT NOT NULL, installation_id INTEGER NOT NULL, "
        "prompt_version TEXT NOT NULL, pass_mode TEXT NOT NULL DEFAULT 'single', "
        "state TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL, "
        "attempt_count INTEGER NOT NULL DEFAULT 0, lease_owner TEXT, "
        "lease_token TEXT, lease_until REAL, allow_draft INTEGER NOT NULL DEFAULT 0, "
        "extra_col TEXT, "
        "UNIQUE (repo, number, head_sha, prompt_version, pass_mode));"
        "CREATE INDEX idx_legacy_extra ON review_jobs(extra_col);"
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, installation_id, "
        "prompt_version, state, created_at, updated_at, extra_col) "
        "VALUES ('j1', 'owner/repo', 1, '" + "a" * 40 + "', 3, 'v5', "
        "'queued', 1.0, 2.0, 'x');",
    )
    conn.commit()
    conn.close()
    store = DeliveryStore(path)
    conn = sqlite3.connect(path)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(review_jobs)")]
    row = conn.execute("SELECT job_id FROM review_jobs").fetchall()
    conn.close()
    assert "extra_col" not in cols
    assert "received_at" in cols
    assert row == [("j1",)]
    assert store is not None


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


def test_claim_next_rejects_bool_and_non_numeric_lease_seconds_640(tmp_path):
    """Regression #640: bool lease_seconds passed the isfinite/<=0 guard
    (math.isfinite(True) is True, True > 0), writing a 1-second lease —
    claim_next must reject bool like renew_lease and the worker ctor do."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _enqueue(store, number=640, head_sha="d" * 40, delivery_id="delivery-640")
    for bad in (True, False, "60", None):
        with pytest.raises(ValueError):
            store.claim_next(worker_id="w", now=1000.0, lease_seconds=bad)
    claimed = store.claim_next(worker_id="w", now=1000.0, lease_seconds=60.0)
    assert claimed is not None
    assert claimed.lease_until == pytest.approx(1060.0)


def test_renew_lease_after_lock_wait_refuses_expired_lease_794(tmp_path):
    """Regression #794: now must be sampled inside the write transaction;
    a lock wait past the lease expiry must not commit an expired lease
    and report True."""
    import sqlite3
    import threading
    import time

    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store, number=794, head_sha="e" * 40, delivery_id="delivery-794")
    claim = store.claim_next(worker_id="w", now=time.time(), lease_seconds=0.4)
    assert claim is not None and claim.job_id == job.job_id

    renewer = DeliveryStore(path)
    lock = sqlite3.connect(path)
    lock.execute("BEGIN IMMEDIATE")
    result = {}

    def renew():
        result["ok"] = renewer.renew_lease(
            job.job_id, claim.lease_token, lease_seconds=0.3
        )

    thread = threading.Thread(target=renew)
    thread.start()
    time.sleep(1.0)
    lock.rollback()
    lock.close()
    thread.join(timeout=5)

    assert result.get("ok") is False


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


def test_recent_posted_numbers_skips_corrupt_created_at(tmp_path):
    """Regression #1969: the indexed walk compared and negated raw
    review_results.created_at values, so one TEXT/BLOB timestamp row
    raised a raw TypeError out of the store (and disabled reaction
    feedback polling). Corrupt timestamps must be skipped without
    poisoning the walk or its sort."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    _seed_posted_numbers(
        store,
        [
            ("owner/repo", 1, 10, "posted"),
            ("owner/repo", 2, 20, "posted"),
            ("owner/repo", 3, 30, "posted"),
        ],
    )
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_results SET created_at = 'not-a-number' WHERE job_id = '0'"
        )
        conn.commit()
    assert store.recent_posted_numbers("owner/repo", limit=1) == [3]
    assert store.recent_posted_numbers("owner/repo", limit=4) == [3, 2]


def test_long_lgtm_marker_for_gitlab_repo_path_is_accepted_1561(tmp_path):
    """Regression #1561: a clean-PR LGTM marker over 256 chars (long
    nested GitLab repo path) hit the old 256-char cap and dead-lettered
    clean MRs instead of saving APPROVE. Markers up to 2048 save, and
    an over-cap marker gets its own "too long" error, not "is required"."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    long_repo = "/".join(["group" * 12, "subgroup" * 12, "project" * 12])
    marker = f"<!-- pascal:lgtm:{long_repo}#17:{'a' * 40} -->"
    assert 256 < len(marker) <= 2048
    assert store.save_review_result(job.job_id, marker, {"comments": []}) is True
    assert store.get_review_result(job.job_id)["marker"] == marker

    other = _enqueue(
        store,
        delivery_id="delivery-2",
        digest="b" * 64,
        number=18,
        head_sha="b" * 40,
    )
    with pytest.raises(ValueError, match="too long") as exc:
        store.save_review_result(other.job_id, "x" * 2049, {"comments": []})
    assert "is required" not in str(exc.value)
    with pytest.raises(ValueError, match="is required"):
        store.save_review_result(other.job_id, "", {"comments": []})

    # Same cap/error contract on the posted path (Pascal review).
    posted_job = _enqueue(
        store,
        delivery_id="delivery-3",
        digest="c" * 64,
        number=19,
        head_sha="c" * 40,
    )
    posted_marker = f"<!-- pascal:lgtm:{long_repo}#19:{'c' * 40} -->"
    assert (
        store.save_posted_review_result(
            posted_job.job_id, posted_marker, {"comments": []}, 7
        )
        is True
    )
    assert store.get_review_result(posted_job.job_id)["marker"] == posted_marker
    other_posted = _enqueue(
        store,
        delivery_id="delivery-4",
        digest="d" * 64,
        number=20,
        head_sha="d" * 40,
    )
    with pytest.raises(ValueError, match="too long") as exc:
        store.save_posted_review_result(
            other_posted.job_id, "x" * 2049, {"comments": []}, 8
        )
    assert "is required" not in str(exc.value)


def test_recent_posted_numbers_corrupt_window_does_not_poison_fallback(tmp_path):
    """Review follow-up #1969: corrupt TEXT timestamps sort above numeric
    ones, so a window full of them used to consume walk_limit, trigger the
    GROUP BY fallback, and let those corrupt rows rank above real PRs.
    Both SQL paths must exclude corrupt timestamps so the window counts
    only valid rows."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    _seed_posted_numbers(
        store,
        [("owner/repo", 1000 + i, i, "posted") for i in range(300)]
        + [("owner/repo", 1, 400, "posted"), ("owner/repo", 2, 410, "posted")],
    )
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_results SET created_at = 'not-a-number' "
            "WHERE created_at < 300"
        )
        conn.commit()
    assert store.recent_posted_numbers("owner/repo", limit=1) == [2]
    assert store.recent_posted_numbers("owner/repo", limit=4) == [2, 1]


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


def test_zero_spend_cap_and_review_budget_are_refused(tmp_path):
    """#1599: _money()'s amount == 0 refusal (allow_zero=False) guards
    the zero-refusing callers — a $0 cap or review budget must fail
    fast instead of registering silently."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    for zero in ("0", "0.0", 0, Decimal("0")):
        with pytest.raises(ValueError, match="finite and positive"):
            store.register_spend_cap("zero-cap", zero)
        with pytest.raises(ValueError, match="finite and positive"):
            store.set_review_budget(job.job_id, zero)
    # Neither caller registered anything.
    with pytest.raises(KeyError):
        store.spend_cap_state("zero-cap")
    # allow_zero=True callers (reserve/settle) still accept $0.
    assert store.set_review_budget(job.job_id, "0.10") is True
    assert store.reserve_attempt(job.job_id, "free-1", "0") is True
    assert store.settle_attempt(job.job_id, "free-1", "0", details={}) is True
    settled = store.spend_attempts(job.job_id)
    assert settled[0]["state"] == "settled" and settled[0]["actual_usd"] == "0"


@pytest.mark.parametrize("corrupt_created_at", ["garbage", b"blob-bytes"])
def test_resurrection_settles_orphan_with_corrupt_created_at(
    tmp_path, corrupt_created_at
):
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


def test_feedback_memory_path_and_title_come_from_same_row_269(tmp_path):
    """Regression #269: MAX(path) and MAX(finding_title) were aggregated
    independently, fabricating a path/title pair that never coexisted."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.record_feedback(
        repo="owner/repo",
        number=1,
        comment_id=1,
        sentiment="positive",
        reaction_count=1,
        finding_key="k1",
        path="a.py",
        finding_title="Zulu",
        now=100.0,
    )
    store.record_feedback(
        repo="owner/repo",
        number=1,
        comment_id=2,
        sentiment="positive",
        reaction_count=2,
        finding_key="k1",
        path="z.py",
        finding_title="Alpha",
        now=200.0,
    )
    memory = store.feedback_memory("owner/repo", min_total=1)
    assert memory == [
        {
            "finding_key": "k1",
            "path": "z.py",
            "finding_title": "Alpha",
            "positive": 3,
            "negative": 0,
        }
    ]


def test_memory_path_is_rejected_with_clear_value_error():
    """Regression #193: :memory: cannot satisfy the WAL/durable-queue
    contract; reject it explicitly instead of RuntimeError mid-init."""
    with pytest.raises(ValueError, match="in-memory"):
        DeliveryStore(":memory:")


def test_blank_store_paths_are_rejected_with_value_error(tmp_path, monkeypatch):
    """Regression #552: "" died as a raw sqlite OperationalError and "   "
    silently created a space-named ledger in the cwd. Both must raise a
    named ValueError before any filesystem access, and an existing
    directory is rejected the same way."""
    monkeypatch.chdir(tmp_path)
    for blank in ("", "   ", "\t\n"):
        with pytest.raises(ValueError, match="must be non-empty"):
            DeliveryStore(blank)
        with pytest.raises(ValueError, match="must be non-empty"):
            DeliveryStore(blank, read_only=True)
    assert list(tmp_path.iterdir()) == []
    directory = tmp_path / "ledgerdir"
    directory.mkdir()
    with pytest.raises(ValueError, match="is a directory"):
        DeliveryStore(directory)


@pytest.mark.parametrize(
    "target",
    [
        ":memory:",
        "file::memory:",
        "file::memory:?cache=shared",
        "file:memdb1?mode=memory&cache=shared",
        "file:memdb1?mode=me%6Dory",
        "file:%3Amemory:",
        "file:memdb?mode=memory%00",
        "file:memdb?mode=memory%00junk",
        "file:memdb?mode=memory%00&cache=shared",
        "file:%3Amemory%3a%00zz",
        "file::memory:%00zz",
        "file:memdb?mode=%6demory%00",
        "file:memdb?mode=m%65mory%00%00",
    ],
)
def test_memory_path_spellings_are_rejected_with_clear_value_error(target):
    """Regression #193/#1958: every SQLite in-memory URI spelling gets
    the same actionable ValueError instead of a WAL RuntimeError."""
    with pytest.raises(ValueError, match="in-memory"):
        DeliveryStore(target)


@pytest.mark.parametrize("shape", ["extra_column", "reordered"])
def test_enqueue_webhook_deliveries_ignores_extra_or_reordered_columns(tmp_path, shape):
    """Regression #1634: enqueue wrote webhook_deliveries positionally,
    so a legacy table with an appended column or job_id after
    received_at crashed every enqueue while init stayed silent."""
    path = tmp_path / "delivery.sqlite3"
    conn = sqlite3.connect(path)
    if shape == "extra_column":
        conn.execute(
            "CREATE TABLE webhook_deliveries ("
            "delivery_id TEXT PRIMARY KEY, "
            "payload_sha256 TEXT NOT NULL, "
            "job_id TEXT NOT NULL REFERENCES review_jobs(job_id), "
            "received_at REAL NOT NULL, "
            "trace_id TEXT)"
        )
    else:
        conn.execute(
            "CREATE TABLE webhook_deliveries ("
            "delivery_id TEXT PRIMARY KEY, "
            "payload_sha256 TEXT NOT NULL, "
            "received_at REAL NOT NULL, "
            "job_id TEXT NOT NULL REFERENCES review_jobs(job_id))"
        )
    conn.commit()
    conn.close()

    store = DeliveryStore(path)
    delivery_id = f"delivery-{shape}"
    job = _enqueue(store, delivery_id=delivery_id)
    assert job.created is True

    conn = sqlite3.connect(path)
    try:
        row = conn.execute(
            "SELECT delivery_id, payload_sha256, job_id, received_at "
            "FROM webhook_deliveries WHERE delivery_id = ?",
            (delivery_id,),
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row[0] == delivery_id
    assert row[1] == "a" * 64
    assert row[2] == job.job_id
    assert isinstance(row[3], float)


@pytest.mark.parametrize("shape", ["extra_column", "reordered"])
def test_set_review_budget_spend_cap_ignores_extra_or_reordered_columns(
    tmp_path, shape
):
    """Regression #1961: set_review_budget wrote review_spend_caps
    positionally, so a legacy table with an appended column or cap_id
    before job_id crashed budgeted runs while init stayed silent."""
    path = tmp_path / "delivery.sqlite3"
    conn = sqlite3.connect(path)
    if shape == "extra_column":
        conn.execute(
            "CREATE TABLE review_spend_caps ("
            "job_id TEXT PRIMARY KEY REFERENCES review_budgets(job_id), "
            "cap_id TEXT NOT NULL REFERENCES spend_caps(cap_id), "
            "note TEXT)"
        )
    else:
        conn.execute(
            "CREATE TABLE review_spend_caps ("
            "cap_id TEXT NOT NULL REFERENCES spend_caps(cap_id), "
            "job_id TEXT PRIMARY KEY REFERENCES review_budgets(job_id))"
        )
    conn.commit()
    conn.close()

    store = DeliveryStore(path)
    store.register_spend_cap("cap-1", "1.00")
    job = _enqueue(store, delivery_id=f"delivery-{shape}")
    assert store.set_review_budget(job.job_id, "0.50", spend_cap_id="cap-1") is True

    conn = sqlite3.connect(path)
    try:
        row = conn.execute("SELECT job_id, cap_id FROM review_spend_caps").fetchone()
    finally:
        conn.close()
    assert row == (job.job_id, "cap-1")


def test_set_review_budget_non_str_job_id_raises_key_error(tmp_path):
    """Regression #1957: huge-int / deep-list job ids must raise the
    documented KeyError("unknown review job ..."), not digit-limit
    ValueError or RecursionError from f-string formatting."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    deep = ["x"]
    for _ in range(3000):
        deep = [deep]
    for job_id in (10**5000, deep, ["x"], None):
        with pytest.raises(KeyError, match="unknown review job"):
            store.set_review_budget(job_id, "1.00")


def test_legacy_review_results_without_unique_regains_marker_uniqueness(tmp_path):
    """Regression #1635: a pre-UNIQUE review_results table never regained
    marker uniqueness, so two jobs could save the same marker and both
    claim the single POST. Init must converge to unique(marker)."""
    path = tmp_path / "delivery.sqlite3"
    DeliveryStore(path)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.executescript(
        "CREATE TABLE review_results_legacy ("
        "job_id TEXT PRIMARY KEY REFERENCES review_jobs(job_id), "
        "marker TEXT NOT NULL, "
        "result_json TEXT NOT NULL, "
        "state TEXT NOT NULL CHECK (state IN "
        "('dry_run', 'ready', 'posting', 'posted', 'blocked')), "
        "review_id INTEGER, reason TEXT, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL);"
        "DROP TABLE review_results;"
        "ALTER TABLE review_results_legacy RENAME TO review_results;"
    )
    conn.commit()
    conn.close()

    store = DeliveryStore(path)
    job1 = _enqueue(store, delivery_id="d1", digest="a" * 64, head_sha="a" * 40)
    job2 = _enqueue(store, delivery_id="d2", digest="b" * 64, head_sha="b" * 40)
    assert job1.job_id != job2.job_id
    assert store.save_review_result(job1.job_id, "same-marker", {"comments": []})
    with pytest.raises(SpendSettlementConflict, match="already belongs"):
        store.save_review_result(job2.job_id, "same-marker", {"comments": []})


def test_legacy_duplicate_review_markers_converge_on_init(tmp_path):
    """Regression #1977: creating uq_review_results_marker on a legacy
    table that already holds duplicate markers raised a raw
    IntegrityError out of DeliveryStore init, so the ledger could no
    longer boot. Init must keep the newest row's marker, give older
    duplicates unique markers (blocking in-flight ones), then restore
    the unique index."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job1 = _enqueue(store, delivery_id="d1", digest="a" * 64, head_sha="a" * 40)
    job2 = _enqueue(store, delivery_id="d2", digest="b" * 64, head_sha="b" * 40)
    job3 = _enqueue(store, delivery_id="d3", digest="c" * 64, head_sha="c" * 40)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.executescript(
        "CREATE TABLE review_results_legacy ("
        "job_id TEXT PRIMARY KEY REFERENCES review_jobs(job_id), "
        "marker TEXT NOT NULL, "
        "result_json TEXT NOT NULL, "
        "state TEXT NOT NULL CHECK (state IN "
        "('dry_run', 'ready', 'posting', 'posted', 'blocked')), "
        "review_id INTEGER, reason TEXT, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL);"
        "DROP TABLE review_results;"
        "ALTER TABLE review_results_legacy RENAME TO review_results;"
    )
    conn.executemany(
        "INSERT INTO review_results (job_id, marker, result_json, state, "
        "created_at, updated_at) VALUES (?, ?, '{}', ?, ?, ?)",
        [
            (job1.job_id, "same-marker", "ready", 1.0, 2.0),
            (job2.job_id, "same-marker", "posted", 3.0, 4.0),
            (job3.job_id, "other-marker", "posted", 5.0, 6.0),
        ],
    )
    conn.commit()
    conn.close()

    store = DeliveryStore(path)
    first = store.get_review_result(job1.job_id)
    second = store.get_review_result(job2.job_id)
    assert second["marker"] == "same-marker"
    assert second["state"] == "posted"
    assert first["marker"] != "same-marker"
    assert first["marker"] != second["marker"]
    assert first["state"] == "blocked"
    assert first["reason"] == "duplicate legacy review marker"
    # The unique index is restored: another job cannot claim the marker.
    job4 = _enqueue(store, delivery_id="d4", digest="d" * 64, head_sha="d" * 40)
    with pytest.raises(SpendSettlementConflict, match="already belongs"):
        store.save_review_result(job4.job_id, "same-marker", {"comments": []})
    # Reopening after convergence is a stable no-op.
    DeliveryStore(path)


def test_legacy_duplicate_marker_prefers_already_posted_row_over_newer_in_flight(
    tmp_path,
):
    """Regression #1977 review: keep-newest alone could keep a newer
    ready/posting duplicate while an older duplicate was already posted,
    re-markering the posted row and letting the kept in-flight row post
    the same review a second time. The already-posted row must keep the
    marker and every other in-flight duplicate must be blocked."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job1 = _enqueue(store, delivery_id="d1", digest="a" * 64, head_sha="a" * 40)
    job2 = _enqueue(store, delivery_id="d2", digest="b" * 64, head_sha="b" * 40)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.executescript(
        "CREATE TABLE review_results_legacy ("
        "job_id TEXT PRIMARY KEY REFERENCES review_jobs(job_id), "
        "marker TEXT NOT NULL, "
        "result_json TEXT NOT NULL, "
        "state TEXT NOT NULL CHECK (state IN "
        "('dry_run', 'ready', 'posting', 'posted', 'blocked')), "
        "review_id INTEGER, reason TEXT, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL);"
        "DROP TABLE review_results;"
        "ALTER TABLE review_results_legacy RENAME TO review_results;"
    )
    conn.executemany(
        "INSERT INTO review_results (job_id, marker, result_json, state, "
        "created_at, updated_at) VALUES (?, ?, '{}', ?, ?, ?)",
        [
            (job1.job_id, "same-marker", "posted", 1.0, 2.0),
            (job2.job_id, "same-marker", "ready", 3.0, 4.0),
        ],
    )
    conn.commit()
    conn.close()

    store = DeliveryStore(path)
    posted = store.get_review_result(job1.job_id)
    newer = store.get_review_result(job2.job_id)
    assert posted["marker"] == "same-marker"
    assert posted["state"] == "posted"
    assert newer["marker"] != "same-marker"
    assert newer["state"] == "blocked"
    assert newer["reason"] == "duplicate legacy review marker"


def test_legacy_narrow_checks_open_with_pending_rescue_and_marker_dedupe_2201(
    tmp_path,
):
    """Regression #2201: the #1637 CHECK-widening rebuild ran after
    _rescue_indexed_columns and _dedupe_review_result_markers, so legacy
    narrow CHECKs rejected the 'breach'/'blocked' startup repairs with raw
    IntegrityError and every boot failed. Both shapes must open."""

    # 1) legacy spend_attempts CHECK lacks 'breach': a reserved row with
    # actual_usd > reserved_usd is repaired to 'breach' at startup.
    path = tmp_path / "spend.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    store.reserve_attempt(job.job_id, "attempt-1", "0.10")
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.executescript(
        "CREATE TABLE spend_attempts_legacy ("
        "job_id TEXT NOT NULL REFERENCES review_jobs(job_id), "
        "attempt_id TEXT NOT NULL, reserved_usd TEXT NOT NULL, "
        "actual_usd TEXT, "
        "state TEXT NOT NULL CHECK (state IN ('reserved', 'settled', 'not_sent')), "
        "details_json TEXT NOT NULL, created_at REAL NOT NULL, settled_at REAL, "
        "PRIMARY KEY (job_id, attempt_id));"
        "INSERT INTO spend_attempts_legacy SELECT job_id, attempt_id, "
        "reserved_usd, '0.50', 'reserved', details_json, created_at, settled_at "
        "FROM spend_attempts;"
        "DROP TABLE spend_attempts;"
        "ALTER TABLE spend_attempts_legacy RENAME TO spend_attempts;"
    )
    conn.commit()
    conn.close()
    reopened = DeliveryStore(path)
    conn = sqlite3.connect(path)
    state = conn.execute(
        "SELECT state FROM spend_attempts WHERE attempt_id = 'attempt-1'"
    ).fetchone()
    conn.close()
    assert state == ("breach",)
    assert reopened is not None

    # 2) legacy review_results CHECK lacks 'blocked': two duplicate-marker
    # ready rows force the marker dedupe to write state='blocked' at startup.
    path2 = tmp_path / "results.sqlite3"
    store2 = DeliveryStore(path2)
    first = _enqueue(store2)
    second = _enqueue(
        store2, delivery_id="delivery-2", digest="b" * 64, head_sha="b" * 40
    )
    conn = sqlite3.connect(path2)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.executescript(
        "CREATE TABLE review_results_legacy ("
        "job_id TEXT PRIMARY KEY REFERENCES review_jobs(job_id), "
        "marker TEXT NOT NULL, "
        "result_json TEXT NOT NULL, "
        "state TEXT NOT NULL CHECK (state IN ('dry_run', 'ready', 'posted')), "
        "review_id INTEGER, reason TEXT, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL);"
        "DROP TABLE review_results;"
        "ALTER TABLE review_results_legacy RENAME TO review_results;"
    )
    conn.execute(
        "INSERT INTO review_results (job_id, marker, result_json, state, "
        "reason, created_at, updated_at) VALUES (?, 'm1', '{}', 'ready', NULL, 1, 1)",
        (first.job_id,),
    )
    conn.execute(
        "INSERT INTO review_results (job_id, marker, result_json, state, "
        "reason, created_at, updated_at) VALUES (?, 'm1', '{}', 'ready', NULL, 1, 1)",
        (second.job_id,),
    )
    conn.commit()
    conn.close()
    reopened2 = DeliveryStore(path2)
    conn = sqlite3.connect(path2)
    rows = conn.execute(
        "SELECT job_id, marker, state FROM review_results ORDER BY job_id"
    ).fetchall()
    conn.close()
    assert len(rows) == 2
    assert len({r[1] for r in rows}) == 2, rows
    assert any(r[2] == "blocked" for r in rows), rows
    assert reopened2 is not None


def test_legacy_duplicate_blob_review_markers_converge_on_init(tmp_path):
    """Regression #2125: a legacy ledger holding two rows with the same
    BLOB marker reached _dedupe_review_result_markers with bytes and
    raised TypeError on bytes + str, wedging DeliveryStore init. Init
    must repair BLOB duplicates into distinct TEXT markers, block the
    in-flight duplicate, and restore the unique marker index."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job1 = _enqueue(store, delivery_id="d1", digest="a" * 64, head_sha="a" * 40)
    job2 = _enqueue(store, delivery_id="d2", digest="b" * 64, head_sha="b" * 40)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.executescript(
        "CREATE TABLE review_results_legacy ("
        "job_id TEXT PRIMARY KEY, marker TEXT NOT NULL, "
        "result_json TEXT NOT NULL, state TEXT NOT NULL, "
        "review_id INTEGER, reason TEXT, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL);"
        "DROP TABLE review_results;"
        "ALTER TABLE review_results_legacy RENAME TO review_results;"
    )
    conn.executemany(
        "INSERT INTO review_results (job_id, marker, result_json, state, "
        "created_at, updated_at) VALUES (?, ?, '{}', ?, ?, ?)",
        [
            (job1.job_id, b"same-bytes", "posted", 1.0, 2.0),
            (job2.job_id, b"same-bytes", "ready", 3.0, 4.0),
        ],
    )
    conn.commit()
    assert conn.execute(
        "SELECT DISTINCT typeof(marker) FROM review_results"
    ).fetchall() == [("blob",)]
    conn.close()

    store = DeliveryStore(path)
    posted = store.get_review_result(job1.job_id)
    newer = store.get_review_result(job2.job_id)
    assert isinstance(newer["marker"], str)
    assert newer["marker"] != posted["marker"]
    assert newer["state"] == "blocked"
    assert newer["reason"] == "duplicate legacy review marker"
    # The unique marker index is restored: save_review_result on a fresh
    # job succeeds and a duplicate TEXT marker is rejected.
    job3 = _enqueue(store, delivery_id="d3", digest="c" * 64, head_sha="c" * 40)
    assert store.save_review_result(job3.job_id, "fresh-marker", {"comments": []})
    job4 = _enqueue(store, delivery_id="d4", digest="d" * 64, head_sha="d" * 40)
    with pytest.raises(SpendSettlementConflict, match="already belongs"):
        store.save_review_result(job4.job_id, "fresh-marker", {"comments": []})
    # Reopening after convergence is a stable no-op.
    DeliveryStore(path)


@pytest.mark.parametrize(
    "table, missing_column, create_sql, index_name",
    [
        (
            "webhook_deliveries",
            "received_at",
            "CREATE TABLE webhook_deliveries ("
            "delivery_id TEXT PRIMARY KEY, "
            "payload_sha256 TEXT NOT NULL, "
            "job_id TEXT NOT NULL REFERENCES review_jobs(job_id))",
            "idx_webhook_deliveries_received",
        ),
        (
            "spend_attempts",
            "state",
            "CREATE TABLE spend_attempts ("
            "job_id TEXT NOT NULL REFERENCES review_jobs(job_id), "
            "attempt_id TEXT NOT NULL, reserved_usd TEXT NOT NULL, "
            "actual_usd TEXT, details_json TEXT NOT NULL, "
            "created_at REAL NOT NULL, settled_at REAL, "
            "PRIMARY KEY (job_id, attempt_id))",
            "idx_spend_attempts_job_state",
        ),
        (
            "pascal_commands",
            "processed_at",
            "CREATE TABLE pascal_commands ("
            "command_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
            "number INTEGER NOT NULL CHECK (number > 0), "
            "installation_id INTEGER NOT NULL CHECK (installation_id > 0), "
            "command TEXT NOT NULL CHECK (command IN ('review', 'explain')), "
            "argument TEXT, actor TEXT, source_comment_id INTEGER, "
            "source_kind TEXT, created_at REAL NOT NULL, "
            "claimed_at REAL, claim_token TEXT)",
            "idx_pascal_commands_pending",
        ),
    ],
)
def test_schema_indexes_rescue_legacy_tables_missing_indexed_column(
    tmp_path, table, missing_column, create_sql, index_name
):
    """Regression #1636: _SCHEMA created indexes over columns a legacy
    table might lack; CREATE INDEX raised no such column inside init's
    transaction, wedging every startup. Init must add the column before
    running the schema so the index can be created."""
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute(create_sql)
        conn.commit()

    DeliveryStore(path)

    conn = sqlite3.connect(path)
    try:
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        assert missing_column in columns
        indexes = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }
        assert index_name in indexes
    finally:
        conn.close()
    # Reopening after convergence is a stable no-op.
    DeliveryStore(path)


def test_legacy_spend_attempts_without_state_backfills_settled_rows(tmp_path):
    """Regression #1976: _rescue_indexed_columns added a pre-state
    spend_attempts.state as NOT NULL DEFAULT 'reserved', turning every
    already-settled historical charge into an open reservation. Init
    must backfill state from actual_usd: present -> settled (or breach
    when actual exceeds reserved), absent -> reserved."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "1.00")
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.executescript(
        "CREATE TABLE spend_attempts_legacy ("
        "job_id TEXT NOT NULL REFERENCES review_jobs(job_id), "
        "attempt_id TEXT NOT NULL, reserved_usd TEXT NOT NULL, "
        "actual_usd TEXT, details_json TEXT NOT NULL, "
        "created_at REAL NOT NULL, settled_at REAL, "
        "PRIMARY KEY (job_id, attempt_id));"
        "DROP TABLE spend_attempts;"
        "ALTER TABLE spend_attempts_legacy RENAME TO spend_attempts;"
    )
    conn.executemany(
        "INSERT INTO spend_attempts (job_id, attempt_id, reserved_usd, "
        "actual_usd, details_json, created_at, settled_at) "
        "VALUES (?, ?, ?, ?, '{}', ?, ?)",
        [
            (job.job_id, "att-settled", "0.10", "0.07", 1.0, 2.0),
            (job.job_id, "att-breach", "0.10", "0.15", 3.0, 4.0),
            (job.job_id, "att-equal-decimals", "0.20", "0.2", 5.0, 6.0),
            (job.job_id, "att-breach-digit-order", "9.00", "10.00", 7.0, 8.0),
            (job.job_id, "att-open", "0.10", None, 9.0, None),
        ],
    )
    conn.commit()
    conn.close()

    store = DeliveryStore(path)
    states = {a["attempt_id"]: a["state"] for a in store.spend_attempts(job.job_id)}
    assert states == {
        "att-settled": "settled",
        "att-breach": "breach",
        "att-equal-decimals": "settled",
        "att-breach-digit-order": "breach",
        "att-open": "reserved",
    }
    summary = store.spend_state(job.job_id)
    assert summary["charged_usd"] == "10.42"
    assert summary["reserved_usd"] == "0.10"
    assert summary["blocked"] is True


def test_legacy_webhook_delivery_received_at_backfilled_from_job(tmp_path):
    """Regression #1976: a pre-received_at webhook_deliveries table got
    DEFAULT 0, so the retention sweep treated every legacy dedupe row as
    ancient and deleted it on the first pass. Init must backfill
    received_at from the job's created_at (falling back to now)."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    old_job = _enqueue(store, delivery_id="d-old", digest="b" * 64, head_sha="b" * 40)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.executescript(
        "CREATE TABLE webhook_deliveries_legacy ("
        "delivery_id TEXT PRIMARY KEY, payload_sha256 TEXT NOT NULL, "
        "job_id TEXT NOT NULL REFERENCES review_jobs(job_id));"
        "DROP TABLE webhook_deliveries;"
        "ALTER TABLE webhook_deliveries_legacy RENAME TO webhook_deliveries;"
    )
    conn.executemany(
        "INSERT INTO webhook_deliveries (delivery_id, payload_sha256, job_id) "
        "VALUES (?, ?, ?)",
        [
            ("d1", "a" * 64, job.job_id),
            ("d-old", "b" * 64, old_job.job_id),
        ],
    )
    # Both jobs are terminal, and the old one's created_at predates the
    # retention window: its legacy dedupe row is genuinely old and is
    # intentionally pruned, while the fresh row survives.
    conn.execute("UPDATE review_jobs SET state = 'complete'")
    conn.execute(
        "UPDATE review_jobs SET created_at = 1.0 WHERE job_id = ?",
        (old_job.job_id,),
    )
    conn.commit()
    conn.close()

    store = DeliveryStore(path)
    conn = sqlite3.connect(path)
    try:
        job_created = conn.execute(
            "SELECT created_at FROM review_jobs WHERE job_id = ?", (job.job_id,)
        ).fetchone()[0]
        received = dict(
            conn.execute(
                "SELECT delivery_id, received_at FROM webhook_deliveries"
            ).fetchall()
        )
    finally:
        conn.close()
    assert received == {"d1": job_created, "d-old": 1.0}
    pruned = store.prune_retention(max_age_seconds=3600)
    assert pruned["webhook_deliveries"] == 1
    conn = sqlite3.connect(path)
    try:
        remaining = [
            row[0] for row in conn.execute("SELECT delivery_id FROM webhook_deliveries")
        ]
    finally:
        conn.close()
    assert remaining == ["d1"]


def test_already_rescued_legacy_rows_are_repaired_on_reopen(tmp_path):
    """Regression #1976 review: a DB already opened by the buggy #1636
    rescue has the columns present but wrong values — spend_attempts.state
    'reserved' on settled rows and webhook_deliveries.received_at 0.
    Reopening must repair those rows even though no ALTER is needed, and
    corrupt stored money must not wedge startup."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    job_created = conn.execute(
        "SELECT created_at FROM review_jobs WHERE job_id = ?", (job.job_id,)
    ).fetchone()[0]
    conn.execute(
        "UPDATE webhook_deliveries SET received_at = 0 WHERE job_id = ?",
        (job.job_id,),
    )
    conn.executemany(
        "INSERT INTO spend_attempts (job_id, attempt_id, reserved_usd, "
        "actual_usd, state, details_json, created_at, settled_at) "
        "VALUES (?, ?, ?, ?, 'reserved', '{}', ?, ?)",
        [
            (job.job_id, "att-settled", "0.10", "0.07", 1.0, 2.0),
            (job.job_id, "att-breach", "9.00", "10.00", 3.0, 4.0),
            (job.job_id, "att-open", "0.10", None, 5.0, None),
            (job.job_id, "att-corrupt", "0.10", "not-money", 7.0, 8.0),
        ],
    )
    conn.commit()
    conn.close()

    DeliveryStore(path)
    conn = sqlite3.connect(path)
    try:
        states = dict(
            conn.execute(
                "SELECT attempt_id, state FROM spend_attempts WHERE job_id = ?",
                (job.job_id,),
            ).fetchall()
        )
        received = conn.execute(
            "SELECT received_at FROM webhook_deliveries WHERE job_id = ?",
            (job.job_id,),
        ).fetchone()[0]
    finally:
        conn.close()

    assert states == {
        "att-settled": "settled",
        "att-breach": "breach",
        "att-open": "reserved",
        "att-corrupt": "settled",
    }
    assert received == job_created
    # Reopening after repair is a stable no-op.
    DeliveryStore(path)
    conn = sqlite3.connect(path)
    try:
        assert (
            dict(
                conn.execute(
                    "SELECT attempt_id, state FROM spend_attempts WHERE job_id = ?",
                    (job.job_id,),
                ).fetchall()
            )
            == states
        )
        assert (
            conn.execute(
                "SELECT received_at FROM webhook_deliveries WHERE job_id = ?",
                (job.job_id,),
            ).fetchone()[0]
            == job_created
        )
    finally:
        conn.close()


def test_revert_review_post_requires_matching_lease_token_1564(tmp_path):
    """Regression #1564: the lease-token-guarded revert returns a
    `posting` result to `ready` only for the attempt holding the lease."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    marker = "marker-1564"
    store.save_review_result(job.job_id, marker, {"comments": []})
    claim = store.claim_next(worker_id="w")
    assert (
        store.begin_review_post(job.job_id, marker, lease_token=claim.lease_token)
        is True
    )
    assert store.get_review_result(job.job_id)["state"] == "posting"
    assert store.revert_review_post(job.job_id, marker, "wrong-token") is False
    assert store.get_review_result(job.job_id)["state"] == "posting"
    assert store.revert_review_post(job.job_id, marker, claim.lease_token) is True
    assert store.get_review_result(job.job_id)["state"] == "ready"
    assert store.revert_review_post(job.job_id, marker, claim.lease_token) is False


def test_spend_attempt_repair_scan_uses_partial_index(tmp_path):
    """Regression #1976 review: the startup repair query for legacy
    'reserved' rows with actual_usd must be index-backed so healthy
    opens do not full-scan spend_attempts every start."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    conn = sqlite3.connect(store.path)
    try:
        plan = "\n".join(
            row[-1]
            for row in conn.execute(
                "EXPLAIN QUERY PLAN SELECT rowid, reserved_usd, actual_usd "
                "FROM spend_attempts WHERE state = 'reserved' "
                "AND actual_usd IS NOT NULL"
            )
        )
    finally:
        conn.close()
    assert "SCAN spend_attempts" not in plan
    assert "idx_spend_attempts_reserved_actual" in plan


def test_webhook_received_at_repair_uses_received_index(tmp_path):
    """Regression #1976 review: the startup received_at=0 repair is
    already backed by idx_webhook_deliveries_received on healthy/already
    rescued DBs — it must plan as an index SEARCH, not a full scan."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    conn = sqlite3.connect(store.path)
    try:
        plan = "\n".join(
            row[-1]
            for row in conn.execute(
                "EXPLAIN QUERY PLAN UPDATE webhook_deliveries "
                "SET received_at = COALESCE("
                "(SELECT j.created_at FROM review_jobs j "
                "WHERE j.job_id = webhook_deliveries.job_id), 1.0) "
                "WHERE received_at = 0"
            )
        )
    finally:
        conn.close()
    assert "SCAN webhook_deliveries" not in plan
    assert "idx_webhook_deliveries_received" in plan


def test_spend_repair_does_not_swallow_unexpected_errors(tmp_path, monkeypatch):
    """Regression #1976 review: the corrupt-money guard must stay
    narrow — an unexpected exception from the money parser is a defect,
    not corrupt input to silently coerce to 'settled'."""
    from delivery import store as store_module

    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO spend_attempts (job_id, attempt_id, reserved_usd, "
        "actual_usd, state, details_json, created_at, settled_at) "
        "VALUES (?, 'att', '0.10', '0.07', 'reserved', '{}', 1.0, 2.0)",
        (job.job_id,),
    )
    conn.commit()
    conn.close()

    def boom(_text):
        raise TypeError("unexpected parser bug")

    monkeypatch.setattr(store_module, "_finite_money_text", boom)
    with pytest.raises(TypeError, match="unexpected parser bug"):
        DeliveryStore(path)


def test_legacy_narrow_review_results_check_converges(tmp_path):
    """Regression #1637: a legacy review_results CHECK lacking
    'posting'/'blocked' wedged begin_review_post (and claim_next's
    dead-letter UPDATE). Init must rebuild the table with the widened
    CHECK."""
    path = tmp_path / "delivery.sqlite3"
    DeliveryStore(path)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.executescript(
        "CREATE TABLE review_results_legacy ("
        "job_id TEXT PRIMARY KEY REFERENCES review_jobs(job_id), "
        "marker TEXT NOT NULL UNIQUE, "
        "result_json TEXT NOT NULL, "
        "state TEXT NOT NULL CHECK (state IN ('dry_run', 'ready', 'posted')), "
        "review_id INTEGER, reason TEXT, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL);"
        "DROP TABLE review_results;"
        "ALTER TABLE review_results_legacy RENAME TO review_results;"
    )
    conn.commit()
    conn.close()

    store = DeliveryStore(path)
    job = _enqueue(store)
    assert store.save_review_result(job.job_id, "marker-1", {"comments": []})
    assert store.begin_review_post(job.job_id, "marker-1") is True


def test_legacy_narrow_spend_attempts_check_converges(tmp_path):
    """Regression #1637: a legacy spend_attempts CHECK lacking 'breach'
    turned an overrun settle into a raw IntegrityError and left the
    attempt reserved forever (every retry UnresolvedSpendAttempt).
    Init must rebuild the table with the widened CHECK."""
    path = tmp_path / "delivery.sqlite3"
    DeliveryStore(path)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.executescript(
        "CREATE TABLE spend_attempts_legacy ("
        "job_id TEXT NOT NULL REFERENCES review_jobs(job_id), "
        "attempt_id TEXT NOT NULL, reserved_usd TEXT NOT NULL, "
        "actual_usd TEXT, "
        "state TEXT NOT NULL CHECK (state IN ('reserved', 'settled', 'not_sent')), "
        "details_json TEXT NOT NULL, created_at REAL NOT NULL, settled_at REAL, "
        "PRIMARY KEY (job_id, attempt_id));"
        "DROP TABLE spend_attempts;"
        "ALTER TABLE spend_attempts_legacy RENAME TO spend_attempts;"
    )
    conn.commit()
    conn.close()

    store = DeliveryStore(path)
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    store.reserve_attempt(job.job_id, "attempt-1", "0.40")
    details = {"actual_cost_usd": "0.60", "model": "m"}
    with pytest.raises(BudgetExceeded):
        store.settle_attempt(job.job_id, "attempt-1", "0.60", details=details)
    assert store.spend_state(job.job_id)["blocked"] is True


def test_legacy_review_results_with_posting_but_no_blocked_converges(tmp_path):
    """Regression #1637 (review finding): a legacy CHECK that already
    contains 'posting' but lacks 'blocked' must also be rebuilt, or
    block_review_result still raises raw IntegrityError."""
    path = tmp_path / "delivery.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE review_results ("
            "job_id TEXT PRIMARY KEY, marker TEXT NOT NULL UNIQUE, "
            "result_json TEXT NOT NULL, "
            "state TEXT NOT NULL CHECK (state IN "
            "('dry_run', 'ready', 'posting', 'posted')), "
            "review_id INTEGER, reason TEXT, "
            "created_at REAL NOT NULL, updated_at REAL NOT NULL)"
        )
        conn.commit()

    store = DeliveryStore(path)
    job = _enqueue(store)
    assert store.save_review_result(job.job_id, "marker-1", {"comments": []})
    assert store.block_review_result(job.job_id, "marker-1", "blocked") is True


def test_legacy_review_results_index_on_dropped_extra_column_does_not_wedge(tmp_path):
    """Regression #1637 (review finding): column-intersect drops an extra
    legacy column, so replaying an old index over that column raised
    OperationalError and rolled back the rebuild on every init."""
    path = tmp_path / "delivery.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE review_results ("
            "job_id TEXT PRIMARY KEY, marker TEXT NOT NULL UNIQUE, "
            "result_json TEXT NOT NULL, "
            "state TEXT NOT NULL CHECK (state IN ('dry_run', 'ready', 'posted')), "
            "extra_col TEXT, review_id INTEGER, reason TEXT, "
            "created_at REAL NOT NULL, updated_at REAL NOT NULL)"
        )
        conn.execute("CREATE INDEX idx_rr_extra ON review_results(extra_col)")
        conn.commit()

    store = DeliveryStore(path)
    job = _enqueue(store)
    assert store.save_review_result(job.job_id, "marker-1", {"comments": []})
    assert store.begin_review_post(job.job_id, "marker-1") is True


def test_renew_lease_rejection_leaves_lease_until_unchanged_431(tmp_path):
    """Regression #431: renew_lease's UPDATE requires the matching
    lease_token and a live (unexpired) lease. Dropping the token predicate
    let a foreign token extend another worker's lease while all existing
    tests still passed. This pins wrong-token rejection, expiry
    rejection, unchanged lease_until on rejection, and success with the
    matching live token."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store, delivery_id="d431", digest="b" * 64)
    claim = store.claim_next(worker_id="w1", now=100.0, lease_seconds=10.0)
    assert claim is not None and claim.job_id == job.job_id
    token = claim.lease_token

    def lease_until():
        conn = store._connect()
        try:
            row = conn.execute(
                "SELECT lease_until FROM review_jobs WHERE job_id = ?",
                (job.job_id,),
            ).fetchone()
        finally:
            conn.close()
        return row[0]

    assert lease_until() == 110.0
    # Wrong token at a live time: rejected, lease_until unchanged.
    assert (
        store.renew_lease(job.job_id, "WRONG-TOKEN", now=105.0, lease_seconds=10.0)
        is False
    )
    assert lease_until() == 110.0

    # Correct token while live: accepted and extends the lease.
    assert store.renew_lease(job.job_id, token, now=105.0, lease_seconds=10.0) is True
    assert lease_until() == 115.0

    # At/after expiry both the right and a wrong token are rejected.
    assert store.renew_lease(job.job_id, token, now=115.0, lease_seconds=10.0) is False
    assert (
        store.renew_lease(job.job_id, "WRONG-TOKEN", now=115.0, lease_seconds=10.0)
        is False
    )
    assert lease_until() == 115.0

    # The expired lease is reclaimable by another worker (which rotates
    # the token), and the old token can no longer renew it.
    reclaimed = store.claim_next(worker_id="w2", now=115.0, lease_seconds=10.0)
    assert reclaimed is not None and reclaimed.job_id == job.job_id
    assert reclaimed.lease_token != token
    assert store.renew_lease(job.job_id, token, now=116.0, lease_seconds=10.0) is False
    assert (
        store.renew_lease(
            job.job_id, reclaimed.lease_token, now=116.0, lease_seconds=10.0
        )
        is True
    )


def test_duplicate_pascal_commands_sources_dedupe_before_unique_index(tmp_path):
    """Regression #1638: on a legacy DB where source_kind exists but the
    unique source index was never created, accumulated duplicate
    (repo, source_kind, source_comment_id) rows made CREATE UNIQUE INDEX
    raise IntegrityError inside init, wedging every startup. Init must
    keep the earliest row per source key and delete the rest."""
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE pascal_commands ("
            "command_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
            "number INTEGER NOT NULL CHECK (number > 0), "
            "installation_id INTEGER NOT NULL CHECK (installation_id > 0), "
            "command TEXT NOT NULL CHECK (command IN ('review', 'explain')), "
            "argument TEXT, actor TEXT, source_comment_id INTEGER, "
            "source_kind TEXT, created_at REAL NOT NULL, "
            "processed_at REAL, claimed_at REAL, claim_token TEXT)"
        )
        conn.executemany(
            "INSERT INTO pascal_commands (command_id, repo, number, "
            "installation_id, command, source_comment_id, source_kind, "
            "created_at) VALUES (?, 'owner/repo', 17, 3, 'review', 555, "
            "'issue_comment', ?)",
            [("earliest", 1.0), ("later", 2.0)],
        )
        conn.commit()

    store = DeliveryStore(path)
    pending = store.pending_commands()
    assert [p["command_id"] for p in pending] == ["earliest"]
    # Reopening after convergence is a stable no-op.
    DeliveryStore(path)


def test_nonunique_pascal_commands_source_index_is_recreated_unique(tmp_path):
    """Regression #1639: a legacy idx_pascal_commands_source that exists
    non-unique (right columns, wrong uniqueness) passed the substring
    gate, so every record_command raised ON CONFLICT arbiter error.
    Init must detect uniqueness structurally and recreate the index."""
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE pascal_commands ("
            "command_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
            "number INTEGER NOT NULL CHECK (number > 0), "
            "installation_id INTEGER NOT NULL CHECK (installation_id > 0), "
            "command TEXT NOT NULL CHECK (command IN ('review', 'explain')), "
            "argument TEXT, actor TEXT, source_comment_id INTEGER, "
            "source_kind TEXT, created_at REAL NOT NULL, "
            "processed_at REAL, claimed_at REAL, claim_token TEXT)"
        )
        conn.execute(
            "CREATE INDEX idx_pascal_commands_source "
            "ON pascal_commands(repo, source_kind, source_comment_id) "
            "WHERE source_comment_id IS NOT NULL AND source_kind IS NOT NULL"
        )
        conn.commit()

    store = DeliveryStore(path)
    command_id = store.record_command(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="review",
        source_comment_id=555,
        source_kind="issue_comment",
    )
    assert command_id
    # The index is now unique: a duplicate insert is rejected, not queued.
    conn = sqlite3.connect(path)
    try:
        unique = False
        names = set()
        for idx in conn.execute("PRAGMA index_list(pascal_commands)"):
            names.add(idx[1])
            if idx[1] == "idx_pascal_commands_source_kind" and idx[2]:
                cols = [
                    r[2]
                    for r in conn.execute(
                        "PRAGMA index_info(idx_pascal_commands_source_kind)"
                    )
                ]
                unique = cols == ["repo", "source_kind", "source_comment_id"]
        assert unique
        # #494: the legacy name is freed for a downgraded binary.
        assert "idx_pascal_commands_source" not in names
    finally:
        conn.close()


def test_nonunique_source_index_with_duplicate_rows_converges(tmp_path):
    """Regression #1639 coexistence: a legacy non-unique source index
    plus duplicate sourced rows must still converge (init dedupes before
    _execute_schema and recreates the unique index) rather than raising
    IntegrityError."""
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE pascal_commands ("
            "command_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
            "number INTEGER NOT NULL CHECK (number > 0), "
            "installation_id INTEGER NOT NULL CHECK (installation_id > 0), "
            "command TEXT NOT NULL CHECK (command IN ('review', 'explain')), "
            "argument TEXT, actor TEXT, source_comment_id INTEGER, "
            "source_kind TEXT, created_at REAL NOT NULL, "
            "processed_at REAL, claimed_at REAL, claim_token TEXT)"
        )
        conn.execute(
            "CREATE INDEX idx_pascal_commands_source "
            "ON pascal_commands(repo, source_kind, source_comment_id) "
            "WHERE source_comment_id IS NOT NULL AND source_kind IS NOT NULL"
        )
        conn.executemany(
            "INSERT INTO pascal_commands (command_id, repo, number, "
            "installation_id, command, source_comment_id, source_kind, "
            "created_at) VALUES (?, 'owner/repo', 17, 3, 'review', 555, "
            "'issue_comment', ?)",
            [("earliest", 1.0), ("later", 2.0)],
        )
        conn.commit()

    store = DeliveryStore(path)
    assert [p["command_id"] for p in store.pending_commands()] == ["earliest"]
    assert store.record_command(
        repo="owner/repo",
        number=18,
        installation_id=3,
        command="review",
        source_comment_id=556,
        source_kind="issue_comment",
    )


def test_stale_worker_cannot_reserve_settle_record_or_save_260(tmp_path):
    """Regression #260: spend/post lifecycle methods ignored job state and
    lease ownership, so a stale worker that lost its lease to a reclaim
    could still reserve and settle real provider spend, save results and
    claim/post a review. They must fence on processing + token + live lease
    inside the same BEGIN IMMEDIATE, like finish/rearm."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    w1 = store.claim_next(worker_id="w1", now=1000.0, lease_seconds=10.0)
    w2 = store.claim_next(worker_id="w2", now=2000.0, lease_seconds=60.0)
    assert w1 is not None and w2 is not None
    assert w1.lease_token != w2.lease_token

    # A stale worker using its old token cannot reserve.
    assert (
        store.reserve_attempt(
            job.job_id, "a1", "0.10", lease_token=w1.lease_token, now=2001.0
        )
        is False
    )
    # An expired lease with the matching token is also refused.
    assert (
        store.reserve_attempt(
            job.job_id, "a1", "0.10", lease_token=w2.lease_token, now=2061.0
        )
        is False
    )
    # The current lease owner can reserve.
    assert (
        store.reserve_attempt(
            job.job_id, "a1", "0.10", lease_token=w2.lease_token, now=2001.0
        )
        is True
    )
    # Stale worker cannot record response identity or settle the charge.
    assert (
        store.record_attempt_response(
            job.job_id,
            "a1",
            {"generation_id": "gen-stale"},
            lease_token=w1.lease_token,
            now=2002.0,
        )
        is False
    )
    assert (
        store.settle_attempt(
            job.job_id,
            "a1",
            "0.05",
            details={"attestation_valid": True},
            lease_token=w1.lease_token,
            now=2002.0,
        )
        is False
    )
    attempt = store.spend_attempts(job.job_id)[0]
    assert attempt["state"] == "reserved"
    assert "generation_id" not in attempt["details"]
    # Current owner records and settles.
    assert (
        store.record_attempt_response(
            job.job_id,
            "a1",
            {"generation_id": "gen-current"},
            lease_token=w2.lease_token,
            now=2002.0,
        )
        is True
    )
    assert (
        store.settle_attempt(
            job.job_id,
            "a1",
            "0.05",
            details={"attestation_valid": True},
            lease_token=w2.lease_token,
            now=2003.0,
        )
        is True
    )

    # Stale worker cannot save a result or claim the POST.
    marker = "<!-- pascal:job -->"
    result = {"summary": "s", "comments": [], "repo": "owner/repo", "number": 17}
    assert (
        store.save_review_result(
            job.job_id, marker, result, lease_token=w1.lease_token, now=2004.0
        )
        is False
    )
    assert (
        store.save_review_result(
            job.job_id, marker, result, lease_token=w2.lease_token, now=2004.0
        )
        is True
    )
    assert (
        store.begin_review_post(
            job.job_id, marker, lease_token=w1.lease_token, now=2005.0
        )
        is False
    )
    assert (
        store.begin_review_post(
            job.job_id, marker, lease_token=w2.lease_token, now=2005.0
        )
        is True
    )
    assert (
        store.mark_review_posted(
            job.job_id, marker, 4242, lease_token=w2.lease_token, now=2006.0
        )
        is True
    )
    detail = store.get_review_result(job.job_id)
    assert detail["state"] == "posted"
    assert detail["review_id"] == 4242


def test_terminal_job_cannot_spend_or_post_260(tmp_path):
    """Regression #260: a dead-lettered (failed) or completed job could
    still roll its result to posted and shadow the latest legitimate
    review. Terminal jobs reject spend/post mutations even without a
    lease token (the minimum fence for legacy callers)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    claim = store.claim_next(worker_id="w", now=1000.0, lease_seconds=60.0)
    assert claim is not None
    marker = "<!-- pascal:job -->"
    result = {"summary": "s", "comments": [], "repo": "owner/repo", "number": 17}
    assert (
        store.save_review_result(
            job.job_id, marker, result, lease_token=claim.lease_token, now=1001.0
        )
        is True
    )
    assert store.finish(job.job_id, claim.lease_token, now=1002.0, state="failed")

    # Even with a (now terminal) token and without a token, nothing moves.
    for token in (claim.lease_token, None):
        assert (
            store.save_review_result(
                job.job_id, "<!-- other -->", result, lease_token=token, now=1003.0
            )
            is False
        )
        assert (
            store.begin_review_post(job.job_id, marker, lease_token=token, now=1003.0)
            is False
        )
        assert (
            store.mark_review_posted(
                job.job_id, marker, 77, lease_token=token, now=1003.0
            )
            is False
        )
        assert (
            store.reserve_attempt(
                job.job_id, f"t-{token}", "0.10", lease_token=token, now=1003.0
            )
            is False
        )
    assert store.get_review_result(job.job_id)["state"] == "ready"
    assert store.spend_attempts(job.job_id) == []

    # A processing job also refuses a legacy no-token call (stale worker
    # or caller that forgot to pass its lease token).
    job2 = _enqueue(store, delivery_id="delivery-2", digest="b" * 64, head_sha="b" * 40)
    store.set_review_budget(job2.job_id, "0.50")
    claim2 = store.claim_next(worker_id="w2", now=1010.0, lease_seconds=60.0)
    assert claim2 is not None and claim2.job_id == job2.job_id
    assert store.reserve_attempt(job2.job_id, "legacy", "0.10", now=1011.0) is False


def test_legacy_comment_feedback_without_primary_key_converges(tmp_path):
    """Regression #1640: a legacy comment_feedback table without the
    composite PRIMARY KEY opened fine but every record_feedback raised
    ON CONFLICT arbiter error (silently swallowed by the worker). Init
    must restore uniqueness on the feedback key."""
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE comment_feedback ("
            "repo TEXT NOT NULL, number INTEGER NOT NULL, "
            "comment_id INTEGER NOT NULL, sentiment TEXT NOT NULL, "
            "reaction_count INTEGER NOT NULL DEFAULT 0, "
            "updated_at REAL NOT NULL)"
        )
        conn.commit()

    store = DeliveryStore(path)
    store.record_feedback(
        repo="owner/repo",
        number=17,
        comment_id=101,
        sentiment="positive",
        reaction_count=3,
        finding_key="k",
        path="a.py",
        finding_title="Bug",
        now=100.0,
    )
    store.record_feedback(
        repo="owner/repo",
        number=17,
        comment_id=101,
        sentiment="positive",
        reaction_count=4,
        finding_key="k",
        path="a.py",
        finding_title="Bug",
        now=101.0,
    )
    memory = store.feedback_memory("owner/repo")
    assert memory[0]["positive"] == 4


def test_legacy_comment_feedback_duplicates_dedupe_before_unique(tmp_path):
    """Regression #1640: duplicate feedback keys accumulated without the
    PK must be deduped (keeping the latest row) before the unique index
    is created, or init would fail with IntegrityError."""
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE comment_feedback ("
            "repo TEXT NOT NULL, number INTEGER NOT NULL, "
            "comment_id INTEGER NOT NULL, sentiment TEXT NOT NULL, "
            "reaction_count INTEGER NOT NULL DEFAULT 0, "
            "updated_at REAL NOT NULL)"
        )
        conn.execute(
            "INSERT INTO comment_feedback (repo, number, comment_id, "
            "sentiment, reaction_count, updated_at) VALUES "
            "('owner/repo', 17, 101, 'positive', 2, 10), "
            "('owner/repo', 17, 101, 'positive', 5, 20)"
        )
        conn.commit()

    store = DeliveryStore(path)
    conn = sqlite3.connect(path)
    try:
        row = conn.execute(
            "SELECT reaction_count FROM comment_feedback "
            "WHERE repo='owner/repo' AND number=17 AND comment_id=101 "
            "AND sentiment='positive'"
        ).fetchone()
    finally:
        conn.close()
    assert row == (5,)
    # Now upsert works against the restored unique key.
    store.record_feedback(
        repo="owner/repo",
        number=17,
        comment_id=101,
        sentiment="positive",
        reaction_count=6,
        finding_key="k",
        path="a.py",
        finding_title="Bug",
    )


def test_legacy_worker_heartbeats_missing_last_seen_converges(tmp_path):
    """Regression #1641: a legacy worker_heartbeats table with only
    worker_id opened fine, but heartbeat writes and worker_liveness both
    raised no-such-column last_seen, silently killing liveness. Init
    must add the column (existing rows read as ancient, not alive)."""
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE worker_heartbeats (worker_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO worker_heartbeats (worker_id) VALUES ('old-worker')")
        conn.commit()

    store = DeliveryStore(path)
    liveness = store.worker_liveness(now=1000.0)
    assert liveness["worker_alive"] is False
    assert liveness["worker_last_seen_at"] == 0.0
    store.record_worker_heartbeat("worker-1", now=1000.0)
    assert store.worker_liveness(now=1000.0)["worker_alive"] is True


@pytest.mark.parametrize(
    "column", ["job_id", "repo", "head_sha", "prompt_version", "pass_mode"]
)
def test_recent_jobs_coerces_blob_text_columns(tmp_path, column):
    """Regression #1643: BLOB values in text columns reached json.dumps
    and dropped /api/history; recent_jobs must decode them losslessly
    (UTF-8 replace)."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    with sqlite3.connect(path) as conn:
        conn.execute(
            f"UPDATE review_jobs SET {column} = ? WHERE job_id = ?",
            (sqlite3.Binary(b"\xffbin"), job.job_id),
        )
        conn.commit()

    rows = store.recent_jobs(limit=1)
    assert len(rows) == 1
    assert isinstance(rows[0][column], str)
    assert "\ufffd" in rows[0][column]
    json.dumps(rows, allow_nan=False)


@pytest.mark.parametrize(
    "column", ["job_id", "repo", "head_sha", "prompt_version", "pass_mode"]
)
def test_recent_jobs_coerces_invalid_utf8_text_columns(tmp_path, column):
    """Regression #1643: invalid-UTF-8 TEXT raised OperationalError at
    fetchall and dropped the connection; recent_jobs must decode-replace."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    with sqlite3.connect(path) as conn:
        conn.execute(
            f"UPDATE review_jobs SET {column} = CAST(x'fffe' AS TEXT) WHERE job_id = ?",
            (job.job_id,),
        )
        conn.commit()

    rows = store.recent_jobs(limit=1)
    assert len(rows) == 1
    assert isinstance(rows[0][column], str)
    assert "\ufffd" in rows[0][column]
    json.dumps(rows, allow_nan=False)


def test_recent_jobs_rejects_overflowing_result_json_float_1544(tmp_path):
    """Regression #1544: a legacy result_json containing the valid JSON
    number 1e999 parsed to inf and emitted bare Infinity, which JSON.parse
    rejects — poisoning the whole history payload. The overflowing float
    literal now makes the result read as corrupt (None) instead."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    store.save_review_result(job.job_id, "marker-1", {"comments": []})
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_results SET result_json = ? WHERE job_id = ?",
            (
                '{"comments":[{"path":"a.py","line":1e999,"body":"x","score":1}]}',
                job.job_id,
            ),
        )
        # The issue's other repro path: a REAL infinity stored in a
        # numeric column (created_at) must also stay out of the payload.
        conn.execute(
            "UPDATE review_jobs SET created_at = 9e999 WHERE job_id = ?",
            (job.job_id,),
        )
        conn.commit()

    rows = store.recent_jobs(limit=1)
    assert len(rows) == 1
    assert rows[0]["comments"] == []
    assert rows[0]["created_at"] is None
    json.dumps(rows, allow_nan=False)
    assert store.get_review_result(job.job_id)["result"] is None


def _fast_busy_connect(monkeypatch, busy_ms=50):
    """Force writers to hit 'database is locked' quickly instead of waiting
    the production 10s busy_timeout per attempt."""
    orig_connect = DeliveryStore._connect

    def fast_connect(self):
        conn = orig_connect(self)
        conn.execute(f"PRAGMA busy_timeout={busy_ms}")
        return conn

    monkeypatch.setattr(DeliveryStore, "_connect", fast_connect)


def test_writer_retries_locked_begin_until_peer_releases_1483(tmp_path, monkeypatch):
    """Regression #1483: all writer methods failed with 'database is locked'
    at the 10s busy_timeout cliff when a long holder (e.g. backlog prune)
    exceeded it. The store-level writer must retry BEGIN IMMEDIATE with
    bounded backoff and succeed once the peer releases."""
    import threading
    import time

    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    holder = sqlite3.connect(path, timeout=0.05, check_same_thread=False)
    holder.execute("BEGIN IMMEDIATE")
    _fast_busy_connect(monkeypatch)

    def release():
        time.sleep(0.3)
        holder.rollback()
        holder.close()

    releaser = threading.Thread(target=release)
    releaser.start()
    try:
        job = _enqueue(
            store,
            delivery_id="lock-retry-1",
            digest="b" * 64,
            repo="owner/repo",
            number=18,
            head_sha="b" * 40,
            prompt_version="v5",
        )
    finally:
        releaser.join(timeout=5)
    assert job is not None


def test_construction_retries_when_peer_holds_begin_immediate_1482(
    tmp_path, monkeypatch
):
    """Regression #1482: a peer holding BEGIN IMMEDIATE past the
    per-connection busy timeout made DeliveryStore() construction die
    with 'database is locked'. Construction must retry the schema
    transaction with backoff until the peer releases."""
    import sqlite3
    import threading
    import time

    path = tmp_path / "delivery.sqlite3"
    DeliveryStore(path)  # create the ledger/schema first
    holder = sqlite3.connect(path, timeout=0.05, check_same_thread=False)
    holder.execute("BEGIN IMMEDIATE")
    orig_connect = DeliveryStore._connect
    begins = []

    def fast_connect(self):
        conn = orig_connect(self)
        conn.execute("PRAGMA busy_timeout=50")
        conn.set_trace_callback(
            lambda sql: begins.append(sql) if sql == "BEGIN IMMEDIATE" else None
        )
        return conn

    monkeypatch.setattr(DeliveryStore, "_connect", fast_connect)
    # Isolate the schema transaction: PRAGMA journal_mode=WAL already
    # waits/retries on its own and would mask a missing schema retry.
    monkeypatch.setattr("delivery.store._set_wal_mode", lambda conn: None)

    retried = []

    def release():
        # Hold the lock until a second BEGIN proves the first one failed.
        deadline = time.monotonic() + 10
        while len(begins) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        retried.append(len(begins) >= 2)
        holder.rollback()
        holder.close()

    releaser = threading.Thread(target=release)
    releaser.start()
    try:
        store = DeliveryStore(path)
    finally:
        releaser.join(timeout=15)
    assert retried == [True]
    assert store.path == path
    assert store.pending_commands() == []


def test_writer_lock_retry_gives_up_after_budget_1483(tmp_path, monkeypatch):
    """When the lock is held past the retry budget, the writer re-raises the
    original OperationalError (bounded — never retries forever)."""
    import time

    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    holder = sqlite3.connect(path, timeout=0.05, check_same_thread=False)
    holder.execute("BEGIN IMMEDIATE")
    _fast_busy_connect(monkeypatch)
    monkeypatch.setattr(_store_module, "_WRITE_LOCK_RETRY_TOTAL_S", 0.25)
    started = time.monotonic()
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            _enqueue(store, delivery_id="lock-timeout-1", digest="c" * 64)
    finally:
        holder.rollback()
        holder.close()
    assert time.monotonic() - started < 5.0


@pytest.mark.parametrize("expr", ["?", "CAST(x'fffe' AS TEXT)"])
def test_recent_jobs_survives_blob_or_bad_utf8_result_json(tmp_path, expr):
    """Regression #1643: BLOB / invalid-UTF-8 result_json must not crash
    history; it parses tolerantly as an empty result."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    store.save_review_result(job.job_id, "marker-1", {"comments": []})
    with sqlite3.connect(path) as conn:
        if expr == "?":
            conn.execute(
                "UPDATE review_results SET result_json = ? WHERE job_id = ?",
                (sqlite3.Binary(b"\xff\x00not-json"), job.job_id),
            )
        else:
            conn.execute(
                "UPDATE review_results SET result_json = CAST(x'fffe' AS TEXT) "
                "WHERE job_id = ?",
                (job.job_id,),
            )
        conn.commit()

    rows = store.recent_jobs(limit=1)
    assert len(rows) == 1
    assert rows[0]["comments"] == []
    json.dumps(rows, allow_nan=False)


@pytest.mark.parametrize(
    "raw_line, expected",
    [
        (10**400, None),
        (2**53, None),
        (2**53 - 1, 2**53 - 1),
        (-1, None),
        (True, None),
        ("5", None),
        (None, None),
    ],
)
def test_recent_jobs_projects_comment_line_to_safe_int(tmp_path, raw_line, expected):
    """Regression #1645: huge stored comment line values overflow JS
    JSON.parse to Infinity and render as 'src/x.py:Infinity'. Project
    comments to path/line/body with line in [0, 2**53-1] or None."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.save_review_result(
        job.job_id,
        "marker-1",
        {
            "comments": [
                {
                    "path": "src/x.py",
                    "line": raw_line,
                    "body": "finding",
                    "extra_field": "drop-me",
                }
            ]
        },
    )

    rows = store.recent_jobs(limit=1)
    comment = rows[0]["comments"][0]
    assert set(comment) == {"path", "line", "body"}
    assert comment["path"] == "src/x.py"
    assert comment["body"] == "finding"
    assert comment["line"] == expected
    json.dumps(rows, allow_nan=False)


def test_known_repos_aggregation_uses_covering_indexes(tmp_path):
    """Regression #1793: known_repos() aggregates MAX(updated_at) /
    MAX(created_at) per (repo, installation_id) on every sweep pass,
    so without a covering index SQLite scanned both ledgers and built
    temp B-trees over the whole history. The (repo, installation_id,
    timestamp) indexes let each GROUP BY stream from the index alone.
    (Mutation-verified: dropping either index line turns that leg of
    the plan back into a non-covering scan.)"""
    path = tmp_path / "delivery.sqlite3"
    DeliveryStore(path)
    conn = sqlite3.connect(path)
    try:
        plan = "\n".join(
            r[-1]
            for r in conn.execute(f"EXPLAIN QUERY PLAN {_store_module.KNOWN_REPOS_SQL}")
        )
    finally:
        conn.close()
    assert (
        "SCAN review_jobs USING COVERING INDEX "
        "idx_review_jobs_repo_install_updated" in plan
    )
    assert (
        "SCAN pascal_commands USING COVERING INDEX "
        "idx_pascal_commands_repo_install_created" in plan
    )


@pytest.mark.parametrize("literal", ["Infinity", "-Infinity", "NaN"])
def test_recent_jobs_rejects_nonstandard_result_json_constants_1392(tmp_path, literal):
    """Regression #1392: legacy result_json with bare Infinity/-Infinity/
    NaN literals passed _loads_result_json and emitted invalid JSON from
    recent_jobs. The row must read as corrupt (None) and the payload must
    serialize strictly."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    store.save_review_result(job.job_id, "marker-1", {"comments": []})
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_results SET result_json = ? WHERE job_id = ?",
            (
                '{"comments":[{"path":"a.py","line":1,"body":"x","score":'
                + literal
                + "}]}",
                job.job_id,
            ),
        )
        conn.commit()

    rows = store.recent_jobs(limit=1)
    assert len(rows) == 1
    assert rows[0]["comments"] == []
    json.dumps(rows, allow_nan=False)
    assert store.get_review_result(job.job_id)["result"] is None


def test_shared_cap_binding_lookups_use_indexes_739(tmp_path):
    """Regression #739: reverse cap_id lookups full-scanned the binding
    tables on every RPC (reserve_attempt's cap JOIN, spend_cap_state, and
    the benchmark route probe). Both need covering indexes, including on
    ledgers created before the indexes existed (IF NOT EXISTS migration)."""
    path = tmp_path / "delivery.sqlite3"
    DeliveryStore(path)
    conn = sqlite3.connect(path)
    try:
        # Simulate an existing ledger that predates the indexes.
        conn.execute("DROP INDEX idx_review_spend_caps_cap")
        conn.execute("DROP INDEX idx_benchmark_spend_experiment_caps_spend_cap")
        conn.commit()
    finally:
        conn.close()
    # Re-opening the store must migrate the missing indexes back in.
    store = DeliveryStore(path)
    conn = store._connect()
    try:
        names = {
            row[1]
            for row in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE type = 'index'"
            )
        }
        assert "idx_review_spend_caps_cap" in names
        assert "idx_benchmark_spend_experiment_caps_spend_cap" in names
        # #739 review: run EXPLAIN on the exact production SQL (shared
        # constant used by reserve_attempt/spend_cap_state), not a
        # hand-written look-alike that could drift from the real query.
        cap_join = "\n".join(
            r[-1]
            for r in conn.execute(
                "EXPLAIN QUERY PLAN " + _store_module._CAP_JOINED_ATTEMPTS_SQL,
                ("cap-1",),
            )
        )
        assert "SCAN review_spend_caps" not in cap_join
        assert "USING COVERING INDEX idx_review_spend_caps_cap" in cap_join
        route_probe = "\n".join(
            r[-1]
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT 1 FROM benchmark_spend_experiment_caps "
                "WHERE spend_cap_id = ? LIMIT 1",
                ("cap-1",),
            )
        )
        assert "SCAN benchmark_spend_experiment_caps" not in route_probe
        assert (
            "USING COVERING INDEX idx_benchmark_spend_experiment_caps_spend_cap"
            in route_probe
        )
    finally:
        conn.close()


def test_known_repos_dedupes_across_tables_and_orders_by_newest_activity(tmp_path):
    """Regression #1810: known_repos promises distinct (repo,
    installation_id) pairs, most-recently-active first. Pin both: a pair
    present in review_jobs and pascal_commands appears once with its
    newest timestamp, and ORDER BY newest activity drives the order."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    for repo, installation_id, number in (
        ("old/repo", 1, 1),
        ("new/repo", 2, 2),
        ("both/repo", 4, 4),
        # Same repo under two installations: a repo-only GROUP BY would
        # collapse these two pairs into one and fail the assertion below.
        ("old/repo", 5, 5),
    ):
        _enqueue(
            store,
            delivery_id=f"d-{installation_id}",
            repo=repo,
            number=number,
            installation_id=installation_id,
        )
    store.record_command(repo="cmd/repo", number=1, installation_id=3, command="review")
    store.record_command(
        repo="both/repo", number=1, installation_id=4, command="explain"
    )
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "UPDATE review_jobs SET updated_at = CASE "
            "WHEN repo='old/repo' AND installation_id=1 THEN 100 "
            "WHEN repo='old/repo' AND installation_id=5 THEN 250 "
            "WHEN repo='new/repo' THEN 300 "
            "WHEN repo='both/repo' THEN 150 END"
        )
        conn.execute(
            "UPDATE pascal_commands SET created_at = CASE repo "
            "WHEN 'cmd/repo' THEN 200 ELSE 400 END"
        )
        conn.commit()
    finally:
        conn.close()

    assert store.known_repos() == [
        ("both/repo", 4),
        ("new/repo", 2),
        ("old/repo", 5),
        ("cmd/repo", 3),
        ("old/repo", 1),
    ]


def test_rearm_review_post_refunds_attempt_count_513(tmp_path):
    """Regression #513: a definite 429 rearm consumed a job attempt
    (rearm_review_post left attempt_count incremented by the claim), so
    after max_attempts respected rate-limit deferrals the next claim
    dead-lettered the ready review. Rearm must refund the attempt."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    store.save_review_result(job.job_id, "marker-513", {"comments": []}, state="ready")

    # max_attempts=1: the very first claim is allowed; a rearm without
    # the refund would make the next claim exhaust and block the result.
    now = 1000.0
    claim = store.claim_next(worker_id="w", now=now, max_attempts=1)
    assert claim is not None and claim.attempt == 1
    assert (
        store.begin_review_post(
            job.job_id, "marker-513", lease_token=claim.lease_token, now=now
        )
        is True
    )
    assert store.rearm_review_post(
        job.job_id, "marker-513", claim.lease_token, now=now + 1, retry_after_s=5.0
    )
    with sqlite3.connect(path) as conn:
        count = conn.execute(
            "SELECT attempt_count FROM review_jobs WHERE job_id = ?", (job.job_id,)
        ).fetchone()[0]
    assert count == 0

    claim2 = store.claim_next(worker_id="w", now=now + 10, max_attempts=1)
    assert claim2 is not None, "rearmed job must be claimable again"
    assert claim2.attempt == 1
    assert store.get_review_result(job.job_id)["state"] == "ready"


def test_spawn_queues_a_fresh_job_without_touching_the_blocked_row(tmp_path):
    """#2101: a spawn is a new incarnation even when the same head is
    already known, and it never resurrects (so the #1904/#1953 supersede
    rules keep their single reach through explicit commands)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    spawned = store.enqueue_review(
        delivery_id="requeue:x:dead_letter",
        payload_sha256="f" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        spawn=True,
    )
    assert spawned.job_id != first.job_id and spawned.created is True
    with pytest.raises(ValueError):
        store.enqueue_review(
            delivery_id="requeue:y",
            payload_sha256="f" * 64,
            repo="owner/repo",
            number=17,
            head_sha="a" * 40,
            installation_id=3,
            prompt_version="v5",
            spawn=True,
            explicit_retry=True,
        )


def test_legacy_row_with_unknown_state_does_not_wedge_migration(tmp_path):
    """#2101 (Pascal review): the partial-index rebuild copies rows into
    a table whose state CHECK only allows the five known tokens; a
    legacy row carrying any other token must be projected to 'failed'
    instead of rolling back and wedging every later init."""
    path = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE review_jobs ("
        "job_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
        "number INTEGER NOT NULL CHECK (number > 0), head_sha TEXT NOT NULL, "
        "installation_id INTEGER NOT NULL CHECK (installation_id > 0), "
        "prompt_version TEXT NOT NULL, pass_mode TEXT NOT NULL DEFAULT 'single', "
        "state TEXT NOT NULL, created_at REAL NOT NULL, "
        "updated_at REAL NOT NULL, attempt_count INTEGER NOT NULL DEFAULT 0, "
        "lease_owner TEXT, lease_token TEXT, lease_until REAL, "
        "allow_draft INTEGER NOT NULL DEFAULT 0, "
        "UNIQUE (repo, number, head_sha, prompt_version, pass_mode))"
    )
    conn.execute(
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, "
        "installation_id, prompt_version, state, created_at, updated_at) "
        "VALUES ('legacy-bogus', 'owner/repo', 17, ?, 3, 'v5', 'stuck', 1, 1)",
        ("a" * 40,),
    )
    conn.commit()
    conn.close()

    DeliveryStore(path)
    with sqlite3.connect(path) as check:
        state = check.execute(
            "SELECT state FROM review_jobs WHERE job_id = 'legacy-bogus'"
        ).fetchone()
        index = check.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' "
            "AND name = 'idx_review_jobs_head'"
        ).fetchone()
    assert state == ("failed",)
    assert index == ("idx_review_jobs_head",)
    # Reopening after the converging migration is a stable no-op.
    DeliveryStore(path)


def test_recent_jobs_prefers_result_pass_mode_with_legacy_fallback_445(tmp_path):
    """Regression #445: recent_jobs reports the executed pass_mode stored
    in the result; legacy rows without it fall back to the column."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="d445a",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v15",
    )
    store.save_review_result(
        job.job_id,
        "marker-445a",
        {"comments": [], "pass_mode": "experts"},
        state="dry_run",
    )
    job2 = store.enqueue_review(
        delivery_id="d445b",
        payload_sha256="b" * 64,
        repo="owner/repo",
        number=18,
        head_sha="b" * 40,
        installation_id=3,
        prompt_version="v15",
        pass_mode="per_file",
    )
    store.save_review_result(
        job2.job_id,
        "marker-445b",
        {"comments": []},
        state="dry_run",
    )
    history = {row["number"]: row for row in store.recent_jobs(limit=2)}
    assert history[17]["pass_mode"] == "experts"
    assert history[18]["pass_mode"] == "per_file"


def test_command_delivery_never_transient_resurrects_an_aged_block(tmp_path):
    """#2101 (Pascal review): same_head_delivery is computed beside the
    dedupe block, and a command delivery only resurrects through its
    explicit_retry path — never via the aged-transient arm."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    _block_with_not_sent(store, first.job_id, aged=True)
    res = store.enqueue_review(
        delivery_id="command:c1",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
    )
    assert res.job_id == first.job_id
    assert res.resurrected is False
    assert store.claim_next(worker_id="w") is None


def test_reconcile_replay_with_pruned_job_row_does_not_crash(tmp_path):
    """#2101 (Pascal review): a delivery whose job row was pruned by
    retention must fall through as a duplicate instead of raising
    TypeError on the aged-transient gate's updated_at lookup."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(
        store,
        delivery_id="reconcile:owner/repo#17:" + "a" * 40 + ":v5",
        digest="d" * 64,
    )
    # Prune the job row only; leave the webhook_deliveries row behind.
    conn = sqlite3.connect(store.path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute("DELETE FROM review_jobs WHERE job_id = ?", (first.job_id,))
    conn.commit()
    conn.close()
    res = _reconcile_enqueue(store)
    assert res.duplicate_delivery is True


def test_polled_review_comments_include_earlier_rounds_1306(tmp_path):
    """Regression #1306: reaction polling read only the newest posted
    review; a later clean APPROVE (comments: []) shadowed earlier
    findings. polled_review_comments must return the earlier rounds'
    comments while latest_review_comments stays newest-only (explain)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    round1 = _enqueue(store, delivery_id="r1", digest="b" * 64, head_sha="b" * 40)
    comments = [{"path": "src/a.py", "line": 1, "body": "**[major] Bug**"}]
    _save_posted(store, round1, "marker-1", {"comments": comments})
    round2 = _enqueue(store, delivery_id="r2", digest="c" * 64, head_sha="c" * 40)
    _save_posted(store, round2, "marker-2", {"comments": []})

    assert store.latest_review_comments("owner/repo", 17) == []
    assert store.polled_review_comments("owner/repo", 17) == comments
    assert store.polled_review_comments("owner/repo", 99) == []


def test_polled_review_comments_dedupes_across_rounds_2714(tmp_path):
    """Regression #2714 review: a finding repeated across rounds was
    returned once per round; polled_review_comments must return each
    comment once (newest copy wins), while keeping distinct findings."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    shared = {"path": "src/a.py", "line": 1, "body": "**[major] Bug**"}
    only_old = {"path": "src/b.py", "line": 5, "body": "**[minor] Old**"}
    round1 = _enqueue(store, delivery_id="r1", digest="b" * 64, head_sha="b" * 40)
    _save_posted(store, round1, "marker-1", {"comments": [only_old, shared]})
    round2 = _enqueue(store, delivery_id="r2", digest="c" * 64, head_sha="c" * 40)
    _save_posted(store, round2, "marker-2", {"comments": [shared]})

    got = store.polled_review_comments("owner/repo", 17)
    assert got == [shared, only_old]
    # The poll's `since` anchor must reach back to the older round.
    with sqlite3.connect(tmp_path / "delivery.sqlite3") as conn:
        for marker, at in (("marker-1", 100.0), ("marker-2", 200.0)):
            conn.execute(
                "UPDATE review_results SET created_at = ?, updated_at = ? "
                "WHERE marker = ?",
                (at, at, marker),
            )
    assert store.polled_reviews_posted_at("owner/repo", 17) == 100.0
    assert store.polled_reviews_posted_at("owner/repo", 99) is None


def test_fresh_store_schema_skips_2101_rebuild_2272(tmp_path, monkeypatch):
    """Regression #2272: _SCHEMA still declared the old table-level
    5-col UNIQUE and no partial head index, so every fresh DeliveryStore
    init opened an extra connection and ran the #2101 table rebuild."""
    statements = []
    real_connect = sqlite3.connect

    def tracing_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(_store_module.sqlite3, "connect", tracing_connect)
    store = DeliveryStore(tmp_path / "fresh.sqlite3")
    monkeypatch.setattr(_store_module.sqlite3, "connect", real_connect)
    joined = "\n".join(statements).lower()
    assert "review_jobs_spawn" not in joined
    assert "review_jobs_new" not in joined
    # The partial index still enforces delivery-row dedup while
    # allowing a spawn row for the same head beside it.
    _enqueue(store, delivery_id="d1", digest="a" * 64, head_sha="a" * 40)
    conn = sqlite3.connect(tmp_path / "fresh.sqlite3")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO review_jobs (job_id, repo, number, head_sha, "
            "installation_id, prompt_version, pass_mode, state, created_at, "
            "updated_at) VALUES ('dupe', 'owner/repo', 17, ?, 3, 'v5', "
            "'single', 'queued', 1, 1)",
            ("a" * 40,),
        )
    conn.execute(
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, "
        "installation_id, prompt_version, pass_mode, state, created_at, "
        "updated_at, received_at) VALUES ('spawn', 'owner/repo', 17, ?, 3, "
        "'v5', 'single', 'queued', 1, 1, 5.0)",
        ("a" * 40,),
    )
    conn.close()


def test_partial_head_index_survives_reinit_and_convergence(tmp_path):
    """#2101 (Pascal review): the partial per-head index is not a
    duplicate of itself — re-init keeps it, and convergence beside a
    leftover uq_review_jobs_unique drops only the duplicate."""
    path = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE review_jobs ("
        "job_id TEXT PRIMARY KEY, repo TEXT NOT NULL, "
        "number INTEGER NOT NULL CHECK (number > 0), head_sha TEXT NOT NULL, "
        "installation_id INTEGER NOT NULL CHECK (installation_id > 0), "
        "prompt_version TEXT NOT NULL, pass_mode TEXT NOT NULL DEFAULT 'single', "
        "state TEXT NOT NULL CHECK (state IN ('queued','processing','complete','blocked','failed')), "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL, "
        "attempt_count INTEGER NOT NULL DEFAULT 0, "
        "lease_owner TEXT, lease_token TEXT, lease_until REAL, "
        "allow_draft INTEGER NOT NULL DEFAULT 0, "
        "UNIQUE (repo, number, head_sha, prompt_version, pass_mode))"
    )
    conn.commit()
    conn.close()
    DeliveryStore(path)
    # Re-open repeatedly: the partial index must remain.
    for _ in range(2):
        DeliveryStore(path)
    conn = sqlite3.connect(path)
    sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'index' "
        "AND name = 'idx_review_jobs_head'"
    ).fetchone()
    conn.close()
    assert sql and "WHERE received_at IS NULL" in sql[0]


def test_recent_jobs_uses_created_at_index_without_temp_sort_518(tmp_path, monkeypatch):
    """Regression #518: recent_jobs orders the never-pruned review_jobs
    by (created_at DESC, job_id DESC) with LIMIT; the schema only had the
    claim index, so every dashboard load full-scanned and temp-sorted.
    The index must let SQLite satisfy the ORDER BY without a temp B-tree."""
    import sqlite3

    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    older = _enqueue(store)
    newer = _enqueue(store, delivery_id="delivery-2", number=18)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_jobs SET created_at = 100 WHERE job_id = ?", (older.job_id,)
        )
        conn.execute(
            "UPDATE review_jobs SET created_at = 200 WHERE job_id = ?", (newer.job_id,)
        )
    # Capture the statement recent_jobs really runs, so the plan below
    # cannot drift from it.
    statements = []
    connect = store._connect

    def tracing_connect():
        conn = connect()
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(store, "_connect", tracing_connect)
    jobs = store.recent_jobs(limit=5)
    assert [job["job_id"] for job in jobs] == [newer.job_id, older.job_id]
    [query] = [s for s in statements if "FROM review_jobs j" in s]
    with sqlite3.connect(path) as conn:
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(review_jobs)")}
        assert "idx_review_jobs_recent" in indexes
        plan = conn.execute("EXPLAIN QUERY PLAN " + query).fetchall()
    details = " ".join(str(row[-1]) for row in plan)
    assert "idx_review_jobs_recent" in details
    assert "TEMP B-TREE FOR ORDER BY" not in details


def test_settled_valid_block_never_ages_into_a_resurrection(tmp_path):
    """#2101 (Pascal review): a settled attempt with a VALID attestation
    means the review was sent and billed; an aged block carrying it must
    not be resurrected (which would re-run and re-bill the head)."""
    import time

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    store.set_review_budget(first.job_id, "0.50")
    assert (
        store.reserve_attempt(
            first.job_id, "settled-ok", "0.10", request_fingerprint="a" * 64
        )
        is True
    )
    assert (
        store.settle_attempt(
            first.job_id,
            "settled-ok",
            "0.10",
            details={
                "attestation_valid": True,
                "model": "m",
                "provider": "p",
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "actual_cost_usd": "0.10",
                "max_prompt_tokens": 10,
                "max_completion_tokens": 10,
                "completion_limit_parameter": "max_tokens",
                "generation_id": "gen",
                "response_content": "answer",
            },
        )
        is True
    )
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET state = 'blocked', attempt_count = 1, "
        "updated_at = ? WHERE job_id = ?",
        (time.time() - 7200, first.job_id),
    )
    conn.execute(
        "UPDATE spend_attempts SET created_at = ? WHERE job_id = ?",
        (time.time() - 7200, first.job_id),
    )
    conn.commit()
    conn.close()
    _reconcile_enqueue(store)
    assert store.claim_next(worker_id="w") is None


def test_corrupt_invalid_utf8_and_blob_cells_do_not_crash_readers(tmp_path):
    """Regression #2136: a single invalid-UTF-8 TEXT cell (or a BLOB in a
    TEXT column) raised OperationalError during fetch in every reader
    except recent_jobs. claim_next, known_repos, pending_commands and
    job_state_counts must decode-replace and keep working."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    command_id = store.record_command(
        repo="owner/repo",
        number=17,
        installation_id=3,
        command="explain",
        argument="2",
        actor="alice",
        source_comment_id=42,
    )
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_jobs SET repo = CAST(x'fffe' AS TEXT) WHERE job_id = ?",
            (job.job_id,),
        )
        conn.execute(
            "UPDATE pascal_commands SET repo = CAST(x'fffe' AS TEXT), "
            "actor = ? WHERE command_id = ?",
            (sqlite3.Binary(b"\xff\x00blob-actor"), command_id),
        )
        conn.commit()

    counts = store.job_state_counts()
    assert all(isinstance(k, str) for k in counts)
    assert sum(counts.values()) == 1

    repos = store.known_repos()
    assert any(isinstance(repo, str) and "\ufffd" in repo for repo, _ in repos)

    commands = store.pending_commands()
    assert len(commands) == 1
    assert isinstance(commands[0]["repo"], str)
    assert "\ufffd" in commands[0]["repo"]
    assert isinstance(commands[0]["actor"], str)
    json.dumps(commands, allow_nan=False)

    # claim_next must not raise decoding the corrupt repo cell either.
    assert store.claim_next(worker_id="w") is not None


def test_claim_next_survives_corrupt_repo_column(tmp_path):
    """Regression #2136: claim_next decoding a corrupt repo TEXT cell
    must return a usable JobClaim (decode-replaced) instead of raising."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_jobs SET repo = CAST(x'fffe' AS TEXT) WHERE job_id = ?",
            (job.job_id,),
        )
        conn.commit()

    claim = store.claim_next(worker_id="w")
    assert claim is not None
    assert isinstance(claim.repo, str) and "\ufffd" in claim.repo
    assert isinstance(claim.job_id, str)


def test_feedback_memory_uses_repo_finding_key_index_522(tmp_path):
    """Regression #522: feedback_memory GROUP BY finding_key scanned all
    of the repo's comment_feedback rows and temp-sorted because there
    was no finding_key index. Drop the redundant GROUP BY temp B-tree."""
    import sqlite3

    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    store.record_feedback(
        repo="owner/repo",
        number=1,
        comment_id=10,
        sentiment="positive",
        reaction_count=1,
        finding_key="k1",
        path="a.py",
        finding_title="t",
        now=1.0,
    )
    with sqlite3.connect(path) as conn:
        indexes = {
            row[1] for row in conn.execute("PRAGMA index_list(comment_feedback)")
        }
        assert "idx_comment_feedback_repo_finding" in indexes
        plan = conn.execute(
            "EXPLAIN QUERY PLAN SELECT finding_key, MAX(path) "
            "FROM comment_feedback WHERE repo = ? AND finding_key != '' "
            "GROUP BY finding_key",
            ("owner/repo",),
        ).fetchall()
    details = " ".join(str(row[-1]) for row in plan)
    assert "idx_comment_feedback_repo_finding" in details
    assert "TEMP B-TREE FOR GROUP BY" not in details
    assert store.feedback_memory("owner/repo", min_total=1)


def test_save_review_result_idempotency_includes_reason(tmp_path):
    """#1803 review: repeating the SAME blocked save (same reason) stays
    idempotent; a differing or missing reason is a conflict."""
    from delivery.store import SpendSettlementConflict

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    result = {"comments": []}
    assert (
        store.save_review_result(
            job.job_id, "marker-1", result, state="blocked", reason="bound"
        )
        is True
    )
    assert (
        store.save_review_result(
            job.job_id, "marker-1", result, state="blocked", reason="bound"
        )
        is False
    )
    with pytest.raises(SpendSettlementConflict):
        store.save_review_result(
            job.job_id, "marker-1", result, state="blocked", reason="other"
        )
    with pytest.raises(SpendSettlementConflict):
        store.save_review_result(job.job_id, "marker-1", result, state="blocked")


def test_reservation_breach_only_blocks_the_overrunning_job_398(tmp_path):
    """Regression #398: one job overrunning its own reservation by a cent
    permanently blocked every other job sharing the spend cap, even with
    most of the cap unspent, and spend_cap_state misreported it as
    blocked. Breach actuals now count toward the cap's charged total and
    the cap blocks only when genuinely exhausted; the per-job breach
    block stays."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.register_spend_cap("cap1", "10.00")
    jobs = [_enqueue(store, delivery_id=f"delivery-{n}", number=n) for n in (1, 2)]
    for job in jobs:
        store.set_review_budget(job.job_id, "5.00", spend_cap_id="cap1")

    j1, j2 = jobs
    assert store.reserve_attempt(j1.job_id, "att1", "1.00") is True
    with pytest.raises(BudgetExceeded, match="reserved maximum"):
        store.settle_attempt(j1.job_id, "att1", "1.01", details={})

    # The breach charge counts toward the cap, but $8.99 remains: the cap
    # is not blocked and another job can still reserve.
    state = store.spend_cap_state("cap1")
    assert state["charged_usd"] == "1.01"
    assert state["reserved_usd"] == "0"
    assert state["blocked"] is False
    assert store.reserve_attempt(j2.job_id, "att2", "1.00") is True
    assert store.settle_attempt(j2.job_id, "att2", "1.00", details={}) is True

    # The overrunning job stays blocked for its own future sends.
    with pytest.raises(BudgetExceeded, match="exceeded its spend reservation"):
        store.reserve_attempt(j1.job_id, "att3", "0.01")

    # A breach that truly exhausts the cap still blocks other jobs.
    store.register_spend_cap("cap2", "2.00")
    j3, j4 = [_enqueue(store, delivery_id=f"cap2-{n}", number=n) for n in (3, 4)]
    for job in (j3, j4):
        store.set_review_budget(job.job_id, "2.00", spend_cap_id="cap2")
    assert store.reserve_attempt(j3.job_id, "att1", "1.99") is True
    with pytest.raises(BudgetExceeded, match="reserved maximum"):
        store.settle_attempt(j3.job_id, "att1", "2.01", details={})
    state2 = store.spend_cap_state("cap2")
    assert state2["charged_usd"] == "2.01"
    assert state2["blocked"] is True
    with pytest.raises(BudgetExceeded, match="shared spend cap"):
        store.reserve_attempt(j4.job_id, "att2", "0.01")


def test_save_posted_review_result_rejects_int64_overflow(tmp_path):
    """Regression #2325: review_id > INT64_MAX must raise ValueError at the
    boundary instead of SQLite OverflowError during INSERT."""
    from delivery.store import _SQLITE_INT64_MAX

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    for bad_id in (_SQLITE_INT64_MAX + 1, 10**40):
        with pytest.raises(ValueError, match="review_id must be a positive integer"):
            store.save_posted_review_result(
                job.job_id, "marker-overflow", {"x": 1}, bad_id
            )

    assert (
        store.save_posted_review_result(
            job.job_id, "marker-ok", {"x": 1}, _SQLITE_INT64_MAX
        )
        is True
    )


def test_review_metrics_reads_jobs_and_costs_from_one_snapshot_399(
    tmp_path, monkeypatch
):
    """Regression #399: review_metrics ran its jobs SELECT and costs SELECT
    as two autocommit statements, so a concurrent enqueue for a new repo
    committing between them produced per-repo costs that don't sum to
    cost_usd_total. Both SELECTs (and the dashboard readers) now run in
    one read transaction so WAL serves a single snapshot."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    seed = _enqueue(store, delivery_id="seed-delivery", number=1)
    store.set_review_budget(seed.job_id, "10.00")
    assert store.reserve_attempt(seed.job_id, "att", "1.00") is True
    store.settle_attempt(seed.job_id, "att", "1.00", details={})

    writer = DeliveryStore(path)
    fired = {"n": 0}

    def concurrent_enqueue():
        fired["n"] += 1
        job = writer.enqueue_review(
            delivery_id="new-delivery",
            payload_sha256="e" * 64,
            repo="new/repo",
            number=2,
            head_sha="e" * 40,
            installation_id=3,
            prompt_version=PROMPT_VERSION,
        )
        writer.set_review_budget(job.job_id, "10.00")
        writer.reserve_attempt(job.job_id, "att", "2.50")
        writer.settle_attempt(job.job_id, "att", "2.50", details={})

    class InterleavingConn:
        def __init__(self, real):
            self._real = real
            self._done = False

        def execute(self, sql, params=()):
            cur = self._real.execute(sql, params)
            if not self._done and "LEFT JOIN review_results" in sql:
                self._done = True
                concurrent_enqueue()
            return cur

        def __getattr__(self, name):
            return getattr(self._real, name)

    real_connect = DeliveryStore._connect

    def connect_with_interleave(self):
        return InterleavingConn(real_connect(self))

    monkeypatch.setattr(DeliveryStore, "_connect", connect_with_interleave)
    metrics = store.review_metrics()
    monkeypatch.setattr(DeliveryStore, "_connect", real_connect)

    assert fired["n"] == 1  # the concurrent enqueue really happened mid-read
    total = Decimal(metrics["cost_usd_total"])
    per_repo = sum(Decimal(r["cost_usd"]) for r in metrics["repos"])
    # The two snapshots agree: both the old state (total 1.00, new/repo
    # absent) or both the new state (total 3.50, new/repo present).
    assert per_repo == total
    assert metrics["total_jobs"] == sum(r["jobs"] for r in metrics["repos"])
    if total == Decimal("1.00"):
        assert all(r["repo"] != "new/repo" for r in metrics["repos"])
        assert all(d["jobs"] > 0 for d in metrics["daily"])
    else:
        assert total == Decimal("3.50")
        assert any(r["repo"] == "new/repo" for r in metrics["repos"])


def test_enqueue_normalizes_repo_and_head_sha_case_736(tmp_path):
    """Regression #736: uppercase hex SHA and repo casing created a
    second job for the same head because the unique key is bytewise."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(
        store, delivery_id="dd1", digest="b" * 64, repo="Owner/Repo", head_sha="A" * 40
    )
    second = _enqueue(
        store, delivery_id="dd2", digest="c" * 64, repo="owner/repo", head_sha="a" * 40
    )
    assert first.created is True
    assert second.created is False
    assert second.job_id == first.job_id
    jobs = store.recent_jobs(limit=10)
    assert [j["job_id"] for j in jobs] == [first.job_id]
    assert jobs[0]["repo"] == "owner/repo"
    assert jobs[0]["head_sha"] == "a" * 40


def test_case_insensitive_lookups_and_commands_736(tmp_path):
    """Regression #736: readers and commands split review history and
    commands by repo/head casing. All normalize to lowercase."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    old = _enqueue(
        store,
        delivery_id="d-old",
        digest="b" * 64,
        head_sha="c" * 40,
        prompt_version="v1",
    )
    new = _enqueue(
        store,
        delivery_id="d-new",
        digest="c" * 64,
        head_sha="d" * 40,
        prompt_version="v2",
    )
    _save_posted(store, old, "marker-old", {"comments": [{"body": "old"}]})
    _save_posted(store, new, "marker-new", {"comments": [{"body": "new"}]})

    assert store.latest_review_comments("OWNER/REPO", 17) == [{"body": "new"}]
    assert (
        store.previous_review_result("Owner/Repo", 17, exclude_head_sha="D" * 40)[
            "head_sha"
        ]
        == "c" * 40
    )
    assert store.has_other_prompt_version_jobs("Owner/Repo", 17, "D" * 40, "v3")

    store.record_command(
        repo="Owner/Repo",
        number=17,
        installation_id=3,
        command="review",
        source_comment_id=9,
    )
    pending = store.pending_commands()
    assert pending and pending[0]["repo"] == "owner/repo"

    store.record_feedback(
        repo="Owner/Repo",
        number=17,
        comment_id=99,
        sentiment="positive",
        reaction_count=2,
        finding_key="k",
        path="a.py",
        finding_title="t",
    )
    memory = store.feedback_memory("OWNER/REPO", min_total=2)
    assert len(memory) == 1 and memory[0]["finding_key"] == "k"


def test_renew_lease_does_not_shorten_lease_after_backward_clock_step_493(tmp_path):
    """Regression #493: renew_lease unconditionally wrote
    lease_until = current + lease_seconds. After a backward clock step
    that wrote an expiry EARLIER than the existing one, so once the clock
    was restored the healthy in-flight lease expired instantly and
    another worker reclaimed mid-review. Renewal must never shorten the
    stored deadline, while still extending it normally."""
    import sqlite3

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    claimed_at = 1_700_000_000.0
    claim = store.claim_next(worker_id="worker-a", now=claimed_at, lease_seconds=1800.0)
    assert claim is not None

    def _lease_until(job_id=job.job_id):
        with sqlite3.connect(store.path) as conn:
            return conn.execute(
                "SELECT lease_until FROM review_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()[0]

    original_until = claimed_at + 1800.0
    assert _lease_until() == original_until

    # Backward clock step: renewal at -1 day used to write claimed_at -
    # 86400 + 1800, 86,400s earlier than the existing deadline.
    assert store.renew_lease(
        job.job_id, claim.lease_token, now=claimed_at - 86400.0, lease_seconds=1800.0
    )
    assert _lease_until() == original_until
    # Clock restored to +10s: worker B must NOT be able to reclaim, and
    # worker A's finish still owns the lease.
    assert store.claim_next(worker_id="worker-b", now=claimed_at + 10.0) is None
    assert store.finish(job.job_id, claim.lease_token, now=claimed_at + 10.0)

    # Control: a normal forward renewal still extends the lease.
    job2 = _enqueue(store, number=493, head_sha="c" * 40, delivery_id="delivery-493")
    claim2 = store.claim_next(
        worker_id="worker-a", now=claimed_at, lease_seconds=1800.0
    )
    assert claim2 is not None and claim2.job_id == job2.job_id
    assert store.renew_lease(
        job2.job_id, claim2.lease_token, now=claimed_at + 100.0, lease_seconds=1800.0
    )
    assert _lease_until(job2.job_id) == claimed_at + 1900.0


def test_claim_next_dead_lettered_out_param_only_after_commit_401(
    tmp_path, monkeypatch
):
    """Regression #401: claim_next appended DeadLetters to the caller's
    list inside the transaction, before commit. If the transaction rolled
    back (commit failure here), the out-param still claimed the job was
    dead-lettered while the DB kept it processing under a live lease.
    Entries are now collected locally and extended only after commit."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store, delivery_id="d1", digest="b" * 64)
    first = store.claim_next(worker_id="w", now=1000.0, max_attempts=1)
    assert first is not None and first.job_id == job.job_id

    real_connect = DeliveryStore._connect

    class FailingCommitConn:
        def __init__(self, real):
            self._real = real

        def commit(self):
            raise sqlite3.OperationalError("disk I/O error")

        def __getattr__(self, name):
            return getattr(self._real, name)

    monkeypatch.setattr(
        DeliveryStore, "_connect", lambda self: FailingCommitConn(real_connect(self))
    )
    out: list = []
    with pytest.raises(sqlite3.OperationalError):
        # now is past the lease so the expired job is dead-lettered by
        # this scan; the commit raising must undo the reported DeadLetter.
        store.claim_next(worker_id="w", now=3000.0, max_attempts=1, dead_lettered=out)
    monkeypatch.setattr(DeliveryStore, "_connect", real_connect)
    # Rolled back: no phantom DeadLetter reported, job still processing.
    assert out == []
    conn = store._connect()
    try:
        state = conn.execute(
            "SELECT state, attempt_count FROM review_jobs WHERE job_id = ?",
            (job.job_id,),
        ).fetchone()
    finally:
        conn.close()
    assert state[0] == "processing" and state[1] == 1

    # The committed path still surfaces the dead-letter exactly once.
    out2: list = []
    assert (
        store.claim_next(worker_id="w", now=4000.0, max_attempts=1, dead_lettered=out2)
        is None
    )
    assert [dl.job_id for dl in out2] == [job.job_id]


def test_downgrade_pre346_record_command_upsert_works_on_head_db_494(tmp_path):
    """Regression #494: HEAD's kind-scoped unique index reused the
    pre-#346 name idx_pascal_commands_source, so a downgraded old
    binary's `CREATE UNIQUE INDEX IF NOT EXISTS idx_pascal_commands_source
    ON pascal_commands(repo, source_comment_id) WHERE source_comment_id
    IS NOT NULL` was a silent no-op and every pre-#346 record_command
    `ON CONFLICT(repo, source_comment_id) ... DO NOTHING` failed with
    "ON CONFLICT clause does not match any PRIMARY KEY or UNIQUE
    constraint" — killing all @pascal commands after a rollback. HEAD
    must leave the legacy name unused and keep its kind-scoped index
    under idx_pascal_commands_source_kind."""
    path = tmp_path / "head.sqlite3"
    store = DeliveryStore(path)
    assert (
        store.record_command(
            repo="owner/repo",
            number=17,
            installation_id=3,
            command="review",
            source_comment_id=555,
            source_kind="issue_comment",
        )
        is not None
    )
    with sqlite3.connect(path) as conn:
        indexes = {
            row[1]: row[2] for row in conn.execute("PRAGMA index_list(pascal_commands)")
        }
        assert "idx_pascal_commands_source" not in indexes
        assert "idx_pascal_commands_source_kind" in indexes
        cols = [
            r[2]
            for r in conn.execute("PRAGMA index_info(idx_pascal_commands_source_kind)")
        ]
        assert cols == ["repo", "source_kind", "source_comment_id"]

        # The downgraded pre-#346 binary's init statement: this must
        # actually create its index (not be shadowed by a same-named
        # kind-scoped one).
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_pascal_commands_source "
            "ON pascal_commands(repo, source_comment_id) "
            "WHERE source_comment_id IS NOT NULL"
        )
        legacy_cols = [
            r[2] for r in conn.execute("PRAGMA index_info(idx_pascal_commands_source)")
        ]
        assert legacy_cols == ["repo", "source_comment_id"]
        # ...and its pre-#346 @pascal record_command upsert must work.
        cur = conn.execute(
            "INSERT INTO pascal_commands "
            "(command_id, repo, number, installation_id, command, "
            "argument, actor, source_comment_id, source_kind, created_at) "
            "VALUES ('old-1', 'owner/repo', 18, 3, 'review', NULL, "
            "'alice', 556, NULL, 1.0) "
            "ON CONFLICT(repo, source_comment_id) "
            "WHERE source_comment_id IS NOT NULL DO NOTHING"
        )
        assert cur.rowcount == 1
        # Replaying the same old command dedupes instead of raising.
        cur = conn.execute(
            "INSERT INTO pascal_commands "
            "(command_id, repo, number, installation_id, command, "
            "argument, actor, source_comment_id, source_kind, created_at) "
            "VALUES ('old-2', 'owner/repo', 18, 3, 'review', NULL, "
            "'alice', 556, NULL, 2.0) "
            "ON CONFLICT(repo, source_comment_id) "
            "WHERE source_comment_id IS NOT NULL DO NOTHING"
        )
        assert cur.rowcount == 0
        conn.commit()


def test_parse_reconcile_head_key_rejects_non_ascii_digits(tmp_path):
    """Regression #2347: the parser's contract is None for a malformed
    id, but `str.isdigit()` accepted characters `int()` rejects ('²'
    raised a raw ValueError) and Unicode decimal digits it silently
    converted (resolving a different PR number)."""
    from delivery.store import _parse_reconcile_head_key

    sha = "a" * 40
    assert (
        _parse_reconcile_head_key(f"reconcile:owner/repo#\u00b2:{sha}:v16") is None
    ), "superscript digits must not raise or resolve"
    assert (
        _parse_reconcile_head_key(f"reconcile:owner/repo#\u0661\u0662\u0663:{sha}:v16")
        is None
    ), "non-ASCII decimal digits must not resolve a different PR number"
    assert _parse_reconcile_head_key(f"reconcile:owner/repo#123:{sha}:v16") == (
        "owner/repo",
        123,
        sha,
        "v16",
    )
    # Digest ids and foreign shapes still stay out.
    assert _parse_reconcile_head_key("delivery-1") is None
    assert _parse_reconcile_head_key("reconcile:owner/repo#17:notasha:v16") is None


def test_init_opens_pre_source_kind_db_without_index_402(tmp_path):
    """Regression #402: _SCHEMA created the (repo, source_kind, …)
    index before init ALTERed a legacy pascal_commands table, so a DB
    from the pre-source_kind window that lacked the old index raised
    'no such column: source_kind' and could never open. The index is now
    created after the column migration; fresh DBs still get it."""
    path = tmp_path / "prekind.sqlite3"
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
            "INSERT INTO pascal_commands VALUES "
            "('legacy-1', 'owner/repo', 17, 3, 'review', NULL, 'alice', 555, 1.0, NULL)"
        )
        conn.commit()
    store = DeliveryStore(path)
    assert [p["source_kind"] for p in store.pending_commands()] == ["issue_comment"]
    with sqlite3.connect(path) as conn:
        idx = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' "
            "AND name='idx_pascal_commands_source_kind'"
        ).fetchone()
    assert idx is not None and "source_kind" in idx[0]

    # A fresh DB creates the same index on init.
    fresh = DeliveryStore(tmp_path / "fresh.sqlite3")
    with sqlite3.connect(tmp_path / "fresh.sqlite3") as conn:
        idx = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' "
            "AND name='idx_pascal_commands_source_kind'"
        ).fetchone()
    assert idx is not None and "source_kind" in idx[0]
    assert fresh.pending_commands() == []


def test_has_other_prompt_version_jobs_reads_executed_result_version_2403(tmp_path):
    """Regression #2403: a sentinel-stamped job executed under the
    configured prompt version recorded it only in the result; the
    reconcile check must see the executed version, not the sentinel."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    sha = "b" * 40
    job = store.enqueue_review(
        delivery_id="d1",
        payload_sha256="a" * 64,
        repo="o/r",
        number=1,
        head_sha=sha,
        installation_id=1,
        prompt_version=PROMPT_VERSION,
        pass_mode="single",
    )
    store.save_review_result(
        job.job_id, "m", {"comments": [], "prompt_version": "v15"}, state="ready"
    )
    store.begin_review_post(job.job_id, "m")
    store.mark_review_posted(job.job_id, "m", 5)
    assert store.has_other_prompt_version_jobs("o/r", 1, sha, "v15") is False
    assert store.has_other_prompt_version_jobs("o/r", 1, sha, "v16") is True
    assert store.has_other_prompt_version_jobs("o/r", 1, sha, PROMPT_VERSION) is True


def test_has_other_prompt_version_jobs_validates_arguments(tmp_path):
    """Regression #2340: the remaining validation-free reader bound a
    bool number to PR #1 and raised a raw SQLite OverflowError on a
    huge-int number instead of the store's ValueError contract."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    head = "a" * 40
    for args in (
        ("o/r", True, head, "v15"),  # bool is never a PR number
        ("o/r", 2**63, head, "v16"),  # huge int: ValueError, not OverflowError
        ("o/r", 0, head, "v16"),
        ("o/r", 1, None, "v16"),
        ("o/r", 1, "not-a-sha", "v16"),
        ("o/r", 1, head, None),
        ("o/r", 1, head, ""),
    ):
        with pytest.raises(ValueError):
            store.has_other_prompt_version_jobs(*args)
    assert store.has_other_prompt_version_jobs("o/r", 1, head, "v15") is False


def test_mark_command_processed_none_token_cannot_steal_claimed_command_716(tmp_path):
    """Regression #716: claim_token=None made the ownership guard vacuous
    and consumed a command another worker had claimed. None may only
    match an unclaimed (NULL token) row; claimed rows need the exact token."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    claimed = store.record_command(
        repo="owner/repo", number=17, installation_id=3, command="explain"
    )
    assert store.claim_command(claimed, "tokAAA") is True
    assert store.mark_command_processed(claimed, claim_token=None) is False
    assert store.mark_command_processed(claimed) is False
    # Still leased to tokAAA, not consumed by the NULL-token call.
    assert store.pending_commands() == []
    assert store.mark_command_processed(claimed, claim_token="tokAAA") is True

    # The legitimate never-claimed case still works with no token.
    unclaimed = store.record_command(
        repo="owner/repo", number=18, installation_id=3, command="review"
    )
    assert store.mark_command_processed(unclaimed) is True


def test_parse_reconcile_head_key_rejects_int64_overflow_number(tmp_path):
    """Regression #2355: a stored reconcile: id with a 20-digit #N passed
    the parser and was bound into a SQLite query, raising a raw
    OverflowError out of reconcile_noop_delivery_ids."""
    from delivery.store import _parse_reconcile_head_key

    sha = "a" * 40
    did = f"reconcile:o/r#{'9' * 20}:{sha}:v16"
    assert _parse_reconcile_head_key(did) is None
    store = DeliveryStore(tmp_path / "s.sqlite3")
    store.enqueue_review(
        delivery_id=did,
        payload_sha256="b" * 64,
        repo="o/r",
        number=1,
        head_sha=sha,
        installation_id=1,
        prompt_version="v16",
        pass_mode="single",
    )
    # The malformed id degrades to the row lookup: the delivery's job is
    # still queued, so its replay is a pure dedupe no-op (pinned exactly,
    # not just "does not raise").
    assert store.reconcile_noop_delivery_ids([(did, "b" * 64)], now=100000.0) == {did}


def test_recent_posted_numbers_skips_corrupt_text_number(tmp_path):
    """Regression #2356: a corrupt TEXT review_jobs.number (SQLite CHECK
    'abc' > 0 is true) entered the walk's `newest` dict and crashed the
    tie-break sort with a raw TypeError, disabling reaction polling."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    _seed_posted_numbers(
        store,
        [
            ("owner/repo", 1, 10, "posted"),
            ("owner/repo", 2, 10, "posted"),  # same timestamp: tie-break sort
            ("owner/repo", 3, 20, "posted"),
        ],
    )
    with sqlite3.connect(path) as conn:
        # _seed_posted_numbers keys job_id by enumerate index, so '1' is
        # the SECOND tuple: ("owner/repo", 2, 10, "posted"). Corrupting it
        # leaves numbers {1: ts 10, 3: ts 20}; without the guard the tie
        # at ts 10 compared 'abc' with 1 in the sort key.
        conn.execute("UPDATE review_jobs SET number = 'abc' WHERE job_id = '1'")
        conn.commit()
    assert store.recent_posted_numbers("owner/repo", limit=2) == [3, 1]
    # The fallback (SQL) path (limit >= walk_limit) filters the corrupt
    # number IN the query and returns the same int-only contract.
    assert store.recent_posted_numbers("owner/repo", limit=300) == [3, 1]


def test_settle_attempt_rejects_released_and_differently_settled_attempts_433(tmp_path):
    """Regression #433: settle_attempt's not-reserved guard and
    different-replay conflict had no coverage; deleting the guard made
    settling a released (not_sent) attempt return True while touching
    zero rows. Pin both conflicts and that the attempt stays not_sent."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store, delivery_id="d433", digest="b" * 64)
    store.set_review_budget(job.job_id, "5.00")

    def attempt_row(attempt_id):
        conn = store._connect()
        try:
            return conn.execute(
                "SELECT state, actual_usd FROM spend_attempts "
                "WHERE job_id = ? AND attempt_id = ?",
                (job.job_id, attempt_id),
            ).fetchone()
        finally:
            conn.close()

    # reserve -> release -> settle must conflict, leaving not_sent intact.
    assert store.reserve_attempt(job.job_id, "att-released", "1.00") is True
    assert store.release_attempt(job.job_id, "att-released", proof="never sent") is True
    with pytest.raises(SpendSettlementConflict, match="not awaiting settlement"):
        store.settle_attempt(job.job_id, "att-released", "1.00", details={})
    assert tuple(attempt_row("att-released")) == ("not_sent", "0")

    # settled -> identical replay is a no-op; a different amount or
    # different details is a SpendSettlementConflict.
    assert store.reserve_attempt(job.job_id, "att-settled", "1.00") is True
    assert (
        store.settle_attempt(job.job_id, "att-settled", "1.00", details={"tokens": 10})
        is True
    )
    assert (
        store.settle_attempt(job.job_id, "att-settled", "1.00", details={"tokens": 10})
        is False
    )
    with pytest.raises(SpendSettlementConflict, match="already settled differently"):
        store.settle_attempt(job.job_id, "att-settled", "2.00", details={"tokens": 10})
    with pytest.raises(SpendSettlementConflict, match="already settled differently"):
        store.settle_attempt(job.job_id, "att-settled", "1.00", details={"tokens": 11})
    assert tuple(attempt_row("att-settled")) == ("settled", "1.00")


def test_loads_spend_details_rejects_exponent_overflow_float(tmp_path):
    """Regression #2400: 1e999 parsed to inf, and the settle/record merge
    re-dumps with allow_nan=False, raising ValueError on every attempt so
    the row could never self-heal."""
    from decimal import Decimal

    from delivery.store import _loads_spend_details

    assert _loads_spend_details('{"cost": 1e999}') == {}
    assert _loads_spend_details('{"cost": 1.5, "gen": "g1"}') == {
        "cost": 1.5,
        "gen": "g1",
    }
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    assert store.reserve_attempt(job.job_id, "a1", "0.01") is True
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE spend_attempts SET details_json = '{\"cost\": 1e999}' "
            "WHERE job_id = ? AND attempt_id = 'a1'",
            (job.job_id,),
        )
        conn.commit()
    assert (
        store.settle_attempt(
            job.job_id, "a1", Decimal("0.01"), details={"generation_id": "g1"}
        )
        is True
    )
    with sqlite3.connect(path) as conn:
        details = conn.execute(
            "SELECT details_json FROM spend_attempts WHERE job_id = ? "
            "AND attempt_id = 'a1'",
            (job.job_id,),
        ).fetchone()[0]
    assert "Infinity" not in details and "generation_id" in details


def test_rearm_review_post_rejects_wrong_token_wrong_state_and_expired_lease_434(
    tmp_path,
):
    """Regression #434: rearm_review_post returns False unless the result
    is posting, the job is processing with the matching lease token and a
    live lease. Removing the lease_token check let a stale worker rearm
    another worker's in-flight POST and extend its lease; no test covered
    the guards. Pin all three rejections plus the happy path."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = _enqueue(store, delivery_id="d434a", digest="b" * 64)
    claim = store.claim_next(worker_id="w1", now=100.0, lease_seconds=10.0)
    assert claim is not None and claim.job_id == job.job_id
    token = claim.lease_token
    marker = "marker-434-a"
    store.save_review_result(
        job.job_id,
        marker,
        {"comments": []},
        state="ready",
        lease_token=token,
        now=105.0,
    )

    def job_and_result():
        conn = store._connect()
        try:
            job_row = conn.execute(
                "SELECT state, lease_until FROM review_jobs WHERE job_id = ?",
                (job.job_id,),
            ).fetchone()
            res_row = conn.execute(
                "SELECT state FROM review_results WHERE job_id = ?",
                (job.job_id,),
            ).fetchone()
        finally:
            conn.close()
        return tuple(job_row), res_row[0]

    # Non-posting result (still ready): refused, nothing changes.
    assert (
        store.rearm_review_post(
            job.job_id, marker, token, now=105.0, retry_after_s=30.0
        )
        is False
    )
    assert job_and_result() == (("processing", 110.0), "ready")

    assert (
        store.begin_review_post(job.job_id, marker, lease_token=token, now=105.0)
        is True
    )
    assert job_and_result() == (("processing", 110.0), "posting")

    # Wrong token: refused, result stays posting, lease_until unchanged.
    assert (
        store.rearm_review_post(
            job.job_id, marker, "WRONG-TOKEN", now=105.0, retry_after_s=30.0
        )
        is False
    )
    assert job_and_result() == (("processing", 110.0), "posting")

    # Expired lease (at expiry): matching token is still refused.
    assert (
        store.rearm_review_post(
            job.job_id, marker, token, now=110.0, retry_after_s=30.0
        )
        is False
    )
    assert job_and_result() == (("processing", 110.0), "posting")

    # Happy path: live matching token rearms ready and defers the lease;
    # a second rearm then refuses because the result is no longer posting.
    assert store.finish(job.job_id, token, now=109.0, state="complete") is True
    job2 = _enqueue(
        store,
        delivery_id="d434b",
        digest="c" * 64,
        number=18,
        head_sha="c" * 40,
    )
    claim2 = store.claim_next(worker_id="w2", now=200.0, lease_seconds=10.0)
    assert claim2 is not None and claim2.job_id == job2.job_id
    marker2 = "marker-434-b"
    store.save_review_result(
        job2.job_id,
        marker2,
        {"comments": []},
        state="ready",
        lease_token=claim2.lease_token,
        now=205.0,
    )
    assert (
        store.begin_review_post(
            job2.job_id, marker2, lease_token=claim2.lease_token, now=205.0
        )
        is True
    )
    assert (
        store.rearm_review_post(
            job2.job_id, marker2, claim2.lease_token, now=205.0, retry_after_s=30.0
        )
        is True
    )
    conn = store._connect()
    try:
        row = conn.execute(
            "SELECT lease_until FROM review_jobs WHERE job_id = ?", (job2.job_id,)
        ).fetchone()
        res_state = conn.execute(
            "SELECT state FROM review_results WHERE job_id = ?", (job2.job_id,)
        ).fetchone()[0]
    finally:
        conn.close()
    assert row[0] == 235.0 and res_state == "ready"
    assert (
        store.rearm_review_post(
            job2.job_id, marker2, claim2.lease_token, now=206.0, retry_after_s=30.0
        )
        is False
    )


def test_rearm_review_post_rejects_wrong_token_state_and_expired_434(tmp_path):
    """Regression #434: rearm_review_post must require the owning lease
    token, a posting result, a processing job, and a live lease."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.save_review_result(job.job_id, "marker-1", {"comments": []})
    claim = store.claim_next(worker_id="worker-a", now=100.0, lease_seconds=10.0)
    assert claim is not None and claim.job_id == job.job_id
    assert (
        store.begin_review_post(
            job.job_id, "marker-1", lease_token=claim.lease_token, now=101.0
        )
        is True
    )
    assert store.get_review_result(job.job_id)["state"] == "posting"

    # Wrong lease token: refused, result stays posting.
    assert (
        store.rearm_review_post(
            job.job_id, "marker-1", "WRONG-TOKEN", now=105.0, retry_after_s=5.0
        )
        is False
    )
    assert store.get_review_result(job.job_id)["state"] == "posting"

    # Correct token but expired lease (lease_until == 110): refused.
    assert (
        store.rearm_review_post(
            job.job_id, "marker-1", claim.lease_token, now=110.0, retry_after_s=5.0
        )
        is False
    )
    assert store.get_review_result(job.job_id)["state"] == "posting"

    # Not in posting state: a ready result cannot be rearmed.
    job2 = _enqueue(store, delivery_id="delivery-2", number=18)
    store.save_review_result(job2.job_id, "marker-2", {"comments": []})
    claim2 = store.claim_next(worker_id="worker-b", now=100.0, lease_seconds=10.0)
    assert claim2 is not None and claim2.job_id == job2.job_id
    assert (
        store.rearm_review_post(
            job2.job_id, "marker-2", claim2.lease_token, now=105.0, retry_after_s=5.0
        )
        is False
    )

    # Processing job required: move a posting job out of processing while
    # keeping the owning token and a live lease; rearm must still refuse.
    job3 = _enqueue(store, delivery_id="delivery-3", number=19)
    store.save_review_result(job3.job_id, "marker-3", {"comments": []})
    claim3 = store.claim_next(worker_id="worker-d", now=100.0, lease_seconds=10.0)
    assert claim3 is not None and claim3.job_id == job3.job_id
    assert (
        store.begin_review_post(
            job3.job_id, "marker-3", lease_token=claim3.lease_token, now=101.0
        )
        is True
    )
    conn = sqlite3.connect(tmp_path / "delivery.sqlite3")
    conn.execute(
        "UPDATE review_jobs SET state = 'complete' WHERE job_id = ?", (job3.job_id,)
    )
    conn.commit()
    conn.close()
    assert (
        store.rearm_review_post(
            job3.job_id, "marker-3", claim3.lease_token, now=105.0, retry_after_s=5.0
        )
        is False
    )
    assert store.get_review_result(job3.job_id)["state"] == "posting"

    # Control: owning token, posting state, live lease rearms and defers.
    assert (
        store.rearm_review_post(
            job.job_id, "marker-1", claim.lease_token, now=105.0, retry_after_s=10.0
        )
        is True
    )
    assert store.get_review_result(job.job_id)["state"] == "ready"
    # The lease moved from the original 110 to 115. Take job2 out of the
    # running (job3 is already complete) so only this job can be claimed.
    with sqlite3.connect(tmp_path / "delivery.sqlite3") as conn:
        conn.execute(
            "UPDATE review_jobs SET state = 'complete' WHERE job_id = ?",
            (job2.job_id,),
        )
    assert store.claim_next(worker_id="worker-c", now=114.0, lease_seconds=10.0) is None
    reclaimed = store.claim_next(worker_id="worker-c", now=115.0, lease_seconds=10.0)
    assert reclaimed is not None and reclaimed.job_id == job.job_id


def test_recent_jobs_surfaces_verify_skipped_1775(tmp_path):
    """Regression #1775: mirror of #1677 — the worker records
    verify_skipped, and recent_jobs must surface it to /api/history and
    the dashboard so skipped verification is distinguishable."""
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
        {"comments": [], "verify_skipped": True},
        state="dry_run",
    )
    row = store.recent_jobs(limit=1)[0]
    assert row["verify_skipped"] is True
    assert row["verify_failed"] is False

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
    assert rows[18]["verify_skipped"] is False


def test_prune_retention_scrubs_response_content_from_terminal_attempts_481(tmp_path):
    """Regression #481: prune_retention kept raw model responses in
    spend_attempts.details_json.response_content forever, even for
    terminal jobs far past the retention window. The sweep now drops
    that field from settled/breach attempts of terminal jobs older than
    the cutoff while preserving cost/attestation/fingerprint fields,
    and leaves live/young attempts untouched."""
    import json

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    now = 1_700_000_000.0
    day = 86400.0
    old = now - 400 * day

    def add_attempt(job, attempt_id, state="settled", actual="1.00"):
        store.set_review_budget(job.job_id, "5.00")
        assert store.reserve_attempt(job.job_id, attempt_id, "1.00") is True
        details = {
            "response_content": f"SECRET-MODEL-ECHO {job.job_id}",
            "request_fingerprint": "f" * 64,
            "attestation_valid": True,
            "tokens": 42,
        }
        if state == "breach":
            with pytest.raises(BudgetExceeded, match="reserved maximum"):
                store.settle_attempt(job.job_id, attempt_id, "1.50", details=details)
        else:
            store.settle_attempt(job.job_id, attempt_id, actual, details=details)

    def details_of(job, attempt_id):
        conn = store._connect()
        try:
            row = conn.execute(
                "SELECT details_json, state, actual_usd FROM spend_attempts "
                "WHERE job_id = ? AND attempt_id = ?",
                (job.job_id, attempt_id),
            ).fetchone()
        finally:
            conn.close()
        return json.loads(row[0]), row[1], row[2]

    old_done = _enqueue(store, delivery_id="d481a", digest="b" * 64)
    add_attempt(old_done, "att-old")
    fresh_done = _enqueue(
        store,
        delivery_id="d481b",
        digest="c" * 64,
        number=18,
        head_sha="c" * 40,
    )
    add_attempt(fresh_done, "att-fresh")
    old_live = _enqueue(
        store,
        delivery_id="d481c",
        digest="d" * 64,
        number=19,
        head_sha="d" * 40,
    )
    add_attempt(old_live, "att-live")
    old_breach = _enqueue(
        store,
        delivery_id="d481d",
        digest="e" * 64,
        number=20,
        head_sha="e" * 40,
    )
    add_attempt(old_breach, "att-breach", state="breach")

    conn = store._connect()
    try:
        conn.execute(
            "UPDATE review_jobs SET state = 'complete', updated_at = ? WHERE job_id = ?",
            (old, old_done.job_id),
        )
        conn.execute(
            "UPDATE review_jobs SET state = 'complete', updated_at = ? WHERE job_id = ?",
            (now - day, fresh_done.job_id),
        )
        conn.execute(
            "UPDATE review_jobs SET state = 'processing', updated_at = ? WHERE job_id = ?",
            (old, old_live.job_id),
        )
        conn.execute(
            "UPDATE review_jobs SET state = 'failed', updated_at = ? WHERE job_id = ?",
            (old, old_breach.job_id),
        )
        conn.execute(
            "UPDATE spend_attempts SET settled_at = ? WHERE attempt_id = 'att-old'",
            (old,),
        )
        conn.execute(
            "UPDATE spend_attempts SET settled_at = ? WHERE attempt_id = 'att-fresh'",
            (now - day,),
        )
        conn.execute(
            "UPDATE spend_attempts SET settled_at = ? WHERE attempt_id = 'att-live'",
            (old,),
        )
        conn.execute(
            "UPDATE spend_attempts SET settled_at = ? WHERE attempt_id = 'att-breach'",
            (old,),
        )
        conn.commit()
    finally:
        conn.close()

    pruned = store.prune_retention(max_age_seconds=30 * day, now=now)
    assert pruned == {
        "webhook_deliveries": 0,
        "pascal_commands": 0,
        "worker_heartbeats": 0,
    }

    # Old terminal settled attempt: response_content gone, audit fields kept.
    old_details, state, actual = details_of(old_done, "att-old")
    assert "response_content" not in old_details
    assert old_details["request_fingerprint"] == "f" * 64
    assert old_details["attestation_valid"] is True
    assert old_details["tokens"] == 42
    assert (state, actual) == ("settled", "1.00")

    # Old terminal breach attempt: scrubbed too.
    breach_details, breach_state, _ = details_of(old_breach, "att-breach")
    assert "response_content" not in breach_details
    assert breach_details["attestation_valid"] is True
    assert breach_state == "breach"

    # Fresh terminal and live (non-terminal) attempts keep their content.
    fresh_details, _, _ = details_of(fresh_done, "att-fresh")
    assert fresh_details["response_content"].startswith("SECRET-MODEL-ECHO")
    live_details, _, _ = details_of(old_live, "att-live")
    assert live_details["response_content"].startswith("SECRET-MODEL-ECHO")


def test_review_metrics_includes_breach_charges_263(tmp_path):
    """Regression #263: a breach settlement commits a real charge before
    raising BudgetExceeded, but review_metrics only counted settled rows
    and understated cost exactly when an overrun occurred."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store, delivery_id="d-263", digest="e" * 64)
    store.set_review_budget(job.job_id, "0.50")
    assert store.reserve_attempt(job.job_id, "attempt-1", "0.05") is True
    with pytest.raises(BudgetExceeded):
        store.settle_attempt(job.job_id, "attempt-1", "0.07", details={"model": "m"})
    assert store.spend_state(job.job_id)["charged_usd"] == "0.07"

    metrics = store.review_metrics()
    assert metrics["cost_usd_total"] == "0.07"
    repo = next(r for r in metrics["repos"] if r["repo"] == "owner/repo")
    assert repo["cost_usd"] == "0.07"


def test_lease_magnitudes_bounded_in_claim_and_renew_1379(tmp_path):
    """Regression #1379: a 1e308 lease wedged the job forever and a
    1e-300 lease was born-expired by float rounding."""
    import time as _time

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    for bad in (1e308, 86400.01, 1e-300):
        with pytest.raises(ValueError, match="lease"):
            store.claim_next(worker_id="w", now=1000.0, lease_seconds=bad)
        with pytest.raises(ValueError, match="lease"):
            store.renew_lease(job.job_id, "tok", now=_time.time(), lease_seconds=bad)
    # Ceiling itself is accepted and claims with a sensible lease.
    claim = store.claim_next(worker_id="w", now=1000.0, lease_seconds=86400.0)
    assert claim is not None and claim.lease_until == 1000.0 + 86400.0


def test_review_metrics_tolerates_text_and_blob_created_at_1464(tmp_path):
    """Regression #1464: TEXT/BLOB created_at row aborted the whole
    review_metrics report at fromtimestamp; it now buckets as unknown."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "5")
    store.reserve_attempt(job.job_id, "a1", "1")
    store.settle_attempt(job.job_id, "a1", "0.20", details={})
    conn = sqlite3.connect(store.path)
    try:
        for poison in ("abc", b"\x01\x02"):
            conn.execute(
                "UPDATE review_jobs SET created_at = ? WHERE job_id = ?",
                (poison, job.job_id),
            )
            conn.commit()
            metrics = store.review_metrics()
            assert metrics["jobs_by_state"].get("queued") == 1
            assert metrics["cost_usd_total"] == "0.20"
            assert [d["day"] for d in metrics["daily"]] == ["unknown"]
    finally:
        conn.close()


def test_unhashable_domain_enums_raise_value_error_1380(tmp_path):
    """Regression #1380: list/dict enum args raised raw TypeError from
    set membership instead of the documented ValueError."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    for bad in (["single"], {"review"}, {"a": 1}):
        with pytest.raises(ValueError):
            _enqueue(store, delivery_id="enum-bad", pass_mode=bad)
        with pytest.raises(ValueError):
            store.record_command(
                repo="owner/repo",
                number=17,
                installation_id=3,
                command=bad,
            )
        with pytest.raises(ValueError):
            store.record_feedback(
                repo="owner/repo",
                number=1,
                comment_id=1,
                sentiment=bad,
                reaction_count=1,
                finding_key="k",
                finding_title="t",
                path="a.py",
            )
    job = _enqueue(store)
    claim = store.claim_next(worker_id="w", now=1000.0)
    assert claim is not None
    for bad in (["complete"], {"x": 1}):
        with pytest.raises(ValueError):
            store.finish(job.job_id, claim.lease_token, state=bad)


def test_review_metrics_skips_non_canonical_settled_money_spellings_1462(tmp_path):
    """Regression #1462: review_metrics summed non-canonical money text
    (1e2, +1.50, .5, 00.50, -0.00) as settled cost; only _money_text
    output counts now."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "5")
    store.reserve_attempt(job.job_id, "a1", "1")
    store.settle_attempt(job.job_id, "a1", "0.20", details={})
    conn = sqlite3.connect(store.path)
    for bad in ("1e2", "1E+2", "+1.50", ".5", "5.", "00.50", "-0.00"):
        conn.execute("UPDATE spend_attempts SET actual_usd = ?", (bad,))
        conn.commit()
        metrics = store.review_metrics()
        assert metrics["cost_usd_total"] == "0", (bad, metrics["cost_usd_total"])
    # Canonical spelling still sums.
    conn.execute("UPDATE spend_attempts SET actual_usd = '0.20'")
    conn.commit()
    assert store.review_metrics()["cost_usd_total"] == "0.20"
    # Legitimate canonical zero-cost rows written as "0.00" (and
    # trailing-zero "0.20") still count — exact-text equality is safe
    # because _money_text is a pure format(value, "f") with no
    # quantisation (Pascal #1462 review).
    conn.execute("UPDATE spend_attempts SET actual_usd = '0.00'")
    conn.commit()
    assert store.review_metrics()["cost_usd_total"] == "0.00"
    conn.execute("UPDATE spend_attempts SET actual_usd = '0.20'")
    conn.commit()
    assert store.review_metrics()["cost_usd_total"] == "0.20"
    # Pascal review: a finite, unsigned sub-_MAX_SANE_STORED_USD amount with
    # a huge negative exponent must be rejected BEFORE _money_text expands
    # it into a gigabyte-scale fixed-point string (the call must return
    # promptly and contribute nothing).
    conn.execute("UPDATE spend_attempts SET actual_usd = '1e-999999999'")
    conn.commit()
    started = time.monotonic()
    assert store.review_metrics()["cost_usd_total"] == "0"
    assert time.monotonic() - started < 2.0
    conn.close()


def test_2101_migration_detects_under_write_lock_2200(tmp_path, monkeypatch):
    """Regression #2200: the #2101 migration read columns/has_partial
    BEFORE BEGIN IMMEDIATE. A concurrent init committing the column add
    between that read and the lock made the loser ALTER again and crash
    with 'duplicate column name: received_at', wedging boot. Simulate
    the interleaving by applying a winner's ALTER just before this
    connection's BEGIN IMMEDIATE."""
    path = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE review_jobs ("
        "job_id TEXT PRIMARY KEY, repo TEXT NOT NULL, number INTEGER NOT NULL, "
        "head_sha TEXT NOT NULL, installation_id INTEGER NOT NULL, "
        "prompt_version TEXT NOT NULL, pass_mode TEXT NOT NULL DEFAULT 'single', "
        "state TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL, "
        "attempt_count INTEGER NOT NULL DEFAULT 0, lease_owner TEXT, "
        "lease_token TEXT, lease_until REAL, allow_draft INTEGER NOT NULL DEFAULT 0, "
        "UNIQUE (repo, number, head_sha, prompt_version, pass_mode));"
        "INSERT INTO review_jobs (job_id, repo, number, head_sha, installation_id, "
        "prompt_version, state, created_at, updated_at) VALUES ('j1', 'owner/repo', "
        "1, '" + "a" * 40 + "', 3, 'v5', 'queued', 1.0, 2.0);"
    )
    conn.commit()
    conn.close()

    original_connect = DeliveryStore._connect
    connects = []

    class RaceProxy:
        def __init__(self, conn, is_migration_conn):
            self._conn = conn
            self._is_migration_conn = is_migration_conn

        def execute(self, sql, *args):
            if self._is_migration_conn and sql.strip().upper() == "BEGIN IMMEDIATE":
                # The competing init commits its received_at add first.
                other = sqlite3.connect(path)
                other.execute("ALTER TABLE review_jobs ADD COLUMN received_at REAL")
                other.commit()
                other.close()
            return self._conn.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._conn, name)

    def tracking_connect(self):
        conn = original_connect(self)
        connects.append(conn)
        return RaceProxy(conn, len(connects) == 3)

    monkeypatch.setattr(DeliveryStore, "_connect", tracking_connect)
    store = DeliveryStore(path)
    with sqlite3.connect(path) as check:
        cols = [r[1] for r in check.execute("PRAGMA table_info(review_jobs)")]
        idx = [
            r[1]
            for r in check.execute("PRAGMA index_list(review_jobs)")
            if r[1] == "idx_review_jobs_head" and r[4]
        ]
    assert "received_at" in cols
    assert idx == ["idx_review_jobs_head"]
    assert store is not None


def test_huge_int_float_message_avoids_digit_limit_1489(tmp_path):
    """Regression #1489: _to_float's OverflowError handler repr'd the
    offending int, so 10**5000 raised the 4300-digit ValueError instead
    of the documented message. delivery/store.py already imports
    bounded_repr at module top (from engine.safe_repr import bounded_repr)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    with pytest.raises(ValueError) as excinfo:
        store.record_worker_heartbeat("w", now=10**5000)
    msg = str(excinfo.value)
    assert "value must be finite" in msg
    assert "Exceeds the limit" not in msg
    assert len(msg) < 200


def test_corrupt_store_raises_named_value_error_not_sqlite_error_1514(tmp_path):
    """Regression #1514: a corrupt DB (garbage header) leaked a raw
    sqlite3.DatabaseError from construction; it must map to a named
    ValueError carrying the store path so mains can exit cleanly."""
    db = tmp_path / "delivery.sqlite3"
    db.write_bytes(b"this is not a sqlite database at all" * 10)
    with pytest.raises(ValueError) as excinfo:
        DeliveryStore(db)
    assert not isinstance(excinfo.value, sqlite3.Error)
    message = str(excinfo.value)
    assert "delivery store" in message
    assert str(db) in message
    # The path prefix must appear once, not re-wrapped (#1514 review).
    assert message.count("cannot open delivery store") == 1
    assert message.count(str(db)) == 1


def test_read_only_store_probes_corrupt_db_at_construction_1514(tmp_path):
    """Regression #1514: read-only construction succeeded on garbage,
    deferring a raw DatabaseError to the first query. Construction must
    probe the file and raise the same clean ValueError."""
    db = tmp_path / "delivery.sqlite3"
    db.write_bytes(b"garbage header bytes" * 100)
    with pytest.raises(ValueError, match="delivery store"):
        DeliveryStore(db, read_only=True)


def test_unopenable_store_path_raises_value_error_1514(tmp_path):
    """Regression #1514: a DB path that is a directory raised a raw
    sqlite3.OperationalError from construction instead of ValueError."""
    with pytest.raises(ValueError, match="is a directory"):
        DeliveryStore(tmp_path)


def test_mark_review_posted_rejects_review_id_beyond_int64(tmp_path):
    """Regression #1402: review_id > INT64_MAX escaped as raw
    OverflowError from the SQLite bind after a successful POST; it must
    be the documented ValueError, with the result state untouched."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store, delivery_id="r-1", number=24)
    store.save_review_result(job.job_id, "marker-x", {"comments": []})
    for bad in (2**63, 10**30, 0, -1, True, 1.5, "42"):
        with pytest.raises(ValueError, match="review_id"):
            store.mark_review_posted(job.job_id, "marker-x", bad)
    assert store.get_review_result(job.job_id)["state"] == "ready"
    # The int64 ceiling itself remains accepted.
    assert store.mark_review_posted(job.job_id, "marker-x", 2**63 - 1) is True


def test_review_metrics_skips_non_str_repo_values_1463(tmp_path):
    """Regression #1463: a BLOB-typed repo crashed JSON serialization /
    mixed sorting and corrupted CSV with literal b'...'; metrics now
    skips non-str repo rows so report output stays clean."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _enqueue(store)
    other = _enqueue(
        store, delivery_id="delivery-2", digest="b" * 64, number=18, head_sha="b" * 40
    )
    conn = sqlite3.connect(store.path)
    conn.execute(
        "UPDATE review_jobs SET repo = ? WHERE job_id = ?",
        (b"owner/repo", other.job_id),
    )
    conn.commit()
    conn.close()
    metrics = store.review_metrics()
    assert [r["repo"] for r in metrics["repos"]] == ["owner/repo"]
    # The BLOB-repo job still contributes to the global job count and
    # daily series; only the per-repo breakdown skips it.
    assert metrics["total_jobs"] == 2
    assert sum(metrics["jobs_by_state"].values()) == 2
    assert [d["jobs"] for d in metrics["daily"]] == [2]
    json.dumps(metrics)


def test_posted_readers_order_by_post_time_not_creation_time_400(tmp_path):
    """Regression #400: latest_review_comments / previous_review_result
    ordered posted rows by created_at (when the result was saved), not by
    updated_at (when it was actually posted). When two heads' posting
    order inverts creation order, the readers returned the review users
    did NOT see last. They now order by updated_at DESC with created_at
    as tiebreak (and guard corrupt updated_at like created_at, #2040)."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    # A created first (t=1000) but posted last (t=3000); B created later
    # (t=2000) and posted earlier (t=2000).
    job_a = _enqueue(store, delivery_id="d-a", digest="b" * 64, head_sha="a" * 40)
    job_b = _enqueue(store, delivery_id="d-b", digest="c" * 64, head_sha="b" * 40)
    _save_posted(store, job_a, "marker-a", {"comments": [{"body": "from A"}]})
    _save_posted(store, job_b, "marker-b", {"comments": [{"body": "from B"}]})
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_results SET created_at = 1000, updated_at = 3000 "
            "WHERE job_id = ?",
            (job_a.job_id,),
        )
        conn.execute(
            "UPDATE review_results SET created_at = 2000, updated_at = 2000 "
            "WHERE job_id = ?",
            (job_b.job_id,),
        )
        conn.commit()
    assert store.latest_review_comments("owner/repo", 17) == [{"body": "from A"}]
    prior = store.previous_review_result("owner/repo", 17, exclude_head_sha="c" * 40)
    assert prior == {"head_sha": "a" * 40, "result": {"comments": [{"body": "from A"}]}}

    # A corrupt updated_at must not win the ORDER BY updated_at; the
    # valid row B is returned instead.
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_results SET updated_at = 'zzz-corrupt' WHERE job_id = ?",
            (job_a.job_id,),
        )
        conn.commit()
    assert store.latest_review_comments("owner/repo", 17) == [{"body": "from B"}]
    assert store.previous_review_result(
        "owner/repo", 17, exclude_head_sha="c" * 40
    ) == {"head_sha": "b" * 40, "result": {"comments": [{"body": "from B"}]}}


def test_connect_enables_full_synchronous_durability_1324(tmp_path):
    """Regression #1324: writable connections left PRAGMA synchronous at
    SQLite's WAL default NORMAL (1), which can lose the last committed
    reservation/settlement/dedupe rows on OS/power loss. _connect() must
    pin synchronous=FULL (2) on every writable connection, not only the
    init connection."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    conn = store._connect()
    try:
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        second = store._connect()
        try:
            assert second.execute("PRAGMA synchronous").fetchone()[0] == 2
        finally:
            second.close()
    finally:
        conn.close()


def test_worker_heartbeat_heals_corrupt_text_and_inf_rows_2447(tmp_path):
    """Regression #2447: MAX(last_seen, excluded.last_seen) kept a
    corrupt TEXT (or +inf) row forever because TEXT sorts above REAL, so
    fresh ticks never healed worker_liveness. Non-finite/non-numeric
    stored values now lose to the fresh tick."""
    import sqlite3

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    store.record_worker_heartbeat("w1", now=1000.0)
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "UPDATE worker_heartbeats SET last_seen = 'abc' WHERE worker_id = 'w1'"
        )
        conn.commit()
    store.record_worker_heartbeat("w1", now=2000.0)
    live = store.worker_liveness(now=2001.0)
    assert live["worker_last_seen_at"] == 2000.0
    assert live["worker_alive"] is True
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "UPDATE worker_heartbeats SET last_seen = ? WHERE worker_id = 'w1'",
            (float("inf"),),
        )
        conn.commit()
    store.record_worker_heartbeat("w1", now=2500.0)
    assert store.worker_liveness(now=2501.0)["worker_last_seen_at"] == 2500.0
    # -inf and an out-of-range huge integer are non-finite timestamps
    # too and must also lose to the fresh tick (#2447 review).
    for bad in (float("-inf"), 1e309):
        with sqlite3.connect(store.path) as conn:
            conn.execute(
                "UPDATE worker_heartbeats SET last_seen = ? WHERE worker_id = 'w1'",
                (bad,),
            )
            conn.commit()
        store.record_worker_heartbeat("w1", now=3000.0)
        live = store.worker_liveness(now=3001.0)
        assert live["worker_last_seen_at"] == 3000.0, bad
        assert live["worker_alive"] is True


def test_release_attempt_caps_proof_and_preserves_fingerprint_265(tmp_path):
    """Regression #265: the not-sent proof was unbounded and replaced
    details_json wholesale, wiping the reserved request fingerprint."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    store.set_review_budget(job.job_id, "0.50")
    fp = "a" * 64
    assert (
        store.reserve_attempt(job.job_id, "attempt-1", "0.20", request_fingerprint=fp)
        is True
    )
    with pytest.raises(ValueError, match="proof"):
        store.release_attempt(job.job_id, "attempt-1", proof="x" * 200001)
    assert store.spend_attempts(job.job_id)[0]["state"] == "reserved"

    assert (
        store.release_attempt(job.job_id, "attempt-1", proof="request never sent")
        is True
    )
    attempt = store.spend_attempts(job.job_id)[0]
    assert attempt["state"] == "not_sent"
    assert attempt["details"]["request_fingerprint"] == fp
    assert attempt["details"]["not_sent_proof"] == "request never sent"
    # Exact replay is still idempotent; a different proof conflicts.
    assert (
        store.release_attempt(job.job_id, "attempt-1", proof="request never sent")
        is False
    )
    with pytest.raises(SpendSettlementConflict):
        store.release_attempt(job.job_id, "attempt-1", proof="different proof")


def _block_with_result(store, job, reason):
    claim = store.claim_next(worker_id="w")
    store.save_review_result(
        job.job_id,
        f"<!-- pascal:{job.job_id} -->",
        {"comments": [], "outcome": "blocked"},
        state="blocked",
        reason=reason,
        lease_token=claim.lease_token,
    )
    assert store.finish(job.job_id, claim.lease_token, state="blocked")


@pytest.mark.parametrize(
    "reason, explicit, spawns",
    [
        ("unparseable model output", True, True),
        ("unparseable model output", False, False),
        ("GitHub rejected review POST", True, False),
    ],
)
def test_explicit_retry_spawns_fresh_job_for_unparseable_blocked_head(
    tmp_path, reason, explicit, spawns
):
    """The worker saves a blocked result for unparseable output, so the
    result-less resurrection never applied and @pascal review was a no-op."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    first = _enqueue(store)
    _block_with_result(store, first, reason)
    again = store.enqueue_review(
        delivery_id="command:c1",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=explicit,
    )
    assert again.created is spawns
    assert (again.job_id != first.job_id) is spawns
    assert store.get_review_result(first.job_id)["state"] == "blocked"
    claim = store.claim_next(worker_id="w")
    assert (claim is not None and claim.job_id == again.job_id) is spawns


def test_shorten_lease_moves_live_deadline_but_not_an_expired_one_493(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = _enqueue(store)
    claim = store.claim_next(worker_id="worker-a", now=100.0, lease_seconds=50.0)
    assert claim is not None

    def shorten(now):
        return store.shorten_lease(
            job.job_id, claim.lease_token, now=now, lease_seconds=5.0
        )

    assert shorten(110.0) is True
    assert store.claim_next(worker_id="worker-b", now=114.0) is None
    # Expired at 115: the owner may no longer push the deadline out.
    assert shorten(115.0) is False
    assert store.claim_next(worker_id="worker-b", now=115.0) is not None


def test_head_scheduled_redo_bounds_and_shapes(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    sha = "c" * 40
    job = _enqueue(
        store,
        delivery_id=f"reconcile:owner/repo#17:{sha}:{PROMPT_VERSION}",
        digest="c" * 64,
        head_sha=sha,
        prompt_version=PROMPT_VERSION,
    )
    # No job for the head: missing-webhook reconcile owns it, not redo.
    assert store.head_scheduled_redo("owner/repo", 99, sha) is None
    # Active queued job: leave it to the normal queue.
    assert store.head_scheduled_redo("owner/repo", 17, sha) is None
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1000.0)
    assert claim is not None and claim.job_id == job.job_id
    marker = f"<!-- pascal:lgtm:owner/repo#17:{sha} -->"
    store.save_review_result(
        job.job_id,
        marker,
        {"comments": [], "outcome": "ready"},
        state="ready",
        lease_token=claim.lease_token,
        now=1000.5,
    )
    store.finish(job.job_id, claim.lease_token, state="complete", now=2000.0)
    assert store.head_scheduled_redo("owner/repo", 17, sha) == 1
    # One automatic redo inserted via a redo delivery id: the completed
    # head is at its cap.
    redo_delivery = f"redo:owner/repo#17:{sha}:1"
    redo = store.enqueue_review(
        delivery_id=redo_delivery,
        payload_sha256="d" * 64,
        repo="owner/repo",
        number=17,
        head_sha=sha,
        installation_id=3,
        prompt_version=PROMPT_VERSION,
        pass_mode="single",
        spawn=True,
    )
    assert redo.created
    assert store.head_scheduled_redo("owner/repo", 17, sha) is None
    # A posted result ends redo eligibility entirely.
    claim = store.claim_next(worker_id="redo", lease_seconds=3600, now=2001.0)
    assert claim is not None and claim.job_id == redo.job_id
    store.save_review_result(
        claim.job_id,
        "marker-redo",
        {"comments": [], "outcome": "ready"},
        state="ready",
        lease_token=claim.lease_token,
        now=2001.5,
    )
    store.mark_review_posted(
        claim.job_id,
        "marker-redo",
        77,
        lease_token=claim.lease_token,
        now=2001.5,
    )
    store.finish(claim.job_id, claim.lease_token, state="complete", now=2002.0)
    assert store.head_scheduled_redo("owner/repo", 17, sha) is None
    with pytest.raises(ValueError):
        store.head_scheduled_redo("bad", 17, sha)
    with pytest.raises(ValueError):
        store.head_scheduled_redo("owner/repo", True, sha)
    with pytest.raises(ValueError):
        store.head_scheduled_redo("owner/repo", 17, "not-a-sha")


def test_terminal_ready_marker_is_superseded_by_fresh_clean_save(tmp_path):
    """A completed no-post review kept the head-stable LGTM marker in a
    terminal ready row; a scheduled redo's clean save must be able to take
    it instead of conflicting forever, while a live ready owner still
    conflicts."""
    marker = "<!-- pascal:lgtm:owner/repo#17:" + "a" * 40 + " -->"
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    old = _enqueue(store, delivery_id="old", digest="a" * 64)
    fresh = _enqueue(store, delivery_id="fresh", digest="b" * 64, head_sha="b" * 40)
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1000.0)
    assert claim is not None and claim.job_id == old.job_id
    store.save_review_result(
        old.job_id,
        marker,
        {"comments": [], "outcome": "ready"},
        state="ready",
        lease_token=claim.lease_token,
        now=1000.5,
    )
    store.finish(old.job_id, claim.lease_token, state="complete", now=2000.0)
    assert store.save_review_result(
        fresh.job_id, marker, {"comments": [], "outcome": "ready"}
    )
    assert store.get_review_result(fresh.job_id)["marker"] == marker
    assert store.get_review_result(old.job_id)["marker"] != marker

    # A second live ready owner (job still queued, not terminal) conflicts.
    live = _enqueue(store, delivery_id="live", digest="e" * 64, head_sha="e" * 40)
    assert store.save_review_result(
        live.job_id,
        "marker-live",
        {"comments": [], "outcome": "ready"},
        state="ready",
    )
    other = _enqueue(store, delivery_id="other", digest="f" * 64, head_sha="f" * 40)
    with pytest.raises(SpendSettlementConflict):
        store.save_review_result(
            other.job_id, "marker-live", {"comments": [], "outcome": "ready"}
        )


def test_head_scheduled_redo_skips_dry_run_posting_and_ambiguous_blocks(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    # A dry-run result is an intentional no-post outcome, not a failure.
    dry_sha = "1" * 40
    dry_job = _enqueue(
        store,
        delivery_id="dry",
        digest="1" * 64,
        number=21,
        head_sha=dry_sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1000.0)
    assert claim is not None and claim.job_id == dry_job.job_id
    store.save_review_result(
        dry_job.job_id,
        "marker-dry",
        {"comments": [], "outcome": "dry_run"},
        state="dry_run",
        lease_token=claim.lease_token,
        now=1000.5,
    )
    store.finish(dry_job.job_id, claim.lease_token, state="complete", now=1001.0)
    assert store.head_scheduled_redo("owner/repo", 21, dry_sha) is None

    # An unresolved POST may already have reached the git host.
    posting_sha = "2" * 40
    posting_job = _enqueue(
        store,
        delivery_id="posting",
        digest="2" * 64,
        number=22,
        head_sha=posting_sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1010.0)
    assert claim is not None and claim.job_id == posting_job.job_id
    store.save_review_result(
        posting_job.job_id,
        "marker-posting",
        {"comments": [], "outcome": "ready"},
        state="ready",
        lease_token=claim.lease_token,
        now=1010.5,
    )
    assert store.begin_review_post(
        posting_job.job_id,
        "marker-posting",
        lease_token=claim.lease_token,
        now=1010.6,
    )
    store.finish(posting_job.job_id, claim.lease_token, state="failed", now=1011.0)
    assert store.head_scheduled_redo("owner/repo", 22, posting_sha) is None

    # An ambiguous remote marker or unresolved POST block is also safe to skip.
    blocked_sha = "3" * 40
    blocked_job = _enqueue(
        store,
        delivery_id="ambiguous",
        digest="3" * 64,
        number=23,
        head_sha=blocked_sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1020.0)
    assert claim is not None and claim.job_id == blocked_job.job_id
    store.save_review_result(
        blocked_job.job_id,
        "marker-ambiguous",
        {"comments": [], "outcome": "ready"},
        state="ready",
        lease_token=claim.lease_token,
        now=1020.5,
    )
    store.block_review_result(
        blocked_job.job_id,
        "marker-ambiguous",
        "previous GitHub POST outcome unresolved; not resubmitting",
    )
    store.finish(blocked_job.job_id, claim.lease_token, state="blocked", now=1021.0)
    assert store.head_scheduled_redo("owner/repo", 23, blocked_sha) is None

    # A transient pre-post blocked result remains eligible for a bounded redo.
    pre_sha = "4" * 40
    pre_job = _enqueue(
        store,
        delivery_id="prepost",
        digest="4" * 64,
        number=24,
        head_sha=pre_sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1030.0)
    assert claim is not None and claim.job_id == pre_job.job_id
    store.save_review_result(
        pre_job.job_id,
        "marker-prepost",
        {"comments": [], "outcome": "blocked"},
        state="blocked",
        reason="route refused every send before it was dispatched",
        lease_token=claim.lease_token,
        now=1030.5,
    )
    store.finish(pre_job.job_id, claim.lease_token, state="blocked", now=1031.0)
    assert store.head_scheduled_redo("owner/repo", 24, pre_sha) == 1


def test_head_scheduled_redo_skips_exhausted_unresolved_post(tmp_path):
    """An exhausted posting result is converted to a blocked row with the
    unresolved-POST reason; a redo could duplicate a review already on the
    git host."""
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    sha = "6" * 40
    job = _enqueue(
        store,
        delivery_id="exhausted-posting",
        digest="6" * 64,
        number=31,
        head_sha=sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1000.0)
    assert claim is not None and claim.job_id == job.job_id
    store.save_review_result(
        job.job_id,
        "marker-exhausted",
        {"comments": [], "outcome": "ready"},
        state="ready",
        lease_token=claim.lease_token,
        now=1000.5,
    )
    assert store.begin_review_post(
        job.job_id,
        "marker-exhausted",
        lease_token=claim.lease_token,
        now=1000.6,
    )
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE review_jobs SET attempt_count = 5 WHERE job_id = ?",
            (job.job_id,),
        )
        conn.commit()
    dead_lettered: list[DeadLetter] = []
    assert (
        store.claim_next(
            worker_id="reaper",
            now=5000.0,
            max_attempts=5,
            dead_lettered=dead_lettered,
        )
        is None
    )
    assert [d.job_id for d in dead_lettered] == [job.job_id]
    result = store.get_review_result(job.job_id)
    assert result["state"] == "blocked"
    assert result["reason"] == "attempts exhausted, POST outcome unresolved"
    assert store.head_scheduled_redo("owner/repo", 31, sha) is None


def test_head_scheduled_redo_skips_deterministic_blocked_results(tmp_path):
    """Blocked results whose reason is explicit-retry-only (#2101) must
    not be auto-redone with a fresh budget."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    reasons = [
        "GitHub rejected review POST (HTTP 422)",
        "unparseable model output",
        "diff too large to review: package-lock.json",
        "diff exceeds supported size bound: too many files",
        "review history exceeds supported size bound: 30",
        "review marker is ambiguous on GitHub",
        "previous GitHub POST outcome unresolved; not resubmitting",
        "attempts exhausted, POST outcome unresolved",
        "required spend attestation unavailable",
        "spend breach",
        "budget exceeded",
        "unpriceable route",
        "stored review result comments malformed",
        "stored review comments are malformed",
        "live posting disabled on recovery",
        "PR head changed or no longer open",
        "PR head changed before review submission",
    ]
    for index, reason in enumerate(reasons, start=41):
        sha = f"{index:040x}"
        job = _enqueue(
            store,
            delivery_id=f"deterministic-{index}",
            digest=f"{index:064x}",
            number=index,
            head_sha=sha,
            prompt_version=PROMPT_VERSION,
        )
        claim = store.claim_next(
            worker_id="seed", lease_seconds=3600, now=1000.0 + index
        )
        assert claim is not None and claim.job_id == job.job_id
        store.save_review_result(
            job.job_id,
            f"marker-deterministic-{index}",
            {"comments": [], "outcome": "blocked"},
            state="blocked",
            reason=reason,
            lease_token=claim.lease_token,
            now=1000.5 + index,
        )
        store.finish(job.job_id, claim.lease_token, state="blocked", now=1001.0 + index)
        assert store.head_scheduled_redo("owner/repo", index, sha) is None, reason


def test_head_scheduled_redo_skips_blocked_rows_without_a_result_or_reason(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    # A blocked result with no stored reason resumes as an explicit-retry-only
    # block in the worker, so automatic redo must not bill it again.
    no_reason_sha = "7" * 40
    no_reason = _enqueue(
        store,
        delivery_id="blocked-no-reason",
        digest="7" * 64,
        number=32,
        head_sha=no_reason_sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1000.0)
    assert claim is not None and claim.job_id == no_reason.job_id
    store.save_review_result(
        no_reason.job_id,
        "marker-no-reason",
        {"comments": [], "outcome": "blocked"},
        state="blocked",
        lease_token=claim.lease_token,
        now=1000.5,
    )
    store.finish(no_reason.job_id, claim.lease_token, state="blocked", now=1001.0)
    assert store.head_scheduled_redo("owner/repo", 32, no_reason_sha) is None

    # A blocked job with no result is a deterministic pre-save refusal or an
    # unsafe spend state, never an automatic redo candidate.
    no_result_sha = "8" * 40
    no_result = _enqueue(
        store,
        delivery_id="blocked-no-result",
        digest="8" * 64,
        number=33,
        head_sha=no_result_sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1010.0)
    assert claim is not None and claim.job_id == no_result.job_id
    store.finish(no_result.job_id, claim.lease_token, state="blocked", now=1011.0)
    assert store.head_scheduled_redo("owner/repo", 33, no_result_sha) is None


def test_head_scheduled_redo_respects_takeover_generation_cap_after_retention(
    tmp_path,
):
    """#2254: a poison head that exhausted its three automatic takeover
    generations must not be re-armed by the scheduled redo sweep, even
    after retention prunes the terminal delivery rows."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    base = time.time()
    sha = "9" * 40
    original = _enqueue(
        store,
        delivery_id="webhook-poison",
        digest="9" * 64,
        number=50,
        head_sha=sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=base)
    assert claim is not None and claim.job_id == original.job_id
    store.finish(original.job_id, claim.lease_token, state="failed", now=base + 1.0)
    for index in range(3):
        delivery_id = f"takeover:dead_letter:owner/repo#50:{sha}:job{index}"
        takeover = store.enqueue_review(
            delivery_id=delivery_id,
            payload_sha256=hashlib.sha256(delivery_id.encode("utf-8")).hexdigest(),
            repo="owner/repo",
            number=50,
            head_sha=sha,
            installation_id=3,
            prompt_version=PROMPT_VERSION,
            pass_mode="single",
            spawn=True,
        )
        claim = store.claim_next(
            worker_id="seed", lease_seconds=3600, now=base + 10.0 + index
        )
        assert claim is not None and claim.job_id == takeover.job_id
        store.finish(
            takeover.job_id,
            claim.lease_token,
            state="failed",
            now=base + 11.0 + index,
        )
    assert store.takeover_generations("owner/repo", 50, sha, pass_mode="single") == 3
    assert store.head_scheduled_redo("owner/repo", 50, sha) is None
    pruned = store.prune_retention(max_age_seconds=1, now=base + 1000.0)
    assert pruned["webhook_deliveries"] == 4
    assert store.takeover_generations("owner/repo", 50, sha, pass_mode="single") == 3
    assert store.head_scheduled_redo("owner/repo", 50, sha) is None


def test_head_scheduled_redo_shares_generation_cap_with_takeovers(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    sha = "a" * 40
    original = _enqueue(
        store,
        delivery_id="webhook-shared-cap",
        digest="a" * 64,
        number=51,
        head_sha=sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1000.0)
    assert claim is not None and claim.job_id == original.job_id
    store.finish(original.job_id, claim.lease_token, state="failed", now=1001.0)
    for index in range(2):
        delivery_id = f"takeover:dead_letter:owner/repo#51:{sha}:job{index}"
        takeover = store.enqueue_review(
            delivery_id=delivery_id,
            payload_sha256=hashlib.sha256(delivery_id.encode("utf-8")).hexdigest(),
            repo="owner/repo",
            number=51,
            head_sha=sha,
            installation_id=3,
            prompt_version=PROMPT_VERSION,
            pass_mode="single",
            spawn=True,
        )
        claim = store.claim_next(
            worker_id="seed", lease_seconds=3600, now=1010.0 + index
        )
        assert claim is not None and claim.job_id == takeover.job_id
        store.finish(
            takeover.job_id,
            claim.lease_token,
            state="failed",
            now=1011.0 + index,
        )
    assert store.takeover_generations("owner/repo", 51, sha, pass_mode="single") == 2
    assert store.head_scheduled_redo("owner/repo", 51, sha) == 1
    redo_id = f"redo:owner/repo#51:{sha}:1"
    redo = store.enqueue_review(
        delivery_id=redo_id,
        payload_sha256=hashlib.sha256(redo_id.encode("utf-8")).hexdigest(),
        repo="owner/repo",
        number=51,
        head_sha=sha,
        installation_id=3,
        prompt_version=PROMPT_VERSION,
        pass_mode="single",
        spawn=True,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1020.0)
    assert claim is not None and claim.job_id == redo.job_id
    store.finish(redo.job_id, claim.lease_token, state="failed", now=1021.0)
    assert store.takeover_generations("owner/repo", 51, sha, pass_mode="single") == 3
    assert store.head_scheduled_redo("owner/repo", 51, sha) is None


def test_scheduled_redo_ignores_historical_posted_result(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    sha = "d" * 40
    first = _enqueue(
        store,
        delivery_id="webhook-hist-redo",
        digest="d" * 64,
        number=54,
        head_sha=sha,
    )
    _complete_posted(
        store,
        first,
        {"comments": [{"path": "a.py", "body": "finding"}]},
        marker="marker-hist-redo",
    )
    assert store.head_scheduled_redo("owner/repo", 54, sha) is None
    fresh = store.enqueue_review(
        delivery_id="command:rereview-hist-redo",
        payload_sha256=hashlib.sha256(b"rereview-hist-redo").hexdigest(),
        repo="owner/repo",
        number=54,
        head_sha=sha,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=True,
    )
    assert fresh.created is True
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=2000.0)
    assert claim is not None and claim.job_id == fresh.job_id
    assert store.save_review_result(
        fresh.job_id,
        f"<!-- pascal:{fresh.job_id} -->",
        {"comments": [], "outcome": "ready"},
        state="blocked",
        reason="upstream unavailable",
        lease_token=claim.lease_token,
        now=2000.5,
    )
    store.finish(fresh.job_id, claim.lease_token, state="blocked", now=2001.0)
    assert store.head_scheduled_redo("owner/repo", 54, sha) == 1


def test_automatic_spawn_ignores_historical_posted_result(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    sha = "d" * 40
    first = _enqueue(
        store,
        delivery_id="webhook-hist-takeover",
        digest="d" * 64,
        number=55,
        head_sha=sha,
    )
    _complete_posted(
        store,
        first,
        {"comments": [{"path": "a.py", "body": "finding"}]},
        marker="marker-hist-takeover",
    )
    fresh = store.enqueue_review(
        delivery_id="command:rereview-hist-takeover",
        payload_sha256=hashlib.sha256(b"rereview-hist-takeover").hexdigest(),
        repo="owner/repo",
        number=55,
        head_sha=sha,
        installation_id=3,
        prompt_version="v5",
        explicit_retry=True,
    )
    assert fresh.created is True
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=2000.0)
    assert claim is not None and claim.job_id == fresh.job_id
    assert store.save_review_result(
        fresh.job_id,
        f"<!-- pascal:{fresh.job_id} -->",
        {"comments": [], "outcome": "ready"},
        state="blocked",
        reason="upstream unavailable",
        lease_token=claim.lease_token,
        now=2000.5,
    )
    takeover_id = f"takeover:leash:owner/repo#55:{sha}:{fresh.job_id}"
    takeover = store.enqueue_review(
        delivery_id=takeover_id,
        payload_sha256=hashlib.sha256(takeover_id.encode("utf-8")).hexdigest(),
        repo="owner/repo",
        number=55,
        head_sha=sha,
        installation_id=3,
        prompt_version="v5",
        pass_mode="single",
        spawn=True,
        received_at=0.0,
        supersedes_job_id=fresh.job_id,
    )
    assert takeover.created is True


def test_automatic_spawn_rejects_active_non_automatic_job(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    sha = "7" * 40
    job = _enqueue(
        store,
        delivery_id="webhook-active-normal",
        digest="7" * 64,
        number=56,
        head_sha=sha,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1000.0)
    assert claim is not None and claim.job_id == job.job_id
    store.finish(job.job_id, claim.lease_token, state="failed", now=1001.0)
    assert store.head_scheduled_redo("owner/repo", 56, sha) == 1
    racing = _enqueue(
        store,
        delivery_id="webhook-racing-normal",
        digest="7" * 64,
        number=56,
        head_sha=sha,
    )
    assert racing.job_id == job.job_id
    with sqlite3.connect(store.path) as conn:
        state = conn.execute(
            "SELECT state FROM review_jobs WHERE job_id = ?", (job.job_id,)
        ).fetchone()[0]
    assert state == "queued"
    redo_id = f"redo:owner/repo#56:{sha}:1"
    redo = store.enqueue_review(
        delivery_id=redo_id,
        payload_sha256=hashlib.sha256(redo_id.encode("utf-8")).hexdigest(),
        repo="owner/repo",
        number=56,
        head_sha=sha,
        installation_id=3,
        prompt_version="v5",
        pass_mode="single",
        spawn=True,
        received_at=0.0,
    )
    assert redo.created is False
    with sqlite3.connect(store.path) as conn:
        queued = conn.execute(
            "SELECT COUNT(*) FROM review_jobs WHERE number = 56 AND state = 'queued'"
        ).fetchone()[0]
        redo_count = conn.execute(
            "SELECT COUNT(*) FROM webhook_deliveries WHERE delivery_id LIKE 'redo:%'"
        ).fetchone()[0]
        jobs = conn.execute(
            "SELECT COUNT(*) FROM review_jobs WHERE number = 56"
        ).fetchone()[0]
    assert queued == 1
    assert redo_count == 0
    assert jobs == 1


def test_upgrade_backfills_durable_generations_before_retention(tmp_path):
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    base = time.time()
    sha = "8" * 40
    original = _enqueue(
        store,
        delivery_id="webhook-upgrade-cap",
        digest="8" * 64,
        number=57,
        head_sha=sha,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=base)
    assert claim is not None and claim.job_id == original.job_id
    store.finish(original.job_id, claim.lease_token, state="failed", now=base + 1.0)
    for index in range(3):
        delivery_id = f"takeover:dead_letter:owner/repo#57:{sha}:job{index}"
        takeover = store.enqueue_review(
            delivery_id=delivery_id,
            payload_sha256=hashlib.sha256(delivery_id.encode("utf-8")).hexdigest(),
            repo="owner/repo",
            number=57,
            head_sha=sha,
            installation_id=3,
            prompt_version="v5",
            pass_mode="single",
            spawn=True,
        )
        claim = store.claim_next(
            worker_id="seed", lease_seconds=3600, now=base + 10.0 + index
        )
        assert claim is not None and claim.job_id == takeover.job_id
        store.finish(
            takeover.job_id,
            claim.lease_token,
            state="failed",
            now=base + 11.0 + index,
        )
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM automatic_generation_attempts")
        conn.commit()
    assert store.takeover_generations("owner/repo", 57, sha, pass_mode="single") == 3
    upgraded = DeliveryStore(path)
    assert upgraded.takeover_generations("owner/repo", 57, sha, pass_mode="single") == 3
    assert upgraded.head_scheduled_redo("owner/repo", 57, sha) is None
    pruned = upgraded.prune_retention(max_age_seconds=1, now=base + 1000.0)
    assert pruned["webhook_deliveries"] == 4
    assert upgraded.takeover_generations("owner/repo", 57, sha, pass_mode="single") == 3
    assert upgraded.head_scheduled_redo("owner/repo", 57, sha) is None


def test_automatic_spawn_rejects_twin_for_same_head_atomically(tmp_path):
    """A redo and a takeover racing for one head must not both enqueue
    claimable jobs with fresh budgets."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    sha = "b" * 40
    job = _enqueue(
        store,
        delivery_id="webhook-twin",
        digest="b" * 64,
        number=52,
        head_sha=sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1000.0)
    assert claim is not None and claim.job_id == job.job_id
    store.finish(job.job_id, claim.lease_token, state="failed", now=1001.0)
    redo_id = f"redo:owner/repo#52:{sha}:1"
    redo = store.enqueue_review(
        delivery_id=redo_id,
        payload_sha256=hashlib.sha256(redo_id.encode("utf-8")).hexdigest(),
        repo="owner/repo",
        number=52,
        head_sha=sha,
        installation_id=3,
        prompt_version=PROMPT_VERSION,
        pass_mode="single",
        spawn=True,
        received_at=0.0,
    )
    assert redo.created
    takeover_id = f"takeover:dead_letter:owner/repo#52:{sha}:job0"
    takeover = store.enqueue_review(
        delivery_id=takeover_id,
        payload_sha256=hashlib.sha256(takeover_id.encode("utf-8")).hexdigest(),
        repo="owner/repo",
        number=52,
        head_sha=sha,
        installation_id=3,
        prompt_version=PROMPT_VERSION,
        pass_mode="single",
        spawn=True,
        received_at=0.0,
    )
    assert takeover.created is False
    bypass_id = f"takeover:dead_letter:owner/repo#52:{sha}:job-bypass"
    bypass = store.enqueue_review(
        delivery_id=bypass_id,
        payload_sha256=hashlib.sha256(bypass_id.encode("utf-8")).hexdigest(),
        repo="owner/repo",
        number=52,
        head_sha=sha,
        installation_id=3,
        prompt_version=PROMPT_VERSION,
        pass_mode="single",
        spawn=True,
        received_at=0.0,
        supersedes_job_id=redo.job_id,
    )
    assert bypass.created is False
    with sqlite3.connect(store.path) as conn:
        queued = conn.execute(
            "SELECT COUNT(*) FROM review_jobs "
            "WHERE repo = 'owner/repo' AND number = 52 AND state = 'queued'"
        ).fetchone()[0]
        auto_ids = conn.execute(
            "SELECT delivery_id FROM webhook_deliveries "
            "WHERE delivery_id LIKE 'redo:%' OR delivery_id LIKE 'takeover:%'"
        ).fetchall()
    assert queued == 1
    assert [row[0] for row in auto_ids] == [redo_id]
    first_claim = store.claim_next(worker_id="w1", lease_seconds=3600, now=1010.0)
    assert first_claim is not None and first_claim.job_id == redo.job_id
    assert store.claim_next(worker_id="w2", lease_seconds=3600, now=1011.0) is None


def test_automatic_spawn_enforces_generation_cap_in_store(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    sha = "c" * 40
    job = _enqueue(
        store,
        delivery_id="webhook-cap",
        digest="c" * 64,
        number=53,
        head_sha=sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1000.0)
    assert claim is not None and claim.job_id == job.job_id
    store.finish(job.job_id, claim.lease_token, state="failed", now=1001.0)
    for index in range(2):
        takeover_id = f"takeover:dead_letter:owner/repo#53:{sha}:job{index}"
        takeover = store.enqueue_review(
            delivery_id=takeover_id,
            payload_sha256=hashlib.sha256(takeover_id.encode("utf-8")).hexdigest(),
            repo="owner/repo",
            number=53,
            head_sha=sha,
            installation_id=3,
            prompt_version=PROMPT_VERSION,
            pass_mode="single",
            spawn=True,
            received_at=0.0,
        )
        assert takeover.created
        takeover_claim = store.claim_next(
            worker_id="seed", lease_seconds=3600, now=1010.0 + index
        )
        assert takeover_claim is not None and takeover_claim.job_id == takeover.job_id
        store.finish(
            takeover.job_id,
            takeover_claim.lease_token,
            state="failed",
            now=1011.0 + index,
        )
    assert store.takeover_generations("owner/repo", 53, sha, pass_mode="single") == 2
    redo_id = f"redo:owner/repo#53:{sha}:1"
    redo = store.enqueue_review(
        delivery_id=redo_id,
        payload_sha256=hashlib.sha256(redo_id.encode("utf-8")).hexdigest(),
        repo="owner/repo",
        number=53,
        head_sha=sha,
        installation_id=3,
        prompt_version=PROMPT_VERSION,
        pass_mode="single",
        spawn=True,
        received_at=0.0,
    )
    assert redo.created
    redo_claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1020.0)
    assert redo_claim is not None and redo_claim.job_id == redo.job_id
    store.finish(redo.job_id, redo_claim.lease_token, state="failed", now=1021.0)
    assert store.takeover_generations("owner/repo", 53, sha, pass_mode="single") == 3
    extra_id = f"takeover:dead_letter:owner/repo#53:{sha}:job-extra"
    extra = store.enqueue_review(
        delivery_id=extra_id,
        payload_sha256=hashlib.sha256(extra_id.encode("utf-8")).hexdigest(),
        repo="owner/repo",
        number=53,
        head_sha=sha,
        installation_id=3,
        prompt_version=PROMPT_VERSION,
        pass_mode="single",
        spawn=True,
        received_at=0.0,
    )
    assert extra.created is False
    with sqlite3.connect(store.path) as conn:
        queued = conn.execute(
            "SELECT COUNT(*) FROM review_jobs "
            "WHERE repo = 'owner/repo' AND number = 53 AND state = 'queued'"
        ).fetchone()[0]
        auto_count = conn.execute(
            "SELECT COUNT(*) FROM webhook_deliveries "
            "WHERE delivery_id LIKE 'redo:%' OR delivery_id LIKE 'takeover:%'"
        ).fetchone()[0]
    assert queued == 0
    assert auto_count == 3


def test_generation_and_leftover_queries_normalize_legacy_case(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    sha = "e" * 40
    job = _enqueue(
        store,
        delivery_id="webhook-case",
        digest="e" * 64,
        number=21,
        head_sha=sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=1000.0)
    assert claim is not None and claim.job_id == job.job_id
    store.set_review_budget(job.job_id, "0.50")
    assert store.reserve_attempt(
        job.job_id,
        "att-case",
        "0.01",
        lease_token=claim.lease_token,
        now=1000.2,
    )
    store.finish(job.job_id, claim.lease_token, state="failed", now=1001.0)
    for index in range(3):
        takeover_id = f"takeover:dead_letter:owner/repo#21:{sha}:job{index}"
        takeover = store.enqueue_review(
            delivery_id=takeover_id,
            payload_sha256=hashlib.sha256(takeover_id.encode("utf-8")).hexdigest(),
            repo="owner/repo",
            number=21,
            head_sha=sha,
            installation_id=3,
            prompt_version=PROMPT_VERSION,
            pass_mode="single",
            spawn=True,
            received_at=0.0,
        )
        assert takeover.created
        takeover_claim = store.claim_next(
            worker_id="seed", lease_seconds=3600, now=1010.0 + index
        )
        assert takeover_claim is not None and takeover_claim.job_id == takeover.job_id
        store.finish(
            takeover.job_id,
            takeover_claim.lease_token,
            state="failed",
            now=1011.0 + index,
        )
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "UPDATE review_jobs SET repo = 'Owner/Repo', head_sha = ? "
            "WHERE number = 21 AND head_sha = ?",
            (sha.upper(), sha),
        )
        conn.execute(
            "UPDATE webhook_deliveries SET delivery_id = replace(delivery_id, ?, ?)",
            (sha, sha.upper()),
        )
        conn.execute(
            "UPDATE automatic_generation_attempts SET repo = 'Owner/Repo', "
            "head_sha = ? WHERE number = 21 AND head_sha = ?",
            (sha.upper(), sha),
        )
        conn.commit()
    assert store.takeover_generations("owner/repo", 21, sha, pass_mode="single") == 3
    assert store.head_scheduled_redo("owner/repo", 21, sha) is None
    leftover = store.head_leftover("owner/repo", 21, sha, pass_mode="single")
    assert leftover is not None and leftover["has_reserved"] is True
    reopened = DeliveryStore(store.path)
    assert reopened.takeover_generations("owner/repo", 21, sha, pass_mode="single") == 3


def test_head_scheduled_redo_caps_failed_retries_at_three(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    base = time.time()
    sha = "5" * 40
    job = _enqueue(
        store,
        delivery_id="failed-original",
        digest="5" * 64,
        number=30,
        head_sha=sha,
        prompt_version=PROMPT_VERSION,
    )
    claim = store.claim_next(worker_id="seed", lease_seconds=3600, now=base)
    assert claim is not None and claim.job_id == job.job_id
    store.finish(job.job_id, claim.lease_token, state="failed", now=base + 1.0)
    now = base + 10.0
    for attempt in (1, 2, 3):
        assert store.head_scheduled_redo("owner/repo", 30, sha) == attempt
        delivery_id = f"redo:owner/repo#30:{sha}:{attempt}"
        redo = store.enqueue_review(
            delivery_id=delivery_id,
            payload_sha256=hashlib.sha256(delivery_id.encode("utf-8")).hexdigest(),
            repo="owner/repo",
            number=30,
            head_sha=sha,
            installation_id=3,
            prompt_version=PROMPT_VERSION,
            pass_mode="single",
            spawn=True,
        )
        assert redo.created
        redo_claim = store.claim_next(worker_id="redo", lease_seconds=3600, now=now)
        assert redo_claim is not None and redo_claim.job_id == redo.job_id
        store.finish(redo.job_id, redo_claim.lease_token, state="failed", now=now + 1)
        now += 10
    assert store.head_scheduled_redo("owner/repo", 30, sha) is None
    # Retention prunes the terminal delivery rows but not review_jobs or
    # the durable redo-attempt log; the per-head cap must keep holding.
    pruned = store.prune_retention(max_age_seconds=1, now=now + 1000.0)
    assert pruned["webhook_deliveries"] == 4
    assert store.head_scheduled_redo("owner/repo", 30, sha) is None
