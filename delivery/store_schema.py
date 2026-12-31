"""Ledger schema and in-place migrations for delivery.store."""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from decimal import Decimal, InvalidOperation

# Same logger name as before the move, so log output is unchanged.
logger = logging.getLogger("delivery.store")

# SQLite INTEGER is signed 64-bit; larger ints raise OverflowError
# at bind time instead of the documented ValueError (#855).
_SQLITE_INT64_MAX = 2**63 - 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS review_jobs (
    job_id          TEXT PRIMARY KEY,
    repo            TEXT NOT NULL,
    number          INTEGER NOT NULL CHECK (number > 0),
    head_sha        TEXT NOT NULL,
    installation_id INTEGER NOT NULL CHECK (installation_id > 0),
    prompt_version  TEXT NOT NULL,
    pass_mode       TEXT NOT NULL DEFAULT 'single',
    state           TEXT NOT NULL CHECK (state IN
                        ('queued', 'processing', 'complete', 'blocked', 'failed')),
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    attempt_count   INTEGER NOT NULL DEFAULT 0,
    lease_owner     TEXT,
    lease_token     TEXT,
    lease_until     REAL,
    allow_draft     INTEGER NOT NULL DEFAULT 0 CHECK (allow_draft IN (0, 1)),
    -- #2101: NULL on rows a delivery created (the head's live
    -- incarnation). On a row a worker spawned to take over a head it is
    -- the spawn time; a retired incarnation keeps the time it was
    -- superseded. Rows with a value live outside the per-head unique
    -- tuple, so a spawn can never collide with the row it replaces.
    received_at     REAL
);
-- #2272: the per-head uniqueness is the #2101 PARTIAL index (delivery
-- rows only), created here so a fresh database never enters the
-- #2101 rebuild migration. Spawn rows carry received_at and live
-- outside the tuple; delivery rows (received_at IS NULL) still dedupe.
CREATE UNIQUE INDEX IF NOT EXISTS idx_review_jobs_head
    ON review_jobs(repo, number, head_sha, prompt_version, pass_mode)
    WHERE received_at IS NULL;
CREATE TABLE IF NOT EXISTS webhook_deliveries (
    delivery_id    TEXT PRIMARY KEY,
    payload_sha256 TEXT NOT NULL,
    job_id         TEXT NOT NULL REFERENCES review_jobs(job_id),
    received_at    REAL NOT NULL
);
-- Prune sweep range-searches received_at (#858); without this the
-- DELETE full-scans all deliveries ever received. IF NOT EXISTS
-- migrates existing DBs at init like the other indexes.
CREATE INDEX IF NOT EXISTS idx_webhook_deliveries_received
    ON webhook_deliveries(received_at);
-- #1609: durable outbox for terminal commit statuses. The worker queues
-- an intent before finishing a terminal job, so a crash or transient
-- GitHub 500 after the ledger row is terminal cannot leave the PR stuck
-- at `pending` forever; the sweep retries and clears on success.
CREATE TABLE IF NOT EXISTS terminal_status_outbox (
    job_id          TEXT PRIMARY KEY,
    repo            TEXT NOT NULL,
    head_sha        TEXT NOT NULL,
    installation_id INTEGER NOT NULL,
    state           TEXT NOT NULL,
    description     TEXT NOT NULL,
    attempts        INTEGER NOT NULL DEFAULT 0,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_review_jobs_claim
    ON review_jobs(state, lease_until, created_at);
-- #773: the queued candidate is claimed oldest-first without temp-sorting
-- the whole backlog; this covering-order index turns ORDER BY created_at,
-- job_id LIMIT 1 into one ordered seek. IF NOT EXISTS migrates old DBs.
CREATE INDEX IF NOT EXISTS idx_review_jobs_queued_order
    ON review_jobs(state, created_at, job_id);
-- recent_jobs() orders the never-pruned review_jobs by (created_at DESC,
-- job_id DESC) with a LIMIT (#518); without this index SQLite full-scans
-- the table and builds a temp B-tree on every dashboard status/history
-- load.
CREATE INDEX IF NOT EXISTS idx_review_jobs_recent
    ON review_jobs(created_at DESC, job_id DESC);
-- known_repos() aggregates MAX(updated_at) per (repo, installation_id)
-- every sweep (#1793): a covering index lets that GROUP BY stream
-- without scanning the whole ledger or building a temp B-tree.
CREATE INDEX IF NOT EXISTS idx_review_jobs_repo_install_updated
    ON review_jobs(repo, installation_id, updated_at);
CREATE TABLE IF NOT EXISTS review_budgets (
    job_id                   TEXT PRIMARY KEY REFERENCES review_jobs(job_id),
    limit_usd                TEXT NOT NULL,
    benchmark_experiment_id TEXT
);
CREATE TABLE IF NOT EXISTS spend_caps (
    cap_id      TEXT PRIMARY KEY,
    limit_usd   TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'open'
);
CREATE TABLE IF NOT EXISTS review_spend_caps (
    job_id      TEXT PRIMARY KEY REFERENCES review_budgets(job_id),
    cap_id      TEXT NOT NULL REFERENCES spend_caps(cap_id)
);
-- #739: reverse cap_id lookups (reserve_attempt's cap JOIN and
-- spend_cap_state) full-scanned every binding on each RPC otherwise;
-- spend bindings are never pruned, so the scan grew without bound.
CREATE INDEX IF NOT EXISTS idx_review_spend_caps_cap
    ON review_spend_caps(cap_id, job_id);
CREATE TABLE IF NOT EXISTS spend_attempts (
    job_id       TEXT NOT NULL REFERENCES review_jobs(job_id),
    attempt_id   TEXT NOT NULL,
    reserved_usd TEXT NOT NULL,
    actual_usd   TEXT,
    state        TEXT NOT NULL CHECK (state IN
                    ('reserved', 'settled', 'not_sent', 'breach')),
    details_json TEXT NOT NULL,
    created_at   REAL NOT NULL,
    settled_at   REAL,
    PRIMARY KEY (job_id, attempt_id)
);
CREATE INDEX IF NOT EXISTS idx_spend_attempts_job_state
    ON spend_attempts(job_id, state);
-- Startup repair looks for legacy rows left 'reserved' with an actual
-- cost (#1976); a partial index keeps that check from full-scanning
-- the ledger on every open when no rows need repair.
CREATE INDEX IF NOT EXISTS idx_spend_attempts_reserved_actual
    ON spend_attempts(state)
    WHERE state = 'reserved' AND actual_usd IS NOT NULL;
CREATE TABLE IF NOT EXISTS review_results (
    job_id       TEXT PRIMARY KEY REFERENCES review_jobs(job_id),
    marker       TEXT NOT NULL UNIQUE,
    result_json  TEXT NOT NULL,
    state        TEXT NOT NULL CHECK (state IN
                    ('dry_run', 'ready', 'posting', 'posted', 'blocked')),
    review_id    INTEGER,
    reason       TEXT,
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_review_results_recent_posted
    ON review_results(created_at DESC, job_id) WHERE state = 'posted';
CREATE TABLE IF NOT EXISTS benchmark_spend_experiments (
    experiment_id TEXT PRIMARY KEY,
    scope_sha256  TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'open'
);
CREATE TABLE IF NOT EXISTS benchmark_spend_experiment_caps (
    experiment_id TEXT PRIMARY KEY REFERENCES benchmark_spend_experiments(experiment_id),
    spend_cap_id  TEXT NOT NULL REFERENCES spend_caps(cap_id)
);
-- #739: reserve_attempt probes this table by spend_cap_id.
CREATE INDEX IF NOT EXISTS idx_benchmark_spend_experiment_caps_spend_cap
    ON benchmark_spend_experiment_caps(spend_cap_id, experiment_id);
CREATE TABLE IF NOT EXISTS pascal_commands (
    command_id       TEXT PRIMARY KEY,
    repo             TEXT NOT NULL,
    number           INTEGER NOT NULL CHECK (number > 0),
    installation_id  INTEGER NOT NULL CHECK (installation_id > 0),
    command          TEXT NOT NULL CHECK (command IN ('review', 'explain')),
    argument         TEXT,
    actor            TEXT,
    source_comment_id INTEGER,
    source_kind      TEXT,
    created_at       REAL NOT NULL,
    processed_at     REAL,
    claimed_at       REAL,
    claim_token      TEXT
);
CREATE INDEX IF NOT EXISTS idx_pascal_commands_pending
    ON pascal_commands(processed_at, created_at);
-- Companion covering index for known_repos() (#1793).
CREATE INDEX IF NOT EXISTS idx_pascal_commands_repo_install_created
    ON pascal_commands(repo, installation_id, created_at);
-- The kind-scoped unique source index (#346) is created by init's
-- migration AFTER the source_kind column is added (#402: the legacy
-- table lacks it) and legacy rows are backfilled/deduped, under a name
-- distinct from the pre-#346 idx_pascal_commands_source (#494): reusing
-- the old name made a downgraded pre-#346 binary's
-- `CREATE INDEX IF NOT EXISTS idx_pascal_commands_source (repo,
-- source_comment_id)` a silent no-op, so its `ON CONFLICT(repo,
-- source_comment_id)` upserts all failed with "does not match any
-- PRIMARY KEY or UNIQUE constraint". Never reuse that legacy name here.
CREATE TABLE IF NOT EXISTS comment_feedback (
    repo           TEXT NOT NULL,
    number         INTEGER NOT NULL CHECK (number > 0),
    comment_id     INTEGER NOT NULL CHECK (comment_id > 0),
    sentiment      TEXT NOT NULL CHECK (sentiment IN ('positive', 'negative')),
    reaction_count INTEGER NOT NULL DEFAULT 0 CHECK (reaction_count >= 0),
    updated_at     REAL NOT NULL,
    finding_key    TEXT NOT NULL DEFAULT '',
    path           TEXT NOT NULL DEFAULT '',
    finding_title  TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (repo, number, comment_id, sentiment)
);
-- feedback_memory()'s finding_key index is created by init's migration
-- (#522) AFTER any legacy-missing finding_key column is added — creating
-- it here would fail on a legacy comment_feedback table without that
-- column (#1636 class).
CREATE TABLE IF NOT EXISTS worker_heartbeats (
    worker_id TEXT PRIMARY KEY,
    last_seen REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS retention_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    last_swept_at REAL NOT NULL
);
-- #2448: once-per-job marker that the "review in progress" commit
-- status was actually posted. Lets a retry after an attempt-1 crash
-- before the status POST publish it, while #2205 retries stay quiet.
CREATE TABLE IF NOT EXISTS review_job_pending_status (
    job_id    TEXT PRIMARY KEY,
    posted_at REAL NOT NULL
);
"""


_CLAIM_COLS = (
    "job_id, repo, number, head_sha, installation_id, "
    "prompt_version, pass_mode, attempt_count, allow_draft, created_at"
)
_CLAIM_RAMP_FILTER = (
    " AND (received_at IS NULL OR received_at <= ? "
    "OR job_id IN (SELECT value FROM json_each(?)))"
)


def _claim_queued_sql(ignore_takeover_ramp: bool) -> str:
    """Oldest queued candidate query (#773).

    Per-branch LIMIT 1 keeps the queued scan a single ordered index seek
    (idx_review_jobs_queued_order) instead of temp-sorting the entire
    backlog under BEGIN IMMEDIATE; claim_next compares this candidate
    with the expired-processing candidate to preserve global oldest-first.
    """
    sql = f"SELECT {_CLAIM_COLS} FROM review_jobs WHERE state = 'queued'"
    if not ignore_takeover_ramp:
        sql += _CLAIM_RAMP_FILTER
    return sql + " ORDER BY created_at, job_id LIMIT 1"


def _claim_expired_sql(ignore_takeover_ramp: bool) -> str:
    """Oldest expired-processing candidate query (#773)."""
    sql = (
        f"SELECT {_CLAIM_COLS} FROM review_jobs "
        "WHERE state = 'processing' AND (lease_until IS NULL OR "
        "typeof(lease_until) NOT IN ('integer', 'real') OR lease_until <= ?)"
    )
    if not ignore_takeover_ramp:
        sql += _CLAIM_RAMP_FILTER
    return sql + " ORDER BY created_at, job_id LIMIT 1"


def _older_claim_row(queued_row, expired_row):
    """Pick the oldest candidate by (created_at, job_id) (#773)."""
    if queued_row is None:
        return expired_row
    if expired_row is None:
        return queued_row
    if (expired_row[9], expired_row[0]) < (queued_row[9], queued_row[0]):
        return expired_row
    return queued_row


# Writers retry BEGIN IMMEDIATE on 'database is locked' for this long
# (#1483): busy_timeout=10000 alone left a hard cliff at 10s whenever a
# long holder (e.g. a backlog prune) exceeded it.
_WRITE_LOCK_RETRY_TOTAL_S = 60.0
_WRITE_LOCK_BACKOFF_S = (0.05, 0.1, 0.2, 0.4, 0.8, 1.0)

# #1482: opening the store must also survive a peer that holds the write
# lock for minutes (e.g. a dead-letter scan of a large backlog).
_INIT_LOCK_TIMEOUT_S = 300.0


def _begin_write(
    conn: sqlite3.Connection,
    *,
    total_s: float | None = None,
    clock=time.monotonic,
    sleep=time.sleep,
) -> None:
    """Acquire a write transaction, retrying 'database is locked' (#1483).

    A failed BEGIN IMMEDIATE leaves no transaction open, so retrying it
    after a bounded backoff is safe. Retries until ``total_s`` (default
    ``_WRITE_LOCK_RETRY_TOTAL_S``) has elapsed, then re-raises the
    original OperationalError. Non-lock errors propagate immediately.
    """
    budget = _WRITE_LOCK_RETRY_TOTAL_S if total_s is None else float(total_s)
    deadline = clock() + budget
    attempt = 0
    while True:
        try:
            conn.execute("BEGIN IMMEDIATE")
            return
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if "locked" not in message and "busy" not in message:
                raise
            if clock() >= deadline:
                raise
            delay = _WRITE_LOCK_BACKOFF_S[min(attempt, len(_WRITE_LOCK_BACKOFF_S) - 1)]
            # Clamp the sleep to the remaining budget so the total wait
            # never overshoots the documented bounded window (Pascal
            # review): the next attempt then sees clock() >= deadline.
            sleep(min(delay, max(0.0, deadline - clock())))
            attempt += 1


class StoreOpenError(ValueError):
    """The delivery ledger could not be opened or initialised (#1514)."""


class StoreCorruptionError(sqlite3.DatabaseError):
    """The ledger file failed SQLite's integrity check at startup (#1515).

    A DatabaseError subclass so callers that already handle SQLite
    failures still catch it; writable construction fails fast with this
    named error instead of letting corruption surface mid-operation.
    """


def _set_wal_mode(conn: sqlite3.Connection, *, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            row = conn.execute("PRAGMA journal_mode=WAL").fetchone()
            if row is None or str(row[0]).lower() != "wal":
                raise RuntimeError("SQLite did not enable WAL journal mode")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def _verify_store_integrity(conn: sqlite3.Connection) -> None:
    """Fail writable construction on file/page corruption (#1515).

    ``PRAGMA quick_check`` scans every b-tree and index page; without it
    a corrupt leaf/index passed construction and later raised raw
    DatabaseError from unrelated reads while enqueues kept succeeding.
    """
    try:
        rows = [row[0] for row in conn.execute("PRAGMA quick_check").fetchall()]
    except sqlite3.DatabaseError as exc:
        raise StoreCorruptionError(
            f"delivery store failed integrity check: {exc}"
        ) from exc
    if rows != ["ok"]:
        detail = rows[0] if rows else "no result"
        raise StoreCorruptionError(f"delivery store failed integrity check: {detail}")


class SpendError(ValueError):
    """A review spend reservation or settlement cannot proceed safely."""


# Same magnitude bound the worker applies to env budgets (#977):
# Decimal('1e999') is finite, so finiteness alone would let a corrupt
# stored limit reclaim as an effectively infinite budget (#1740), and
# a write-side acceptance of >=1e308 would permanently poison the row
# the read guard then refuses (#1764).
_MAX_SANE_STORED_USD = Decimal("1e308")


def _finite_money_text(text) -> Decimal:
    """Parse stored money TEXT for spend sums/comparisons (#1713) and limit reads (#1726).

    Canonical amounts are _money_text output (finite, non-negative).
    Decimal() parses 'Infinity'/'NaN'/'-Infinity' cleanly, so a
    legacy/hand-edited/corrupt row in those spellings must not poison
    the sums: a -Infinity settled charge made reserve_attempt's
    budget gate pass forever, Infinity/NaN charged text broke
    spend_state, and NaN raised a raw InvalidOperation. Mirror the
    review_metrics guard (#992) and refuse with SpendError instead.
    """
    if not isinstance(text, str) or text != text.strip() or "_" in text:
        raise SpendError("stored spend amount is not canonical money text")
    try:
        amount = Decimal(text)
    except InvalidOperation as exc:
        raise SpendError("stored spend amount is not canonical money text") from exc
    if not amount.is_finite() or amount < 0 or amount >= _MAX_SANE_STORED_USD:
        raise SpendError("stored spend amount is not finite and non-negative")
    return amount


def _rescue_indexed_columns(conn: sqlite3.Connection) -> None:
    """Add legacy-missing columns that _SCHEMA indexes (#1636).

    _SCHEMA creates indexes over columns a pre-existing table may lack;
    CREATE INDEX then raised ``no such column`` inside init's
    transaction, rolling everything back and wedging every startup.
    Add the missing columns before the schema runs — only when the
    table already exists (fresh tables get the full definition from
    _SCHEMA itself). Backfill the added columns so the blanket ALTER
    defaults do not rewrite history (#1976).
    """
    columns = {row[1] for row in conn.execute("PRAGMA table_info(webhook_deliveries)")}
    if columns and "received_at" not in columns:
        conn.execute(
            "ALTER TABLE webhook_deliveries "
            "ADD COLUMN received_at REAL NOT NULL DEFAULT 0"
        )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(webhook_deliveries)")}
    if columns and "received_at" in columns:
        # Repair rows stuck at the blanket ALTER default 0: a DB opened by
        # the buggy #1636 rescue already has the column, so the repair
        # cannot be gated on the column being newly added. The job was
        # enqueued when this delivery arrived, so its created_at is the
        # closest known age. Without this, the retention sweep saw
        # received_at=0 on every legacy row and deleted them all on the
        # first pass. A legacy row whose job is genuinely older than the
        # retention window is still pruned on the next sweep — that is
        # normal retention semantics; only the false age of 0 is repaired.
        has_review_jobs = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'review_jobs'"
        ).fetchone()
        if has_review_jobs:
            conn.execute(
                "UPDATE webhook_deliveries SET received_at = COALESCE("
                "(SELECT j.created_at FROM review_jobs j "
                "WHERE j.job_id = webhook_deliveries.job_id), ?) "
                "WHERE received_at = 0",
                (time.time(),),
            )
        else:
            conn.execute(
                "UPDATE webhook_deliveries SET received_at = ? WHERE received_at = 0",
                (time.time(),),
            )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(spend_attempts)")}
    if columns and "state" not in columns:
        conn.execute(
            "ALTER TABLE spend_attempts "
            "ADD COLUMN state TEXT NOT NULL DEFAULT 'reserved'"
        )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(spend_attempts)")}
    if columns and {"state", "reserved_usd", "actual_usd"} <= columns:
        # A pre-state ledger recorded settlement only via actual_usd; rows
        # with an actual cost were already settled charges (an overrun is
        # a breach), and leaving them 'reserved' hid them from charged
        # totals and left jobs permanently blocked. Repair reserved rows
        # with an actual_usd whether the column was just added or an
        # earlier buggy #1636 rescue already created it with the default.
        rows = conn.execute(
            "SELECT rowid, reserved_usd, actual_usd FROM spend_attempts "
            "WHERE state = 'reserved' AND actual_usd IS NOT NULL"
        ).fetchall()
        for rowid, reserved_usd, actual_usd in rows:
            state = "settled"
            try:
                if _finite_money_text(actual_usd) > _finite_money_text(reserved_usd):
                    state = "breach"
            except (SpendError, InvalidOperation, ValueError):
                # Corrupt stored money raises SpendError (InvalidOperation
                # is wrapped there; ValueError covers non-str shapes).
                # Keep the catch narrow so a real bug in the comparison
                # is not hidden during the startup migration.
                pass
            conn.execute(
                "UPDATE spend_attempts SET state = ? WHERE rowid = ?",
                (state, rowid),
            )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(pascal_commands)")}
    if columns and "processed_at" not in columns:
        conn.execute("ALTER TABLE pascal_commands ADD COLUMN processed_at REAL")
    # #2272: _SCHEMA's partial per-head index over (repo, number,
    # head_sha, prompt_version, pass_mode) references these columns;
    # add any legacy-missing ones before the schema runs. SQLite fills
    # existing rows with the DEFAULT when adding a NOT NULL column, so
    # pass_mode='single' (matching the #969 ALTER) cannot fail on a
    # populated legacy table; received_at stays NULL for legacy
    # live-incarnation rows.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(review_jobs)")}
    if columns and "pass_mode" not in columns:
        conn.execute(
            "ALTER TABLE review_jobs "
            "ADD COLUMN pass_mode TEXT NOT NULL DEFAULT 'single'"
        )
    if columns and "received_at" not in columns:
        conn.execute("ALTER TABLE review_jobs ADD COLUMN received_at REAL")


def _marker_text(marker) -> str:
    """Render any stored review_results.marker as comparison text (#2125).

    SQLite TEXT affinity does not convert a bytes binding, so a legacy
    or imported ledger can hold BLOB markers. Comparing and slicing
    those as str raised TypeError on bytes + str inside init.
    """
    if isinstance(marker, str):
        return marker
    if isinstance(marker, (bytes, bytearray, memoryview)):
        digest = hashlib.sha256(bytes(marker)).hexdigest()[:16]
        return f"blob:{digest}"
    return f"legacy:{type(marker).__name__}"


def _dedupe_review_result_markers(conn: sqlite3.Connection) -> None:
    """Give legacy duplicate review_results markers unique values (#1977).

    Restoring uq_review_results_marker on a legacy table holding two
    rows with the same marker raised a raw IntegrityError inside init,
    so the store could no longer boot. Prefer keeping an already-posted
    row per marker so a newer in-flight duplicate cannot post the same
    review again; otherwise keep the newest row (highest updated_at,
    rowid tie-break). Rewrite other duplicates to a deterministic
    unique marker derived from the original and their job_id; block
    remaining in-flight (ready/posting) duplicates so they cannot
    double-post. BLOB markers (#2125) are rendered as text before
    building the replacement so the repair never concatenates bytes
    with str.
    """
    rows = conn.execute(
        "SELECT job_id, marker, state FROM review_results "
        "WHERE marker IN (SELECT marker FROM review_results "
        "GROUP BY marker HAVING COUNT(*) > 1) "
        "ORDER BY marker, CASE WHEN state = 'posted' THEN 0 ELSE 1 END, "
        "updated_at DESC, rowid DESC"
    ).fetchall()
    if not rows:
        return
    taken = {
        _marker_text(row[0])
        for row in conn.execute("SELECT marker FROM review_results")
    }
    kept = set()
    for job_id, marker, state in rows:
        key = _marker_text(marker)
        if key not in kept:
            kept.add(key)
            continue
        suffix = f"#legacy-duplicate:{job_id}"
        base = key[: max(0, 256 - len(suffix))]
        candidate = base + suffix
        counter = 1
        while candidate in taken:
            candidate = f"{base}#{counter}{suffix}"[:256]
            counter += 1
        taken.add(candidate)
        if state in {"ready", "posting"}:
            conn.execute(
                "UPDATE review_results SET marker = ?, state = 'blocked', "
                "reason = 'duplicate legacy review marker' WHERE job_id = ?",
                (candidate, job_id),
            )
        else:
            conn.execute(
                "UPDATE review_results SET marker = ? WHERE job_id = ?",
                (candidate, job_id),
            )


def _dedupe_pascal_command_sources(conn: sqlite3.Connection) -> None:
    """Drop duplicate pascal_commands source rows before the unique index
    is created (#1638).

    On a legacy DB where source_kind exists but the unique source index
    was never created, accumulated duplicate (repo, source_kind,
    source_comment_id) rows made CREATE UNIQUE INDEX fail with
    IntegrityError inside init's transaction, wedging every startup.
    Commands are idempotency records, so duplicates are replays: keep
    the earliest row per source key (tie-break on rowid) and delete the
    rest. Rows with NULL source fields are outside the partial unique
    index and left untouched.
    """
    columns = {row[1] for row in conn.execute("PRAGMA table_info(pascal_commands)")}
    if not {"repo", "source_kind", "source_comment_id", "created_at"} <= columns:
        return
    conn.execute(
        "DELETE FROM pascal_commands WHERE rowid IN ("
        "SELECT rowid FROM ("
        "SELECT rowid, ROW_NUMBER() OVER ("
        "PARTITION BY repo, source_kind, source_comment_id "
        "ORDER BY created_at, rowid) AS rn "
        "FROM pascal_commands "
        "WHERE source_comment_id IS NOT NULL AND source_kind IS NOT NULL"
        ") WHERE rn > 1)"
    )


def _execute_schema(conn: sqlite3.Connection, schema: str) -> None:
    statement = ""
    for line in schema.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            sql = statement.strip()
            if sql:
                conn.execute(sql)
            statement = ""
    if statement.strip():
        raise ValueError("incomplete SQLite schema statement")


def initialize_schema(connect: Callable[[], sqlite3.Connection]) -> None:
    """Create the ledger tables and upgrade older ledgers in place."""
    with closing(connect()) as conn:
        _set_wal_mode(conn)
        _verify_store_integrity(conn)
        conn.execute("PRAGMA foreign_keys=OFF")
        try:
            _begin_write(conn, total_s=_INIT_LOCK_TIMEOUT_S)
            fk_before = {
                tuple(row) for row in conn.execute("PRAGMA foreign_key_check")
            }
            rr_row = conn.execute(
                "SELECT sql FROM sqlite_master "
                "WHERE type = 'table' AND name = 'review_results'"
            ).fetchone()
            rr_sql = rr_row[0] if rr_row and rr_row[0] else ""
            if rr_sql and ("posting" not in rr_sql or "blocked" not in rr_sql):
                new_columns = [
                    "job_id",
                    "marker",
                    "result_json",
                    "state",
                    "review_id",
                    "reason",
                    "created_at",
                    "updated_at",
                ]
                indexes = []
                for _row in conn.execute(
                    "SELECT name, sql FROM sqlite_master "
                    "WHERE type = 'index' AND tbl_name = 'review_results' "
                    "AND sql IS NOT NULL"
                ):
                    _cols = [
                        r[2]
                        for r in conn.execute(f"PRAGMA index_info({_row[0]!r})")
                    ]
                    if any(c not in new_columns for c in _cols):
                        continue
                    indexes.append(_row[1])
                columns = [
                    row[1]
                    for row in conn.execute("PRAGMA table_info(review_results)")
                    if row[1] in new_columns
                ]
                column_list = ", ".join(columns)
                conn.execute("DROP TABLE IF EXISTS review_results_new")
                conn.execute(
                    "CREATE TABLE review_results_new ("
                    "job_id TEXT PRIMARY KEY REFERENCES review_jobs(job_id), "
                    # #2201: no UNIQUE here — a legacy table may hold
                    # duplicate markers, and the marker dedupe runs in
                    # the following transaction (now that the widened
                    # CHECK accepts 'blocked') before uq_review_results_marker
                    # is restored there.
                    "marker TEXT NOT NULL, "
                    "result_json TEXT NOT NULL, "
                    "state TEXT NOT NULL CHECK (state IN "
                    "('dry_run', 'ready', 'posting', 'posted', 'blocked')), "
                    "review_id INTEGER, reason TEXT, "
                    "created_at REAL NOT NULL, updated_at REAL NOT NULL"
                    ")"
                )
                conn.execute(
                    f"INSERT INTO review_results_new ({column_list}) "
                    f"SELECT {column_list} FROM review_results"
                )
                conn.execute("DROP TABLE review_results")
                conn.execute(
                    "ALTER TABLE review_results_new RENAME TO review_results"
                )
                for index_sql in indexes:
                    if "uq_review_results_marker" in index_sql:
                        continue
                    try:
                        conn.execute(index_sql)
                    except sqlite3.OperationalError as exc:
                        logger.warning(
                            "skipping legacy review_results index during "
                            "rebuild: %s",
                            exc,
                        )
                # Restore the marker uniqueness invariant right here
                # (unconditionally, after deduping any legacy
                # duplicates) rather than relying on the later repair
                # transaction.
                _dedupe_review_result_markers(conn)
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_review_results_marker "
                    "ON review_results(marker)"
                )
            sa_row = conn.execute(
                "SELECT sql FROM sqlite_master "
                "WHERE type = 'table' AND name = 'spend_attempts'"
            ).fetchone()
            sa_sql = sa_row[0] if sa_row and sa_row[0] else ""
            if sa_sql and "breach" not in sa_sql:
                new_columns = [
                    "job_id",
                    "attempt_id",
                    "reserved_usd",
                    "actual_usd",
                    "state",
                    "details_json",
                    "created_at",
                    "settled_at",
                ]
                indexes = []
                for _row in conn.execute(
                    "SELECT name, sql FROM sqlite_master "
                    "WHERE type = 'index' AND tbl_name = 'spend_attempts' "
                    "AND sql IS NOT NULL"
                ):
                    _cols = [
                        r[2]
                        for r in conn.execute(f"PRAGMA index_info({_row[0]!r})")
                    ]
                    if any(c not in new_columns for c in _cols):
                        continue
                    indexes.append(_row[1])
                columns = [
                    row[1]
                    for row in conn.execute("PRAGMA table_info(spend_attempts)")
                    if row[1] in new_columns
                ]
                column_list = ", ".join(columns)
                select_list = column_list
                if "state" not in columns:
                    # #2201: pre-state legacy tables (repaired by
                    # _rescue_indexed_columns later) lack the NOT NULL
                    # state column the widened table declares; seed
                    # 'reserved' and let the #1976 rescue backfill it
                    # from actual_usd in the next transaction.
                    column_list = f"{column_list}, state"
                    select_list = f"{select_list}, 'reserved'"
                conn.execute("DROP TABLE IF EXISTS spend_attempts_new")
                conn.execute(
                    "CREATE TABLE spend_attempts_new ("
                    "job_id TEXT NOT NULL REFERENCES review_jobs(job_id), "
                    "attempt_id TEXT NOT NULL, "
                    "reserved_usd TEXT NOT NULL, "
                    "actual_usd TEXT, "
                    "state TEXT NOT NULL CHECK (state IN "
                    "('reserved', 'settled', 'not_sent', 'breach')), "
                    "details_json TEXT NOT NULL, "
                    "created_at REAL NOT NULL, settled_at REAL, "
                    "PRIMARY KEY (job_id, attempt_id)"
                    ")"
                )
                conn.execute(
                    f"INSERT INTO spend_attempts_new ({column_list}) "
                    f"SELECT {select_list} FROM spend_attempts"
                )
                conn.execute("DROP TABLE spend_attempts")
                conn.execute(
                    "ALTER TABLE spend_attempts_new RENAME TO spend_attempts"
                )
                for index_sql in indexes:
                    try:
                        conn.execute(index_sql)
                    except sqlite3.OperationalError as exc:
                        logger.warning(
                            "skipping legacy spend_attempts index during "
                            "rebuild: %s",
                            exc,
                        )
            fk_after = {
                tuple(row) for row in conn.execute("PRAGMA foreign_key_check")
            }
            introduced = fk_after - fk_before
            if introduced:
                raise RuntimeError(
                    "foreign key check failed after check-constraint migration"
                )
            if fk_before:
                logger.warning(
                    "%d pre-existing foreign key violation(s) "
                    "tolerated during check-constraint migration "
                    "(not introduced by the rebuild)",
                    len(fk_before),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.execute("PRAGMA foreign_keys=ON")

    with closing(connect()) as conn:
        try:
            _begin_write(conn, total_s=_INIT_LOCK_TIMEOUT_S)
            _rescue_indexed_columns(conn)
            _dedupe_pascal_command_sources(conn)
            _execute_schema(conn, _SCHEMA)
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(spend_caps)")
            }
            if "status" not in columns:
                conn.execute(
                    "ALTER TABLE spend_caps ADD COLUMN status TEXT NOT NULL DEFAULT 'open'"
                )
            # #1642: a legacy nullable status column can hold NULL
            # rows (predate the column); backfill them to 'open' (the
            # ALTER default's intent) instead of leaving the cap
            # permanently wedged as closed/invalid.
            conn.execute(
                "UPDATE spend_caps SET status = 'open' WHERE status IS NULL"
            )
            # #1747: jobs queued from an explicit @pascal review on
            # a draft PR carry allow_draft=1 so _current_pr admits
            # exactly those (webhook ingestion stays draft-blind).
            # ALTER appends at the end; every read names columns.
            job_scalar_columns = {
                row[1] for row in conn.execute("PRAGMA table_info(review_jobs)")
            }
            if "allow_draft" not in job_scalar_columns:
                conn.execute(
                    "ALTER TABLE review_jobs ADD COLUMN "
                    "allow_draft INTEGER NOT NULL DEFAULT 0"
                )
            command_columns = {
                row[1] for row in conn.execute("PRAGMA table_info(pascal_commands)")
            }
            if "source_kind" not in command_columns:
                # Column-order note (#972): ALTER appends source_kind
                # at the end, while fresh _SCHEMA places it before
                # created_at. Order is NOT part of the schema contract
                # — every query uses explicit column lists — so the
                # two paths intentionally never converge. Do not add
                # positional (SELECT *) reads against this table.
                conn.execute(
                    "ALTER TABLE pascal_commands ADD COLUMN source_kind TEXT"
                )
            # #346: the old (repo, source_comment_id) unique index
            # conflated GitHub's separate issue-comment and
            # review-comment id sequences. Backfill pre-existing
            # rows as issue_comment (the dominant @pascal source;
            # a redelivered legacy review-comment webhook would
            # simply re-queue, never silently drop) and ensure the
            # kind-scoped unique index exists.
            #
            # #494: the kind-scoped index lives under its OWN name
            # (idx_pascal_commands_source_kind), never the pre-#346
            # name (idx_pascal_commands_source). A downgraded old
            # binary runs `CREATE INDEX IF NOT EXISTS
            # idx_pascal_commands_source ON (repo, source_comment_id)`
            # in its init and then `ON CONFLICT(repo, source_comment_id)`
            # on every @pascal command; if HEAD's kind-scoped index
            # kept the shared name, the old binary's CREATE was a
            # silent no-op and every command insert failed the
            # conflict-arbiter check. Drop the legacy-named index
            # (any shape — the old two-column one or a prior HEAD
            # kind-scoped one) so the legacy name is free again, and
            # create/reuse the new-named kind-scoped unique index.
            # All of this is re-runnable: an interrupted init is
            # repaired on the next start.
            conn.execute(
                "UPDATE pascal_commands SET source_kind = 'issue_comment' "
                "WHERE source_comment_id IS NOT NULL "
                "AND source_kind IS NULL"
            )
            conn.execute("DROP INDEX IF EXISTS idx_pascal_commands_source")
            # #1639: gate on uniqueness structurally, not on a
            # stored-SQL substring — a legacy index with the right
            # columns but non-unique would leave record_command's
            # ON CONFLICT arbiter with no matching unique constraint.
            has_source_unique = False
            for _idx in conn.execute("PRAGMA index_list(pascal_commands)"):
                # (seq, name, unique, origin, partial)
                if not _idx[2]:
                    continue
                _cols = [
                    r[2] for r in conn.execute(f"PRAGMA index_info({_idx[1]!r})")
                ]
                if _idx[1] == "idx_pascal_commands_source_kind" and _cols == [
                    "repo",
                    "source_kind",
                    "source_comment_id",
                ]:
                    has_source_unique = True
                    break
            if not has_source_unique:
                _dedupe_pascal_command_sources(conn)
                conn.execute("DROP INDEX IF EXISTS idx_pascal_commands_source_kind")
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS "
                    "idx_pascal_commands_source_kind "
                    "ON pascal_commands(repo, source_kind, source_comment_id) "
                    "WHERE source_comment_id IS NOT NULL "
                    "AND source_kind IS NOT NULL"
                )
            if "claimed_at" not in command_columns:
                conn.execute(
                    "ALTER TABLE pascal_commands ADD COLUMN claimed_at REAL"
                )
            if "claim_token" not in command_columns:
                conn.execute(
                    "ALTER TABLE pascal_commands ADD COLUMN claim_token TEXT"
                )
            feedback_columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(comment_feedback)")
            }
            for column, ddl in (
                ("finding_key", "TEXT NOT NULL DEFAULT ''"),
                ("path", "TEXT NOT NULL DEFAULT ''"),
                ("finding_title", "TEXT NOT NULL DEFAULT ''"),
            ):
                if column not in feedback_columns:
                    conn.execute(
                        f"ALTER TABLE comment_feedback ADD COLUMN {column} {ddl}"
                    )
            # #522: feedback_memory filters repo + finding_key and
            # groups by finding_key on every job attempt; without
            # this index SQLite scans every repo row and builds a
            # temp B-tree for the GROUP BY (the table is never
            # pruned). Created here so legacy tables have the
            # finding_key column first.
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_comment_feedback_repo_finding "
                "ON comment_feedback(repo, finding_key)"
            )
            # #1640: a legacy comment_feedback table created without
            # the composite PRIMARY KEY opened fine, but every
            # record_feedback raised ON CONFLICT arbiter error
            # (silently swallowed by the worker). Detect the unique
            # key structurally via index_list/index_info and, when
            # absent, dedupe (keeping the latest observation per
            # key) then restore it as an explicit unique index.
            feedback_key_unique = False
            for _idx in conn.execute("PRAGMA index_list(comment_feedback)"):
                # (seq, name, unique, origin, partial)
                if not _idx[2]:
                    continue
                _cols = [
                    r[2] for r in conn.execute(f"PRAGMA index_info({_idx[1]!r})")
                ]
                if _cols == ["repo", "number", "comment_id", "sentiment"]:
                    feedback_key_unique = True
                    break
            if not feedback_key_unique:
                conn.execute(
                    "DELETE FROM comment_feedback WHERE rowid IN ("
                    "SELECT rowid FROM ("
                    "SELECT rowid, ROW_NUMBER() OVER ("
                    "PARTITION BY repo, number, comment_id, sentiment "
                    "ORDER BY updated_at DESC, rowid DESC) AS rn "
                    "FROM comment_feedback"
                    ") WHERE rn > 1)"
                )
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_comment_feedback_key "
                    "ON comment_feedback(repo, number, comment_id, sentiment)"
                )
            budget_columns = {
                row[1] for row in conn.execute("PRAGMA table_info(review_budgets)")
            }
            if "benchmark_experiment_id" not in budget_columns:
                conn.execute(
                    "ALTER TABLE review_budgets "
                    "ADD COLUMN benchmark_experiment_id TEXT"
                )
            # #1641: a legacy worker_heartbeats(worker_id)-only table
            # opened fine, but heartbeat writes and worker_liveness
            # both raised no-such-column last_seen, silently killing
            # liveness. Existing rows read as ancient (alive: false)
            # until the worker next ticks.
            worker_columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(worker_heartbeats)")
            }
            if worker_columns and "last_seen" not in worker_columns:
                conn.execute(
                    "ALTER TABLE worker_heartbeats "
                    "ADD COLUMN last_seen REAL NOT NULL DEFAULT 0"
                )
            # #1635: a pre-UNIQUE review_results table never regained
            # marker uniqueness (CREATE TABLE IF NOT EXISTS is a
            # no-op on legacy DBs), so two jobs could save the same
            # marker and both claim the single POST. Detect the
            # unique(marker) constraint structurally (index_list/
            # index_info, like #971) and restore it as an explicit
            # unique index — semantically what fresh UNIQUE declares.
            # Legacy duplicate markers are deduped first (#1977) so a
            # pre-existing duplicate cannot wedge init with a raw
            # IntegrityError.
            marker_unique = False
            for _idx in conn.execute("PRAGMA index_list(review_results)"):
                # (seq, name, unique, origin, partial)
                if not _idx[2]:
                    continue
                _cols = [
                    r[2] for r in conn.execute(f"PRAGMA index_info({_idx[1]!r})")
                ]
                if _cols == ["marker"]:
                    marker_unique = True
                    break
            if not marker_unique:
                _dedupe_review_result_markers(conn)
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_review_results_marker "
                    "ON review_results(marker)"
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    # Migration: pass_mode column + 5-column uniqueness (#47).
    # Pre-pass_mode DBs carry uniqueness as a 4-column TABLE
    # constraint (sqlite_autoindex), which DROP INDEX cannot
    # remove — those tables are rebuilt. Fresh tables already
    # have the 5-column constraint and are left untouched.
    with closing(connect()) as conn:
        # Detection must happen under the write lock: two processes
        # constructing the store concurrently on a pre-migration DB
        # would otherwise both decide to migrate and the loser would
        # re-run ALTER/rebuild on the already-migrated table (#47
        # review). foreign_keys=OFF precedes BEGIN (no-op inside a
        # transaction) and stays off only for this migration.
        conn.execute("PRAGMA foreign_keys=OFF")
        try:
            _begin_write(conn, total_s=_INIT_LOCK_TIMEOUT_S)
            job_columns = {
                row[1] for row in conn.execute("PRAGMA table_info(review_jobs)")
            }
            # Structural 4-col UNIQUE detection via PRAGMA
            # index_list/index_info (#971): SQLite stores the
            # creator's verbatim DDL, so a case-sensitive regex on
            # table sql misses lowercase/non-canonical spellings
            # and the #47 symptom recurs. The regex (now
            # case-insensitive) stays as a belt-and-braces fallback
            # for autoindexes index_list might not surface.
            table_row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'review_jobs'"
            ).fetchone()
            table_sql = table_row[0] if table_row and table_row[0] else ""
            _four = ["repo", "number", "head_sha", "prompt_version"]
            needs_rebuild = False
            for _idx in conn.execute("PRAGMA index_list(review_jobs)"):
                # (seq, name, unique, origin, partial)
                if not _idx[2]:
                    continue
                _cols = [
                    r[2] for r in conn.execute(f"PRAGMA index_info({_idx[1]!r})")
                ]
                # index_info row: (seqno, cid, name); expression
                # indexes yield name=None and never match _four.
                if _cols == _four:
                    needs_rebuild = True
                    break
            if not needs_rebuild:
                needs_rebuild = bool(
                    re.search(
                        r"UNIQUE\s*\(\s*repo,\s*number,\s*head_sha,\s*prompt_version\s*\)",
                        table_sql,
                        re.IGNORECASE,
                    )
                )
            needs_pass_mode = "pass_mode" not in job_columns

            # #969 convergence gate: after the pre-#89 migration a
            # redundant uq_review_jobs_unique could persist forever
            # beside the 5-col table constraint (fresh schema has
            # no such standalone index). Detect table-constraint
            # + standalone-duplicate and drop the duplicate here.
            def _index_cols(name):
                return [r[2] for r in conn.execute(f"PRAGMA index_info({name!r})")]

            _five = ["repo", "number", "head_sha", "prompt_version", "pass_mode"]
            _has_uq_dup = any(
                row[1] == "uq_review_jobs_unique"
                and row[3] == "c"
                and _index_cols(row[1]) == _five
                for row in conn.execute("PRAGMA index_list(review_jobs)")
            )
            _has_table_unique = any(
                row[3] == "u" and _index_cols(row[1]) == _five
                for row in conn.execute("PRAGMA index_list(review_jobs)")
            )
            # #2101: the 5-col uniqueness is now a PARTIAL index
            # (delivery rows only, so a spawn can share a head with
            # the row it replaces), so a duplicate index is a plain
            # superset of it and always goes.
            _has_partial_head = any(
                row[1] == "idx_review_jobs_head" and _index_cols(row[1]) == _five
                for row in conn.execute("PRAGMA index_list(review_jobs)")
            )
            needs_converge = _has_uq_dup and (
                _has_table_unique or _has_partial_head
            )
            # #970: a pass_mode-present table with NO 5-col
            # uniqueness at all satisfied none of the gates above,
            # so init was a silent no-op and the DB-level dedup
            # guarantee the fresh schema promises was never
            # restored. Detect it structurally (verbatim-DDL
            # regexes miss too much, cf. #971) and restore via the
            # else-branch unique index below. A missing pass_mode
            # column is handled by the ALTER path, not here.
            _has_five_col_unique = (
                _has_table_unique or _has_uq_dup or _has_partial_head
            )
            needs_unique_restore = (
                "pass_mode" in job_columns and not _has_five_col_unique
            )
            if (
                needs_pass_mode
                or needs_rebuild
                or needs_converge
                or needs_unique_restore
            ):
                # Snapshot FK violations before migrating (#702):
                # the post-rebuild check below must only fail on
                # orphans the rebuild itself introduces, not on
                # pre-existing unrelated ones that would wedge
                # init forever. Inside the guard so already-
                # migrated DBs pay no whole-DB scan per init.
                fk_before = {
                    tuple(row) for row in conn.execute("PRAGMA foreign_key_check")
                }
                if needs_converge:
                    conn.execute("DROP INDEX IF EXISTS uq_review_jobs_unique")
                if needs_pass_mode:
                    conn.execute(
                        "ALTER TABLE review_jobs ADD COLUMN "
                        "pass_mode TEXT NOT NULL DEFAULT 'single'"
                    )
                if needs_rebuild:
                    # Intersect with the new table's columns (#973):
                    # an extra old column (e.g. a future ALTER landed
                    # before this rebuild block) must be dropped
                    # explicitly instead of wedging every init with
                    # "table review_jobs_new has no column named ...".
                    new_columns = [
                        "job_id",
                        "repo",
                        "number",
                        "head_sha",
                        "installation_id",
                        "prompt_version",
                        "pass_mode",
                        "state",
                        "created_at",
                        "updated_at",
                        "attempt_count",
                        "lease_owner",
                        "lease_token",
                        "lease_until",
                        "allow_draft",
                        "received_at",
                    ]
                    # #1567: capture legacy index SQL and replay it
                    # defensively — an index on a column dropped by
                    # the rebuild (including partial-index WHERE
                    # columns and expressions that index_info cannot
                    # enumerate) raised OperationalError and wedged
                    # init forever. index_info is not used as a
                    # prefilter so expression indexes on rebuilt
                    # columns are still restored.
                    indexes = [
                        _index_row[0]
                        for _index_row in conn.execute(
                            "SELECT sql FROM sqlite_master "
                            "WHERE type = 'index' AND tbl_name = 'review_jobs' "
                            "AND sql IS NOT NULL"
                        )
                    ]
                    columns = [
                        row[1]
                        for row in conn.execute("PRAGMA table_info(review_jobs)")
                        if row[1] in new_columns
                    ]
                    column_list = ", ".join(columns)
                    # Legacy rows predating the fresh CHECKs (#2126)
                    # could carry stale state values, non-binary
                    # allow_draft, or non-positive number/
                    # installation_id. Copying them verbatim raised
                    # IntegrityError inside init and wedged every
                    # boot. Repair constrained columns on the way in
                    # and log the affected job ids so the ledger
                    # always opens.
                    select_exprs = []
                    for _col in columns:
                        if _col == "state":
                            select_exprs.append(
                                "CASE WHEN state IN ('queued', "
                                "'processing', 'complete', 'blocked', "
                                "'failed') THEN state ELSE 'failed' END"
                            )
                        elif _col == "allow_draft":
                            select_exprs.append(
                                "CASE WHEN allow_draft IN (0, 1) "
                                "THEN allow_draft ELSE 0 END"
                            )
                        elif _col == "installation_id":
                            select_exprs.append(
                                "CASE WHEN typeof(installation_id) = "
                                "'integer' AND installation_id > 0 "
                                "THEN installation_id ELSE 1 END"
                            )
                        elif _col == "number":
                            # Repaired in the pre-pass below; keep
                            # the column as-is on the copy.
                            select_exprs.append("number")
                        else:
                            select_exprs.append(_col)
                    repair_predicates = []
                    if "state" in columns:
                        repair_predicates.append(
                            "state IS NULL OR state NOT IN ('queued', "
                            "'processing', 'complete', 'blocked', "
                            "'failed')"
                        )
                    if "allow_draft" in columns:
                        repair_predicates.append(
                            "allow_draft IS NULL OR allow_draft NOT IN (0, 1)"
                        )
                    if "installation_id" in columns:
                        repair_predicates.append(
                            "typeof(installation_id) != 'integer' "
                            "OR installation_id <= 0"
                        )
                    if "number" in columns:
                        # Validity matches the max query below: a
                        # positive REAL satisfies CHECK (number > 0)
                        # after INTEGER affinity stores it (e.g.
                        # 5.0 -> 5), so it must not be renumbered
                        # (#2126 review).
                        repair_predicates.append(
                            "typeof(number) NOT IN ('integer', 'real') "
                            "OR number <= 0"
                        )
                    number_repaired_jobs = []
                    if "number" in columns:
                        # #2126 review: repaired numbers must be
                        # guaranteed above EVERY existing positive
                        # numeric value (including REAL rows the
                        # integer-only MAX ignored), and distinct
                        # from each other — the old
                        # MAX(int)+rowid could equal a valid row
                        # and re-raise IntegrityError inside init.
                        # Assign base+k (k by rowid order) in a
                        # pre-pass; the legacy table has no CHECK
                        # constraints yet, and base+k is unique
                        # across the table, so the 4-col UNIQUE
                        # cannot collide either.
                        # #2179: a legacy row holding 9e999 stores
                        # REAL infinity (typeof='real', number > 0), so
                        # MAX(number) returned inf and int() raised raw
                        # OverflowError inside the migration. A valid
                        # row at the SQLite INTEGER maximum also made
                        # number_base + offset overflow at bind time.
                        _max_safe_real = 9e18
                        max_row = conn.execute(
                            "SELECT MAX(number) FROM review_jobs "
                            "WHERE (typeof(number) = 'integer' "
                            "AND number > 0 AND number <= ?) "
                            "OR (typeof(number) = 'real' "
                            "AND number > 0 AND number < ?)",
                            (_SQLITE_INT64_MAX - 1, _max_safe_real),
                        ).fetchone()
                        number_base = 0
                        if max_row is not None and max_row[0] is not None:
                            try:
                                number_base = max(0, int(max_row[0]))
                            except (OverflowError, TypeError, ValueError):
                                number_base = 0
                        bad_number_rows = [
                            (r[0], r[1])
                            for r in conn.execute(
                                "SELECT rowid, job_id FROM review_jobs "
                                "WHERE typeof(number) NOT IN ('integer', 'real') "
                                "OR number <= 0 "
                                "OR (typeof(number) = 'real' AND number >= ?) "
                                "ORDER BY rowid",
                                (_max_safe_real,),
                            )
                        ]
                        # Capture the number-only repairs here: the
                        # UPDATE below makes the repair predicate
                        # false, so the logging query after it would
                        # never see these rows (#2126 review).
                        number_repaired_jobs = [
                            job_id for _, job_id in bad_number_rows
                        ]
                        used_numbers = {
                            row[0]
                            for row in conn.execute(
                                "SELECT number FROM review_jobs "
                                "WHERE typeof(number) = 'integer' AND number > 0"
                            )
                        }
                        candidate = number_base
                        for rowid, _job_id in bad_number_rows:
                            candidate += 1
                            # Bounded search: in any realistic ledger a
                            # free positive number is found within a few
                            # probes; cap at len(used_numbers) + 2 so a
                            # dense run up to INT64_MAX cannot spin
                            # forever inside the migration transaction.
                            probes = 0
                            max_probes = len(used_numbers) + 2
                            while (
                                candidate > _SQLITE_INT64_MAX
                                or candidate in used_numbers
                            ):
                                probes += 1
                                if probes > max_probes:
                                    raise RuntimeError(
                                        "cannot allocate a free review number "
                                        "during migration"
                                    )
                                if candidate > _SQLITE_INT64_MAX:
                                    candidate = 1
                                else:
                                    candidate += 1
                            used_numbers.add(candidate)
                            conn.execute(
                                "UPDATE review_jobs SET number = ? WHERE rowid = ?",
                                (candidate, rowid),
                            )
                    if repair_predicates:
                        repaired_jobs = [
                            row[0]
                            for row in conn.execute(
                                "SELECT job_id FROM review_jobs WHERE "
                                + " OR ".join(repair_predicates)
                            )
                        ]
                        for job_id in number_repaired_jobs:
                            if job_id not in repaired_jobs:
                                repaired_jobs.append(job_id)
                        if repaired_jobs:
                            logger.warning(
                                "repaired %d legacy review_jobs row(s) "
                                "with stale constraint values during "
                                "rebuild: %s",
                                len(repaired_jobs),
                                ", ".join(str(job) for job in repaired_jobs[:20]),
                            )
                    # A leftover review_jobs_new means an interrupted
                    # legacy rebuild (pre-3.12 implicit DDL commit)
                    # (#702). It is migration scratch — created and
                    # renamed within one transaction, never
                    # authoritative (review_jobs is) — so drop it
                    # and proceed instead of failing every init.
                    # Guard on schema shape: a matching scratch is
                    # dropped quietly; a foreign-shaped table is
                    # dropped with a warning rather than trusted.
                    stale = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                        "AND name = 'review_jobs_new'"
                    ).fetchone()
                    if stale:
                        stale_columns = [
                            row[1]
                            for row in conn.execute(
                                "PRAGMA table_info(review_jobs_new)"
                            )
                        ]
                        if stale_columns != [
                            "job_id",
                            "repo",
                            "number",
                            "head_sha",
                            "installation_id",
                            "prompt_version",
                            "pass_mode",
                            "state",
                            "created_at",
                            "updated_at",
                            "attempt_count",
                            "lease_owner",
                            "lease_token",
                            "lease_until",
                            "allow_draft",
                            "received_at",
                        ]:
                            logger.warning(
                                "dropping stale review_jobs_new with "
                                "unexpected schema %r during pass_mode "
                                "migration",
                                stale_columns,
                            )
                        conn.execute("DROP TABLE review_jobs_new")
                    conn.execute(
                        "CREATE TABLE review_jobs_new ("
                        "job_id TEXT PRIMARY KEY, "
                        "repo TEXT NOT NULL, "
                        "number INTEGER NOT NULL CHECK (number > 0), "
                        "head_sha TEXT NOT NULL, "
                        "installation_id INTEGER NOT NULL CHECK (installation_id > 0), "
                        "prompt_version TEXT NOT NULL, "
                        "pass_mode TEXT NOT NULL DEFAULT 'single', "
                        "state TEXT NOT NULL CHECK (state IN "
                        "('queued', 'processing', 'complete', 'blocked', 'failed')), "
                        "created_at REAL NOT NULL, "
                        "updated_at REAL NOT NULL, "
                        "attempt_count INTEGER NOT NULL DEFAULT 0, "
                        "lease_owner TEXT, "
                        "lease_token TEXT, "
                        "lease_until REAL, "
                        "allow_draft INTEGER NOT NULL DEFAULT 0 "
                        "CHECK (allow_draft IN (0, 1)), "
                        "received_at REAL, "
                        "UNIQUE (repo, number, head_sha, prompt_version, pass_mode)"
                        ")"
                    )
                    conn.execute(
                        f"INSERT INTO review_jobs_new ({column_list}) "
                        f"SELECT {', '.join(select_exprs)} FROM review_jobs"
                    )
                    conn.execute("DROP TABLE review_jobs")
                    conn.execute(
                        "ALTER TABLE review_jobs_new RENAME TO review_jobs"
                    )
                    for index_sql in indexes:
                        # #969: review_jobs_new already carries
                        # the 5-col table UNIQUE; replaying a
                        # redundant uq_review_jobs_unique (same
                        # tuple, origin c) would persist forever
                        # on migrated DBs that fresh DBs lack.
                        if "uq_review_jobs_unique" in index_sql:
                            continue
                        try:
                            conn.execute(index_sql)
                        except sqlite3.OperationalError as exc:
                            logger.warning(
                                "skipping legacy review_jobs index during "
                                "pass_mode rebuild: %s",
                                exc,
                            )
                elif not needs_converge:
                    # #969: on the converge path the duplicate was
                    # just dropped and the table constraint already
                    # enforces the tuple — do not recreate it.
                    conn.execute(
                        "CREATE UNIQUE INDEX IF NOT EXISTS uq_review_jobs_unique "
                        "ON review_jobs(repo, number, head_sha, prompt_version, pass_mode)"
                    )
                fk_after = {
                    tuple(row) for row in conn.execute("PRAGMA foreign_key_check")
                }
                introduced = fk_after - fk_before
                if introduced:
                    raise RuntimeError(
                        "foreign key check failed after review_jobs migration"
                    )
                if fk_before:
                    logger.warning(
                        "%d pre-existing foreign key violation(s) "
                        "tolerated during review_jobs migration "
                        "(not introduced by the rebuild)",
                        len(fk_before),
                    )
                conn.commit()
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.execute("PRAGMA foreign_keys=ON")

    # Migration (#2101): a spawned takeover row carries received_at
    # and must be able to stand next to the row it replaces, so the
    # 5-column UNIQUE has to become a partial index (delivery rows
    # only) on every DB created before it. SQLite cannot drop a
    # table constraint, so the table is rebuilt with the widened
    # shape; indexes are recreated from their stored SQL. This runs
    # after the #969/#970 block above so that block never sees the
    # partial index (whose predicate it does not model); the
    # per-head dedup guarantee moves to idx_review_jobs_head.
    with closing(connect()) as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        try:
            # #2200: detection must happen under the write lock, like
            # the #47 migration above. Outside it, two concurrent
            # inits both see a pre-received_at ledger and the loser
            # runs ALTER TABLE on the rebuilt table, raising
            # "duplicate column name: received_at".
            _begin_write(conn, total_s=_INIT_LOCK_TIMEOUT_S)
            columns = [
                row[1] for row in conn.execute("PRAGMA table_info(review_jobs)")
            ]
            # #2221: do not trust the index name alone — a same-named
            # index over other columns (or a non-partial one) must not
            # skip the #2101 rebuild, or received_at is never added and
            # the 5-col UNIQUE keeps blocking spawned takeover rows.
            _five_cols = [
                "repo",
                "number",
                "head_sha",
                "prompt_version",
                "pass_mode",
            ]
            index_rows = list(conn.execute("PRAGMA index_list(review_jobs)"))
            has_partial = any(
                row[1] == "idx_review_jobs_head"
                and bool(row[4])
                and [
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM pragma_index_info(?)", (row[1],)
                    )
                ]
                == _five_cols
                for row in index_rows
            )
            # #2272: _SCHEMA creates the partial index before this
            # migration runs, so its presence alone no longer proves the
            # table was rebuilt. A legacy table-level 5-col UNIQUE still
            # blocks spawn rows and must be rebuilt away.
            has_table_unique = any(
                row[3] == "u"
                and [
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM pragma_index_info(?)", (row[1],)
                    )
                ]
                == _five_cols
                for row in index_rows
            )
            # The rebuild's own ALTER ADD received_at is guarded by
            # `"received_at" not in columns`, so a ledger that already has
            # the column but a wrong-shaped index still migrates cleanly
            # (no duplicate-column boot failure).
            if columns and (not has_partial or has_table_unique):
                # The 5-col UNIQUE predicates below are replaced by the
                # partial index, so none of them may be replayed.
                index_sql = [
                    row[0]
                    for row in conn.execute(
                        "SELECT sql FROM sqlite_master WHERE type = 'index' "
                        "AND tbl_name = 'review_jobs' AND sql IS NOT NULL "
                        "AND name NOT IN ('uq_review_jobs_unique', "
                        "'idx_review_jobs_head')"
                    ).fetchall()
                ]
                if "received_at" not in columns:
                    conn.execute(
                        "ALTER TABLE review_jobs ADD COLUMN received_at REAL"
                    )
                spawn_columns = [
                    "job_id",
                    "repo",
                    "number",
                    "head_sha",
                    "installation_id",
                    "prompt_version",
                    "pass_mode",
                    "state",
                    "created_at",
                    "updated_at",
                    "attempt_count",
                    "lease_owner",
                    "lease_token",
                    "lease_until",
                    "allow_draft",
                    "received_at",
                ]
                # #2199: intersect legacy columns with the fixed
                # review_jobs_spawn schema — an extra legacy column
                # otherwise made the INSERT fail with "no column named"
                # inside every init.
                columns = [
                    row[1]
                    for row in conn.execute("PRAGMA table_info(review_jobs)")
                    if row[1] in spawn_columns
                ]
                column_list = ", ".join(columns)
                # #2220: project every constrained column to a valid
                # value, mirroring the #2126 rebuild — a stale
                # allow_draft/number/installation_id otherwise failed
                # review_jobs_spawn's CHECK and wedged every boot.
                # Renumber invalid numbers above valid ones first so
                # the 5-col head uniqueness cannot collide.
                if "number" in columns:
                    bad_numbers = conn.execute(
                        "SELECT rowid FROM review_jobs "
                        "WHERE typeof(number) NOT IN ('integer','real') "
                        "OR number <= 0 ORDER BY rowid"
                    ).fetchall()
                    if bad_numbers:
                        max_row = conn.execute(
                            "SELECT MAX(number) FROM review_jobs "
                            "WHERE (typeof(number) = 'integer' "
                            "AND number > 0 AND number <= ?) "
                            "OR (typeof(number) = 'real' "
                            "AND number > 0 AND number < 9e18)",
                            (_SQLITE_INT64_MAX - 1,),
                        ).fetchone()
                        base = 0
                        if max_row and max_row[0] is not None:
                            try:
                                base = max(0, int(max_row[0]))
                            except (OverflowError, TypeError, ValueError):
                                base = 0
                        # Assign fresh numbers avoiding every existing
                        # positive integer/real value so the legacy
                        # 5-col UNIQUE cannot collide mid-update.
                        used = {
                            r[0]
                            for r in conn.execute(
                                "SELECT number FROM review_jobs "
                                "WHERE typeof(number) IN ('integer','real') "
                                "AND number > 0"
                            )
                        }
                        candidate = base
                        for (rowid,) in bad_numbers:
                            candidate += 1
                            while (
                                candidate > _SQLITE_INT64_MAX or candidate in used
                            ):
                                candidate = (
                                    1
                                    if candidate > _SQLITE_INT64_MAX
                                    else candidate + 1
                                )
                            used.add(candidate)
                            conn.execute(
                                "UPDATE review_jobs SET number = ? WHERE rowid = ?",
                                (candidate, rowid),
                            )
                select_list = ", ".join(
                    "CASE WHEN state IN ('queued', 'processing', "
                    "'complete', 'blocked', 'failed') THEN state "
                    "ELSE 'failed' END AS state"
                    if column == "state"
                    else "CASE WHEN allow_draft IN (0, 1) THEN allow_draft "
                    "ELSE 0 END AS allow_draft"
                    if column == "allow_draft"
                    else "CASE WHEN typeof(installation_id) = 'integer' "
                    "AND installation_id > 0 THEN installation_id "
                    "ELSE 1 END AS installation_id"
                    if column == "installation_id"
                    else "CASE WHEN typeof(number) IN ('integer', 'real') "
                    "AND number > 0 THEN number ELSE 1 END AS number"
                    if column == "number"
                    else column
                    for column in columns
                )
                conn.execute(
                    "CREATE TABLE review_jobs_spawn ("
                    "job_id TEXT PRIMARY KEY, "
                    "repo TEXT NOT NULL, "
                    "number INTEGER NOT NULL CHECK (number > 0), "
                    "head_sha TEXT NOT NULL, "
                    "installation_id INTEGER NOT NULL CHECK (installation_id > 0), "
                    "prompt_version TEXT NOT NULL, "
                    "pass_mode TEXT NOT NULL DEFAULT 'single', "
                    "state TEXT NOT NULL CHECK (state IN "
                    "('queued', 'processing', 'complete', 'blocked', 'failed')), "
                    "created_at REAL NOT NULL, "
                    "updated_at REAL NOT NULL, "
                    "attempt_count INTEGER NOT NULL DEFAULT 0, "
                    "lease_owner TEXT, "
                    "lease_token TEXT, "
                    "lease_until REAL, "
                    "allow_draft INTEGER NOT NULL DEFAULT 0 "
                    "CHECK (allow_draft IN (0, 1)), "
                    "received_at REAL"
                    ")"
                )
                conn.execute(
                    f"INSERT INTO review_jobs_spawn ({column_list}) "
                    f"SELECT {select_list} FROM review_jobs"
                )
                conn.execute("DROP TABLE review_jobs")
                conn.execute("ALTER TABLE review_jobs_spawn RENAME TO review_jobs")
                for sql in index_sql:
                    try:
                        conn.execute(sql)
                    except sqlite3.OperationalError as exc:
                        # #2199: an index over a dropped extra legacy
                        # column must not wedge init after the rebuild;
                        # any other failure (duplicates, lock) must
                        # still surface rather than silently dropping
                        # a uniqueness constraint.
                        if "no such column" not in str(exc):
                            raise
                        logger.warning(
                            "skipping legacy review_jobs index over "
                            "dropped column during #2101 rebuild: %s",
                            exc,
                        )
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_review_jobs_head "
                    "ON review_jobs(repo, number, head_sha, prompt_version, "
                    "pass_mode) WHERE received_at IS NULL"
                )
                conn.commit()
            else:
                # The no-op path still holds the BEGIN IMMEDIATE write
                # lock (this is a fresh _connect() connection, so no
                # caller transaction exists to lose); roll back only to
                # release that lock.
                conn.rollback()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.execute("PRAGMA foreign_keys=ON")

    # #2213: plain (non-partial) tuple lookup index for the per-head
    # probes (enqueue_review existing-head lookup, head_leftover,
    # has_other_prompt_version_jobs). idx_review_jobs_head is partial
    # (WHERE received_at IS NULL), so queries that must also see
    # spawned takeover rows cannot use it and fell back to scanning
    # the repo's whole history. Created after migrations so pre-
    # pass_mode databases (which lack the column until the #47
    # rebuild) construct cleanly.
    with closing(connect()) as conn:
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_review_jobs_head_lookup "
            "ON review_jobs(repo, number, head_sha, prompt_version, pass_mode)"
        )
        conn.commit()
