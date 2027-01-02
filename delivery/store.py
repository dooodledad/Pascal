"""SQLite-backed, idempotent storage for GitHub review deliveries."""

from __future__ import annotations

import hashlib
import logging
import math
import json
import os
import re
import sqlite3
import struct
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from urllib.parse import unquote

from engine.config import KNOWN_PASS_MODES
from engine.safe_repr import bounded_repr
from .finding_text import parse_finding_header

logger = logging.getLogger(__name__)

# Block reason the worker stores and the explicit-retry path matches.
UNPARSEABLE_OUTPUT_REASON = "unparseable model output"

# Clean-PR LGTM markers interpolate the full repo path, which GitLab does
# not length-cap (#1561); 2048 matches the store's other text caps and
# comfortably holds deeply nested group/project paths.
_MAX_REVIEW_MARKER_CHARS = 2048

# #1379: upper bound for a job lease (24h). A finite-but-huge lease
# (1e308) wedged a job forever; a sub-ulp lease was born-expired by float
# rounding. Validated in claim_next/renew_lease and the worker ctor.
MAX_LEASE_SECONDS = 86400.0
# #2254/#3191: per-head cap on worker-spawned automatic review
# incarnations (dead-letter/leash takeovers and scheduled redos). Each
# fresh incarnation resets attempt_count and gets a fresh budget, so
# without one shared cap a poison head retries forever.
MAX_AUTOMATIC_GENERATIONS = 3


class StoreCorruptionError(sqlite3.DatabaseError):
    """The ledger file failed SQLite's integrity check at startup (#1515).

    A DatabaseError subclass so callers that already handle SQLite
    failures still catch it; writable construction fails fast with this
    named error instead of letting corruption surface mid-operation.
    """


# Terminal review-job states: once here a job is never claimed again,
# so its dedupe row is the only ledger row that becomes safe to
# prune once it is also older than the retention window (#455).
_TERMINAL_JOB_STATES = ("complete", "blocked", "failed")

_SHA_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
# A job claimed this many times without finishing is dead-lettered to
# the terminal 'failed' state instead of retrying forever (#67).
DEFAULT_MAX_ATTEMPTS = 5
# A worker heartbeat older than this means the worker is presumed dead:
# the poll interval defaults to 5s and every tick refreshes the row, so
# 60s is ~12 missed ticks — a detectable stall without false positives
# on a live-but-idle worker (#568).
WORKER_HEARTBEAT_STALE_AFTER_S = 60.0
# Bounded length for a heartbeat worker id (#672): padded/newline/100k
# variants must not each collect their own immortal-or-stale row.
_WORKER_ID_MAX_CHARS = 200
# A reserved spend attempt older than this at job resurrection (#1838)
# is settled at its reservation bound instead of blocking the
# resurrected job forever: every provider send is hard-timeout-bounded
# far below this, so an identity-less reservation this old cannot
# still be in flight — but it may have been billed, so the bound
# stays charged against the job's cap.
RESURRECTION_ORPHAN_MIN_AGE_S = 3600.0
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_REPO_PART_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
# Internal delivery-id namespaces. External webhook intake rejects these
# so a caller-controlled header cannot impersonate reconcile/command/
# takeover/redo deliveries (#2234).
RESERVED_DELIVERY_PREFIXES = ("reconcile:", "command:", "takeover:", "redo:")

# Work that ended for a reason a fresh review cannot change: a
# merged/closed PR or a changed head, an unknown pass mode or prompt
# version, a git host that rejected the whole review (400/401/403/404/
# 422), and the deterministic pre-send refusals (budget, unpriceable
# route, spend breach). Offering such a head again only repeats the
# refusal, so it stays explicit-retry-only (#2101). A route refusal
# that was *provably not sent* is reported with its own reason below and
# is handed on: that is the #2098 transient chain.
# Shared by the worker's takeover gate and the store's scheduled-redo
# eligibility gate: a fresh spawned redo must not bypass #2101 and
# re-bill/re-POST a deterministic refusal.
_NOT_HANDED_ON_REASONS = frozenset(
    {
        "PR head changed or no longer open",
        "PR head changed before review submission",
        "unknown pass mode",
        "unsupported prompt version",
        "unparseable model output",
        "GitHub rejected review POST",
        "budget exceeded",
        "spend breach",
        "unpriceable route",
        # #2222: _deliver's terminal ambiguous-marker guard. A takeover is
        # a fresh job with a fresh per-job marker, so handing this on
        # re-bills and posts the very duplicate the guard refuses to
        # repeat — the head stays explicit-retry-only.
        "review marker is ambiguous on GitHub",
        # #2223: _deliver's unresolved-POST-outcome guard. A takeover is a
        # fresh job whose _deliver starts from `ready`, so handing this on
        # re-bills and resubmits by the back door — the exact duplicate
        # risk the block reason says must not happen.
        "previous GitHub POST outcome unresolved; not resubmitting",
        # #2206: a withheld-diff block is permanent for the head — the
        # same takeover re-fetches the same files and re-blocks
        # identically, queueing unbounded takeover rows and reposting
        # pending/failure statuses on every tick.
        "diff too large to review",
        "spend attempt unsettled",
        # #1803: pagination-bound overflows are permanent per head —
        # a fresh review would hit the same bound.
        "diff exceeds supported size bound",
        "review history exceeds supported size bound",
        # #2249: persisted sibling reasons for the terminal blocked
        # rows below. Resuming a blocked row returns the stored reason,
        # which must classify the same as the live return value —
        # otherwise resuming an already-blocked head spawns a takeover
        # that re-bills work that already ended.
        "corrupt stored review result",
        "stored review result is not an object",
        "stored review result comments malformed",
        "stored review result rejected_comments malformed",
        # #1386: live _deliver block for a corrupt stored comments list;
        # the spelling differs from the #2249 resume sibling above but is
        # just as deterministic.
        "stored review comments are malformed",
        "required spend attestation unavailable",
        "live posting disabled on recovery",
        "stored blocked result has no reason",
        # #347: claim_next converts an exhausted `posting` result to a
        # blocked row; the POST outcome is unresolved, so retrying could
        # duplicate a review already on the git host.
        "attempts exhausted, POST outcome unresolved",
    }
)


def reason_ended(reason) -> bool:
    """True when a block reason means "a fresh review changes nothing".

    The token is everything before the first ``:`` (a detail-carrying
    variant of a known reason still classifies as itself), and the one
    reason that always carries detail in parentheses — a review POST the
    git host rejected, with its HTTP status — is recognised by prefix.
    """
    text = str(reason or "").strip()
    if text.startswith("GitHub rejected review POST"):
        return True
    return text.split(":", 1)[0].strip() in _NOT_HANDED_ON_REASONS


def stored_block_reason_ended(reason) -> bool:
    """True when a persisted blocked result's reason is explicit-retry-only.

    Mirrors the worker's #2249 resume rule: a blocked result with a NULL or
    blank reason resumes as ``"stored blocked result has no reason"``, which
    classifies as ended.
    """
    effective = reason
    if not (isinstance(effective, str) and effective.strip()):
        effective = "stored blocked result has no reason"
    return reason_ended(effective)


def _count_generation_deliveries(
    conn: sqlite3.Connection,
    repo: str,
    number: int,
    head_sha: str,
    pass_mode: str,
    prefixes: tuple[str, ...],
) -> int:
    """Count automatic spawned deliveries for one head/pass mode.

    Durable ``automatic_generation_attempts`` rows survive retention
    pruning; legacy ``webhook_deliveries`` rows not yet mirrored are
    counted too so upgrading cannot reset the per-head cap.
    """
    repo_key = repo.lower() if isinstance(repo, str) else repo
    head_key = head_sha.lower() if isinstance(head_sha, str) else head_sha
    durable_like = " OR ".join("a.delivery_id LIKE ?" for _ in prefixes)
    webhook_like = " OR ".join("d.delivery_id LIKE ?" for _ in prefixes)
    row = conn.execute(
        "SELECT "
        "(SELECT COUNT(*) FROM automatic_generation_attempts a "
        " WHERE LOWER(a.repo) = ? AND a.number = ? AND LOWER(a.head_sha) = ? "
        f" AND a.pass_mode = ? AND ({durable_like})) "
        "+ (SELECT COUNT(*) FROM webhook_deliveries d "
        " JOIN review_jobs j ON j.job_id = d.job_id "
        f" WHERE ({webhook_like}) AND LOWER(j.repo) = ? "
        " AND j.number = ? AND LOWER(j.head_sha) = ? AND j.pass_mode = ? "
        " AND NOT EXISTS (SELECT 1 FROM automatic_generation_attempts a "
        "     WHERE LOWER(a.delivery_id) = LOWER(d.delivery_id)))",
        (
            repo_key,
            number,
            head_key,
            pass_mode,
            *prefixes,
            *prefixes,
            repo_key,
            number,
            head_key,
            pass_mode,
        ),
    ).fetchone()
    return int(row[0]) if row is not None else 0


# #1793: known_repos() aggregation query, kept as a module constant so
# the covering-index regression test explains the REAL production query
# (not a hand-copied SQL string that could drift from it).
KNOWN_REPOS_SQL = (
    "SELECT repo, installation_id FROM ("
    "  SELECT repo, installation_id, MAX(CASE"
    "    WHEN typeof(updated_at) IN ('integer', 'real')"
    "    AND updated_at > -9e999 AND updated_at < 9e999"
    "    THEN updated_at END) AS seen"
    "  FROM review_jobs GROUP BY repo, installation_id"
    "  UNION ALL"
    "  SELECT repo, installation_id, MAX(CASE"
    "    WHEN typeof(created_at) IN ('integer', 'real')"
    "    AND created_at > -9e999 AND created_at < 9e999"
    "    THEN created_at END) AS seen"
    "  FROM pascal_commands GROUP BY repo, installation_id"
    ") GROUP BY repo, installation_id"
    " ORDER BY MAX(seen) DESC, repo, installation_id"
)


def _to_float(value) -> float:
    """float() that maps OverflowError/TypeError to ValueError (#608/#267).

    `float(10**400)` raises OverflowError, not ValueError — and
    `math.isfinite(10**400)` does too. Every timestamp/duration
    parameter in the store funnels through here so a huge int
    surfaces as the documented ValueError like prune_retention
    already did (#477). Bools and non-(int, float) types (strings,
    Decimal, containers) are refused with ValueError instead of being
    silently coerced to 1.0/0.0 or leaking raw TypeError (#267)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        # #1460: bool is an int subclass; accepting True as 1.0 made
        # born-expired leases (lease_until=1801) and epoch-1.0 rows.
        raise ValueError(f"value must be a finite number: {value!r}")
    try:
        return float(value)
    except OverflowError as exc:
        # #1489: bound the formatted value — repr(10**5000) itself raises
        # the 4300-digit ValueError, masking this documented message.
        raise ValueError(
            f"value must be finite: "
            f"{bounded_repr(value, limit=40, fallback='<unrepresentable value>')}"
        ) from exc


def _command_now(now, label: str = "now") -> float:
    """Validate a command/feedback timestamp (#258): finite real number.

    NaN binds as NULL in SQLite (double-claim), inf wedges leases, and
    bool/non-numeric inputs must surface as ValueError like every other
    store validator rather than being silently coerced or raising raw
    TypeError from the SQLite bind.
    """
    if now is None:
        return time.time()
    if isinstance(now, bool) or not isinstance(now, (int, float)):
        raise ValueError(f"{label} must be a finite epoch timestamp")
    current = _to_float(now)
    if not _is_finite(current):
        raise ValueError(f"{label} must be a finite epoch timestamp")
    return current


def _metrics_day(created_at) -> str:
    """UTC YYYY-MM-DD bucket for a stored created_at, or "unknown" (#1464).

    A TEXT/BLOB or non-finite stored created_at must not poison the
    whole review_metrics report at datetime.fromtimestamp.
    """
    if (
        isinstance(created_at, bool)
        or not isinstance(created_at, (int, float))
        or not _is_finite(created_at)
    ):
        return "unknown"
    try:
        return datetime.fromtimestamp(created_at, tz=timezone.utc).strftime("%Y-%m-%d")
    except (OverflowError, OSError, ValueError):
        return "unknown"


def _is_finite(value) -> bool:
    """math.isfinite that returns False instead of raising
    OverflowError on huge ints (#608) or TypeError on non-numeric
    stored values (#1871: TEXT/BLOB created_at rows). Bools are not
    timestamps (#1460)."""
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def _write_now(now) -> float:
    """Resolve and validate the clock for a fenced lifecycle mutation."""
    current = time.time() if now is None else _to_float(now)
    if not _is_finite(current):
        raise ValueError("now must be a finite timestamp")
    return current


def _lease_write_allowed(
    conn, job_id: str, lease_token: str | None, current: float
) -> bool:
    """Return True when a spend/post mutation is fenced onto a live owner.

    Terminal jobs (complete/blocked/failed) never allow spend or result
    mutations, even without a token. A queued job has no owner yet, so a
    legacy token-less direct-ledger caller is allowed; once the job is
    processing the caller must present the exact live lease token, checked
    inside the caller's BEGIN IMMEDIATE like finish/rearm_review_post (#260).
    """
    row = conn.execute(
        "SELECT state, lease_token, lease_until FROM review_jobs WHERE job_id = ?",
        (job_id,),
    ).fetchone()
    if row is None:
        # Missing rows keep each caller's established error surface.
        return True
    state, token, lease_until = row
    if state == "queued":
        return lease_token is None
    if state != "processing":
        return False
    if not isinstance(lease_token, str) or not lease_token:
        return False
    return (
        token == lease_token
        and isinstance(lease_until, (int, float))
        and not isinstance(lease_until, bool)
        and _is_finite(lease_until)
        and lease_until > current
    )


def _aged_transient_block(conn, job_id: str, now: float, updated_at) -> bool:
    """True when a blocked, result-less job failed transiently (#2031/#2101).

    The money side must be exactly the transient shape: no breach
    attempt, and no settled attempt that was not superseded at an
    earlier resurrection (a valid attestation is a completed send; an
    unattested one is a deterministic refusal, #1904 — both stay
    explicit-retry-only).
    On top of that, one signal that the block was transient, each
    aged past RESURRECTION_ORPHAN_MIN_AGE_S so it cannot still be in
    flight:

    - a reserved spend attempt older than the orphan bound (#1838's
      worker-died-between-reserve-and-journal shape, #2031); or
    - only provably-not-sent attempts, or none at all — a
      rate-limited chain releases every reservation before dispatch,
      so the money state looks empty rather than orphaned (#2101) —
      with the job's own last write older than the same bound.

    Deterministic pre-result refusals still do not age: the budget
    and unpriceable-route refusals block with attempts that are
    neither reserved nor not_sent, and a withheld diff saves a
    result row first, so only an explicit command resurrects them.
    Corrupt timestamps (TEXT/BLOB rows, #1871) count as aged: they
    cannot prove freshness, so a bounded retry beats wedging the head.
    """
    reserved: list = []
    transient = True
    for state, created_at, details_json in conn.execute(
        "SELECT state, created_at, details_json FROM spend_attempts WHERE job_id = ?",
        (job_id,),
    ):
        if state == "breach":
            return False
        if state == "settled":
            # Any settled attempt that was not superseded at an earlier
            # resurrection means the money side is not the transient
            # shape (a valid attestation is a completed send; an
            # unattested one is a deterministic refusal) — both stay
            # explicit-retry-only.
            details = _loads_spend_details(details_json)
            if details.get("resurrection_superseded") is not True:
                return False
        elif state == "reserved":
            reserved.append(created_at)
        elif state != "not_sent":
            transient = False
    if reserved and all(
        not _is_finite(created_at) or now - created_at >= RESURRECTION_ORPHAN_MIN_AGE_S
        for created_at in reserved
    ):
        return True
    if reserved or not transient:
        return False
    # No live reservation to age: judge the block itself, which is the
    # only proof left that a transient refusal, not a crash or a
    # deterministic refusal, left the job behind.
    return not _is_finite(updated_at) or (
        now - updated_at >= RESURRECTION_ORPHAN_MIN_AGE_S
    )


def _json_number(value):
    """A numeric column value that survives json.dumps (#1629, #1644).

    SQLite stores REAL infinity in an INTEGER column whenever the value
    cannot be converted (9e999, a 5000-digit TEXT number overflows the
    INTEGER affinity) and its CHECK still passes. json.dumps then emits
    literal ``Infinity``, which is invalid JSON: the dashboard's
    ``r.json()`` throws and the whole history load dies. Non-finite or
    non-numeric values read as None so the response stays valid JSON.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if _is_finite(value) else None


def _history_comment(comment: dict) -> dict:
    """Project a stored comment to the fields the dashboard uses (#1645).

    ``line`` must stay a JS-safe integer: a huge stored int serializes
    fine in Python but overflows JSON.parse to Infinity in the browser.
    Out-of-range / non-int values become None (rendered as '?').
    """
    line = comment.get("line")
    if (
        isinstance(line, bool)
        or not isinstance(line, int)
        or not 0 <= line <= 2**53 - 1
    ):
        line = None
    return {
        "path": comment.get("path"),
        "line": line,
        "body": comment.get("body"),
    }


def _coerce_text(value):
    """Decode BLOB text values losslessly for JSON serialization (#1643)."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", "replace")
    return value


def _loads_spend_details(raw) -> dict:
    """Tolerant parse of persisted spend_attempts.details_json (#1042).

    A corrupt or non-dict row (external corruption, legacy/hand-edited
    row, future writer bug) must not wedge the spend lifecycle with a
    raw JSONDecodeError/AttributeError/TypeError: it reads as "no
    identity recorded" ({}), which every consumer already handles
    fail-closed, and the next settle/record write self-heals the row
    with well-formed JSON."""
    try:
        # parse_float like the #1544 result_json reader: "1e999" is
        # valid JSON syntax but overflows to inf, and the settle/record
        # merge re-dump with allow_nan=False then raises on every
        # attempt — the row could never self-heal (#2400).
        parsed = json.loads(raw, parse_float=_finite_json_float)
        # #1375: json.loads still accepts literal Infinity/-Infinity/NaN
        # at any nesting depth; sanitize the whole tree so the worker's
        # attestation copy and the settle/record merge re-dump can never
        # crash on a nested non-finite float. Over-deep input degrades
        # to {} like any other corrupt row.
        return _sanitize_spend_value(parsed) if isinstance(parsed, dict) else {}
    except (TypeError, ValueError, RecursionError):
        # RecursionError (#1245): json.loads on deeply-nested JSON
        # raises it (a RuntimeError, not a ValueError) — same tolerant
        # {} here so one pathological row cannot wedge spend reads.
        return {}


def _sanitize_spend_value(value):
    """Depth-safe copy with non-finite floats replaced by None (#1375)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _sanitize_spend_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_spend_value(item) for item in value]
    return value


def _finite_json_float(text: str) -> float:
    """Parse a JSON float token, rejecting values that overflow to inf (#1544).

    ``1e999`` is valid JSON syntax but Python's float() overflows it to
    infinity; serializing that back emits bare ``Infinity``, which the
    dashboard's ``JSON.parse`` rejects. Raising ValueError makes the
    tolerant result_json reader treat the row as corrupt instead.
    """
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON float {text!r}")
    return value


def _reject_json_constant(token: str):
    """Reject Python's non-standard NaN/Infinity/-Infinity constants (#1392).

    json.loads accepts them by default; a legacy result_json carrying one
    would round-trip out of recent_jobs as bare Infinity/NaN, which strict
    JSON parsers (the dashboard's JSON.parse) reject. Raising ValueError
    routes the row through the tolerant reader's corrupt sentinel."""
    raise ValueError(f"non-standard JSON constant {token!r}")


def _loads_result_json(raw):
    """Tolerant parse of persisted review_results.result_json (#1246).

    Rows this process wrote are always well-formed (allow_nan=False
    dumps), but legacy/hand-seeded/migrated rows need not be: invalid
    syntax, deep nesting (RecursionError), >4300-digit ints
    (plain ValueError), and exponent-overflow floats like 1e999 (#1544)
    all read as None — a non-dict sentinel. The
    aggregate readers (review_metrics/finding_clusters/recent_jobs)
    already skip non-dict payloads; the comment readers return
    []/None; and get_review_result surfaces the sentinel into
    _resume's #1076 guard, which terminal-blocks the corrupt row
    instead of burning every attempt re-reading it. Never raises."""
    try:
        return json.loads(
            raw,
            parse_float=_finite_json_float,
            parse_constant=_reject_json_constant,
        )
    except (TypeError, ValueError, RecursionError):
        return None


def _current_head_job_row(
    conn: sqlite3.Connection,
    repo: str,
    number: int,
    head_sha: str,
    prompt_version: str,
    pass_mode: str,
):
    """Return the head's CURRENT incarnation row.

    The unique-key holder (received_at IS NULL) wins when present; after
    a takeover spawn the newest row is the spawned incarnation. Shared
    by enqueue_review and the reconcile replay check so a retired twin
    never shadows the live incarnation (#2225, #2194 spawns).
    """
    return conn.execute(
        "SELECT job_id, allow_draft, state, updated_at FROM review_jobs "
        "WHERE repo = ? AND number = ? "
        "AND head_sha = ? AND prompt_version = ? AND pass_mode = ? "
        "ORDER BY (received_at IS NULL) DESC, rowid DESC LIMIT 1",
        (repo, number, head_sha, prompt_version, pass_mode),
    ).fetchone()


def _parse_reconcile_head_key(delivery_id: str):
    """Extract (repo, number, head_sha, prompt_version) from a legacy
    reconcile delivery id, or None for the digest fallback/foreign ids.

    Used by the read-only reconcile pre-check when the delivery row's
    prior job row has been pruned and its head identity cannot be read
    from that row.
    """
    if not isinstance(delivery_id, str) or not delivery_id.startswith("reconcile:"):
        return None
    body = delivery_id[len("reconcile:") :]
    try:
        repo_number, head_sha, prompt_version = body.rsplit(":", 2)
        repo, number_part = repo_number.rsplit("#", 1)
    except ValueError:
        return None
    if (
        not _SHA_RE.fullmatch(head_sha)
        or not prompt_version
        or len(prompt_version) > 64
        # ASCII digits only (#2347): `str.isdigit()` accepts '²' (which
        # int() then rejects with a raw ValueError) and Unicode decimal
        # digits (which int() silently converts, resolving a DIFFERENT
        # PR number than the delivery row names).
        or not number_part.isascii()
        or not number_part.isdigit()
    ):
        return None
    number = int(number_part)
    if not 0 < number <= _SQLITE_INT64_MAX:
        # #2355: a 20-digit #N (stored via an attacker-supplied
        # X-GitHub-Delivery header carrying the reconcile: prefix) must
        # degrade to None like every other malformed shape — binding it
        # into a SQLite query raises a raw OverflowError.
        return None
    parts = repo.split("/")
    if (
        len(parts) < 2
        or any(p in (".", "..") for p in parts)
        or any(not _REPO_PART_RE.fullmatch(p) for p in parts)
    ):
        return None
    return repo, number, head_sha, prompt_version


def _reconcile_row_resurrectable(
    conn: sqlite3.Connection, job_id: str, state: str, updated_at, now: float
) -> bool:
    """True when a reconcile replay would resurrect this job row.

    Mirrors enqueue_review's resurrect predicate: no stored result and
    either dead-lettered (failed) or blocked in the aged transient money
    shape. A retired completed row is not resurrectable, but the head's
    current incarnation may still be (#2194 spawns).
    """
    if state not in ("failed", "blocked"):
        return False
    if (
        conn.execute(
            "SELECT 1 FROM review_results WHERE job_id = ?", (job_id,)
        ).fetchone()
        is not None
    ):
        return False
    return state == "failed" or _aged_transient_block(conn, job_id, now, updated_at)


def _posted_result_has_comments(conn, job_id: str) -> bool:
    """True when the job's stored result is posted AND carries findings.

    The spawn gate for an explicit same-head re-review (#2194): only a
    posted, finding-bearing result spawns a fresh incarnation. A clean
    posted head (empty comments, head-stable LGTM marker) dedupes — a
    spawned job would collide with that marker at its pre-review
    check and burn a paid review to be discarded at delivery (#1794).
    Corrupt/missing/non-dict payloads read as no findings (fail closed
    to the dedupe), reusing the tolerant result parser (#1246).
    """
    row = conn.execute(
        "SELECT state, result_json FROM review_results WHERE job_id = ?",
        (job_id,),
    ).fetchone()
    if row is None or row[0] != "posted":
        return False
    result = _loads_result_json(row[1])
    if not isinstance(result, dict):
        return False
    comments = result.get("comments")
    return isinstance(comments, list) and len(comments) > 0


def _blocked_as_unparseable(conn, job_id: str) -> bool:
    """True when the job blocked because the model answer was unusable.

    The one stored block a fresh send can change: a free route may answer
    with an advert instead of JSON. The worker saves a result for it, so
    the result-less resurrection never reaches this job.
    """
    row = conn.execute(
        "SELECT reason FROM review_results WHERE job_id = ? AND state = 'blocked'",
        (job_id,),
    ).fetchone()
    return row is not None and row[0] == UNPARSEABLE_OUTPUT_REASON


def _dumps_json(obj) -> str:
    """Canonical JSON for persisted rows (#856).

    The store contract is ValueError for malformed input, but a
    bare json.dumps leaks TypeError (mixed int/str keys on sort,
    Decimal/set/object values) and RecursionError (deep
    nesting). Map those onto the documented ValueError;
    circular references already raise ValueError natively.
    A >int-max-str-digits int (value or key) raises CPython's raw
    digit-limit ValueError instead (#1475); map that message
    onto the documented one too, chained so the cause survives
    in __cause__ for debugging.
    """
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, RecursionError) as exc:
        raise ValueError("value is not JSON serializable") from exc
    except ValueError as exc:
        if "int_max_str_digits" in str(exc) or "Exceeds the limit" in str(exc):
            raise ValueError("value is not JSON serializable") from exc
        raise


def _normalize_detail_keys(details: dict) -> dict:
    """Coerce detail keys to their stored (JSON str) form (#856),
    recursively.

    JSON turns int keys into strings on write, so a replay that
    merges raw int keys against the stored str-keyed row compares
    unequal and crashes sorting the mixed dict. Nested dict values
    had the same trap one level down: `{"meta": {7: "x"}}` sorted
    against the stored `{"meta": {"7": "x"}}` row raised TypeError
    at the first dumps. Normalizing the whole incoming structure
    makes first calls and replays see one key space. Circular
    structures are left to _dumps_json to reject as ValueError;
    the memo preserves identity so a self-reference stays a cycle
    instead of recursing forever."""
    memo: dict[int, object] = {}

    def json_key(key):
        # Restrict coercion to the key forms JSON itself accepts
        # (str/int/float/bool/None, #856 review): int -> "7",
        # float -> "1.5", bool -> "true"/"false", None -> "null",
        # matching what _dumps_json would store. Any other key
        # type is left untouched so _dumps_json rejects it as the
        # documented ValueError instead of silently stringifying
        # garbage shapes like (1, 2) -> "(1, 2)" or Decimal -> "1.5".
        if isinstance(key, str):
            return key
        if isinstance(key, bool):
            return "true" if key else "false"
        if key is None:
            return "null"
        if isinstance(key, int):
            try:
                return str(key)
            except ValueError as exc:
                # >int-max-str-digits key: same documented-message
                # mapping as _dumps_json (#1475), chained.
                if "int_max_str_digits" in str(exc) or "Exceeds the limit" in str(exc):
                    raise ValueError("value is not JSON serializable") from exc
                raise
        if isinstance(key, float):
            # allow_nan=False like _dumps_json: non-finite float
            # keys (NaN/Inf) raise the documented ValueError here
            # instead of being stored as "NaN"/"Infinity" forms
            # that a non-finite value or save_review_result key
            # would reject (#856 review).
            return json.dumps(key, allow_nan=False)
        return key

    def walk(value):
        if isinstance(value, dict):
            seen = memo.get(id(value))
            if seen is not None:
                return seen
            out: dict = {}
            memo[id(value)] = out
            for key, item in value.items():
                out[json_key(key)] = walk(item)
            return out
        if isinstance(value, list):
            seen_list = memo.get(id(value))
            if seen_list is not None:
                return seen_list
            out_list: list = []
            memo[id(value)] = out_list
            out_list.extend(walk(item) for item in value)
            return out_list
        if isinstance(value, tuple):
            # Tuples persist as JSON arrays and reload as lists, so
            # normalize to list: an identical record_attempt_response
            # replay carrying a tuple value then compares equal to
            # the stored row instead of raising
            # SpendSettlementConflict (#856 review).
            # Memoised like dict/list (#1249): a shared tuple (DAG)
            # must expand once, not 2**depth, and a list->tuple->list
            # cycle must survive to _dumps_json as a cycle.
            seen_tuple = memo.get(id(value))
            if seen_tuple is not None:
                return seen_tuple
            out_tuple: list = []
            memo[id(value)] = out_tuple
            out_tuple.extend(walk(item) for item in value)
            return out_tuple
        return value

    try:
        return walk(details)
    except RecursionError as exc:
        # Deep nesting blew the walk's stack before _dumps_json
        # could map it; surface the documented ValueError instead
        # of leaking the raw RecursionError (#856 review).
        raise ValueError("value is not JSON serializable") from exc


# SQLite INTEGER is signed 64-bit; larger ints raise OverflowError
# at bind time instead of the documented ValueError (#855).
_SQLITE_INT64_MAX = 2**63 - 1


# The shared-cap attempt rollup query (reserve_attempt and
# spend_cap_state). Hoisted to a module constant so the covering-index
# regression test (#739) runs EXPLAIN QUERY PLAN on the exact production
# SQL instead of a hand-written look-alike.
_CAP_JOINED_ATTEMPTS_SQL = (
    "SELECT a.state, a.reserved_usd, a.actual_usd "
    "FROM spend_attempts a JOIN review_spend_caps j "
    "ON j.job_id = a.job_id WHERE j.cap_id = ?"
)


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
-- #3191: durable log of worker-spawned automatic review incarnations
-- (takeover and scheduled-redo deliveries). webhook_deliveries dedupe
-- rows are pruned once their terminal job ages out, so both the #2254
-- per-head generation cap and the scheduled-redo cap must live in a
-- table retention never deletes (review_jobs is retained as audit too).
CREATE TABLE IF NOT EXISTS automatic_generation_attempts (
    delivery_id TEXT PRIMARY KEY,
    repo        TEXT NOT NULL,
    number      INTEGER NOT NULL CHECK (number > 0),
    head_sha    TEXT NOT NULL,
    pass_mode   TEXT NOT NULL,
    job_id      TEXT NOT NULL REFERENCES review_jobs(job_id),
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_automatic_generation_attempts_head
    ON automatic_generation_attempts(repo, number, head_sha, pass_mode);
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


@dataclass(frozen=True)
class EnqueueResult:
    job_id: str
    created: bool
    duplicate_delivery: bool
    # True when an existing dead-lettered/blocked job row was requeued
    # (#2031); callers that meter queued work (the reconcile sweep,
    # #2058) must count it like created.
    resurrected: bool = False


@dataclass(frozen=True)
class DeadLetter:
    """A job dead-lettered by a claim scan (attempts exhausted, #359).

    Carries only the identity the worker needs to post the terminal
    failure commit status for a job it never claimed.
    """

    job_id: str
    repo: str
    number: int
    head_sha: str
    installation_id: int
    pass_mode: str = "single"
    allow_draft: bool = False
    # #516: outcome for a job the scan completed with an already-final
    # result ("posted"/"dry_run"); "" for blocked/failed dead letters.
    result_state: str = ""


@dataclass(frozen=True)
class JobClaim:
    job_id: str
    repo: str
    number: int
    head_sha: str
    installation_id: int
    prompt_version: str
    attempt: int
    lease_owner: str
    lease_token: str
    lease_until: float
    pass_mode: str = "single"
    allow_draft: bool = False
    # The job's durably registered spend ceiling, attached by the
    # worker after set_review_budget/spend_state (#358); None until
    # then. The store never reads it — _review derives the split-mode
    # per-RPC cap from it instead of the worker's current env budget.
    budget_limit: Decimal | None = None


class WALHeaderInvalidError(sqlite3.DatabaseError):
    """The ledger's -wal sidecar has an invalid header/checksum (#1516).

    SQLite silently ignores such a WAL, so committed transactions that
    existed only in uncheckpointed WAL frames are discarded while
    PRAGMA integrity_check on the main file still says ok. Failing
    construction turns that silent data loss into a visible signal.
    """


_WAL_MAGIC_LE = 0x377F0682
_WAL_MAGIC_BE = 0x377F0683
_WAL_FORMAT_VERSION = 3007000
_WAL_HEADER_SIZE = 32


def _wal_header_checksum(data: bytes, *, big_endian: bool) -> tuple[int, int]:
    """SQLite's WAL header checksum over ``data`` (a multiple of 8 bytes).

    Returns (s1, s0) in the order SQLite stores them (checksum-1, -2).
    """
    order = ">" if big_endian else "<"
    words = struct.unpack(order + str(len(data) // 4) + "I", data)
    s0 = s1 = 0
    for i in range(0, len(words), 2):
        s1 = (s1 + words[i] + s0) & 0xFFFFFFFF
        s0 = (s0 + words[i + 1] + s1) & 0xFFFFFFFF
    return s1, s0


def _validate_wal_header(path: Path) -> None:
    """Raise if a non-empty -wal sidecar has an invalid header (#1516).

    Only header validation is attempted: a WAL whose header magic was
    zeroed or garbled is discarded wholesale by SQLite, and that is the
    silent-loss mode this check surfaces. Absent, empty, or valid-header
    WALs pass.
    """
    wal = path.with_name(path.name + "-wal")
    try:
        size = wal.stat().st_size
    except OSError:
        return
    if size == 0:
        return
    try:
        with wal.open("rb") as f:
            header = f.read(_WAL_HEADER_SIZE)
    except OSError as exc:
        raise WALHeaderInvalidError(
            f"delivery store WAL header unreadable: {exc}"
        ) from exc
    problem = None
    if len(header) < _WAL_HEADER_SIZE:
        problem = "truncated header"
    else:
        magic, version, page_size = struct.unpack(">III", header[:12])
        c1, c2 = struct.unpack(">II", header[24:32])
        if magic not in (_WAL_MAGIC_LE, _WAL_MAGIC_BE):
            problem = f"bad magic 0x{magic:08x}"
        elif version != _WAL_FORMAT_VERSION:
            problem = f"unexpected format version {version}"
        elif page_size < 512 or page_size > 65536 or (page_size & (page_size - 1)):
            problem = f"invalid page size {page_size}"
        elif _wal_header_checksum(header[:24], big_endian=magic == _WAL_MAGIC_BE) != (
            c1,
            c2,
        ):
            problem = "header checksum mismatch"
    if problem is not None:
        raise WALHeaderInvalidError(
            f"delivery store WAL header is invalid ({problem}); SQLite would "
            "discard this WAL, silently losing any committed transactions "
            f"that were only in it ({wal})"
        )


class DeliveryConflict(ValueError):
    """A GitHub delivery id was reused for a different signed payload."""


class SpendError(ValueError):
    """A review spend reservation or settlement cannot proceed safely."""


class BudgetExceeded(SpendError):
    """The requested reservation or reported actual cost exceeds the cap."""


class UnresolvedSpendAttempt(SpendError):
    """A prior possibly-billed attempt must be reconciled before retrying."""


class SpendSettlementConflict(SpendError):
    """An attempt was replayed with different settlement data."""


# Same magnitude bound the worker applies to env budgets (#977):
# Decimal('1e999') is finite, so finiteness alone would let a corrupt
# stored limit reclaim as an effectively infinite budget (#1740), and
# a write-side acceptance of >=1e308 would permanently poison the row
# the read guard then refuses (#1764).
_MAX_SANE_STORED_USD = Decimal("1e308")


def _money(value, *, allow_zero: bool = False) -> Decimal:
    if isinstance(value, bool):
        raise ValueError("USD amounts must be finite decimal values")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("USD amounts must be finite decimal values") from exc
    if (
        not amount.is_finite()
        or amount < 0
        or amount >= _MAX_SANE_STORED_USD
        or (amount == 0 and not allow_zero)
    ):
        raise ValueError("USD amount must be finite and positive")
    return amount


def _money_text(value: Decimal) -> str:
    return format(value, "f")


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


def _validate_request_fingerprint(value: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ValueError("request_fingerprint must be a SHA-256 hex digest")
    return value


def _is_in_memory_sqlite_path(path: str) -> bool:
    """Whether ``path`` names an in-memory SQLite DB (#193/#1958).

    Covers plain ``:memory:`` and SQLite URI spellings that resolve to
    memory — ``file::memory:``, percent-encoded ``file:%3Amemory:``, or
    a ``file:`` URI whose effective query ``mode`` is ``memory``.
    """

    # SQLite parses URI components as C strings, so a percent-decoded
    # NUL truncates them (#2041): mirror that before matching spellings
    # such as mode=memory%00 or file:%3Amemory%3a%00zz.
    def decode(value: str) -> str:
        return unquote(value).split("\x00", 1)[0]

    if path.split("\x00", 1)[0] == ":memory:":
        return True
    if not path.startswith("file:"):
        return False
    uri = path[5:].split("#", 1)[0]
    raw_path, sep, query = uri.partition("?")
    if decode(raw_path) == ":memory:":
        return True
    if not sep:
        return False
    mode = None
    for pair in query.split("&"):
        key, eq, value = pair.partition("=")
        if not eq or decode(key) != "mode":
            continue
        mode = decode(value)
    return mode == "memory"


def _supersede_nonposted_marker(
    conn: sqlite3.Connection, marker: str, new_job_id: str
) -> None:
    """Free a marker held by a never-posted result so a fresh job can save (#2210).

    A blocked/dry_run result was never posted, but the head-stable LGTM
    marker it carried made every later clean save for the same head raise
    SpendSettlementConflict and re-bill forever. Rename the non-posted
    owner's marker deterministically and leave its row intact.

    A ``ready`` result normally still conflicts: it is the pre-post state
    a worker may be about to hand to the git host (ready -> posting), so
    there may be an in-flight or remote review to reconcile against. Once
    its owning job is terminal (for example the worker finished without
    posting a rejected-only review), that pre-post window is gone and the
    stale marker can safely be superseded too; a duplicate marker owned
    by a live ready row or a posted row still conflicts.
    """
    row = conn.execute(
        "SELECT job_id, state FROM review_results WHERE marker = ?", (marker,)
    ).fetchone()
    if (
        row is None
        or row[0] == new_job_id
        or row[1]
        not in {
            "blocked",
            "dry_run",
            "ready",
        }
    ):
        return
    if row[1] == "ready":
        owner = conn.execute(
            "SELECT state FROM review_jobs WHERE job_id = ?", (row[0],)
        ).fetchone()
        if owner is None or owner[0] not in {"complete", "blocked", "failed"}:
            return
    old_job_id, _state = row
    original = _marker_text(marker)
    taken = {
        _marker_text(r[0]) for r in conn.execute("SELECT marker FROM review_results")
    }
    suffix = f"#superseded-by:{new_job_id}"
    counter = 0
    while True:
        tail = suffix if counter == 0 else f"#{counter}{suffix}"
        # Truncate the prefix so the unique tail (including the counter)
        # always survives the 256-char marker cap; the candidate can
        # never equal the original marker because the tail is appended.
        base = original[: max(0, 256 - len(tail))]
        candidate = base + tail
        if candidate not in taken and candidate != original:
            break
        counter += 1
    conn.execute(
        "UPDATE review_results SET marker = ?, updated_at = ? WHERE job_id = ?",
        (candidate, time.time(), old_job_id),
    )


class DeliveryStore:
    """Durable queue with delivery and PR-head idempotency boundaries."""

    def __init__(
        self, path: str | Path = "data/delivery.sqlite3", *, read_only: bool = False
    ):
        # #1514: corrupt/unopenable ledgers raise a named ValueError at
        # construction rather than leaking raw sqlite3 errors into the
        # worker/server startup traceback; both mains map it to a clean
        # SystemExit mirroring their config handling.
        try:
            self._initialize(path, read_only=read_only)
        except (StoreCorruptionError, WALHeaderInvalidError):
            raise  # already named and explained (#1515, #1516)
        except sqlite3.Error as exc:
            raise StoreOpenError(
                f"cannot open delivery store {Path(path).expanduser()}: {exc}"
            ) from exc

    def _initialize(
        self, path: str | Path = "data/delivery.sqlite3", *, read_only: bool = False
    ):
        # #552: a blank path must be rejected before Path() normalizes it
        # ("" -> "." which dies as a raw sqlite OperationalError, "   "
        # silently creates a space-named ledger in the cwd).
        if not str(path).strip():
            raise ValueError("delivery DB path must be non-empty")
        # expanduser (#583): a ~/ ledger path must not become a literal
        # ./~/ directory in the cwd (different cwds = different ledgers).
        self.path = Path(path).expanduser()
        if self.path.exists() and self.path.is_dir():
            raise ValueError(f"delivery DB path is a directory: {self.path}")
        if _is_in_memory_sqlite_path(str(self.path)):
            # A fresh connection per method cannot share a private
            # in-memory DB, and WAL is unavailable without a file;
            # reject explicitly instead of failing mid-init (#193).
            raise ValueError(
                "DeliveryStore does not support in-memory (:memory:) databases"
            )
        if not isinstance(read_only, bool):
            raise ValueError("read_only must be a bool")
        self.read_only = read_only
        if read_only:
            # No WAL header check here: a read-only open never discards the WAL,
            # and it may run while a writer is restarting that file.
            if not self.path.is_file():
                raise FileNotFoundError(f"read-only store does not exist: {self.path}")
            # #1514: probe readability now instead of deferring the raw
            # DatabaseError to the first query on a corrupt file.
            with closing(self._connect()) as conn:
                conn.execute("PRAGMA schema_version").fetchone()
            return
        # #1516: an invalid -wal header is silently discarded by SQLite —
        # surface it before opening (which may reset the sidecar) and
        # before creating the ledger directory (a rejected open must not
        # leave filesystem side effects).
        _validate_wal_header(self.path)
        # #484: the ledger holds private diff quotes and journalled
        # model responses; create its directory private and keep the
        # database (and WAL/SHM side files) 0600 like the response cache.
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Migration: legacy narrower CHECK constraints (#1637).
        # CREATE TABLE IF NOT EXISTS no-ops on legacy DBs, so an old
        # review_results CHECK lacking 'posting'/'blocked' wedged
        # begin_review_post (and claim_next's dead-letter UPDATE) with
        # raw IntegrityError, and an old spend_attempts CHECK lacking
        # 'breach' turned an overrun settle into raw IntegrityError and
        # left the attempt reserved forever. Rebuild each table when its
        # stored DDL lacks the widened token, intersecting columns so an
        # extra old column never wedges the copy (#973 pattern).
        # #2201: this must run BEFORE the startup repairs below
        # (_rescue_indexed_columns writes 'breach', marker dedupe writes
        # 'blocked'); otherwise a legacy narrow CHECK raises raw
        # IntegrityError in the first transaction and every boot fails.
        with closing(self._connect()) as conn:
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

        with closing(self._connect()) as conn:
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
        with closing(self._connect()) as conn:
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
        with closing(self._connect()) as conn:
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
        with closing(self._connect()) as conn:
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_review_jobs_head_lookup "
                "ON review_jobs(repo, number, head_sha, prompt_version, pass_mode)"
            )
            # #3191 review: pre-upgrade takeover rows live only in
            # webhook_deliveries, which retention prunes. Backfill them
            # into the durable generation log on every init (idempotent)
            # so upgrading cannot reset the shared per-head cap once
            # those legacy delivery rows age out.
            conn.execute(
                "INSERT OR IGNORE INTO automatic_generation_attempts "
                "(delivery_id, repo, number, head_sha, pass_mode, job_id, "
                "created_at) "
                "SELECT d.delivery_id, LOWER(j.repo), j.number, "
                "LOWER(j.head_sha), j.pass_mode, d.job_id, d.received_at "
                "FROM webhook_deliveries d "
                "JOIN review_jobs j ON j.job_id = d.job_id "
                "WHERE (d.delivery_id LIKE 'takeover:%' "
                "OR d.delivery_id LIKE 'redo:%') "
                "AND NOT EXISTS (SELECT 1 FROM automatic_generation_attempts a "
                "WHERE LOWER(a.delivery_id) = LOWER(d.delivery_id))"
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            uri = f"{self.path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=10.0)
            conn.execute("PRAGMA query_only=ON")
        else:
            conn = sqlite3.connect(self.path, timeout=10.0)
            # #484: SQLite creates the db/WAL/SHM with umask defaults;
            # restrict them on every writable connect so secrets stay
            # private (and pre-existing ledgers are tightened too).
            for candidate in (
                self.path,
                Path(f"{self.path}-wal"),
                Path(f"{self.path}-shm"),
            ):
                try:
                    os.chmod(candidate, 0o600)
                except OSError:
                    pass  # absent, or a filesystem or owner that forbids it
        # #2136: decode-replace invalid UTF-8 TEXT on every connection.
        # The default strict text_factory raised OperationalError during
        # fetch on one corrupt cell, killing the worker's claim/reconcile
        # path; only recent_jobs had a local override (#1643).
        conn.text_factory = lambda raw: raw.decode("utf-8", "replace")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=10000")
        if not self.read_only:
            # #1324: WAL's default synchronous=NORMAL is crash-safe but
            # not power-loss durable — the last committed reservation/
            # settlement/dedupe rows could vanish on a host power cut,
            # reopening the double-bill / duplicate-POST windows the
            # ledger exists to close. FULL fsyncs the WAL per commit on
            # this queue-driven, far-from-fsync-bound workload.
            conn.execute("PRAGMA synchronous=FULL")
        return conn

    def _ensure_writable(self):
        if self.read_only:
            raise ValueError("store is read-only")

    @staticmethod
    def _validate(
        delivery_id: str,
        payload_sha256: str,
        repo: str,
        number: int,
        head_sha: str,
        installation_id: int,
        prompt_version: str,
    ) -> tuple[str, str]:
        if (
            not isinstance(delivery_id, str)
            or not delivery_id
            or len(delivery_id) > 128
        ):
            raise ValueError("invalid GitHub delivery id")
        if not isinstance(payload_sha256, str) or not _DIGEST_RE.fullmatch(
            payload_sha256
        ):
            raise ValueError("payload_sha256 must be a lowercase SHA-256 hex digest")
        parts = repo.split("/") if isinstance(repo, str) else []
        if (
            len(parts) < 2
            or any(p in (".", "..") for p in parts)
            or any(not _REPO_PART_RE.fullmatch(p) for p in parts)
        ):
            raise ValueError("repo must be an owner/name pair or GitLab subgroup path")
        if (
            isinstance(number, bool)
            or not isinstance(number, int)
            or not 0 < number <= _SQLITE_INT64_MAX
        ):
            raise ValueError("PR number must be a positive integer")
        if not isinstance(head_sha, str) or not _SHA_RE.fullmatch(head_sha):
            raise ValueError("head_sha must be a 40- or 64-character hex SHA")
        if (
            isinstance(installation_id, bool)
            or not isinstance(installation_id, int)
            or not 0 < installation_id <= _SQLITE_INT64_MAX
        ):
            raise ValueError("installation_id must be a positive integer")
        if (
            not isinstance(prompt_version, str)
            or not prompt_version.strip()
            or len(prompt_version) > 64
        ):
            raise ValueError("invalid prompt version")
        # #736: hex SHAs and repo names are case-insensitive, but the
        # unique key and lookups are bytewise — normalize fresh writes
        # so the same head cannot create a twin job.
        return repo.lower(), head_sha.lower()

    def enqueue_review(
        self,
        *,
        delivery_id: str,
        payload_sha256: str,
        repo: str,
        number: int,
        head_sha: str,
        installation_id: int,
        prompt_version: str,
        pass_mode: str = "single",
        allow_draft: bool = False,
        received_at: float | None = None,
        explicit_retry: bool = False,
        spawn: bool = False,
        requeue_blocked: bool = False,
        supersedes_job_id: str | None = None,
    ) -> EnqueueResult:
        """Persist a webhook delivery and one job per PR head/prompt version.

        ``explicit_retry`` (an explicit ``@pascal review`` command, never
        a webhook or the reconcile sweep) additionally resurrects a
        ``blocked`` job that has no stored result — see the dedupe
        branch (#189) — and, for a ``complete`` job whose posted result
        carries findings, spawns a fresh incarnation for the head
        instead of deduping onto the finished row (#2194).

        ``spawn`` (the worker re-queueing a head whose only leftover is a
        provably-not-sent reservation, #2098/#2101 review) starts a new
        job for the head instead of resurrecting the blocked row. The
        money has to stay on the old incarnation: a fresh incarnation
        supersedes every not-``attestation_valid`` settlement
        (#1904/#1953), which would let a redelivered webhook resurrect
        the old reservation as an orphan at its full reserved bound.
        """
        self._ensure_writable()
        if not isinstance(pass_mode, str) or pass_mode not in KNOWN_PASS_MODES:
            raise ValueError(
                f"unknown pass_mode {bounded_repr(pass_mode)}: expected one of "
                f"{sorted(KNOWN_PASS_MODES)}"
            )
        if not isinstance(allow_draft, bool):
            raise ValueError("allow_draft must be a bool")
        if not isinstance(explicit_retry, bool):
            raise ValueError("explicit_retry must be a bool")
        if not isinstance(spawn, bool):
            raise ValueError("spawn must be a bool")
        if not isinstance(requeue_blocked, bool):
            raise ValueError("requeue_blocked must be a bool")
        if spawn and explicit_retry:
            raise ValueError("spawn and explicit_retry are mutually exclusive")
        if supersedes_job_id is not None and not isinstance(supersedes_job_id, str):
            raise ValueError("supersedes_job_id must be a string or None")
        repo, head_sha = self._validate(
            delivery_id,
            payload_sha256,
            repo,
            number,
            head_sha,
            installation_id,
            prompt_version,
        )
        # #270: canonicalize the identity spelling so variant uppercase
        # SHAs or padded prompt versions cannot create duplicate jobs
        # for the same head.
        head_sha = head_sha.lower()
        prompt_version = prompt_version.strip()
        # A delivery's received_at is when the event first reached the
        # queue, and the run clock of its job: ages, metrics and the
        # takeover ramp all read the job's created_at (#2101). A
        # takeover carries a stamp instead — the instant to ramp from —
        # so only a delivery moves the clock.
        if received_at is not None and not _is_finite(received_at):
            raise ValueError("received_at must be finite")
        now = time.time()
        ramp_origin = _to_float(received_at) if received_at is not None else None
        row_clock = now
        if received_at is not None and not spawn:
            row_clock = ramp_origin
        conn = self._connect()
        try:
            _begin_write(conn)
            # #2101: the sweep, and a redelivery carrying the SAME head,
            # may resurrect a job whose block was transient; a
            # redelivery of a different head always supersedes the old
            # row on its own and never reaches this gate. Computed
            # before the dedupe block so both gates read one flag.
            same_head_delivery = not delivery_id.startswith(
                ("reconcile:", "command:", "redo:")
            )
            prior = conn.execute(
                "SELECT payload_sha256, job_id FROM webhook_deliveries "
                "WHERE delivery_id = ?",
                (delivery_id,),
            ).fetchone()
            prior_hit = False
            if prior:
                if prior[0] != payload_sha256:
                    raise DeliveryConflict(
                        "delivery id reused with a different payload"
                    )
                # #2031: a reconcile replay is the sweep re-observing
                # the same head under a deterministic delivery_id,
                # not a redelivery storm. When the prior job is
                # resurrectable (dead-lettered, or blocked-no-result
                # in the aged-unsettled money shape), fall through
                # to the resurrection evaluation below instead of
                # deduping onto the dead row forever. Webhook and
                # command replays keep the exact-replay early return.
                # #2194: an explicit re-review retires the posted row
                # and spawns a fresh incarnation for the same head, but
                # the deterministic reconcile delivery row still points
                # at the retired completion. Evaluate the head's CURRENT
                # incarnation so the sweep can resurrect a later blocked
                # or dead-lettered spawn instead of deduping onto history.
                prior_row = conn.execute(
                    "SELECT job_id, state, updated_at FROM review_jobs "
                    "WHERE job_id = ?",
                    (prior[1],),
                ).fetchone()
                current_row = _current_head_job_row(
                    conn, repo, number, head_sha, prompt_version, pass_mode
                )
                prior_resurrectable = prior_row is not None and (
                    _reconcile_row_resurrectable(
                        conn, prior_row[0], prior_row[1], prior_row[2], now
                    )
                )
                current_resurrectable = current_row is not None and (
                    _reconcile_row_resurrectable(
                        conn, current_row[0], current_row[2], current_row[3], now
                    )
                )
                if delivery_id.startswith("reconcile:") and (
                    prior_resurrectable or current_resurrectable
                ):
                    prior_hit = True
                else:
                    conn.commit()
                    return EnqueueResult(
                        prior[1], created=False, duplicate_delivery=True
                    )

            if spawn and delivery_id.startswith(("takeover:", "redo:")):
                # #3191 review: scheduled-redo and takeover callers check
                # the shared #2254 cap in separate connections before
                # landing here. Serialize the automatic-generation
                # reservation under this write lock so two racing paths
                # cannot both queue claimable fresh-budget jobs for one
                # head, nor exceed the cap; also refuse to re-arm a head
                # whose review already posted while the caller deliberated.
                active_rows = conn.execute(
                    "SELECT j.job_id, j.state FROM review_jobs j "
                    "WHERE LOWER(j.repo) = ? AND j.number = ? "
                    "AND LOWER(j.head_sha) = ? "
                    "AND j.state IN ('queued', 'processing') "
                    "ORDER BY j.rowid DESC",
                    (repo, number, head_sha),
                ).fetchall()
                for active_row in active_rows:
                    active_id = _coerce_text(active_row[0])
                    active_state = _coerce_text(active_row[1])
                    # A worker retiring its own processing incarnation
                    # may hand the head to its successor (unparseable-
                    # output retry, attempt hold, leash). Any other
                    # active job — a queued twin from a racing sweep or
                    # webhook/command, or a live non-predecessor job —
                    # still owns the head and must not be doubled.
                    if active_id == supersedes_job_id and active_state == "processing":
                        continue
                    conn.commit()
                    return EnqueueResult(
                        active_id,
                        created=False,
                        duplicate_delivery=False,
                    )
                latest = conn.execute(
                    "SELECT j.job_id, r.state FROM review_jobs j "
                    "LEFT JOIN review_results r ON r.job_id = j.job_id "
                    "WHERE LOWER(j.repo) = ? AND j.number = ? "
                    "AND LOWER(j.head_sha) = ? "
                    "ORDER BY j.rowid DESC LIMIT 1",
                    (repo, number, head_sha),
                ).fetchone()
                if latest is not None and latest[1] == "posted":
                    conn.commit()
                    return EnqueueResult(
                        _coerce_text(latest[0]),
                        created=False,
                        duplicate_delivery=False,
                    )
                generations = _count_generation_deliveries(
                    conn,
                    repo,
                    number,
                    head_sha,
                    pass_mode,
                    ("takeover:%", "redo:%"),
                )
                if generations >= MAX_AUTOMATIC_GENERATIONS:
                    latest = conn.execute(
                        "SELECT job_id FROM review_jobs "
                        "WHERE LOWER(repo) = ? AND number = ? "
                        "AND LOWER(head_sha) = ? ORDER BY rowid DESC LIMIT 1",
                        (repo, number, head_sha),
                    ).fetchone()
                    conn.commit()
                    return EnqueueResult(
                        _coerce_text(latest[0]) if latest is not None else "",
                        created=False,
                        duplicate_delivery=False,
                    )

            if spawn:
                # #2101: the new row must not collide with the one it
                # replaces, so that row leaves the head's unique key —
                # its inbox state, lease and spend ledger stay untouched
                # (a live incarnation keeps running; a retired one keeps
                # the state and money an operator has to see).
                conn.execute(
                    "UPDATE review_jobs SET received_at = ? "
                    "WHERE repo = ? AND number = ? AND head_sha = ? "
                    "AND prompt_version = ? AND pass_mode = ? "
                    "AND received_at IS NULL",
                    (now, repo, number, head_sha, prompt_version, pass_mode),
                )
            # A spawn is a fresh job even when the same head is already
            # queued (a replay deduped above; a racing delivery just
            # makes a twin the current-head filter resolves).
            # #2225: the lookup must take the head's CURRENT row, not an
            # arbitrary retired twin a takeover/explicit spawn left
            # behind — plain fetchone() resurrects/dedupes onto the
            # superseded row while its replacement also runs, billing
            # one head twice. Current = the unique-key holder
            # (received_at IS NULL) when one exists; after a takeover
            # spawn there is none (the spawn branch stamps the old row
            # and the takeover row carries its ramp origin), so fall
            # back to the LATEST row for the head — the spawned
            # incarnation — instead of inserting a third. (The #2194
            # spawn arm below depends on this for second-generation
            # spawns.) "Latest" is rowid DESC, not created_at DESC:
            # rowid is insertion order under any clock, while
            # created_at can tie (same-tick spawn) or step backwards
            # (clock adjustment, #493) and resurrect the retired twin
            # ahead of its replacement. Retired stamps and ramp
            # origins are both ordinary timestamps, so no predicate
            # on received_at alone can tell them apart.
            row = (
                None
                if spawn
                else _current_head_job_row(
                    conn, repo, number, head_sha, prompt_version, pass_mode
                )
            )
            created = row is None
            resurrect = False
            if created:
                job_id = uuid.uuid4().hex
                conn.execute(
                    "INSERT INTO review_jobs "
                    "(job_id, repo, number, head_sha, installation_id, prompt_version, pass_mode, "
                    "allow_draft, state, created_at, updated_at, received_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        job_id,
                        repo,
                        number,
                        head_sha,
                        installation_id,
                        prompt_version,
                        pass_mode,
                        1 if allow_draft else 0,
                        "queued",
                        row_clock,
                        row_clock,
                        ramp_origin if spawn else None,
                    ),
                )
            else:
                job_id = row[0]
                conn.execute(
                    "UPDATE review_jobs SET installation_id = ?, updated_at = ? "
                    "WHERE job_id = ?",
                    (installation_id, now, job_id),
                )
                if allow_draft:
                    # #1747 (Pascal review): an explicit @pascal review
                    # on a draft whose head already has a queued
                    # webhook job must upgrade that job's tag, else
                    # _current_pr drops it as stale. A draft-blocked
                    # job (blocked before any result) is requeued by
                    # the resurrection below; terminal/posted jobs
                    # stay untouched.
                    conn.execute(
                        "UPDATE review_jobs SET allow_draft = 1, updated_at = ? "
                        "WHERE job_id = ?",
                        (now, job_id),
                    )
                # #189: a dead-lettered job (failed, attempts exhausted,
                # no stored result) resurrects on any NEW delivery_id
                # — this branch is unreachable for exact replays, which
                # return above — reset to queued with a fresh attempt
                # budget instead of leaving the head permanently
                # unreviewable (live #1778: pre-#1796 adapter errors
                # dead-lettered the head, after which reconcile and
                # @pascal review deduped onto the failed row forever).
                # A blocked job with no result resurrects on an explicit
                # command (explicit_retry / the #1747 allow_draft
                # opt-in) — deterministic refusals (withheld diff,
                # unpriceable route) must not be looped by redeliveries
                # or the sweep. The TRANSIENT shapes resurrect once they
                # age, on the same deliveries (#2031/#2101).
                # Jobs with a stored result stay untouched: results
                # are immutable and _resume would only re-block them
                # (#1798). The attempt_count reset also covers the
                # #1747 draft requeue, which used to re-dead-letter
                # at once with the count still at the cap (#1798).
                has_result = (
                    conn.execute(
                        "SELECT 1 FROM review_results WHERE job_id = ?",
                        (job_id,),
                    ).fetchone()
                    is not None
                )
                # #2194: an explicit @pascal review on an already-reviewed
                # head must not silently dedupe onto the completed job —
                # the commenter asked for a fresh evaluation. When the
                # posted result carries findings, retire the finished row
                # out of the head's unique key (the spawn stamp below, so
                # its result/spend ledger stay immutable for audit) and
                # insert a fresh queued incarnation with its own budget.
                # A clean posted head (no comments) stays deduped: its
                # head-stable LGTM marker would make the spawned job's
                # pre-review check collide with the prior job's marker
                # and burn a paid review only to discard it at delivery
                # (#1794) — and there are no findings to re-evaluate.
                # Webhook/sweep deliveries never take this arm
                # (explicit_retry is command-only), so redeliveries
                # cannot loop paid reviews.
                if explicit_retry and (
                    (row[2] == "complete" and _posted_result_has_comments(conn, job_id))
                    or (row[2] == "blocked" and _blocked_as_unparseable(conn, job_id))
                ):
                    conn.execute(
                        "UPDATE review_jobs SET received_at = ? WHERE job_id = ?",
                        (now, job_id),
                    )
                    job_id = uuid.uuid4().hex
                    conn.execute(
                        "INSERT INTO review_jobs "
                        "(job_id, repo, number, head_sha, installation_id, prompt_version, pass_mode, "
                        "allow_draft, state, created_at, updated_at, received_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            job_id,
                            repo,
                            number,
                            head_sha,
                            installation_id,
                            prompt_version,
                            pass_mode,
                            1 if allow_draft else 0,
                            "queued",
                            row_clock,
                            row_clock,
                            None,
                        ),
                    )
                    created = True
                resurrect = (
                    not created
                    and not has_result
                    and (
                        row[2] == "failed"
                        or (
                            row[2] == "blocked"
                            and (
                                explicit_retry
                                or allow_draft
                                # #1304: a blocked result-less job (the PR
                                # was draft/closed when the worker reached
                                # it) is not permanently unreviewable — a
                                # new same-head webhook delivery for a
                                # lifecycle action (ready_for_review /
                                # reopened / opened) requeues it so the same
                                # head is reviewed without a new push.
                                # Reconcile sweeps and plain redeliveries
                                # keep the aged-transient gate.
                                or (requeue_blocked and same_head_delivery)
                                # #2031/#2101: a transient failure blocks the
                                # job with no result and no deterministic
                                # answer (one 502 after the send, a chain of
                                # rate-limited sends that released every
                                # reservation, a no-route send). The sweep
                                # and a redelivery of the SAME head may
                                # resurrect that aged shape so the head does
                                # not stay unreviewable until the next push
                                # or a manual command; deterministic
                                # refusals still need an explicit command.
                                or (
                                    (
                                        delivery_id.startswith("reconcile:")
                                        or same_head_delivery
                                    )
                                    and _aged_transient_block(conn, job_id, now, row[3])
                                )
                            )
                        )
                    )
                )
                if resurrect:
                    conn.execute(
                        "UPDATE review_jobs SET state = 'queued', "
                        "attempt_count = 0, lease_owner = NULL, "
                        "lease_token = NULL, lease_until = NULL, "
                        "updated_at = ? WHERE job_id = ?",
                        (now, job_id),
                    )
                    # #1838: an orphaned reserved attempt (worker died
                    # between the reservation and the response journal)
                    # would re-block the resurrected job at its first
                    # send — reserve_attempt refuses while a reserved
                    # row stands and cached_response refuses on one
                    # too. One far older than any provider send can
                    # take, with no journalled response identity for
                    # crash recovery to settle, is settled here at its
                    # reservation bound: the money stays charged, the
                    # request fingerprint is superseded (kept for
                    # audit) so the fresh incarnation re-sends under a
                    # new attempt, and resurrection_superseded lets
                    # cached_response skip this accounted-but-unusable
                    # row. Fresh reservations and journalled ones
                    # (recoverable via _recover_budgeted_response)
                    # stay untouched.
                    orphans = conn.execute(
                        "SELECT attempt_id, reserved_usd, details_json, "
                        "created_at FROM spend_attempts "
                        "WHERE job_id = ? AND state = 'reserved'",
                        (job_id,),
                    ).fetchall()
                    for attempt_id, reserved_usd, details_json, created_at in orphans:
                        # #1871: a corrupt created_at (TEXT/BLOB) cannot
                        # prove the reservation is fresh, so treat it as
                        # aged and settle at the bound rather than raising
                        # TypeError out of enqueue_review and wedging the
                        # head unresurrectable.
                        # #2134: an explicit operator retry (an
                        # `@pascal review` command or the #1747 draft
                        # opt-in) settles a fresh identity-less orphan
                        # too. The age bound only proves no send is in
                        # flight; a blocked/failed row has no live
                        # lease, and settling at the reservation bound
                        # accounts the money conservatively either way.
                        # Without this the explicit retrigger the
                        # operator just asked for re-blocks at its
                        # first send on the prior incarnation's
                        # reservation (`cached_response` fails closed)
                        # until the orphan ages an hour — a silent
                        # no-op against the #189 explicit-retry
                        # contract. Non-explicit resurrections
                        # (webhook redelivery, the sweep) keep the
                        # age bound: they must not loop a fresh
                        # refusal into repeat billed sends.
                        if (
                            not (explicit_retry or allow_draft)
                            and _is_finite(created_at)
                            and now - created_at < RESURRECTION_ORPHAN_MIN_AGE_S
                        ):
                            continue
                        details = _loads_spend_details(details_json)
                        if details.get("generation_id") and isinstance(
                            details.get("response_content"), str
                        ):
                            continue
                        settled_details = dict(details)
                        fingerprint = settled_details.pop("request_fingerprint", None)
                        if fingerprint is not None:
                            settled_details["superseded_request_fingerprint"] = (
                                fingerprint
                            )
                        settled_details.update(
                            {
                                "attestation_valid": False,
                                "cost_basis": "reservation_bound_at_resurrection",
                                "resurrection_superseded": True,
                            }
                        )
                        conn.execute(
                            "UPDATE spend_attempts SET actual_usd = ?, "
                            "state = 'settled', details_json = ?, settled_at = ? "
                            "WHERE job_id = ? AND attempt_id = ? "
                            "AND state = 'reserved'",
                            (
                                reserved_usd,
                                json.dumps(settled_details, sort_keys=True),
                                now,
                                job_id,
                                attempt_id,
                            ),
                        )
                    # #1904: a settled-but-unattested attempt (money
                    # accounted, serving attestation refused — live
                    # #1894/#1895 local-auto shape) poisons the
                    # resurrected incarnation exactly like an orphaned
                    # reservation: cached_response and request_response
                    # fail closed on it before any fresh send, so an
                    # explicit retrigger could never re-review the head.
                    # Supersede it the same way — but ONLY on the
                    # explicit-retry gate above (blocked/failed + explicit
                    # command), never on webhook redelivery or the
                    # reconciliation sweep, which must not loop a
                    # deterministic refusal into repeat billed sends.
                    # #1953: dead-lettered (failed) jobs resurrect on any
                    # new delivery, but their settled-invalid attempt was
                    # left behind because this gate only matched blocked,
                    # so explicit retry re-blocked at cached_response.
                    if row[2] in ("blocked", "failed") and (
                        explicit_retry or allow_draft
                    ):
                        settled_rows = conn.execute(
                            "SELECT attempt_id, actual_usd, details_json "
                            "FROM spend_attempts "
                            "WHERE job_id = ? AND state = 'settled'",
                            (job_id,),
                        ).fetchall()
                        for settled_id, actual_usd, settled_json in settled_rows:
                            sdetails = _loads_spend_details(settled_json)
                            # A verified answer is replayed only when asking
                            # again would cost money: a $0 one may be why the
                            # job blocked (an advert instead of JSON).
                            if (
                                sdetails.get("attestation_valid") is True
                                and _finite_money_text(actual_usd) != 0
                            ):
                                continue
                            if sdetails.get("resurrection_superseded") is True:
                                continue
                            superseded_details = dict(sdetails)
                            sfp = superseded_details.pop("request_fingerprint", None)
                            if sfp is not None:
                                superseded_details["superseded_request_fingerprint"] = (
                                    sfp
                                )
                            superseded_details["resurrection_superseded"] = True
                            conn.execute(
                                "UPDATE spend_attempts SET details_json = ? "
                                "WHERE job_id = ? AND attempt_id = ? "
                                "AND state = 'settled'",
                                (
                                    json.dumps(superseded_details, sort_keys=True),
                                    job_id,
                                    settled_id,
                                ),
                            )
            if not prior_hit:
                conn.execute(
                    "INSERT INTO webhook_deliveries "
                    "(delivery_id, payload_sha256, job_id, received_at) "
                    "VALUES (?, ?, ?, ?)",
                    (delivery_id, payload_sha256, job_id, now),
                )
            elif created or resurrect:
                # #2031 review / #2357: the prior delivery pointed at a
                # job this lookup did not match (a fresh job was created)
                # or at a retired incarnation whose CURRENT row was
                # resurrected (#2319); re-point the delivery row so it
                # tracks the live incarnation instead of the retired one
                # — otherwise an exact replay reports the stale job id
                # and prune_retention sees a terminal pointer while the
                # current incarnation is still queued/processing.
                conn.execute(
                    "UPDATE webhook_deliveries SET job_id = ? WHERE delivery_id = ?",
                    (job_id, delivery_id),
                )
            if delivery_id.startswith(("redo:", "takeover:")):
                # #3191: durable automatic-generation record; like the
                # delivery row, track the live incarnation if this exact id
                # is replayed/resurrected, but never leave the table to be
                # pruned out from under the per-head cap.
                conn.execute(
                    "INSERT OR IGNORE INTO automatic_generation_attempts "
                    "(delivery_id, repo, number, head_sha, pass_mode, job_id, "
                    "created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (delivery_id, repo, number, head_sha, pass_mode, job_id, now),
                )
                conn.execute(
                    "UPDATE automatic_generation_attempts SET repo = ?, "
                    "number = ?, head_sha = ?, pass_mode = ?, job_id = ? "
                    "WHERE delivery_id = ?",
                    (repo, number, head_sha, pass_mode, job_id, delivery_id),
                )
            conn.commit()
            return EnqueueResult(
                job_id,
                created=created,
                duplicate_delivery=prior_hit and not created and not resurrect,
                resurrected=resurrect,
            )
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def dead_letter_settlement(self, dead, *, reap: bool = False) -> int:
        """Retire what a just-dead-lettered job leaves behind (#2101).

        Exhausted attempts that never sent anything (a poison job that
        raised before any request) leave their ``reserved`` rows behind
        with a live ``expires_at``, so #1838's sweep — which only ages
        rows whose expiry has passed — would keep this head out of the
        queue for an hour. They are provably nothing: no request was
        ever dispatched for this incarnation, so no bill can land.

        With ``reap`` the holder knows the incarnation never reached a
        send (the worker reclaimed it from an expired lease and the
        claim had no prior result); such a row is settled at zero when
        it carries no response identity, before or after expiry, and
        when it carries only a provably-not-sent refusal. Without
        ``reap`` nothing is settled and the caller must leave the job to
        the sweep (a live send must keep its own settlement path).

        Returns the number of rows settled. Zero means a reservation may
        still stand.
        """
        self._ensure_writable()
        if not isinstance(dead, DeadLetter):
            raise ValueError("dead must be a DeadLetter")
        if not reap:
            return 0
        now = time.time()
        settled = 0
        with closing(self._connect()) as conn:
            try:
                # #2271: the failed-state check and the reservation update
                # must be one atomic write transaction, or a concurrent
                # resurrection + reserve_attempt can slip between them and
                # have its fresh in-flight row settled at zero.
                _begin_write(conn)
                live = conn.execute(
                    "SELECT state FROM review_jobs WHERE job_id = ?",
                    (dead.job_id,),
                ).fetchone()
                if live is None or live[0] != "failed":
                    # The row moved on (resurrected and re-dead-lettered, or
                    # settled by a later claim): nothing left to judge here.
                    conn.rollback()
                    return 0
                rows = conn.execute(
                    "SELECT attempt_id, details_json FROM spend_attempts "
                    "WHERE job_id = ? AND state = 'reserved'",
                    (dead.job_id,),
                ).fetchall()
                for attempt_id, details_json in rows:
                    details = _loads_spend_details(details_json)
                    # #2271: settle at zero ONLY with a positive transport
                    # proof the request was never sent. Absence of
                    # generation_id/response_content also describes a crash
                    # after dispatch, which may still be billed; those rows
                    # stay reserved for the aged reservation-bound sweep.
                    if details.get("not_sent_proof") is None:
                        continue
                    settled += self._settle_reserved_at_zero(
                        conn,
                        dead.job_id,
                        attempt_id,
                        details,
                        now,
                        reason="dead_letter",
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        return settled

    def _settle_reserved_at_zero(
        self,
        conn: sqlite3.Connection,
        job_id: str,
        attempt_id: str,
        details: dict,
        now: float,
        *,
        reason: str,
    ) -> int:
        """Settle one provably-no-bill reservation at zero (#2101 review).

        ``attestation_valid`` stays False, so cached_response and
        request_response keep failing closed on the row; the request
        fingerprint is superseded (kept for audit) like #1838's orphans.
        """
        settled_details = dict(details)
        fingerprint = settled_details.pop("request_fingerprint", None)
        if fingerprint is not None:
            settled_details["superseded_request_fingerprint"] = fingerprint
        settled_details.update(
            {
                "attestation_valid": False,
                "cost_basis": "provably_not_billed",
                "resurrection_superseded": True,
                "settled_by": reason,
            }
        )
        cursor = conn.execute(
            "UPDATE spend_attempts SET actual_usd = '0', state = 'settled', "
            "details_json = ?, settled_at = ? WHERE job_id = ? "
            "AND attempt_id = ? AND state = 'reserved'",
            (json.dumps(settled_details, sort_keys=True), now, job_id, attempt_id),
        )
        return cursor.rowcount

    def takeover_generations(
        self,
        repo: str,
        number: int,
        head_sha: str,
        *,
        pass_mode: str = "single",
        origin: str | None = None,
    ) -> int:
        """Count worker-spawned automatic incarnations for one head (#2254).

        Takeover deliveries carry ``takeover:<origin>:`` (readable or
        digested, both start with it) and scheduled redos carry ``redo:``;
        both are fresh spawned incarnations with fresh attempt budgets, so
        ``origin=None`` counts both against the shared per-head cap.
        ``origin`` scopes the count to one takeover path (leash,
        attempt_hold, dead_letter) so a legitimate leash hand-on cannot
        consume the dead-letter chain's budget (#2254 Pascal review). The
        count includes durable automatic_generation_attempts rows plus any
        unmirrored legacy delivery rows, so retention pruning a terminal
        delivery cannot reset the cap.
        """
        if origin is None:
            prefixes = ("takeover:%", "redo:%")
        else:
            prefixes = (f"takeover:{origin}:%",)
        with closing(self._connect()) as conn:
            return _count_generation_deliveries(
                conn, repo, number, head_sha, pass_mode, prefixes
            )

    def head_leftover(
        self, repo: str, number: int, head_sha: str, *, pass_mode: str = "single"
    ) -> dict | None:
        """Classify what a superseded head leaves behind for its re-review.

        Returns None when no incarnation of ``(repo, number, head_sha)``
        ever reached spend, else a dict with:

        - ``released_attempts``: display-only, provably-not-sent attempts
          (``state == 'not_sent'``) across the head's jobs. They are
          history, not a reservation.
        - ``has_reserved``: whether any attempt is still ``reserved``, so
          a reservation may still stand and be priced later (#2224).

        A ``not_sent`` row stays ``reserved`` when the process dies
        between the provider's refusal and ``release_attempt``; the
        worker ramps a takeover only while ``has_reserved`` is true,
        rather than holding back a head whose attempts are all
        provably-not-sent history (#2224).
        """
        repo = self._validate_command(repo, number, require_number=True)
        if not isinstance(head_sha, str) or not _SHA_RE.fullmatch(head_sha):
            raise ValueError("head_sha must be a 40- or 64-character hex SHA")
        head_sha = head_sha.lower()
        if not isinstance(pass_mode, str) or pass_mode not in KNOWN_PASS_MODES:
            raise ValueError(f"unknown pass_mode {pass_mode!r}")
        with closing(self._connect()) as conn:
            # #2454: the unused blocked_no_result field (and its per-job
            # result subquery) was removed; the worker only consumes
            # has_reserved and None.
            jobs = conn.execute(
                "SELECT job_id FROM review_jobs j "
                "WHERE LOWER(j.repo) = ? AND j.number = ? "
                "AND LOWER(j.head_sha) = ? AND j.pass_mode = ?",
                (repo, number, head_sha, pass_mode),
            ).fetchall()
            if not jobs:
                return None
            released = 0
            has_reserved = False
            spent = False
            for (job_id,) in jobs:
                for attempt_state in conn.execute(
                    "SELECT state FROM spend_attempts WHERE job_id = ?", (job_id,)
                ):
                    spent = True
                    if attempt_state[0] == "not_sent":
                        released += 1
                    elif attempt_state[0] == "reserved":
                        has_reserved = True
        if not spent:
            return None
        return {
            "released_attempts": released,
            "has_reserved": has_reserved,
        }

    def claim_next(
        self,
        *,
        worker_id: str,
        now: float | None = None,
        lease_seconds: float = 1800.0,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        dead_lettered: list[DeadLetter] | None = None,
        takeover_not_before: float | None = None,
        ignore_takeover_ramp: bool = False,
        ignore_takeover_ramp_rows: set[str] | None = None,
    ) -> JobClaim | None:
        """Claim one queued/expired job under an atomic lease.

        Jobs whose attempt_count already reached `max_attempts` are
        transitioned to a terminal state instead of being returned again
        (#67 dead-letter for poison jobs), and the scan continues to the
        next eligible job in the same call so an exhausted job never
        head-of-line blocks the queue. The terminal job state follows
        any stored review result (#347): a `posted`/`dry_run` result
        already delivered (or intentionally not delivered) -> job
        `complete`; a `blocked` result, or a `posting` result whose POST
        outcome is unresolved -> result and job `blocked`; a `ready`
        result is never resumable again, so it is blocked too; no result
        -> job `failed` as before.

        Jobs dead-lettered by this scan are appended to `dead_lettered`
        when the caller supplies a list (#359), so the worker can post
        each one's terminal failure commit status exactly once — the
        transition itself is the once-only guard, since a terminal job
        is never scanned again. Jobs whose result already posted/dry-ran
        are NOT appended: their review is live (or deliberately
        unposted), so a failure status would contradict it.

        Spawned takeover rows (#2101) whose `received_at` is later than
        `takeover_not_before` stay out of the queue for one ramp, so the
        head's abandoned reservation can age first (see
        DeliveryWorker._launch_after_leash). Delivery rows — NULL
        `received_at` — are never held. `ignore_takeover_ramp` covers the
        pass that runs the takeover's own head (`reclaim=False` in
        DeliveryWorker.run_once): its ramp was measured from the head's
        other rows, which would keep its own queue stuck behind them.
        `ignore_takeover_ramp_rows` names spawned rows that skip the ramp
        in an ordinary scan: the head's own dead-letter replacement.
        """
        self._ensure_writable()
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id is required")
        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts <= 0
            or max_attempts > _SQLITE_INT64_MAX
        ):
            # #1403: cap at SQLite's int64 ceiling like the other limit
            # params — a larger value was accepted, then the attempt
            # increment overflowed at INT64_MAX instead of dead-lettering
            # and wedged the queue head.
            raise ValueError("max_attempts must be a positive integer")
        # #857: validate the out-param up front — an append-less
        # dead_lettered would raise AttributeError mid-transaction
        # and roll back the dead-letter, wedging the queue.
        if dead_lettered is not None and not isinstance(dead_lettered, list):
            raise ValueError("dead_lettered must be a list or None")
        if takeover_not_before is not None and (
            isinstance(takeover_not_before, bool)
            or not isinstance(takeover_not_before, (int, float))
            or not _is_finite(takeover_not_before)
        ):
            raise ValueError("takeover_not_before must be finite when given")
        current = time.time() if now is None else _to_float(now)
        if (
            # #1378: type check first (renew_lease #853 twin) —
            # Decimal/str leases crashed inside/before the transaction
            # and an empty queue silently accepted them.
            isinstance(lease_seconds, bool)  # #640: True is not a 1s lease
            or not isinstance(lease_seconds, (int, float))
            or not _is_finite(current)
            or not _is_finite(lease_seconds)
            or lease_seconds <= 0
            or not _is_finite(current + lease_seconds)
            or lease_seconds > MAX_LEASE_SECONDS
            # #1379: a sub-ulp lease rounds away in current + lease.
            or current + lease_seconds <= current
        ):
            # #267: type check first — bool was silently coerced to a
            # 1s lease and Decimal passed _is_finite then crashed on
            # float+Decimal, mirroring renew_lease (#853).
            raise ValueError(
                "claim time and lease must be finite; lease must be positive"
            )
        conn = self._connect()
        # #401: collect dead-letters locally and extend the caller's list
        # only after commit — a rolled-back scan must not report terminal
        # dead-letters for jobs it left processing under a live lease.
        pending_dead_letters: list[DeadLetter] = []
        try:
            _begin_write(conn)
            # #1376: sample the clock *after* acquiring the write lock
            # (when not pinned by a caller-supplied now). A lock wait
            # longer than lease_seconds used to return an already-expired
            # lease so a second worker immediately double-claimed the job.
            if now is None:
                current = time.time()
                if not _is_finite(current):
                    raise ValueError(
                        "claim time and lease must be finite; lease must be positive"
                    )
            while True:
                # #773: fetch one candidate per branch (queued via the
                # ordered index, expired-processing via the lease index)
                # and pick the older in Python. The single OR query used
                # to temp-sort the entire queued backlog on every claim
                # (43ms @100k queued) while holding BEGIN IMMEDIATE.
                if ignore_takeover_ramp:
                    queued_row = conn.execute(_claim_queued_sql(True)).fetchone()
                    expired_row = conn.execute(
                        _claim_expired_sql(True), (current,)
                    ).fetchone()
                else:
                    ramp_cutoff = (
                        current if takeover_not_before is None else takeover_not_before
                    )
                    # The head's own takeover rows never wait for their ramp.
                    ramp_rows = json.dumps(sorted(ignore_takeover_ramp_rows or []))
                    queued_row = conn.execute(
                        _claim_queued_sql(False), (ramp_cutoff, ramp_rows)
                    ).fetchone()
                    expired_row = conn.execute(
                        _claim_expired_sql(False),
                        (current, ramp_cutoff, ramp_rows),
                    ).fetchone()
                row = _older_claim_row(queued_row, expired_row)
                if row is None:
                    conn.commit()
                    if dead_lettered is not None:
                        dead_lettered.extend(pending_dead_letters)
                    return None
                attempt_count = row[7]
                if (
                    isinstance(attempt_count, bool)
                    or not isinstance(attempt_count, int)
                    or attempt_count >= max_attempts
                ):
                    # #347: consult the stored result before stamping the
                    # job 'failed'. posted/dry_run results already have
                    # their outcome; posting (POST committed, outcome
                    # unknown) and ready (never delivered, now never
                    # resumable) are blocked so no second POST can ever
                    # be attempted against them.
                    # #1568: a corrupt non-int attempt_count (TEXT/BLOB/
                    # REAL) routes through this dead-letter branch instead
                    # of crashing the claim loop with TypeError and
                    # starving every job behind it.
                    result_row = conn.execute(
                        "SELECT state FROM review_results WHERE job_id = ?",
                        (row[0],),
                    ).fetchone()
                    result_state = _coerce_text(result_row[0]) if result_row else None
                    if result_state in ("posted", "dry_run"):
                        job_state = "complete"
                    elif result_state in ("posting", "ready"):
                        conn.execute(
                            "UPDATE review_results SET state = 'blocked', "
                            "reason = ?, updated_at = ? "
                            "WHERE job_id = ? AND state = ?",
                            (
                                "attempts exhausted, POST outcome unresolved"
                                if result_state == "posting"
                                else "attempts exhausted before posting",
                                current,
                                row[0],
                                result_state,
                            ),
                        )
                        job_state = "blocked"
                    elif result_state == "blocked":
                        job_state = "blocked"
                    else:
                        job_state = "failed"
                    conn.execute(
                        "UPDATE review_jobs SET state = ?, updated_at = ?, "
                        "lease_owner = NULL, lease_token = NULL, lease_until = NULL "
                        "WHERE job_id = ?",
                        (job_state, current, row[0]),
                    )
                    # #516: a posted/dry_run result is stamped complete
                    # here, but nobody would resume it to post its success
                    # status — report the outcome through dead_lettered too
                    # so the worker can post the terminal success status.
                    if dead_lettered is not None:
                        pending_dead_letters.append(
                            DeadLetter(
                                _coerce_text(row[0]),
                                _coerce_text(row[1]),
                                row[2],
                                _coerce_text(row[3]),
                                row[4],
                                pass_mode=_coerce_text(row[6]),
                                allow_draft=bool(row[8]),
                                result_state=(
                                    result_state if job_state == "complete" else ""
                                ),
                            )
                        )
                    continue
                token = uuid.uuid4().hex
                attempt = attempt_count + 1
                until = current + lease_seconds
                conn.execute(
                    "UPDATE review_jobs SET state = 'processing', updated_at = ?, "
                    "attempt_count = ?, lease_owner = ?, lease_token = ?, lease_until = ? "
                    "WHERE job_id = ?",
                    (current, attempt, worker_id, token, until, row[0]),
                )
                conn.commit()
                if dead_lettered is not None:
                    dead_lettered.extend(pending_dead_letters)
                return JobClaim(
                    _coerce_text(row[0]),
                    _coerce_text(row[1]),
                    row[2],
                    _coerce_text(row[3]),
                    row[4],
                    _coerce_text(row[5]),
                    attempt,
                    worker_id,
                    token,
                    until,
                    pass_mode=_coerce_text(row[6]),
                    allow_draft=bool(row[8]),
                )
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def renew_lease(
        self,
        job_id: str,
        lease_token: str,
        *,
        now: float | None = None,
        lease_seconds: float = 1800.0,
    ) -> bool:
        self._ensure_writable()
        requested_now = None if now is None else _to_float(now)
        base_now = requested_now if requested_now is not None else time.time()
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            or (requested_now is not None and not _is_finite(requested_now))
            or not _is_finite(lease_seconds)
            or lease_seconds <= 0
            or (
                requested_now is not None
                and not _is_finite(requested_now + lease_seconds)
            )
            # #1379: same magnitude/rounding bounds as claim_next.
            or lease_seconds > MAX_LEASE_SECONDS
            or base_now + lease_seconds <= base_now
        ):
            # #853: type check first — Decimal/str leases pass _is_finite
            # or crash later on `current + lease_seconds`.
            raise ValueError(
                "renewal time and lease must be finite; lease must be positive"
            )
        # #854: unbindable identity types take the unknown-id surface.
        if not isinstance(job_id, str) or not isinstance(lease_token, str):
            return False
        with closing(self._connect()) as conn:
            # #794: take the write lock, then sample the clock inside the
            # transaction (when not pinned by a caller-supplied now). If the
            # lock wait outlasted the lease, the old pre-lock `now` would
            # commit an already-expired lease_until and still return True.
            _begin_write(conn)
            current = time.time() if requested_now is None else requested_now
            expiry = current + lease_seconds
            if not _is_finite(expiry):
                # #244: finite inputs can still sum to inf; never persist
                # lease_until=inf (it would wedge the job forever).
                raise ValueError(
                    "renewal time and lease must be finite; lease must be positive"
                )
            # #493: never shorten lease_until. After a backward clock
            # step every stored expiry is > current, so an unconditional
            # `lease_until = current + lease_seconds` wrote an expiry
            # earlier than the existing one; when the clock was restored
            # the healthy in-flight lease expired instantly and another
            # worker could reclaim mid-review. MAX keeps the later of
            # the two (lease_until is non-null thanks to the predicate).
            cursor = conn.execute(
                "UPDATE review_jobs SET updated_at = ?, "
                "lease_until = MAX(lease_until, ?) "
                "WHERE job_id = ? AND state = 'processing' AND lease_token = ? "
                "AND typeof(lease_until) IN ('integer', 'real') "
                "AND lease_until > ?",
                (current, expiry, job_id, lease_token, current),
            )
            conn.commit()
            return cursor.rowcount == 1

    def shorten_lease(
        self,
        job_id: str,
        lease_token: str,
        *,
        now: float | None = None,
        lease_seconds: float,
    ) -> bool:
        """Set a live lease to end at now + lease_seconds, for retry backoff.

        Unlike renew_lease this may move the deadline earlier. It also moves
        it later when less than the delay is left, or the retry would come
        before its backoff is over. An expired
        lease is left alone, because another worker may own the job by now.
        """
        self._ensure_writable()
        requested_now = None if now is None else _to_float(now)
        base_now = requested_now if requested_now is not None else time.time()
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            or (requested_now is not None and not _is_finite(requested_now))
            or not _is_finite(lease_seconds)
            or lease_seconds <= 0
            or (
                requested_now is not None
                and not _is_finite(requested_now + lease_seconds)
            )
            or lease_seconds > MAX_LEASE_SECONDS
            or base_now + lease_seconds <= base_now
        ):
            raise ValueError(
                "retry time and delay must be finite; delay must be positive"
            )
        if not isinstance(job_id, str) or not isinstance(lease_token, str):
            return False
        with closing(self._connect()) as conn:
            _begin_write(conn)
            current = time.time() if requested_now is None else requested_now
            expiry = current + lease_seconds
            cursor = conn.execute(
                "UPDATE review_jobs SET updated_at = ?, lease_until = ? "
                "WHERE job_id = ? AND state = 'processing' AND lease_token = ? "
                "AND typeof(lease_until) IN ('integer', 'real') "
                "AND lease_until > ?",
                (current, expiry, job_id, lease_token, current),
            )
            conn.commit()
            return cursor.rowcount == 1

    def finish(
        self,
        job_id: str,
        lease_token: str,
        *,
        now: float | None = None,
        state: str = "complete",
    ) -> bool:
        """Finish only if the caller still owns a live lease."""
        self._ensure_writable()
        if not isinstance(state, str) or state not in {
            "complete",
            "blocked",
            "failed",
        }:
            # #1380: unhashable state (list/dict) raised raw TypeError from
            # the set membership test instead of ValueError.
            raise ValueError("terminal state must be complete, blocked, or failed")
        current = time.time() if now is None else _to_float(now)
        if not _is_finite(current):
            raise ValueError("finish time must be finite")
        if not isinstance(job_id, str) or not isinstance(lease_token, str):
            return False
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "UPDATE review_jobs SET state = ?, updated_at = ?, lease_owner = NULL, "
                "lease_token = NULL, lease_until = NULL WHERE job_id = ? "
                "AND state = 'processing' AND lease_token = ? "
                "AND typeof(lease_until) IN ('integer', 'real') "
                "AND lease_until > ?",
                (state, current, job_id, lease_token, current),
            )
            conn.commit()
            return cursor.rowcount == 1

    def queue_terminal_status(
        self,
        job_id: str,
        repo: str,
        head_sha: str,
        installation_id: int,
        state: str,
        description: str,
    ) -> None:
        """Record a terminal commit status intent durably (#1609)."""
        if (
            not isinstance(job_id, str)
            or not job_id
            or not isinstance(repo, str)
            or not repo
            or not isinstance(head_sha, str)
            or not head_sha
            or isinstance(installation_id, bool)
            or not isinstance(installation_id, int)
            or installation_id <= 0
            or state not in ("success", "failure", "error")
            or not isinstance(description, str)
        ):
            raise ValueError("invalid terminal status intent")
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO terminal_status_outbox "
                "(job_id, repo, head_sha, installation_id, state, description, "
                "attempts, created_at) VALUES (?, ?, ?, ?, ?, ?, 0, ?) "
                "ON CONFLICT(job_id) DO UPDATE SET state = excluded.state, "
                "description = excluded.description",
                (
                    job_id,
                    repo,
                    head_sha,
                    installation_id,
                    state,
                    description,
                    time.time(),
                ),
            )
            conn.commit()

    def pending_terminal_statuses(self, limit: int = 20) -> list[dict]:
        """Terminal status intents still needing a successful POST (#1609)."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT job_id, repo, head_sha, installation_id, state, "
                "description, attempts FROM terminal_status_outbox "
                "ORDER BY created_at, job_id LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "job_id": row[0],
                "repo": row[1],
                "head_sha": row[2],
                "installation_id": row[3],
                "state": row[4],
                "description": row[5],
                "attempts": row[6],
            }
            for row in rows
        ]

    def clear_terminal_status(self, job_id: str) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                "DELETE FROM terminal_status_outbox WHERE job_id = ?", (job_id,)
            )
            conn.commit()

    def record_terminal_status_failure(self, job_id: str, *, max_attempts: int) -> bool:
        """Bump attempts; True when the intent was dropped at the cap."""
        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts <= 0
        ):
            raise ValueError("max_attempts must be a positive integer")
        with closing(self._connect()) as conn:
            conn.execute(
                "UPDATE terminal_status_outbox SET attempts = attempts + 1 "
                "WHERE job_id = ?",
                (job_id,),
            )
            dropped = conn.execute(
                "DELETE FROM terminal_status_outbox WHERE job_id = ? AND attempts >= ?",
                (job_id, max_attempts),
            )
            conn.commit()
        return dropped.rowcount > 0

    def register_spend_cap(self, cap_id: str, limit_usd) -> bool:
        """Register one immutable shared spend ceiling for multiple reviews."""
        self._ensure_writable()
        if not isinstance(cap_id, str) or not cap_id.strip() or len(cap_id) > 128:
            raise ValueError(
                "spend cap id must be a non-empty string of at most 128 chars"
            )
        limit = _money(limit_usd)
        conn = self._connect()
        try:
            _begin_write(conn)
            prior = conn.execute(
                "SELECT limit_usd, status FROM spend_caps WHERE cap_id = ?", (cap_id,)
            ).fetchone()
            if prior is not None:
                if prior[1] != "open":
                    raise SpendSettlementConflict("shared spend cap is closed")
                # Corrupt non-finite stored limits refuse as
                # SpendError (#1726), not a misleading immutability
                # conflict: Decimal('Infinity') != limit is True and
                # NaN != limit is True, so bare Decimal masqueraded.
                if _finite_money_text(prior[0]) != limit:
                    raise SpendSettlementConflict("shared spend cap is immutable")
                conn.commit()
                return False
            conn.execute(
                "INSERT INTO spend_caps (cap_id, limit_usd, status) VALUES (?, ?, 'open')",
                (cap_id, _money_text(limit)),
            )
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def register_benchmark_experiment(
        self,
        experiment_id: str,
        scope_sha256: str,
        *,
        spend_cap_id: str | None = None,
    ) -> bool:
        """Register one immutable benchmark experiment (#51 seed path).

        The experiment's scope digest is immutable once registered; an
        optional shared spend cap may be bound exactly once. Returns
        True when the experiment is newly registered.
        """
        self._ensure_writable()
        if (
            not isinstance(experiment_id, str)
            or not experiment_id.strip()
            or len(experiment_id) > 128
        ):
            raise ValueError(
                "benchmark experiment id must be a non-empty string of at most 128 chars"
            )
        if not isinstance(scope_sha256, str) or not _DIGEST_RE.fullmatch(scope_sha256):
            raise ValueError(
                "benchmark scope_sha256 must be a lowercase SHA-256 hex digest"
            )
        if spend_cap_id is not None and (
            not isinstance(spend_cap_id, str)
            or not spend_cap_id.strip()
            or len(spend_cap_id) > 128
        ):
            raise ValueError(
                "spend cap id must be a non-empty string of at most 128 chars"
            )
        conn = self._connect()
        try:
            _begin_write(conn)
            prior = conn.execute(
                "SELECT scope_sha256, status FROM benchmark_spend_experiments "
                "WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            if prior is not None:
                if prior[0] != scope_sha256:
                    raise SpendSettlementConflict(
                        "benchmark experiment scope is immutable"
                    )
                if prior[1] != "open":
                    raise SpendSettlementConflict("benchmark experiment is closed")
                created = False
            else:
                conn.execute(
                    "INSERT INTO benchmark_spend_experiments "
                    "(experiment_id, scope_sha256, status) VALUES (?, ?, 'open')",
                    (experiment_id, scope_sha256),
                )
                created = True
            if spend_cap_id is not None:
                cap = conn.execute(
                    "SELECT status FROM spend_caps WHERE cap_id = ?", (spend_cap_id,)
                ).fetchone()
                if cap is None:
                    raise KeyError(f"unknown shared spend cap {spend_cap_id!r}")
                if cap[0] != "open":
                    raise BudgetExceeded("shared spend cap is closed")
                binding = conn.execute(
                    "SELECT spend_cap_id FROM benchmark_spend_experiment_caps "
                    "WHERE experiment_id = ?",
                    (experiment_id,),
                ).fetchone()
                if binding is not None and binding[0] != spend_cap_id:
                    raise SpendSettlementConflict(
                        "benchmark experiment spend cap binding is immutable"
                    )
                if binding is None:
                    conn.execute(
                        "INSERT INTO benchmark_spend_experiment_caps "
                        "(experiment_id, spend_cap_id) VALUES (?, ?)",
                        (experiment_id, spend_cap_id),
                    )
            conn.commit()
            return created
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def close_spend_cap(self, cap_id: str) -> bool:
        """Stop new reservations under a shared cap without releasing anything."""
        self._ensure_writable()
        if not isinstance(cap_id, str) or not cap_id.strip() or len(cap_id) > 128:
            raise ValueError(
                "spend cap id must be a non-empty string of at most 128 chars"
            )
        conn = self._connect()
        try:
            _begin_write(conn)
            row = conn.execute(
                "SELECT status FROM spend_caps WHERE cap_id = ?", (cap_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown shared spend cap {cap_id!r}")
            if row[0] == "closed":
                conn.commit()
                return False
            if row[0] != "open":
                raise SpendSettlementConflict("shared spend cap has invalid status")
            conn.execute(
                "UPDATE spend_caps SET status = 'closed' "
                "WHERE cap_id = ? AND status = 'open'",
                (cap_id,),
            )
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _experiment_cap_id(conn: sqlite3.Connection, experiment_id: str | None):
        """The shared spend cap bound to a benchmark experiment, if any (#182)."""
        if experiment_id is None:
            return None
        try:
            row = conn.execute(
                "SELECT spend_cap_id FROM benchmark_spend_experiment_caps "
                "WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        return row[0] if row is not None else None

    def set_review_budget(
        self,
        job_id: str,
        limit_usd,
        *,
        spend_cap_id: str | None = None,
        benchmark_experiment_id: str | None = None,
    ) -> bool:
        """Set an immutable review ceiling and optionally bind it to a shared cap."""
        self._ensure_writable()
        limit = _money(limit_usd)
        if not isinstance(job_id, str):
            raise KeyError(f"unknown review job {bounded_repr(job_id)}")
        if spend_cap_id is not None and (
            not isinstance(spend_cap_id, str)
            or not spend_cap_id.strip()
            or len(spend_cap_id) > 128
        ):
            raise ValueError(
                "spend cap id must be a non-empty string of at most 128 chars"
            )
        if benchmark_experiment_id is not None and (
            not isinstance(benchmark_experiment_id, str)
            or not benchmark_experiment_id.strip()
            or len(benchmark_experiment_id) > 128
        ):
            raise ValueError(
                "benchmark experiment id must be a non-empty string of at most 128 chars"
            )
        conn = self._connect()
        try:
            _begin_write(conn)
            if (
                conn.execute(
                    "SELECT 1 FROM review_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                is None
            ):
                raise KeyError(f"unknown review job {job_id}")
            if benchmark_experiment_id is not None:
                try:
                    experiment = conn.execute(
                        "SELECT status FROM benchmark_spend_experiments "
                        "WHERE experiment_id = ?",
                        (benchmark_experiment_id,),
                    ).fetchone()
                except sqlite3.OperationalError as exc:
                    raise BudgetExceeded(
                        "benchmark experiment registration is missing"
                    ) from exc
                if experiment is None:
                    raise BudgetExceeded("benchmark experiment is not registered")
                if experiment[0] != "open":
                    raise BudgetExceeded("benchmark experiment is closed")
            prior = conn.execute(
                "SELECT limit_usd, benchmark_experiment_id FROM review_budgets "
                "WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if prior:
                # Same #1726 arm as register_spend_cap: a corrupt
                # non-finite stored limit is a SpendError, never an
                # immutability conflict (NaN/Infinity != any limit).
                if _finite_money_text(prior[0]) != limit:
                    raise SpendSettlementConflict("review budget is immutable")
                prior_experiment_id = prior[1]
                if (
                    benchmark_experiment_id is not None
                    and prior_experiment_id is not None
                    and prior_experiment_id != benchmark_experiment_id
                ):
                    raise SpendSettlementConflict(
                        "review benchmark experiment is immutable"
                    )
                if benchmark_experiment_id is not None and prior_experiment_id is None:
                    prior_spend = conn.execute(
                        "SELECT 1 FROM spend_attempts WHERE job_id = ? LIMIT 1",
                        (job_id,),
                    ).fetchone()
                    if prior_spend is not None:
                        raise SpendSettlementConflict(
                            "cannot bind a benchmark experiment after review spend"
                        )
                    conn.execute(
                        "UPDATE review_budgets SET benchmark_experiment_id = ? "
                        "WHERE job_id = ? AND benchmark_experiment_id IS NULL",
                        (benchmark_experiment_id, job_id),
                    )
                created = False
            else:
                conn.execute(
                    "INSERT INTO review_budgets "
                    "(job_id, limit_usd, benchmark_experiment_id) VALUES (?, ?, ?)",
                    (job_id, _money_text(limit), benchmark_experiment_id),
                )
                created = True
            if spend_cap_id is not None:
                cap_state = conn.execute(
                    "SELECT status FROM spend_caps WHERE cap_id = ?", (spend_cap_id,)
                ).fetchone()
                if cap_state is None:
                    raise KeyError(f"unknown shared spend cap {spend_cap_id!r}")
                if cap_state[0] != "open":
                    raise BudgetExceeded("shared spend cap is closed")
                prior_cap = conn.execute(
                    "SELECT cap_id FROM review_spend_caps WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if prior_cap is not None and prior_cap[0] != spend_cap_id:
                    raise SpendSettlementConflict("review spend cap is immutable")
                if prior_cap is None:
                    # #268: mirror the benchmark binding guard — a shared
                    # cap cannot be attached for the first time after any
                    # spend attempt exists, which would retroactively
                    # rewrite spend attribution.
                    prior_spend = conn.execute(
                        "SELECT 1 FROM spend_attempts WHERE job_id = ? LIMIT 1",
                        (job_id,),
                    ).fetchone()
                    if prior_spend is not None:
                        raise SpendSettlementConflict(
                            "cannot bind a shared spend cap after review spend"
                        )
                    conn.execute(
                        "INSERT INTO review_spend_caps (job_id, cap_id) VALUES (?, ?)",
                        (job_id, spend_cap_id),
                    )
            conn.commit()
            return created
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _cap_totals(conn: sqlite3.Connection, cap_id: str) -> tuple[Decimal, Decimal]:
        """(charged, reserved) of every attempt under a shared cap (#188).

        Fetching each attempt into Python under BEGIN IMMEDIATE stalled
        enqueue_review behind the write lock, so SQLite groups equal
        amounts and only the distinct ones are parsed. The sum itself stays
        in Decimal: a REAL sum would round money. Corrupt stored text still
        fails closed in _finite_money_text.
        """
        columns = "a.state AS state, a.reserved_usd AS reserved_usd, "
        columns += "a.actual_usd AS actual_usd"
        direct = (
            f"SELECT {columns} FROM spend_attempts a JOIN review_spend_caps j "
            "ON j.job_id = a.job_id WHERE j.cap_id = ?"
        )
        # Jobs bound only through a benchmark experiment mapped to the cap
        # count too; a job carrying both bindings is counted once (#182).
        benchmark = (
            f"SELECT {columns} FROM spend_attempts a "
            "JOIN review_budgets r ON r.job_id = a.job_id "
            "JOIN benchmark_spend_experiment_caps b "
            "ON b.experiment_id = r.benchmark_experiment_id "
            "WHERE b.spend_cap_id = ? AND r.job_id NOT IN "
            "(SELECT job_id FROM review_spend_caps WHERE cap_id = ?)"
        )
        source, params = f"{direct} UNION ALL {benchmark}", (cap_id,) * 3
        try:
            conn.execute(f"{source} LIMIT 0", params)
        except sqlite3.OperationalError:
            source, params = direct, (cap_id,)
        totals = {"charged": Decimal("0"), "reserved": Decimal("0")}
        for state, amount, count in conn.execute(
            "SELECT a.state, CASE WHEN a.state = 'reserved' THEN a.reserved_usd "
            f"ELSE a.actual_usd END AS amount, COUNT(*) FROM ({source}) a "
            "WHERE a.state IN ('reserved', 'settled', 'breach') "
            "GROUP BY a.state, amount",
            params,
        ):
            bucket = "reserved" if state == "reserved" else "charged"
            totals[bucket] += _finite_money_text(amount) * count
        return totals["charged"], totals["reserved"]

    def reserve_attempt(
        self,
        job_id: str,
        attempt_id: str,
        amount_usd,
        *,
        request_fingerprint: str | None = None,
        lease_token: str | None = None,
        now: float | None = None,
    ) -> bool:
        """Durably reserve a bounded RPC charge before the transport is called."""
        self._ensure_writable()
        if not isinstance(attempt_id, str) or not attempt_id or len(attempt_id) > 128:
            raise ValueError("attempt_id is required")
        if request_fingerprint is not None:
            _validate_request_fingerprint(request_fingerprint)
        amount = _money(amount_usd, allow_zero=True)
        if not isinstance(job_id, str):
            raise ValueError("review budget must be configured before model work")
        current = _write_now(now)
        conn = self._connect()
        try:
            _begin_write(conn)
            if not _lease_write_allowed(conn, job_id, lease_token, current):
                conn.commit()
                return False
            budget = conn.execute(
                "SELECT limit_usd, benchmark_experiment_id FROM review_budgets "
                "WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if budget is None:
                raise ValueError("review budget must be configured before model work")
            if budget[1] is not None:
                try:
                    experiment = conn.execute(
                        "SELECT status FROM benchmark_spend_experiments "
                        "WHERE experiment_id = ?",
                        (budget[1],),
                    ).fetchone()
                except sqlite3.OperationalError as exc:
                    raise BudgetExceeded(
                        "benchmark experiment registration is missing"
                    ) from exc
                if experiment is None:
                    raise BudgetExceeded("benchmark experiment is not registered")
                if experiment[0] != "open":
                    raise BudgetExceeded("benchmark experiment is closed")
            else:
                legacy_cap = conn.execute(
                    "SELECT cap_id FROM review_spend_caps WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                mapping_table = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'benchmark_spend_experiment_caps'"
                ).fetchone()
                if legacy_cap is not None and mapping_table is not None:
                    mapped_route = conn.execute(
                        "SELECT 1 FROM benchmark_spend_experiment_caps "
                        "WHERE spend_cap_id = ? LIMIT 1",
                        (legacy_cap[0],),
                    ).fetchone()
                    if mapped_route is not None:
                        raise BudgetExceeded(
                            "benchmark review budget lacks route experiment binding"
                        )
            prior = conn.execute(
                "SELECT state, reserved_usd, actual_usd, details_json "
                "FROM spend_attempts WHERE job_id = ? AND attempt_id = ?",
                (job_id, attempt_id),
            ).fetchone()
            if prior:
                if prior[0] == "reserved":
                    raise UnresolvedSpendAttempt(
                        "attempt reservation is unresolved; refusing duplicate send"
                    )
                if prior[0] == "breach":
                    raise BudgetExceeded(
                        "review already exceeded its spend reservation"
                    )
                # #261: a replay of a settled/not_sent attempt is only
                # idempotent when it repeats the same amount and request
                # fingerprint; conflicting replays must fail closed like
                # every sibling replay path.
                prior_fingerprint = _loads_spend_details(prior[3]).get(
                    "request_fingerprint"
                )
                if _finite_money_text(prior[1]) != amount:
                    raise SpendSettlementConflict(
                        "attempt replay conflicts with the recorded reservation"
                    )
                if (
                    prior_fingerprint is not None or request_fingerprint is not None
                ) and prior_fingerprint != request_fingerprint:
                    raise SpendSettlementConflict(
                        "attempt replay conflicts with the recorded reservation"
                    )
                conn.commit()
                return False

            rows = conn.execute(
                "SELECT state, reserved_usd, actual_usd, details_json "
                "FROM spend_attempts "
                "WHERE job_id = ?",
                (job_id,),
            ).fetchall()
            if request_fingerprint is not None:
                for state, _, _, details_json in rows:
                    details = _loads_spend_details(details_json)
                    if details.get("request_fingerprint") != request_fingerprint:
                        continue
                    if details.get("resurrection_superseded") is True:
                        continue
                    if state == "settled":
                        conn.commit()
                        return False
                    if state == "breach":
                        raise BudgetExceeded(
                            "review already exceeded its spend reservation"
                        )
                    if state == "reserved":
                        raise UnresolvedSpendAttempt(
                            "the same request already has an unresolved reservation"
                        )
            if any(state == "breach" for state, _, _, _ in rows):
                raise BudgetExceeded("review already exceeded its spend reservation")
            if any(state == "reserved" for state, _, _, _ in rows):
                raise UnresolvedSpendAttempt(
                    "a possibly billed attempt must be settled before retry or fallback"
                )
            used = sum(
                (
                    _finite_money_text(actual)
                    for state, _, actual, _ in rows
                    if state == "settled" and actual is not None
                ),
                Decimal("0"),
            )
            limit = _finite_money_text(budget[0])
            if used + amount > limit:
                raise BudgetExceeded(
                    "attempt reservation exceeds remaining review budget"
                )
            caps = []
            direct_cap = conn.execute(
                "SELECT c.cap_id, c.limit_usd, c.status FROM review_spend_caps j "
                "JOIN spend_caps c ON c.cap_id = j.cap_id WHERE j.job_id = ?",
                (job_id,),
            ).fetchone()
            if direct_cap is not None:
                caps.append(direct_cap)
            # #182: an experiment-only binding is governed by the
            # experiment's shared spend cap too, even without a direct
            # review_spend_caps row.
            experiment_cap_id = self._experiment_cap_id(conn, budget[1])
            if experiment_cap_id is not None and (
                direct_cap is None or direct_cap[0] != experiment_cap_id
            ):
                experiment_cap = conn.execute(
                    "SELECT cap_id, limit_usd, status FROM spend_caps WHERE cap_id = ?",
                    (experiment_cap_id,),
                ).fetchone()
                if experiment_cap is None:
                    raise BudgetExceeded(
                        "benchmark experiment shared spend cap is missing"
                    )
                caps.append(experiment_cap)
            for cap in caps:
                if cap[2] != "open":
                    raise BudgetExceeded("shared spend cap is closed")
                # #398: one job's per-attempt overrun (breach) is that
                # job's problem — it stays blocked on its own next
                # reserve above. For the shared cap the breach actual is
                # simply part of what was charged, so the cap blocks only
                # when its own limit is exhausted.
                charged, reserved = self._cap_totals(conn, cap[0])
                cap_used = charged + reserved
                if cap_used + amount > _finite_money_text(cap[1]):
                    raise BudgetExceeded(
                        "attempt reservation exceeds remaining shared spend cap"
                    )
            conn.execute(
                "INSERT INTO spend_attempts "
                "(job_id, attempt_id, reserved_usd, actual_usd, state, details_json, created_at) "
                "VALUES (?, ?, ?, NULL, 'reserved', ?, ?)",
                (
                    job_id,
                    attempt_id,
                    _money_text(amount),
                    json.dumps(
                        (
                            {"request_fingerprint": request_fingerprint}
                            if request_fingerprint is not None
                            else {}
                        ),
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ),
                    current,
                ),
            )
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def settle_attempt(
        self,
        job_id: str,
        attempt_id: str,
        actual_usd,
        *,
        details: dict,
        lease_token: str | None = None,
        now: float | None = None,
    ) -> bool:
        """Atomically persist charge/attestation and release unused reservation."""
        self._ensure_writable()
        actual = _money(actual_usd, allow_zero=True)
        if not isinstance(details, dict):
            raise ValueError("settlement details must be a JSON object")
        if not isinstance(job_id, str) or not isinstance(attempt_id, str):
            raise KeyError("unknown spend attempt")
        current = _write_now(now)
        conn = self._connect()
        overrun = False
        try:
            _begin_write(conn)
            if not _lease_write_allowed(conn, job_id, lease_token, current):
                conn.commit()
                return False
            row = conn.execute(
                "SELECT reserved_usd, actual_usd, state, details_json FROM spend_attempts "
                "WHERE job_id = ? AND attempt_id = ?",
                (job_id, attempt_id),
            ).fetchone()
            if row is None:
                raise KeyError("unknown spend attempt")
            prior_details = _loads_spend_details(row[3])
            normalized_details = _normalize_detail_keys(details)
            # #243: settlement must not rewrite reservation/attestation
            # identity. A settled answer is reusable only under the
            # fingerprint that was actually reserved and the generation
            # id recorded by record_attempt_response, so reject any
            # disagreement with the already-present values.
            for identity_key in ("request_fingerprint", "generation_id"):
                if (
                    identity_key in prior_details
                    and identity_key in normalized_details
                    and normalized_details[identity_key] != prior_details[identity_key]
                ):
                    conn.rollback()
                    raise SpendSettlementConflict(
                        f"attempt {identity_key} is immutable once recorded"
                    )
            try:
                details_json = _dumps_json(prior_details | normalized_details)
            except ValueError:
                conn.rollback()
                raise
            if row[2] in {"settled", "breach"}:
                if (
                    _finite_money_text(row[1]) == actual
                    and row[3] == details_json
                    and row[2]
                    == ("breach" if actual > _finite_money_text(row[0]) else "settled")
                ):
                    conn.commit()
                    return False
                raise SpendSettlementConflict("attempt already settled differently")
            if row[2] != "reserved":
                raise SpendSettlementConflict("attempt is not awaiting settlement")
            overrun = actual > _finite_money_text(row[0])
            conn.execute(
                "UPDATE spend_attempts SET actual_usd = ?, state = ?, details_json = ?, "
                "settled_at = ? WHERE job_id = ? AND attempt_id = ? AND state = 'reserved'",
                (
                    _money_text(actual),
                    "breach" if overrun else "settled",
                    details_json,
                    current,
                    job_id,
                    attempt_id,
                ),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        if overrun:
            raise BudgetExceeded("actual provider charge exceeded the reserved maximum")
        return True

    def record_attempt_response(
        self,
        job_id: str,
        attempt_id: str,
        details: dict,
        *,
        lease_token: str | None = None,
        now: float | None = None,
    ) -> bool:
        """Write response identity before cost lookup so a crash is recoverable."""
        self._ensure_writable()
        if not isinstance(details, dict) or not details:
            raise ValueError("response identity must be a non-empty JSON object")
        if not isinstance(job_id, str) or not isinstance(attempt_id, str):
            raise KeyError("unknown spend attempt")
        current = _write_now(now)
        conn = self._connect()
        try:
            _begin_write(conn)
            if not _lease_write_allowed(conn, job_id, lease_token, current):
                conn.commit()
                return False
            row = conn.execute(
                "SELECT state, details_json FROM spend_attempts "
                "WHERE job_id = ? AND attempt_id = ?",
                (job_id, attempt_id),
            ).fetchone()
            if row is None:
                raise KeyError("unknown spend attempt")
            if row[0] != "reserved":
                raise SpendSettlementConflict(
                    "response identity must precede settlement"
                )
            prior_details = _loads_spend_details(row[1])
            normalized_details = _normalize_detail_keys(details)
            combined_details = prior_details | normalized_details
            # #259: a recorded detail key is immutable — a second record
            # call may add new keys but must never rewrite an existing one
            # (in particular the reserved request_fingerprint, which would
            # otherwise let the answer be reused under a fingerprint that
            # was never reserved). Exact replays are idempotent regardless
            # of whether generation_id is present yet.
            for key, value in normalized_details.items():
                if key in prior_details and prior_details[key] != value:
                    raise SpendSettlementConflict("attempt response identity changed")
            if prior_details == combined_details:
                conn.commit()
                return False
            details_json = _dumps_json(combined_details)
            conn.execute(
                "UPDATE spend_attempts SET details_json = ? "
                "WHERE job_id = ? AND attempt_id = ? AND state = 'reserved'",
                (details_json, job_id, attempt_id),
            )
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def spend_job_identity(self, job_id: str) -> dict:
        """Return the persisted PR and campaign identity for one spend job."""
        if not isinstance(job_id, str):
            raise KeyError("spend job does not exist")
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT j.repo, j.number, j.head_sha, j.prompt_version, c.cap_id, "
                "r.benchmark_experiment_id FROM review_jobs j "
                "LEFT JOIN review_spend_caps c ON c.job_id = j.job_id "
                "LEFT JOIN review_budgets r ON r.job_id = j.job_id "
                "WHERE j.job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise KeyError("spend job does not exist")
            spend_cap_id = row[4]
            if spend_cap_id is None:
                # #182: experiment-bound jobs report their effective cap.
                spend_cap_id = self._experiment_cap_id(conn, row[5])
        return {
            "repo": row[0],
            "number": row[1],
            "head_sha": row[2],
            "prompt_version": row[3],
            "spend_cap_id": spend_cap_id,
        }

    def spend_attempts(self, job_id: str) -> list[dict]:
        """Return persisted per-send evidence for recovery and attestation."""
        if not isinstance(job_id, str):
            return []
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT attempt_id, reserved_usd, actual_usd, state, details_json "
                "FROM spend_attempts WHERE job_id = ? ORDER BY created_at, attempt_id",
                (job_id,),
            ).fetchall()
        return [
            {
                "attempt_id": row[0],
                "reserved_usd": row[1],
                "actual_usd": row[2],
                "state": row[3],
                "details": _loads_spend_details(row[4]),
            }
            for row in rows
        ]

    def request_response(self, job_id: str, request_fingerprint: str) -> str | None:
        """Return the attested response for a settled identical request, if any."""
        _validate_request_fingerprint(request_fingerprint)
        for attempt in reversed(self.spend_attempts(job_id)):
            details = attempt["details"]
            if details.get("request_fingerprint") != request_fingerprint:
                continue
            if attempt["state"] == "breach":
                raise BudgetExceeded("review already exceeded its spend reservation")
            if attempt["state"] == "reserved":
                raise UnresolvedSpendAttempt(
                    "the same request still has an unresolved reservation"
                )
            if attempt["state"] == "settled":
                content = details.get("response_content")
                if details.get("attestation_valid") is True and isinstance(
                    content, str
                ):
                    return content
                raise UnresolvedSpendAttempt(
                    "settled request has no verified reusable response"
                )
        return None

    def release_attempt(self, job_id: str, attempt_id: str, *, proof: str) -> bool:
        """Release only after a transport-level proof the request was not sent."""
        self._ensure_writable()
        if not isinstance(proof, str) or not proof.strip() or len(proof) > 2000:
            # #265: cap the proof like every sibling reason field so a
            # caller cannot bloat the ledger with megabyte marker text.
            raise ValueError(
                "proof is required before releasing a spend reservation "
                "(at most 2000 characters)"
            )
        if not isinstance(job_id, str) or not isinstance(attempt_id, str):
            raise KeyError("unknown spend attempt")
        now = time.time()
        conn = self._connect()
        try:
            _begin_write(conn)
            row = conn.execute(
                "SELECT state, details_json FROM spend_attempts "
                "WHERE job_id = ? AND attempt_id = ?",
                (job_id, attempt_id),
            ).fetchone()
            if row is None:
                raise KeyError("unknown spend attempt")
            prior_details = _loads_spend_details(row[1])
            if row[0] == "not_sent" and prior_details.get("not_sent_proof") == proof:
                conn.commit()
                return False
            if row[0] != "reserved":
                raise SpendSettlementConflict(
                    "only an unresolved reservation can be released"
                )
            # #265: merge the proof into the existing details so the
            # reserved request_fingerprint (and any response identity)
            # survives release for audit and recovery.
            combined_details = prior_details | {"not_sent_proof": proof}
            proof_json = json.dumps(
                combined_details,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            conn.execute(
                "UPDATE spend_attempts SET actual_usd = '0', state = 'not_sent', "
                "details_json = ?, settled_at = ? WHERE job_id = ? AND attempt_id = ?",
                (proof_json, now, job_id, attempt_id),
            )
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def spend_state(self, job_id: str) -> dict[str, str | bool]:
        if not isinstance(job_id, str):
            raise ValueError("review budget has not been configured")
        conn = self._connect()
        try:
            # #399: same snapshot for the budget and attempt rows.
            conn.execute("BEGIN")
            try:
                budget = conn.execute(
                    "SELECT limit_usd FROM review_budgets WHERE job_id = ?", (job_id,)
                ).fetchone()
                if budget is None:
                    raise ValueError("review budget has not been configured")
                rows = conn.execute(
                    "SELECT state, reserved_usd, actual_usd FROM spend_attempts "
                    "WHERE job_id = ?",
                    (job_id,),
                ).fetchall()
            finally:
                conn.rollback()  # read-only: just end the snapshot
        finally:
            conn.close()
        charged = sum(
            (
                _finite_money_text(actual)
                for state, _, actual in rows
                if state in {"settled", "breach"} and actual is not None
            ),
            Decimal("0"),
        )
        reserved = sum(
            (
                _finite_money_text(amount)
                for state, amount, _ in rows
                if state == "reserved"
            ),
            Decimal("0"),
        )
        # Validate the stored limit before returning it verbatim
        # (#1726): spend_cap_state already refuses a corrupt cap[0]
        # via _finite_money_text, but spend_state never parsed its
        # limit, handing the worker 'Infinity' as an unbounded
        # per-RPC budget. SpendError is a ValueError, so the
        # worker's spend_state guard catches it (fail-closed).
        _finite_money_text(budget[0])
        return {
            "limit_usd": budget[0],
            "charged_usd": _money_text(charged),
            "reserved_usd": _money_text(reserved),
            "blocked": any(state == "breach" for state, _, _ in rows),
        }

    def spend_cap_state(self, cap_id: str) -> dict[str, str | bool]:
        """Summarize charges and outstanding reservations across a shared cap."""
        # #677: same cap-id validator as register_spend_cap/close_spend_cap
        # so a bad id raises ValueError uniformly instead of a raw sqlite
        # binding error or an inconsistent KeyError.
        if not isinstance(cap_id, str) or not cap_id.strip() or len(cap_id) > 128:
            raise ValueError(
                "spend cap id must be a non-empty string of at most 128 chars"
            )
        conn = self._connect()
        try:
            # #399: same snapshot for the cap row and its attempt rows.
            conn.execute("BEGIN")
            try:
                cap = conn.execute(
                    "SELECT limit_usd, status FROM spend_caps WHERE cap_id = ?",
                    (cap_id,),
                ).fetchone()
                if cap is None:
                    raise KeyError(f"unknown shared spend cap {cap_id!r}")
                charged, reserved = self._cap_totals(conn, cap_id)
            finally:
                conn.rollback()  # read-only: just end the snapshot
        finally:
            conn.close()
        limit = _finite_money_text(cap[0])
        return {
            "limit_usd": cap[0],
            "charged_usd": _money_text(charged),
            "reserved_usd": _money_text(reserved),
            # #398: breach actuals are already in `charged`; the shared
            # cap is blocked only when it is actually exhausted (the
            # per-job breach block lives in reserve_attempt).
            "blocked": charged + reserved >= limit,
            "closed": cap[1] == "closed",
        }

    def save_review_result(
        self,
        job_id: str,
        marker: str,
        result: dict,
        *,
        state: str = "ready",
        reason: str | None = None,
        lease_token: str | None = None,
        now: float | None = None,
    ) -> bool:
        """Persist an immutable review result before dry-run or any GitHub POST."""
        self._ensure_writable()
        if not isinstance(marker, str) or not marker:
            raise ValueError("review marker is required")
        if len(marker) > _MAX_REVIEW_MARKER_CHARS:
            raise ValueError("review marker is too long")
        if not isinstance(result, dict):
            raise ValueError("review result must be a JSON object")
        if not isinstance(state, str) or state not in {"ready", "dry_run", "blocked"}:
            # #853: isinstance first — `x not in {...}` hashes x, so an
            # unhashable state raised raw TypeError, not ValueError.
            raise ValueError("initial result state must be ready, dry_run, or blocked")
        if reason is not None and (
            not isinstance(reason, str) or not reason.strip() or len(reason) > 2000
        ):
            raise ValueError("blocking reason must be a non-empty string")
        if not isinstance(job_id, str):
            raise KeyError("unknown review job")
        result_json = _dumps_json(result)
        current = _write_now(now)
        conn = self._connect()
        try:
            _begin_write(conn)
            if not _lease_write_allowed(conn, job_id, lease_token, current):
                conn.commit()
                return False
            if (
                conn.execute(
                    "SELECT 1 FROM review_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                is None
            ):
                raise KeyError("unknown review job")
            prior = conn.execute(
                "SELECT marker, result_json, state, reason FROM review_results "
                "WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if prior:
                if prior == (marker, result_json, state, reason):
                    conn.commit()
                    return False
                raise SpendSettlementConflict("review result is immutable")
            _supersede_nonposted_marker(conn, marker, job_id)
            conn.execute(
                "INSERT INTO review_results "
                "(job_id, marker, result_json, state, reason, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (job_id, marker, result_json, state, reason, current, current),
            )
            conn.commit()
            return True
        except sqlite3.IntegrityError as exc:
            conn.rollback()
            raise SpendSettlementConflict(
                "review marker already belongs to another job"
            ) from exc
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def save_posted_review_result(
        self,
        job_id: str,
        marker: str,
        result: dict,
        review_id: int,
    ) -> bool:
        """Atomically persist a review result already confirmed posted (#1794).

        Mirrors ``save_review_result`` + ``mark_review_posted`` in ONE
        transaction so a marker conflict (another job owns the marker)
        or an existing result for this job raises ``SpendSettlementConflict``
        and leaves NO half-written ``ready`` row behind for the caller's
        normal review path to trip over.
        """
        self._ensure_writable()
        if (
            isinstance(review_id, bool)
            or not isinstance(review_id, int)
            or not 0 < review_id <= _SQLITE_INT64_MAX
        ):
            raise ValueError("review_id must be a positive integer")
        if not isinstance(marker, str) or not marker:
            raise ValueError("review marker is required")
        if len(marker) > _MAX_REVIEW_MARKER_CHARS:
            raise ValueError("review marker is too long")
        if not isinstance(result, dict):
            raise ValueError("review result must be a JSON object")
        if not isinstance(job_id, str):
            raise KeyError("unknown review job")
        result_json = _dumps_json(result)
        now = time.time()
        conn = self._connect()
        try:
            _begin_write(conn)
            if (
                conn.execute(
                    "SELECT 1 FROM review_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                is None
            ):
                raise KeyError("unknown review job")
            prior = conn.execute(
                "SELECT marker, state, review_id FROM review_results WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if prior is not None:
                if prior == (marker, "posted", review_id):
                    conn.commit()
                    return False
                raise SpendSettlementConflict("review result is immutable")
            _supersede_nonposted_marker(conn, marker, job_id)
            conn.execute(
                "INSERT INTO review_results "
                "(job_id, marker, result_json, state, review_id, created_at, updated_at) "
                "VALUES (?, ?, ?, 'posted', ?, ?, ?)",
                (job_id, marker, result_json, review_id, now, now),
            )
            conn.commit()
            return True
        except sqlite3.IntegrityError as exc:
            conn.rollback()
            # Only a UNIQUE marker collision means another job owns the
            # marker; any other constraint violation (NOT NULL/CHECK) is
            # a bug and must not be misreported as a marker conflict and
            # silently swallowed into a billed review (#1794 review).
            if "UNIQUE constraint failed" in str(exc):
                raise SpendSettlementConflict(
                    "review marker already belongs to another job"
                ) from exc
            raise
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get_review_result(self, job_id: str) -> dict:
        if not isinstance(job_id, str):
            raise KeyError("review result does not exist")
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT marker, result_json, state, review_id, reason, updated_at "
                "FROM review_results WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            raise KeyError("review result does not exist")
        return {
            "marker": row[0],
            "result": _loads_result_json(row[1]),
            "state": row[2],
            "review_id": row[3],
            "reason": row[4],
            "updated_at": row[5],
        }

    def begin_review_post(
        self,
        job_id: str,
        marker: str,
        *,
        lease_token: str | None = None,
        now: float | None = None,
    ) -> bool:
        """Atomically claim the only POST; an uncertain claim is never resent."""
        self._ensure_writable()
        if not isinstance(job_id, str):
            raise KeyError("review result does not exist")
        current = _write_now(now)
        conn = self._connect()
        try:
            _begin_write(conn)
            if not _lease_write_allowed(conn, job_id, lease_token, current):
                conn.commit()
                return False
            row = conn.execute(
                "SELECT marker, state FROM review_results WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise KeyError("review result does not exist")
            if row[0] != marker:
                raise SpendSettlementConflict("review marker does not match")
            if row[1] != "ready":
                conn.commit()
                return False
            conn.execute(
                "UPDATE review_results SET state = 'posting', updated_at = ? "
                "WHERE job_id = ? AND state = 'ready'",
                (current, job_id),
            )
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def rearm_review_post(
        self,
        job_id: str,
        marker: str,
        lease_token: str,
        *,
        now: float | None = None,
        retry_after_s: float,
    ) -> bool:
        """Re-arm a POST only after a definite rejection and defer its lease."""
        self._ensure_writable()
        if not isinstance(marker, str) or not marker:
            raise ValueError("review marker is required")
        if not isinstance(lease_token, str) or not lease_token:
            raise ValueError("lease_token is required")
        current = time.time() if now is None else _to_float(now)
        if (
            isinstance(retry_after_s, bool)
            or not isinstance(retry_after_s, (int, float))
            or not _is_finite(current)
            or not _is_finite(retry_after_s)
            or retry_after_s <= 0
            or not _is_finite(current + retry_after_s)
        ):
            raise ValueError("retry time must be finite and positive")
        if not isinstance(job_id, str):
            raise KeyError("review job or result does not exist")
        conn = self._connect()
        try:
            _begin_write(conn)
            result = conn.execute(
                "SELECT marker, state FROM review_results WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            job = conn.execute(
                "SELECT state, lease_token, lease_until FROM review_jobs "
                "WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if result is None or job is None:
                raise KeyError("review job or result does not exist")
            if result[0] != marker:
                raise SpendSettlementConflict("review marker does not match")
            if (
                result[1] != "posting"
                or job[0] != "processing"
                or job[1] != lease_token
                or job[2] is None
                or not _is_finite(job[2])
                or job[2] <= current
            ):
                conn.commit()
                return False
            conn.execute(
                "UPDATE review_results SET state = 'ready', reason = NULL, "
                "updated_at = ? WHERE job_id = ? AND state = 'posting'",
                (current, job_id),
            )
            # #513: a server-dictated 429 deferral is not a poison-job
            # attempt. The claim that reached this POST incremented
            # attempt_count; refund it so repeated respected rate-limit
            # rejections never dead-letter the ready review at
            # max_attempts (the cap is for poison jobs, #67).
            conn.execute(
                "UPDATE review_jobs SET lease_until = ?, updated_at = ?, "
                "attempt_count = CASE WHEN typeof(attempt_count) = 'integer' "
                "AND attempt_count > 0 THEN attempt_count - 1 ELSE attempt_count END "
                "WHERE job_id = ? AND state = 'processing' AND lease_token = ?",
                (current + retry_after_s, current, job_id, lease_token),
            )
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def revert_review_post(
        self,
        job_id: str,
        marker: str,
        lease_token: str,
        *,
        now: float | None = None,
        retry_after_s: float | None = None,
    ) -> bool:
        """Return a `posting` result to `ready` when the POST provably did
        not happen (e.g. a transient lock during a 429 rearm, #1564).

        Lease-token guarded so a worker whose lease was lost cannot rewind
        a newer attempt's posting state. Returns False when the row or
        lease no longer matches (nothing changed). ``retry_after_s``
        defers the lease exactly like ``rearm_review_post`` so the retry
        honours the rate-limit window instead of reclaiming immediately
        (Pascal #1564 review)."""
        if not isinstance(marker, str) or not marker:
            raise ValueError("review marker is required")
        if not isinstance(lease_token, str) or not lease_token:
            raise ValueError("lease_token is required")
        if not isinstance(job_id, str):
            raise KeyError("review job or result does not exist")
        current = time.time() if now is None else _to_float(now)
        if retry_after_s is not None and (
            isinstance(retry_after_s, bool)
            or not isinstance(retry_after_s, (int, float))
            or not _is_finite(current)
            or not _is_finite(retry_after_s)
            or retry_after_s <= 0
            or not _is_finite(current + retry_after_s)
        ):
            raise ValueError("retry time must be finite and positive")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            result = conn.execute(
                "SELECT marker, state FROM review_results WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            job = conn.execute(
                "SELECT state, lease_token FROM review_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if result is None or job is None:
                raise KeyError("review job or result does not exist")
            if result[0] != marker:
                raise SpendSettlementConflict("review marker does not match")
            if (
                result[1] != "posting"
                or job[0] != "processing"
                or job[1] != lease_token
            ):
                conn.commit()
                return False
            conn.execute(
                "UPDATE review_results SET state = 'ready', reason = NULL, "
                "updated_at = ? WHERE job_id = ? AND state = 'posting'",
                (current, job_id),
            )
            if retry_after_s is not None:
                conn.execute(
                    "UPDATE review_jobs SET lease_until = ?, updated_at = ? "
                    "WHERE job_id = ? AND state = 'processing' "
                    "AND lease_token = ?",
                    (current + retry_after_s, current, job_id, lease_token),
                )
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def block_review_result(self, job_id: str, marker: str, reason: str) -> bool:
        """Permanently prevent a second POST after an unresolved outcome.

        ``reason`` must be byte-stable across attempts: a reclaim repeating
        the block is idempotent only when it passes the exact same string;
        any difference is a conflict (see #1803 review).
        """
        self._ensure_writable()
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 2000:
            raise ValueError("blocking reason is required")
        if not isinstance(job_id, str):
            raise KeyError("review result does not exist")
        conn = self._connect()
        try:
            _begin_write(conn)
            row = conn.execute(
                "SELECT marker, state, reason FROM review_results WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise KeyError("review result does not exist")
            if row[0] != marker:
                raise SpendSettlementConflict("review marker does not match")
            if row[1] == "blocked":
                # Idempotent only for the same reason: a lease-lost worker
                # may re-run the same block on reclaim. A different reason
                # is a real conflict — the caller must not silently keep
                # the stale cause (#1803 review).
                if row[2] == reason:
                    conn.commit()
                    return False
                raise SpendSettlementConflict(
                    "review result is already blocked with a different reason"
                )
            if row[1] not in {"ready", "posting"}:
                raise SpendSettlementConflict("review result cannot be blocked")
            conn.execute(
                "UPDATE review_results SET state = 'blocked', reason = ?, updated_at = ? "
                "WHERE job_id = ?",
                (reason, time.time(), job_id),
            )
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def mark_review_posted(
        self,
        job_id: str,
        marker: str,
        review_id: int,
        *,
        lease_token: str | None = None,
        now: float | None = None,
    ) -> bool:
        self._ensure_writable()
        if (
            isinstance(review_id, bool)
            or not isinstance(review_id, int)
            or review_id <= 0
            or review_id > _SQLITE_INT64_MAX
        ):
            # #1402: beyond SQLite's int64 ceiling the bind raised raw
            # OverflowError after a successful POST, leaving the result
            # 'posting' and later blocked as unresolved.
            raise ValueError("review_id must be a positive integer")
        if not isinstance(job_id, str):
            raise KeyError("review result does not exist")
        current = _write_now(now)
        conn = self._connect()
        try:
            _begin_write(conn)
            row = conn.execute(
                "SELECT marker, state, review_id FROM review_results WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise KeyError("review result does not exist")
            if row[0] != marker:
                raise SpendSettlementConflict("review marker does not match")
            # #490: an in-flight POST that outlives its lease still created the
            # review, so its id is recorded; any other state needs the lease.
            if row[1] != "posting" and not _lease_write_allowed(
                conn, job_id, lease_token, current
            ):
                conn.commit()
                return False
            if row[1] == "posted":
                if row[2] == review_id:
                    conn.commit()
                    return False
                raise SpendSettlementConflict(
                    "review was already recorded with another id"
                )
            if row[1] not in {"ready", "posting"}:
                raise SpendSettlementConflict("review result cannot be marked posted")
            conn.execute(
                "UPDATE review_results SET state = 'posted', review_id = ?, updated_at = ? "
                "WHERE job_id = ?",
                (review_id, current, job_id),
            )
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Conversational commands & feedback (issue #17) ──────────────────

    @staticmethod
    def _validate_command(
        repo: object,
        number: object = None,
        installation_id: object = None,
        *,
        require_number: bool = False,
        require_installation: bool = False,
    ) -> str:
        parts = repo.split("/") if isinstance(repo, str) else []
        if (
            len(parts) < 2
            or any(p in (".", "..") for p in parts)
            or any(not _REPO_PART_RE.fullmatch(p) for p in parts)
        ):
            raise ValueError("repo must be an owner/name pair or GitLab subgroup path")
        # #1381: optional parameters on the repo-only readers must not
        # leak None into required-number callers (raw IntegrityError on
        # writes, silent empty reads from `number = ?` never matching).
        if (require_number or number is not None) and (
            isinstance(number, bool)
            or not isinstance(number, int)
            or not 0 < number <= _SQLITE_INT64_MAX
        ):
            raise ValueError("PR number must be a positive integer")
        if (require_installation or installation_id is not None) and (
            isinstance(installation_id, bool)
            or not isinstance(installation_id, int)
            or not 0 < installation_id <= _SQLITE_INT64_MAX
        ):
            raise ValueError("installation_id must be a positive integer")
        # #736: repo names are case-insensitive; normalize so jobs,
        # commands, feedback and history readers share one spelling.
        return repo.lower()

    def record_command(
        self,
        *,
        repo: str,
        number: int,
        installation_id: int,
        command: str,
        argument: str | None = None,
        actor: str | None = None,
        source_comment_id: int | None = None,
        source_kind: str | None = None,
    ) -> str:
        """Durably queue one @pascal command for the worker to drain."""
        self._ensure_writable()
        repo = self._validate_command(
            repo,
            number,
            installation_id,
            require_number=True,
            require_installation=True,
        )
        if not isinstance(command, str) or command not in {"review", "explain"}:
            # #1380: unhashable command raised raw TypeError.
            raise ValueError("unknown pascal command")
        if argument is not None and (
            not isinstance(argument, str) or len(argument) > 50
        ):
            raise ValueError("command argument is too long")
        if actor is not None and (not isinstance(actor, str) or len(actor) > 100):
            raise ValueError("command actor is too long")
        if source_comment_id is not None and (
            isinstance(source_comment_id, bool)
            or not isinstance(source_comment_id, int)
            or not 0 < source_comment_id <= _SQLITE_INT64_MAX
        ):
            raise ValueError("source comment id must be a positive integer")
        if source_kind is not None and (
            not isinstance(source_kind, str)
            or source_kind not in {"issue_comment", "pull_request_review_comment"}
        ):
            raise ValueError("unknown source comment kind")
        command_id = uuid.uuid4().hex
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "INSERT INTO pascal_commands "
                "(command_id, repo, number, installation_id, command, argument, "
                "actor, source_comment_id, source_kind, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(repo, source_kind, source_comment_id) "
                "WHERE source_comment_id IS NOT NULL AND source_kind IS NOT NULL "
                "DO NOTHING",
                (
                    command_id,
                    repo,
                    number,
                    installation_id,
                    command,
                    argument,
                    actor,
                    source_comment_id,
                    source_kind,
                    time.time(),
                ),
            )
            if (
                cursor.rowcount == 0
                and source_comment_id is not None
                and source_kind is not None
            ):
                # Redelivered comment webhook (same kind + id namespace):
                # return the original command so the worker executes it
                # exactly once (#346).
                existing = conn.execute(
                    "SELECT command_id FROM pascal_commands "
                    "WHERE repo = ? AND source_kind = ? AND source_comment_id = ?",
                    (repo, source_kind, source_comment_id),
                ).fetchone()
                conn.commit()
                return existing[0]
            conn.commit()
        return command_id

    # A claimed command whose worker dies becomes reclaimable after this
    # lease, mirroring the review-job lease in claim_next.
    # Per-row reaction-count cap for feedback_memory aggregates (#1391):
    # large enough for any real signal, small enough that SUM over any
    # plausible row count cannot overflow SQLite int64.
    _FEEDBACK_COUNT_CAP = 1_000_000_000

    _COMMAND_LEASE_S = 300.0

    def pending_commands(
        self, *, limit: int = 5, now: float | None = None
    ) -> list[dict]:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 0 < limit <= _SQLITE_INT64_MAX
        ):
            # #1388: huge ints reached SQLite bind and raised raw OverflowError.
            raise ValueError("command limit must be a positive integer")
        current = _command_now(now)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT command_id, repo, number, installation_id, command, "
                "argument, actor, source_comment_id, source_kind, created_at "
                "FROM pascal_commands WHERE processed_at IS NULL "
                "AND (claimed_at IS NULL OR claimed_at <= ?) "
                "ORDER BY created_at, command_id LIMIT ?",
                (current - self._COMMAND_LEASE_S, limit),
            ).fetchall()
        keys = (
            "command_id",
            "repo",
            "number",
            "installation_id",
            "command",
            "argument",
            "actor",
            "source_comment_id",
            "source_kind",
            "created_at",
        )
        return [
            {
                key: (
                    _coerce_text(value)
                    if isinstance(value, (bytes, bytearray, memoryview))
                    else value
                )
                for key, value in zip(keys, row)
            }
            for row in rows
        ]

    def claim_command(
        self, command_id: str, claim_token: str, *, now: float | None = None
    ) -> bool:
        """Atomically claim one pending command for this worker attempt."""
        self._ensure_writable()
        if not isinstance(claim_token, str) or not claim_token:
            raise ValueError("command claim token is required")
        if not isinstance(command_id, str):
            return False
        current = _command_now(now)
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "UPDATE pascal_commands SET claimed_at = ?, claim_token = ? "
                "WHERE command_id = ? AND processed_at IS NULL "
                "AND (claimed_at IS NULL OR claimed_at <= ?)",
                (
                    current,
                    claim_token,
                    command_id,
                    current - self._COMMAND_LEASE_S,
                ),
            )
            conn.commit()
            return cursor.rowcount > 0

    def renew_command_claim(
        self, command_id: str, claim_token: str, *, now: float | None = None
    ) -> bool:
        """Extend a live command claim's lease (#1077).

        Token-checked and unprocessed-only, mirroring release_command:
        a live handler renews on an interval so a slow handler cannot
        lose its claim to another poller mid-flight (which then
        executes the same command again and duplicates the effect).
        Returns False when the claim is no longer ours (lost, released,
        or already processed) — the caller stops renewing.
        """
        self._ensure_writable()
        if not isinstance(claim_token, str) or not claim_token:
            raise ValueError("command claim token is required")
        if not isinstance(command_id, str):
            return False
        # #1546/#258: NaN binds as NULL (duplicate execution) and inf
        # permanently loses the command; refuse like renew_lease.
        current = _command_now(now, "command renewal time")
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "UPDATE pascal_commands SET claimed_at = ? "
                "WHERE command_id = ? AND processed_at IS NULL "
                "AND claim_token = ? "
                # #1404: an expired claim can never be renewed — otherwise
                # a hung handler's renewal thread kept a command claimed
                # forever, so pending_commands never re-offered it.
                "AND claimed_at IS NOT NULL AND claimed_at > ?",
                (current, command_id, claim_token, current - self._COMMAND_LEASE_S),
            )
            conn.commit()
            return cursor.rowcount > 0

    def release_command(self, command_id: str, claim_token: str) -> bool:
        """Release a failed attempt's claim so the next drain retries it."""
        self._ensure_writable()
        if not isinstance(command_id, str) or not isinstance(claim_token, str):
            return False
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "UPDATE pascal_commands SET claimed_at = NULL, claim_token = NULL "
                "WHERE command_id = ? AND processed_at IS NULL AND claim_token = ?",
                (command_id, claim_token),
            )
            conn.commit()
            return cursor.rowcount > 0

    def mark_command_processed(
        self,
        command_id: str,
        *,
        claim_token: str | None = None,
        now: float | None = None,
    ) -> bool:
        self._ensure_writable()
        if not isinstance(command_id, str) or (
            claim_token is not None and not isinstance(claim_token, str)
        ):
            return False
        current = _command_now(now)
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "UPDATE pascal_commands SET processed_at = ? "
                "WHERE command_id = ? AND processed_at IS NULL "
                "AND ((claim_token IS NULL AND ? IS NULL) OR claim_token = ?) "
                # #1404: an expired claim cannot mark the command processed
                # unless it was never claimed (legacy claimless callers).
                "AND (claimed_at IS NULL OR claimed_at > ?)",
                (
                    current,
                    command_id,
                    claim_token,
                    claim_token,
                    current - self._COMMAND_LEASE_S,
                ),
            )
            conn.commit()
            return cursor.rowcount > 0

    def retention_last_swept(self) -> float | None:
        """Last successful retention sweep time, or None if never swept (#476).

        Persisted in the store so the worker's hourly throttle holds across
        processes (e.g. `worker --once` cron invocations), not just within
        one long-lived process. A corrupt/non-finite stored value reads as
        None so a sweep can repair the row.
        """
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT last_swept_at FROM retention_state WHERE id = 1"
            ).fetchone()
        if row is None:
            return None
        try:
            value = _to_float(row[0])
        except (TypeError, ValueError):
            return None
        return value if _is_finite(value) else None

    def record_retention_sweep(self, now: float | None = None) -> None:
        """Persist a successful retention sweep time (#476).

        Monotonic: a wall-clock step backward never shortens the throttle
        interval (MAX keeps the later timestamp).
        """
        self._ensure_writable()
        current = time.time() if now is None else _to_float(now)
        if isinstance(now, bool) or not _is_finite(current):
            raise ValueError("retention sweep time must be finite")
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO retention_state (id, last_swept_at) VALUES (1, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "last_swept_at = MAX(last_swept_at, excluded.last_swept_at)",
                (current,),
            )
            conn.commit()

    def prune_retention(
        self, *, max_age_seconds: float, now: float | None = None
    ) -> dict[str, int]:
        """Delete ledger rows that are over the retention age AND dead (#455).

        Only two tables always grow and carry no audit/explain value
        once finished:

        * ``webhook_deliveries`` — dedupe memory for ``enqueue_review``.
          A row is deleted only once its job has reached a terminal
          state (terminal jobs are never claimed again, so the
          dedupe answer can no longer change an outcome) and the
          delivery is older than the window. Deleting sooner would
          let a GitHub redelivery be treated as new.
        * ``pascal_commands`` — deleted only once ``processed_at`` is
          set and older than the window. Unprocessed and merely
          claimed rows are live work and survive; deleting a
          processed row also frees its partial-unique source index,
          so a very late redelivery of an old comment re-queues it —
          by then the answer it would recompute has long been
          superseded.
        * ``worker_heartbeats`` — deleted once older than the
          liveness staleness threshold (#672) or dated further ahead
          than that, whatever ``max_age_seconds`` is: liveness ignores
          both, and heartbeat rows must not grow forever.

        ``review_jobs``, ``review_results``, ``spend_attempts``,
        ``comment_feedback`` and ``automatic_generation_attempts`` are
        deliberately untouched: jobs are the audit trail
        (``review_metrics``), ``posted`` results feed
        explain/feedback/previous-review tracking, spend rows back the
        shared caps, and automatic-generation attempts are the durable
        per-head bound that pruning delivery rows must not reset. One
        exception inside retained spend rows
        (#481): ``details_json.response_content`` holds the raw model
        response, needed only for same-job crash recovery/reuse, so for
        settled/breach attempts of terminal jobs older than the window
        the sweep rewrites ``details_json`` without it while keeping
        every cost/attestation/fingerprint field. Returns the deleted
        row counts.
        """
        self._ensure_writable()
        if isinstance(max_age_seconds, bool) or not isinstance(
            max_age_seconds, (int, float)
        ):
            raise ValueError("max_age_seconds must be finite and non-negative")
        try:
            # math.isfinite(huge_int) raises OverflowError (#477);
            # a magnitude beyond float range is not finite for our
            # purposes, so map it onto the documented ValueError.
            age_ok = math.isfinite(max_age_seconds) and max_age_seconds >= 0
        except OverflowError:
            age_ok = False
        if not age_ok:
            raise ValueError("max_age_seconds must be finite and non-negative")
        if now is None:
            current = time.time()
        else:
            try:
                current = float(now)
            except OverflowError:
                raise ValueError("now must be finite") from None
        if not math.isfinite(current):
            raise ValueError("now must be finite")
        cutoff = current - float(max_age_seconds)
        # #1405: extreme finite inputs (e.g. now=-1e308, age=1e308) make
        # the difference -inf; an unrepresentable cutoff silently kept
        # rows the window should delete. Refuse it like the other
        # arithmetic guards.
        if not math.isfinite(cutoff):
            raise ValueError("retention cutoff must be finite")
        placeholders = ", ".join("?" for _ in _TERMINAL_JOB_STATES)
        with closing(self._connect()) as conn:
            deliveries = conn.execute(
                "DELETE FROM webhook_deliveries WHERE received_at < ? "
                f"AND job_id IN (SELECT job_id FROM review_jobs "
                f"WHERE state IN ({placeholders}))",
                (cutoff, *_TERMINAL_JOB_STATES),
            ).rowcount
            commands = conn.execute(
                "DELETE FROM pascal_commands WHERE processed_at IS NOT NULL "
                "AND processed_at < ?",
                (cutoff,),
            ).rowcount
            heartbeats = conn.execute(
                "DELETE FROM worker_heartbeats WHERE last_seen < ? OR last_seen > ?",
                # Not the caller's window: a stale heartbeat has no use.
                (
                    current - WORKER_HEARTBEAT_STALE_AFTER_S,
                    current + WORKER_HEARTBEAT_STALE_AFTER_S,
                ),
            ).rowcount
            # #481: scrub raw model responses from attempts that can no
            # longer be reused (terminal job + past the window). The
            # row itself, its costs, state and attestation fields stay
            # for caps/audit.
            rows = conn.execute(
                "SELECT a.job_id, a.attempt_id, a.details_json "
                "FROM spend_attempts a JOIN review_jobs j ON j.job_id = a.job_id "
                "WHERE a.state IN ('settled', 'breach') "
                "AND a.details_json LIKE '%\"response_content\"%' "
                f"AND j.state IN ({placeholders}) "
                "AND COALESCE(a.settled_at, j.updated_at) < ?",
                (*_TERMINAL_JOB_STATES, cutoff),
            ).fetchall()
            for job_id, attempt_id, raw_details in rows:
                details = _loads_spend_details(raw_details)
                if "response_content" not in details:
                    continue
                details.pop("response_content")
                conn.execute(
                    "UPDATE spend_attempts SET details_json = ? "
                    "WHERE job_id = ? AND attempt_id = ?",
                    (_dumps_json(details), job_id, attempt_id),
                )
            conn.commit()
        return {
            "webhook_deliveries": deliveries,
            "pascal_commands": commands,
            "worker_heartbeats": heartbeats,
        }

    def _latest_posted_review_row(self, repo: str, number: int):
        """(result_json, created_at) of the newest POSTED review result."""
        repo = self._validate_command(repo, number, require_number=True)
        with closing(self._connect()) as conn:
            return conn.execute(
                "SELECT r.result_json, r.created_at FROM review_results r "
                "JOIN review_jobs j ON j.job_id = r.job_id "
                "WHERE j.repo = ? AND j.number = ? AND r.state = 'posted' "
                # #400: posted rows order by updated_at (the posting
                # time set by mark_review_posted), not created_at (when
                # the result was saved); created_at is the tiebreak.
                "AND typeof(r.updated_at) IN ('integer', 'real') "
                "AND r.updated_at > -9e999 AND r.updated_at < 9e999 "
                "AND typeof(r.created_at) IN ('integer', 'real') "
                "AND r.created_at > -9e999 AND r.created_at < 9e999 "
                "ORDER BY r.updated_at DESC, r.created_at DESC LIMIT 1",
                (repo, number),
            ).fetchone()

    def latest_review_comments(self, repo: str, number: int) -> list[dict]:
        """Inline comments of the newest POSTED review result for a PR.

        Mirrors previous_review_result (#79): dry-run/blocked results
        were never delivered, so explaining or polling reactions
        against them would shadow the last review users actually saw
        (#91).
        """
        row = self._latest_posted_review_row(repo, number)
        if row is None:
            return []
        result = _loads_result_json(row[0])
        comments = result.get("comments") if isinstance(result, dict) else None
        if not isinstance(comments, list):
            return []
        return [c for c in comments if isinstance(c, dict)]

    def _polled_reviews(self, repo: str, number: int) -> list[tuple[float, list]]:
        """(created_at, comments) of the newest 5 non-empty POSTED reviews.

        Reaction feedback polling must match against findings from earlier
        rounds too (#1306): a later clean APPROVE review has no comments
        and used to shadow the PR's earlier findings. The scan is bounded;
        ordering matches _latest_posted_review_row (#400).
        """
        repo = self._validate_command(repo, number, require_number=True)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT r.result_json, r.created_at FROM review_results r "
                "JOIN review_jobs j ON j.job_id = r.job_id "
                "WHERE j.repo = ? AND j.number = ? AND r.state = 'posted' "
                "AND typeof(r.updated_at) IN ('integer', 'real') "
                "AND r.updated_at > -9e999 AND r.updated_at < 9e999 "
                "AND typeof(r.created_at) IN ('integer', 'real') "
                "AND r.created_at > -9e999 AND r.created_at < 9e999 "
                "ORDER BY r.updated_at DESC, r.created_at DESC LIMIT 50",
                (repo, number),
            ).fetchall()
        reviews: list[tuple[float, list]] = []
        for raw, created_at in rows:
            result = _loads_result_json(raw)
            items = result.get("comments") if isinstance(result, dict) else None
            if not isinstance(items, list):
                continue
            found = [c for c in items if isinstance(c, dict)]
            if found:
                reviews.append((created_at, found))
                if len(reviews) >= 5:
                    break
        return reviews

    def polled_review_comments(self, repo: str, number: int) -> list[dict]:
        """Findings whose reactions are polled, newest review first (#1306).

        A finding repeated unchanged in several rounds is returned once.
        Explain still uses latest_review_comments (single newest review).
        """
        comments: list[dict] = []
        for _created_at, found in self._polled_reviews(repo, number):
            comments.extend(c for c in found if c not in comments)
        return comments

    def polled_reviews_posted_at(self, repo: str, number: int) -> float | None:
        """created_at of the oldest review polled_review_comments covers.

        Anchors the reaction-feedback poll's ``since`` filter (#369); a
        newer anchor would filter out the earlier rounds' comments.
        """
        reviews = self._polled_reviews(repo, number)
        return min((created_at for created_at, _ in reviews), default=None)

    def known_repos(self) -> list[tuple[str, int]]:
        """Distinct (repo, installation_id) pairs ever delivered (#1772).

        Bounds the reconciliation sweep: only repos the queue has
        already served (via review_jobs or commands) are rescanned,
        most-recently-active first so a busy install is reconciled
        before a dormant one when the sweep budget is tight.
        """
        with closing(self._connect()) as conn:
            rows = conn.execute(KNOWN_REPOS_SQL).fetchall()
        return [(_coerce_text(row[0]), row[1]) for row in rows]

    def reconcile_noop_delivery_ids(
        self, items: list[tuple[str, str]], *, now: float
    ) -> set[str]:
        """Reconcile delivery ids whose replay is a pure dedupe no-op (#1813).

        Read-only mirror of ``enqueue_review``'s ``reconcile:`` dedupe
        pre-check: a prior delivery row with the same payload whose job
        is not resurrectable — ``failed`` with no stored result (the
        dead-letter resurrection predicate: ``resurrect = not
        has_result and state == "failed"``), or ``blocked`` with no
        result in the aged-unsettled money shape — would dedupe back
        out. A ``failed`` job that already has a stored result is not
        resurrected either (results are immutable, #1798), so its
        replay is a no-op; only the resurrectable shape stays OUT of
        the set. The reconciliation sweep uses this batch lookup so
        already-delivered open heads never take the SQLite write lock
        (``BEGIN IMMEDIATE``) for nothing. Unknown ids, missing job
        rows, and payload conflicts also stay OUT of the set so the
        caller still calls ``enqueue_review`` for them (conflict
        validation, new jobs, resurrection).
        """
        if not items:
            return set()
        wanted = dict(items)
        noops: set[str] = set()
        with closing(self._connect()) as conn:
            ids = list(wanted)
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                placeholders = ", ".join("?" for _ in chunk)
                rows = conn.execute(
                    "SELECT d.delivery_id, d.payload_sha256, "
                    "cur.job_id, cur.state, cur.updated_at, "
                    "j.job_id, j.state, j.updated_at "
                    "FROM webhook_deliveries d "
                    "LEFT JOIN review_jobs j ON j.job_id = d.job_id "
                    "LEFT JOIN review_jobs cur ON cur.job_id = ("
                    "SELECT cj.job_id FROM review_jobs cj "
                    "WHERE cj.repo = j.repo AND cj.number = j.number "
                    "AND cj.head_sha = j.head_sha "
                    "AND cj.prompt_version = j.prompt_version "
                    "AND cj.pass_mode = CASE WHEN d.delivery_id "
                    "LIKE 'reconcile:%' THEN 'single' ELSE j.pass_mode END "
                    "ORDER BY (cj.received_at IS NULL) DESC, cj.rowid DESC LIMIT 1"
                    ") "
                    f"WHERE d.delivery_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                for (
                    delivery_id,
                    payload_sha,
                    cur_job_id,
                    cur_state,
                    cur_updated_at,
                    prior_job_id,
                    prior_state,
                    prior_updated_at,
                ) in rows:
                    if payload_sha != wanted[delivery_id]:
                        continue  # conflict: let enqueue_review raise/log
                    # A legacy reconcile id carries the head identity
                    # (repo/number/sha/prompt version) but no pass_mode;
                    # the sweep enqueues it as "single". The prior delivery
                    # job (any mode) or the head's CURRENT single-mode
                    # incarnation must be resurrectable, or the replay is
                    # a pure no-op (#2319/#2320 review). Considering another
                    # pass mode's incarnation here would diverge from
                    # enqueue_review and loop the sweep without resurrecting.
                    head_key = _parse_reconcile_head_key(delivery_id)
                    if head_key is not None:
                        repo_name, number, head_sha, prompt_version = head_key
                        if prior_job_id is not None and _reconcile_row_resurrectable(
                            conn, prior_job_id, prior_state, prior_updated_at, now
                        ):
                            continue
                        current_row = _current_head_job_row(
                            conn,
                            repo_name,
                            number,
                            head_sha,
                            prompt_version,
                            "single",
                        )
                        if current_row is not None and _reconcile_row_resurrectable(
                            conn,
                            current_row[0],
                            current_row[2],
                            current_row[3],
                            now,
                        ):
                            continue
                        if prior_job_id is not None or current_row is not None:
                            noops.add(delivery_id)
                        # No prior job and no current incarnation (pruned
                        # delivery row): stay out of the no-op set so
                        # enqueue_review still validates/records the head.
                        continue
                    job_id = cur_job_id
                    state = cur_state
                    updated_at = cur_updated_at
                    if job_id is None and prior_job_id is not None:
                        # Fallback for legacy/corrupt rows whose identity
                        # columns did not match the current-head lookup:
                        # preserve the prior job's own resurrection shape.
                        job_id = prior_job_id
                        state = prior_state
                        updated_at = prior_updated_at
                    if job_id is None or state is None:
                        # Missing/pruned prior job (including a digest
                        # reconcile id whose head identity cannot be read):
                        # stay OUT of the no-op set so the caller still
                        # calls enqueue_review, which has the head arguments
                        # and can resurrect a live single-mode incarnation.
                        continue
                    has_result = (
                        conn.execute(
                            "SELECT 1 FROM review_results WHERE job_id = ?",
                            (job_id,),
                        ).fetchone()
                        is not None
                    )
                    if state == "failed" and not has_result:
                        # Dead-letter shape enqueue_review resurrects.
                        continue
                    if state == "failed":
                        # Failed WITH a stored result: enqueue_review
                        # does not resurrect it (has_result gates
                        # resurrect), so the replay is a no-op.
                        noops.add(delivery_id)
                        continue
                    if (
                        state == "blocked"
                        and not has_result
                        and _aged_transient_block(conn, job_id, now, updated_at)
                    ):
                        continue  # #2031/#2101 aged transient resurrection
                    noops.add(delivery_id)
        return noops

    def head_scheduled_redo(self, repo: str, number: int, head_sha: str) -> int | None:
        """Next automatic redo generation for an open head, or None.

        The scheduled redo sweep re-checks open PR heads whose current
        review never posted a review (failed, blocked, or a completed
        review whose result never reached GitHub). A head with an active
        queued/processing job is left to the normal queue, and a head
        whose latest incarnation has a POSTED result is done (an older
        posted result from a prior incarnation is history, not the
        current review). A dry-run result is an intentional
        no-post outcome and an unresolved ``posting`` result may already
        have reached the git host, so neither is automatically retried.
        A blocked result is skipped whenever the worker classifies its
        reason as explicit-retry-only (#2101) — deterministic refusals,
        ambiguous/unresolved POSTs, and blocked rows with no stored
        reason — as is a blocked job with no stored result. Automatic
        redos share the #2254 per-head automatic-generation cap (three
        spawned incarnations across takeover and redo deliveries) with
        the dead-letter takeover path, so a poison head left dead-lettered
        at the cap is not re-armed; a completed-but-unposted result still
        gets at most one redo, while failed jobs can use any remaining
        automatic generations. The counts are stored durably in
        ``automatic_generation_attempts`` so retention pruning the delivery
        row cannot reset the cap. Every automatic retry uses a
        deterministic ``redo:`` delivery id so concurrent sweeps dedupe
        onto one job.
        """
        repo = self._validate_command(repo, number, require_number=True)
        if not isinstance(head_sha, str) or not _SHA_RE.fullmatch(head_sha):
            raise ValueError("head_sha must be a full SHA")
        head_sha = head_sha.lower()
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT 1 FROM review_jobs "
                "WHERE LOWER(repo) = ? AND number = ? AND LOWER(head_sha) = ? "
                "AND state IN ('queued', 'processing') LIMIT 1",
                (repo, number, head_sha),
            ).fetchone()
            if row is not None:
                return None
            latest = conn.execute(
                "SELECT j.state, r.state, r.reason "
                "FROM review_jobs j LEFT JOIN review_results r "
                "ON r.job_id = j.job_id "
                "WHERE LOWER(j.repo) = ? AND j.number = ? "
                "AND LOWER(j.head_sha) = ? "
                "ORDER BY j.rowid DESC LIMIT 1",
                (repo, number, head_sha),
            ).fetchone()
            if latest is None:
                return None
            latest_state, result_state, result_reason = latest
            if result_state == "posted":
                return None
            if result_state in {"dry_run", "posting"}:
                return None
            if result_state == "blocked" and stored_block_reason_ended(result_reason):
                return None
            elif latest_state == "blocked" and result_state is None:
                # A blocked job with no stored result is a deterministic
                # pre-save refusal or an unsafe spend state.
                return None
            generations = _count_generation_deliveries(
                conn,
                repo,
                number,
                head_sha,
                "single",
                ("takeover:%", "redo:%"),
            )
            redos = _count_generation_deliveries(
                conn, repo, number, head_sha, "single", ("redo:%",)
            )
        if generations >= MAX_AUTOMATIC_GENERATIONS:
            return None
        max_redos = 1 if latest_state == "complete" else 3
        if redos >= max_redos:
            return None
        return int(redos) + 1

    def has_other_prompt_version_jobs(
        self, repo: str, number: int, head_sha: str, prompt_version: str
    ) -> bool:
        """True when this head was actually reviewed under OTHER prompt versions (#1785).

        The reconciliation sweep uses this to skip heads already
        reviewed under an earlier prompt version: a routine
        PROMPT_VERSION bump must not turn the background sweep into a
        mass paid re-review of every open head. Only a job with a
        POSTED result counts as "already reviewed" (#2106): a
        blocked/failed/stranded old-version job (or a complete one
        whose result never posted) means nobody ever reviewed this
        head, so the sweep must still enqueue it under the current
        version. A head with a job at the current prompt_version is
        NOT skipped, so enqueue_review's normal dedupe/resurrection
        (e.g. #2031 aged-unsettled blocked jobs) still runs.

        Arguments are validated like every other reader (#2340): a bool
        or huge-int number, a non-SHA head or a non-str prompt_version
        used to bind silently (SQLite maps True to PR #1) or raise a raw
        OverflowError instead of the store's ValueError contract.
        """
        repo = self._validate_command(repo, number, require_number=True)
        if not isinstance(head_sha, str) or not _SHA_RE.fullmatch(head_sha):
            raise ValueError("head_sha must be a full SHA")
        head_sha = head_sha.lower()
        if not isinstance(prompt_version, str) or not prompt_version:
            raise ValueError("prompt_version must be a non-empty string")
        prompt_version = prompt_version.strip()
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT j.prompt_version, r.result_json FROM review_jobs j "
                "JOIN review_results r ON r.job_id = j.job_id "
                "WHERE j.repo = ? AND j.number = ? AND LOWER(j.head_sha) = ? "
                "AND r.state = 'posted' "
                "AND typeof(r.created_at) IN ('integer', 'real') "
                "AND r.created_at > -9e999 AND r.created_at < 9e999",
                (repo, number, head_sha),
            ).fetchall()
        versions = set()
        for job_version, result_json in rows:
            # #2403: the row may carry the PROMPT_VERSION sentinel while
            # the worker actually executed the configured version; the
            # stored result records the executed prompt_version. Fall
            # back to the job stamp for legacy results without it.
            result = _loads_result_json(result_json)
            executed = (
                result.get("prompt_version") if isinstance(result, dict) else None
            )
            if not isinstance(executed, str) or not executed:
                executed = job_version
            versions.add(executed)
        return bool(versions) and prompt_version not in versions

    def recent_posted_numbers(self, repo: str, *, limit: int) -> list[int]:
        """PR numbers of the repo's newest posted reviews (#1236)."""
        repo = self._validate_command(repo)
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 0 < limit <= _SQLITE_INT64_MAX
        ):
            raise ValueError("limit must be a positive integer")
        walk_limit = 256
        with closing(self._connect()) as conn:
            if limit < walk_limit:
                # CROSS JOIN keeps the indexed result scan outermost: the cap
                # counts all repos, including rows skipped for this repo.
                rows = conn.execute(
                    "SELECT r.created_at, j.number, j.repo FROM review_results r "
                    "CROSS JOIN review_jobs j ON j.job_id = r.job_id "
                    "WHERE r.state = 'posted' "
                    "AND typeof(r.created_at) IN ('integer', 'real') "
                    "AND r.created_at > -9e999 AND r.created_at < 9e999 "
                    "ORDER BY r.created_at DESC LIMIT ?",
                    (walk_limit,),
                )
                newest: dict[int, float] = {}
                cutoff: float | None = None
                scanned = 0
                for created_at, number, result_repo in rows:
                    scanned += 1
                    # Corrupt timestamps (TEXT/BLOB/non-finite) cannot
                    # be compared or negated for the sort (#1969);
                    # skip them instead of crashing the walk.
                    timestamp = _json_number(created_at)
                    if timestamp is None:
                        continue
                    # #2356: a corrupt TEXT number row (SQLite CHECK
                    # 'abc' > 0 is true) must not enter `newest` — the
                    # sort's tie-breaker compares numbers and raised a
                    # raw TypeError against the int keys.
                    number = _json_number(number)
                    if not isinstance(number, int) or number <= 0:
                        continue
                    # Finish the full timestamp cohort before picking ties.
                    if cutoff is not None and timestamp < cutoff:
                        window_complete = True
                        break
                    if result_repo == repo and number not in newest:
                        newest[number] = timestamp
                        if len(newest) == limit:
                            cutoff = timestamp
                else:
                    # At the cap, we may have missed either a PR or a tie.
                    window_complete = scanned < walk_limit
                if window_complete:
                    return sorted(newest, key=lambda n: (-newest[n], n))[:limit]

            rows = conn.execute(
                "SELECT j.number FROM review_results r "
                "JOIN review_jobs j ON j.job_id = r.job_id "
                "WHERE j.repo = ? AND r.state = 'posted' "
                "AND typeof(r.created_at) IN ('integer', 'real') "
                "AND r.created_at > -9e999 AND r.created_at < 9e999 "
                # #2356: corrupt TEXT numbers are excluded IN the query,
                # so the LIMIT counts valid rows only (filtering after
                # the LIMIT silently shrank the result set).
                "AND typeof(j.number) = 'integer' AND j.number > 0 "
                "GROUP BY j.number ORDER BY MAX(r.created_at) DESC, j.number LIMIT ?",
                (repo, limit),
            ).fetchall()
        return [row[0] for row in rows]

    def previous_review_result(
        self, repo: str, number: int, *, exclude_head_sha: str
    ) -> dict | None:
        """Newest POSTED stored result for a PR from a DIFFERENT head (#21).

        Returns {"head_sha": ..., "result": {...}} or None. Used on
        re-review to diff new findings against the prior head's.
        Only `posted` rows qualify: blocked/dry-run results were never
        delivered, so treating them as the prior review would invent
        phantom "addressed" findings for reviews nobody saw (#79) —
        and would shadow the last review that actually posted.
        """
        repo = self._validate_command(repo, number, require_number=True)
        if not isinstance(exclude_head_sha, str) or not _SHA_RE.fullmatch(
            exclude_head_sha
        ):
            raise ValueError("exclude_head_sha must be a 40- or 64-character hex SHA")
        exclude_head_sha = exclude_head_sha.lower()
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT r.result_json, j.head_sha FROM review_results r "
                "JOIN review_jobs j ON j.job_id = r.job_id "
                "WHERE j.repo = ? AND j.number = ? AND LOWER(j.head_sha) != ? "
                "AND r.state = 'posted' "
                # #400: newest POSTED, same ordering/guards as
                # latest_review_comments.
                "AND typeof(r.updated_at) IN ('integer', 'real') "
                "AND r.updated_at > -9e999 AND r.updated_at < 9e999 "
                "AND typeof(r.created_at) IN ('integer', 'real') "
                "AND r.created_at > -9e999 AND r.created_at < 9e999 "
                "ORDER BY r.updated_at DESC, r.created_at DESC LIMIT 1",
                (repo, number, exclude_head_sha),
            ).fetchone()
        if row is None:
            return None
        result = _loads_result_json(row[0])
        if not isinstance(result, dict):
            return None
        return {"head_sha": row[1], "result": result}

    def record_feedback(
        self,
        *,
        repo: str,
        number: int,
        comment_id: int,
        sentiment: str,
        reaction_count: int,
        finding_key: str = "",
        path: str = "",
        finding_title: str = "",
        now: float | None = None,
    ) -> None:
        """Upsert one comment's 👍/👎 reaction count (polled, mutable).

        `finding_key`/`path`/`finding_title` identify the finding kind
        across PRs (issue #18) so signal aggregates per finding, not
        just per GitHub comment.
        """
        self._ensure_writable()
        repo = self._validate_command(repo, number, require_number=True)
        if not isinstance(sentiment, str) or sentiment not in {
            "positive",
            "negative",
        }:
            # #1380: unhashable sentiment raised raw TypeError.
            raise ValueError("sentiment must be positive or negative")
        if (
            isinstance(comment_id, bool)
            or not isinstance(comment_id, int)
            or not 0 < comment_id <= _SQLITE_INT64_MAX
        ):
            raise ValueError("comment_id must be a positive integer")
        if (
            isinstance(reaction_count, bool)
            or not isinstance(reaction_count, int)
            or not 0 <= reaction_count <= _SQLITE_INT64_MAX
        ):
            raise ValueError("reaction_count must be a non-negative integer")
        for value, cap, name in (
            (finding_key, 64, "finding_key"),
            (path, 500, "path"),
            (finding_title, 300, "finding_title"),
        ):
            if not isinstance(value, str) or len(value) > cap:
                raise ValueError(f"feedback {name} is invalid")
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO comment_feedback "
                "(repo, number, comment_id, sentiment, reaction_count, updated_at, "
                "finding_key, path, finding_title) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(repo, number, comment_id, sentiment) DO UPDATE SET "
                "reaction_count = excluded.reaction_count, "
                "updated_at = excluded.updated_at, "
                "finding_key = excluded.finding_key, "
                "path = excluded.path, "
                "finding_title = excluded.finding_title "
                # #796: a stale poll arriving late must not overwrite a
                # fresher count/updated_at row.
                "WHERE excluded.updated_at >= comment_feedback.updated_at",
                (
                    repo,
                    number,
                    comment_id,
                    sentiment,
                    reaction_count,
                    _command_now(now),
                    finding_key,
                    path,
                    finding_title,
                ),
            )
            conn.commit()

    def review_metrics(self, *, since: float | None = None) -> dict:
        """Read-only delivery aggregates over the ledger (#24).

        Per-repo job/review/finding counts and charged cost, global
        findings-by-severity, and a per-day series (UTC) of jobs,
        findings, and charged cost. Findings are counted from POSTED
        results only (matching finding_clusters): dry-run never reached
        the git host and ready/blocked results may be superseded or
        never delivered, so counting them would mix unlike populations
        (#142). Severity is parsed from stored comment bodies
        (`**[severity/category] Title**`); anything unparseable counts
        as "unknown".         `since` bounds jobs to [since, now]: without the upper bound a
        future-dated row would count in every trailing window (#990).
        """
        _now = time.time()
        if since is not None and (
            isinstance(since, bool)
            or not isinstance(since, (int, float))
            or not _is_finite(since)
        ):
            raise ValueError("since must be a finite epoch timestamp")
        # #855: bind as float so int >= 2^63 (finite-checked above)
        # cannot overflow the int64 bind; huge ints that overflow
        # float() are already rejected by _is_finite (OverflowError
        # -> False), so this conversion cannot raise here.
        since_value = float(since) if since is not None else None
        severity_re = re.compile(r"^\*\*\[(blocker|major|minor|nit)/")
        with closing(self._connect()) as conn:
            # #399: one read transaction, so that both SELECTs see the same
            # snapshot; closing the connection ends it.
            conn.execute("BEGIN")
            # #462: iterate the cursors: fetchall() held every posted
            # result_json in memory at once.
            job_rows = conn.execute(
                "SELECT j.repo, j.state, j.created_at, r.state, r.result_json "
                "FROM review_jobs j LEFT JOIN review_results r ON r.job_id = j.job_id "
                "WHERE (? IS NULL OR (j.created_at >= ? AND j.created_at <= ?)) "
                "ORDER BY j.created_at",
                (since_value, since_value, _now),
            )
            repos: dict[str, dict] = {}
            daily: dict[str, dict] = {}
            findings_by_severity = {
                "blocker": 0,
                "major": 0,
                "minor": 0,
                "nit": 0,
                "unknown": 0,
            }

            jobs_by_state: dict[str, int] = {}
            total_jobs = 0
            for repo_name, job_state, created_at, result_state, result_json in job_rows:
                total_jobs += 1
                # #1463: a BLOB-typed repo is unusable for the per-repo
                # breakdown (JSON TypeError, CSV literal b'...' corruption,
                # mixed sort TypeError); it still contributes to the global
                # aggregates and per-day series.
                repo_ok = isinstance(repo_name, str)
                jobs_by_state[job_state] = jobs_by_state.get(job_state, 0) + 1
                repo_entry = (
                    repos.setdefault(
                        repo_name,
                        {
                            "repo": repo_name,
                            "jobs": 0,
                            "completed": 0,
                            "posted_reviews": 0,
                            "findings_total": 0,
                            "findings_by_severity": {
                                "blocker": 0,
                                "major": 0,
                                "minor": 0,
                                "nit": 0,
                                "unknown": 0,
                            },
                            "cost_usd": "0",
                        },
                    )
                    if repo_ok
                    else None
                )
                if repo_entry is not None:
                    repo_entry["jobs"] += 1
                    if job_state == "complete":
                        repo_entry["completed"] += 1
                    if result_state == "posted":
                        repo_entry["posted_reviews"] += 1
                day = _metrics_day(created_at)
                day_entry = daily.setdefault(
                    day, {"day": day, "jobs": 0, "findings": 0, "cost_usd": "0"}
                )
                day_entry["jobs"] += 1
                if result_state == "posted" and result_json:
                    result = _loads_result_json(result_json)
                    comments = (
                        result.get("comments") if isinstance(result, dict) else None
                    )
                    if isinstance(comments, list):
                        for comment in comments:
                            if not isinstance(comment, dict):
                                continue
                            body = (
                                comment.get("body")
                                if isinstance(comment.get("body"), str)
                                else ""
                            )
                            match = severity_re.match(body)
                            severity = match.group(1) if match else "unknown"
                            findings_by_severity[severity] += 1
                            if repo_entry is not None:
                                repo_entry["findings_by_severity"][severity] += 1
                                repo_entry["findings_total"] += 1
                            day_entry["findings"] += 1
            cost_rows = conn.execute(
                "SELECT j.repo, j.created_at, a.actual_usd "
                "FROM spend_attempts a JOIN review_jobs j ON j.job_id = a.job_id "
                "WHERE a.state IN ('settled', 'breach') "
                "AND a.actual_usd IS NOT NULL "
                "AND (? IS NULL OR (j.created_at >= ? AND j.created_at <= ?))",
                (since_value, since_value, _now),
            )
            with localcontext() as ctx:
                ctx.prec = 50
                total_cost = Decimal("0")
                for repo_name, created_at, actual in cost_rows:
                    # Canonical settled amounts are _money_text output:
                    # finite, non-negative, plain decimal text (#992).
                    if (
                        not isinstance(actual, str)
                        or actual != actual.strip()
                        or "_" in actual
                    ):
                        continue
                    try:
                        amount = Decimal(actual)
                    except InvalidOperation:
                        continue
                    if (
                        not amount.is_finite()
                        or amount.is_signed()
                        or amount >= _MAX_SANE_STORED_USD
                    ):
                        continue
                    # #1462: require canonical writer text (_money_text output,
                    # a pure `format(value, "f")` with no quantisation — so
                    # `0.00`/`0.20` round-trip exactly; Pascal #1462 review)
                    # so exponent/plus/leading-dot/zero-padded spellings
                    # (1e2, +1.50, .5, 00.50) never silently skew settled totals.
                    # Bound the exponent BEFORE formatting (Pascal review):
                    # _money_text expands the full fixed-point form, so a
                    # finite, unsigned '1e-999999999' below _MAX_SANE_STORED_USD
                    # would materialise a ~1GB string here before the equality
                    # check rejected it.
                    if amount.adjusted() < -1000 or _money_text(amount) != actual:
                        continue
                    # #1390: a finite but exponent-huge amount (1e10000000)
                    # passed the #992 shape checks then overflowed the
                    # accumulation (decimal.Overflow / TypeError) and killed
                    # the whole metrics read. Bound the magnitude.
                    if amount != 0 and amount.adjusted() > 308:
                        continue
                    total_cost += amount
                    # #1463: non-str repo rows still count toward the global
                    # and per-day totals; only per-repo attribution skips.
                    if isinstance(repo_name, str) and repo_name in repos:
                        repos[repo_name]["cost_usd"] = str(
                            Decimal(repos[repo_name]["cost_usd"]) + amount
                        )
                    day = _metrics_day(created_at)
                    day_entry = daily.setdefault(
                        day, {"day": day, "jobs": 0, "findings": 0, "cost_usd": "0"}
                    )
                    day_entry["cost_usd"] = str(Decimal(day_entry["cost_usd"]) + amount)
                cost_total_text = str(total_cost)
        return {
            "jobs_by_state": jobs_by_state,
            "total_jobs": total_jobs,
            "posted_reviews": sum(r["posted_reviews"] for r in repos.values()),
            "findings_by_severity": findings_by_severity,
            "findings_total": sum(findings_by_severity.values()),
            "cost_usd_total": cost_total_text,
            "repos": sorted(repos.values(), key=lambda r: (-r["jobs"], r["repo"])),
            "daily": [daily[day] for day in sorted(daily)],
        }

    def finding_clusters(
        self, *, repo: str | None = None, min_occurrences: int = 3, limit: int = 20
    ) -> list[dict]:
        """Repeated-finding clusters from POSTED reviews, for draft rules (#26).

        Groups stored comments by (repo, path, normalized title);
        a cluster qualifies at >= min_occurrences findings across
        posted results. Severity is the modal severity (ties resolve
        blocker > major > minor > nit). Drafts only — nothing here
        enables a rule; a human imports the generated files.
        """
        if (
            isinstance(min_occurrences, bool)
            or not isinstance(min_occurrences, int)
            or min_occurrences <= 0
        ):
            raise ValueError("min_occurrences must be a positive integer")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if repo is not None:
            repo = self._validate_command(repo)
        with closing(self._connect()) as conn:
            # #462: iterate the cursor instead of holding every result_json.
            rows = conn.execute(
                "SELECT j.repo, j.job_id, j.created_at, r.result_json "
                "FROM review_results r JOIN review_jobs j ON j.job_id = r.job_id "
                "WHERE r.state = 'posted' AND (? IS NULL OR j.repo = ?) "
                "ORDER BY j.created_at",
                (repo, repo),
            )
            clusters: dict[tuple[str, str, str], dict] = {}
            severity_rank = {"blocker": 0, "major": 1, "minor": 2, "nit": 3}
            for repo_name, job_id, raw_created_at, result_json in rows:
                # #1387: normalize per-row created_at before comparing —
                # a legacy/corrupt TEXT (or non-finite) timestamp crashed
                # the >= comparison with raw TypeError and leaked a text
                # last_seen. Unusable timestamps count as epoch 0.
                try:
                    created_at = float(raw_created_at)
                except (TypeError, ValueError, OverflowError):
                    created_at = 0.0
                if not _is_finite(created_at):
                    created_at = 0.0
                result = _loads_result_json(result_json)
                if not isinstance(result, dict):
                    continue
                comments = result.get("comments") if isinstance(result, dict) else None
                if not isinstance(comments, list):
                    continue
                for comment in comments:
                    if not isinstance(comment, dict):
                        continue
                    path = comment.get("path")
                    body = comment.get("body")
                    if (
                        not isinstance(path, str)
                        or not path
                        or not isinstance(body, str)
                    ):
                        continue
                    # Shared finding-line parse (#991): don't split on the
                    # first line (titles may contain newlines/form-feeds
                    # before the closing **). The category is read up to the
                    # first ] and the closing ** must end the title block
                    # (next line is blank or end-of-text, with only inline
                    # whitespace allowed after **), so a ] or ** inside the
                    # title itself does not truncate it. A ] *inside* the
                    # category is unrecoverable for the reader — that half
                    # is fixed at the emitter (#991/#212): build_inline_comments
                    # strips ] from the category it writes.
                    header = parse_finding_header(body)
                    if header is None:
                        continue
                    severity, title = header
                    normalized = " ".join(title.lower().split())
                    key = (repo_name, path, normalized)
                    cluster = clusters.setdefault(
                        key,
                        {
                            "repo": repo_name,
                            "path": path,
                            "title": title,
                            "occurrences": 0,
                            "jobs": set(),
                            "severities": {},
                            "last_seen": created_at,
                            "last_line": comment.get("line")
                            if isinstance(comment.get("line"), int)
                            and not isinstance(comment.get("line"), bool)
                            and comment.get("line", 0) > 0
                            else 0,
                        },
                    )
                    cluster["occurrences"] += 1
                    cluster["jobs"].add(job_id)
                    cluster["severities"][severity] = (
                        cluster["severities"].get(severity, 0) + 1
                    )
                    if created_at >= cluster["last_seen"]:
                        cluster["last_seen"] = created_at
                        _line = comment.get("line")
                        if (
                            isinstance(_line, int)
                            and not isinstance(_line, bool)
                            and _line > 0
                        ):
                            cluster["last_line"] = _line
        ranked = []
        for cluster in clusters.values():
            if cluster["occurrences"] < min_occurrences:
                continue
            modal = min(
                cluster["severities"].items(),
                key=lambda item: (-item[1], severity_rank.get(item[0], 99)),
            )[0]
            ranked.append(
                {
                    "repo": cluster["repo"],
                    "path": cluster["path"],
                    "title": cluster["title"],
                    "severity": modal,
                    "occurrences": cluster["occurrences"],
                    "reviews": len(cluster["jobs"]),
                    "last_seen": cluster["last_seen"],
                    "last_line": cluster["last_line"],
                }
            )
        ranked.sort(key=lambda c: (-c["occurrences"], c["repo"], c["path"], c["title"]))
        return ranked[:limit]

    def record_worker_heartbeat(
        self, worker_id: str, *, now: float | None = None
    ) -> None:
        """Record a worker liveness tick (#568, #672).

        Upserted per worker id; the freshest row across workers is the
        pipeline's liveness signal. Ids are stripped and bounded (no
        control characters) so padding/newline/oversized variants
        cannot accumulate separate rows, and `now` must be a real
        finite number — bool/str/non-finite values are refused instead
        of coercing (`True` -> 1.0, `"1000"` -> 1000.0) so a corrupt
        tick can never masquerade as fresh.
        """
        self._ensure_writable()
        if not isinstance(worker_id, str):
            raise ValueError("worker_id is required")
        normalized = worker_id.strip()
        if not normalized:
            raise ValueError("worker_id is required")
        if len(normalized) > _WORKER_ID_MAX_CHARS or any(
            ord(ch) < 0x20 or ord(ch) == 0x7F for ch in normalized
        ):
            raise ValueError("worker_id is invalid")
        if now is None:
            current = time.time()
        else:
            if isinstance(now, bool) or not isinstance(now, (int, float)):
                raise ValueError("heartbeat time must be a real number")
            current = _to_float(now)
        if not _is_finite(current):
            raise ValueError("heartbeat time must be finite")
        with closing(self._connect()) as conn:
            conn.execute(
                # #2447: only a finite numeric stored value may win the
                # monotonic max — SQLite's MAX sorts TEXT above REAL, so
                # a corrupt 'abc' (or +inf) row previously survived every
                # fresh tick and kept worker_liveness crashing. Anything
                # non-numeric/non-finite is replaced by the fresh tick.
                "INSERT INTO worker_heartbeats (worker_id, last_seen) VALUES (?, ?) "
                "ON CONFLICT(worker_id) DO UPDATE SET "
                # Explicit finiteness guard (#2447 review): the old
                # 9e999 literal only worked through REAL-literal
                # overflow to Infinity, so spell out the finite range
                # (and the NaN self-comparison) instead.
                "last_seen = CASE "
                "WHEN typeof(last_seen) IN ('integer', 'real') "
                "AND last_seen = last_seen "
                "AND last_seen > -1e308 AND last_seen < 1e308 "
                "AND last_seen > excluded.last_seen "
                "THEN last_seen ELSE excluded.last_seen END",
                (normalized, current),
            )
            conn.commit()

    def pending_status_posted(self, job_id: str) -> bool:
        """True when this job's pending commit status was recorded posted (#2448)."""
        if not isinstance(job_id, str) or not job_id:
            return False
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT 1 FROM review_job_pending_status WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return row is not None

    def record_pending_status_posted(
        self, job_id: str, *, now: float | None = None
    ) -> None:
        """Record that this job's pending commit status was posted (#2448)."""
        self._ensure_writable()
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id is required")
        current = time.time() if now is None else _to_float(now)
        if not _is_finite(current):
            raise ValueError("status time must be finite")
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO review_job_pending_status (job_id, posted_at) "
                "VALUES (?, ?) ON CONFLICT(job_id) DO UPDATE SET "
                "posted_at = excluded.posted_at",
                (job_id, current),
            )
            conn.commit()

    def worker_liveness(self, *, now: float | None = None) -> dict:
        """Freshest worker heartbeat and its age (#568, #672).

        `worker_alive` is True iff some worker ticked within
        WORKER_HEARTBEAT_STALE_AFTER_S. With no heartbeat ever
        recorded, age/last_seen are None and the worker reads dead —
        a never-started worker must not look healthy.

        Rows dated further ahead than that same window (a backward clock
        step or a corrupt tick) are ignored: taking MAX(last_seen) at face value let one
        far-future tick make a genuinely dead worker read alive
        indefinitely.
        """
        if now is None:
            current = time.time()
        else:
            if isinstance(now, bool) or not isinstance(now, (int, float)):
                raise ValueError("liveness time must be a real number")
            current = _to_float(now)
        if not _is_finite(current):
            raise ValueError("liveness time must be finite")
        # #1389: legacy/corrupt rows can hold non-numeric or non-finite
        # last_seen. MAX() returned the TEXT row (raw ValueError from
        # float()) and inf read alive-forever with invalid JSON Infinity.
        # Consider only finite numeric values; none valid reads dead.
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT last_seen FROM worker_heartbeats").fetchall()
        numeric: list[float] = []
        for (value,) in rows:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                if not isinstance(value, str):
                    continue
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            # A future-dated row (clock step, corrupt tick) must not make a
            # dead worker read alive; slight clock skew still counts as now.
            if (
                _is_finite(number)
                and number <= current + WORKER_HEARTBEAT_STALE_AFTER_S
            ):
                numeric.append(min(number, current))
        if not numeric:
            return {
                "worker_alive": False,
                "worker_last_seen_at": None,
                "worker_last_seen_age_s": None,
            }
        last_seen = max(numeric)
        age = current - last_seen
        return {
            "worker_alive": age <= WORKER_HEARTBEAT_STALE_AFTER_S,
            "worker_last_seen_at": last_seen,
            "worker_last_seen_age_s": age,
        }

    def job_state_counts(self) -> dict[str, int]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT state, COUNT(*) FROM review_jobs GROUP BY state"
            ).fetchall()
        return {_coerce_text(state): count for state, count in rows}

    def recent_jobs(
        self, *, limit: int = 20, comments_limit: int | None = None
    ) -> list[dict]:
        """Newest jobs with their stored review comments, for history (#76).

        comments_limit caps the returned comments list at parse time
        (#945): the count is taken from the full parsed list first, so
        comments_count stays the true total while only the capped
        prefix is returned — the dashboard previously paid to build
        every comment just to truncate to 10 in the handler.
        """
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 0 < limit <= _SQLITE_INT64_MAX
        ):
            raise ValueError("limit must be a positive integer")
        if comments_limit is not None and (
            isinstance(comments_limit, bool)
            or not isinstance(comments_limit, int)
            or not 0 <= comments_limit <= _SQLITE_INT64_MAX
        ):
            raise ValueError("comments_limit must be a non-negative integer or None")
        with closing(self._connect()) as conn:
            # #1643: a TEXT column holding invalid UTF-8 raised
            # OperationalError during fetchall and dropped the history
            # request. Decode-replace on this read connection; BLOB
            # values are coerced below (they arrive as bytes).
            conn.text_factory = lambda raw: raw.decode("utf-8", "replace")
            rows = conn.execute(
                "SELECT j.job_id, j.repo, j.number, j.head_sha, j.state, "
                "j.prompt_version, j.pass_mode, j.attempt_count, "
                "j.created_at, j.updated_at, r.result_json, r.state "
                "FROM review_jobs j LEFT JOIN review_results r "
                "ON r.job_id = j.job_id "
                "ORDER BY j.created_at DESC, j.job_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        jobs = []
        for row in rows:
            comments: list[dict] = []
            comments_count = 0
            verify_failed = False
            verify_skipped = False
            recorded_pass_mode = None
            raw_result_json = _coerce_text(row[10])
            if raw_result_json:
                result = _loads_result_json(raw_result_json)
                raw = result.get("comments") if isinstance(result, dict) else None
                # #1677: surface the worker-recorded verify_failed flag
                # so a silently broken verifier is visible in the
                # operator UI instead of stripped at presentation.
                if isinstance(result, dict):
                    verify_failed = bool(result.get("verify_failed"))
                    # #1775: sibling of #1677's verify_failed surfacing.
                    verify_skipped = bool(result.get("verify_skipped"))
                    # #445: the worker records the executed pass mode in
                    # the result; the job column may only hold the
                    # enqueue sentinel ("single") on legacy/shared rows.
                    recorded_pass_mode = result.get("pass_mode")
                if isinstance(raw, list):
                    parsed = [c for c in raw if isinstance(c, dict)]
                    total = len(parsed)
                    selected = (
                        parsed if comments_limit is None else parsed[:comments_limit]
                    )
                    comments = [_history_comment(c) for c in selected]
                    comments_count = total
            jobs.append(
                {
                    "job_id": _coerce_text(row[0]),
                    "repo": _coerce_text(row[1]),
                    "number": _json_number(row[2]),
                    "head_sha": _coerce_text(row[3]),
                    "state": _coerce_text(row[4]),
                    "prompt_version": _coerce_text(row[5]),
                    "pass_mode": (
                        recorded_pass_mode
                        if isinstance(recorded_pass_mode, str)
                        and recorded_pass_mode in KNOWN_PASS_MODES
                        else _coerce_text(row[6])
                    ),
                    "attempt_count": _json_number(row[7]),
                    "created_at": _json_number(row[8]),
                    "updated_at": _json_number(row[9]),
                    "comments_count": comments_count if raw_result_json else 0,
                    "comments": comments,
                    "result_state": _coerce_text(row[11]),
                    "verify_failed": verify_failed,
                    "verify_skipped": verify_skipped,
                }
            )
        return jobs

    def feedback_memory(
        self, repo: str, *, min_total: int = 3, limit: int = 10
    ) -> list[dict]:
        """Per-finding 👍/👎 aggregates for one repo (the memory window).

        Only findings with an identity (`finding_key`) and at least
        `min_total` reactions across all PRs are returned, strongest
        signal first. Rows without a finding identity (recorded before
        #18) never enter the prompt.
        """
        repo = self._validate_command(repo)
        if (
            isinstance(min_total, bool)
            or not isinstance(min_total, int)
            or not 0 < min_total <= _SQLITE_INT64_MAX
        ):
            raise ValueError("min_total must be a positive integer")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 0 < limit <= _SQLITE_INT64_MAX
        ):
            raise ValueError("limit must be a positive integer")
        with closing(self._connect()) as conn:
            # #1391: two individually-valid int64 counts for one key
            # overflow SUM(reaction_count) with OperationalError, wiping
            # all feedback memory for the repo. Cap each row's
            # contribution at _FEEDBACK_COUNT_CAP before aggregating so
            # existing poison rows also stay bounded and the result is a
            # plain int.
            cap = self._FEEDBACK_COUNT_CAP
            rows = conn.execute(
                "WITH rows AS ("
                "SELECT finding_key, path, finding_title, "
                "SUM(CASE WHEN sentiment = 'positive' THEN rc ELSE 0 END) "
                "OVER (PARTITION BY finding_key) AS positive, "
                "SUM(CASE WHEN sentiment = 'negative' THEN rc ELSE 0 END) "
                "OVER (PARTITION BY finding_key) AS negative, "
                "ROW_NUMBER() OVER ("
                "PARTITION BY finding_key "
                "ORDER BY updated_at DESC, comment_id DESC, sentiment"
                ") AS rn "
                "FROM ("
                "SELECT finding_key, path, finding_title, sentiment, comment_id, "
                "updated_at, MIN(MAX(reaction_count, -?), ?) AS rc "
                "FROM comment_feedback "
                "WHERE repo = ? AND finding_key != ''"
                ")) "
                "SELECT finding_key, path, finding_title, positive, negative "
                "FROM rows "
                "WHERE rn = 1 "
                "AND positive + negative >= ? "
                # Equal positive/negative counts carry no net signal;
                # drop them before LIMIT so contested findings cannot
                # crowd clear-signal ones out of the memory window
                # (#1823). Strongest net signal first, then volume.
                "AND positive <> negative "
                "ORDER BY ABS(positive - negative) DESC, "
                "positive + negative DESC, finding_key "
                "LIMIT ?",
                (cap, cap, repo, min_total, limit),
            ).fetchall()
        keys = ("finding_key", "path", "finding_title", "positive", "negative")
        return [dict(zip(keys, row)) for row in rows]
