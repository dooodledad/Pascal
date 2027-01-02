"""Durable asynchronous worker for GitHub review deliveries."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError

from engine.gate import file_path_key, moved_anchor, path_skipped
from engine.config import (
    is_strict_decimal,
    is_strict_int,
    KNOWN_PASS_MODES,
    KNOWN_PROMPT_VERSIONS,
    Settings,
    configure_logging,
    load_dotenv,
    log_file,
)
from engine.prompt import EXPERTS_PROMPT_VERSION, PROMPT_VERSION, _utf8_len
from engine.safe_repr import log_safe
from engine.reviewer import UnparseableReviewError, review_pr
from .finding_text import parse_finding_header, strip_finding_header
from engine.linked_issues import fetch_linked_issues, parse_linked_issue_refs
from engine.rules import (
    effective_settings,
    fetch_repo_config,
    fetch_repo_rules,
    rules_for_files,
)

from engine.budget import (
    ReviewBudget,
    RpcBudgetExceeded,
    SpendAttemptUnsettled,
    SpendBreachError,
)
from . import restore_child_signal_dispositions
from .github import GitHubApp
from .gitlab import GitLabClient
from .platform import DeliveryClient, PageBoundExceeded
from .webhook import _configured_app_slug, _valid_app_slug, allowed_installations
from engine.providers import OverBudgetError, UnpriceableRoute
from .review_payload import build_inline_comments
from .store import (
    _SHA_RE,
    MAX_AUTOMATIC_GENERATIONS,
    MAX_LEASE_SECONDS,
    RESURRECTION_ORPHAN_MIN_AGE_S,
    BudgetExceeded,
    DeadLetter,
    DeliveryStore,
    JobClaim,
    SpendError,
    SpendSettlementConflict,
    StoreCorruptionError,
    UNPARSEABLE_OUTPUT_REASON,
    WALHeaderInvalidError,
    reason_ended,
    stored_block_reason_ended,
)

logger = logging.getLogger(__name__)


def _reason_ended(reason) -> bool:
    """True when a block reason means "a fresh review changes nothing"."""
    return reason_ended(reason)


# Clean-PR LGTM markers interpolate the repo path; GitLab paths are not
# length-capped (#1561). Keep the readable marker while it fits under the
# historical 256-char store bound, else hash the repo segment into a
# deterministic, head-stable short form the store and the workflow gate
# both accept.
_LGTM_MARKER_READABLE_MAX = 256


def _lgtm_marker(repo: str, number: int, head_sha: str) -> str:
    """Deterministic clean-review marker for one head (#1561)."""
    marker = f"<!-- pascal:lgtm:{repo}#{number}:{head_sha} -->"
    if len(marker) <= _LGTM_MARKER_READABLE_MAX:
        return marker
    digest = hashlib.sha256(repo.encode("utf-8")).hexdigest()
    return f"<!-- pascal:lgtm:sha256-{digest}#{number}:{head_sha} -->"


def _follow_from(
    claim,
    *,
    now_override: float | None = None,
    first_seen: float | None = None,
    ramp: bool = True,
    origin: str = "leash",
) -> dict:
    """The takeover identity of a head (a JobClaim or a DeadLetter).

    ``first_seen`` is the instant a takeover is ramp-held from; a
    dead-letter always takes one so its abandoned money can age first.
    ``ramp=False`` means nothing of the head can still be billed, so its
    replacement is claimable at once (stamped with
    :data:`_NO_TAKEOVER_RAMP`).

    ``origin`` names the path that spawned the takeover (leash, hold,
    dead_letter): the generation cap is counted per origin (#2254 Pascal
    review), so legitimate leash-driven takeovers never consume a
    dead-letter requeue's budget.
    """
    pass_mode = getattr(claim, "pass_mode", "single")
    if first_seen is None and now_override is not None:
        first_seen = now_override
    return {
        "repo": claim.repo,
        "number": claim.number,
        "head_sha": claim.head_sha,
        "installation_id": claim.installation_id,
        "pass_mode": pass_mode,
        "allow_draft": bool(getattr(claim, "allow_draft", False)),
        "first_seen": first_seen,
        "ramp": ramp,
        "origin": origin,
        # #2101 (Pascal review): the retired incarnation's job id is
        # the per-incarnation nonce that keeps each takeover a distinct
        # delivery — a stable id would make a second takeover of the
        # same head dedupe onto the first and strand it — while a
        # retry of THIS follow-up (the enqueue rolled back) still
        # dedupes on the same id.
        "nonce": claim.job_id,
    }


def _takeover_delivery_id(follow: dict) -> str:
    """Stable within one follow-up, distinct across incarnations (#2101).

    The store rejects a delivery id over 128 chars, which a readable
    takeover id reaches for any long repo name or a SHA-256 head (#2181):
    _enqueue_follow_up retried the same over-long id every tick and the
    head was stranded. Mirror #1786: keep the readable id when it fits,
    else digest the same identity (stable within one follow-up because the
    nonce is the retired incarnation's job id)."""
    origin = follow.get("origin") or "leash"
    delivery_id = (
        f"takeover:{origin}:{follow['repo']}#{follow['number']}:"
        f"{follow['head_sha']}:{follow['nonce']}"
    )
    if len(delivery_id) <= 128:
        return delivery_id
    seed = (
        f"{origin}:{follow['repo']}#{follow['number']}:"
        f"{follow['head_sha']}:{follow['nonce']}"
    )
    return f"takeover:{origin}:{hashlib.sha256(seed.encode('utf-8')).hexdigest()}"


def _redo_delivery_id(repo: str, number: int, head_sha: str, attempt: int) -> str:
    """Deterministic delivery id for one scheduled redo generation."""
    repo = repo.lower()
    head_sha = head_sha.lower()
    readable = f"redo:{repo}#{number}:{head_sha}:{attempt}"
    if len(readable) <= 128:
        return readable
    seed = f"{repo}#{number}:{head_sha}:{attempt}"
    return f"redo:{hashlib.sha256(seed.encode('utf-8')).hexdigest()}"


# #2254/#3191: per-head cap on spawned automatic incarnations (takeover
# and scheduled redo). A poison head that keeps failing dead-letters, and
# each fresh incarnation resets attempt_count to 0; without one shared cap
# the chain is unbounded and defeats max_attempts. Three generations
# (matching the default max_attempts per incarnation) leaves the head
# dead-lettered until a new push or explicit @pascal review.
_MAX_TAKEOVER_GENERATIONS = MAX_AUTOMATIC_GENERATIONS


# #1609: how many times a terminal status intent may fail to post before
# the outbox drops it (e.g. the installation lacks status permission).
_MAX_TERMINAL_STATUS_ATTEMPTS = 5


# Floor for the total lease-age cap in _renew_lease_loop: renewal never
# extends a claim beyond max(4 * lease_seconds, this) total (#67 review).
_MAX_TOTAL_LEASE_S = 3600.0


def _describe(exc: BaseException) -> str:
    """Type, HTTP status and our raise site. No message: it may carry PR data."""
    parts = [type(exc).__name__]
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        parts.append(f"status={status}")
    ours = [
        frame
        for frame in traceback.extract_tb(exc.__traceback__)
        if Path(frame.filename).parent.name in ("delivery", "engine")
    ]
    if ours:
        parts.append(f"at {Path(ours[-1].filename).name}:{ours[-1].lineno}")
    return " ".join(parts)


_DEFAULT_LEASE_S = 1800.0
# #1219: seconds to wait before retrying a failed attempt, by attempt
# number. The long lease is right for a worker that died, but a live
# worker that knows an attempt failed should not leave the job
# unclaimable for the full lease.
_RETRY_DELAYS_S = (60.0, 300.0, 900.0, 1800.0)
# #490: a reclaim that finds a result stuck in `posting` with no remote
# marker must wait this long after `begin_review_post` before blocking it —
# the original poster may still be inside create_review (bounded by the
# client's 10s timeout) and will record the real review id when it returns.
_POST_RECLAIM_GRACE_S = 120.0
# Bound run_once's wait for an in-flight renewal write before shortening
# the retry lease (#2228); if it doesn't finish, leave the full lease.
_RETRY_SHORTEN_LOCK_WAIT_S = 2.0
# #977: sane magnitude ceilings for the spend/token guardrails.
# 1e308-ish budget: far above any plausible per-review cap, far below
# Decimal overflow magnitudes like 1e999 that silently never bind.
_MAX_SANE_BUDGET_USD = Decimal("1e308")
# 2**31 completion tokens: above every provider-advertised limit,
# below absurd 10^20 values that poison reserve math.
_MAX_SANE_COMPLETION_TOKENS = 2**31


class _StalePullRequest(ValueError):
    """The PR is permanently no longer the queued open head.

    Raised only by DeliveryWorker._current_pr's shape guard, never by
    the fetch itself: the GitHub client raises plain ValueError for a
    malformed transport response, and conflating the two terminally
    blocked jobs on a transient API failure instead of preserving
    retry_later. Subclassing ValueError keeps existing handlers that
    catch the guard's old type working.

    ``suppress_failure_status`` is True when the PR is simply closed or
    draft right now (#1304): that is not a review failure, so the worker
    must not mark the commit failed.
    """

    def __init__(self, message: str, *, suppress_failure_status: bool = False):
        super().__init__(message)
        self.suppress_failure_status = suppress_failure_status


def _validate_stored_limit(stored_limit) -> Decimal:
    """Parse a persisted budget limit for reclaim (#1727).

    Raises ValueError for anything that is not a finite, non-negative
    decimal -- including 'junk' (InvalidOperation is an
    ArithmeticError, not a ValueError, so it must be translated here)
    and 'Infinity'/'NaN', which Decimal parses cleanly but which must
    never become an unbounded claim.budget_limit. Callers treat the
    ValueError exactly like a missing budget row.
    """
    try:
        amount = Decimal(str(stored_limit))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("stored budget limit is not a finite amount") from exc
    if not amount.is_finite() or amount < 0:
        raise ValueError("stored budget limit is not a finite amount")
    return amount


# Repo-context fetch caps (best-effort; the prompt truncates context lines
# anyway, these bound the GitHub API work and prompt payload size).
_CONTEXT_MAX_FILES = 20
_CONTEXT_MAX_TOTAL_CHARS = 262144
# Overall wall-clock bound for the context burst (#384): best-effort
# context must never dominate review latency. One slow contents call
# (10s client timeout) or a few of them used to serialize to ~200s;
# the burst now runs in parallel under this deadline.
_CONTEXT_FETCH_DEADLINE_S = 15.0
_CONTEXT_FETCH_WORKERS = 5
# Overall wall-clock bound for linked-repo code-search fan-out (#221):
# 10 changed symbols x N linked repos ran sequentially with no deadline
# (up to ~300s of pre-review waits). Best-effort context must never
# dominate review latency; check the deadline before every search call.
_CROSS_REPO_FETCH_DEADLINE_S = 15.0
# How often a configured retention sweep may run (#455): the deletes
# are cheap indexed scans, but there is no reason to take the write
# lock more than hourly.
_RETENTION_INTERVAL_S = 3600.0
# First retry delay after a failed retention sweep; doubles per failure,
# capped at the normal interval (#488).
_RETENTION_RETRY_BASE_S = 300.0
# Missed-webhook reconciliation sweep cadence (#1772): slow like the
# retention sweep — minutes, not a poll interval — so a sick API
# degrades to webhook-only behavior instead of a hot loop.
_RECONCILE_INTERVAL_S = 300.0
_RECONCILE_FAILURE_RETRY_S = 60.0
# Scheduled redo sweep cadence: every 30 minutes (configurable), re-check
# open heads whose review never posted (failed, blocked, or a completed
# review with no posted result) and enqueue one bounded fresh review.
_REDO_INTERVAL_S = 1800.0
# Per-sweep bounds: repos rescanned, open heads examined PER REPO,
# and PRs enqueued per pass, so a huge install cannot monopolize a
# tick (the next pass continues). Examined counts already-delivered
# heads too: a busy repo returning thousands of open PRs must not turn
# a pass into thousands of store checks (#1813). The examined bound
# is per-repo, not one global budget: known_repos() is ordered
# most-recently-active first, so a single global budget is burned by
# the busiest repo every pass and later repos (and that repo's own
# PRs past the first slice) are never swept — a lost webhook then
# strands their heads outside the queue indefinitely (#2178). Writes
# stay capped globally by enqueues; the per-repo pull cursor resumes
# a truncated listing on the next pass.
_RECONCILE_MAX_REPOS = 20
_RECONCILE_MAX_ENQUEUES = 100
_RECONCILE_MAX_EXAMINED = 200
# #1782: overall wall-clock budget for one reconciliation pass (monotonic).
# A sick API can make each repo's paginated list call crawl (up to ~10s
# per page); without a pass deadline one sweep could block the tick —
# queue, commands, heartbeat — for minutes. On expiry the pass stops
# listing, keeps what it already enqueued, and fails so the bounded
# retry cadence applies.
_RECONCILE_PASS_DEADLINE_S = 30.0


class _ReconcilePassExpired(Exception):
    """Raised by the per-page budget hook when the pass deadline elapses."""


# Ceiling for per-pair exponential backoff on a dead (repo, installation)
# pair (#1791), so a stale row does not trigger a list call every pass.
_RECONCILE_PAIR_MAX_BACKOFF_S = 3600.0
# Heartbeat refresh slice inside the lease-renewal thread (#568 review):
# half the store's 60s staleness threshold, so a worker busy on a long
# review stays visibly alive instead of flapping worker_alive=false.
_HEARTBEAT_REFRESH_S = 30.0

# #2098/#2101: how long a send that may still be in flight may hold the
# job before the worker finishes the incarnation as blocked and re-queues
# the head itself. Must stay well under RESURRECTION_ORPHAN_MIN_AGE_S
# (3600s) so the blocked row — its aged reservation, its not-sent
# evidence — is exactly what the sweep and same-head redeliveries retry,
# while a hung provider send cannot pin the PR through a process restart
# (the send stale-monitor waits out the request deadline and then the
# lease, and the user is told "in progress" the whole time).
ATTEMPT_HOLD_S = 1200.0
# How long a takeover job (a spawned row carrying received_at) is held
# back from claiming (#2101). The hold lets a PR whose abandoned
# incarnation left an unresolvable ``reserved`` row age into a scope
# where a webhook redelivery can price it at the reservation bound
# (:data:`RESURRECTION_ORPHAN_MIN_AGE_S`) before the takeover can run.
# The 4000s long-listing limit is the tightest bound GitHub enforces on
# a delivery, so a retried redelivery can still arrive inside the hold.
_TAKEOVER_RAMP_S = 1800.0
# ``received_at`` stamped on a takeover that must not be held back at all
# (nothing of the head can be billed): an epoch stamp is older than any
# ramp bound a caller can pass, so the row is claimable at once. It is a
# real timestamp, never a "missing" sentinel — only NULL means that.
_NO_TAKEOVER_RAMP = 0.0
# Worker-level terminal result for the permanent pagination-bound
# store-conflict path (#1803). The job row is finished `failed`; this
# distinct status (not `blocked`, so the #2101 hand-on never picks it
# up) lets _post_result_status post exactly one bound reason.
_BOUND_CONFLICT_STATUS = "bound_conflict"


_MAX_POLL_SECONDS = 3600.0
# Most recent posted-review PRs whose reactions are polled on each
# job start, so a reaction on a merged PR's last review is not lost
# when there is no later job for that PR (#1236).
_FEEDBACK_PRS = 5
# #369: the reaction poll anchors its `since` filter slightly before the
# stored review result's created_at to absorb DB/API clock skew and the
# gap between saving a result and posting its comments.
_FEEDBACK_SINCE_MARGIN_S = 600.0


def _poll_seconds_plausible(poll_seconds: int | float) -> bool:
    """Bound the sleep interval to a plausible (0, 3600] range (#514).

    A huge finite value (1e20) passes finiteness/positivity checks
    but ``time.sleep(1e20)`` raises OverflowError after the first
    poll, crash-looping the container instead of failing at
    startup. The upper bound is range-checked on the original
    numeric first so a huge int also maps to False rather than
    OverflowError (#477 pattern)."""
    try:
        return math.isfinite(poll_seconds) and 0 < poll_seconds <= _MAX_POLL_SECONDS
    except OverflowError:
        return False


def _retention_days_seconds_finite(retention_days: int | float) -> bool:
    """True iff ``retention_days * 86400`` stays a finite float (#479).

    ``math.isfinite`` on a huge int raises OverflowError (#477), and
    a finite-but-huge float (1e308 days) overflows to inf once
    multiplied by 86400 — which the store sweep rejects forever —
    so both are treated as not finite here."""
    try:
        return math.isfinite(retention_days * 86400.0)
    except OverflowError:
        return False


def _isfinite_number(value: int | float) -> bool:
    """True iff `value` converts to a finite float (#477 pattern).

    ``math.isfinite`` raises OverflowError on a huge int (e.g. 10**400);
    constructor validation must report a ValueError for that input, not
    let the raw OverflowError escape."""
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


_SUMMARY_MAX_CHARS = 1500
_UPDATE_SUMMARY_MAX_CHARS = 600
# Per-field caps for the structured walkthrough fields (#659): intent
# stays a short plain-language problem statement; proof may carry
# test names/media links/log excerpts but stays bounded so long logs
# cannot crowd out the rest of the posted body.
_INTENT_MAX_CHARS = 600
_PROOF_MAX_CHARS = 1200
_NO_PROOF_LINE = "No proof attached in the PR description."


def _valid_spend_attempt(attempt: dict) -> bool:
    details = attempt.get("details")
    if not isinstance(details, dict):
        return False
    prompt_tokens = details.get("prompt_tokens")
    completion_tokens = details.get("completion_tokens")
    max_prompt_tokens = details.get("max_prompt_tokens")
    max_completion_tokens = details.get("max_completion_tokens")
    limit_parameter = details.get("completion_limit_parameter")
    model, provider = details.get("model"), details.get("provider")
    try:
        actual = Decimal(str(attempt.get("actual_usd")))
        reported = Decimal(str(details.get("actual_cost_usd")))
    except (InvalidOperation, TypeError, ValueError):
        return False
    return (
        details.get("attestation_valid") is True
        and isinstance(model, str)
        and bool(model)
        and isinstance(provider, str)
        and bool(provider)
        and isinstance(prompt_tokens, int)
        and not isinstance(prompt_tokens, bool)
        and prompt_tokens >= 0
        and isinstance(max_prompt_tokens, int)
        and not isinstance(max_prompt_tokens, bool)
        and max_prompt_tokens > 0
        and prompt_tokens <= max_prompt_tokens
        and isinstance(completion_tokens, int)
        and not isinstance(completion_tokens, bool)
        and completion_tokens >= 0
        and isinstance(max_completion_tokens, int)
        and not isinstance(max_completion_tokens, bool)
        and max_completion_tokens > 0
        and completion_tokens <= max_completion_tokens
        and isinstance(limit_parameter, str)
        and limit_parameter in {"max_completion_tokens", "max_tokens"}
        and actual.is_finite()
        and actual >= 0
        and reported.is_finite()
        and reported == actual
    )


def _finite_or_none(value):
    """JSON-encodable copy of a copied spend-detail field (#873).

    Non-finite floats (inf/nan from a legacy details_json row that
    json.loads still accepts) sanitize to None so the attestation
    dict handed to save_review_result(allow_nan=False) can never
    crash the encoder; every other value passes through verbatim,
    keeping valid attestations byte-identical."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _has_retry_after(error: HTTPError) -> bool:
    """True when the rejection carries a non-empty Retry-After header (#246).

    GitHub signals its secondary rate limit with HTTP 403 + Retry-After
    (and 429), both definite rejections: no review was created.
    """
    headers = error.headers
    if headers is None:
        return False
    value = headers.get("Retry-After")
    return isinstance(value, str) and bool(value.strip())


def _retry_after_seconds(error: HTTPError, now: float) -> float:
    headers = error.headers
    retry_after = headers.get("Retry-After") if headers is not None else None
    if retry_after:
        try:
            delay = float(retry_after)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                delay = retry_at.timestamp() - now
            except (TypeError, ValueError, OverflowError):
                delay = math.nan
        if math.isfinite(delay):
            return min(max(delay, 1.0), 86400.0)

    reset = headers.get("X-RateLimit-Reset") if headers is not None else None
    if reset:
        try:
            delay = float(reset) - now
        except ValueError:
            delay = math.nan
        if math.isfinite(delay):
            return min(max(delay, 1.0), 86400.0)
    return 60.0


def _label_names(pull: dict) -> set[str]:
    labels = pull.get("labels")
    if not isinstance(labels, list):
        return set()
    return {
        label["name"]
        for label in labels
        if isinstance(label, dict) and isinstance(label.get("name"), str)
    }


def _path_skipped(file: dict, globs: tuple[str, ...]) -> bool:
    return path_skipped(file, globs)


def _parsed_title(comment: dict) -> str:
    """Finding title parsed from the posted body's header (#991/#1263).

    Uses the same full-body, severity/category-aware parser as
    ``DeliveryStore.finding_clusters`` so feedback memory and addressed
    tracking agree with draft-rule clustering on what the title is.
    Malformed header lines never leak as a title; non-header bodies
    keep the first-line fallback (split on LF only, one trailing CR
    dropped, so \x0c/\u2028 inside a title survive — #1901).
    """
    body = comment.get("body") if isinstance(comment.get("body"), str) else ""
    header = parse_finding_header(body)
    if header is not None:
        return header[1]
    first_line = body.split("\n", 1)[0] if body else ""
    if first_line.endswith("\r"):
        first_line = first_line[:-1]
    stripped = first_line.strip()
    if stripped.startswith("**["):
        # Header-shaped but invalid (missing severity/category, blank
        # line inside title, trailing text after **): the store skips
        # these, so do not manufacture an identity from the fragment.
        return ""
    return stripped


def _normalized_title(comment: dict) -> str:
    """Full title lowercased with whitespace collapsed (#581).

    The same normalization finding_clusters uses in the store, so
    addressed-tracking and feedback memory agree on what "the same
    finding" is: case/whitespace retitles still match, and distinct
    long titles sharing a 300-char prefix do not.
    """
    return " ".join(_parsed_title(comment).lower().split())


def _finding_identity(comment: dict) -> tuple[str, str, str]:
    """Stable (finding_key, path, title) for a stored inline comment (#18).

    The key hashes path + finding title (parsed from the posted body's
    ``**[severity/category] Title**`` first line), so the same kind of
    finding across PRs aggregates into one memory entry while distinct
    findings stay separate. The returned title is the 300-char
    DISPLAY truncation; matching must use `_normalized_title` (#581).
    """
    path = comment.get("path") if isinstance(comment.get("path"), str) else ""
    title = _parsed_title(comment)
    # #362: stored findings can carry lone surrogates (valid JSON text
    # decoded as surrogate str); surrogatepass keeps the digest total and
    # stable instead of crashing the feedback/addressed/draft paths forever.
    key = hashlib.sha256(
        f"{path}\n{title}".encode("utf-8", "surrogatepass")
    ).hexdigest()[:16]
    return key, path[:500], title[:300]


def _feedback_comment_key(comment: dict) -> tuple[str, int, str | None] | None:
    """Identity key for matching a review comment to a stored finding, or None.

    The reaction poll keys comments by ``(path, line, body)``; a provider
    record whose fields are not the scalar shapes Pascal posts (a list path,
    a bool line, a dict body) can never match a stored finding, and building
    the key for it raises ``TypeError: unhashable type`` outside the poll's
    best-effort guard, failing the whole job (#846). Such records are skipped.
    """
    path, line, body = comment.get("path"), comment.get("line"), comment.get("body")
    if not isinstance(path, str) or isinstance(line, bool) or not isinstance(line, int):
        return None
    if body is not None and not isinstance(body, str):
        return None
    return (path, line, body)


def find_addressed(
    prior_comments: list[dict],
    new_comments: list[dict],
    head_sha: str,
    *,
    limit: int = 20,
) -> list[dict]:
    """Prior findings with no match in the new review are addressed (#21).

    A prior finding matches a new one on the same path when the line is
    within ±3 or the parsed title is identical — the same agreement
    notions the gate uses — so a moved or retitled-but-present finding
    is not falsely reported as addressed. Returns capped entries
    sorted by path/line, each stamped with the addressing head SHA.
    """
    # Precompute each side's identity once (#586): matches() previously
    # re-ran _finding_identity (regex + SHA-256) on BOTH comments for
    # every priorxnew pair — quadratic re-hashing on large same-path
    # reviews. Only the parsed title feeds matching; the prior tuple
    # also supplies the addressed entry below.
    prior_rows = [
        (c, _finding_identity(c)) for c in prior_comments if isinstance(c, dict)
    ]
    # Title comparison uses the FULL normalized title (#581) — the
    # 300-char display truncation in _finding_identity fused distinct
    # long titles and split case/whitespace retitles.
    new_titles = [
        (c.get("path"), c.get("line"), _normalized_title(c))
        for c in new_comments
        if isinstance(c, dict)
    ]

    def matches(prior: dict, prior_title: str, new: tuple) -> bool:
        new_path, new_line, new_title = new
        if prior.get("path") != new_path:
            return False
        pl, nl = prior.get("line"), new_line
        if (
            isinstance(pl, int)
            and not isinstance(pl, bool)
            and isinstance(nl, int)
            and not isinstance(nl, bool)
            and abs(pl - nl) <= 3
        ):
            return True
        return bool(prior_title) and prior_title == new_title

    addressed = []
    for prior, (_, path, title) in prior_rows:
        prior_norm = _normalized_title(prior)
        if any(matches(prior, prior_norm, new) for new in new_titles):
            continue
        line = prior.get("line")
        addressed.append(
            {
                "path": path,
                "line": line
                if isinstance(line, int) and not isinstance(line, bool)
                else 0,
                "title": title,
                "head_sha": head_sha,
            }
        )
    addressed.sort(key=lambda e: (e["path"], e["line"], e["title"]))
    return addressed[:limit]


_DEF_LINE_RE = re.compile(r"^\+\s*(async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
# Over-long added identifiers are useless as code-search queries and
# amplify outbound request size / serialized entries (#1834): skip
# symbols longer than this at extraction and at the search call site.
_MAX_CHANGED_SYMBOL_LEN = 100


def _changed_symbols(files: list[dict], *, cap: int = 10) -> list[str]:
    """Symbol names defined by added lines in the diff (#30 v1).

    Regex-scoped to added def/class lines (the changed definitions);
    deduped in first-seen order, capped.
    """
    if cap <= 0:
        return []
    symbols: list[str] = []
    seen: set[str] = set()
    for f in files:
        patch = f.get("patch") if isinstance(f, dict) else None
        if not isinstance(patch, str):
            continue
        for line in patch.split("\n"):
            if line.endswith("\r"):
                line = line[:-1]
            match = _DEF_LINE_RE.match(line)
            if not match:
                continue
            name = match.group(3)
            if len(name) > _MAX_CHANGED_SYMBOL_LEN:
                continue
            if name not in seen:
                seen.add(name)
                symbols.append(name)
                if len(symbols) >= cap:
                    return symbols
    return symbols


def _bounded_int_text(value) -> str | None:
    """str() of a plain int within the digit limit, else None (#1700).

    A stored finding/result row can carry a huge-int line (legacy or
    imported `result_json`) whose str() raises ValueError past the
    int digit limit; render sites degrade instead of crashing.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if abs(value) >= 10**18:
        return None
    return str(value)


_UPDATE_FILE_NAME_MAX_CHARS = 200
_UPDATE_FILES_SEGMENT_MAX_CHARS = 4000
_EXPLAIN_PATH_MAX_CHARS = 300


def _safe_inline_path(raw: str, *, limit: int) -> str:
    """Normalise a PR-controlled path for an inline code span (#676).

    Collapses line breaks, replaces backticks, strips remaining control
    characters, neutralises forged Pascal markers and bounds the
    rendered length so a giant path or many long update filenames
    cannot push a posted body past GitHub's size limit.
    """
    collapsed = " ".join(raw.splitlines())
    cleaned = "".join(ch for ch in collapsed if ch >= " " and ch != "\x7f")
    cleaned = _marker_safe(cleaned.replace("`", "'")).strip()
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 1].rstrip() + "\u2026"
    return cleaned


def compose_explain_reply(finding: dict, index: int, total: int) -> str:
    """Deterministic `@pascal explain` reply from a stored finding.

    No model call (and no spend) is involved: the posted inline comment
    already carries severity, title, body, and any suggestion, so the
    reply restates that finding in-thread with its location.
    """
    raw_path = finding.get("path") if isinstance(finding.get("path"), str) else "?"
    path = _safe_inline_path(raw_path, limit=_EXPLAIN_PATH_MAX_CHARS) or "?"
    line = finding.get("line")
    body = finding.get("body") if isinstance(finding.get("body"), str) else ""
    # The stored body opens with the posted comment's bold title line
    # ``**[severity/category] Title**``. That prefix is the finding
    # identity every reader parses (`_parsed_title`, metrics,
    # finding_clusters), so quoting it inside the reply's code span treats
    # the parenthesised suffix as a link destination and closes that span
    # early — the prefix leaks out as raw text (a forged link/marker
    # surface) and renders the reader's identity in italic. Strip the
    # prefix from the quoted body (the reply already states its number
    # and location).
    body = strip_finding_header(body)

    # #1700: a stored finding can carry a huge-int line (legacy/imported
    # result_json row) whose str() raises ValueError past the int digit
    # limit — degrade to the bare path so the reply still posts and the
    # command is consumed, instead of fail-and-retry forever. The same
    # bound guards index/total defensively.
    line_text = _bounded_int_text(line)
    where = f"{path}:{line_text}" if line_text is not None else path
    index_text = _bounded_int_text(index) or "?"
    total_text = _bounded_int_text(total) or "?"
    return (
        f"Finding #{index_text} of {total_text} at `{where}`:\n\n{body}\n\n"
        "— Pascal (push a new commit to re-run the review on the updated head)"
    )


_ACTOR_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")


def _safe_actor_login(value: object) -> str:
    """Return a well-formed GitHub login, or "" when it is not one (#1443).

    Explain replies interpolate the actor as ``@login``; a newline,
    whitespace, control char, or leading ``@`` in a stored actor could
    ping third parties or break the mention. Real logins are ASCII
    alphanumerics/hyphens (≤39 chars); anything else drops the mention.
    """
    if not isinstance(value, str):
        return ""
    value = value.strip()
    return value if _ACTOR_LOGIN_RE.fullmatch(value) else ""


def _marker_safe(text: str) -> str:
    """Neutralise forged clean-PR markers in model-supplied text (#807).

    The marker is predictable (`<!-- pascal:lgtm:{repo}#{n}:{sha} -->`),
    so a PR author can plant it in the description as "proof" and the
    model copies it into intent/proof — or a prior-head filename can
    carry it into the Addressed section. Breaking the opening token
    (`<!-- pascal:` -> `<! -- pascal:`) leaves the text readable while
    making it unmatchable by the delivery scan. Applied to every
    free-text field `_review_body` renders; the real marker `_deliver`
    appends last is never passed through here.
    """
    return text.replace("<!-- pascal:", "<! -- pascal:")


def _normalize_rejected_findings(value: object) -> list[dict[str, str]]:
    """Shape-check reviewer discards for the stored rejected list (#845)."""
    if not isinstance(value, list):
        return []
    out: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        title = item.get("title")
        reason = item.get("reason")
        out.append(
            {
                "title": title if isinstance(title, str) else "",
                "reason": reason if isinstance(reason, str) else "rejected",
            }
        )
    return out


# ATX (`#`) headings.
_MD_HEADING_RE = re.compile(r"(?m)(^|(?<=\r))([ \t]{0,3})#")
# The `===`/`---` underline that turns the line above it into a setext
# heading. After a blank line `---` is only a horizontal rule.
_MD_UNDERLINE_RE = re.compile(
    r"(\S[ \t]*(?:\r\n|\r|\n)[ \t]{0,3})(?=(?:=+|-+)[ \t]*(?:[\r\n]|\Z))"
)


def _prose_safe(text: str) -> str:
    """Neutralise forged markers and markdown headings in prose (#807, #1508).

    Intent/proof are rendered verbatim under fixed ``## Intent`` /
    ``## Proof`` headings; a PR author can plant ``\n\n## Proof`` or a
    fake ``## Review details`` in the description for the model to copy
    into these fields. Escaping the first ``#`` of a line-leading heading
    run, or the first character of a setext underline, renders it as
    literal text instead of a sibling section.
    """
    text = _MD_HEADING_RE.sub(r"\2\\#", _marker_safe(text))
    return _MD_UNDERLINE_RE.sub(r"\1\\", text)


def _stored_comments_valid(comments: object) -> bool:
    """True when every stored inline comment is safe to post (#1386).

    Each entry must be an object with a repository-relative ``path``,
    a positive non-bool integer ``line``, a non-blank string ``body``
    and a ``side`` that is absent, RIGHT or LEFT (matching the
    adapters' pre-send validation, which rejects blank bodies)."""
    if not isinstance(comments, list):
        return False
    for comment in comments:
        if not isinstance(comment, dict):
            return False
        path = comment.get("path")
        line = comment.get("line")
        body = comment.get("body")
        side = comment.get("side", "RIGHT")
        if (
            not isinstance(path, str)
            or not path
            or path.startswith("/")
            or any(part in (".", "..") for part in path.split("/"))
            or isinstance(line, bool)
            or not isinstance(line, int)
            or line <= 0
            or not isinstance(body, str)
            or not body.strip()
            or side not in ("RIGHT", "LEFT")
        ):
            return False
    return True


class DeliveryWorker:
    """Process one leased job; dry-run is the default and performs no GitHub POST."""

    def __init__(
        self,
        store: DeliveryStore,
        github: DeliveryClient,
        settings: Settings,
        *,
        budget_usd,
        max_completion_tokens: int,
        dry_run: bool = True,
        lease_seconds: float = _DEFAULT_LEASE_S,
        review_body: str = "",
        comment_body: str = "",
        retention_days: float | None = None,
        reconcile_interval_s: float | None = None,
        redo_interval_s: float | None = None,
        attempt_hold_s: float | None = None,
        takeover_ramp_s: float | None = None,
        app_slug: str | None = None,
        reconcile: bool = True,
    ):
        budget = self._validate_budget(budget_usd)
        if (
            isinstance(max_completion_tokens, bool)
            or not isinstance(max_completion_tokens, int)
            or max_completion_tokens <= 0
            or max_completion_tokens > _MAX_SANE_COMPLETION_TOKENS
        ):
            raise ValueError("max_completion_tokens must be a positive integer")
        if not isinstance(dry_run, bool):
            raise ValueError("dry_run must be a boolean")
        if not isinstance(reconcile, bool):
            raise ValueError("reconcile must be a boolean")
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            # #1471: math.isfinite(10**400) raises OverflowError; use the
            # guarded helper so the ctor reports its documented ValueError.
            or not _isfinite_number(lease_seconds)
            or lease_seconds <= 0
            # #1379: bound both ends — a huge lease wedges a job forever
            # and a sub-ulp lease is born-expired by float rounding.
            or lease_seconds > MAX_LEASE_SECONDS
            or time.time() + lease_seconds <= time.time()
        ):
            raise ValueError("lease_seconds must be a finite positive number")
        if retention_days is not None and (
            isinstance(retention_days, bool)
            or not isinstance(retention_days, (int, float))
            or not _retention_days_seconds_finite(retention_days)
            or retention_days <= 0
        ):
            raise ValueError("retention_days must be finite and positive")
        # A non-str body would crash _review_body's join long after
        # the one-shot POST claim (#876) — refuse at construction
        # like every other ctor knob, naming the offending one.
        if not isinstance(review_body, str):
            raise ValueError("review_body must be a string")
        if not isinstance(comment_body, str):
            raise ValueError("comment_body must be a string")
        self.store = store
        self.github = github
        self.settings = settings
        self.budget_usd = budget
        self.max_completion_tokens = max_completion_tokens
        self.dry_run = dry_run
        # A multi-worker pool runs the expensive open-PR reconcile sweep
        # on one worker only: duplicate sweeps would multiply GitHub
        # list calls without enqueueing anything extra (dedupe is in
        # the store), while every worker still drains commands/claims.
        self.reconcile_enabled = reconcile
        if attempt_hold_s is not None and (
            isinstance(attempt_hold_s, bool)
            or not isinstance(attempt_hold_s, (int, float))
            or not _isfinite_number(attempt_hold_s)
            or attempt_hold_s <= 0
        ):
            raise ValueError("attempt_hold_s must be a finite positive number")
        # #2098/#2101: the leash on one incarnation (see ATTEMPT_HOLD_S);
        # never longer than half the resurrection bound, or the block it
        # leaves could never be aged into a resurrection.
        self.attempt_hold_s = min(
            ATTEMPT_HOLD_S if attempt_hold_s is None else float(attempt_hold_s),
            RESURRECTION_ORPHAN_MIN_AGE_S / 2,
        )
        if takeover_ramp_s is not None and (
            isinstance(takeover_ramp_s, bool)
            or not isinstance(takeover_ramp_s, (int, float))
            or not _isfinite_number(takeover_ramp_s)
            or takeover_ramp_s < 0
        ):
            raise ValueError("takeover_ramp_s must be a finite non-negative number")
        self.takeover_ramp_s = (
            _TAKEOVER_RAMP_S if takeover_ramp_s is None else float(takeover_ramp_s)
        )
        self.lease_seconds = lease_seconds
        self.review_body = review_body
        self.comment_body = comment_body
        self.retention_days = retention_days
        # #1789: reconciliation cadence knob. 0 disables the sweep
        # entirely (strict webhook-only / API-incident opt-out); the
        # default keeps the documented 5-minute cadence.
        if reconcile_interval_s is not None and (
            isinstance(reconcile_interval_s, bool)
            or not isinstance(reconcile_interval_s, (int, float))
            or not math.isfinite(reconcile_interval_s)
            or reconcile_interval_s < 0
        ):
            raise ValueError(
                "reconcile_interval_s must be a finite non-negative number"
            )
        self.reconcile_interval_s = (
            _RECONCILE_INTERVAL_S
            if reconcile_interval_s is None
            else float(reconcile_interval_s)
        )
        if redo_interval_s is not None and (
            isinstance(redo_interval_s, bool)
            or not isinstance(redo_interval_s, (int, float))
            or not math.isfinite(redo_interval_s)
            or redo_interval_s < 0
        ):
            raise ValueError("redo_interval_s must be a finite non-negative number")
        self.redo_interval_s = (
            _REDO_INTERVAL_S if redo_interval_s is None else float(redo_interval_s)
        )
        # #2332: the bot login our own reviews carry, resolved with the
        # same PASCAL_APP_SLUG / deployed-default logic as webhook intake.
        # None when no usable slug is configured: pre-review dedupe then
        # fails closed (normal review runs) rather than trusting a marker.
        slug = _configured_app_slug() if app_slug is None else _valid_app_slug(app_slug)
        self.bot_login = f"{slug}[bot]" if slug else None
        self._next_retention_at: float | None = None
        self._retention_failures = 0
        self._saved_sweep_at: float | None = None
        # Takeovers a tick left undelivered for a later one (#2101/#2329).
        # A list (not a single slot) so one failed enqueue cannot strand
        # another head's mark.
        self._follow_up: list[tuple[dict, str]] = []
        self._last_reconcile_at: float | None = None
        self._last_redo_at: float | None = None
        self._reconcile_cursor: int = 0
        # #2178: per-repo open-PR listing cursor so an examined-cap
        # truncation resumes at the next entry on the following pass
        # instead of restarting at the head forever.
        # Keyed by the last examined PR number rather than a list index:
        # the open-PR list is re-fetched each pass and shifts when PRs
        # close/merge, so a positional index would skip shifted entries
        # (Pascal #2178). If the key disappeared, rescan from the start.
        self._reconcile_pull_cursor: dict[tuple[str, int], int] = {}
        self._reconcile_pair_failures: dict[tuple[str, int], int] = {}
        self._reconcile_pair_next_try: dict[tuple[str, int], float] = {}
        self._reconcile_retry: list[tuple[str, int]] = []
        # The lease this worker's review thread still holds (#2101): the
        # hold may restamp the row, so the claim's original expiry can
        # no longer answer whether the lease is ours.
        self._gate_claim: JobClaim | None = None
        self._gate_lease_token: str = ""
        # The attempt hold of a claimed tick (#2098/#2101): created in
        # _run_held, None when the tick never claimed a job.
        self._handle_lock: threading.Lock | None = None
        self._handle_expired = False
        self._handle_claim: JobClaim | None = None
        # Serializes renewal-thread writes with the retry-backoff shorten
        # so a timed-out join cannot let an in-flight renewal overwrite it
        # (#2228).
        self._lease_write_lock = threading.Lock()
        # #1304: leases whose job was blocked because the PR is closed/draft;
        # they must not post a failure commit status. Keyed by lease token,
        # so an entry can never affect a later claim of the same job.
        self._silent_block_leases: set[str] = set()
        # #673: count of observable review-pipeline progress steps. The lease-renewal thread only refreshes the worker
        # heartbeat when this count changes, so a main/review thread
        # wedged in a slow-drip call cannot keep liveness fresh merely
        # because the renewal wait loop is still running.
        self._progress_lock = threading.Lock()
        self._progress_count = 0
        # #187: set per tick; True when run_once sampled its own live
        # clock (production), False when a caller injected a fixed `now`
        # (tests). In live mode _finish judges against a finish-time clock.
        self._finish_uses_live_clock = False
        # #1609: when not None, terminal _finish calls are collected here
        # so the tick can post the terminal status first (see _run_claimed).
        self._finish_deferral: list[tuple[JobClaim, float, str]] | None = None

    @staticmethod
    def _validate_budget(budget_usd) -> Decimal:
        """Parse the per-review cost cap; ValueError unless finite and positive.

        Shared by the ctor and main()'s startup guard (#546) so a
        malformed REVIEW_MAX_REVIEW_COST_USD aborts via main()'s
        clean SystemExit instead of a boot traceback."""
        if isinstance(budget_usd, bool):
            raise ValueError("budget_usd must be a finite positive amount")
        if isinstance(budget_usd, str) and not is_strict_decimal(budget_usd):
            # #1278: reject underscore/Unicode/"+"/padding spellings
            # that Decimal() would otherwise silently coerce.
            raise ValueError("budget_usd must be a finite positive amount")
        try:
            budget = Decimal(str(budget_usd))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError("budget_usd must be a finite positive amount") from exc
        if not budget.is_finite() or budget <= 0 or budget >= _MAX_SANE_BUDGET_USD:
            # #977: Decimal accepts 1e999 as finite — bound magnitude
            # so the per-review spend cap cannot be silently absurd.
            raise ValueError("budget_usd must be a finite positive amount")
        return budget

    def run_once(
        self,
        *,
        worker_id: str = "review-worker",
        now: float | None = None,
        reclaim: bool = True,
        ready_now: frozenset[str] = frozenset(),
        once: bool = False,
        monotonic_now: float | None = None,
    ) -> dict | None:
        """One tick: heartbeat, maintenance, claim, run, finish (#103).

        `ready_now` names spawned rows this tick may claim ahead of their
        ramp (the head's own dead-letter replacement). `reclaim` is set
        by the pass that runs the takeover a dead letter or a lapped hold
        just offered, with the ramp left to a later scan.
        """
        if now is None:
            current = time.time()
        else:
            # #1471: float(10**400) raises OverflowError before any store
            # call; surface the documented ValueError naming `now` instead.
            try:
                current = float(now)
            except (TypeError, ValueError, OverflowError):
                raise ValueError("now must be a finite epoch timestamp") from None
            if not math.isfinite(current):
                raise ValueError("now must be a finite epoch timestamp")
        self._record_heartbeat(worker_id, current)
        self._mark_progress()
        self._maybe_prune_retention(current, monotonic_now)
        # #1609: retry terminal commit statuses whose original best-effort
        # POST was lost (crash or transient GitHub failure) so a terminal
        # job never leaves the PR stuck at pending forever.
        self._sweep_terminal_statuses()
        # #2101: a follow-up left by the previous tick means the
        # incarnation it lapped is gone (see _launch_after_leash). Marks
        # are cleared only once actually (re)queued: a tick that claims
        # a job, or that returns without reclaiming, must leave them in
        # place for the next tick instead of dropping them.
        # #1822: a one-shot `--once` tick is "process one job and exit";
        # the reconciliation sweep's throttle is per-process, so every
        # short-lived process would incur a full repo listing/enqueue
        # pass before its one claim. Only continuous workers sweep, and
        # in a parallel pool only the primary worker enables it.
        if not once and self.reconcile_enabled:
            self._maybe_reconcile(current, worker_id=worker_id)
        # #1612: the command drain is best-effort like the heartbeat and
        # retention sweeps; a transient store error (e.g. database is
        # locked) must not propagate out of the prologue before any job
        # is claimed and starve the main queue.
        try:
            self._drain_commands()
        except Exception as exc:  # noqa: BLE001 — drain must not block the queue
            logger.warning("command drain skipped (%s)", exc)
        dead_lettered: list[DeadLetter] = []
        # Claim with a fresh timestamp sampled AFTER the (unbounded)
        # command drain (#980): reusing tick-start `current` would make
        # lease_until = tick_start + lease_seconds, so a slow drain
        # could leave the claim born expired and immediately reclaimable.
        self._finish_uses_live_clock = now is None
        claim_now = time.time() if now is None else current
        try:
            claim = self.store.claim_next(
                worker_id=worker_id,
                now=claim_now,
                lease_seconds=self.lease_seconds,
                dead_lettered=dead_lettered,
                takeover_not_before=claim_now - self.takeover_ramp_s,
                # #2197: never drop the ramp for the whole queue; the
                # recursive dead-letter pass names its just-queued
                # replacement rows in ready_now, so only those skip the
                # ramp while unrelated ramped takeovers stay held.
                ignore_takeover_ramp=False,
                ignore_takeover_ramp_rows=set(ready_now),
            )
        except sqlite3.Error as exc:
            # #192: a transient ledger error (e.g. database is locked
            # past busy_timeout) must not escape the tick and kill the
            # worker loop; report an empty tick so the loop sleeps and
            # retries.
            logger.warning("claim_next skipped (%s)", exc)
            return None
        # Jobs this scan dead-lettered exhausted their attempts without
        # ever finishing; their last posted status is still `pending`.
        # Post the terminal status once per job (#359): failure for
        # blocked/failed, or success when the stored result was already
        # posted/dry_run (#516).
        for dead in dead_lettered:
            self._post_dead_letter_status(dead)
        # #2253: offer every dead-lettered head its takeover whenever
        # the scan retired one, even if claim_next went on to claim
        # another job or this pass cannot reclaim. Only the immediate
        # recursive claim below is gated on claim is None and reclaim.
        ready = self._requeue_dead_letters(dead_lettered) if dead_lettered else set()
        # #2485: retry wedged follow-up marks every tick, like
        # _requeue_dead_letters, instead of only inside the unclaimed
        # branch: a busy queue that kept returning claims otherwise
        # stranded a head whose takeover enqueue had failed, and
        # once=True exited without ever retrying it.
        follow_ready = self._retry_follow_ups()
        if claim is None:
            if not reclaim:
                return None
            # #2098/#2101: a dead-letter ends an incarnation that will
            # never move again (``failed`` waits for the next event, and
            # a superseded head never gets one), so the head is offered
            # again as a takeover. A head whose last attempt may still be
            # billed is held for one ramp; the others are claimed by this
            # very tick (reclaim=True), so the PR is not left waiting.
            ready.update(follow_ready)
            if ready:
                # The head is queued again: claim it now, with the ramp
                # left to the scan that would otherwise be behind it.
                # #2175: keep one-shot semantics and sample a fresh
                # claim timestamp instead of reusing the tick start
                # (which may predate the drain/reconcile work).
                return self.run_once(
                    worker_id=worker_id,
                    reclaim=False,
                    ready_now=frozenset(ready),
                    once=once,
                )
            return None
        stop_renewal = threading.Event()
        stop_renewal.handle_depth = 1
        renewal = threading.Thread(
            target=self._renew_lease_loop,
            args=(claim, stop_renewal, worker_id),
            daemon=True,
        )
        renewal.start()
        self._retry_shorten_pending = False
        try:
            result = self._run_claimed(claim, current)
            handle_claim = getattr(self, "_handle_claim", None)
            # Compare the incarnation identity, not the whole JobClaim
            # dataclass: _run_claimed replaces budget_limit on its copy
            # before _run_held records the handle claim, so dataclass
            # equality was always False (#2273).
            handle_matches = (
                handle_claim is not None
                and handle_claim.job_id == claim.job_id
                and handle_claim.lease_token == claim.lease_token
            )
            if getattr(self, "_handle_expired", False) and handle_matches:
                # The hold retired the incarnation, not this result: its
                # own thread already offered the head, so only the
                # terminal status is left to publish.
                result = {
                    "job_id": claim.job_id,
                    "status": "blocked",
                    "reason": "attempt timed out",
                }
            else:
                if result is not None:
                    self._launch_after_leash(claim, current, result)
        finally:
            stop_renewal.handle_depth = 0
            stop_renewal.set()
            # #409: join without a cap. The thread is either in stop.wait
            # (wakes immediately) or in a renew bounded by the store's busy
            # timeout; letting it outlive run_once would extend a returned
            # retry_later lease after the shortened expiry.
            renewal.join()
        if self._retry_shorten_pending:
            self._retry_shorten_pending = False
            # #2228: serialize with the renewal thread's write. A renewal
            # blocked on the store lock finishes before join() returns
            # (#409), and this lock still guards against a renewal that
            # raced the stop; the renewal rechecks stop under this lock
            # and cannot start another update afterwards.
            if isinstance(result, dict) and result.get("status") == "retry_later":
                if self._lease_write_lock.acquire(timeout=_RETRY_SHORTEN_LOCK_WAIT_S):
                    try:
                        self._shorten_lease(claim, current)
                    finally:
                        self._lease_write_lock.release()
                else:
                    # A renewal stuck in a SQLite write must not hang the
                    # worker loop; leaving the full lease is safe (the
                    # claim scan recovers it after expiry).
                    logger.warning(
                        "retry scheduling skipped for job %s: "
                        "lease renewal still in progress",
                        claim.job_id,
                    )
        if isinstance(result, dict) and result.get("status") == "blocked":
            reason = result.get("reason")
            detail = reason if isinstance(reason, str) and reason else "unknown"
            logger.warning("delivery job %s blocked: %s", claim.job_id, detail)
        return result

    def _launch_after_leash(self, claim: JobClaim, now: float, result: dict) -> None:
        """Hand a head on after an incarnation ended with nothing ahead.

        A blocked incarnation has no next event: the head is superseded
        (a newer push never comes back) and its delivery already
        arrived, so only an aged sweep could ever retry it — and a
        ``reserved`` row left by a lease holder that vanished mid-send
        keeps the head out of the sweep's reach
        (:data:`RESURRECTION_ORPHAN_MIN_AGE_S`) until it is priced as
        an orphan. Without this, the PR keeps ``Pascal review blocked``
        until it is pushed to again.

        The reclaimed head gets a takeover job (``spawn``): ``received_at``
        puts its delivery row outside the per-head unique tuple, while
        the row it replaces keeps its state and ledger untouched, with
        the first reservation still released at ``0`` because nothing was
        ever sent. A takeover row is then skipped by the claim scan until
        it is :data:`_TAKEOVER_RAMP_S` old, so the head's lost send is
        priced as an orphan before anyone can claim it again. Once that
        has happened it is claimed and reviewed normally. A later webhook
        for the head still finds the row and resurrects it (an exact
        replay still dedupes), so the sweep never stamps a twin.
        """
        if self.dry_run or not claim.attempt:
            return
        # Only a block ends an incarnation; anything else (post_uncertain
        # and posting get the claim scan's lease recovery, retry_later
        # its backoff, skipped its result) already has a next pass on the
        # same job, so handing the head on would duplicate the work.
        if result.get("status") != "blocked":
            return
        if self._hand_ended(claim, result):
            return
        try:
            leftover = self.store.head_leftover(
                claim.repo,
                claim.number,
                claim.head_sha,
                pass_mode=claim.pass_mode,
            )
        except Exception as exc:  # noqa: BLE001 — the sweep retries later
            logger.warning(
                "leftover check for %s#%s failed (%s)", claim.repo, claim.number, exc
            )
            return
        reason = str(result.get("reason") or result.get("status") or "")
        # The reason token, not the raw string: a detail suffix ("...:
        # <detail>") must classify the same as the bare reason.
        reason_key = reason.split(":", 1)[0].strip()
        if leftover is None or not leftover["has_reserved"]:
            # Every attempt is accounted for (or provably not sent):
            # nothing can be priced twice, so the head is offered again
            # at once. A reserved attempt still may be billable, so that
            # shape takes the default ramp below (#2224).
            # #2209: a block reached AFTER a billed send whose attestation
            # cannot be proven can be caused by a TRANSIENT provider
            # condition (the live trigger was a 502 flap), so that hand-on
            # stays ramped — an unramped takeover is claimable on the very
            # next tick and re-bills a full review per tick forever, while
            # a ramped one self-heals at a bounded rate once it clears.
            # This is the one accounted reason that can be transient.
            follow = _follow_from(
                claim,
                first_seen=now,
                ramp=reason_key == "attestation unavailable",
                origin="leash",
            )
        else:
            follow = _follow_from(claim, first_seen=now, origin="leash")
        self._enqueue_follow_up(follow, reason_key or "blocked")

    def _hand_ended(self, claim: JobClaim, result: dict) -> bool:
        """True when a block is about this head, not its transport.

        A merged or closed PR, a changed head, an unknown pass mode or
        prompt version, a git host that rejected the whole review
        (400/401/403/404/422), and the deterministic pre-send refusals
        end the work for reasons a retry meets again, so they stay
        explicit-retry-only (#2101). Every other block is transport- or
        config-shaped and gets the head handed on, ramped while the last
        attempt may still be billable.

        The match is exact on the reason token the worker writes —
        everything before the first ``:``, which may carry detail — so
        neither a detail-carrying variant of a known token nor a
        transport message that merely starts with one of these words is
        misclassified.
        """
        return _reason_ended(result.get("reason"))

    def _enqueue_follow_up(self, follow: dict, reason: str) -> set[str] | None:
        """Queue one head as a takeover job.

        The delivery id carries the retired incarnation's nonce, so a
        second takeover of the same head is a new delivery while a
        retried mark of this one still dedupes; ``received_at`` makes it
        a spawn, so it never collides with the row it replaces.

        Returns the queued job id, an EMPTY set when the delivery id was
        already recorded (a duplicate — the takeover is durably queued,
        so the mark is satisfied), or None when the store call failed
        (the mark must be kept for the next tick) (#2274).
        """
        try:
            generations = self.store.takeover_generations(
                follow["repo"],
                follow["number"],
                follow["head_sha"],
                pass_mode=follow.get("pass_mode") or "single",
                origin=None,
            )
        except Exception as exc:  # noqa: BLE001 — keep the mark and retry
            logger.warning(
                "takeover generation check for %s#%s@%s failed (%s)",
                follow["repo"],
                follow["number"],
                follow["head_sha"][:8],
                exc,
            )
            return None
        if generations >= _MAX_TAKEOVER_GENERATIONS:
            logger.warning(
                "takeover generation cap reached for %s#%s@%s; leaving the head "
                "dead-lettered until a new push or explicit review",
                follow["repo"],
                follow["number"],
                follow["head_sha"][:8],
            )
            return set()
        delivery_id = _takeover_delivery_id(follow)
        try:
            queued = self.store.enqueue_review(
                delivery_id=delivery_id,
                payload_sha256=hashlib.sha256(delivery_id.encode("utf-8")).hexdigest(),
                repo=follow["repo"],
                number=follow["number"],
                head_sha=follow["head_sha"],
                installation_id=follow["installation_id"],
                prompt_version=PROMPT_VERSION,
                pass_mode=follow["pass_mode"],
                allow_draft=follow["allow_draft"],
                spawn=True,
                received_at=(
                    follow["first_seen"]
                    if follow.get("ramp", True) and follow.get("first_seen") is not None
                    else _NO_TAKEOVER_RAMP
                ),
                supersedes_job_id=follow.get("nonce"),
            )
            return {queued.job_id} if queued.created else set()
        except Exception as exc:  # noqa: BLE001 — the sweep/next tick retries
            logger.warning(
                "takeover of %s#%s@%s (%s) failed (%s)",
                follow["repo"],
                follow["number"],
                follow["head_sha"][:8],
                reason,
                exc,
            )
            # Keep the mark: the next unclaimed tick retries it. Dedupe
            # by head/nonce (the follow dict) so a retried failure does
            # not enqueue the same mark twice, while a different head's
            # mark is preserved rather than overwritten (#2329).
            if not any(
                existing_follow == follow for existing_follow, _ in self._follow_up
            ):
                self._follow_up.append((follow, reason))
            return None

    def _retry_free_unparseable(self, claim: JobClaim, reason: str) -> None:
        """Ask again when an unusable answer cost nothing.

        A $0 route can answer with an advert or a consent prompt instead of
        JSON. A fresh incarnation sends again (this one would replay its
        stored answer), bounded by the takeover generation cap. Priced
        answers stay blocked until an explicit ``@pascal review``.
        """
        try:
            attempts = self.store.spend_attempts(claim.job_id)
            # A provably-not-sent route fallback cost nothing; a
            # still-reserved one is unpriced.
            free = bool(attempts) and all(
                attempt["state"] == "not_sent"
                or (attempt["state"] == "settled" and float(attempt["actual_usd"]) == 0)
                for attempt in attempts
            )
        except Exception as exc:  # noqa: BLE001 — the block already stands
            logger.warning("unparseable retry check failed (%s)", exc)
            return
        if free:
            self._enqueue_follow_up(
                _follow_from(claim, ramp=False, origin="unparseable"), reason
            )

    def _retry_follow_ups(self) -> set[str]:
        """Re-enqueue every pending follow-up; keep only failed marks.

        Returns the job ids newly made ready. A mark the store already
        durably recorded is delivered and cleared too (#2274); a failed
        one stays for the next unclaimed tick without blocking the rest.
        """
        ready: set[str] = set()
        for mark in list(self._follow_up):
            queued = self._enqueue_follow_up(*mark)
            if queued is None:
                continue
            # The mark is delivered (or already durably recorded as a
            # duplicate): clear it before the recursive claim pass so
            # the re-claimed row does not re-enqueue.
            if mark in self._follow_up:
                self._follow_up.remove(mark)
            ready.update(queued)
        return ready

    def _mark_progress(self) -> None:
        """Record observable review-pipeline progress (#673).

        Called at tick entry and at meaningful pipeline boundaries (PR
        fetched, model pass returned, result stored, review POST
        completed). The renewal thread consults this count before
        refreshing the heartbeat, so liveness tracks real work instead
        of the renewal thread's own wait loop.
        """
        with self._progress_lock:
            self._progress_count += 1

    def _record_heartbeat(self, worker_id: str, now: float) -> None:
        """Refresh this worker's liveness row (#568).

        Best-effort like the retention sweep: a heartbeat failure is
        logged, never allowed to stop the drain — liveness is an
        observability signal, and a store hiccup here is exactly the
        kind of transient fault the tick should ride through (the
        stale heartbeat will still surface if the fault persists).
        """
        try:
            self.store.record_worker_heartbeat(worker_id, now=now)
        except Exception as exc:  # noqa: BLE001 — heartbeat must not block the drain
            logger.warning("worker heartbeat write failed: %s", exc)

    def _maybe_prune_retention(
        self, now: float, monotonic_now: float | None = None
    ) -> None:
        """Hourly retention sweep when retention_days is configured (#455).

        Best-effort like the rest of the drain: a sweep failure is
        logged, never allowed to stop command/job processing. Scheduling
        uses a ``time.monotonic()`` deadline (#488), so a wall-clock NTP
        step cannot suppress the sweep for days or trigger it early; the
        row-age cutoff itself stays wall-based (rows carry wall stamps).
        The deadline advances on failure too, with exponential backoff
        capped at the normal interval, so a persistently locked DB does
        not tax every poll with a busy-timeout wait. Disabled entirely
        when retention_days is None.
        """
        if self.retention_days is None:
            return
        mono = time.monotonic() if monotonic_now is None else monotonic_now
        if self._next_retention_at is None or mono >= self._next_retention_at:
            # #476: before any sweep, look for a newer one by another process
            # (`worker --once` from cron) and wait an interval from that one.
            # Polls before the deadline never sweep, so they need no read.
            try:
                last = self.store.retention_last_swept()
            except Exception as exc:  # noqa: BLE001 — sweep must not block the drain
                logger.warning("ledger retention throttle check failed: %s", exc)
                last = None
            # Ignore a time ahead of the clock (a clock step, a corrupt row): it
            # would hold the sweep back until the clock catches up. Ignore this
            # process's own sweep too: the monotonic clock times that (#488).
            if last is not None and last <= now and last != self._saved_sweep_at:
                self._next_retention_at = mono + _RETENTION_INTERVAL_S - (now - last)
        if self._next_retention_at is not None and mono < self._next_retention_at:
            return
        try:
            pruned = self.store.prune_retention(
                max_age_seconds=self.retention_days * 86400.0, now=now
            )
        except Exception as exc:  # noqa: BLE001 — sweep must not block the drain
            self._retention_failures += 1
            # The interval is the real cap; the one on the exponent only keeps
            # 2**n from overflowing a float after a thousand failures.
            delay = min(
                _RETENTION_INTERVAL_S,
                _RETENTION_RETRY_BASE_S * (2 ** min(self._retention_failures - 1, 10)),
            )
            self._next_retention_at = mono + delay
            logger.warning("ledger retention sweep failed: %s", exc)
            return
        self._retention_failures = 0
        self._next_retention_at = mono + _RETENTION_INTERVAL_S
        try:
            self.store.record_retention_sweep(now)
            self._saved_sweep_at = now
        except Exception as exc:  # noqa: BLE001 — sweep must not block the drain
            logger.warning("ledger retention sweep timestamp write failed: %s", exc)
        if (
            pruned["webhook_deliveries"]
            or pruned["pascal_commands"]
            or pruned.get("worker_heartbeats")
        ):
            logger.info("ledger retention pruned %s", pruned)

    def _maybe_reconcile(self, now: float, *, worker_id: str | None = None) -> None:
        """Periodic missed-webhook reconciliation (#1772), best-effort.

        The review queue is fed exclusively by live webhooks, so a
        lost opened/synchronize delivery (server down past GitHub's
        redelivery window, app installed after the PR opened, a
        deploy restarting the listener mid-delivery) leaves that PR
        head unreviewed indefinitely with no symptom. On a slow
        cadence this rescans the open PRs of every known repo and
        re-enqueues each non-draft head through the store's idempotent
        enqueue_review — already-reviewed heads dedupe to a no-op and
        _current_pr re-validates draft/closed/head before any spend.

        Like the retention sweep a failure is logged, never allowed
        to stop the drain; a clean pass waits the full interval and a
        pass with a failing repo waits a bounded retry delay instead
        of being rescanned every tick against a sick API.
        """
        # #1789: 0 disables the sweep (strict webhook-only opt-out),
        # including the scheduled redo pass that shares the open-PR
        # listing. Otherwise the two cadences are independent: redos
        # default to 30 minutes and can be tuned faster or slower than
        # the missed-webhook reconcile interval.
        if self.reconcile_interval_s <= 0:
            return
        reconcile_due = (
            self._last_reconcile_at is None
            or now - self._last_reconcile_at >= self.reconcile_interval_s
        )
        redo_due = self.redo_interval_s > 0 and (
            self._last_redo_at is None
            or now - self._last_redo_at >= self.redo_interval_s
        )
        if not reconcile_due and not redo_due:
            return
        list_open = getattr(self.github, "list_open_pull_requests", None)
        if list_open is None:
            return
        try:
            known = self.store.known_repos()
        except Exception as exc:  # noqa: BLE001 — sweep must not block the drain
            # A sick store gets the same bounded retry as a failing
            # repo list, not an every-tick re-query (Pascal, PR #1774).
            if reconcile_due:
                self._last_reconcile_at = self._reconcile_failed_at(now)
            if redo_due:
                retry_s = min(_RECONCILE_FAILURE_RETRY_S, self.redo_interval_s)
                self._last_redo_at = now - (self.redo_interval_s - retry_s)
            logger.warning("reconciliation sweep skipped (%s)", exc)
            return
        # #1780: also discover repos the app is installed on with ZERO
        # ledger history (fresh install whose first webhook was lost).
        # GitHub-only (JWT app endpoints); GitLab stays ledger-bounded.
        # A discovery failure degrades to the ledger repos, never fails
        # the sweep.
        discover = getattr(self.github, "list_installation_repos", None)
        if discover is not None:
            try:
                discovered = discover()
            except Exception as exc:  # noqa: BLE001 — fall back to ledger repos
                logger.warning(
                    "reconciliation repo discovery failed (%s); using ledger repos",
                    exc,
                )
                discovered = []
            if isinstance(discovered, list):
                seen = set(known)
                merged = list(known)
                for pair in discovered:
                    if (
                        isinstance(pair, tuple)
                        and len(pair) == 2
                        and isinstance(pair[0], str)
                        and pair[0]
                        and not isinstance(pair[1], bool)
                        and isinstance(pair[1], int)
                        and pair[1] > 0
                        and pair not in seen
                    ):
                        seen.add(pair)
                        merged.append(pair)
                known = merged
        # #1783: PASCAL_ALLOWED_INSTALLATIONS is enforced at webhook intake,
        # and the sweep must honor the same boundary — a de-listed
        # installation's repos are skipped before listing/enqueueing so the
        # sweep never bills reviews for an installation the operator removed.
        allowed = allowed_installations()
        if allowed is not None:
            kept = [pair for pair in known if pair[1] in allowed]
            skipped = {pair[1] for pair in known if pair[1] not in allowed}
            if skipped:
                logger.warning(
                    "reconciliation skipped de-listed installation(s): %s",
                    ", ".join(str(i) for i in sorted(skipped, key=str)),
                )
            known = kept
        enqueued = 0
        redone = 0
        failed = False
        # #1782: one overall deadline for the pass (monotonic). Checked
        # before each repo so a slow/sick API cannot hold the tick for
        # the whole 20-repo window; whatever was enqueued is kept.
        pass_started = time.monotonic()
        deadline = pass_started + _RECONCILE_PASS_DEADLINE_S
        # Rotating window (Pascal, PR #1774): the scan bound is
        # per-pass, not a permanent cut-off — advance a cursor over
        # the known-repo ordering so successive passes cover
        # different repos and a dormant repo past the first window
        # is still eventually scanned. Wraps when the tail is done.
        total = len(known)
        rotated = total > _RECONCILE_MAX_REPOS
        offset = self._reconcile_cursor % total if total else 0
        if rotated:
            ordered = known[offset:] + known[:offset]
        else:
            ordered = list(known)
        # #1787: carry repos whose list call failed on the previous pass
        # to the front of this window so the bounded 60s retry re-lists
        # them, while still advancing the rotating cursor so a
        # permanently sick repo cannot pin the window and starve the
        # tail.
        carried = [pair for pair in self._reconcile_retry if pair in known]
        # #2114 (Pascal review): cap carried pairs at MAX - 1 so the
        # window always keeps at least one slot for the rotating
        # ordering. Otherwise 20+ permanently failing pairs would fill the
        # window every pass and the ordered set would never move, so
        # other repos would never be scanned.
        carried_slot = carried[: _RECONCILE_MAX_REPOS - 1]
        carried_set = set(carried_slot)
        ordered_new = [pair for pair in ordered if pair not in carried_set][
            : _RECONCILE_MAX_REPOS - len(carried_slot)
        ]
        window = carried_slot + ordered_new
        # #2114: the cursor advances only over ordered entries actually
        # consumed in this window; carried (failed) pairs occupy window
        # slots but must not consume rotating positions, or the
        # displaced tail is skipped forever. #2178: it must also not
        # advance past ordered entries the examined/enqueue cap cut
        # off, and a repo whose listing was truncated stays at the
        # cursor so the next pass resumes it from its saved entry.
        positions = {pair: i for i, pair in enumerate(ordered)} if rotated else {}
        ordered_new_set = set(ordered_new)
        last_processed_pos: int | None = None
        truncated_repo: tuple[str, int] | None = None
        failed_repos: list[tuple[str, int]] = []

        def check_pass_budget() -> None:
            # #1782: refresh the worker heartbeat during a long sweep so
            # the dashboard does not report a live, sweeping worker as
            # dead (timestamp uses real elapsed monotonic time from the
            # tick's `now`, fake-clock friendly), and abort once the
            # pass wall-clock budget is spent. Called before each repo
            # AND before each listing page (via on_page) so a single
            # repo's paginated listing cannot run unbounded (#1782
            # review).
            if worker_id is not None:
                self._record_heartbeat(
                    worker_id, now + (time.monotonic() - pass_started)
                )
            if time.monotonic() >= deadline:
                raise _ReconcilePassExpired()

        # #1782 (Pascal review): the pre-repo budget check can expire before
        # the first repo when the tick's prologue (_drain_commands, retention)
        # already ate the budget. That is a skipped pass, not a failing API,
        # so it must not take the bounded failure retry — a consistently slow
        # prologue would otherwise keep the whole sweep backing off.
        deadline_lapsed_before_repo = False
        for repo_index, (repo, installation_id) in enumerate(window):
            # #1782: out of wall-clock budget — stop listing, keep
            # whatever was already enqueued, and mark the pass failed so
            # the bounded retry cadence applies instead of hammering a
            # sick API every tick.
            try:
                check_pass_budget()
            except _ReconcilePassExpired:
                failed = True
                if repo_index == 0:
                    deadline_lapsed_before_repo = True
                # Unreached repos go first on the next pass.
                failed_repos.extend(window[repo_index:])
                logger.warning(
                    "reconciliation pass deadline (%.1fs) reached before "
                    "repo %s of %s; deferring the remaining %s repo(s)",
                    _RECONCILE_PASS_DEADLINE_S,
                    repo_index + 1,
                    len(window),
                    len(window) - repo_index,
                )
                break
            # Enqueue budget spent: stop listing further repos too,
            # not just enqueueing from them (each list_open is
            # paginated). The examined bound is per-repo (below), so
            # it no longer stops the sweep from reaching later repos.
            if enqueued >= _RECONCILE_MAX_ENQUEUES:
                break
            pair = (repo, installation_id)
            # #1791: a permanently dead (repo, installation_id) pair (e.g.
            # a stale ledger row from an old installation after a
            # reinstall) must not pin the sweep into its 60s retry
            # cadence forever. Back off per pair: after each failure the
            # pair is skipped until its exponential retry time, and a
            # pass with only skipped pairs is clean (full interval).
            next_try = self._reconcile_pair_next_try.get(pair)
            if next_try is not None and now < next_try:
                continue
            try:
                pulls = list_open(repo, installation_id, on_page=check_pass_budget)
            except _ReconcilePassExpired:
                failed = True
                # Back this pair off, or a repo slow enough to spend the
                # whole budget would starve the ones behind it every pass;
                # those go first next time.
                self._record_reconcile_pair_failure(pair, now)
                failed_repos.extend(window[repo_index:])
                logger.warning(
                    "reconciliation pass deadline (%.1fs) reached while "
                    "listing %s; deferring the remaining %s repo(s)",
                    _RECONCILE_PASS_DEADLINE_S,
                    repo,
                    len(window) - repo_index,
                )
                break
            except Exception as exc:  # noqa: BLE001 — per-repo degrade
                failed = True
                self._record_reconcile_pair_failure(pair, now)
                failed_repos.append((repo, installation_id))
                logger.warning(
                    "reconciliation list failed for %s (installation %s: %s);"
                    " backing off pair",
                    repo,
                    installation_id,
                    exc,
                )
                continue
            if not isinstance(pulls, list):
                failed = True  # malformed response = failed pass (Pascal, PR #1774)
                self._record_reconcile_pair_failure(pair, now)
                failed_repos.append((repo, installation_id))
                logger.warning(
                    "reconciliation list for %s was not a list; backing off pair",
                    repo,
                )
                continue
            self._reconcile_pair_failures.pop(pair, None)
            self._reconcile_pair_next_try.pop(pair, None)
            if rotated and pair in ordered_new_set:
                pos = positions[pair]
                last_processed_pos = (
                    pos if last_processed_pos is None else max(last_processed_pos, pos)
                )
            # #2178: resume the listing after the last PR examined by
            # the previous pass's per-repo examined cap so PRs past the
            # cap are reached. The cursor holds the PR number (not an
            # index) so entries shifting when another PR closes cannot
            # be skipped; if that PR is gone, rescan from the start
            # (dedupe makes the rescan cheap and nothing is missed).
            # The cap is per-repo: every repo in the window is examined
            # each pass, and a truncated repo's cursor lets the next
            # pass pick up where this one stopped.
            cursor_number = self._reconcile_pull_cursor.get(pair)
            start = 0
            if cursor_number is not None:
                for index, pull in enumerate(pulls):
                    if isinstance(pull, dict) and pull.get("number") == cursor_number:
                        start = index + 1
                        break
            if start >= len(pulls):
                start = 0
            ordered_pulls = pulls[start:]
            candidates = []
            examined_here = 0
            last_examined: int | None = None
            truncated = False
            for pull in ordered_pulls:
                if examined_here >= _RECONCILE_MAX_EXAMINED:
                    truncated = True
                    break
                examined_here += 1
                if isinstance(pull, dict) and isinstance(pull.get("number"), int):
                    last_examined = pull["number"]
                candidate = self._reconcile_candidate(repo, pull)
                if candidate is not None:
                    candidates.append(candidate)
            if (
                truncated
                and start + examined_here < len(pulls)
                and last_examined is not None
            ):
                self._reconcile_pull_cursor[pair] = last_examined
                truncated_repo = pair
            else:
                self._reconcile_pull_cursor.pop(pair, None)
            if not candidates:
                continue
            # #1813: one read-only batch lookup per repo keeps the sweep
            # from taking a SQLite write transaction for every open head
            # that is already delivered (the common steady state).
            try:
                noops = self.store.reconcile_noop_delivery_ids(
                    [
                        (
                            delivery_id,
                            hashlib.sha256(delivery_id.encode("utf-8")).hexdigest(),
                        )
                        for _, _, delivery_id in candidates
                    ],
                    now=now,
                )
            except Exception as exc:  # noqa: BLE001 — pre-check is an optimization
                logger.warning(
                    "reconciliation dedupe pre-check failed for %s (%s);"
                    " falling back to enqueue_review",
                    repo,
                    exc,
                )
                noops = set()
            for number, head_sha, delivery_id in candidates:
                if enqueued >= _RECONCILE_MAX_ENQUEUES:
                    break
                if delivery_id in noops:
                    # Already delivered heads normally dedupe to a no-op,
                    # but the slower redo cadence still checks them for a
                    # review that never posted (complete/failed/blocked).
                    if redo_due and enqueued < _RECONCILE_MAX_ENQUEUES:
                        if self._enqueue_scheduled_redo(
                            repo, installation_id, number, head_sha
                        ):
                            enqueued += 1
                            redone += 1
                    continue
                # #1785: a head already reviewed under an earlier prompt
                # version is a prior review, not a missed webhook — a
                # routine PROMPT_VERSION bump must not make the sweep
                # re-review every open head. Heads with a job at the
                # current version still flow through (dedupe + #2031
                # resurrection). Checked after the batch no-op skip so
                # already-delivered heads cost one read query per repo,
                # not one per head (#1813).
                if reconcile_due:
                    skip_reconcile = False
                    try:
                        # Reconcile-enqueued jobs carry the "single" sentinel
                        # pass_mode, so _review resolves their mode from
                        # settings.pass_mode (same rule as here) and records
                        # executed_version accordingly.
                        current_version = (
                            EXPERTS_PROMPT_VERSION
                            if getattr(self.settings, "pass_mode", "single")
                            == "experts"
                            else self.settings.prompt_version
                        )
                        if self.store.has_other_prompt_version_jobs(
                            repo, number, head_sha, current_version
                        ):
                            skip_reconcile = True
                    except Exception as exc:  # noqa: BLE001 — one head must not block the sweep
                        logger.warning(
                            "reconciliation prompt-version check failed for %s#%s (%s);"
                            " skipping",
                            repo,
                            number,
                            exc,
                        )
                        skip_reconcile = True
                    if not skip_reconcile and self._enqueue_reconciled(
                        repo, installation_id, number, head_sha, delivery_id
                    ):
                        enqueued += 1
                if redo_due and enqueued < _RECONCILE_MAX_ENQUEUES:
                    if self._enqueue_scheduled_redo(
                        repo, installation_id, number, head_sha
                    ):
                        enqueued += 1
                        redone += 1
        if rotated:
            if truncated_repo is not None and truncated_repo in ordered_new_set:
                # Resume this repo's listing next pass before moving on.
                # positions[] is relative to the rotated `ordered` list,
                # so convert back to absolute coordinates (#2178).
                self._reconcile_cursor = (offset + positions[truncated_repo]) % total
            elif last_processed_pos is not None:
                advance = last_processed_pos + 1
                if advance >= total:
                    advance = 1
                self._reconcile_cursor = (offset + advance) % total
            elif ordered_new:
                # No ordered entry was reachable this pass (e.g. all
                # skipped by per-pair backoff): keep the old stride.
                advance = max(positions[pair] for pair in ordered_new) + 1
                if advance >= total:
                    advance = 1
                self._reconcile_cursor = (offset + advance) % total
            else:
                # Every slot was carried; still rotate by one position so
                # other repos are not starved by permanently failing
                # pairs, without striding past unscanned ones.
                self._reconcile_cursor = (offset + 1) % total
        # Cadence on every pass, failure or not (Pascal, PR #1774):
        # a clean pass waits the full interval; a pass with a
        # failing repo waits a bounded retry delay instead of being
        # stale (= every-tick rescan of up to 20 repos against a
        # permanently sick API, e.g. a revoked installation).
        self._reconcile_retry = failed_repos
        if reconcile_due:
            if failed and not deadline_lapsed_before_repo:
                self._last_reconcile_at = self._reconcile_failed_at(now)
            else:
                self._last_reconcile_at = now
        if redo_due:
            if failed and not deadline_lapsed_before_repo:
                retry_s = min(_RECONCILE_FAILURE_RETRY_S, self.redo_interval_s)
                self._last_redo_at = now - (self.redo_interval_s - retry_s)
            else:
                self._last_redo_at = now
        missed = enqueued - redone
        if missed:
            logger.info("reconciliation enqueued %s missed review(s)", missed)
        if redone:
            logger.info("scheduled redo enqueued %s review(s)", redone)

    def _record_reconcile_pair_failure(self, pair: tuple[str, int], now: float) -> None:
        """Exponentially back off a failing (repo, installation_id) pair (#1791)."""
        count = self._reconcile_pair_failures.get(pair, 0) + 1
        self._reconcile_pair_failures[pair] = count
        delay = min(
            _RECONCILE_FAILURE_RETRY_S * (2 ** min(count - 1, 10)),
            _RECONCILE_PAIR_MAX_BACKOFF_S,
        )
        self._reconcile_pair_next_try[pair] = now + delay

    def _reconcile_failed_at(self, now: float) -> float:
        """Retry-after mark for a failed pass: bounded delay, not a hot loop."""
        # #1789: honor the configured interval, capped by the retry delay
        # so a short configured cadence still retries within one interval.
        retry_s = min(_RECONCILE_FAILURE_RETRY_S, self.reconcile_interval_s)
        return now - (self.reconcile_interval_s - retry_s)

    def _reconcile_candidate(self, repo: str, pull) -> tuple[int, str, str] | None:
        """Validate one listed open head and derive its reconcile delivery id.

        The platform record is re-validated with the same shape guards
        the command path uses (#874): a non-dict entry, a bool/float
        number, a non-open/draft state, or a non-hex head SHA is
        skipped — enqueue_review's own validation would raise and
        poison the sweep. Delivery ids are deterministic per head so
        a rescan dedupes at the delivery row too.
        """
        if not isinstance(pull, dict):
            return None
        number = pull.get("number")
        head = pull.get("head")
        if (
            isinstance(number, bool)
            or not isinstance(number, int)
            or number <= 0
            or pull.get("state") != "open"
            or pull.get("draft") is not False
            or not isinstance(head, dict)
            or not isinstance(head.get("sha"), str)
            or not _SHA_RE.fullmatch(head["sha"])
        ):
            return None
        # Keep the legacy identity whenever it fits the store's 128-char
        # delivery-id cap so pre-deploy reconcile rows still dedupe at the
        # delivery row (#1786 review); only long repo names that could
        # never have produced a legacy row (enqueue raised on validation)
        # fall back to a digest of the same identity.
        legacy_id = f"reconcile:{repo}#{number}:{head['sha']}:{PROMPT_VERSION}"
        if len(legacy_id) <= 128:
            delivery_id = legacy_id
        else:
            seed = f"{repo}#{number}:{head['sha']}:{PROMPT_VERSION}"
            delivery_id = (
                f"reconcile:{hashlib.sha256(seed.encode('utf-8')).hexdigest()}"
            )
        return number, head["sha"], delivery_id

    def _enqueue_reconciled(
        self,
        repo: str,
        installation_id: int,
        number: int,
        head_sha: str,
        delivery_id: str,
    ) -> bool:
        """Enqueue one validated reconcile head; True iff created/resurrected."""
        try:
            result = self.store.enqueue_review(
                delivery_id=delivery_id,
                payload_sha256=hashlib.sha256(delivery_id.encode("utf-8")).hexdigest(),
                repo=repo,
                number=number,
                head_sha=head_sha,
                installation_id=installation_id,
                prompt_version=PROMPT_VERSION,
                pass_mode="single",
            )
        except Exception as exc:  # noqa: BLE001 — one bad head must not wedge the sweep
            logger.warning(
                "reconciliation enqueue failed for %s#%s (%s); skipping",
                repo,
                number,
                exc,
            )
            return False
        # #2058: a rescued dead-lettered/blocked job is queued work
        # (it will be claimed and billed) just like a fresh job, so it
        # must consume the per-pass reconcile enqueue budget.
        return bool(result.created or result.resurrected)

    def _enqueue_scheduled_redo(
        self,
        repo: str,
        installation_id: int,
        number: int,
        head_sha: str,
    ) -> bool:
        """Enqueue one bounded fresh review for an open head that never posted."""
        if self.dry_run:
            # Automatic retry paths (takeover, attempt-hold, dead-letter)
            # never spawn fresh jobs under dry_run; a dry-run redo would
            # bill a model run and then leave a dry_run result that masks
            # the unposted head from the live sweep.
            return False
        try:
            attempt = self.store.head_scheduled_redo(repo, number, head_sha)
        except Exception as exc:  # noqa: BLE001 — one head must not block the sweep
            logger.warning(
                "scheduled retry lookup failed for %s#%s (%s); skipping",
                repo,
                number,
                exc,
            )
            return False
        if attempt is None:
            return False
        try:
            leftover = self.store.head_leftover(
                repo, number, head_sha, pass_mode="single"
            )
        except Exception as exc:  # noqa: BLE001 — one head must not block the sweep
            logger.warning(
                "scheduled retry leftover check failed for %s#%s (%s); skipping",
                repo,
                number,
                exc,
            )
            return False
        # Mirror takeover ramp semantics (#2224): if a prior incarnation
        # may still have a billable reservation in flight, hold the redo
        # until the reservation bound rather than billing the head again
        # immediately. No unresolved reservation -> claimable at once.
        ramp_origin = (
            time.time()
            if leftover is not None and leftover["has_reserved"]
            else _NO_TAKEOVER_RAMP
        )
        delivery_id = _redo_delivery_id(repo, number, head_sha, attempt)
        try:
            result = self.store.enqueue_review(
                delivery_id=delivery_id,
                payload_sha256=hashlib.sha256(delivery_id.encode("utf-8")).hexdigest(),
                repo=repo,
                number=number,
                head_sha=head_sha,
                installation_id=installation_id,
                prompt_version=PROMPT_VERSION,
                pass_mode="single",
                spawn=True,
                received_at=ramp_origin,
            )
        except Exception as exc:  # noqa: BLE001 — one bad head must not wedge the sweep
            logger.warning(
                "scheduled retry enqueue failed for %s#%s (%s); skipping",
                repo,
                number,
                exc,
            )
            return False
        return bool(result.created)

    def _renew_lease_loop(
        self,
        claim: JobClaim,
        stop: threading.Event,
        worker_id: str = "review-worker",
    ) -> None:
        """Extend the claim lease periodically while a review runs (#67).

        A long review must not lose its lease mid-flight and be
        double-claimed by another worker. Renewal failures (lease
        already lost/finished) are logged and retried next tick until
        stopped; the claim-token checks in finish() remain the guard.
        Renewal is bounded by a total lease-age cap so a hung review
        cannot hold its lease forever past the dead-letter path.

        Also refreshes the worker heartbeat (#568 review): a busy tick
        (fetch + LLM review + posting) routinely exceeds the 60s
        staleness threshold, so a heartbeat written only at tick entry
        would age out mid-work and flap worker_alive=false on a
        healthy worker. The refresh runs on its own short slice
        (_HEARTBEAT_REFRESH_S) inside the renewal wait, so lease
        renewal keeps its lease_seconds/3 cadence unchanged.

        The heartbeat is refreshed only when the pipeline recorded
        observable progress since the previous slice (#673): the
        renewal thread previously ticked its own liveness, masking a
        main/review thread wedged in a slow-drip call until the full
        renewal deadline instead of the staleness threshold.
        """
        interval = max(0.05, self.lease_seconds / 3)
        # Never sleep past a renewal: slice at the heartbeat cadence,
        # capped by the renewal interval itself.
        slice_s = min(interval, _HEARTBEAT_REFRESH_S)
        deadline = time.monotonic() + max(4 * self.lease_seconds, _MAX_TOTAL_LEASE_S)
        next_renewal = time.monotonic() + interval
        consecutive_failures = 0
        last_progress = 0
        while not stop.is_set():
            # Refresh the heartbeat in short slices so a long job stays
            # visibly alive; stop.wait returns True promptly on shutdown.
            # Lease renewal itself keeps the interval cadence above.
            if stop.wait(slice_s):
                return
            with self._progress_lock:
                progress = self._progress_count
            if progress != last_progress:
                last_progress = progress
                self._record_heartbeat(worker_id, time.time())
            if time.monotonic() < next_renewal:
                continue
            if time.monotonic() >= deadline:
                logger.warning(
                    "lease renewal giving up for job %s after max lease age; "
                    "letting it expire for reclaim",
                    claim.job_id,
                )
                return
            try:
                with self._lease_write_lock:
                    if stop.is_set():
                        return
                    renewed = self.store.renew_lease(
                        claim.job_id,
                        claim.lease_token,
                        lease_seconds=self.lease_seconds,
                    )
            except Exception as exc:  # noqa: BLE001 — retry next tick
                # Retry on the next heartbeat slice, not a full
                # interval later (#979): two transient failures must
                # not guarantee lease loss at default settings.
                next_renewal = time.monotonic() + slice_s
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    # Persistent (not transient) failure: the lease will
                    # expire unrenewed — surface it loudly, keep trying.
                    logger.warning(
                        "lease renewal for job %s failing repeatedly (%s); "
                        "lease may expire and be reclaimed",
                        claim.job_id,
                        type(exc).__name__,
                    )
                else:
                    logger.debug(
                        "lease renewal for %s failed (%s)",
                        claim.job_id,
                        type(exc).__name__,
                    )
                continue
            consecutive_failures = 0
            next_renewal = time.monotonic() + interval
            if not renewed:
                logger.warning("lease renewal lost for job %s", claim.job_id)
                return

    def _renew_command_loop(
        self, command_id: str, claim_token: str, stop: threading.Event
    ) -> None:
        """Extend a live command claim periodically while handling (#1077).

        Mirrors _renew_lease_loop for review jobs: ticks at a third of
        the store's command lease while the handler runs, so a slow
        handler never loses its claim to a second poller. Stops when
        the stream signals stop or the claim is no longer ours.
        Renewal failures are retried next tick; persistent failure
        just means the claim may expire — finish-time token checks in
        mark_command_processed remain the guard.
        """
        interval = max(0.05, self.store._COMMAND_LEASE_S / 3)
        # #1404: mirror _renew_lease_loop's total-age cap — a hung
        # handler must eventually stop renewing so the command's claim
        # expires and another worker can re-offer it.
        deadline = time.monotonic() + max(
            4 * self.store._COMMAND_LEASE_S, _MAX_TOTAL_LEASE_S
        )
        consecutive_failures = 0
        while not stop.wait(interval):
            if time.monotonic() >= deadline:
                logger.warning(
                    "command claim renewal for %s hit the total age cap; "
                    "letting the claim expire",
                    command_id,
                )
                return
            try:
                renewed = self.store.renew_command_claim(command_id, claim_token)
            except Exception as exc:  # noqa: BLE001 — retry next tick
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    logger.warning(
                        "command claim renewal for %s failing repeatedly (%s); "
                        "claim may expire and be reclaimed",
                        command_id,
                        type(exc).__name__,
                    )
                else:
                    logger.debug(
                        "command claim renewal for %s failed (%s)",
                        command_id,
                        type(exc).__name__,
                    )
                continue
            consecutive_failures = 0
            if not renewed:
                logger.warning("command claim renewal lost for %s", command_id)
                return

    def _run_claimed(self, claim: JobClaim, current: float) -> dict:
        try:
            # A budget row already registered for this job governs its
            # spend ceiling immutably (#358): re-asserting the (possibly
            # changed since enqueue) env budget would raise
            # SpendSettlementConflict before _resume can reconcile even
            # a posting/posted result, wedging the job on every reclaim
            # until it dead-letters. Only set the budget when absent;
            # the stored limit is then the job's ceiling (see _review:
            # the split-mode per-RPC cap derives from it).
            # #1727: parse the stored limit INSIDE the guard. The
            # conversion used to sit outside it, so a corrupt
            # limit_usd escaped raw: 'junk' raised InvalidOperation
            # (an ArithmeticError, NOT ValueError) past the clean
            # handling into the retry path, burning attempts to
            # dead-letter, and 'Infinity' became an unbounded
            # claim.budget_limit. Both now degrade to the same
            # ValueError arm as a missing/unconfigured budget row,
            # but a corrupt row is NOT missing: it raises
            # BudgetExceeded below, which the outer handlers block
            # deterministically -- never a silent retry loop and
            # never spending against an invented ceiling.
            try:
                stored_limit = self.store.spend_state(claim.job_id)["limit_usd"]
            except SpendError as exc:
                # A corrupt stored limit already refused by the store
                # (#1726's SpendError is a ValueError, but the plain
                # ValueError below is the missing-row signal -- keep
                # them apart): fail closed deterministically instead
                # of re-asserting against the corrupt row forever.
                raise BudgetExceeded("stored budget limit is corrupt") from exc
            except ValueError:
                stored_limit = None
            if stored_limit is None:
                self.store.set_review_budget(claim.job_id, self.budget_usd)
                claim = replace(claim, budget_limit=self.budget_usd)
            else:
                try:
                    stored_budget = _validate_stored_limit(stored_limit)
                except ValueError as exc:
                    raise BudgetExceeded("stored budget limit is corrupt") from exc
                claim = replace(claim, budget_limit=stored_budget)
            try:
                prior = self.store.get_review_result(claim.job_id)
            except KeyError:
                prior = None
            # #1609: defer the terminal ledger finish until after the
            # commit status is queued/posted, so a crash after the finish
            # cannot leave the PR pending forever; the intent is durable
            # even when the best-effort POST fails transiently.
            self._finish_deferral = []
            try:
                if prior is not None:
                    result = self._resume(claim, prior, current)
                else:
                    # Fresh job: make the queued/running state visible on the
                    # PR immediately, before the (slow) model work starts.
                    # #2205: once per incarnation — retries of the same job
                    # replace an identical pending status, so only the first
                    # claim that actually posted it does so; a new head or
                    # takeover is a new job and posts its own pending.
                    self._post_pending_once(claim)
                    result = self._run_held(claim, current)
                deferred = self._finish_deferral
            finally:
                self._finish_deferral = None
            lost = False
            try:
                self._post_result_status(claim, result)
            finally:
                # The deferred ledger finishes must run even if the
                # best-effort status post raises (e.g. a malformed result
                # dict): otherwise the job stays `processing` until the
                # lease expires and is re-run (Pascal #1609 review).
                if deferred:
                    for deferred_claim, deferred_now, deferred_state in deferred:
                        if not self._finish_now(
                            deferred_claim, now=deferred_now, state=deferred_state
                        ):
                            lost = True
            if lost:
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return result
        except SpendAttemptUnsettled as exc:
            # #489: the handler's whole job is to block or defer a
            # poisoned job; a transient store failure here (locked DB,
            # corrupt row) must degrade to retry_later instead of
            # escaping run_once and killing the worker loop.
            try:
                attempts = self.store.spend_attempts(claim.job_id)
            except (sqlite3.Error, OSError) as store_exc:
                return self._handler_store_retry(claim, store_exc)
            recoverable = exc.recoverable
            for attempt in attempts:
                if attempt["state"] == "breach":
                    recoverable = False
                elif attempt["state"] == "reserved":
                    identity = attempt["details"]
                    if not identity.get("generation_id") or not isinstance(
                        identity.get("response_content"), str
                    ):
                        recoverable = False
                elif attempt["state"] == "settled":
                    # #1905: a resurrection-superseded settlement is
                    # accounted-but-unusable (#1838/#1904) — it must not
                    # poison recoverability for the resurrected
                    # incarnation, mirroring cached_response's skip. An
                    # unmarked settled-invalid attempt still blocks.
                    _details = attempt["details"]
                    if isinstance(_details, dict) and (
                        _details.get("resurrection_superseded") is True
                    ):
                        pass
                    elif not _valid_spend_attempt(attempt):
                        recoverable = False
            if not recoverable:
                # Status first: the POST is best-effort and not
                # lease-protected, and a lease_lost return must not
                # skip the failure status (#68 review).
                self._post_review_status(
                    claim, "failure", "Pascal review blocked: spend attempt unsettled"
                )
                try:
                    finished = self._finish(claim, now=current, state="blocked")
                except (sqlite3.Error, OSError) as store_exc:
                    return self._handler_store_retry(claim, store_exc)
                if not finished:
                    return {"job_id": claim.job_id, "status": "lease_lost"}
                return {
                    "job_id": claim.job_id,
                    "status": "blocked",
                    "reason": "spend attempt unsettled",
                }
            logger.warning("review job %s awaiting spend reconciliation", claim.job_id)
            # #2250: a recoverable deferral must follow the #1219 retry
            # backoff (like the generic retry_later arm), not hold the
            # full lease for lease_seconds (default 30 minutes).
            self._retry_shorten_pending = True
            return {"job_id": claim.job_id, "status": "retry_later"}
        except (
            BudgetExceeded,
            RpcBudgetExceeded,
            OverBudgetError,
            UnpriceableRoute,
            SpendBreachError,
        ) as exc:
            # All five are deterministic refusals: retrying the lease
            # burns every attempt at ``pending`` before dead-lettering,
            # so block now with a failure status like the store-side
            # budget refusal (#360). SpendBreachError (#655) differs
            # only in that spend WAS committed (as a durable breach) —
            # still terminal, still not retryable.
            logger.warning(
                "review job %s blocked before a billable send (%s)",
                claim.job_id,
                type(exc).__name__,
            )
            reason = {
                BudgetExceeded: "budget exceeded",
                RpcBudgetExceeded: "budget exceeded",
                OverBudgetError: "budget exceeded",
                UnpriceableRoute: "unpriceable route",
                SpendBreachError: "spend breach",
            }.get(type(exc), type(exc).__name__)
            if isinstance(exc, UnpriceableRoute) and self._proved_not_sent(claim):
                # #2098 review: every send this incarnation attempted was
                # refused provably before dispatch (a free endpoint's 429,
                # a 404), and the price bound that refused the route can
                # only be checked before sending. Nothing was billed and
                # no answer is owed, so the truthful reason is the
                # transient refusal — an operator reading the job must
                # not be sent looking for a config bug.
                reason = "route refused every send before it was dispatched"
            self._post_review_status(
                claim, "failure", f"Pascal review blocked: {reason}"
            )
            try:
                finished = self._finish(claim, now=current, state="blocked")
            except (sqlite3.Error, OSError) as store_exc:
                return self._handler_store_retry(claim, store_exc)
            if not finished:
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "blocked", "reason": reason}
        except Exception as exc:  # noqa: BLE001 — retry after a short backoff
            logger.warning("review job %s deferred (%s)", claim.job_id, _describe(exc))
            # #2228: the renewal thread is still running here; run_once
            # shortens the lease after stopping and joining it.
            self._retry_shorten_pending = True
            return {"job_id": claim.job_id, "status": "retry_later"}

    def _handler_store_retry(self, claim: JobClaim, exc: BaseException) -> dict:
        """Defer a blocked-job handler whose store call raised (#489).

        The lease is deliberately left in place for reclaim: a transient
        store failure (locked DB, disk I/O) should not mark the job
        terminal nor shorten the lease on behalf of a handler that
        could not read the state it was judging.
        """
        logger.warning(
            "review job %s deferred: blocked-job handler store error (%s)",
            claim.job_id,
            _describe(exc),
        )
        return {"job_id": claim.job_id, "status": "retry_later"}

    def _shorten_lease(self, claim: JobClaim, now: float) -> None:
        """Retry a failed attempt on the backoff schedule (#1219).

        The renewal thread still holds the full lease; shortening it
        makes the deferred job claimable after 1/5/15 minutes instead
        of the whole lease. A renewal failure is logged and the full
        lease still applies (the claim scan recovers it eventually).
        """
        try:
            # #2238: claim.attempt comes from the raw SQLite
            # attempt_count cell and may be a REAL or negative value;
            # normalize it inside the guarded block so a corrupt row
            # leaves the full lease in place instead of raising out of
            # the worker's error handler and killing the loop.
            attempt = claim.attempt
            if not isinstance(attempt, int) or isinstance(attempt, bool):
                attempt = 1
            step = max(0, min(attempt, len(_RETRY_DELAYS_S)) - 1)
            delay = min(_RETRY_DELAYS_S[step], self.lease_seconds)
            self.store.shorten_lease(
                claim.job_id,
                claim.lease_token,
                now=max(now, time.time()),
                lease_seconds=delay,
            )
        except Exception as exc:  # noqa: BLE001 — the full lease still applies
            logger.warning("retry scheduling failed (%s)", type(exc).__name__)

    def _drain_commands(self, *, limit: int = 5) -> None:
        """Execute queued @pascal commands (issue #17), oldest first.

        Each command is atomically claimed (lease token, expiring after
        the store's command lease) so concurrent workers never execute
        the same command twice. At-least-once: a command is marked
        processed only after a successful attempt; a failure releases
        the claim so the next drain retries it — a crash mid-handling
        may repeat the effect (a re-enqueue dedups by PR head; an
        explain replies are prevented by claim renewal during handling
        (#1077)), never silently lose the command.
        """
        # #1612: one bad command row (or a transient store error reading
        # the queue) must not kill the tick; log and stop this drain.
        try:
            commands = self.store.pending_commands(limit=limit)
        except Exception as exc:  # noqa: BLE001 — drain must not block the queue
            logger.warning("pending command read failed (%s); skipping drain", exc)
            return
        for command in commands:
            claim_token = uuid.uuid4().hex
            try:
                if not self.store.claim_command(command["command_id"], claim_token):
                    continue
            except Exception as exc:  # noqa: BLE001 — one bad row must not kill the tick
                logger.warning(
                    "pascal command %s claim failed (%s); skipping",
                    command.get("command_id"),
                    exc,
                )
                continue
            # Renew the claim while handling (#1077): without this a
            # handler slower than the 300s command lease loses its
            # claim to a second poller, which executes the same
            # command and duplicates the effect (two explain replies).
            stop_renewal = threading.Event()
            renewal = threading.Thread(
                target=self._renew_command_loop,
                args=(command["command_id"], claim_token, stop_renewal),
                daemon=True,
            )
            renewal.start()
            try:
                self._handle_command(command)
            except Exception as exc:  # noqa: BLE001 — retry on the next drain, don't drop
                logger.warning(
                    "pascal command %s failed (%s); will retry",
                    command["command_id"],
                    _describe(exc),
                )
                try:
                    self.store.release_command(command["command_id"], claim_token)
                except Exception as release_exc:  # noqa: BLE001 — claim expires on lease
                    logger.warning(
                        "pascal command %s release failed (%s); claim will expire",
                        command["command_id"],
                        release_exc,
                    )
                continue
            finally:
                stop_renewal.set()
                # #409: wait out an in-flight renew instead of leaving it
                # to extend the command claim after mark_processed.
                renewal.join()
            try:
                processed = self.store.mark_command_processed(
                    command["command_id"], claim_token=claim_token
                )
            except Exception as exc:  # noqa: BLE001 — claim expires on lease
                # The handler has already run and applied its effect, so
                # the re-claim after lease expiry can apply it a second
                # time — surface at error level like the `not processed`
                # branch below (#1612 review).
                logger.error(
                    "pascal command %s mark-processed failed (%s); effect may be re-applied",
                    command["command_id"],
                    exc,
                )
                continue
            if not processed:
                # Claim lost mid-flight (expired and reclaimed, or the
                # renewal failed): the effect may already have been
                # applied twice — surface it instead of dropping quietly.
                logger.warning(
                    "pascal command %s claim lost before marking processed; "
                    "effect may have run twice",
                    command["command_id"],
                )

    def _handle_command(self, command: dict) -> None:
        if command["command"] == "explain":
            self._handle_explain(command)
            return
        # review: re-enqueue at the PR's CURRENT head (validated here,
        # in the worker, never from the comment webhook payload).
        pull = self.github.get_pull_request(
            command["repo"], command["number"], command["installation_id"]
        )
        head = pull.get("head") if isinstance(pull, dict) else None
        # Mirror _current_pr's guards plus the store's SHA shape
        # (#874): a bool/float number (True == 1) or an
        # empty/non-hex head SHA used to pass here and then raise
        # at enqueue_review, releasing the command into a
        # permanent poison retry. Invalid heads drop the command
        # as "no longer reviewable", like the closed/draft case.
        reviewable = (
            isinstance(pull, dict)
            and not isinstance(pull.get("number"), bool)
            and isinstance(pull.get("number"), int)
            and pull.get("number") == command["number"]
            and pull.get("state") == "open"
            and (pull.get("draft") is False or pull.get("draft") is True)
            and isinstance(head, dict)
            and isinstance(head.get("sha"), str)
            and _SHA_RE.fullmatch(head["sha"])
        )
        if not reviewable:
            logger.info(
                "review command %s: PR no longer open at a reviewable head",
                command["command_id"],
            )
            return
        # #1747: an explicit @pascal review on a draft PR is a billed
        # opt-in — enqueue tagged allow_draft so _current_pr admits
        # that job (and only that job) at the same head. A malformed
        # draft value (non-bool) was rejected above as unreviewable.
        is_draft = pull.get("draft") is True
        # Same-head re-review normally dedups inside enqueue_review
        # (one job per repo/number/head/version), matching webhook
        # idempotency. explicit_retry (#189) is the exception: a command
        # resurrects a dead-lettered (failed) or blocked-without-result
        # job at this head with a fresh attempt budget, so an explicit
        # retrigger is never a silent no-op (live #1778/#1818). Since
        # #2194 it also spawns a fresh incarnation when the head's
        # completed job posted findings — the commenter asked for a
        # re-evaluation, and deduping onto the finished row silently
        # ate the request (live librepool#519). A stored result is
        # still never resurrected in place (results immutable, #1798):
        # the old row retires out of the unique key untouched and the
        # new incarnation reviews under its own job id/budget. A clean
        # posted head stays deduped (#1794 marker collision).
        # #649: bind the replay identity to the head this attempt
        # observed. The drain is at-least-once, so a retry after a crash
        # before mark_command_processed re-runs with a fresh head; a
        # command-only delivery_id/hash returned the stale prior job and
        # silently dropped the moved head. Same-head replay still hits
        # the duplicate short-circuit.
        replay_delivery = f"command:{command['command_id']}:{head['sha']}"
        queued = self.store.enqueue_review(
            delivery_id=replay_delivery,
            payload_sha256=hashlib.sha256(
                f"{command['command_id']}:{head['sha']}".encode("utf-8")
            ).hexdigest(),
            repo=command["repo"],
            number=command["number"],
            head_sha=head["sha"],
            installation_id=command["installation_id"],
            prompt_version=PROMPT_VERSION,
            pass_mode="single",
            allow_draft=is_draft,
            explicit_retry=True,
        )
        # #1225: silently deduping a command is confusing — tell the
        # commenter Pascal already has a review for this commit (a
        # retried command's duplicate_delivery skips a second reply).
        if (
            not queued.created
            and not queued.resurrected
            and not queued.duplicate_delivery
            and not self.dry_run
        ):
            actor = (
                command.get("actor") if isinstance(command.get("actor"), str) else ""
            )
            prefix = f"@{actor} " if actor else ""
            self.github.create_issue_comment(
                command["repo"],
                command["number"],
                command["installation_id"],
                f"{prefix}Pascal already has a review job for commit "
                f"`{head['sha'][:7]}`. Push a new commit to run it again.",
            )

    def _handle_explain(self, command: dict) -> None:
        comments = self.store.latest_review_comments(command["repo"], command["number"])
        actor = _safe_actor_login(command.get("actor"))
        prefix = f"@{actor} " if actor else ""
        argument = command.get("argument")
        # #648: strip surrounding sentence punctuation and markdown so
        # natural references (`1.`, `#1`, `(1)`, `**1**`) work, then
        # require plain ASCII digits — int() would otherwise accept
        # underscores/signs/non-ASCII digits (`1_0` silently meant 10).
        normalized = (
            argument.strip(" \t\r\n.,:;()[]{}#*`\"'")
            if isinstance(argument, str)
            else ""
        )
        index = None
        if re.fullmatch(r"[0-9]+", normalized):
            try:
                index = int(normalized)
            except ValueError:  # digit string above the int() digit limit
                index = None
        if index is None:
            reply = (
                # #191: never render a literal "@pascal explain ..."
                # sequence — parse_pascal_command matches it, so a reply
                # posted by a non-Bot identity would command itself.
                f"{prefix}Usage: mention `@pascal` with `explain <finding-number>` "
                f"(findings are numbered 1..{len(comments)} on the latest review)."
            )
        elif 1 <= index <= len(comments):
            reply = prefix + compose_explain_reply(
                comments[index - 1], index, len(comments)
            )
        else:
            reply = (
                f"{prefix}I couldn't find finding #{index} — the latest review "
                f"has {len(comments)} finding(s). Push a new commit to re-run the review."
            )
        if self.dry_run:
            # Class invariant: dry-run performs no GitHub POST. The
            # command is still consumed (marked processed by the drain).
            logger.debug("explain command %s skipped in dry-run", command["command_id"])
            return
        self.github.create_issue_comment(
            command["repo"], command["number"], command["installation_id"], reply
        )

    def _poll_reaction_feedback(self, claim: JobClaim) -> None:
        """Record 👍/👎 counts on Pascal's latest findings (best-effort).

        GitHub sends no reaction webhooks, so counts are polled from the
        review-comments API when a job in the repo starts — for the
        claimed PR and the repo's most recently posted PRs (#1236) —
        and upserted with the finding's identity; aggregated per
        finding, this becomes the prompt memory window (#18).
        """
        list_comments = getattr(self.github, "list_review_comments", None)
        if list_comments is None:
            return
        try:
            recent = self.store.recent_posted_numbers(claim.repo, limit=_FEEDBACK_PRS)
        except Exception:  # noqa: BLE001 — feedback polling is best-effort
            recent = []
        for number in dict.fromkeys([claim.number, *recent]):
            self._poll_pr_feedback(claim, list_comments, number)

    def _poll_pr_feedback(self, claim: JobClaim, list_comments, number: int) -> None:
        try:
            # #1306: match reactions against the last several non-empty
            # posted reviews — a later clean APPROVE (no comments) must
            # not shadow the PR's earlier findings.
            stored = self.store.polled_review_comments(claim.repo, number)
            if not stored:
                return
        except Exception:  # noqa: BLE001 — feedback polling is best-effort
            logger.debug("reaction feedback poll skipped for %s#%s", claim.repo, number)
            return
        # #369: anchor the adapter's `since` filter at the oldest polled
        # review result so we fetch comments updated since that review
        # instead of paging through the PR's entire history.
        since: str | None = None
        try:
            posted_at = self.store.polled_reviews_posted_at(claim.repo, number)
            if (
                isinstance(posted_at, (int, float))
                and not isinstance(posted_at, bool)
                and math.isfinite(posted_at)
            ):
                since = datetime.fromtimestamp(
                    posted_at - _FEEDBACK_SINCE_MARGIN_S, timezone.utc
                ).strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:  # noqa: BLE001 — fall back to an unfiltered poll
            since = None
        try:
            remote = list_comments(
                claim.repo, number, claim.installation_id, since=since
            )
        except Exception:  # noqa: BLE001 — feedback polling is best-effort
            logger.debug("reaction feedback poll skipped for %s#%s", claim.repo, number)
            return
        # #275: a shape-violating client (None/int/dict) must not raise
        # outside the best-effort guard and burn the job's attempts.
        if not isinstance(remote, list):
            logger.debug(
                "reaction feedback skipped non-list response for %s#%s (%s)",
                claim.repo,
                number,
                type(remote).__name__,
            )
            return
        wanted = {}
        for comment in stored:
            if not isinstance(comment, dict):
                continue
            key = _feedback_comment_key(comment)
            if key is not None:
                wanted[key] = comment
        for remote_comment in remote:
            if not isinstance(remote_comment, dict):
                continue
            key = _feedback_comment_key(remote_comment)
            if key is None:
                logger.debug(
                    "reaction feedback skipped a comment with non-scalar fields"
                )
                continue
            comment_id = remote_comment.get("id")
            reactions = remote_comment.get("reactions")
            stored_comment = wanted.get(key)
            if (
                stored_comment is None
                or not isinstance(reactions, dict)
                or isinstance(comment_id, bool)
                or not isinstance(comment_id, int)
                or comment_id <= 0
            ):
                continue
            finding_key, finding_path, finding_title = _finding_identity(stored_comment)
            for sentiment, reaction in (("positive", "+1"), ("negative", "-1")):
                count = reactions.get(reaction)
                if (
                    isinstance(count, int)
                    and not isinstance(count, bool)
                    and count >= 0
                ):
                    try:
                        self.store.record_feedback(
                            repo=claim.repo,
                            number=number,
                            comment_id=comment_id,
                            sentiment=sentiment,
                            reaction_count=count,
                            finding_key=finding_key,
                            path=finding_path,
                            finding_title=finding_title,
                        )
                    except Exception:  # noqa: BLE001 — keep polling other comments
                        logger.debug(
                            "feedback record skipped for comment %s", comment_id
                        )

    def _feedback_memory(self, claim: JobClaim) -> list[dict]:
        """High-signal per-finding feedback for this repo (#18).

        Aggregates 👍/👎 by finding identity; only findings with a clear
        net signal are included, under a total char budget. This is
        prompt context only — it never changes routing, budgets, or the
        precision gate, and a store failure degrades to no memory.
        """
        try:
            rows = self.store.feedback_memory(claim.repo)
        except Exception:  # noqa: BLE001 — memory is best-effort context
            logger.debug("feedback memory skipped for %s", claim.repo)
            return []
        entries = []
        budget = 2000
        for row in rows:
            positive, negative = row.get("positive"), row.get("negative")
            if (
                isinstance(positive, bool)
                or not isinstance(positive, int)
                or isinstance(negative, bool)
                or not isinstance(negative, int)
            ):
                continue
            if positive > negative:
                signal = "confirmed-useful"
            elif negative > positive:
                signal = "often-refuted"
            else:
                continue
            entry = {
                "path": row.get("path") if isinstance(row.get("path"), str) else "",
                "finding_title": (
                    row.get("finding_title")
                    if isinstance(row.get("finding_title"), str)
                    else ""
                ),
                "signal": signal,
                "positive": positive,
                "negative": negative,
            }
            # Charge the serialized entry (#582): path+title+40
            # undercharged JSON keys/quotes/signal/counts by ~50%.
            # #2094: measure UTF-8 bytes of the non-ASCII-escaped
            # serialization, so CJK text costs its real bytes.
            cost = _utf8_len(json.dumps(entry, ensure_ascii=False))
            if cost > budget:
                continue
            budget -= cost
            entries.append(entry)
        return entries

    def _proved_not_sent(self, claim: JobClaim) -> bool:
        """True when every spend attempt of the job was provably not sent."""
        try:
            attempts = self.store.spend_attempts(claim.job_id)
        except Exception:  # noqa: BLE001 — evidence only refines a message
            return False
        return bool(attempts) and all(
            attempt.get("state") == "not_sent" for attempt in attempts
        )

    def _run_held(self, claim: JobClaim, now: float) -> dict:
        """Review the job, but never past ATTEMPT_HOLD_S (#2098/#2101).

        #2098 measured what a send that hangs costs: every PR behind it
        keeps a ``pending`` status, and its own head never gets the
        review. The route chain the engine walks can spend its whole
        time in one dispatch without a Python-level return (a stream
        that trickles bytes resets every read timeout), so no per-read
        bound is enough — the review runs on a side thread and the hold
        answers for it. At ATTEMPT_HOLD_S the incarnation is retired
        ``blocked`` and the head is offered again as a takeover job; the
        abandoned thread cannot finish a row it no longer owns, and any
        reservation it left is settled at the orphan bound (or found by
        the next claim's stale monitor), so the budget is never silently
        lost.
        """
        hold = self.attempt_hold_s
        self._handle_lock = threading.Lock()
        self._handle_expired = False
        self._handle_claim = claim
        # A review runs on a side thread, so its per-job handles must
        # look like this job's (the worker is one tick deep, but a
        # previous tick's values must never outlive it).
        self._gate_claim = claim
        self._gate_lease_token = claim.lease_token
        stop_gate = threading.Event()
        done = threading.Event()
        # The review's own result, shared with this thread's answer so a
        # review that returned just inside the hold is never dropped.
        outcome: dict = {}
        gate = threading.Thread(
            target=self._hold_loop,
            args=(claim, hold, stop_gate, done),
            daemon=True,
        )
        gate.start()

        # The review runs a side thread so the hold answers for a send
        # that never returns: a bound must cover a session that hangs
        # without any Python-level progress, and a thread cannot be
        # interrupted, so the abandoned one is left to its own devices.
        def run_review() -> None:
            try:
                outcome["result"] = self._review(claim, now)
            except BaseException as exc:  # noqa: BLE001 — re-raised on the tick
                # The tick owns every refusal (deterministic blocks,
                # retry_later, lease loss): a side thread must hand it
                # back, never swallow it or report itself as an uncaught
                # thread exception.
                outcome["error"] = exc
            finally:
                done.set()

        runner = threading.Thread(target=run_review, daemon=True)
        runner.start()
        # Whichever comes first: the review returns, or the hold retires
        # the incarnation. Waiting on the shared done event avoids the
        # old 50 Hz polling loop (#2231) and wakes immediately.
        done.wait(timeout=hold + 60.0)
        stop_gate.set()
        if "result" in outcome or "error" in outcome:
            gate.join(timeout=1)
            runner.join()
            if "error" in outcome:
                raise outcome["error"]
            return outcome["result"]
        with self._handle_lock:
            handed_over = self._handle_expired
        if not handed_over:
            # The review did not return and the hold never ran (a store
            # outage inside it): give it back to the queue rather than
            # answer for work nobody measured.
            gate.join(timeout=1)
            self._retry_shorten_pending = True
            return {
                "job_id": claim.job_id,
                "status": "retry_later",
                "reason": "attempt hold did not retire the incarnation",
            }
        gate.join(timeout=5)
        # The incarnation is blocked and its head handed on; the thread
        # that was still inside the call cannot finish the row it no
        # longer owns, and anything it reserved is settled by the sweep.
        self._stale_monitor(claim)
        return {
            "job_id": claim.job_id,
            "status": "blocked",
            "reason": "attempt timed out",
        }

    def _stale_monitor(self, claim: JobClaim) -> None:
        """Report a send that was abandoned mid-call (#2098/#2101).

        Content-identical retries of the same fingerprint make an
        abandoned send safe (one may land, never two), so there is
        nothing to undo; what the operator needs is a record that the
        attempt is unaccounted for until the sweep settles it.
        """
        try:
            rows = [
                attempt
                for attempt in self.store.spend_attempts(claim.job_id)
                if attempt["state"] == "reserved"
            ]
        except Exception as exc:  # noqa: BLE001 — reporting only
            logger.warning("reservation check for %s failed (%s)", claim.job_id, exc)
            return
        for attempt in rows:
            logger.warning(
                "review job %s abandoned a send (%s, $%s reserved); it is settled "
                "as an orphan or by the next claim's monitor",
                claim.job_id,
                attempt["attempt_id"],
                attempt["reserved_usd"],
            )

    def _hold_loop(
        self,
        claim: JobClaim,
        hold: float,
        stop: threading.Event,
        done: threading.Event,
    ) -> None:
        """Enforce ATTEMPT_HOLD_S: block the incarnation and offer the head."""
        try:
            if stop.wait(hold):
                return
            with self._handle_lock:
                if self._handle_expired:
                    return
                self._handle_expired = True
            # Everything below can block on the store; the review thread is
            # waiting on `done`, so nothing may raise past this point.
            self._retire_on_hold(claim, hold)
        finally:
            done.set()

    def _retire_on_hold(self, claim: JobClaim, hold: float) -> None:
        """Hand the head on, then retire the incarnation that ran past its hold."""
        if self.dry_run:
            return
        logger.warning(
            "review job %s exceeded the %.0fs attempt hold; offering the head",
            claim.job_id,
            hold,
        )
        # The head is offered as a spawned takeover row, which lives
        # outside the per-head unique tuple, so this works before the
        # incarnation is retired. Ordering matters: a takeover claimed
        # the moment the row is blocked could enter the claim scan while
        # this row still holds the tuple and be spawned away instead.
        # Dry-run publishes nothing and must not spawn takeover rows
        # either (#2254), matching _launch_after_leash.
        if not self.dry_run:
            # #2196: the replacement must be born ramp-held — an unstamped
            # row (received_at NULL) is claimable immediately while the
            # abandoned provider send and its reservation may still be live.
            self._enqueue_follow_up(
                _follow_from(claim, first_seen=time.time(), origin="attempt_hold"),
                "attempt_hold",
            )
        # The claim scan drops a `processing` row whose lease_until is in
        # the past, and a renewal that was already lost would otherwise
        # race the hold: restamp before retiring. The stamp only extends
        # a claim this worker still owns.
        try:
            self.store.renew_lease(
                claim.job_id,
                claim.lease_token,
                lease_seconds=max(self.lease_seconds, 60.0),
            )
        except Exception as exc:  # noqa: BLE001 — finish re-checks the token
            logger.debug("hold renewal for %s failed (%s)", claim.job_id, exc)
        retired = False
        try:
            retired = self.store.finish(
                claim.job_id, claim.lease_token, state="blocked"
            )
        except Exception as exc:  # noqa: BLE001 — the state is still reported
            logger.warning("attempt-hold finish for %s failed (%s)", claim.job_id, exc)
        if not retired:
            # The lease already went (a lost renewal, or the scan
            # reclaimed it): the row is not ours to retire.
            logger.warning("attempt-hold lost the lease for %s", claim.job_id)
        # No terminal status here: the scan that reads the hold's answer
        # posts it from the result (two posts would race).

    def _requeue_dead_letters(self, dead_letters: list[DeadLetter]) -> set[str]:
        """Give each head this scan dead-lettered a takeover (#2101).

        The retirement ends an incarnation that will never move again
        (``failed`` waits for the next event, and a superseded head never
        gets one), so the head is offered again. The already-queued twin
        a redelivery may have built is simply claimed first; whatever the
        retired incarnation leaves reserved is settled by #1838's sweep
        at the reservation bound, exactly as a crash is. Returns the job
        ids queued, which this tick may claim ahead of their ramp (the
        head's own replacement never outbids anything new).
        """
        ready: set[str] = set()
        for dead in dead_letters:
            # #516: a scan-completed posted/dry_run job already has its
            # outcome; offering the head again would re-review a PR whose
            # review was (or would have been) published.
            if dead.result_state in ("posted", "dry_run"):
                continue
            # A job reclaimed from an expired lease never reached its
            # send in this incarnation (a live one keeps its lease); the
            # rows it leaves are provably nothing and are retired so the
            # head is offered at once instead of an hour from now.
            if self.dry_run:
                continue
            try:
                self.store.dead_letter_settlement(dead, reap=True)
            except Exception as exc:  # noqa: BLE001 — the sweep retries later
                logger.warning("settling dead-letter %s failed (%s)", dead.job_id, exc)
            # #3191 review: the stored result may already record an
            # explicit-retry-only block (including the exhausted
            # unresolved-POST conversion in claim_next). Offering such a
            # head a fresh takeover would bypass both the #2101 reason gate
            # and the scheduled-redo skip, re-billing and possibly posting a
            # duplicate review.
            try:
                stored = self.store.get_review_result(dead.job_id)
            except KeyError:
                stored = None
            except Exception as exc:  # noqa: BLE001 — skip rather than duplicate
                logger.warning(
                    "stored result check for dead-letter %s failed (%s); "
                    "skipping takeover",
                    dead.job_id,
                    exc,
                )
                continue
            if stored is not None:
                stored_state = stored.get("state")
                if stored_state in ("posted", "dry_run", "posting"):
                    continue
                if stored_state == "blocked" and stored_block_reason_ended(
                    stored.get("reason")
                ):
                    continue
            # A dead letter always takes a ramp origin: its last
            # attempt may still be billable for one interval.
            follow = _follow_from(dead, first_seen=time.time(), origin="dead_letter")
            try:
                generations = self.store.takeover_generations(
                    follow["repo"],
                    follow["number"],
                    follow["head_sha"],
                    pass_mode=follow.get("pass_mode") or "single",
                    origin=None,
                )
            except Exception as exc:  # noqa: BLE001 — sweep retries later
                logger.warning(
                    "takeover generation check for %s#%s@%s failed (%s)",
                    follow["repo"],
                    follow["number"],
                    follow["head_sha"][:8],
                    exc,
                )
                continue
            if generations >= _MAX_TAKEOVER_GENERATIONS:
                logger.warning(
                    "takeover generation cap reached for %s#%s@%s; leaving the "
                    "head dead-lettered until a new push or explicit review",
                    follow["repo"],
                    follow["number"],
                    follow["head_sha"][:8],
                )
                continue
            delivery_id = _takeover_delivery_id(follow)
            try:
                queued = self.store.enqueue_review(
                    delivery_id=delivery_id,
                    payload_sha256=hashlib.sha256(
                        delivery_id.encode("utf-8")
                    ).hexdigest(),
                    repo=follow["repo"],
                    number=follow["number"],
                    head_sha=follow["head_sha"],
                    installation_id=follow["installation_id"],
                    # The takeover's ramp starts where the dead letter
                    # did: the time the head was first seen failing.
                    received_at=(
                        follow["first_seen"]
                        if follow.get("first_seen") is not None
                        else _NO_TAKEOVER_RAMP
                    ),
                    prompt_version=PROMPT_VERSION,
                    pass_mode=follow.get("pass_mode") or "single",
                    allow_draft=bool(follow.get("allow_draft")),
                    spawn=True,
                )
            except Exception as exc:  # noqa: BLE001 — the sweep retries later
                logger.warning(
                    "takeover of %s#%s@%s (dead_letter) failed (%s)",
                    follow["repo"],
                    follow["number"],
                    follow["head_sha"][:8],
                    exc,
                )
                continue
            if queued.created:
                ready.add(queued.job_id)
        return ready

    def _finish(
        self,
        claim: JobClaim,
        *,
        now: float,
        state: str = "complete",
        reason: str = "",
    ) -> bool:
        """Checked finish (#68): False means the lease was lost.

        `store.finish` only updates while this worker still owns a
        live lease; ignoring its result let a stale worker report
        posted/complete after another worker reclaimed the job.
        """
        if (handle := getattr(self, "_handle_lock", None)) is not None:
            with handle:
                if self._gate_claim == claim and self._handle_expired:
                    # The attempt hold already retired (blocked) and
                    # handed the head on; a late result must not
                    # overwrite that row's state.
                    logger.warning(
                        "dropping the result of retired job %s", claim.job_id
                    )
                    return False
        if self._finish_deferral is not None:
            self._finish_deferral.append((claim, now, state))
            return True
        return self._finish_now(claim, now=now, state=state)

    def _finish_now(
        self, claim: JobClaim, *, now: float, state: str = "complete"
    ) -> bool:
        """Commit a checked finish now (the #1609 deferred tail of _finish)."""
        token = claim.lease_token
        if self._finish_uses_live_clock:
            # #187: a production tick judges the lease against the clock
            # at finish time, never the claim-start snapshot that may sit
            # before a long review/drain or a failed renewal. A lease
            # that expired unrenewed must not be completed after the fact.
            finished = self.store.finish(claim.job_id, token, state=state)
        elif token == self._gate_lease_token:
            # The renewal thread may have restamped the row past the
            # tick's timestamp: judge the lease against the clock, with
            # the fake-clock fallback for tests.
            finished = self.store.finish(claim.job_id, token, state=state)
            if not finished:
                finished = self.store.finish(claim.job_id, token, now=now, state=state)
        else:
            finished = self.store.finish(claim.job_id, token, now=now, state=state)
        if not finished:
            logger.warning("lost lease finishing job %s state=%s", claim.job_id, state)
        return finished

    def _current_pr(self, claim: JobClaim) -> dict:
        pull = self.github.get_pull_request(
            claim.repo, claim.number, claim.installation_id
        )
        head = pull.get("head") if isinstance(pull, dict) else None
        draft_ok = (
            pull.get("draft") is False
            or (getattr(claim, "allow_draft", False) and pull.get("draft") is True)
            if isinstance(pull, dict)
            else False
        )
        if (
            not isinstance(pull, dict)
            or isinstance(pull.get("number"), bool)
            or not isinstance(pull.get("number"), int)
            or pull.get("number") != claim.number
            or pull.get("state") != "open"
            or not draft_ok
            or not isinstance(head, dict)
            or head.get("sha") != claim.head_sha
        ):
            # #1304: closed or still-draft PRs are not review failures;
            # suppress the failure commit status for those states (an
            # open PR whose head moved still reports a stale-head block).
            head_moved = not isinstance(head, dict) or head.get("sha") != claim.head_sha
            closed_or_draft = isinstance(pull, dict) and (
                pull.get("state") != "open" or (not draft_ok and not head_moved)
            )
            raise _StalePullRequest(
                "pull request is no longer the queued open head",
                suppress_failure_status=closed_or_draft,
            )
        return pull

    def _post_review_status(
        self, claim: JobClaim, state: str, description: str
    ) -> None:
        """Best-effort commit status (issue #15): a status failure (missing
        permission, API error, a client without create_status) must never
        block or alter the review result itself.

        Dry-run performs no GitHub POST (the documented contract,
        #1820): no pending/terminal status is published, so a dry-run
        review never reveals that Pascal ran."""
        if self.dry_run:
            return False
        create_status = getattr(self.github, "create_status", None)
        if create_status is None:
            return False
        queued = False
        if state != "pending":
            # #1609: persist the intent before the best-effort POST so a
            # crash or transient failure can be retried by the sweep.
            try:
                self.store.queue_terminal_status(
                    claim.job_id,
                    claim.repo,
                    claim.head_sha,
                    claim.installation_id,
                    state,
                    description,
                )
                queued = True
            except Exception as exc:  # noqa: BLE001 — status remains best-effort
                logger.debug("terminal status intent skipped (%s)", type(exc).__name__)
        try:
            create_status(
                claim.repo, claim.head_sha, claim.installation_id, state, description
            )
        except Exception:  # noqa: BLE001 — status feedback is best-effort
            logger.debug("review status post skipped (%s)", state)
            return False
        if queued:
            try:
                self.store.clear_terminal_status(claim.job_id)
            except Exception as exc:  # noqa: BLE001 — sweep will repost once
                logger.debug("terminal status clear skipped (%s)", type(exc).__name__)
        return True

    def _post_pending_once(self, claim: JobClaim) -> None:
        """Publish "in progress" once per job, whichever attempt gets there.

        #2448: a crash between the claim and the POST leaves the marker
        unset, so the next attempt posts it. A crash later, during model
        work, needs no repost: GitHub already shows the pending status.
        """
        try:
            if self.store.pending_status_posted(claim.job_id):
                return
        except Exception as exc:  # noqa: BLE001 — status is best-effort
            logger.debug("pending status marker read skipped (%s)", type(exc).__name__)
        if not self._post_review_status(claim, "pending", "Pascal review in progress"):
            return
        try:
            self.store.record_pending_status_posted(claim.job_id)
        except Exception as exc:  # noqa: BLE001 — status is best-effort
            logger.debug("pending status marker write skipped (%s)", type(exc).__name__)

    def _sweep_terminal_statuses(self) -> None:
        """Retry durable terminal status intents (#1609), best-effort."""
        if self.dry_run:
            return
        create_status = getattr(self.github, "create_status", None)
        if create_status is None:
            return
        try:
            pending = self.store.pending_terminal_statuses()
        except Exception as exc:  # noqa: BLE001 — sweep must not block the tick
            logger.warning("terminal status sweep skipped (%s)", exc)
            return
        for intent in pending:
            try:
                create_status(
                    intent["repo"],
                    intent["head_sha"],
                    intent["installation_id"],
                    intent["state"],
                    intent["description"],
                )
            except Exception as exc:  # noqa: BLE001 — retry on a later tick
                logger.debug("terminal status sweep post failed (%s)", exc)
                try:
                    self.store.record_terminal_status_failure(
                        intent["job_id"], max_attempts=_MAX_TERMINAL_STATUS_ATTEMPTS
                    )
                except Exception as store_exc:  # noqa: BLE001
                    logger.warning(
                        "terminal status failure record skipped (%s)", store_exc
                    )
                continue
            try:
                self.store.clear_terminal_status(intent["job_id"])
            except Exception as exc:  # noqa: BLE001 — at worst reposts later
                logger.warning("terminal status clear skipped (%s)", exc)

    def _post_result_status(self, claim: JobClaim, result: dict) -> None:
        """Map a terminal job result to a commit status.

        Success means the review job completed (posted, dry-run, or
        nothing postable) — the findings themselves live in the posted
        review. Blocked jobs surface their reason; non-terminal results
        (retry_later, post_uncertain) leave the pending status standing.
        """
        status = result.get("status")
        silent = claim.lease_token in self._silent_block_leases
        self._silent_block_leases.discard(claim.lease_token)
        if status == "blocked":
            if silent:
                # #1304: a closed/draft PR is not a review failure.
                return
            reason = result.get("reason")
            detail = f": {reason}" if isinstance(reason, str) and reason else ""
            self._post_review_status(claim, "failure", f"Pascal review blocked{detail}")
        elif status == _BOUND_CONFLICT_STATUS:
            reason = result.get("reason")
            detail = f": {reason}" if isinstance(reason, str) and reason else ""
            self._post_review_status(claim, "failure", f"Pascal review blocked{detail}")
        elif status == "skipped":
            self._post_review_status(
                claim, "success", "Pascal review skipped by repo config"
            )
        elif status == "dry_run":
            self._post_review_status(
                claim, "success", "Pascal review complete (dry run)"
            )
        elif status == "no_comments":
            reason = result.get("reason")
            self._post_review_status(
                claim,
                "success",
                f"Pascal review partial, {reason}"
                if isinstance(reason, str) and reason
                else "Pascal review complete: no postable findings",
            )
        elif status in ("posted", "complete"):
            self._post_review_status(claim, "success", "Pascal review posted")

    def _post_dead_letter_status(self, dead: DeadLetter) -> None:
        """Terminal status for a job retired by a claim scan (#359/#516).

        DeadLetter is not a JobClaim, so post directly via the same
        best-effort seam as _post_review_status. An exhausted job whose
        result is already final (posted/dry_run) reports success — the
        scan stamped it complete and no worker resumed it (#516); other
        dead letters report failure as before (#359). Dry-run publishes
        nothing (#1820)."""
        if self.dry_run:
            return
        create_status = getattr(self.github, "create_status", None)
        if create_status is None:
            return
        if dead.result_state == "posted":
            state, description = "success", "Pascal review posted"
        elif dead.result_state == "dry_run":
            state, description = "success", "Pascal review complete (dry run)"
        else:
            state, description = (
                "failure",
                "Pascal review failed: attempts exhausted",
            )
        queued = False
        try:
            self.store.queue_terminal_status(
                dead.job_id,
                dead.repo,
                dead.head_sha,
                dead.installation_id,
                "failure",
                description,
            )
            queued = True
        except Exception as exc:  # noqa: BLE001 — status remains best-effort
            logger.debug("dead-letter status intent skipped (%s)", type(exc).__name__)
        try:
            create_status(
                dead.repo,
                dead.head_sha,
                dead.installation_id,
                state,
                description,
            )
        except Exception:  # noqa: BLE001 — status feedback is best-effort
            logger.debug("dead-letter status post skipped (%s)", dead.job_id)
            return
        if queued:
            try:
                self.store.clear_terminal_status(dead.job_id)
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "dead-letter status clear skipped (%s)", type(exc).__name__
                )

    def _resolved_prompt_version(self, claim: JobClaim) -> str:
        """The prompt version a claim executes (#2277).

        Enqueue paths stamp the code constant PROMPT_VERSION as their
        default (the same back-compat sentinel pass_mode uses with
        "single"), so when the claim carries that constant the worker's
        configured REVIEW_PROMPT_VERSION applies. A queued non-default
        version is kept as-is; only versions outside
        KNOWN_PROMPT_VERSIONS are genuinely unsupported.
        """
        if claim.prompt_version == PROMPT_VERSION:
            return self.settings.prompt_version
        return claim.prompt_version

    def _review(self, claim: JobClaim, now: float) -> dict:
        # The queued pass mode governs execution (#48), with one
        # back-compat exception: webhook-enqueued jobs are stamped
        # "single", so for those the worker's configured mode applies.
        resolved_mode = (
            claim.pass_mode if claim.pass_mode != "single" else self.settings.pass_mode
        )
        if resolved_mode not in KNOWN_PASS_MODES:
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": f"unknown pass mode: {resolved_mode!r}",
            }
        resolved_version = self._resolved_prompt_version(claim)
        # #2463: experts mode substitutes its own version-independent
        # specialist prompts; record/compare the stable experts label so
        # a single-pass PROMPT_VERSION bump neither misses the cache nor
        # marks posted expert heads as old-version in reconcile.
        executed_version = (
            EXPERTS_PROMPT_VERSION if resolved_mode == "experts" else resolved_version
        )
        # Validate both the requested version (input) and the recorded
        # label: the experts label is the one legitimate version outside
        # KNOWN_PROMPT_VERSIONS, so any other unknown label is refused.
        if resolved_version not in KNOWN_PROMPT_VERSIONS or (
            executed_version not in KNOWN_PROMPT_VERSIONS
            and executed_version != EXPERTS_PROMPT_VERSION
        ):
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "unsupported prompt version",
            }
        try:
            pull = self._current_pr(claim)
        except _StalePullRequest as exc:
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            if exc.suppress_failure_status:
                self._silent_block_leases.add(claim.lease_token)
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "PR head changed or no longer open",
            }
        except HTTPError as exc:
            # #440: a definitive 404 (PR deleted, repo gone, app
            # uninstalled) can never become reviewable; block at once
            # instead of burning the full lease/attempt budget. Other
            # HTTP statuses stay transient and propagate to retry_later.
            if exc.code != 404:
                raise
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "PR head changed or no longer open",
            }
        self._mark_progress()
        # #1794: dedupe a clean-PR approval BEFORE the billed model call.
        # When the ledger was reset/restored behind GitHub state, a head
        # that already carries the head-stable LGTM marker would otherwise
        # run a full paid review just for _deliver to discard it. If the
        # remote reviews already hold exactly one trailing LGTM marker for
        # this head, record it posted with that review id and skip the
        # model entirely. Ambiguous matches keep today's path (block at
        # delivery), and transient read errors fall through to a normal
        # review. The scan runs for every non-dry-run job (including a
        # plain webhook delivery after a ledger reset/restore, the #1794
        # primary repro) — gating it on delivery provenance missed that
        # case, so the single cheap read is kept unconditional (#1794
        # review).
        # #2332: only Pascal's own bot review may authorize the fast path
        # — require the deployed bot login and APPROVED state. Fail closed
        # (skip the scan, run the normal review) when no usable slug is
        # configured, and on GitLab until its adapter surfaces note
        # authors and the bot identity.
        if (
            not self.dry_run
            and self.bot_login is not None
            and not isinstance(self.github, GitLabClient)
        ):
            lgtm_marker = _lgtm_marker(claim.repo, claim.number, claim.head_sha)
            try:
                remote_reviews = self.github.list_reviews(
                    claim.repo, claim.number, claim.installation_id
                )
            except PageBoundExceeded as exc:
                # #2255: a review-list bound overflow is permanent for
                # this PR. Block before the model call: _deliver would
                # hit the same bound and discard the billed review.
                reason = f"review history exceeds supported size bound: {exc}"[:2000]
                marker = f"<!-- pascal:{claim.job_id} -->"
                try:
                    try:
                        self.store.save_review_result(
                            claim.job_id,
                            marker,
                            {
                                "repo": claim.repo,
                                "number": claim.number,
                                "head_sha": claim.head_sha,
                                "prompt_version": resolved_version,
                                "summary": "",
                                "comments": [],
                                "rejected_comments": [],
                                "outcome": "blocked",
                            },
                            state="blocked",
                            reason=reason,
                            lease_token=claim.lease_token,
                        )
                    except (SpendSettlementConflict, KeyError) as save_conflict:
                        try:
                            self.store.block_review_result(claim.job_id, marker, reason)
                        except KeyError:
                            raise save_conflict
                except (SpendSettlementConflict, KeyError) as conflict:
                    logger.warning(
                        "pagination-bound block conflict for %s: %s",
                        claim.job_id,
                        conflict,
                    )
                    failure = f"{reason} (block conflict: {conflict})"
                    if not self._finish(claim, now=now, state="failed"):
                        return {"job_id": claim.job_id, "status": "lease_lost"}
                    return {
                        "job_id": claim.job_id,
                        "status": _BOUND_CONFLICT_STATUS,
                        "reason": failure,
                    }
                if not self._finish(claim, now=now, state="blocked"):
                    return {"job_id": claim.job_id, "status": "lease_lost"}
                return {
                    "job_id": claim.job_id,
                    "status": "blocked",
                    "reason": reason,
                }
            except Exception as exc:  # noqa: BLE001 — best-effort preflight
                logger.debug(
                    "pre-review LGTM marker check skipped (%s)", type(exc).__name__
                )
                remote_reviews = None
            if isinstance(remote_reviews, list):
                # A push landing during the pre-review scan must block
                # as head-changed before any model spend (#1858).
                try:
                    self._current_pr(claim)
                except _StalePullRequest:
                    # #1858 expects a blocked result row on this
                    # head-changed-before-submission path (unlike the
                    # earlier stale check, which runs before any review
                    # work); keep it so the persisted state matches the
                    # #1858 regression contract (#1794 review). Only
                    # write one when the job has no result row yet — an
                    # existing (e.g. retried ready) row must not be
                    # silently replaced or left conflicting (#1794
                    # review).
                    try:
                        self.store.get_review_result(claim.job_id)
                    except KeyError:
                        try:
                            self.store.save_review_result(
                                claim.job_id,
                                f"<!-- pascal:{claim.job_id} -->",
                                {
                                    "repo": claim.repo,
                                    "number": claim.number,
                                    "head_sha": claim.head_sha,
                                    "prompt_version": executed_version,
                                    "summary": "",
                                    "comments": [],
                                    "rejected_comments": [],
                                    "outcome": "blocked",
                                },
                                state="blocked",
                                lease_token=claim.lease_token,
                            )
                        except SpendSettlementConflict:
                            logger.debug(
                                "blocked result row skipped on stale head for %s",
                                claim.job_id,
                            )
                    else:
                        logger.debug(
                            "existing result row kept on stale head for %s",
                            claim.job_id,
                        )
                    if not self._finish(claim, now=now, state="blocked"):
                        return {"job_id": claim.job_id, "status": "lease_lost"}
                    return {
                        "job_id": claim.job_id,
                        "status": "blocked",
                        "reason": "PR head changed before review submission",
                    }
                matches = [
                    review
                    for review in remote_reviews
                    if isinstance(review, dict)
                    and isinstance(review.get("body"), str)
                    and review["body"].rstrip().endswith(lgtm_marker)
                    and review.get("state") == "APPROVED"
                    and isinstance(review.get("user"), dict)
                    and review["user"].get("login") == self.bot_login
                ]
                if len(matches) == 1:
                    review_id = matches[0].get("id")
                    if (
                        not isinstance(review_id, bool)
                        and isinstance(review_id, int)
                        and review_id > 0
                    ):
                        try:
                            self.store.save_posted_review_result(
                                claim.job_id,
                                lgtm_marker,
                                {
                                    "repo": claim.repo,
                                    "number": claim.number,
                                    "head_sha": claim.head_sha,
                                    "prompt_version": executed_version,
                                    "summary": "",
                                    "comments": [],
                                    "rejected_comments": [],
                                    "outcome": "posted",
                                },
                                review_id,
                            )
                        except SpendSettlementConflict:
                            # #184: another job already owns this head-
                            # stable marker (e.g. the same head reviewed
                            # in a different pass mode). The remote
                            # review is already confirmed unique and ours,
                            # so record this job's outcome posted under
                            # its per-job marker instead of re-running a
                            # paid model review that would collide again.
                            if self._record_shared_lgtm_posted(
                                claim, lgtm_marker, review_id
                            ):
                                if not self._finish(claim, now=now, state="complete"):
                                    return {
                                        "job_id": claim.job_id,
                                        "status": "lease_lost",
                                    }
                                return {
                                    "job_id": claim.job_id,
                                    "status": "posted",
                                    "review_id": review_id,
                                }
                            logger.debug(
                                "pre-review LGTM marker belongs to another job"
                            )
                        else:
                            if not self._finish(claim, now=now, state="complete"):
                                return {"job_id": claim.job_id, "status": "lease_lost"}
                            return {
                                "job_id": claim.job_id,
                                "status": "posted",
                                "review_id": review_id,
                            }
        # Per-repo config/rules come from the PR's base SHA: a PR author
        # must not be able to weaken their own review (or inject rules)
        # by editing .pascal/ files in the same PR. Best-effort inside.
        # The label-skip decision needs only the config (#652): fetch
        # review.toml first, decide, and fetch rules/contracts only
        # for PRs that will actually be reviewed — a skipped WIP PR
        # re-queued on every push otherwise burns ~15-54 API calls.
        repo_config = self._repo_config(claim, pull)
        labels = _label_names(pull)
        # always_review wins over skip when both match. Label
        # matching is case-insensitive on both sides (#604): GitHub
        # treats label names case-insensitively, and exact-case
        # intersection silently missed Go-Away vs ["go-away"].
        folded_labels = {label.lower() for label in labels}
        if folded_labels & {
            label.lower() for label in repo_config.skip_labels
        } and not folded_labels & {
            label.lower() for label in repo_config.always_review_labels
        }:
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "skipped"}
        self._poll_reaction_feedback(claim)
        try:
            files = self.github.list_pull_files(
                claim.repo,
                claim.number,
                claim.installation_id,
                skip_globs=repo_config.skip_paths,
            )
        except PageBoundExceeded as exc:
            # #1803: a pagination-bound overflow is permanent for this
            # head — the same read can never shrink below the bound.
            # Block on the first attempt naming the cause instead of
            # burning every attempt as a transient retry_later.
            reason = f"diff exceeds supported size bound: {exc}"[:2000]
            marker = f"<!-- pascal:{claim.job_id} -->"
            try:
                try:
                    self.store.save_review_result(
                        claim.job_id,
                        marker,
                        {
                            "repo": claim.repo,
                            "number": claim.number,
                            "head_sha": claim.head_sha,
                            "prompt_version": executed_version,
                            "summary": "",
                            "comments": [],
                            "rejected_comments": [],
                            "outcome": "blocked",
                        },
                        state="blocked",
                        reason=reason,
                        lease_token=claim.lease_token,
                    )
                except (SpendSettlementConflict, KeyError) as save_conflict:
                    # A reclaim after lease loss (or a concurrent writer)
                    # may already have stored a result row (ready/posting/
                    # blocked): block that row through the idempotent path
                    # instead of treating the conflict as terminal
                    # (#1803 review). Doing the save first avoids a
                    # check-then-act race between the two calls.
                    try:
                        self.store.block_review_result(claim.job_id, marker, reason)
                    except KeyError:
                        # No row exists for this job (e.g. the marker
                        # belongs to another job, or a KeyError from the
                        # save itself): the original failure is the real
                        # cause and the outer handler must finish the job
                        # terminally, not escape as a transient retry
                        # (#1803 review).
                        raise save_conflict
            except (SpendSettlementConflict, KeyError) as conflict:
                # #1803 review: a conflict means the stored result cannot
                # truthfully be marked blocked. The condition is permanent
                # (the page bound never shrinks), so falling through to
                # the generic retry path would burn every attempt and
                # dead-letter with no cause. Finish the job failed with
                # the conflict + bound in the reason; the stored result
                # stays untouched so the store and job never disagree.
                logger.warning(
                    "pagination-bound block conflict for %s: %s",
                    claim.job_id,
                    conflict,
                )
                failure = f"{reason} (block conflict: {conflict})"
                if not self._finish(claim, now=now, state="failed"):
                    return {"job_id": claim.job_id, "status": "lease_lost"}
                return {
                    "job_id": claim.job_id,
                    "status": _BOUND_CONFLICT_STATUS,
                    "reason": failure,
                }
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "blocked", "reason": reason}
        if not isinstance(files, list):
            raise ValueError("invalid pull request file response")
        if repo_config.skip_paths:
            files = [f for f in files if not _path_skipped(f, repo_config.skip_paths)]
        if not files:
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "skipped"}
        # #1543: skipped PRs returned above, so they never pay for this
        # fetch.
        # #1228: fetch rules AFTER the changed files are known so the
        # shared rule budget is spent only on rules applicable to them.
        repo_rules, repo_contracts = self._repo_rules_and_contracts(
            claim, pull, repo_config, files
        )
        # #1218: adapters mark (never raise on) a counted file whose
        # patch the platform withheld. That state is permanent for
        # this head — block at once naming the file instead of
        # deferring/retrying it as transient, and never review a
        # silently incomplete diff. skip_paths filtering above has
        # already removed excluded files, marked or not (#186).
        # #1829: never filter withheld rows by name truthiness — a
        # counted change whose filename arrived blank is still
        # unreviewed, and silently dropping it risks a false-clean
        # APPROVE.
        omitted = [
            file_path_key(f) or "<unknown path>"
            for f in files
            # #2284: the client protocol is duck-typed, so a misbehaving
            # adapter can return a non-dict row; `f.get` would raise
            # AttributeError on every tick and burn the job to
            # dead-letter instead of reviewing the PR.
            if isinstance(f, dict) and f.get("patch_omitted") is True
        ]
        if omitted:
            reason = f"diff too large to review: {omitted[0]}"
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "blocked", "reason": reason}
        # #185: every remaining file is legitimately patchless (binary,
        # rename or mode-only change — patch normalized to "" by the
        # adapters, not patch_omitted above). Split modes batch only
        # patch-bearing files and would return [] with zero RPCs, which
        # _attestation then reports as "attestation unavailable" and
        # blocks forever. There is nothing the reviewer can read, so
        # skip like the empty-files case.
        if not any(
            isinstance(f, dict) and isinstance(f.get("patch"), str) and f.get("patch")
            for f in files
        ):
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "skipped"}
        # #1308/#2712 review: run AFTER the #1218 withheld-diff block
        # above — a withheld patch is also empty, and must block naming
        # the file rather than being silently classified as skipped.
        # A PR whose remaining files carry no reviewable patch
        # text (binary, pure rename, mode-only) has nothing to review;
        # finish skipped before the model call instead of letting an
        # empty diff take the "truly clean PR" live APPROVE path.
        if not any(
            isinstance(f, dict)
            and isinstance(f.get("patch"), str)
            and f["patch"].strip()
            for f in files
        ):
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "skipped"}
        # #1815: the verifier prompt requires supplied source context
        # to CONFIRM a finding (and REFUTE when it is missing), so
        # verification needs repo context even when the review-side
        # REVIEW_REPO_CONTEXT flag is off.
        if (
            self.settings.repo_context
            or self.settings.verify
            or self.settings.verify_exec_cmd
        ):
            self._add_repo_context(claim, files)
        pr = {
            "title": pull.get("title") if isinstance(pull.get("title"), str) else "",
            "body": pull.get("body") if isinstance(pull.get("body"), str) else "",
            "files": files,
            "rules": [rule.as_payload() for rule in rules_for_files(repo_rules, files)],
            "linked_issues": self._linked_issues(claim, pull),
            "feedback_memory": self._feedback_memory(claim),
            "contracts": [
                *repo_contracts,
                *self._cross_repo_context(claim, files, repo_config),
            ],
        }
        # Split modes (per_file/experts) divide this per-RPC cap by their
        # pass count via for_batch, isolating each pass's share of the
        # durable total (#75); single-pass keeps the uncapped per-RPC
        # behavior it had before (the ledger limit still bounds the sum).
        budget = ReviewBudget(
            ledger=self.store,
            job_id=claim.job_id,
            max_completion_tokens=self.max_completion_tokens,
            max_rpc_cost_usd=(
                claim.budget_limit if resolved_mode in ("per_file", "experts") else None
            ),
            pass_mode=resolved_mode,
            lease_token=claim.lease_token,
        )
        # The queued prompt version governs the review, except that the
        # code constant stamped by default enqueues is a sentinel for
        # the worker's configured version (#2277), mirroring pass_mode.
        # A queued non-default known version (e.g. v15) still runs as
        # queued and matches the job's cache key.
        run_settings = replace(
            effective_settings(self.settings, repo_config),
            prompt_version=resolved_version,
            pass_mode=resolved_mode,
        )
        # Follow-up rounds (#634): when a prior review was posted for
        # a different head, scope the summary to the incremental diff
        # since that head. Findings still anchor to the full PR diff.
        # #1610: fetch the previous-review snapshot ONCE and pass it to
        # both the follow-up scope and the addressed-findings helpers —
        # re-querying after the model call could pick a different prior
        # row posted mid-review, pairing A's update_diff with
        # addressed-vs-B.
        try:
            prior_snapshot = self.store.previous_review_result(
                claim.repo, claim.number, exclude_head_sha=claim.head_sha
            )
        except Exception:  # noqa: BLE001 — follow-up scope is best-effort
            logger.debug(
                "follow-up scope lookup skipped for %s#%s", claim.repo, claim.number
            )
            prior_snapshot = None
        previous_head_sha, update_files = self._update_scope(claim, prior_snapshot)
        # #1216: the compare also holds what was merged from the base
        # branch, and files skip_paths removed from this review. Keep
        # only files actually under review (files is already filtered).
        reviewed_paths = {file_path_key(f) for f in files}
        update_files = [f for f in update_files if file_path_key(f) in reviewed_paths]
        if update_files:
            pr["update_diff"] = update_files
            pr["previous_head_sha"] = previous_head_sha
        self._mark_progress()
        # #247: fetches above (rules, context, file list, cross-repo)
        # can span a push, and review_pr is the billed call. Revalidate
        # the queued head right before spending; a drifted head is a
        # blocked stale job, never a review stamped with the old head.
        try:
            self._current_pr(claim)
        except _StalePullRequest:
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "PR head changed before review submission",
            }
        try:
            findings = review_pr(pr, run_settings, budget=budget)
        except UnparseableReviewError:
            # #844: garbage or wrong-shape model output must never be
            # delivered as APPROVE — block this head explicitly.
            reason = UNPARSEABLE_OUTPUT_REASON
            marker = f"<!-- pascal:{claim.job_id} -->"
            try:
                self.store.save_review_result(
                    claim.job_id,
                    marker,
                    {
                        "repo": claim.repo,
                        "number": claim.number,
                        "head_sha": claim.head_sha,
                        "prompt_version": resolved_version,
                        "summary": "",
                        "comments": [],
                        "rejected_comments": [],
                        "outcome": "blocked",
                    },
                    state="blocked",
                    reason=reason,
                    lease_token=claim.lease_token,
                )
            except (SpendSettlementConflict, KeyError) as conflict:
                logger.warning(
                    "unparseable-output block conflict for %s: %s",
                    claim.job_id,
                    conflict,
                )
                try:
                    self.store.block_review_result(claim.job_id, marker, reason)
                except KeyError:
                    pass
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            self._retry_free_unparseable(claim, reason)
            return {"job_id": claim.job_id, "status": "blocked", "reason": reason}
        self._mark_progress()
        summary = pr.get("summary")
        summary = (
            summary.strip()[:_SUMMARY_MAX_CHARS] if isinstance(summary, str) else ""
        )
        # Structured intent/proof (#659), capped per field at storage;
        # re-validated again at render time in _review_body.
        _intent = pr.get("intent")
        intent = _intent.strip()[:_INTENT_MAX_CHARS] if isinstance(_intent, str) else ""
        _proof = pr.get("proof")
        proof = _proof.strip()[:_PROOF_MAX_CHARS] if isinstance(_proof, str) else ""
        _update_summary = pr.get("update_summary")
        update_summary = (
            _update_summary.strip()[:_UPDATE_SUMMARY_MAX_CHARS]
            if isinstance(_update_summary, str)
            else ""
        )
        inline, rejected = build_inline_comments(findings, files)
        # #845: reviewer anchor/gate discards must reach the stored
        # result so the no-APPROVE decision sees unpostable findings.
        added = _normalize_rejected_findings(pr.get("rejected_findings"))
        rejected = rejected + [r for r in added if (r.get("title") or "").strip()]
        addressed = self._addressed_findings(
            claim, inline, prior_snapshot, update_files
        )
        attestation = self._attestation(claim)
        # Clean PRs use a head-stable LGTM tag as the store marker; it doubles
        # as the atomic idempotency key (queue dedups by head) so a clean PR
        # never accumulates multiple approvals. Finding-bearing PRs keep the
        # per-job marker so each push posts its own review.
        marker = (
            _lgtm_marker(claim.repo, claim.number, claim.head_sha)
            if not inline
            else f"<!-- pascal:{claim.job_id} -->"
        )
        if not attestation["valid"]:
            state, outcome = "blocked", "attestation_unavailable"
        elif self.dry_run:
            state, outcome = "dry_run", "dry_run"
        else:
            state, outcome = "ready", "ready"
        result = {
            "repo": claim.repo,
            "number": claim.number,
            "head_sha": claim.head_sha,
            "prompt_version": executed_version,
            # #445: the job column holds the enqueue sentinel ("single");
            # record the pass mode actually executed so history/dashboard
            # never misreport it.
            "pass_mode": resolved_mode,
            "summary": summary,
            "comments": inline,
            "rejected_comments": rejected,
            "attestation": attestation,
            "outcome": outcome,
            "addressed": addressed,
            "verify_failed": bool(pr.get("verify_failed")),
            # #1775: verification was requested but skipped (no budget) —
            # persisted so the result can distinguish "verified clean"
            # from "never verified".
            "verify_skipped": bool(pr.get("verify_skipped")),
            **({"intent": intent} if intent else {}),
            **({"proof": proof} if proof else {}),
            "effort": pr.get("effort"),
            "merge_risk": pr.get("merge_risk"),
        }
        unread = pr.get("unread_files")
        if not isinstance(unread, list):
            unread = []
        unread = [p for p in unread if isinstance(p, str) and p]
        if unread:
            result["unread_files"] = unread
            logger.warning(
                "review of %s#%s cut %d file(s) short: %s",
                claim.repo,
                claim.number,
                len(unread),
                ", ".join(unread[:10]),
            )
        if update_files:
            result["previous_head_sha"] = previous_head_sha
            result["update_files"] = [f["filename"] for f in update_files[:50]]
            if update_summary:
                result["update_summary"] = update_summary
        try:
            self.store.save_review_result(
                claim.job_id,
                marker,
                result,
                state=state,
                lease_token=claim.lease_token,
            )
        except SpendSettlementConflict:
            # #184: the head-stable clean-PR marker is shared across
            # pass modes for the same head, but review_results.marker is
            # UNIQUE. A second job (or a same-head job in another mode)
            # must reconcile against the remote review instead of
            # falling into the generic retry_later arm (which re-spent
            # the model every claim and dead-lettered).
            own_marker = f"<!-- pascal:{claim.job_id} -->"
            if not marker.startswith("<!-- pascal:lgtm:"):
                raise
            if state in ("blocked", "dry_run"):
                # Non-posting outcomes never carry the shared LGTM marker
                # in the ledger; record this job's own terminal row.
                self.store.save_review_result(
                    claim.job_id,
                    own_marker,
                    result,
                    state=state,
                    lease_token=claim.lease_token,
                )
            else:
                shared_id = self._shared_lgtm_review_id(claim, marker)
                if shared_id is None:
                    # The owning job has not posted yet: retry on the
                    # shortened backoff. Once it posts, the pre-review
                    # scan records this job posted with no model call.
                    self._retry_shorten_pending = True
                    return {"job_id": claim.job_id, "status": "retry_later"}
                if not self._record_shared_lgtm_posted(
                    claim, marker, shared_id, result=result
                ):
                    self._retry_shorten_pending = True
                    return {"job_id": claim.job_id, "status": "retry_later"}
                if not self._finish(claim, now=now, state="complete"):
                    return {"job_id": claim.job_id, "status": "lease_lost"}
                return {
                    "job_id": claim.job_id,
                    "status": "posted",
                    "review_id": shared_id,
                }
        self._mark_progress()
        if state == "blocked":
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "attestation unavailable",
            }
        if self.dry_run:
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "dry_run",
            }
        if not inline and not rejected and not unread:
            # Truly clean PR: post an APPROVE review; the marker is the
            # head-stable LGTM tag so a clean PR never accumulates approvals.
            return self._deliver(claim, marker, result, "ready", now, event="APPROVE")
        if not inline:
            # Findings existed but were gated/rejected, or the diff was cut
            # short (#1220): never APPROVE a PR the model did not fully see.
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "no_comments",
                **(
                    {
                        "reason": "too large to read in full: "
                        + ", ".join(unread[:3])
                        + (f" and {len(unread) - 3} more" if unread[3:] else "")
                    }
                    if unread
                    else {}
                ),
            }
        return self._deliver(claim, marker, result, "ready", now)

    def _repo_base_sha(self, pull: dict):
        base = pull.get("base") if isinstance(pull, dict) else None
        return base.get("sha") if isinstance(base, dict) else None

    def _repo_config(self, claim: JobClaim, pull: dict):
        """Repo .pascal config at the base SHA (never the PR head)."""
        return fetch_repo_config(
            self.github, claim.repo, self._repo_base_sha(pull), claim.installation_id
        )

    def _repo_rules_and_contracts(
        self, claim: JobClaim, pull: dict, config, files=None
    ):
        """Repo rules + contracts at the base SHA, config pre-fetched."""
        _config, rules, contracts = fetch_repo_rules(
            self.github,
            claim.repo,
            self._repo_base_sha(pull),
            claim.installation_id,
            config=config,
            files=files,
        )
        return rules, contracts

    def _cross_repo_context(
        self, claim: JobClaim, files: list[dict], config
    ) -> list[dict]:
        """Call-site context from config-linked sibling repos (#30 v1).

        Symbols defined by the diff are searched in each linked repo;
        hits ride the contracts channel as untrusted context under a
        separate 4000-char budget. Best-effort per repo/symbol: a
        client without search_code, or any search failure, degrades
        to less context, never a blocked review. No symbol index is
        built — code search is the v1 index.
        """
        if not getattr(config, "linked_repos", ()):
            return []
        if isinstance(self.github, GitLabClient):
            # #1593: the GitLab client searches with the deployment's
            # single instance-wide token — there is no per-installation
            # tenancy scope, so a project's own config could pull code
            # from any project on the instance (including private ones)
            # into its review prompt. GitHub's installation token scopes
            # search to the installation; GitLab has no equivalent, so
            # linked_repos stays disabled on GitLab until per-project
            # tokens or a scoped allowlist exist.
            return []
        search_code = getattr(self.github, "search_code", None)
        if search_code is None:
            # #456: a configured linked_repos search that the adapter cannot
            # run must not fail silently.
            logger.warning(
                "cross-repo search unavailable: configured linked_repos %s "
                "ignored because %s has no search_code support",
                ", ".join(config.linked_repos),
                type(self.github).__name__,
            )
            return []
        entries: list[dict] = []
        budget = 4000
        warned: set[str] = set()
        deadline = time.monotonic() + _CROSS_REPO_FETCH_DEADLINE_S
        for symbol in _changed_symbols(files):
            if len(symbol) > _MAX_CHANGED_SYMBOL_LEN:
                continue
            for linked_repo in config.linked_repos:
                if budget <= 0 or time.monotonic() >= deadline:
                    return entries
                try:
                    hits = search_code(linked_repo, symbol, claim.installation_id)
                except Exception as exc:  # noqa: BLE001 — best-effort
                    # #456: GitHub's search/code cannot run under a minted
                    # installation token, so a configured linked_repos
                    # search silently returned nothing. Warn once per repo
                    # per job (not per symbol) so operators see the dead
                    # capability instead of only debug spam.
                    if linked_repo not in warned:
                        warned.add(linked_repo)
                        logger.warning(
                            "cross-repo search unavailable for %s: %s: %s",
                            linked_repo,
                            type(exc).__name__,
                            exc,
                        )
                    else:
                        logger.debug(
                            "cross-repo search skipped for %s %s: %s",
                            linked_repo,
                            symbol,
                            type(exc).__name__,
                        )
                    continue
                if not isinstance(hits, list):
                    continue
                added = 0
                for hit in hits:
                    if added >= 3:
                        break
                    if not isinstance(hit, dict):
                        continue
                    path = hit.get("path") if isinstance(hit.get("path"), str) else ""
                    snippet = (
                        hit.get("snippet")
                        if isinstance(hit.get("snippet"), str)
                        else ""
                    )
                    # Content-free hits (both adapters manufacture them when
                    # fields are missing/non-str) carry nothing and must not
                    # spend the per-search cap (#1673).
                    if not path and not snippet:
                        continue
                    text = f"# {symbol} referenced in {linked_repo}:\n{path}: {snippet}"
                    entry = {"source": f"{linked_repo}:{path}", "text": text}
                    # Charge the serialized entry (#582): the source
                    # field and JSON overhead previously rode free.
                    # #2094: cost in UTF-8 bytes without ASCII escapes.
                    cost = _utf8_len(json.dumps(entry, ensure_ascii=False))
                    if cost > budget:
                        continue
                    budget -= cost
                    entries.append(entry)
                    added += 1
        return entries

    def _linked_issues(self, claim: JobClaim, pull: dict) -> list[dict]:
        """Fetch context for issues linked from the PR title/body (#19).

        Best-effort: unparsable references, missing issues, or a client
        without get_issue degrade to no context, never a blocked review.
        """
        title = pull.get("title") if isinstance(pull.get("title"), str) else ""
        body = pull.get("body") if isinstance(pull.get("body"), str) else ""
        refs = parse_linked_issue_refs(f"{title}\n{body}")
        if not refs:
            return []
        try:
            return fetch_linked_issues(
                self.github, claim.repo, refs, claim.installation_id
            )
        except Exception:  # noqa: BLE001 — linked context is best-effort
            logger.debug(
                "linked issue fetch skipped for %s#%s", claim.repo, claim.number
            )
            return []

    def _add_repo_context(self, claim: JobClaim, files: list[dict]) -> None:
        """Fetch surrounding file text at the queued head SHA for the prompt.

        Best-effort: a missing, binary, oversized, or failing file is skipped;
        context is optional and never blocks a review. Largest patches first,
        capped by file count and total chars. Fetches run as one bounded
        parallel waves under an overall deadline (#384), stopping further
        waves once the char budget is full (#410); the char budget is
        applied in largest-patch order, identical to the old serial loop
        on the fast path.
        """

        # Filter BEFORE the cap slice (#1078): the [:_CONTEXT_MAX_FILES]
        # slice used to run on the sorted iterable while the filename
        # check was the comprehension's own `if`, so unusable rows
        # consumed cap slots the filter then threw away — 20 filename-
        # less rows starved every valid file of context. The filename
        # must also be usable by the same file_path_key idiom (#1040):
        # only a non-empty string filename may shadow path. Sorting
        # still sees string patches only (len() of a non-string patch
        # would raise inside the key) — that part is unchanged.
        def _usable(f) -> bool:
            return (
                isinstance(f, dict)
                and isinstance(f.get("patch"), str)
                and bool(f.get("patch"))
                and file_path_key(f) is not None
                # #1227: a removed file has no content at the head SHA;
                # fetching it can only 404 and wastes a context slot.
                and f.get("status") != "removed"
            )

        candidates = sorted(
            (f for f in files if _usable(f)),
            key=lambda f: len(f["patch"]),
            reverse=True,
        )[:_CONTEXT_MAX_FILES]
        if not candidates:
            return

        def fetch(f: dict) -> str | None:
            name = file_path_key(f)
            try:
                text = self.github.get_file_contents(
                    claim.repo,
                    name,
                    claim.head_sha,
                    claim.installation_id,
                )
            except Exception:  # noqa: BLE001 — context is best-effort
                logger.debug("repo context skipped for %s", log_safe(name))
                return None
            return text if isinstance(text, str) and text else None

        deadline = time.monotonic() + _CONTEXT_FETCH_DEADLINE_S
        budget = _CONTEXT_MAX_TOTAL_CHARS
        # #491: ThreadPoolExecutor threads are non-daemon and CPython joins
        # them at interpreter shutdown, so an abandoned slow fetch kept a
        # `--once` process alive long past the burst deadline. Daemon threads
        # finish on their own client timeout without holding up exit.
        #
        # #410: fetch in waves of _CONTEXT_FETCH_WORKERS and stop starting
        # them once the accumulated context fills the char budget, instead of
        # making every candidate call up front and discarding most results.
        wave_size = max(1, _CONTEXT_FETCH_WORKERS)
        for start in range(0, len(candidates), wave_size):
            if budget <= 0 or time.monotonic() > deadline:
                break
            wave = candidates[start : start + wave_size]
            fetched: dict[int, str | None] = {}

            def run(f: dict, into: dict[int, str | None]) -> None:
                into[id(f)] = fetch(f)

            threads = [
                threading.Thread(
                    target=run,
                    args=(f, fetched),
                    name="pascal-repo-context",
                    daemon=True,
                )
                for f in wave
            ]
            for thread in threads:
                thread.start()
            # Past the deadline, leave stragglers running and use what
            # arrived; that is the normal slow-endpoint exit (#384 review).
            for thread in threads:
                thread.join(max(0.0, deadline - time.monotonic()))
            for f in wave:
                if budget <= 0:
                    break
                text = fetched.get(id(f))
                if not text:
                    continue
                # Never exceed the total budget: store only the remaining chars,
                # so the summed context across files stays under the documented cap.
                kept = text[:budget]
                f["context"] = kept
                if len(kept) < len(text):
                    # #443: a partial file cannot be materialized for the
                    # operator check command (which requires full head
                    # content) — mark it so verify-exec excludes it.
                    f["context_truncated"] = True
                budget -= len(kept)

    def _update_scope(
        self, claim: JobClaim, prior: dict | None = None
    ) -> tuple[str, list[dict]]:
        """Follow-up scope (#634): (previous_head_sha, update_files).

        Best-effort like the addressed annotation: any failure (no
        prior posted review, client without compare, compare error,
        malformed rows) degrades to ("", []) so the review falls back
        to the full-PR summary instead of failing.
        """
        if prior is None:
            return "", []
        prev_sha = prior.get("head_sha")
        compare = getattr(self.github, "compare_pull_files", None)
        if not isinstance(prev_sha, str) or not prev_sha or compare is None:
            return "", []
        try:
            files = compare(
                claim.repo,
                claim.number,
                claim.installation_id,
                prev_sha,
                claim.head_sha,
            )
        except Exception:  # noqa: BLE001 — compare failure must not sink the review
            logger.debug(
                "update diff compare skipped for %s#%s", claim.repo, claim.number
            )
            return "", []
        if not isinstance(files, list):
            return "", []
        clean = []
        for f in files:
            if not isinstance(f, dict):
                continue
            name = file_path_key(f)
            if not name:
                continue
            patch_text = f.get("patch")
            clean.append(
                {
                    "filename": name,
                    "patch": patch_text if isinstance(patch_text, str) else "",
                }
            )
        if not clean:
            return "", []
        return prev_sha, clean

    def _addressed_findings(
        self,
        claim: JobClaim,
        inline: list[dict],
        prior: dict | None = None,
        update_files: list[dict] | None = None,
    ) -> list[dict]:
        """Prior-head findings that were edited and are not raised again (#21).

        A finding the model merely stopped repeating is not "addressed":
        only one whose code changed since the last review can be listed,
        and it is matched at the line it has moved to (#1208). Without
        the update diff nothing is listed.

        Best-effort annotation: any store failure degrades to no
        addressed section rather than blocking the review itself.
        #1610: `prior` is the snapshot fetched once in _review so the
        scope and addressed sections share one prior review.
        """
        if not prior or not update_files:
            return []
        prior_comments = prior["result"].get("comments")
        if not isinstance(prior_comments, list):
            return []
        patches: dict[str, str] = {}
        for file in update_files:
            if not isinstance(file, dict):
                continue
            name = file_path_key(file)
            patch = file.get("patch")
            if name and isinstance(patch, str):
                patches[name] = patch
        edited = []
        for comment in prior_comments:
            if not isinstance(comment, dict):
                continue
            path, line = comment.get("path"), comment.get("line")
            if not isinstance(path, str):
                continue
            if not isinstance(line, int) or isinstance(line, bool):
                continue
            moved = moved_anchor(patches.get(path), line)
            if moved is not None:
                edited.append({**comment, "line": moved})
        try:
            return find_addressed(edited, inline, claim.head_sha)
        except Exception as exc:  # noqa: BLE001 — best-effort annotation
            logger.warning("addressed-findings lookup skipped (%s)", type(exc).__name__)
            return []

    def _review_body(self, result: dict, event: str) -> str:
        # Readable sectioned layout (#635): headings with bullet
        # paragraphs replace the old single-paragraph concatenation,
        # which rendered summary + effort/risk + addressed findings
        # as one wall of text. Section content and validation are
        # unchanged — only the presentation differs.
        base = self.review_body if event == "APPROVE" else self.comment_body
        segments: list[str] = []
        # Intent/Proof first (#659): structured fields win; the legacy
        # summary renders as Intent for back-compat. Proof renders
        # independently whenever a valid proof string is stored
        # (intent is explicitly optional in the prompt, so coupling
        # would silently drop extracted evidence); the explicit
        # no-proof line appears only when Intent is shown
        # (informational only — never a finding). Everything is
        # re-validated here so legacy/hand-edited stored results
        # cannot inject free text.
        _intent = result.get("intent")
        _summary = result.get("summary")
        intent_text = ""
        if isinstance(_intent, str) and _intent.strip():
            intent_text = _intent.strip()
        elif isinstance(_summary, str) and _summary.strip():
            intent_text = _summary.strip()
        _proof = result.get("proof")
        proof_text = (
            _proof.strip() if isinstance(_proof, str) and _proof.strip() else ""
        )
        _update_summary = result.get("update_summary")
        update_summary = (
            _update_summary.strip()[:_UPDATE_SUMMARY_MAX_CHARS]
            if isinstance(_update_summary, str)
            else ""
        )
        if intent_text:
            segments.append(f"## Intent\n\n{_prose_safe(intent_text)}")
        if proof_text:
            segments.append(f"## Proof\n\n{_prose_safe(proof_text)}")
        elif intent_text:
            segments.append(f"## Proof\n\n{_NO_PROOF_LINE}")
        # Follow-up rounds (#634): name the files that changed since
        # the last reviewed head so the reader sees the increment
        # instead of a fresh whole-PR narrative. Validated at render
        # time like every other stored field.
        update_files = result.get("update_files")
        if update_summary:
            segments.append(
                "## Changes since last review\n\n" + _marker_safe(update_summary)
            )
        elif isinstance(update_files, list) and update_files:
            # Same render-time normalisation as the Addressed list (#807):
            # a PR-controlled filename can carry newlines, backticks and
            # a forged marker/heading into this posted body (#1932).
            names = []
            used_chars = 0
            for name in update_files[:50]:
                if not isinstance(name, str) or not name:
                    continue
                safe_name = _safe_inline_path(name, limit=_UPDATE_FILE_NAME_MAX_CHARS)
                if not safe_name:
                    continue
                entry_chars = len(safe_name) + 4  # "- `…`\n"
                if used_chars + entry_chars > _UPDATE_FILES_SEGMENT_MAX_CHARS:
                    break
                names.append(safe_name)
                used_chars += entry_chars
            if names:
                segments.append(
                    "## Changes since last review\n\n"
                    + "\n".join(f"- `{name}`" for name in names)
                )
        # Walkthrough extras (#28): validated again at render time so
        # legacy/hand-edited stored results cannot inject free text.
        walk_parts = []
        effort = result.get("effort")
        if (
            isinstance(effort, int)
            and not isinstance(effort, bool)
            and 1 <= effort <= 5
        ):
            walk_parts.append(f"- **Review effort:** {effort}/5")
        risk = result.get("merge_risk")
        if isinstance(risk, str) and risk.strip().lower() in ("low", "medium", "high"):
            walk_parts.append(f"- **Merge risk:** {risk.strip().lower()}")
        if walk_parts:
            segments.append("## Review details\n\n" + "\n".join(walk_parts))
        addressed = result.get("addressed")
        if isinstance(addressed, list) and addressed:
            lines = []
            head_sha = ""
            for entry in addressed:
                if not isinstance(entry, dict):
                    continue
                path, title = entry.get("path"), entry.get("title")
                line = entry.get("line")
                if not isinstance(path, str) or not path or not isinstance(title, str):
                    continue
                if isinstance(line, bool) or not isinstance(line, int):
                    continue
                # Path/title collapse newlines (#807): a prior-head
                # filename can contain backtick+newline+marker, which
                # would forge a Pascal marker (and a fake heading
                # section) inside the Addressed list. _marker_safe
                # breaks the marker token; the collapsed newline keeps
                # the entry on its one line.
                safe_path = _marker_safe(" ".join(path.splitlines()).replace("`", "'"))
                safe_title = _marker_safe(" ".join(title.splitlines()))
                # #1773: the same huge-int shape compose_explain_reply
                # degrades (#1700) reaches this render site through a
                # legacy/imported stored result — an unguarded f-string
                # raises ValueError before the POST claim and the job
                # retry-crashes to dead-letter. Degrade to the bare path
                # and keep the entry.
                line_text = _bounded_int_text(line)
                where = (
                    f"{safe_path}:{line_text}" if line_text is not None else safe_path
                )
                lines.append(f"- `{where}` {safe_title}")
                raw_head_sha = entry.get("head_sha")
                # The stored head_sha is interpolated into Pascal's
                # own heading line. Only a hex SHA is genuine; legacy/
                # hand-edited values (e.g. a newline forging a heading)
                # fall back to the generic heading (#1948).
                if isinstance(raw_head_sha, str):
                    candidate = raw_head_sha.strip()
                    if candidate and all(
                        ch in "0123456789abcdefABCDEF" for ch in candidate
                    ):
                        head_sha = candidate
            if lines:
                heading = (
                    f"### Addressed in {head_sha[:7]}:"
                    if head_sha
                    else "### Addressed in this update:"
                )
                segments.append(heading + "\n\n" + "\n".join(lines))
        # #1223: number the findings the way @pascal explain counts
        # them (stored order), without touching the machine-readable
        # title line that finding identity parses. Every field is
        # re-validated and sanitized like the other render-time fields.
        numbered: list[str] = []
        stored_comments = result.get("comments")
        if isinstance(stored_comments, list):
            for comment in stored_comments:
                if not isinstance(comment, dict):
                    continue
                path = comment.get("path")
                comment_body = comment.get("body")
                if not isinstance(path, str) or not path:
                    continue
                if not isinstance(comment_body, str):
                    continue
                title = comment_body.split("\n", 1)[0].strip().strip("*").strip()
                if not title:
                    continue
                safe_path = _marker_safe(" ".join(path.splitlines()).replace("`", "'"))
                safe_title = _marker_safe(title.replace("`", "'"))
                line_text = _bounded_int_text(comment.get("line"))
                where = (
                    f"{safe_path}:{line_text}" if line_text is not None else safe_path
                )
                numbered.append(f"{len(numbered) + 1}. `{where}` {safe_title}")
        if numbered:
            segments.append(
                "## Findings\n\n"
                + "\n".join(numbered)
                + "\n\nReply `@pascal explain <number>` to discuss one."
            )
        segments.append(base)
        return "\n\n".join(segments)

    def _shared_lgtm_review_id(self, claim: JobClaim, marker: str) -> int | None:
        """The single bot APPROVED review ending with marker, or None (#184)."""
        try:
            remote_reviews = self.github.list_reviews(
                claim.repo, claim.number, claim.installation_id
            )
        except Exception:  # noqa: BLE001 — reconciliation is best-effort
            return None
        if not isinstance(remote_reviews, list) or self.bot_login is None:
            return None
        matches = [
            review
            for review in remote_reviews
            if isinstance(review, dict)
            and isinstance(review.get("body"), str)
            and review["body"].rstrip().endswith(marker)
            and review.get("state") == "APPROVED"
            and isinstance(review.get("user"), dict)
            and review["user"].get("login") == self.bot_login
        ]
        if len(matches) != 1:
            return None
        review_id = matches[0].get("id")
        if (
            isinstance(review_id, bool)
            or not isinstance(review_id, int)
            or review_id <= 0
        ):
            return None
        return review_id

    def _record_shared_lgtm_posted(
        self,
        claim: JobClaim,
        lgtm_marker: str,
        review_id: int,
        *,
        result: dict | None = None,
    ) -> bool:
        """Record this job posted against a shared head-stable LGTM (#184).

        Another job owns the shared marker in review_results (UNIQUE), so
        this job's own row uses its per-job marker and points at the same
        remote review. Returns False when the row cannot be stored (the
        caller retries or falls through).
        """
        own_marker = f"<!-- pascal:{claim.job_id} -->"
        if isinstance(result, dict):
            payload = dict(result)
        else:
            payload = {
                "repo": claim.repo,
                "number": claim.number,
                "head_sha": claim.head_sha,
                "prompt_version": PROMPT_VERSION,
                "summary": "",
                "comments": [],
                "rejected_comments": [],
            }
        payload["outcome"] = "posted"
        payload["shared_marker"] = lgtm_marker
        try:
            self.store.save_posted_review_result(
                claim.job_id, own_marker, payload, review_id
            )
        except SpendSettlementConflict:
            try:
                prior = self.store.get_review_result(claim.job_id)
            except KeyError:
                return False
            return (
                prior.get("state") == "posted" and prior.get("review_id") == review_id
            )
        except KeyError:
            return False
        return True

    def _attestation(self, claim: JobClaim) -> dict:
        attempts = self.store.spend_attempts(claim.job_id)
        # #1905: resurrection-superseded settlements (#1838/#1904) are
        # accounted money, never serving attestations — exclude them
        # from the settled set so a fresh valid settle attests the
        # review (their charge stays in spend_state totals above).
        # Unmarked settled-invalid rows still poison validity.
        settled = [
            attempt
            for attempt in attempts
            if attempt["state"] == "settled"
            and not (
                isinstance(attempt["details"], dict)
                and attempt["details"].get("resurrection_superseded") is True
            )
        ]
        spend = self.store.spend_state(claim.job_id)
        details_valid = bool(settled) and all(
            _valid_spend_attempt(item) for item in settled
        )
        valid = (
            details_valid
            and not spend["blocked"]
            and Decimal(spend["reserved_usd"]) == 0
        )
        # Same malformed-details guard as the validator (#699): a
        # non-dict persisted details must read as empty, not crash
        # the attestation builder on the way to blocking.
        raw_details = settled[-1]["details"] if settled else {}
        details = raw_details if isinstance(raw_details, dict) else {}
        return {
            "valid": valid,
            "model": _finite_or_none(details.get("model")),
            "provider": _finite_or_none(details.get("provider")),
            "quantization": _finite_or_none(details.get("quantization")) or "unknown",
            "prompt_tokens": _finite_or_none(details.get("prompt_tokens")),
            "completion_tokens": _finite_or_none(details.get("completion_tokens")),
            "max_prompt_tokens": _finite_or_none(details.get("max_prompt_tokens")),
            "max_completion_tokens": _finite_or_none(
                details.get("max_completion_tokens")
            ),
            "completion_limit_parameter": _finite_or_none(
                details.get("completion_limit_parameter")
            ),
            "cost_usd": spend["charged_usd"],
            "budget_usd": spend["limit_usd"],
            "attempts": [
                {
                    "attempt_id": item["attempt_id"],
                    "reserved_usd": item["reserved_usd"],
                    "actual_usd": item["actual_usd"],
                    "generation_id": _finite_or_none(d.get("generation_id")),
                    "model": _finite_or_none(d.get("model")),
                    "provider": _finite_or_none(d.get("provider")),
                    "quantization": _finite_or_none(d.get("quantization")) or "unknown",
                    "prompt_tokens": _finite_or_none(d.get("prompt_tokens")),
                    "completion_tokens": _finite_or_none(d.get("completion_tokens")),
                    "max_prompt_tokens": _finite_or_none(d.get("max_prompt_tokens")),
                    "max_completion_tokens": _finite_or_none(
                        d.get("max_completion_tokens")
                    ),
                    "completion_limit_parameter": _finite_or_none(
                        d.get("completion_limit_parameter")
                    ),
                }
                for item in settled
                # Non-dict persisted details read as empty (#699),
                # matching the validator's guard above.
                for d in (
                    [item["details"]] if isinstance(item.get("details"), dict) else [{}]
                )
            ],
            "repo": claim.repo,
            "number": claim.number,
            "head_sha": claim.head_sha,
            "prompt_version": self._resolved_prompt_version(claim),
        }

    def _resume(self, claim: JobClaim, prior: dict, now: float) -> dict:
        state = prior["state"]
        if state == "posted":
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "posted",
                "review_id": prior["review_id"],
            }
        if state == "dry_run":
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "dry_run"}
        if state == "blocked":
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            stored_reason = prior.get("reason")
            if isinstance(stored_reason, str) and stored_reason.strip():
                return {
                    "job_id": claim.job_id,
                    "status": "blocked",
                    "reason": stored_reason,
                }
            # #2249: save_review_result(state="blocked") leaves reason
            # NULL; resuming such a row must not hand the head on as a
            # takeover (the block already ended the work for the head).
            # A whitespace-only legacy/corrupt reason is likewise blank:
            # classify it as ended instead of handing the head on.
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "stored blocked result has no reason",
            }
        # #714: a ready result under dry_run is NOT blocked here — it
        # routes through _deliver so the remote marker scan can reconcile
        # a review that already posted before the crash; _deliver's own
        # dry-run guard blocks only when no posted review exists.
        result = prior["result"]
        if not isinstance(result, dict):
            # Corrupt-row guard (#1076): `get_review_result` returns
            # whatever JSON parsed — a legacy/hand-seeded/migrated row
            # with an array or string payload crashed `.get` below and
            # every reclaim retried as transient instead of blocking.
            # Terminal-block it, mirroring the dry-run-recovery branch
            # above; a dict payload proceeds normally.
            self.store.block_review_result(
                claim.job_id, prior["marker"], "stored review result is not an object"
            )
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "corrupt stored review result",
            }
        for field in ("comments", "rejected_comments"):
            if field in result:
                value = result[field]
                if (
                    not isinstance(value, list)
                    or any(not isinstance(item, dict) for item in value)
                    or (field == "comments" and not _stored_comments_valid(value))
                ):
                    # #1566: a corrupt stored comments list reached the
                    # POST verbatim after begin_review_post claimed it.
                    # #1386: also reject list items with a malformed
                    # path/line/body/side shape, which otherwise passed
                    # begin_review_post and stranded the job in posting.
                    # Terminal-block like the non-dict guard above.
                    self.store.block_review_result(
                        claim.job_id,
                        prior["marker"],
                        f"stored review result {field} malformed",
                    )
                    if not self._finish(claim, now=now, state="blocked"):
                        return {"job_id": claim.job_id, "status": "lease_lost"}
                    return {
                        "job_id": claim.job_id,
                        "status": "blocked",
                        "reason": "corrupt stored review result",
                    }
        # #3108: the live path stores unread_files when the diff was cut
        # short and refuses APPROVE; recovery must not approve a PR the
        # model did not fully see. Rows without the key keep prior
        # behaviour; any malformed stored value fails closed.
        if "unread_files" not in result:
            unread = []
        else:
            unread = result["unread_files"]
            if not isinstance(unread, list) or any(
                not isinstance(p, str) or not p for p in unread
            ):
                unread = ["<malformed unread_files>"]
        if not result.get("comments") and (result.get("rejected_comments") or unread):
            # Mirror the live path (#66): findings existed but were all
            # gated/rejected — post nothing, and never APPROVE a PR the
            # gate did not actually vet as clean.
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "no_comments",
                **(
                    {
                        "reason": "too large to read in full: "
                        + ", ".join(unread[:3])
                        + (f" and {len(unread) - 3} more" if unread[3:] else "")
                    }
                    if unread
                    else {}
                ),
            }
        event = "APPROVE" if not result.get("comments") else "COMMENT"
        return self._deliver(
            claim,
            prior["marker"],
            result,
            state,
            now,
            event=event,
            post_started_at=prior.get("updated_at"),
        )

    def _resolved_bot_login(self) -> str | None:
        """Bot identity for marker ownership checks (#274).

        GitHub uses the configured app login; GitLab resolves the token
        user's username (cached in the client). Unknown identity fails
        closed so a planted marker can never suppress a real post."""
        if not isinstance(self.github, GitLabClient):
            return self.bot_login
        try:
            return self.github.current_username()
        except Exception as exc:  # noqa: BLE001 — unknown identity fails closed
            logger.warning("GitLab bot identity unavailable (%s)", type(exc).__name__)
            return None

    def _deliver(
        self,
        claim: JobClaim,
        marker: str,
        result: dict,
        state: str,
        now: float,
        *,
        event: str = "COMMENT",
        post_started_at: object = None,
    ) -> dict:
        comments = result.get("comments", [])
        if not isinstance(comments, list) or not _stored_comments_valid(comments):
            # #1386: a corrupt per-comment entry (non-dict, absolute/
            # traversal path, negative/bool line, non-str body, bogus
            # side) reaches the GitHub adapter's pre-send validation and
            # raises ValueError, which _deliver cannot distinguish from a
            # post-send failure -> stuck `posting`, then a false
            # "outcome unresolved" block on reclaim. Block before any
            # claim, with nothing sent.
            if state in {"ready", "posting"}:
                self.store.block_review_result(
                    claim.job_id, marker, "stored review comments are malformed"
                )
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "stored review comments are malformed",
            }
        if not comments and event != "APPROVE":
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "no_comments"}
        # Shape-check the attestation (#875): the .get default only
        # helps when the key is absent; a present-but-corrupt value
        # (None/list/...) raised AttributeError to the catch-all
        # and burned attempts as transient instead of blocking.
        _attestation = result.get("attestation")
        if not isinstance(_attestation, dict) or _attestation.get("valid") is not True:
            if state in {"ready", "posting"}:
                self.store.block_review_result(
                    claim.job_id, marker, "required spend attestation unavailable"
                )
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "attestation unavailable",
            }
        try:
            pull = self._current_pr(claim)
        except _StalePullRequest as exc:
            # A PR that is no longer the queued open head (closed, merged,
            # drafted, or the head moved) can never accept this POST: it is
            # a permanent condition, not a transient API failure. Retrying
            # only burns every attempt until the job dead-letters and posts
            # a misleading "attempts exhausted" status on a dead PR. Mirror
            # the identical guard at the head of _review.
            self.store.block_review_result(
                claim.job_id, marker, "PR head changed or no longer open"
            )
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            if exc.suppress_failure_status:
                self._silent_block_leases.add(claim.lease_token)
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "PR head changed or no longer open",
            }
        try:
            remote_reviews = self.github.list_reviews(
                claim.repo, claim.number, claim.installation_id
            )
        except PageBoundExceeded as exc:
            # #1803: a review-list bound overflow is permanent for this
            # PR — block deterministically instead of retrying forever.
            reason = f"review history exceeds supported size bound: {exc}"[:2000]
            try:
                self.store.block_review_result(claim.job_id, marker, reason)
            except (SpendSettlementConflict, KeyError) as conflict:
                # #1803 review: a marker/state/reason conflict means the
                # stored result cannot truthfully be marked blocked. The
                # review-list bound is permanent for this PR, so do not
                # fall through to retry_later (burning every attempt);
                # finish the job failed naming the bound and conflict
                # while leaving the stored result untouched.
                logger.warning(
                    "pagination-bound block conflict for %s: %s",
                    claim.job_id,
                    conflict,
                )
                failure = f"{reason} (block conflict: {conflict})"
                if not self._finish(claim, now=now, state="failed"):
                    return {"job_id": claim.job_id, "status": "lease_lost"}
                return {
                    "job_id": claim.job_id,
                    "status": _BOUND_CONFLICT_STATUS,
                    "reason": failure,
                }
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "blocked", "reason": reason}
        except Exception as exc:  # noqa: BLE001 — a read-only fetch can retry safely
            logger.warning("review post preflight deferred (%s)", _describe(exc))
            self._retry_shorten_pending = True
            return {"job_id": claim.job_id, "status": "retry_later"}
        # #275: list_reviews must be a list. A dict iterated its keys
        # (found no marker, then POSTed a duplicate) and None/int raised
        # past the preflight guard; route non-list answers through the
        # same retryable preflight failure instead.
        if not isinstance(remote_reviews, list):
            logger.warning(
                "review post preflight deferred (list_reviews returned %s)",
                type(remote_reviews).__name__,
            )
            self._retry_shorten_pending = True
            return {"job_id": claim.job_id, "status": "retry_later"}
        # A missing/non-str stored head_sha can never equal the
        # PR's current head — route it to the head-changed block
        # instead of raising KeyError to the catch-all (#875).
        _stored_sha = result.get("head_sha")
        if not isinstance(_stored_sha, str) or pull["head"]["sha"] != _stored_sha:
            self.store.block_review_result(
                claim.job_id, marker, "PR head changed before review submission"
            )
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "PR head changed before review submission",
            }
        candidates = [
            review
            for review in remote_reviews
            if isinstance(review, dict)
            and isinstance(review.get("body"), str)
            # Anchored to the trailing marker paragraph (#807, per
            # #532): only the marker _deliver appends last counts — a
            # forged marker anywhere earlier in the body (model text,
            # prior-head filenames) must not mark the job posted.
            and review["body"].rstrip().endswith(marker)
        ]
        bot_login = self._resolved_bot_login() if candidates else None
        matches = [
            review
            for review in candidates
            # #274: a dismissed (or still pending) review is not a live
            # Pascal post and must not mark the job posted.
            if review.get("state") not in ("DISMISSED", "PENDING")
            # #1592: the clean-PR LGTM marker is predictable from
            # repo/number/head, so anyone with PR access could plant a
            # review ending with it and suppress Pascal's real APPROVE.
            # Only Pascal's own review counts (fail closed when the bot
            # login is unknown), and an APPROVE delivery requires the
            # review to actually be APPROVED (GitLab notes carry no
            # approval state; the marker note is its own record).
            and bot_login is not None
            and isinstance(review.get("user"), dict)
            and review["user"].get("login") == bot_login
            and (
                event != "APPROVE"
                or isinstance(self.github, GitLabClient)
                or review.get("state") == "APPROVED"
            )
        ]
        if matches:
            review_id = matches[0].get("id") if len(matches) == 1 else None
            if (
                isinstance(review_id, bool)
                or not isinstance(review_id, int)
                or review_id <= 0
            ):
                self.store.block_review_result(
                    claim.job_id, marker, "review marker is ambiguous on GitHub"
                )
                if not self._finish(claim, now=now, state="blocked"):
                    return {"job_id": claim.job_id, "status": "lease_lost"}
                return {
                    "job_id": claim.job_id,
                    "status": "blocked",
                    "reason": "review marker is ambiguous on GitHub",
                }
            self.store.mark_review_posted(
                claim.job_id, marker, review_id, lease_token=claim.lease_token
            )
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "posted", "review_id": review_id}
        if state == "posting":
            # #490: the lease can expire while the original poster is
            # still inside create_review (a forward clock step makes it
            # instant). Blocking immediately would strand a live review
            # as "outcome unresolved" and make the original poster's
            # mark_review_posted conflict when it returns. Defer the
            # block for one grace period well past the 10s create
            # timeout so the marker lookup (or the poster's own
            # mark_review_posted) can settle the outcome first.
            if (
                isinstance(post_started_at, (int, float))
                and not isinstance(post_started_at, bool)
                and math.isfinite(post_started_at)
                and now - post_started_at < _POST_RECLAIM_GRACE_S
            ):
                logger.warning(
                    "review job %s: unresolved POST within grace period, "
                    "deferring block",
                    claim.job_id,
                )
                self._retry_shorten_pending = True
                return {"job_id": claim.job_id, "status": "retry_later"}
            self.store.block_review_result(
                claim.job_id,
                marker,
                "previous GitHub POST outcome unresolved; not resubmitting",
            )
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "previous GitHub POST outcome unresolved; not resubmitting",
            }
        if self.dry_run:
            # Keep the stored result consistent with the blocked job,
            # mirroring _resume's ready+dry_run guard (#1973): never
            # finish blocked while leaving the result in ready.
            if state in {"ready", "posting"}:
                self.store.block_review_result(
                    claim.job_id, marker, "live posting disabled on recovery"
                )
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "live posting disabled on recovery",
            }
        # Build the body BEFORE the one-shot claim (#876): a local
        # build failure must never strand the result in `posting`
        # with no POST attempted (reclaim would block it under a
        # false "outcome unresolved" reason). Join the marker on
        # its own paragraph-terminated line (#353):
        # the shipped .env.example REVIEW_*_BODY values carry no trailing
        # blank line, and the .env loader does not unescape \n, so fixing
        # only the template is fragile. Normalise at concatenation.
        # Revalidate the head immediately before the one-shot POST
        # claim (#1858): the preflight above ran before the paginated
        # list_reviews scan, so a push landing during that scan (or
        # the body build) would otherwise post — including a clean-PR
        # APPROVE — pinned to the superseded head. A failed re-check
        # (head moved, PR closed/drafted) routes to the same terminal
        # blocked branch; a transient get_pull_request error is not
        # _StalePullRequest and propagates to the retry path, leaving
        # the result in `ready` for a later pass.
        try:
            self._current_pr(claim)
        except _StalePullRequest:
            self.store.block_review_result(
                claim.job_id, marker, "PR head changed before review submission"
            )
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "PR head changed before review submission",
            }
        body = self._review_body(result, event).rstrip("\n") + "\n\n" + marker
        if not self.store.begin_review_post(
            claim.job_id, marker, lease_token=claim.lease_token
        ):
            return {"job_id": claim.job_id, "status": "post_claim_unavailable"}
        try:
            review_id = self.github.create_review(
                claim.repo,
                claim.number,
                claim.installation_id,
                commit_id=claim.head_sha,
                body=body,
                comments=comments,
                event=event,
            )
            self._mark_progress()
        except HTTPError as exc:
            # Definite rejections (#603 + #698): a received 4xx
            # answer says no review was created and the stored
            # payload can never post (400/422 validation — commit_id
            # moved, comment line no longer in the diff; 401/404 —
            # token/resource/permissions definitively rejected) —
            # retrying the same payload loops through every attempt
            # before blocking on reclaim with a false "outcome
            # unresolved" reason. Block now with the status
            # persisted; no lease burn, no reclaim cycle. (Distinct
            # from #411's definite 5xx and 429, which both
            # rearm below. A bare ValueError is NOT treated here:
            # adapters raise it both pre-send (validation) and
            # post-send (malformed response id), and only the
            # worker cannot tell which — that stays uncertain.)
            # #246: 403 + Retry-After is GitHub's secondary rate limit —
            # a definite rejection exactly like 429, so rearm it below
            # instead of blocking it as a permanent validation/permission
            # failure.
            rate_limited = exc.code == 429 or (
                exc.code == 403 and _has_retry_after(exc)
            )
            if not rate_limited and exc.code in (400, 401, 403, 404, 422):
                reason = f"GitHub rejected review POST (HTTP {exc.code})"
                logger.warning(
                    "GitHub review POST rejected definitively (HTTP %s); blocking",
                    exc.code,
                )
                self.store.block_review_result(claim.job_id, marker, reason)
                if not self._finish(claim, now=now, state="blocked"):
                    return {"job_id": claim.job_id, "status": "lease_lost"}
                return {
                    "job_id": claim.job_id,
                    "status": "blocked",
                    "reason": reason,
                }
            if rate_limited:
                rejected_at = time.time()
                retry_after_s = _retry_after_seconds(exc, rejected_at)
                try:
                    rearmed = self.store.rearm_review_post(
                        claim.job_id,
                        marker,
                        claim.lease_token,
                        now=rejected_at,
                        retry_after_s=retry_after_s,
                    )
                except sqlite3.Error as store_exc:
                    # The 429 is a definite non-post: a transient lock
                    # during the rearm must not leave the result in
                    # `posting` (#1564) where a later reclaim would
                    # falsely block it as an uncertain POST. Revert
                    # posting -> ready under the same lease token, and
                    # persist the same Retry-After deferral the rearm
                    # would have applied (Pascal #1564 review).
                    logger.warning(
                        "review POST 429 rearm failed transiently (%s); "
                        "reverting posting state",
                        type(store_exc).__name__,
                    )
                    try:
                        reverted = self.store.revert_review_post(
                            claim.job_id,
                            marker,
                            claim.lease_token,
                            now=rejected_at,
                            retry_after_s=retry_after_s,
                        )
                        if not reverted:
                            logger.warning(
                                "reverting review post state after 429 changed "
                                "nothing (lease/marker/state mismatch)"
                            )
                    except Exception as revert_exc:  # noqa: BLE001
                        logger.error(
                            "reverting review post state after 429 failed (%s)",
                            type(revert_exc).__name__,
                        )
                    return {"job_id": claim.job_id, "status": "retry_later"}
                if rearmed:
                    logger.warning("GitHub rate-limited review POST; retry deferred")
                    return {"job_id": claim.job_id, "status": "retry_later"}
            if 500 <= exc.code < 600:
                # #411: a definite 5xx says GitHub's edge answered without
                # committing a review (nothing was posted). Rearm with a
                # backoff instead of leaving posting/post_uncertain, which
                # the reclaim guard would permanently block.
                rejected_at = time.time()
                if self.store.rearm_review_post(
                    claim.job_id,
                    marker,
                    claim.lease_token,
                    now=rejected_at,
                    retry_after_s=_retry_after_seconds(exc, rejected_at),
                ):
                    logger.warning(
                        "GitHub review POST failed with HTTP %s; retry deferred",
                        exc.code,
                    )
                    return {"job_id": claim.job_id, "status": "retry_later"}
            logger.warning("GitHub review POST outcome uncertain (HTTP %s)", exc.code)
            return {"job_id": claim.job_id, "status": "post_uncertain"}
        except Exception as exc:  # noqa: BLE001 — marker lookup is the only safe recovery
            logger.warning("GitHub review POST outcome uncertain (%s)", _describe(exc))
            return {"job_id": claim.job_id, "status": "post_uncertain"}
        try:
            self.store.mark_review_posted(
                claim.job_id, marker, review_id, lease_token=claim.lease_token
            )
        except (SpendSettlementConflict, KeyError) as exc:
            # #490: another worker may have blocked the result while
            # this POST was in flight; the review exists on GitHub, but
            # the stored state refuses the transition. Degrade to the
            # existing uncertain-POST outcome instead of raising out of
            # _deliver (the reconcile path re-reads the remote marker).
            logger.warning(
                "review %s posted on GitHub but result state could not be "
                "recorded (%s)",
                review_id,
                exc,
            )
            return {"job_id": claim.job_id, "status": "post_uncertain"}
        if not self._finish(claim, now=now, state="complete"):
            return {"job_id": claim.job_id, "status": "lease_lost"}
        return {"job_id": claim.job_id, "status": "posted", "review_id": review_id}


def _parse_retention_days_env() -> float | None:
    """REVIEW_RETENTION_DAYS, fail-closed (#455): unset or a
    non-positive value disables the sweep (returns None); a finite
    positive number is the max ledger-row age in days. Anything
    unparseable is a SystemExit, mirroring REVIEW_DRY_RUN, so a
    typo cannot silently disable retention forever."""
    raw = os.environ.get("REVIEW_RETENTION_DAYS")
    if raw is None or not raw.strip():
        return None
    if not is_strict_decimal(raw):
        # #1278: strict ASCII decimal spelling only — float() accepts
        # underscores, "+", padding and non-ASCII digits.
        raise SystemExit(f"REVIEW_RETENTION_DAYS must be a number of days, got {raw!r}")
    try:
        value = float(raw)
    except ValueError as exc:
        raise SystemExit(
            f"REVIEW_RETENTION_DAYS must be a number of days, got {raw!r}"
        ) from exc
    if not _retention_days_seconds_finite(value):
        raise SystemExit(f"REVIEW_RETENTION_DAYS must be finite, got {raw!r}")
    return value if value > 0 else None


def _parse_interval_env(name: str) -> float | None:
    """Parse an interval env var fail-closed (#1789): unset/blank keeps
    the default cadence (returns None); 0 disables the sweep; a finite
    positive number sets the seconds between passes. Malformed, negative,
    or non-finite values are a SystemExit, mirroring REVIEW_DRY_RUN /
    REVIEW_RETENTION_DAYS, so a typo cannot silently disable or hammer
    the sweep."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise SystemExit(f"{name} must be a number of seconds, got {raw!r}") from exc
    if not math.isfinite(value) or value < 0:
        raise SystemExit(f"{name} must be finite and non-negative, got {raw!r}")
    return value


def _parse_reconcile_interval_env() -> float | None:
    """REVIEW_RECONCILE_INTERVAL_S, fail-closed (#1789)."""
    return _parse_interval_env("REVIEW_RECONCILE_INTERVAL_S")


def _parse_redo_interval_env() -> float | None:
    """REVIEW_REDO_INTERVAL_S, fail-closed; 0 disables scheduled redos."""
    return _parse_interval_env("REVIEW_REDO_INTERVAL_S")


_DEFAULT_GITLAB_API_URL = "https://gitlab.com/api/v4"


def _resolve_gitlab_api_url() -> str:
    """GITLAB_API_URL, validated at startup (#1595): blank/whitespace
    falls back to the documented default (like REVIEW_LOCAL_BASE_URL),
    and a non-blank value must be an http(s) URL with a host — otherwise
    every job dies at transport after a healthy boot."""
    raw = os.environ.get("GITLAB_API_URL", "")
    value = raw.strip() if isinstance(raw, str) else ""
    if not value:
        return _DEFAULT_GITLAB_API_URL
    from engine.config import _validate_base_url

    try:
        return _validate_base_url(value, "GITLAB_API_URL")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _parse_dry_run_env() -> bool:
    """REVIEW_DRY_RUN, fail-closed (#350): strip + recognise
    true/false/1/0/yes/no (case-insensitive); anything else is a
    SystemExit so a malformed safety switch fails loudly instead of
    silently meaning live posting. Unset keeps the documented default
    (false = live)."""
    raw = os.environ.get("REVIEW_DRY_RUN")
    if raw is None:
        return False
    value = raw.strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no", ""):
        return False
    raise SystemExit(f"REVIEW_DRY_RUN must be true/false, got {raw!r}")


def _sleep_poll_slice(
    worker, poll_seconds: float, stop_event: threading.Event | None = None
) -> None:
    """Sleep between ticks in heartbeat-fresh slices (#568 review).

    The staleness threshold is a fixed 60s but poll intervals up to
    3600s are accepted, so one long time.sleep would age an idle,
    healthy worker's heartbeat past the threshold between ticks.
    Sleep in _HEARTBEAT_REFRESH_S slices instead, refreshing the
    heartbeat after each slice; workers without the heartbeat hook
    (test fakes) simply sleep. KeyboardInterrupt propagates."""
    refresh = getattr(worker, "_record_heartbeat", None)
    remaining = poll_seconds
    while remaining > 0 and (stop_event is None or not stop_event.is_set()):
        step = min(remaining, _HEARTBEAT_REFRESH_S)
        if stop_event is None:
            time.sleep(step)
        elif stop_event.wait(step):
            return
        remaining -= step
        if refresh is not None:
            # run_worker_loop ticks under run_once's default worker_id.
            refresh("review-worker", time.time())


def run_worker_loop(
    worker,
    *,
    once: bool = False,
    poll_seconds: float = 5.0,
    stop_event: threading.Event | None = None,
) -> dict | None:
    """Run a queue worker continuously, or process exactly one item."""
    if not isinstance(once, bool):
        raise ValueError("once must be a boolean")
    if (
        isinstance(poll_seconds, bool)
        or not isinstance(poll_seconds, (int, float))
        or not _poll_seconds_plausible(poll_seconds)
    ):
        raise ValueError("poll_seconds must be finite, positive, and <= 3600")
    while stop_event is None or not stop_event.is_set():
        try:
            result = worker.run_once(once=True) if once else worker.run_once()
        except sqlite3.Error as exc:
            # #192: survive transient ledger errors (locked/busy/IO)
            # instead of exiting the worker loop and the container.
            logger.warning("worker tick skipped (%s)", exc)
            if once:
                return None
            _sleep_poll_slice(worker, poll_seconds, stop_event)
            continue
        if result is None:
            if once:
                # #463: --once on an empty queue must not be silent at the
                # configured INFO level; continuous polling stays quiet.
                logger.info("no queued delivery job")
            else:
                logger.debug("delivery queue empty")
        else:
            reason = result.get("reason")
            detail = f" ({reason})" if isinstance(reason, str) and reason else ""
            logger.info(
                "delivery job %s: %s%s",
                result["job_id"],
                result["status"],
                detail,
            )
        if once:
            return result
        if result is None or result["status"] in {
            "retry_later",
            "post_uncertain",
            "post_claim_unavailable",
        }:
            _sleep_poll_slice(worker, poll_seconds, stop_event)
    return None


def run_worker_pool(
    workers,
    *,
    once: bool = False,
    poll_seconds: float = 5.0,
) -> None:
    """Run several single-job workers concurrently, one loop per worker.

    Each thread owns a distinct DeliveryWorker instance because the
    worker keeps per-tick handles (attempt gate, follow-up queue, lease
    renewal) on ``self``; the shared DeliveryStore uses short-lived
    SQLite connections and atomic claims, and the GitHub client guards
    its token cache with locks. One thread per worker lets reviews run
    truly in parallel instead of serialising the whole queue behind a
    single claim/review/post tick.
    """
    workers = list(workers)
    if not workers:
        raise ValueError("workers must not be empty")
    if len(workers) == 1:
        return run_worker_loop(workers[0], once=once, poll_seconds=poll_seconds)
    stop_event = threading.Event()
    errors: list[BaseException] = []
    errors_lock = threading.Lock()

    def run_one(worker) -> None:
        try:
            run_worker_loop(
                worker,
                once=once,
                poll_seconds=poll_seconds,
                stop_event=stop_event,
            )
        except KeyboardInterrupt:
            stop_event.set()
        except BaseException as exc:  # noqa: BLE001 — re-raised on the caller
            with errors_lock:
                errors.append(exc)
            stop_event.set()

    threads = [
        threading.Thread(target=run_one, args=(worker,), daemon=True)
        for worker in workers
    ]
    for thread in threads:
        thread.start()
    try:
        while True:
            alive = [thread for thread in threads if thread.is_alive()]
            if not alive:
                break
            alive[0].join(timeout=0.2)
    except KeyboardInterrupt:
        stop_event.set()
        raise
    if errors:
        raise errors[0]


def _resolve_worker_concurrency(cli_value, env_value) -> int:
    """Parse --concurrency / REVIEW_WORKER_CONCURRENCY fail-closed."""
    raw = env_value if cli_value is None else cli_value
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return 1
    if isinstance(raw, bool):
        raise SystemExit("worker concurrency must be an integer between 1 and 64")
    if isinstance(raw, int):
        value = raw
    else:
        text = str(raw).strip()
        if not re.fullmatch(r"[0-9]+", text):
            raise SystemExit(
                f"worker concurrency must be an integer between 1 and 64, got {raw!r}"
            )
        # Strip leading zeros before int() so an absurdly long env value
        # cannot raise ValueError from Python's int-string digit limit.
        digits = text.lstrip("0") or "0"
        value = int(digits) if len(digits) <= 2 else 65
    if value < 1 or value > 64:
        raise SystemExit(
            f"worker concurrency must be an integer between 1 and 64, got {value}"
        )
    return value


def main(argv=None) -> int:
    """Run the delivery worker (live posting by default; set REVIEW_DRY_RUN=true for dry-run)."""
    # #1504: the entrypoint spawns us as an async shell child, so
    # SIGINT/SIGQUIT inherit SIG_IGN; restore default handling first.
    restore_child_signal_dispositions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--once",
        action="store_true",
        help="process one job and exit instead of polling",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=5.0,
        help="sleep interval when the queue is empty or deferred",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="parallel review workers in this process (default: "
        "REVIEW_WORKER_CONCURRENCY or 1; max 64)",
    )
    args = parser.parse_args(argv)
    if not _poll_seconds_plausible(args.poll_seconds):
        parser.error("--poll-seconds must be finite, positive, and <= 3600")
    load_dotenv()
    concurrency = _resolve_worker_concurrency(
        args.concurrency, os.environ.get("REVIEW_WORKER_CONCURRENCY")
    )
    if args.once and concurrency != 1:
        raise SystemExit("--once cannot be combined with worker concurrency > 1")
    configure_logging(
        log_to=log_file("worker")
    )  # without this every worker INFO log is dropped (#386); after dotenv so REVIEW_DELIVERY_DB from .env anchors the log dir
    platform = os.environ.get("PASCAL_PLATFORM", "github").lower()
    if platform not in ("github", "gitlab"):
        raise SystemExit("PASCAL_PLATFORM must be 'github' or 'gitlab'")
    app_id = os.environ.get("GITHUB_APP_ID", "")
    key_path = os.environ.get("GITHUB_APP_PRIVATE_KEY_PATH", "")
    gitlab_token = os.environ.get("GITLAB_TOKEN", "").strip()
    budget = os.environ.get("REVIEW_MAX_REVIEW_COST_USD", "")
    max_tokens = os.environ.get("REVIEW_MAX_COMPLETION_TOKENS", "")
    if platform == "gitlab":
        if not gitlab_token or not budget or not max_tokens:
            raise SystemExit(
                "GITLAB_TOKEN, REVIEW_MAX_REVIEW_COST_USD, "
                "and REVIEW_MAX_COMPLETION_TOKENS are required for PASCAL_PLATFORM=gitlab"
            )
    elif not app_id or not key_path or not budget or not max_tokens:
        raise SystemExit(
            "GITHUB_APP_ID, GITHUB_APP_PRIVATE_KEY_PATH, "
            "REVIEW_MAX_REVIEW_COST_USD, and REVIEW_MAX_COMPLETION_TOKENS are required"
        )
    try:
        # Budget validated inside this guard too (#546): the ctor's
        # Decimal parse raises ValueError, which must abort with
        # the clean SystemExit the sibling int() above already gets,
        # not a boot traceback.
        budget_usd = DeliveryWorker._validate_budget(budget)
        if not is_strict_int(max_tokens):
            # #1278: bare int() accepted "1_0", "+5", padding and
            # non-ASCII digits; require strict ASCII decimal.
            raise ValueError("max_completion_tokens must be a positive integer")
        max_tokens = int(max_tokens)
        if max_tokens <= 0 or max_tokens > _MAX_SANE_COMPLETION_TOKENS:
            raise ValueError("max_completion_tokens must be a positive integer")
        settings = Settings.from_env(default_prompt_version=PROMPT_VERSION)
        # #1623: platform-client constructors validate their inputs too
        # (GITHUB_APP_ID decimal, GITLAB_TOKEN non-blank, key file
        # readable); a bad value must abort with the same clean
        # SystemExit and BEFORE the ledger is created/migrated, not
        # leave a traceback and a stray delivery.sqlite3 behind.
        if platform == "gitlab":
            app: DeliveryClient = GitLabClient(
                gitlab_token,
                base_url=_resolve_gitlab_api_url(),
            )
        else:
            app = GitHubApp(app_id=app_id, private_key_path=key_path)
    except (ValueError, TypeError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    # #2186: parse the fail-closed safety switches before the ledger is
    # constructed (#1623 residual): a typo'd REVIEW_DRY_RUN /
    # REVIEW_RETENTION_DAYS must abort cleanly without leaving a stray
    # created/migrated delivery.sqlite3 behind. Live posting is the
    # default; set REVIEW_DRY_RUN=true to run in dry-run mode (fetch +
    # review + store, but never post to GitHub). Parsed fail-closed
    # (#350): unrecognised values abort startup.
    dry_run = _parse_dry_run_env()
    retention_days = _parse_retention_days_env()
    reconcile_interval_s = _parse_reconcile_interval_env()
    redo_interval_s = _parse_redo_interval_env()
    try:
        store = DeliveryStore(
            os.environ.get("REVIEW_DELIVERY_DB", "data/delivery.sqlite3")
        )
    except (
        StoreCorruptionError,
        WALHeaderInvalidError,
        ValueError,
        TypeError,
        OSError,
    ) as exc:
        # #1514/#1515/#1516: a corrupt or unopenable ledger, or a WAL that
        # SQLite would silently discard, is a clean one-line exit at startup.
        raise SystemExit(str(exc)) from exc
    review_body = os.environ.get(
        "REVIEW_REVIEW_BODY", "Pascal approves this change 🐶\n\n"
    )
    comment_body = os.environ.get(
        "REVIEW_COMMENT_BODY", "Pascal at your service 🐶\n\n"
    )
    worker_kwargs = dict(
        budget_usd=budget_usd,
        max_completion_tokens=max_tokens,
        dry_run=dry_run,
        review_body=review_body,
        comment_body=comment_body,
        retention_days=retention_days,
        reconcile_interval_s=reconcile_interval_s,
        redo_interval_s=redo_interval_s,
    )
    if concurrency == 1:
        worker = DeliveryWorker(store, app, settings, **worker_kwargs)
        try:
            run_worker_loop(worker, once=args.once, poll_seconds=args.poll_seconds)
        except KeyboardInterrupt:
            logger.info("delivery worker stopped")
        return 0
    workers = [
        DeliveryWorker(
            store,
            app,
            settings,
            reconcile=(index == 0),
            **worker_kwargs,
        )
        for index in range(concurrency)
    ]
    logger.info("delivery worker pool starting concurrency=%d", concurrency)
    try:
        run_worker_pool(workers, once=args.once, poll_seconds=args.poll_seconds)
    except KeyboardInterrupt:
        logger.info("delivery worker stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
