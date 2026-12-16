"""Durable asynchronous worker for GitHub review deliveries."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError

from engine.gate import file_path_key, path_skipped
from engine.config import (
    KNOWN_PASS_MODES,
    Settings,
    configure_logging,
    load_dotenv,
    log_file,
)
from engine.prompt import PROMPT_VERSION
from engine.reviewer import review_pr
from engine.linked_issues import fetch_linked_issues, parse_linked_issue_numbers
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
from .github import GitHubApp
from .gitlab import GitLabClient
from .platform import DeliveryClient
from engine.providers import OverBudgetError, UnpriceableRoute
from .review_payload import build_inline_comments
from .store import (
    _SHA_RE,
    BudgetExceeded,
    DeadLetter,
    DeliveryStore,
    JobClaim,
    SpendError,
)

logger = logging.getLogger(__name__)
# Floor for the total lease-age cap in _renew_lease_loop: renewal never
# extends a claim beyond max(4 * lease_seconds, this) total (#67 review).
_MAX_TOTAL_LEASE_S = 3600.0
_DEFAULT_LEASE_S = 1800.0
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
    """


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
# How often a configured retention sweep may run (#455): the deletes
# are cheap indexed scans, but there is no reason to take the write
# lock more than hourly.
_RETENTION_INTERVAL_S = 3600.0
# Missed-webhook reconciliation sweep cadence (#1772): slow like the
# retention sweep — minutes, not a poll interval — so a sick API
# degrades to webhook-only behavior instead of a hot loop.
_RECONCILE_INTERVAL_S = 300.0
_RECONCILE_FAILURE_RETRY_S = 60.0
# Per-sweep bounds: repos rescanned and PRs enqueued per pass, so a
# huge install cannot monopolize a tick (the next pass continues).
_RECONCILE_MAX_REPOS = 20
_RECONCILE_MAX_ENQUEUES = 100
# Heartbeat refresh slice inside the lease-renewal thread (#568 review):
# half the store's 60s staleness threshold, so a worker busy on a long
# review stays visibly alive instead of flapping worker_alive=false.
_HEARTBEAT_REFRESH_S = 30.0


_MAX_POLL_SECONDS = 3600.0
# Most recent posted-review PRs whose reactions are polled on each
# job start, so a reaction on a merged PR's last review is not lost
# when there is no later job for that PR (#1236).
_FEEDBACK_PRS = 5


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


_SUMMARY_MAX_CHARS = 1500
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


_TITLE_LINE_RE = re.compile(r"^\*\*\[[^\]]*\]\s*(.*?)\*\*\s*$")


def _parsed_title(comment: dict) -> str:
    """Finding title parsed from the posted body's first line."""
    body = comment.get("body") if isinstance(comment.get("body"), str) else ""
    first_line = body.splitlines()[0] if body else ""
    match = _TITLE_LINE_RE.match(first_line)
    return match.group(1).strip() if match else first_line.strip()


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
    key = hashlib.sha256(f"{path}\n{title}".encode("utf-8")).hexdigest()[:16]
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
        for line in patch.splitlines():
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


def compose_explain_reply(finding: dict, index: int, total: int) -> str:
    """Deterministic `@pascal explain` reply from a stored finding.

    No model call (and no spend) is involved: the posted inline comment
    already carries severity, title, body, and any suggestion, so the
    reply restates that finding in-thread with its location.
    """
    path = finding.get("path") if isinstance(finding.get("path"), str) else "?"
    line = finding.get("line")
    body = finding.get("body") if isinstance(finding.get("body"), str) else ""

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
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            or not math.isfinite(lease_seconds)
            or lease_seconds <= 0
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
        self.lease_seconds = lease_seconds
        self.review_body = review_body
        self.comment_body = comment_body
        self.retention_days = retention_days
        self._last_retention_at: float | None = None
        self._last_reconcile_at: float | None = None
        self._reconcile_cursor: int = 0

    @staticmethod
    def _validate_budget(budget_usd) -> Decimal:
        """Parse the per-review cost cap; ValueError unless finite and positive.

        Shared by the ctor and main()'s startup guard (#546) so a
        malformed REVIEW_MAX_REVIEW_COST_USD aborts via main()'s
        clean SystemExit instead of a boot traceback."""
        if isinstance(budget_usd, bool):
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
        self, *, worker_id: str = "review-worker", now: float | None = None
    ) -> dict | None:
        current = time.time() if now is None else float(now)
        self._record_heartbeat(worker_id, current)
        self._maybe_prune_retention(current)
        self._maybe_reconcile(current)
        self._drain_commands()
        dead_lettered: list[DeadLetter] = []
        # Claim with a fresh timestamp sampled AFTER the (unbounded)
        # command drain (#980): reusing tick-start `current` would make
        # lease_until = tick_start + lease_seconds, so a slow drain
        # could leave the claim born expired and immediately reclaimable.
        claim_now = time.time() if now is None else current
        claim = self.store.claim_next(
            worker_id=worker_id,
            now=claim_now,
            lease_seconds=self.lease_seconds,
            dead_lettered=dead_lettered,
        )
        # Jobs this scan dead-lettered exhausted their attempts without
        # ever finishing; their last posted status is still `pending`.
        # Post the terminal failure status once per job (#359).
        for dead in dead_lettered:
            self._post_dead_letter_status(dead)
        if claim is None:
            return None
        stop_renewal = threading.Event()
        renewal = threading.Thread(
            target=self._renew_lease_loop,
            args=(claim, stop_renewal, worker_id),
            daemon=True,
        )
        renewal.start()
        try:
            return self._run_claimed(claim, current)
        finally:
            stop_renewal.set()
            renewal.join(timeout=1)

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

    def _maybe_prune_retention(self, now: float) -> None:
        """Hourly retention sweep when retention_days is configured (#455).

        Best-effort like the rest of the drain: a sweep failure is
        logged, never allowed to stop command/job processing, and
        the timestamp only advances on success so the next pass
        retries. Disabled entirely when retention_days is None.
        """
        if self.retention_days is None:
            return
        if (
            self._last_retention_at is not None
            and now - self._last_retention_at < _RETENTION_INTERVAL_S
        ):
            return
        try:
            pruned = self.store.prune_retention(
                max_age_seconds=self.retention_days * 86400.0, now=now
            )
        except Exception as exc:  # noqa: BLE001 — sweep must not block the drain
            logger.warning("ledger retention sweep failed: %s", exc)
            return
        self._last_retention_at = now
        if pruned["webhook_deliveries"] or pruned["pascal_commands"]:
            logger.info("ledger retention pruned %s", pruned)

    def _maybe_reconcile(self, now: float) -> None:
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
        if (
            self._last_reconcile_at is not None
            and now - self._last_reconcile_at < _RECONCILE_INTERVAL_S
        ):
            return
        list_open = getattr(self.github, "list_open_pull_requests", None)
        if list_open is None:
            return
        try:
            known = self.store.known_repos()
        except Exception as exc:  # noqa: BLE001 — sweep must not block the drain
            # A sick store gets the same bounded retry as a failing
            # repo list, not an every-tick re-query (Pascal, PR #1774).
            self._last_reconcile_at = self._reconcile_failed_at(now)
            logger.warning("reconciliation sweep skipped (%s)", exc)
            return
        enqueued = 0
        failed = False
        # Rotating window (Pascal, PR #1774): the scan bound is
        # per-pass, not a permanent cut-off — advance a cursor over
        # the known-repo ordering so successive passes cover
        # different repos and a dormant repo past the first window
        # is still eventually scanned. Wraps when the tail is done.
        total = len(known)
        window = known[:_RECONCILE_MAX_REPOS]
        if total > _RECONCILE_MAX_REPOS:
            offset = self._reconcile_cursor % total
            window = (known[offset:] + known[:offset])[:_RECONCILE_MAX_REPOS]
            self._reconcile_cursor = (offset + _RECONCILE_MAX_REPOS) % total
        for repo, installation_id in window:
            # Enqueue budget spent: stop listing further repos too, not
            # just enqueueing from them (each list_open is paginated).
            if enqueued >= _RECONCILE_MAX_ENQUEUES:
                break
            try:
                pulls = list_open(repo, installation_id)
            except Exception as exc:  # noqa: BLE001 — per-repo degrade
                failed = True
                logger.warning(
                    "reconciliation list failed for %s (%s); skipping repo",
                    repo,
                    exc,
                )
                continue
            if not isinstance(pulls, list):
                failed = True  # malformed response = failed pass (Pascal, PR #1774)
                logger.warning(
                    "reconciliation list for %s was not a list; skipping", repo
                )
                continue
            for pull in pulls:
                if enqueued >= _RECONCILE_MAX_ENQUEUES:
                    break
                if self._enqueue_reconciled(repo, installation_id, pull):
                    enqueued += 1
        # Cadence on every pass, failure or not (Pascal, PR #1774):
        # a clean pass waits the full interval; a pass with a
        # failing repo waits a bounded retry delay instead of being
        # stale (= every-tick rescan of up to 20 repos against a
        # permanently sick API, e.g. a revoked installation).
        if failed:
            self._last_reconcile_at = self._reconcile_failed_at(now)
        else:
            self._last_reconcile_at = now
        if enqueued:
            logger.info("reconciliation enqueued %s missed review(s)", enqueued)

    @staticmethod
    def _reconcile_failed_at(now: float) -> float:
        """Retry-after mark for a failed pass: bounded delay, not a hot loop."""
        return now - (_RECONCILE_INTERVAL_S - _RECONCILE_FAILURE_RETRY_S)

    def _enqueue_reconciled(self, repo: str, installation_id: int, pull) -> bool:
        """Enqueue one listed open head; True iff a job was created/reused.

        The platform record is re-validated with the same shape guards
        the command path uses (#874): a non-dict entry, a bool/float
        number, a non-open/draft state, or a non-hex head SHA is
        skipped — enqueue_review's own validation would raise and
        poison the sweep. Delivery ids are deterministic per head so
        a rescan dedupes at the delivery row too.
        """
        if not isinstance(pull, dict):
            return False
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
            return False
        delivery_id = f"reconcile:{repo}#{number}:{head['sha']}:{PROMPT_VERSION}"
        try:
            result = self.store.enqueue_review(
                delivery_id=delivery_id,
                payload_sha256=hashlib.sha256(delivery_id.encode("utf-8")).hexdigest(),
                repo=repo,
                number=number,
                head_sha=head["sha"],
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
        """
        interval = max(0.05, self.lease_seconds / 3)
        slice_s = min(interval, _HEARTBEAT_REFRESH_S)
        deadline = time.monotonic() + max(4 * self.lease_seconds, _MAX_TOTAL_LEASE_S)
        next_renewal = time.monotonic() + interval
        consecutive_failures = 0
        while not stop.is_set():
            # Refresh the heartbeat in short slices so a long job stays
            # visibly alive; stop.wait returns True promptly on shutdown.
            # Lease renewal itself keeps the interval cadence above.
            if stop.wait(slice_s):
                return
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
        consecutive_failures = 0
        while not stop.wait(interval):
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
            if prior is not None:
                result = self._resume(claim, prior, current)
            else:
                # Fresh job: make the queued/running state visible on the
                # PR immediately, before the (slow) model work starts.
                self._post_review_status(claim, "pending", "Pascal review in progress")
                result = self._review(claim, current)
            self._post_result_status(claim, result)
            return result
        except SpendAttemptUnsettled as exc:
            attempts = self.store.spend_attempts(claim.job_id)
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
                if not self._finish(claim, now=current, state="blocked"):
                    return {"job_id": claim.job_id, "status": "lease_lost"}
                return {"job_id": claim.job_id, "status": "blocked"}
            logger.warning("review job %s awaiting spend reconciliation", claim.job_id)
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
                SpendBreachError: "budget exceeded",
            }.get(type(exc), type(exc).__name__)
            self._post_review_status(
                claim, "failure", f"Pascal review blocked: {reason}"
            )
            if not self._finish(claim, now=current, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "blocked"}
        except Exception as exc:  # noqa: BLE001 — leave lease to expire for safe recovery
            logger.warning(
                "review job %s deferred (%s)", claim.job_id, type(exc).__name__
            )
            return {"job_id": claim.job_id, "status": "retry_later"}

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
        for command in self.store.pending_commands(limit=limit):
            claim_token = uuid.uuid4().hex
            if not self.store.claim_command(command["command_id"], claim_token):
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
                    type(exc).__name__,
                )
                self.store.release_command(command["command_id"], claim_token)
                continue
            finally:
                stop_renewal.set()
                renewal.join(timeout=1)
            if not self.store.mark_command_processed(
                command["command_id"], claim_token=claim_token
            ):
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
        # Same-head re-review dedups inside enqueue_review (one job per
        # repo/number/head/version) — a command on an already-reviewed
        # (complete/posted) head is therefore a no-op, matching webhook
        # idempotency. explicit_retry (#189) is the one exception: a
        # command resurrects a dead-lettered (failed) or blocked-
        # without-result job at this head with a fresh attempt budget,
        # so an explicit retrigger is never a silent no-op (live
        # #1778/#1818). A job with a stored result is never resurrected.
        self.store.enqueue_review(
            delivery_id=f"command:{command['command_id']}",
            payload_sha256=hashlib.sha256(
                command["command_id"].encode("utf-8")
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

    def _handle_explain(self, command: dict) -> None:
        comments = self.store.latest_review_comments(command["repo"], command["number"])
        actor = command.get("actor") if isinstance(command.get("actor"), str) else ""
        prefix = f"@{actor} " if actor else ""
        argument = command.get("argument")
        try:
            # int() rejects some str.isdigit() characters (e.g. "²"), so
            # parse defensively: unparsable arguments get the usage reply.
            index = int(argument) if isinstance(argument, str) else None
        except ValueError:
            index = None
        if index is None:
            reply = (
                f"{prefix}Usage: `@pascal explain <finding-number>` "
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
            stored = self.store.latest_review_comments(claim.repo, number)
            if not stored:
                return
            remote = list_comments(claim.repo, number, claim.installation_id)
        except Exception:  # noqa: BLE001 — feedback polling is best-effort
            logger.debug("reaction feedback poll skipped for %s#%s", claim.repo, number)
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
            cost = len(json.dumps(entry))
            if cost > budget:
                continue
            budget -= cost
            entries.append(entry)
        return entries

    def _finish(self, claim: JobClaim, *, now: float, state: str = "complete") -> bool:
        """Checked finish (#68): False means the lease was lost.

        `store.finish` only updates while this worker still owns a
        live lease; ignoring its result let a stale worker report
        posted/complete after another worker reclaimed the job.
        """
        finished = self.store.finish(
            claim.job_id, claim.lease_token, now=now, state=state
        )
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
            raise _StalePullRequest("pull request is no longer the queued open head")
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
            return
        create_status = getattr(self.github, "create_status", None)
        if create_status is None:
            return
        try:
            create_status(
                claim.repo, claim.head_sha, claim.installation_id, state, description
            )
        except Exception:  # noqa: BLE001 — status feedback is best-effort
            logger.debug("review status post skipped (%s)", state)

    def _post_result_status(self, claim: JobClaim, result: dict) -> None:
        """Map a terminal job result to a commit status.

        Success means the review job completed (posted, dry-run, or
        nothing postable) — the findings themselves live in the posted
        review. Blocked jobs surface their reason; non-terminal results
        (retry_later, post_uncertain) leave the pending status standing.
        """
        status = result.get("status")
        if status == "blocked":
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
            self._post_review_status(
                claim, "success", "Pascal review complete: no postable findings"
            )
        elif status in ("posted", "complete"):
            self._post_review_status(claim, "success", "Pascal review posted")

    def _post_dead_letter_status(self, dead: DeadLetter) -> None:
        """Terminal failure status for a job dead-lettered by a claim
        scan (#359). DeadLetter is not a JobClaim, so post directly via
        the same best-effort seam as _post_review_status. Dry-run
        publishes nothing (#1820)."""
        if self.dry_run:
            return
        create_status = getattr(self.github, "create_status", None)
        if create_status is None:
            return
        try:
            create_status(
                dead.repo,
                dead.head_sha,
                dead.installation_id,
                "failure",
                "Pascal review failed: attempts exhausted",
            )
        except Exception:  # noqa: BLE001 — status feedback is best-effort
            logger.debug("dead-letter status post skipped (%s)", dead.job_id)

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
                "reason": f"unknown pass mode {resolved_mode!r}",
            }
        if claim.prompt_version != PROMPT_VERSION:
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "unsupported prompt version",
            }
        try:
            pull = self._current_pr(claim)
        except _StalePullRequest:
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "PR head changed or no longer open",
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
        repo_rules, repo_contracts = self._repo_rules_and_contracts(
            claim, pull, repo_config
        )
        self._poll_reaction_feedback(claim)
        files = self.github.list_pull_files(
            claim.repo,
            claim.number,
            claim.installation_id,
            skip_globs=repo_config.skip_paths,
        )
        if not isinstance(files, list):
            raise ValueError("invalid pull request file response")
        if repo_config.skip_paths:
            files = [f for f in files if not _path_skipped(f, repo_config.skip_paths)]
        if not files:
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "skipped"}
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
            if f.get("patch_omitted") is True
        ]
        if omitted:
            reason = f"diff too large to review: {omitted[0]}"
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "blocked", "reason": reason}
        if self.settings.repo_context:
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
        )
        # The durably queued prompt version governs the review: settings.prompt_version
        # defaults from env, but the queue stamps PROMPT_VERSION at enqueue time.
        # Run what was queued, so v15 (summary/suggestions) actually takes effect
        # and the executed prompt always matches the job's cache key.
        run_settings = replace(
            effective_settings(self.settings, repo_config),
            prompt_version=claim.prompt_version,
            pass_mode=resolved_mode,
        )
        # Follow-up rounds (#634): when a prior review was posted for
        # a different head, scope the summary to the incremental diff
        # since that head. Findings still anchor to the full PR diff.
        previous_head_sha, update_files = self._update_scope(claim)
        if update_files:
            pr["update_diff"] = update_files
            pr["previous_head_sha"] = previous_head_sha
        findings = review_pr(pr, run_settings, budget=budget)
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
        inline, rejected = build_inline_comments(findings, files)
        addressed = self._addressed_findings(claim, inline)
        attestation = self._attestation(claim)
        # Clean PRs use a head-stable LGTM tag as the store marker; it doubles
        # as the atomic idempotency key (queue dedups by head) so a clean PR
        # never accumulates multiple approvals. Finding-bearing PRs keep the
        # per-job marker so each push posts its own review.
        marker = (
            f"<!-- pascal:lgtm:{claim.repo}#{claim.number}:{claim.head_sha} -->"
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
            "prompt_version": claim.prompt_version,
            "summary": summary,
            "comments": inline,
            "rejected_comments": rejected,
            "attestation": attestation,
            "outcome": outcome,
            "addressed": addressed,
            "verify_failed": bool(pr.get("verify_failed")),
            **({"intent": intent} if intent else {}),
            **({"proof": proof} if proof else {}),
            "effort": pr.get("effort"),
            "merge_risk": pr.get("merge_risk"),
        }
        if update_files:
            result["previous_head_sha"] = previous_head_sha
            result["update_files"] = [f["filename"] for f in update_files[:50]]
        self.store.save_review_result(claim.job_id, marker, result, state=state)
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
        if not inline and not rejected:
            # Truly clean PR: post an APPROVE review; the marker is the
            # head-stable LGTM tag so a clean PR never accumulates approvals.
            return self._deliver(claim, marker, result, "ready", now, event="APPROVE")
        if not inline:
            # Findings existed but were gated/rejected: surface nothing; do
            # not APPROVE a PR the gate did not actually vet as clean.
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {
                "job_id": claim.job_id,
                "status": "no_comments",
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

    def _repo_rules_and_contracts(self, claim: JobClaim, pull: dict, config):
        """Repo rules + contracts at the base SHA, config pre-fetched."""
        _config, rules, contracts = fetch_repo_rules(
            self.github,
            claim.repo,
            self._repo_base_sha(pull),
            claim.installation_id,
            config=config,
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
        search_code = getattr(self.github, "search_code", None)
        if search_code is None:
            return []
        entries: list[dict] = []
        budget = 4000
        for symbol in _changed_symbols(files):
            if len(symbol) > _MAX_CHANGED_SYMBOL_LEN:
                continue
            for linked_repo in config.linked_repos:
                if budget <= 0:
                    return entries
                try:
                    hits = search_code(linked_repo, symbol, claim.installation_id)
                except Exception:  # noqa: BLE001 — cross-repo context is best-effort
                    logger.debug(
                        "cross-repo search skipped for %s %s", linked_repo, symbol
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
                    cost = len(json.dumps(entry))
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
        numbers = parse_linked_issue_numbers(f"{title}\n{body}")
        if not numbers:
            return []
        try:
            return fetch_linked_issues(
                self.github, claim.repo, numbers, claim.installation_id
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
        parallel burst under an overall deadline (#384): the char budget
        is still applied in largest-patch order afterwards, so results
        are identical to the old serial loop on the fast path.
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
                logger.debug("repo context skipped for %s", name)
                return None
            return text if isinstance(text, str) and text else None

        deadline = time.monotonic() + _CONTEXT_FETCH_DEADLINE_S
        fetched: dict[int, str | None] = {}
        ex = ThreadPoolExecutor(
            max_workers=min(_CONTEXT_FETCH_WORKERS, len(candidates))
        )
        futures: dict = {}
        try:
            futures = {ex.submit(fetch, f): f for f in candidates}
            try:
                # as_completed raises TimeoutError when the deadline
                # passes with futures outstanding; that is the normal
                # slow-endpoint exit, not an error (#384 review).
                for fut in as_completed(futures, timeout=_CONTEXT_FETCH_DEADLINE_S):
                    if time.monotonic() > deadline:
                        break
                    f = futures[fut]
                    try:
                        fetched[id(f)] = fut.result()
                    except Exception:  # noqa: BLE001 — fetch already swallows; belt
                        fetched[id(f)] = None
            except FuturesTimeoutError:
                # concurrent.futures.TimeoutError is the builtin
                # TimeoutError only on Python >=3.11; naming the
                # futures class keeps the deadline catch correct on
                # older interpreters too (#384 review).
                pass
        finally:
            # Cancel what never started and do NOT wait for in-flight
            # calls: shutdown(wait=True) would drain every queued
            # fetch and defeat the deadline. In-flight threads finish
            # on their own client timeout in the background; their
            # results are simply unused.
            for fut in futures:
                fut.cancel()
            ex.shutdown(wait=False, cancel_futures=True)
        budget = _CONTEXT_MAX_TOTAL_CHARS
        for f in candidates:
            if budget <= 0:
                break
            text = fetched.get(id(f))
            if not text:
                continue
            # Never exceed the total budget: store only the remaining chars,
            # so the summed context across files stays under the documented cap.
            kept = text[:budget]
            f["context"] = kept
            budget -= len(kept)

    def _update_scope(self, claim: JobClaim) -> tuple[str, list[dict]]:
        """Follow-up scope (#634): (previous_head_sha, update_files).

        Best-effort like the addressed annotation: any failure (no
        prior posted review, client without compare, compare error,
        malformed rows) degrades to ("", []) so the review falls back
        to the full-PR summary instead of failing.
        """
        try:
            prior = self.store.previous_review_result(
                claim.repo, claim.number, exclude_head_sha=claim.head_sha
            )
        except Exception:  # noqa: BLE001 — follow-up scope is best-effort
            logger.debug(
                "follow-up scope lookup skipped for %s#%s", claim.repo, claim.number
            )
            return "", []
        if not prior:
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

    def _addressed_findings(self, claim: JobClaim, inline: list[dict]) -> list[dict]:
        """Prior-head findings no longer present in this review (#21).

        Best-effort annotation: any store failure degrades to no
        addressed section rather than blocking the review itself.
        """
        try:
            prior = self.store.previous_review_result(
                claim.repo, claim.number, exclude_head_sha=claim.head_sha
            )
        except Exception:  # noqa: BLE001 — addressed annotation is best-effort
            logger.debug("addressed lookup skipped for %s#%s", claim.repo, claim.number)
            return []
        if not prior:
            return []
        prior_comments = prior["result"].get("comments")
        if not isinstance(prior_comments, list):
            return []
        return find_addressed(prior_comments, inline, claim.head_sha)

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
        if intent_text:
            segments.append(f"## Intent\n\n{_marker_safe(intent_text)}")
        if proof_text:
            segments.append(f"## Proof\n\n{_marker_safe(proof_text)}")
        elif intent_text:
            segments.append(f"## Proof\n\n{_NO_PROOF_LINE}")
        # Follow-up rounds (#634): name the files that changed since
        # the last reviewed head so the reader sees the increment
        # instead of a fresh whole-PR narrative. Validated at render
        # time like every other stored field.
        update_files = result.get("update_files")
        if isinstance(update_files, list) and update_files:
            names = [
                name for name in update_files[:50] if isinstance(name, str) and name
            ]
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
                if isinstance(entry.get("head_sha"), str) and entry["head_sha"]:
                    head_sha = entry["head_sha"]
            if lines:
                heading = (
                    f"### Addressed in {head_sha[:7]}:"
                    if head_sha
                    else "### Addressed in this update:"
                )
                segments.append(heading + "\n\n" + "\n".join(lines))
        segments.append(base)
        return "\n\n".join(segments)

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
            "prompt_version": claim.prompt_version,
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
            return {"job_id": claim.job_id, "status": "blocked"}
        if state == "ready" and self.dry_run:
            self.store.block_review_result(
                claim.job_id, prior["marker"], "live posting disabled on recovery"
            )
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "blocked"}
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
        if not result.get("comments") and result.get("rejected_comments"):
            # Mirror the live path (#66): findings existed but were all
            # gated/rejected — post nothing, and never APPROVE a PR the
            # gate did not actually vet as clean.
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "no_comments"}
        event = "APPROVE" if not result.get("comments") else "COMMENT"
        return self._deliver(claim, prior["marker"], result, state, now, event=event)

    def _deliver(
        self,
        claim: JobClaim,
        marker: str,
        result: dict,
        state: str,
        now: float,
        *,
        event: str = "COMMENT",
    ) -> dict:
        comments = result.get("comments", [])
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
        except _StalePullRequest:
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
            return {
                "job_id": claim.job_id,
                "status": "blocked",
                "reason": "PR head changed or no longer open",
            }
        try:
            remote_reviews = self.github.list_reviews(
                claim.repo, claim.number, claim.installation_id
            )
        except Exception as exc:  # noqa: BLE001 — a read-only fetch can retry safely
            logger.warning("review post preflight deferred (%s)", type(exc).__name__)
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
        matches = [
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
                return {"job_id": claim.job_id, "status": "blocked"}
            self.store.mark_review_posted(claim.job_id, marker, review_id)
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "posted", "review_id": review_id}
        if state == "posting":
            self.store.block_review_result(
                claim.job_id,
                marker,
                "previous GitHub POST outcome unresolved; not resubmitting",
            )
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "blocked"}
        if self.dry_run:
            if not self._finish(claim, now=now, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "blocked"}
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
        if not self.store.begin_review_post(claim.job_id, marker):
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
            # from #411's definite 5xx, which should rearm; 429
            # rearms below. A bare ValueError is NOT treated here:
            # adapters raise it both pre-send (validation) and
            # post-send (malformed response id), and only the
            # worker cannot tell which — that stays uncertain.)
            if exc.code in (400, 401, 404, 422):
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
            if exc.code == 429:
                rejected_at = time.time()
                if self.store.rearm_review_post(
                    claim.job_id,
                    marker,
                    claim.lease_token,
                    now=rejected_at,
                    retry_after_s=_retry_after_seconds(exc, rejected_at),
                ):
                    logger.warning("GitHub rate-limited review POST; retry deferred")
                    return {"job_id": claim.job_id, "status": "retry_later"}
            logger.warning("GitHub review POST outcome uncertain (HTTP %s)", exc.code)
            return {"job_id": claim.job_id, "status": "post_uncertain"}
        except Exception as exc:  # noqa: BLE001 — marker lookup is the only safe recovery
            logger.warning(
                "GitHub review POST outcome uncertain (%s)", type(exc).__name__
            )
            return {"job_id": claim.job_id, "status": "post_uncertain"}
        self.store.mark_review_posted(claim.job_id, marker, review_id)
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
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise SystemExit(
            f"REVIEW_RETENTION_DAYS must be a number of days, got {raw!r}"
        ) from exc
    if not _retention_days_seconds_finite(value):
        raise SystemExit(f"REVIEW_RETENTION_DAYS must be finite, got {raw!r}")
    return value if value > 0 else None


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


def _sleep_poll_slice(worker, poll_seconds: float) -> None:
    """Sleep between ticks in heartbeat-fresh slices (#568 review).

    The staleness threshold is a fixed 60s but poll intervals up to
    3600s are accepted, so one long time.sleep would age an idle,
    healthy worker's heartbeat past the threshold between ticks.
    Sleep in _HEARTBEAT_REFRESH_S slices instead, refreshing the
    heartbeat after each slice; workers without the heartbeat hook
    (test fakes) simply sleep. KeyboardInterrupt propagates."""
    refresh = getattr(worker, "_record_heartbeat", None)
    remaining = poll_seconds
    while remaining > 0:
        step = min(remaining, _HEARTBEAT_REFRESH_S)
        time.sleep(step)
        remaining -= step
        if refresh is not None:
            # run_worker_loop ticks under run_once's default worker_id.
            refresh("review-worker", time.time())


def run_worker_loop(
    worker, *, once: bool = False, poll_seconds: float = 5.0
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
    while True:
        result = worker.run_once()
        if result is None:
            logger.debug("delivery queue empty")
        else:
            logger.info("delivery job %s: %s", result["job_id"], result["status"])
        if once:
            return result
        if result is None or result["status"] in {
            "retry_later",
            "post_uncertain",
            "post_claim_unavailable",
        }:
            _sleep_poll_slice(worker, poll_seconds)


def main(argv=None) -> int:
    """Run the delivery worker (live posting by default; set REVIEW_DRY_RUN=true for dry-run)."""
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
    args = parser.parse_args(argv)
    if not _poll_seconds_plausible(args.poll_seconds):
        parser.error("--poll-seconds must be finite, positive, and <= 3600")
    load_dotenv()
    configure_logging(
        log_to=log_file("worker")
    )  # without this every worker INFO log is dropped (#386); after dotenv so REVIEW_DELIVERY_DB from .env anchors the log dir
    platform = os.environ.get("PASCAL_PLATFORM", "github").lower()
    if platform not in ("github", "gitlab"):
        raise SystemExit("PASCAL_PLATFORM must be 'github' or 'gitlab'")
    app_id = os.environ.get("GITHUB_APP_ID", "")
    key_path = os.environ.get("GITHUB_APP_PRIVATE_KEY_PATH", "")
    gitlab_token = os.environ.get("GITLAB_TOKEN", "")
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
        max_tokens = int(max_tokens)
        if max_tokens <= 0 or max_tokens > _MAX_SANE_COMPLETION_TOKENS:
            raise ValueError("max_completion_tokens must be a positive integer")
        settings = Settings.from_env()
    except (ValueError, TypeError) as exc:
        raise SystemExit(str(exc)) from exc
    store = DeliveryStore(os.environ.get("REVIEW_DELIVERY_DB", "data/delivery.sqlite3"))
    if platform == "gitlab":
        app: DeliveryClient = GitLabClient(
            gitlab_token,
            base_url=os.environ.get("GITLAB_API_URL", "https://gitlab.com/api/v4"),
        )
    else:
        app = GitHubApp(app_id=app_id, private_key_path=key_path)
    # Live posting is the default; set REVIEW_DRY_RUN=true to run in
    # dry-run mode (fetch + review + store, but never post to GitHub).
    # Parsed fail-closed (#350): unrecognised values abort startup.
    dry_run = _parse_dry_run_env()
    retention_days = _parse_retention_days_env()
    review_body = os.environ.get(
        "REVIEW_REVIEW_BODY", "Pascal approves this change 🐶\n\n"
    )
    comment_body = os.environ.get(
        "REVIEW_COMMENT_BODY", "Pascal at your service 🐶\n\n"
    )
    worker = DeliveryWorker(
        store,
        app,
        settings,
        budget_usd=budget_usd,
        max_completion_tokens=max_tokens,
        dry_run=dry_run,
        review_body=review_body,
        comment_body=comment_body,
        retention_days=retention_days,
    )
    try:
        run_worker_loop(worker, once=args.once, poll_seconds=args.poll_seconds)
    except KeyboardInterrupt:
        logger.info("delivery worker stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
