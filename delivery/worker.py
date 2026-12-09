"""Durable asynchronous worker for GitHub review deliveries."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import logging
import math
import os
import re
import threading
import time
import uuid
from dataclasses import replace
from datetime import timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError

from engine.config import KNOWN_PASS_MODES, Settings, load_dotenv
from engine.prompt import PROMPT_VERSION
from engine.reviewer import review_pr
from engine.linked_issues import fetch_linked_issues, parse_linked_issue_numbers
from engine.rules import effective_settings, fetch_repo_rules, rules_for_files

from engine.budget import ReviewBudget, SpendAttemptUnsettled
from .github import GitHubApp
from .gitlab import GitLabClient
from .platform import DeliveryClient
from engine.providers import UnpriceableRoute
from .review_payload import build_inline_comments
from .store import BudgetExceeded, DeliveryStore, JobClaim

logger = logging.getLogger(__name__)
# Floor for the total lease-age cap in _renew_lease_loop: renewal never
# extends a claim beyond max(4 * lease_seconds, this) total (#67 review).
_MAX_TOTAL_LEASE_S = 3600.0
_DEFAULT_LEASE_S = 1800.0
# Repo-context fetch caps (best-effort; the prompt truncates context lines
# anyway, these bound the GitHub API work and prompt payload size).
_CONTEXT_MAX_FILES = 20
_CONTEXT_MAX_TOTAL_CHARS = 262144
_SUMMARY_MAX_CHARS = 1500


def _valid_spend_attempt(attempt: dict) -> bool:
    details = attempt["details"]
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
        and limit_parameter in {"max_completion_tokens", "max_tokens"}
        and actual.is_finite()
        and actual >= 0
        and reported.is_finite()
        and reported == actual
    )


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
    path = file.get("filename") or file.get("path") if isinstance(file, dict) else None
    return isinstance(path, str) and any(fnmatch.fnmatch(path, g) for g in globs)


_TITLE_LINE_RE = re.compile(r"^\*\*\[[^\]]*\]\s*(.*?)\*\*\s*$")


def _finding_identity(comment: dict) -> tuple[str, str, str]:
    """Stable (finding_key, path, title) for a stored inline comment (#18).

    The key hashes path + finding title (parsed from the posted body's
    ``**[severity/category] Title**`` first line), so the same kind of
    finding across PRs aggregates into one memory entry while distinct
    findings stay separate.
    """
    path = comment.get("path") if isinstance(comment.get("path"), str) else ""
    body = comment.get("body") if isinstance(comment.get("body"), str) else ""
    first_line = body.splitlines()[0] if body else ""
    match = _TITLE_LINE_RE.match(first_line)
    title = match.group(1).strip() if match else first_line.strip()
    key = hashlib.sha256(f"{path}\n{title}".encode("utf-8")).hexdigest()[:16]
    return key, path[:500], title[:300]


def find_addressed(
    prior_comments: list[dict], new_comments: list[dict], head_sha: str, *, limit: int = 20
) -> list[dict]:
    """Prior findings with no match in the new review are addressed (#21).

    A prior finding matches a new one on the same path when the line is
    within ±3 or the parsed title is identical — the same agreement
    notions the gate uses — so a moved or retitled-but-present finding
    is not falsely reported as addressed. Returns capped entries
    sorted by path/line, each stamped with the addressing head SHA.
    """
    def matches(prior: dict, new: dict) -> bool:
        if prior.get("path") != new.get("path"):
            return False
        pl, nl = prior.get("line"), new.get("line")
        if (
            isinstance(pl, int) and not isinstance(pl, bool)
            and isinstance(nl, int) and not isinstance(nl, bool)
            and abs(pl - nl) <= 3
        ):
            return True
        prior_title = _finding_identity(prior)[2]
        return bool(prior_title) and prior_title == _finding_identity(new)[2]

    addressed = []
    for prior in prior_comments:
        if not isinstance(prior, dict):
            continue
        if any(isinstance(c, dict) and matches(prior, c) for c in new_comments):
            continue
        _, path, title = _finding_identity(prior)
        line = prior.get("line")
        addressed.append({
            "path": path,
            "line": line if isinstance(line, int) and not isinstance(line, bool) else 0,
            "title": title,
            "head_sha": head_sha,
        })
    addressed.sort(key=lambda e: (e["path"], e["line"], e["title"]))
    return addressed[:limit]


_DEF_LINE_RE = re.compile(r"^\+\s*(async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")


def _changed_symbols(files: list[dict], *, cap: int = 10) -> list[str]:
    """Symbol names defined by added lines in the diff (#30 v1).

    Regex-scoped to added def/class lines (the changed definitions);
    deduped in first-seen order, capped.
    """
    symbols: list[str] = []
    seen: set[str] = set()
    for f in files:
        patch = f.get("patch") if isinstance(f, dict) else None
        if not isinstance(patch, str):
            continue
        for line in patch.splitlines():
            match = _DEF_LINE_RE.match(line)
            if match and match.group(3) not in seen:
                seen.add(match.group(3))
                symbols.append(match.group(3))
                if len(symbols) >= cap:
                    return symbols
    return symbols


def compose_explain_reply(finding: dict, index: int, total: int) -> str:
    """Deterministic `@pascal explain` reply from a stored finding.

    No model call (and no spend) is involved: the posted inline comment
    already carries severity, title, body, and any suggestion, so the
    reply restates that finding in-thread with its location.
    """
    path = finding.get("path") if isinstance(finding.get("path"), str) else "?"
    line = finding.get("line")
    body = finding.get("body") if isinstance(finding.get("body"), str) else ""
    where = f"{path}:{line}" if isinstance(line, int) and not isinstance(line, bool) else path
    return (
        f"Finding #{index} of {total} at `{where}`:\n\n{body}\n\n"
        "— Pascal (push a new commit to re-run the review on the updated head)"
    )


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
    ):
        if isinstance(budget_usd, bool):
            raise ValueError("budget_usd must be a finite positive amount")
        try:
            budget = Decimal(str(budget_usd))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError("budget_usd must be a finite positive amount") from exc
        if not budget.is_finite() or budget <= 0:
            raise ValueError("budget_usd must be a finite positive amount")
        if (
            isinstance(max_completion_tokens, bool)
            or not isinstance(max_completion_tokens, int)
            or max_completion_tokens <= 0
        ):
            raise ValueError("max_completion_tokens must be a positive integer")
        if not isinstance(dry_run, bool):
            raise ValueError("dry_run must be a boolean")
        if not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("lease_seconds must be finite and positive")
        self.store = store
        self.github = github
        self.settings = settings
        self.budget_usd = budget
        self.max_completion_tokens = max_completion_tokens
        self.dry_run = dry_run
        self.lease_seconds = lease_seconds
        self.review_body = review_body
        self.comment_body = comment_body

    def run_once(
        self, *, worker_id: str = "review-worker", now: float | None = None
    ) -> dict | None:
        current = time.time() if now is None else float(now)
        self._drain_commands()
        claim = self.store.claim_next(
            worker_id=worker_id, now=current, lease_seconds=self.lease_seconds
        )
        if claim is None:
            return None
        stop_renewal = threading.Event()
        renewal = threading.Thread(
            target=self._renew_lease_loop, args=(claim, stop_renewal), daemon=True
        )
        renewal.start()
        try:
            return self._run_claimed(claim, current)
        finally:
            stop_renewal.set()
            renewal.join(timeout=1)

    def _renew_lease_loop(self, claim: JobClaim, stop: threading.Event) -> None:
        """Extend the claim lease periodically while a review runs (#67).

        A long review must not lose its lease mid-flight and be
        double-claimed by another worker. Renewal failures (lease
        already lost/finished) are logged and retried next tick until
        stopped; the claim-token checks in finish() remain the guard.
        Renewal is bounded by a total lease-age cap so a hung review
        cannot hold its lease forever past the dead-letter path.
        """
        interval = max(0.05, self.lease_seconds / 3)
        deadline = time.monotonic() + max(4 * self.lease_seconds, _MAX_TOTAL_LEASE_S)
        consecutive_failures = 0
        while not stop.wait(interval):
            if time.monotonic() >= deadline:
                logger.warning(
                    "lease renewal giving up for job %s after max lease age; "
                    "letting it expire for reclaim",
                    claim.job_id,
                )
                return
            try:
                renewed = self.store.renew_lease(
                    claim.job_id, claim.lease_token,
                    lease_seconds=self.lease_seconds,
                )
            except Exception as exc:  # noqa: BLE001 — retry next tick
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    # Persistent (not transient) failure: the lease will
                    # expire unrenewed — surface it loudly, keep trying.
                    logger.warning(
                        "lease renewal for job %s failing repeatedly (%s); "
                        "lease may expire and be reclaimed",
                        claim.job_id, type(exc).__name__,
                    )
                else:
                    logger.debug(
                        "lease renewal for %s failed (%s)",
                        claim.job_id, type(exc).__name__,
                    )
                continue
            consecutive_failures = 0
            if not renewed:
                logger.warning("lease renewal lost for job %s", claim.job_id)
                return

    def _run_claimed(self, claim: JobClaim, current: float) -> dict:
        try:
            self.store.set_review_budget(claim.job_id, self.budget_usd)
            try:
                prior = self.store.get_review_result(claim.job_id)
            except KeyError:
                prior = None
            if prior is not None:
                result = self._resume(claim, prior, current)
            else:
                # Fresh job: make the queued/running state visible on the
                # PR immediately, before the (slow) model work starts.
                self._post_review_status(
                    claim, "pending", "Pascal review in progress"
                )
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
                elif attempt["state"] == "settled" and not _valid_spend_attempt(
                    attempt
                ):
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
        except (BudgetExceeded, UnpriceableRoute) as exc:
            logger.warning(
                "review job %s blocked before a billable send (%s)",
                claim.job_id,
                type(exc).__name__,
            )
            reason = {
                BudgetExceeded: "budget exceeded",
                UnpriceableRoute: "unpriceable route",
            }.get(type(exc), type(exc).__name__)
            self._post_review_status(
                claim, "failure", f"Pascal review blocked: {reason}"
            )
            if not self._finish(claim, now=current, state="blocked"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "blocked"}
        except (
            Exception
        ) as exc:  # noqa: BLE001 — leave lease to expire for safe recovery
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
        explain reply may duplicate), never silently lose the command.
        """
        for command in self.store.pending_commands(limit=limit):
            claim_token = uuid.uuid4().hex
            if not self.store.claim_command(command["command_id"], claim_token):
                continue
            try:
                self._handle_command(command)
            except Exception as exc:  # noqa: BLE001 — retry on the next drain, don't drop
                logger.warning(
                    "pascal command %s failed (%s); will retry",
                    command["command_id"], type(exc).__name__,
                )
                self.store.release_command(command["command_id"], claim_token)
                continue
            self.store.mark_command_processed(
                command["command_id"], claim_token=claim_token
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
        if (
            not isinstance(pull, dict)
            or pull.get("number") != command["number"]
            or pull.get("state") != "open"
            or pull.get("draft") is not False
            or not isinstance(head, dict)
            or not isinstance(head.get("sha"), str)
        ):
            logger.info("review command %s: PR no longer open at a reviewable head", command["command_id"])
            return
        # Same-head re-review dedups inside enqueue_review (one job per
        # repo/number/head/version) — a command on an already-reviewed
        # head is therefore a no-op, matching webhook idempotency.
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
        )

    def _handle_explain(self, command: dict) -> None:
        comments = self.store.latest_review_comments(
            command["repo"], command["number"]
        )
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
            reply = prefix + compose_explain_reply(comments[index - 1], index, len(comments))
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
        review-comments API when a later job for the same PR starts and
        upserted with the finding's identity — aggregated per finding,
        this becomes the prompt memory window (#18).
        """
        list_comments = getattr(self.github, "list_review_comments", None)
        if list_comments is None:
            return
        try:
            stored = self.store.latest_review_comments(claim.repo, claim.number)
            remote = list_comments(
                claim.repo, claim.number, claim.installation_id
            )
        except Exception:  # noqa: BLE001 — feedback polling is best-effort
            logger.debug("reaction feedback poll skipped for %s#%s", claim.repo, claim.number)
            return
        wanted = {
            (c.get("path"), c.get("line"), c.get("body")): c
            for c in stored
            if isinstance(c, dict)
        }
        for remote_comment in remote:
            if not isinstance(remote_comment, dict):
                continue
            key = (
                remote_comment.get("path"),
                remote_comment.get("line"),
                remote_comment.get("body"),
            )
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
                if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                    try:
                        self.store.record_feedback(
                            repo=claim.repo,
                            number=claim.number,
                            comment_id=comment_id,
                            sentiment=sentiment,
                            reaction_count=count,
                            finding_key=finding_key,
                            path=finding_path,
                            finding_title=finding_title,
                        )
                    except Exception:  # noqa: BLE001 — keep polling other comments
                        logger.debug("feedback record skipped for comment %s", comment_id)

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
                isinstance(positive, bool) or not isinstance(positive, int)
                or isinstance(negative, bool) or not isinstance(negative, int)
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
                    if isinstance(row.get("finding_title"), str) else ""
                ),
                "signal": signal,
                "positive": positive,
                "negative": negative,
            }
            cost = len(entry["path"]) + len(entry["finding_title"]) + 40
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
            logger.warning(
                "lost lease finishing job %s state=%s", claim.job_id, state
            )
        return finished

    def _current_pr(self, claim: JobClaim) -> dict:
        pull = self.github.get_pull_request(
            claim.repo, claim.number, claim.installation_id
        )
        head = pull.get("head") if isinstance(pull, dict) else None
        if (
            not isinstance(pull, dict)
            or isinstance(pull.get("number"), bool)
            or not isinstance(pull.get("number"), int)
            or pull.get("number") != claim.number
            or pull.get("state") != "open"
            or pull.get("draft") is not False
            or not isinstance(head, dict)
            or head.get("sha") != claim.head_sha
        ):
            raise ValueError("pull request is no longer the queued open head")
        return pull

    def _post_review_status(self, claim: JobClaim, state: str, description: str) -> None:
        """Best-effort commit status (issue #15): a status failure (missing
        permission, API error, a client without create_status) must never
        block or alter the review result itself."""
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
            self._post_review_status(
                claim, "failure", f"Pascal review blocked{detail}"
            )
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
        except ValueError:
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
        repo_config, repo_rules, repo_contracts = self._repo_config_and_rules(claim, pull)
        labels = _label_names(pull)
        # always_review wins over skip when both match.
        if labels & set(repo_config.skip_labels) and not labels & set(
            repo_config.always_review_labels
        ):
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "skipped"}
        self._poll_reaction_feedback(claim)
        files = self.github.list_pull_files(
            claim.repo, claim.number, claim.installation_id
        )
        if not isinstance(files, list):
            raise ValueError("invalid pull request file response")
        if repo_config.skip_paths:
            files = [
                f
                for f in files
                if not _path_skipped(f, repo_config.skip_paths)
            ]
        if not files:
            if not self._finish(claim, now=now, state="complete"):
                return {"job_id": claim.job_id, "status": "lease_lost"}
            return {"job_id": claim.job_id, "status": "skipped"}
        if self.settings.repo_context:
            self._add_repo_context(claim, files)
        pr = {
            "title": pull.get("title") if isinstance(pull.get("title"), str) else "",
            "body": pull.get("body") if isinstance(pull.get("body"), str) else "",
            "files": files,
            "rules": [
                rule.as_payload() for rule in rules_for_files(repo_rules, files)
            ],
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
                self.budget_usd if resolved_mode in ("per_file", "experts") else None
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
        findings = review_pr(pr, run_settings, budget=budget)
        summary = pr.get("summary")
        summary = summary.strip()[:_SUMMARY_MAX_CHARS] if isinstance(summary, str) else ""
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
            "effort": pr.get("effort"),
            "merge_risk": pr.get("merge_risk"),
        }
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

    def _repo_config_and_rules(self, claim: JobClaim, pull: dict):
        """Repo .pascal config + rules at the base SHA (never the PR head)."""
        base = pull.get("base") if isinstance(pull, dict) else None
        base_sha = base.get("sha") if isinstance(base, dict) else None
        return fetch_repo_rules(
            self.github, claim.repo, base_sha, claim.installation_id
        )

    def _cross_repo_context(self, claim: JobClaim, files: list[dict], config) -> list[dict]:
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
            for linked_repo in config.linked_repos:
                if budget <= 0:
                    return entries
                try:
                    hits = search_code(linked_repo, symbol, claim.installation_id)
                except Exception:  # noqa: BLE001 — cross-repo context is best-effort
                    logger.debug("cross-repo search skipped for %s %s", linked_repo, symbol)
                    continue
                if not isinstance(hits, list):
                    continue
                for hit in hits[:3]:
                    if not isinstance(hit, dict):
                        continue
                    path = hit.get("path") if isinstance(hit.get("path"), str) else ""
                    snippet = hit.get("snippet") if isinstance(hit.get("snippet"), str) else ""
                    text = f"# {symbol} referenced in {linked_repo}:\n{path}: {snippet}"
                    if len(text) > budget:
                        continue
                    budget -= len(text)
                    entries.append({"source": f"{linked_repo}:{path}", "text": text})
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
            logger.debug("linked issue fetch skipped for %s#%s", claim.repo, claim.number)
            return []

    def _add_repo_context(self, claim: JobClaim, files: list[dict]) -> None:
        """Fetch surrounding file text at the queued head SHA for the prompt.

        Best-effort: a missing, binary, oversized, or failing file is skipped;
        context is optional and never blocks a review. Largest patches first,
        capped by file count and total chars.
        """
        budget = _CONTEXT_MAX_TOTAL_CHARS
        candidates = sorted(
            (f for f in files if f.get("patch")),
            key=lambda f: len(f.get("patch") or ""),
            reverse=True,
        )
        for f in candidates[:_CONTEXT_MAX_FILES]:
            if budget <= 0:
                break
            path = f.get("filename")
            if not isinstance(path, str) or not path:
                continue
            try:
                text = self.github.get_file_contents(
                    claim.repo, path, claim.head_sha, claim.installation_id
                )
            except Exception:  # noqa: BLE001 — context is best-effort
                logger.debug("repo context skipped for %s", path)
                continue
            if not isinstance(text, str) or not text:
                continue
            # Never exceed the total budget: store only the remaining chars,
            # so the summed context across files stays under the documented cap.
            kept = text[:budget]
            f["context"] = kept
            budget -= len(kept)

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
        base = self.review_body if event == "APPROVE" else self.comment_body
        segments: list[str] = []
        summary = result.get("summary")
        if isinstance(summary, str) and summary.strip():
            segments.append(summary.strip())
        # Walkthrough extras (#28): validated again at render time so
        # legacy/hand-edited stored results cannot inject free text.
        walk_parts = []
        effort = result.get("effort")
        if isinstance(effort, int) and not isinstance(effort, bool) and 1 <= effort <= 5:
            walk_parts.append(f"**Review effort:** {effort}/5")
        risk = result.get("merge_risk")
        if isinstance(risk, str) and risk.strip().lower() in ("low", "medium", "high"):
            walk_parts.append(f"**Merge risk:** {risk.strip().lower()}")
        if walk_parts:
            segments.append(" · ".join(walk_parts))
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
                lines.append(f"- `{path}:{line}` {title}")
                if isinstance(entry.get("head_sha"), str) and entry["head_sha"]:
                    head_sha = entry["head_sha"]
            if lines:
                heading = (
                    f"Addressed in {head_sha[:7]}:" if head_sha
                    else "Addressed in this update:"
                )
                segments.append(heading + "\n" + "\n".join(lines))
        segments.append(base)
        return "\n\n".join(segments)

    def _attestation(self, claim: JobClaim) -> dict:
        attempts = self.store.spend_attempts(claim.job_id)
        settled = [attempt for attempt in attempts if attempt["state"] == "settled"]
        spend = self.store.spend_state(claim.job_id)
        details_valid = bool(settled) and all(
            _valid_spend_attempt(item) for item in settled
        )
        valid = (
            details_valid
            and not spend["blocked"]
            and Decimal(spend["reserved_usd"]) == 0
        )
        details = settled[-1]["details"] if settled else {}
        return {
            "valid": valid,
            "model": details.get("model"),
            "provider": details.get("provider"),
            "quantization": details.get("quantization") or "unknown",
            "prompt_tokens": details.get("prompt_tokens"),
            "completion_tokens": details.get("completion_tokens"),
            "max_prompt_tokens": details.get("max_prompt_tokens"),
            "max_completion_tokens": details.get("max_completion_tokens"),
            "completion_limit_parameter": details.get("completion_limit_parameter"),
            "cost_usd": spend["charged_usd"],
            "budget_usd": spend["limit_usd"],
            "attempts": [
                {
                    "attempt_id": item["attempt_id"],
                    "reserved_usd": item["reserved_usd"],
                    "actual_usd": item["actual_usd"],
                    "generation_id": item["details"].get("generation_id"),
                    "model": item["details"].get("model"),
                    "provider": item["details"].get("provider"),
                    "quantization": item["details"].get("quantization") or "unknown",
                    "prompt_tokens": item["details"].get("prompt_tokens"),
                    "completion_tokens": item["details"].get("completion_tokens"),
                    "max_prompt_tokens": item["details"].get("max_prompt_tokens"),
                    "max_completion_tokens": item["details"].get(
                        "max_completion_tokens"
                    ),
                    "completion_limit_parameter": item["details"].get(
                        "completion_limit_parameter"
                    ),
                }
                for item in settled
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
        if result.get("attestation", {}).get("valid") is not True:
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
            remote_reviews = self.github.list_reviews(
                claim.repo, claim.number, claim.installation_id
            )
        except (
            Exception
        ) as exc:  # noqa: BLE001 — retry read-only reconciliation after lease expiry
            logger.warning("review post preflight deferred (%s)", type(exc).__name__)
            return {"job_id": claim.job_id, "status": "retry_later"}
        if pull["head"]["sha"] != result["head_sha"]:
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
            and marker in review["body"]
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
        if not self.store.begin_review_post(claim.job_id, marker):
            return {"job_id": claim.job_id, "status": "post_claim_unavailable"}
        body = self._review_body(result, event) + marker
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
        except (
            Exception
        ) as exc:  # noqa: BLE001 — marker lookup is the only safe recovery
            logger.warning(
                "GitHub review POST outcome uncertain (%s)", type(exc).__name__
            )
            return {"job_id": claim.job_id, "status": "post_uncertain"}
        self.store.mark_review_posted(claim.job_id, marker, review_id)
        if not self._finish(claim, now=now, state="complete"):
            return {"job_id": claim.job_id, "status": "lease_lost"}
        return {"job_id": claim.job_id, "status": "posted", "review_id": review_id}


def run_worker_loop(
    worker, *, once: bool = False, poll_seconds: float = 5.0
) -> dict | None:
    """Run a queue worker continuously, or process exactly one item."""
    if not isinstance(once, bool):
        raise ValueError("once must be a boolean")
    if (
        isinstance(poll_seconds, bool)
        or not isinstance(poll_seconds, (int, float))
        or not math.isfinite(poll_seconds)
        or poll_seconds <= 0
    ):
        raise ValueError("poll_seconds must be finite and positive")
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
            time.sleep(poll_seconds)


def main() -> int:
    """Run the dry-run worker; live posting is not exposed by this CLI."""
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
    args = parser.parse_args()
    if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("--poll-seconds must be finite and positive")
    load_dotenv()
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
        max_tokens = int(max_tokens)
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
    dry_run = os.environ.get("REVIEW_DRY_RUN", "false").lower() == "true"
    review_body = os.environ.get("REVIEW_REVIEW_BODY", "Pascal approves this change 🐶\n\n")
    comment_body = os.environ.get("REVIEW_COMMENT_BODY", "Pascal at your service 🐶\n\n")
    worker = DeliveryWorker(
        store,
        app,
        settings,
        budget_usd=budget,
        max_completion_tokens=max_tokens,
        dry_run=dry_run,
        review_body=review_body,
        comment_body=comment_body,
    )
    try:
        run_worker_loop(worker, once=args.once, poll_seconds=args.poll_seconds)
    except KeyboardInterrupt:
        logger.info("delivery worker stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
