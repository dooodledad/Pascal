"""Per-review budget context passed to the outbound model client."""

from __future__ import annotations

import math

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Protocol


class SpendLedger(Protocol):
    """Durable methods needed by the model client at its RPC boundary."""

    def reserve_attempt(
        self,
        job_id: str,
        attempt_id: str,
        amount_usd,
        *,
        request_fingerprint: str | None = None,
        lease_token: str | None = None,
    ) -> bool: ...

    def request_response(self, job_id: str, request_fingerprint: str) -> str | None: ...

    def settle_attempt(
        self,
        job_id: str,
        attempt_id: str,
        actual_usd,
        *,
        details: dict,
        lease_token: str | None = None,
    ) -> bool: ...

    def record_attempt_response(
        self,
        job_id: str,
        attempt_id: str,
        details: dict,
        *,
        lease_token: str | None = None,
    ) -> bool: ...

    def release_attempt(
        self,
        job_id: str,
        attempt_id: str,
        *,
        proof: str,
    ) -> bool: ...

    def spend_attempts(self, job_id: str) -> list[dict]: ...


class SpendAttemptUnsettled(RuntimeError):
    """A request may have been sent, so no retry/fallback is safe yet.

    For provably-not-sent errors (gateway rejections like 429/402),
    `not_sent_proof` carries the transport-level evidence.
    """

    def __init__(
        self,
        message: str,
        *,
        recoverable: bool = True,
        status_code: int | None = None,
        not_sent_proof: str | None = None,
        retry_after_s: float | None = None,
        free_resend: bool = False,
    ):
        super().__init__(message)
        self.recoverable = recoverable
        # An unusable answer from a $0-bound send: it was settled and
        # discarded, and sending the same request again costs nothing.
        self.free_resend = free_resend
        self.status_code = status_code
        self.not_sent_proof = not_sent_proof
        # #718: provider Retry-After hint (seconds), surfaced so the
        # budgeted retry loop can wait out an explicit rate-limit
        # window instead of firing its blind exponential backoff.
        if (
            isinstance(retry_after_s, bool)
            or not isinstance(retry_after_s, (int, float))
            or not math.isfinite(retry_after_s)
            or retry_after_s < 0
        ):
            retry_after_s = None
        self.retry_after_s = float(retry_after_s) if retry_after_s is not None else None


class RpcBudgetExceeded(RuntimeError):
    """The conservative reservation for one physical RPC exceeds its cap."""


class SpendBreachError(RuntimeError):
    """Settlement committed a breach: the actual charge exceeded the
    reservation and the attempt is durably recorded as breached
    (#655). Unlike SpendAttemptUnsettled this is terminal — the
    money is accounted for, the reservation is NOT retained, and
    retrying would re-bill. Defined here, at the client/ledger
    boundary both sides already import, so the store can signal a
    post-commit breach without the client importing store types."""


def _require_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class ReviewBudget:
    ledger: SpendLedger
    job_id: str
    max_completion_tokens: int
    max_rpc_cost_usd: Decimal | None = None
    pass_mode: str = "single"
    lease_token: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id:
            raise ValueError("job_id is required for a review budget")
        if self.lease_token is not None and (
            not isinstance(self.lease_token, str) or not self.lease_token
        ):
            raise ValueError("lease_token must be a non-empty string")
        if (
            isinstance(self.max_completion_tokens, bool)
            or not isinstance(self.max_completion_tokens, int)
            or self.max_completion_tokens <= 0
        ):
            raise ValueError("max_completion_tokens must be a positive integer")
        if self.max_rpc_cost_usd is not None:
            if isinstance(self.max_rpc_cost_usd, bool):
                raise ValueError("max_rpc_cost_usd must be a finite positive amount")
            try:
                cap = Decimal(str(self.max_rpc_cost_usd))
            except (InvalidOperation, TypeError, ValueError) as exc:
                raise ValueError(
                    "max_rpc_cost_usd must be a finite positive amount"
                ) from exc
            if not cap.is_finite() or cap <= 0:
                raise ValueError("max_rpc_cost_usd must be a finite positive amount")
            object.__setattr__(self, "max_rpc_cost_usd", cap)

    def reserve(
        self,
        attempt_id: str,
        maximum_charge: Decimal,
        *,
        request_fingerprint: str | None = None,
    ) -> bool:
        try:
            amount = Decimal(str(maximum_charge))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError(
                "maximum_charge must be a finite non-negative amount"
            ) from exc
        if not amount.is_finite() or amount < 0:
            raise ValueError("maximum_charge must be a finite non-negative amount")
        if self.max_rpc_cost_usd is not None and amount > self.max_rpc_cost_usd:
            raise RpcBudgetExceeded(
                f"request bound ${amount} exceeds per-RPC cap ${self.max_rpc_cost_usd}"
            )
        lease = (
            {"lease_token": self.lease_token} if self.lease_token is not None else {}
        )
        try:
            return self.ledger.reserve_attempt(
                self.job_id,
                attempt_id,
                amount,
                request_fingerprint=request_fingerprint,
                **lease,
            )
        except Exception as exc:
            # #1372: the store's UnresolvedSpendAttempt ("settle before
            # retry or fallback") must not escape untranslated into chat's
            # per-route fallback (which would try the next route) or the
            # worker's generic retry path. Match by name to keep the
            # engine layer free of store imports (same pattern as settle).
            if type(exc).__name__ == "UnresolvedSpendAttempt":
                raise SpendAttemptUnsettled(str(exc), recoverable=False) from exc
            raise

    def request_response(self, request_fingerprint: str) -> str | None:
        try:
            return self.ledger.request_response(self.job_id, request_fingerprint)
        except Exception as exc:
            # #1372: same translation as reserve — a still-unresolved
            # attempt is a typed terminal refusal, not a fallback trigger.
            if type(exc).__name__ == "UnresolvedSpendAttempt":
                raise SpendAttemptUnsettled(str(exc), recoverable=False) from exc
            raise

    def settle(self, attempt_id: str, actual_charge: Decimal, *, details: dict) -> bool:
        """Settle one attempt. A post-commit breach surfaces as
        SpendBreachError (#655): the ledger commits the `breach`
        state before raising its BudgetExceeded, so the exception
        means terminal-and-accounted-for, never retained/retryable.
        The store's exception type is matched by name to keep the
        engine layer free of store imports; only the post-commit
        overrun message is translated."""
        # #1282: validate the charge at the engine boundary just like
        # reserve(): NaN/Infinity/negative/non-numeric/bool values must
        # never reach the ledger (a NaN comparison settles as clean).
        try:
            amount = Decimal(str(actual_charge))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError(
                "actual_charge must be a finite non-negative amount"
            ) from exc
        if not amount.is_finite() or amount < 0:
            raise ValueError("actual_charge must be a finite non-negative amount")
        lease = (
            {"lease_token": self.lease_token} if self.lease_token is not None else {}
        )
        try:
            return self.ledger.settle_attempt(
                self.job_id, attempt_id, actual_charge, details=details, **lease
            )
        except Exception as exc:
            if type(
                exc
            ).__name__ == "BudgetExceeded" and "exceeded the reserved maximum" in str(
                exc
            ):
                raise SpendBreachError(str(exc)) from exc
            raise

    def record_response(self, attempt_id: str, details: dict) -> bool:
        lease = (
            {"lease_token": self.lease_token} if self.lease_token is not None else {}
        )
        return self.ledger.record_attempt_response(
            self.job_id, attempt_id, details, **lease
        )

    def release(self, attempt_id: str, *, proof: str) -> bool:
        """Release a reservation the transport proved was never sent."""
        return self.ledger.release_attempt(self.job_id, attempt_id, proof=proof)

    _SPEND_ATTEMPT_STATES = frozenset({"reserved", "settled", "breach", "not_sent"})

    def cached_response(self) -> str | None:
        """Recover a durably settled answer or fail closed on an open attempt."""
        attempts = self.ledger.spend_attempts(self.job_id)
        invalid_settled: SpendAttemptUnsettled | None = None
        for attempt in reversed(attempts):
            # Shape-check the row (#1283): a non-dict row, a missing or
            # non-str state, an unrecognised state, or a row without a
            # details key is unintelligible ledger evidence — fail closed
            # rather than raising KeyError/TypeError or, worse, treating
            # an unknown state as "nothing to recover" (re-billing).
            if not isinstance(attempt, dict):
                raise SpendAttemptUnsettled(
                    "malformed spend attempt row", recoverable=False
                )
            state = attempt.get("state")
            if (
                not isinstance(state, str)
                or state not in self._SPEND_ATTEMPT_STATES
                or "details" not in attempt
            ):
                raise SpendAttemptUnsettled(
                    "malformed or unrecognised spend attempt row",
                    recoverable=False,
                )
            # Shape-check persisted details (#864): the store
            # sanitizes non-dict rows to {} on read (#1042), but a
            # ledger that does not sanitize must not crash this
            # recovery path on .get. Non-dict details carry no
            # recoverable generation id or verified attestation,
            # so both branches below fail closed on {}.
            details = attempt["details"] if isinstance(attempt["details"], dict) else {}
            if state == "not_sent":
                # Provably unbilled (transport proved nothing sent):
                # deliberately continue to any older attempt, as before.
                continue
            if state == "reserved":
                raise SpendAttemptUnsettled(
                    "a prior model call may be billed; reconcile before retrying",
                    recoverable=bool(
                        details.get("generation_id")
                        and isinstance(details.get("response_content"), str)
                    ),
                )
            if state == "breach":
                raise SpendAttemptUnsettled(
                    "review exceeded its reserved maximum", recoverable=False
                )
            if state == "settled":
                # #1838: an aged orphaned reservation settled at its
                # bound by job resurrection is accounted money, never
                # a reusable answer — and must not poison recovery
                # for the resurrected incarnation forever. Only the
                # resurrection settlement writes this marker.
                if details.get("resurrection_superseded") is True:
                    continue
                content = details.get("response_content")
                if details.get("attestation_valid") is True and isinstance(
                    content, str
                ):
                    return content
                # #687: an invalid settlement may belong to a different
                # request in a shared job budget (verify pass, another
                # batch/expert). Remember the refusal but keep scanning;
                # an older valid attested answer is still reusable.
                if invalid_settled is None:
                    invalid_settled = SpendAttemptUnsettled(
                        "settled attempt lacks verified serving attestation",
                        recoverable=False,
                    )
                continue
        if invalid_settled is not None:
            raise invalid_settled
        return None

    def for_batch(self, num_batches: int) -> "ReviewBudget":
        """Create a budget for one batch of a multi-batch review.

        The total budget is divided equally among batches.
        """
        _require_positive_int(num_batches, "num_batches")
        batch_rpc_cost = None
        if self.max_rpc_cost_usd is not None:
            batch_rpc_cost = self.max_rpc_cost_usd / Decimal(str(num_batches))
        return ReviewBudget(
            ledger=self.ledger,
            job_id=self.job_id,
            max_completion_tokens=self.max_completion_tokens,
            max_rpc_cost_usd=batch_rpc_cost,
            pass_mode=self.pass_mode,
            lease_token=self.lease_token,
        )
