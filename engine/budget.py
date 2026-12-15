"""Per-review budget context passed to the outbound model client."""

from __future__ import annotations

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
    ) -> bool: ...

    def request_response(self, job_id: str, request_fingerprint: str) -> str | None: ...

    def settle_attempt(
        self,
        job_id: str,
        attempt_id: str,
        actual_usd,
        *,
        details: dict,
    ) -> bool: ...

    def record_attempt_response(
        self,
        job_id: str,
        attempt_id: str,
        details: dict,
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
    `not_sent_proof` carries the transport-level evidence and `attempt_id`
    identifies the reservation to release.
    """

    def __init__(
        self,
        message: str,
        *,
        recoverable: bool = True,
        status_code: int | None = None,
        attempt_id: str | None = None,
        not_sent_proof: str | None = None,
    ):
        super().__init__(message)
        self.recoverable = recoverable
        self.status_code = status_code
        self.attempt_id = attempt_id
        self.not_sent_proof = not_sent_proof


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

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id:
            raise ValueError("job_id is required for a review budget")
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
        return self.ledger.reserve_attempt(
            self.job_id,
            attempt_id,
            amount,
            request_fingerprint=request_fingerprint,
        )

    def request_response(self, request_fingerprint: str) -> str | None:
        return self.ledger.request_response(self.job_id, request_fingerprint)

    def settle(self, attempt_id: str, actual_charge: Decimal, *, details: dict) -> bool:
        """Settle one attempt. A post-commit breach surfaces as
        SpendBreachError (#655): the ledger commits the `breach`
        state before raising its BudgetExceeded, so the exception
        means terminal-and-accounted-for, never retained/retryable.
        The store's exception type is matched by name to keep the
        engine layer free of store imports; only the post-commit
        overrun message is translated."""
        try:
            return self.ledger.settle_attempt(
                self.job_id, attempt_id, actual_charge, details=details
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
        return self.ledger.record_attempt_response(self.job_id, attempt_id, details)

    def release(self, attempt_id: str, *, proof: str) -> bool:
        """Release a reservation the transport proved was never sent."""
        return self.ledger.release_attempt(self.job_id, attempt_id, proof=proof)

    def cached_response(self) -> str | None:
        """Recover a durably settled answer or fail closed on an open attempt."""
        attempts = self.ledger.spend_attempts(self.job_id)
        for attempt in reversed(attempts):
            # Shape-check persisted details (#864): the store
            # sanitizes non-dict rows to {} on read (#1042), but a
            # ledger that does not sanitize must not crash this
            # recovery path on .get. Non-dict details carry no
            # recoverable generation id or verified attestation,
            # so both branches below fail closed on {}.
            details = attempt["details"] if isinstance(attempt["details"], dict) else {}
            if attempt["state"] == "reserved":
                raise SpendAttemptUnsettled(
                    "a prior model call may be billed; reconcile before retrying",
                    recoverable=bool(
                        details.get("generation_id")
                        and isinstance(details.get("response_content"), str)
                    ),
                )
            if attempt["state"] == "breach":
                raise SpendAttemptUnsettled(
                    "review exceeded its reserved maximum", recoverable=False
                )
            if attempt["state"] == "settled":
                content = details.get("response_content")
                if details.get("attestation_valid") is True and isinstance(
                    content, str
                ):
                    return content
                raise SpendAttemptUnsettled(
                    "settled attempt lacks verified serving attestation",
                    recoverable=False,
                )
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
        )

    def for_ensemble(self, num_models: int) -> "ReviewBudget":
        """Create a budget for one model of an ensemble review.

        Same division rule as ``for_batch``: the per-RPC cost cap is split
        equally among the models.  The completion-token cap is *not* split,
        because each model independently needs the full token budget.
        """
        _require_positive_int(num_models, "num_models")
        model_rpc_cost = None
        if self.max_rpc_cost_usd is not None:
            model_rpc_cost = self.max_rpc_cost_usd / Decimal(str(num_models))
        return ReviewBudget(
            ledger=self.ledger,
            job_id=self.job_id,
            max_completion_tokens=self.max_completion_tokens,
            max_rpc_cost_usd=model_rpc_cost,
            pass_mode=self.pass_mode,
        )
