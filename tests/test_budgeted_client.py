import json
import sqlite3
import threading
import traceback
import types
from dataclasses import replace
from decimal import Decimal
from typing import Any, cast

import pytest
import httpx2
import openai

from delivery.store import DeliveryStore, SpendSettlementConflict
from engine import client as client_mod
from engine.budget import ReviewBudget, RpcBudgetExceeded, SpendAttemptUnsettled, SpendBreachError
from engine.config import Route, Settings
from engine.providers import ProviderCostBounds, UnpriceableRoute


def _bound(
    prompt: str = "0.000001",
    completion: str = "0.000002",
    max_prompt_tokens: int = 1000,
    **kwargs,
) -> ProviderCostBounds:
    """A priced bound with a complete attestation identity.

    The identity fields are required on every bound, so a test stub can
    never build a structurally incomplete attestation.
    """
    kwargs.setdefault("price_policy_id", "test:price-policy")
    kwargs.setdefault("quantization", "not-reported")
    return ProviderCostBounds(
        Decimal(prompt), Decimal(completion), max_prompt_tokens, **kwargs
    )


def _unavailable_generation_record(*args, **kwargs):
    """Stand in for a generation record that is not yet visible."""
    raise RuntimeError("generation record is not visible yet")


def _openrouter_inline_response(
    *,
    cost: object = 0.0003,
    provider: object = "ProviderX",
    served_models=("model-x-20260826",),
    prompt_tokens: object = 10,
    completion_tokens: object = 20,
):
    """A completion response shaped like OpenRouter's, with inline facts."""
    usage = types.SimpleNamespace(
        cost=cost,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    metadata = None
    if served_models is not None:
        metadata = {
            "endpoints": {
                "available": [
                    {"model": name, "selected": True} for name in served_models
                ]
            }
        }
    return types.SimpleNamespace(
        id="gen-test",
        model="model-x",
        provider=provider,
        openrouter_metadata=metadata,
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))],
        usage=usage,
    )


def _openrouter_harness(monkeypatch, tmp_path, *, generation_stats, response=None):
    """Wire a budgeted chat against a fake OpenRouter transport."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-inline",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
        allowed_providers=("ProviderX",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
        reasoning="medium",
        timeout_s=30,
    )
    quote = _bound(served_model_names=("model-x-20260826",))
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )
    monkeypatch.setattr(
        client_mod.providers, "get_generation_stats", generation_stats
    )
    sent = {}

    class FakeCompletion:
        def create(self, **kwargs):
            sent["request"] = kwargs
            sent["calls"] = sent.get("calls", 0) + 1
            if response is None:
                return _openrouter_inline_response()
            if isinstance(response, Exception):
                raise response
            return response

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    fake_openai = types.ModuleType("openai")
    setattr(fake_openai, "OpenAI", FakeOpenAI)
    setattr(fake_openai, "DefaultHttpxClient", lambda **kwargs: object())
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)
    return store, job, budget, settings, sent


@pytest.mark.parametrize("bad", [0, -1, 2.0, True, "3"])
def test_for_batch_and_ensemble_reject_non_positive_divisors(bad):
    """Regression #61: clear ValueError naming the parameter, not DivisionByZero."""
    budget = ReviewBudget(
        ledger=object(), job_id="job-1", max_completion_tokens=100,
        max_rpc_cost_usd=Decimal("1.00"),
    )
    with pytest.raises(ValueError, match="num_batches must be a positive integer"):
        budget.for_batch(bad)
    with pytest.raises(ValueError, match="num_models must be a positive integer"):
        budget.for_ensemble(bad)


def test_for_batch_and_ensemble_split_rpc_cap():
    budget = ReviewBudget(
        ledger=object(), job_id="job-1", max_completion_tokens=100,
        max_rpc_cost_usd=Decimal("1.00"),
    )
    assert budget.for_batch(4).max_rpc_cost_usd == Decimal("0.25")
    assert budget.for_ensemble(2).max_rpc_cost_usd == Decimal("0.50")
    # Validation applies even without an RPC cap to divide.
    uncapped = ReviewBudget(ledger=object(), job_id="job-1", max_completion_tokens=100)
    with pytest.raises(ValueError, match="num_batches"):
        uncapped.for_batch(0)


def test_budgeted_chat_settles_from_the_response_when_the_record_is_not_visible(
    tmp_path, monkeypatch
):
    """OpenRouter's generation record is eventually consistent on a scale no
    bounded wait covers. The completion response carries the billed cost and
    the serving identity, so the spend settles at the billed amount instead
    of stranding the reservation and refusing the review."""
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=_unavailable_generation_record,
    )

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "[]"
    )
    assert sent["calls"] == 1
    state = store.spend_state(job.job_id)
    assert state["reserved_usd"] == "0"
    assert Decimal(state["charged_usd"]) == Decimal("0.0003")
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    details = attempt["details"]
    assert details["attestation_valid"] is True
    assert details["cost_basis"] == "openrouter:response-usage-cost"
    assert details["actual_cost_usd"] == "0.0003"
    assert details["model"] == "model-x-20260826"
    assert details["provider"] == "ProviderX"
    assert details["prompt_tokens"] == 10
    assert details["completion_tokens"] == 20


def test_budgeted_chat_prefers_the_generation_record_when_it_is_visible(
    tmp_path, monkeypatch
):
    """The record is the independent source; when it is visible and agrees
    with the response, the attestation must come from it, and the inline
    facts must not change the settled amount."""
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=lambda *a, **kw: {
            "id": "gen-test",
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": Decimal("0.000331765"),
            "tokens_prompt": 11,
            "tokens_completion": 21,
        },
        response=_openrouter_inline_response(cost="0.00033176545"),
    )

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "[]"
    )
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    details = attempt["details"]
    assert details["cost_basis"] == "openrouter:generation-record-actual-cost"
    assert details["actual_cost_usd"] == "0.000331765"
    assert details["attestation_valid"] is True


def test_budgeted_chat_refuses_when_neither_source_reports_a_cost(
    tmp_path, monkeypatch
):
    """No cost from the record and none from the response: the spend cannot
    be settled from reported facts, so it settles at the reservation bound
    and the review is refused."""
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=_unavailable_generation_record,
        response=_openrouter_inline_response(cost=None),
    )

    with pytest.raises(SpendAttemptUnsettled, match="no reportable cost"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    assert sent["calls"] == 1
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert attempt["details"]["attestation_valid"] is False
    assert (
        attempt["details"]["cost_basis"] == client_mod.RESERVATION_MAXIMUM_COST_BASIS
    )
    assert Decimal(attempt["actual_usd"]) > 0
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_budgeted_chat_refuses_an_inline_served_model_outside_the_priced_route(
    tmp_path, monkeypatch
):
    """The inline facts must not widen the accepted served models: a model
    the priced catalog never named cannot be attested."""
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=_unavailable_generation_record,
        response=_openrouter_inline_response(
            served_models=("model-other-20260101",),
        ),
    )

    with pytest.raises(SpendAttemptUnsettled, match="differs from the priced request"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert attempt["details"]["attestation_valid"] is False


def test_recovery_refuses_a_record_that_disagrees_with_the_journalled_response(
    tmp_path, monkeypatch
):
    """The recovery path applies the same rule as the live path: a record
    that contradicts the journalled response is a refusal, and the spend
    settles at the larger figure so a spend cap is never under-reported."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-recovery-disagree",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=3,
        head_sha="d" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
        allowed_providers=("ProviderX",),
    )
    quote = _bound(served_model_names=("model-x-20260826",))
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda *a, **kw: {
            "id": "gen-test",
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": Decimal("0.0009"),
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
    )
    attempt_id = "attempt-recovery-disagree"
    assert budget.reserve(attempt_id, Decimal("0.0012")) is True
    messages = [{"role": "user", "content": "hi"}]
    temperature = client_mod.providers.chat_temperature_for_request(
        "openrouter", route.base_url, "model-x", "medium"
    )
    budget.record_response(
        attempt_id,
        {
            "generation_id": "gen-test",
            "requested_model": "model-x",
            "requested_provider": "ProviderX",
            "response_content": "[]",
            "route_index": 0,
            "base_url": route.base_url,
            "request_fingerprint": client_mod._budget_request_fingerprint(
                "model-x",
                "v5",
                "medium",
                messages,
                "ProviderX",
                budget.max_completion_tokens,
                "max_completion_tokens",
                temperature,
            ),
            "temperature": temperature,
            "max_prompt_tokens": 1000,
            "max_completion_tokens": 100,
            "completion_limit_parameter": "max_completion_tokens",
            "quantization": "not-reported",
            "price_policy_id": "test:price-policy",
            "served_model_names": ["model-x", "model-x-20260826"],
            "inline_spend_facts": {
                "total_cost": "0.0003",
                "provider_name": "ProviderX",
                "served_models": ["model-x-20260826"],
                "inline_prompt_tokens": 10,
                "inline_completion_tokens": 20,
            },
        },
    )

    with pytest.raises(SpendAttemptUnsettled, match="different costs"):
        client_mod._recover_budgeted_response(
            budget, (route,), messages, "v5", "medium"
        )

    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    details = attempt["details"]
    assert details["cost_basis"] == "openrouter:cost-sources-disagree"
    assert details["attestation_valid"] is False
    # The larger of the two figures is charged: never under-report.
    assert Decimal(details["actual_cost_usd"]) == Decimal("0.0009")
    assert Decimal(attempt["actual_usd"]) == Decimal("0.0009")


def test_recovery_settles_from_the_journalled_inline_facts_without_the_record(
    tmp_path, monkeypatch
):
    """Crash recovery must settle offline: the inline facts are journalled
    with the response, so a record that never becomes visible cannot strand
    the reservation."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-recovery",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=2,
        head_sha="d" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
        allowed_providers=("ProviderX",),
    )
    quote = _bound(served_model_names=("model-x-20260826",))
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        _unavailable_generation_record,
    )
    # A crash between the response and the settlement: the response
    # identity (with its inline facts) is journalled, the attempt stays
    # reserved.
    attempt_id = "attempt-inline-recovery"
    assert budget.reserve(attempt_id, Decimal("0.0012")) is True
    messages = [{"role": "user", "content": "hi"}]
    temperature = client_mod.providers.chat_temperature_for_request(
        "openrouter", route.base_url, "model-x", "medium"
    )
    budget.record_response(
        attempt_id,
        {
            "generation_id": "gen-test",
            "requested_model": "model-x",
            "requested_provider": "ProviderX",
            "response_content": "[]",
            "route_index": 0,
            "base_url": route.base_url,
            "request_fingerprint": client_mod._budget_request_fingerprint(
                "model-x",
                "v5",
                "medium",
                messages,
                "ProviderX",
                budget.max_completion_tokens,
                "max_completion_tokens",
                temperature,
            ),
            "temperature": temperature,
            "max_prompt_tokens": 1000,
            "max_completion_tokens": 100,
            "completion_limit_parameter": "max_completion_tokens",
            "quantization": "not-reported",
            "price_policy_id": "test:price-policy",
            "served_model_names": ["model-x", "model-x-20260826"],
            "inline_spend_facts": {
                "total_cost": "0.0003",
                "provider_name": "ProviderX",
                "served_models": ["model-x-20260826"],
                "inline_prompt_tokens": 10,
                "inline_completion_tokens": 20,
            },
        },
    )

    recovered = client_mod._recover_budgeted_response(
        budget, (route,), messages, "v5", "medium"
    )

    assert recovered == "[]"
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert Decimal(attempt["actual_usd"]) == Decimal("0.0003")
    assert attempt["details"]["cost_basis"] == "openrouter:response-usage-cost"
    assert attempt["details"]["attestation_valid"] is True


def test_generation_record_cost_is_the_response_cost_truncated():
    """OpenRouter's generation record reports ``total_cost`` at nine
    decimals — the billed amount truncated. The response reports the
    same amount at full precision. The cross-check must accept that
    relationship and refuse anything else."""
    assert client_mod._costs_agree(
        Decimal("0.00033176545"), Decimal("0.000331765")
    )
    assert client_mod._costs_agree(
        Decimal("0.001050517"), Decimal("0.001050517")
    )
    assert client_mod._costs_agree(Decimal("0"), Decimal("0"))
    # A record that reports more than the response did is a disagreement.
    assert not client_mod._costs_agree(
        Decimal("0.00033176545"), Decimal("0.000331766")
    )
    # A record that reports a different number is a disagreement.
    assert not client_mod._costs_agree(
        Decimal("0.00033176545"), Decimal("0.000400000")
    )
    # A record at a different resolution is a disagreement, not a rounding.
    assert not client_mod._costs_agree(
        Decimal("0.00033176545"), Decimal("0.000331765450")
    )


def test_a_record_cost_that_is_not_a_decimal_is_still_settled():
    """The provider layer reports a Decimal, but the cost must be settled
    as one whatever the record carries — a numeric amount is coerced, not
    dropped in favour of the response's own figure."""
    coerced = client_mod._openrouter_spend_attestation(
        inline_facts={"total_cost": Decimal("0.0003")},
        stats={
            "id": "gen-test",
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": 0.0003,
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
        generation_id="gen-test",
        content="[]",
        model="model-x",
        slug="ProviderX",
        max_prompt_tokens=1000,
        max_completion_tokens=100,
        served_model_names=("model-x-20260826",),
        quantization="not-reported",
        price_policy_id="test:price-policy",
    )
    assert coerced[0] == Decimal("0.0003")
    assert coerced[1]["attestation_valid"] is True
    assert coerced[1]["actual_cost_usd"] == "0.0003"

    # A cost that is not a number at all is not a cost: the response's own
    # figure is used, and the record's unusable amount never reaches the
    # ledger.
    unusable = client_mod._openrouter_spend_attestation(
        inline_facts={"total_cost": Decimal("0.0003")},
        stats={
            "id": "gen-test",
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": "not-a-number",
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
        generation_id="gen-test",
        content="[]",
        model="model-x",
        slug="ProviderX",
        max_prompt_tokens=1000,
        max_completion_tokens=100,
        served_model_names=("model-x-20260826",),
        quantization="not-reported",
        price_policy_id="test:price-policy",
    )
    assert unusable[0] == Decimal("0.0003")
    assert unusable[1]["cost_basis"] == "openrouter:response-usage-cost"


def test_a_disagreement_settles_at_the_larger_of_the_two_amounts():
    """Two sources that contradict each other cannot attest a review, but
    the money must still be accounted for — and never under-reported,
    because a spend cap is a ceiling the ledger enforces."""
    agreed = client_mod._openrouter_spend_attestation(
        inline_facts={"total_cost": Decimal("0.00033176545")},
        stats={
            "id": "gen-test",
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": Decimal("0.000331765"),
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
        generation_id="gen-test",
        content="[]",
        model="model-x",
        slug="ProviderX",
        max_prompt_tokens=1000,
        max_completion_tokens=100,
        served_model_names=("model-x-20260826",),
        quantization="not-reported",
        price_policy_id="test:price-policy",
    )
    assert agreed[0] == Decimal("0.000331765")
    assert agreed[1]["attestation_valid"] is True

    # The record reports more than the response did: the larger figure is
    # charged, and the attestation is refused.
    higher = client_mod._openrouter_spend_attestation(
        inline_facts={"total_cost": Decimal("0.00033176545")},
        stats={
            "id": "gen-test",
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": Decimal("0.000400000"),
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
        generation_id="gen-test",
        content="[]",
        model="model-x",
        slug="ProviderX",
        max_prompt_tokens=1000,
        max_completion_tokens=100,
        served_model_names=("model-x-20260826",),
        quantization="not-reported",
        price_policy_id="test:price-policy",
    )
    assert higher[0] == Decimal("0.000400000")
    assert higher[1]["attestation_valid"] is False
    assert higher[1]["cost_basis"] == "openrouter:cost-sources-disagree"

    # The response reports more than the record did: the larger figure is
    # still the one charged.
    lower = client_mod._openrouter_spend_attestation(
        inline_facts={"total_cost": Decimal("0.000500000")},
        stats={
            "id": "gen-test",
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": Decimal("0.000331765"),
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
        generation_id="gen-test",
        content="[]",
        model="model-x",
        slug="ProviderX",
        max_prompt_tokens=1000,
        max_completion_tokens=100,
        served_model_names=("model-x-20260826",),
        quantization="not-reported",
        price_policy_id="test:price-policy",
    )
    assert lower[0] == Decimal("0.000500000")
    assert lower[1]["attestation_valid"] is False
    assert lower[1]["cost_basis"] == "openrouter:cost-sources-disagree"


def test_budgeted_chat_refuses_a_record_that_disagrees_with_the_response(
    tmp_path, monkeypatch
):
    """The record is a cross-check. When it reports a different amount than
    the response, the two contradict each other about a billed amount: the
    attestation is invalid, and the spend settles at the larger figure so a
    spend cap is never under-reported."""
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=lambda *a, **kw: {
            "id": "gen-test",
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": Decimal("0.0009"),
            "tokens_prompt": 11,
            "tokens_completion": 21,
        },
    )

    with pytest.raises(SpendAttemptUnsettled, match="different costs"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    details = attempt["details"]
    assert details["cost_basis"] == "openrouter:cost-sources-disagree"
    assert details["attestation_valid"] is False
    # The larger of the two figures is charged: never under-report.
    assert Decimal(details["actual_cost_usd"]) == Decimal("0.0009")
    assert Decimal(attempt["actual_usd"]) == Decimal("0.0009")


def test_budgeted_chat_accepts_a_record_that_agrees_at_nine_decimals(
    tmp_path, monkeypatch
):
    """The record reports the billed amount truncated; that is agreement,
    not disagreement."""
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=lambda *a, **kw: {
            "id": "gen-test",
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": Decimal("0.000346978"),
            "tokens_prompt": 11,
            "tokens_completion": 21,
        },
        response=_openrouter_inline_response(cost="0.00034697865"),
    )

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "[]"
    )
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["details"]["cost_basis"] == "openrouter:generation-record-actual-cost"
    assert attempt["details"]["actual_cost_usd"] == "0.000346978"
    assert attempt["details"]["attestation_valid"] is True


def test_delivery_store_adds_benchmark_experiment_scope_without_losing_budget(tmp_path):
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    job = store.enqueue_review(
        delivery_id="legacy-budget-scope",
        payload_sha256="d" * 64,
        repo="owner/repo",
        number=7,
        head_sha="e" * 40,
        installation_id=1,
        prompt_version="legacy",
    )
    store.set_review_budget(job.job_id, "0.50")

    with sqlite3.connect(path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(review_budgets)")}
        if "benchmark_experiment_id" in columns:
            conn.execute(
                "ALTER TABLE review_budgets DROP COLUMN benchmark_experiment_id"
            )
        legacy_budget = conn.execute(
            "SELECT limit_usd FROM review_budgets WHERE job_id = ?", (job.job_id,)
        ).fetchone()

    migrated = DeliveryStore(path)
    with sqlite3.connect(path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(review_budgets)")}
        row = (
            conn.execute(
                "SELECT limit_usd, benchmark_experiment_id FROM review_budgets "
                "WHERE job_id = ?",
                (job.job_id,),
            ).fetchone()
            if "benchmark_experiment_id" in columns
            else None
        )

    assert "benchmark_experiment_id" in columns
    assert legacy_budget == ("0.50",)
    assert row == ("0.50", None)
    assert migrated.spend_state(job.job_id)["limit_usd"] == "0.50"


def test_existing_unscoped_review_cannot_join_experiment_after_spend(tmp_path):
    path = tmp_path / "delivery.sqlite3"
    store = DeliveryStore(path)
    store.register_spend_cap("campaign", "1.00")
    job = store.enqueue_review(
        delivery_id="spent-before-scope",
        payload_sha256="f" * 64,
        repo="owner/repo",
        number=8,
        head_sha="f" * 40,
        installation_id=1,
        prompt_version="legacy-run",
    )
    store.set_review_budget(job.job_id, "0.50", spend_cap_id="campaign")
    store.reserve_attempt(job.job_id, "legacy-attempt", "0.10")
    with sqlite3.connect(path) as conn:
        # Table is auto-created by current schema (#51); drop it to
        # recreate the legacy "experiment registered later" fixture.
        conn.execute("DROP TABLE IF EXISTS benchmark_spend_experiments")
        conn.execute(
            "CREATE TABLE benchmark_spend_experiments "
            "(experiment_id TEXT PRIMARY KEY, scope_sha256 TEXT NOT NULL, "
            "status TEXT NOT NULL DEFAULT 'open')"
        )
        conn.execute(
            "INSERT INTO benchmark_spend_experiments VALUES (?, ?, 'open')",
            ("new-experiment", "a" * 64),
        )

    with pytest.raises(SpendSettlementConflict, match="after review spend"):
        store.set_review_budget(
            job.job_id,
            "0.50",
            spend_cap_id="campaign",
            benchmark_experiment_id="new-experiment",
        )


def test_budget_request_fingerprint_includes_temperature_presence():
    args = (
        "gpt-6-luna",
        "openai-v1",
        "medium",
        [{"role": "user", "content": "hi"}],
        "openai",
        1024,
        "max_completion_tokens",
    )

    omitted = client_mod._budget_request_fingerprint(*args, temperature=None)
    explicit_zero = client_mod._budget_request_fingerprint(*args, temperature=0)

    assert omitted != explicit_zero


def test_review_budget_rejects_rpc_bound_above_per_rpc_ceiling(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="per-rpc-cap",
        payload_sha256="f" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="per-rpc-cap",
    )
    store.set_review_budget(job.job_id, "300.00")
    budget = ReviewBudget(
        ledger=store,
        job_id=job.job_id,
        max_completion_tokens=1024,
        max_rpc_cost_usd=Decimal("0.50"),
    )

    with pytest.raises(RpcBudgetExceeded, match="per-RPC cap"):
        budget.reserve("over-cap", Decimal("0.500001"))

    assert store.spend_attempts(job.job_id) == []


def test_budgeted_chat_reserves_before_send_and_settles_actual_cost(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
        allowed_providers=("ProviderX",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )
    quote = _bound(served_model_names=("model-x-20260826",))
    seen = {}

    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda *a, **kw: {
            "id": "gen-test",
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": 0.0003,
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
    )

    fake_openai = types.ModuleType("openai")

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            seen["http_client"] = kwargs

    class FakeCompletion:
        def create(self, **kwargs):
            seen["request"] = kwargs
            seen["pre_send_state"] = store.spend_state(job.job_id)
            seen["calls"] = seen.get("calls", 0) + 1
            return types.SimpleNamespace(
                id="gen-test",
                model="model-x",
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ],
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            seen["client"] = kwargs
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            seen["closed"] = True

    fake_openai.OpenAI = FakeOpenAI
    fake_openai.DefaultHttpxClient = FakeHTTPClient
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)

    result = client_mod.chat(
        [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
    )

    assert result == "[]"
    assert seen["pre_send_state"]["reserved_usd"] == "0.001200"
    assert seen["request"]["max_completion_tokens"] == 100
    assert seen["request"]["extra_body"]["provider"] == {
        "only": ["ProviderX"],
        "allow_fallbacks": False,
        "max_price": {"prompt": 1.0, "completion": 2.0},
    }
    assert seen["client"]["max_retries"] == 0
    assert seen["http_client"]["follow_redirects"] is False
    assert seen["closed"] is True
    assert store.spend_state(job.job_id) == {
        "limit_usd": "0.01",
        "charged_usd": "0.0003",
        "reserved_usd": "0",
        "blocked": False,
    }
    # The settled attempt must carry a COMPLETE attestation identity, or
    # the row is structurally incomplete and can never pass the
    # benchmark's serving validator. This is the end-to-end assertion the
    # call sites owe — not just the helper.
    settled = store.spend_attempts(job.job_id)[-1]
    assert settled["state"] == "settled"
    details = settled["details"]
    assert details["attestation_valid"] is True
    assert details["quantization"] == "not-reported"
    assert details["price_policy_id"] == "test:price-policy"
    assert details["cost_basis"] == "openrouter:generation-record-actual-cost"
    assert details["served_model_names"] == ["model-x", "model-x-20260826"]
    assert details["model"] == "model-x-20260826"
    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "[]"
    )
    assert seen["calls"] == 1
    changed_model_route = replace(route, models=("model-y",))
    with pytest.raises(SpendAttemptUnsettled, match="configured route"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            replace(settings, model="model-y", routes=(changed_model_route,)),
            "v5",
            budget=budget,
        )
    changed_provider_route = replace(route, allowed_providers=("ProviderY",))
    with pytest.raises(SpendAttemptUnsettled, match="configured route"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            replace(settings, routes=(changed_provider_route,)),
            "v5",
            budget=budget,
        )
    assert seen["calls"] == 1
    with pytest.raises(SpendAttemptUnsettled, match="different request"):
        client_mod.chat(
            [{"role": "user", "content": "different"}], settings, "v5", budget=budget
        )
    assert seen["calls"] == 1
    changed_limit = ReviewBudget(
        ledger=store, job_id=job.job_id, max_completion_tokens=200
    )
    with pytest.raises(SpendAttemptUnsettled, match="different request"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=changed_limit
        )
    assert seen["calls"] == 1


def test_budgeted_chat_refuses_routes_without_a_pricing_catalog(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="nvidia",
        base_url="https://nvidia.example/v1",
        api_key="key",
        models=("model-x",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )

    with pytest.raises(UnpriceableRoute):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_ambiguous_budgeted_model_error_keeps_reservation_and_stops(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )
    quote = _bound()
    calls = {"n": 0}
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )

    fake_openai = types.ModuleType("openai")
    fake_openai.DefaultHttpxClient = lambda **_kwargs: object()

    class FailingCompletion:
        def create(self, **_kwargs):
            calls["n"] += 1
            raise TimeoutError("ambiguous transport failure")

    class FakeOpenAI:
        def __init__(self, **_kwargs):
            self.chat = types.SimpleNamespace(completions=FailingCompletion())

        def close(self):
            pass

    fake_openai.OpenAI = FakeOpenAI
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)

    with pytest.raises(SpendAttemptUnsettled):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )

    assert calls["n"] == 1
    assert store.spend_state(job.job_id)["reserved_usd"] == "0.001200"


def test_restart_settles_persisted_response_without_resending(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    store.reserve_attempt(job.job_id, "attempt-1", "0.0012")
    store.record_attempt_response(
        job.job_id,
        "attempt-1",
        {
            "generation_id": "gen-test",
            "requested_model": "model-x",
            "requested_provider": "ProviderX",
            "response_content": "[]",
            "route_index": 0,
            "base_url": "https://openrouter.ai/api/v1",
            "max_prompt_tokens": 1000,
            "max_completion_tokens": 100,
            "completion_limit_parameter": "max_completion_tokens",
            "temperature": 0,
            "request_fingerprint": client_mod._budget_request_fingerprint(
                "model-x",
                "v5",
                None,
                [{"role": "user", "content": "hi"}],
                "ProviderX",
                100,
                "max_completion_tokens",
                0,
            ),
        },
    )
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda *a, **kw: {
            "id": "gen-test",
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": Decimal("0.0003"),
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
    )
    calls = {"n": 0}
    fake_openai = types.ModuleType("openai")

    class FakeHTTPClient:
        def __init__(self, **_kwargs):
            pass

    class FakeCompletion:
        def create(self, **_kwargs):
            calls["n"] += 1
            raise AssertionError("recovery must not send another model request")

    class FakeOpenAI:
        def __init__(self, **_kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    monkeypatch.setattr(
        fake_openai, "DefaultHttpxClient", FakeHTTPClient, raising=False
    )
    monkeypatch.setattr(fake_openai, "OpenAI", FakeOpenAI, raising=False)
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "[]"
    )
    assert store.spend_state(job.job_id)["charged_usd"] == "0.0003"
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"
    assert calls["n"] == 0


def test_restart_recovery_needs_no_live_catalog_lookup(tmp_path, monkeypatch):
    """Crash recovery must rebuild the attestation OFFLINE.

    The accepted served-model names are journalled with the response, so
    recovery never depends on a post-billing HTTP lookup. A lookup that
    fails (transient network error, offline host) must not turn a
    recoverable, already-billed spend into a permanently blocked one.
    """
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="offline-recovery",
        payload_sha256="9" * 64,
        repo="owner/repo",
        number=3,
        head_sha="8" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    store.reserve_attempt(job.job_id, "attempt-1", "0.0012")
    store.record_attempt_response(
        job.job_id,
        "attempt-1",
        {
            "generation_id": "gen-test",
            "requested_model": "model-x",
            "requested_provider": "ProviderX",
            "response_content": "[]",
            "route_index": 0,
            "base_url": "https://openrouter.ai/api/v1",
            "max_prompt_tokens": 1000,
            "max_completion_tokens": 100,
            "completion_limit_parameter": "max_completion_tokens",
            "temperature": 0,
            "quantization": "not-reported",
            "price_policy_id": "test:price-policy",
            "served_model_names": ["model-x-20260826"],
            "request_fingerprint": client_mod._budget_request_fingerprint(
                "model-x",
                "v5",
                None,
                [{"role": "user", "content": "hi"}],
                "ProviderX",
                100,
                "max_completion_tokens",
                0,
            ),
        },
    )

    def no_network(*_args, **_kwargs):
        raise AssertionError("recovery must not make a live catalog lookup")

    monkeypatch.setattr(client_mod.providers, "canonical_model_slug", no_network)
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda *a, **kw: {
            "id": "gen-test",
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": Decimal("0.0003"),
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
    )
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "[]"
    )
    assert store.spend_state(job.job_id)["charged_usd"] == "0.0003"
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"
    settled = store.spend_attempts(job.job_id)[-1]
    assert settled["state"] == "settled"
    assert settled["details"]["attestation_valid"] is True


@pytest.mark.parametrize(
    "provider,base_url,model,lookup",
    [
        (
            "openrouter",
            "https://openrouter.ai/api/v1",
            "model-x",
            "get_generation_stats",
        ),
        (
            "openai",
            "https://api.openai.com/v1",
            "gpt-6-luna",
            "openai_cost_bounds",
        ),
    ],
)
def test_restart_reconciliation_traceback_hides_provider_error_body(
    monkeypatch, provider, base_url, model, lookup
):
    route = Route(provider, base_url, (model,), "test-key")
    identity = {
        "generation_id": "gen-recovery-test",
        "requested_model": model,
        "requested_provider": provider,
        "response_content": "[]",
        "route_index": 0,
        "base_url": base_url,
    }

    class FakeLedger:
        def spend_attempts(self, _job_id):
            return [{"state": "reserved", "attempt_id": "attempt-1", "details": identity}]

    class FakeBudget:
        ledger = FakeLedger()
        job_id = "job-1"
        max_completion_tokens = 100

        def settle(self, *_args, **_kwargs):
            raise AssertionError("unreconciled response must retain its reservation")

    def provider_error(*_args, **_kwargs):
        raise RuntimeError("synthetic recovery body")

    monkeypatch.setattr(client_mod.providers, lookup, provider_error)

    with pytest.raises(SpendAttemptUnsettled) as exc_info:
        client_mod._recover_budgeted_response(
            cast(Any, FakeBudget()),
            (route,), [{"role": "user", "content": "hi"}], "v1", "medium"
        )

    assert "synthetic recovery body" not in "".join(
        traceback.format_exception(exc_info.value)
    )


@pytest.mark.parametrize(
    "status,headers",
    [
        (402, {}),
        (500, {}),
        (307, {"location": "https://elsewhere.example/v1/chat/completions"}),
    ],
)
@pytest.mark.parametrize("limit_parameter", ["max_completion_tokens", "max_tokens"])
def test_budgeted_sdk_transport_never_retries_or_follows_redirects(
    tmp_path, monkeypatch, status, headers, limit_parameter
):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )
    quote = _bound(completion_limit_parameter=limit_parameter)
    sends = []

    def respond(request):
        sends.append(request)
        assert store.spend_state(job.job_id)["reserved_usd"] == "0.001200"
        body = json.loads(request.content)
        assert body[limit_parameter] == 100
        other_limit = (
            "max_tokens"
            if limit_parameter == "max_completion_tokens"
            else "max_completion_tokens"
        )
        assert other_limit not in body
        return httpx2.Response(
            status,
            headers=headers,
            request=request,
            json={"error": {"message": "synthetic failure"}},
        )

    transport = httpx2.MockTransport(respond)
    default_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: default_client(transport=cast(Any, transport), **kwargs),
    )
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )

    with pytest.raises(
        SpendAttemptUnsettled, match=rf"status={status}\b"
    ) as exc_info:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    assert exc_info.value.status_code == status
    assert "synthetic failure" not in str(exc_info.value)
    assert "synthetic failure" not in "".join(traceback.format_exception(exc_info.value))

    assert len(sends) == 1
    assert store.spend_state(job.job_id)["reserved_usd"] == "0.001200"


def test_budgeted_rate_limit_releases_the_reservation_402_retains_it(
    tmp_path, monkeypatch
):
    """A 429 proves the request was never dispatched — release, don't strand.

    A 402 (payment required) is a durable refusal, not a transient retry
    signal: the reservation is retained as before.
    """
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-429",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=1,
        head_sha="f" * 40,
        installation_id=1,
        prompt_version="v7",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )
    quote = _bound(completion_limit_parameter="max_completion_tokens")
    sleeps: list[float] = []
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: sleeps.append(s))

    def respond_429(request):
        return httpx2.Response(
            429, request=request, json={"error": {"message": "synthetic rate limit"}}
        )

    default_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: default_client(
            transport=cast(Any, httpx2.MockTransport(respond_429)), **kwargs
        ),
    )
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )

    with pytest.raises(
        SpendAttemptUnsettled, match=r"status=429\b"
    ) as exc_info:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )
    assert exc_info.value.status_code == 429
    assert exc_info.value.recoverable is True
    assert exc_info.value.attempt_id is not None
    assert exc_info.value.not_sent_proof is not None
    assert "synthetic rate limit" not in str(exc_info.value)

    state = store.spend_state(job.job_id)
    assert state["reserved_usd"] == "0"
    attempts = store.spend_attempts(job.job_id)
    assert attempts[-1]["state"] == "not_sent"
    assert attempts[-1]["actual_usd"] == "0"
    assert "not_sent_proof" in attempts[-1]["details"]
    assert attempts[-1]["details"]["not_sent_proof"] == (
        exc_info.value.not_sent_proof
    )

    # A second call under the same budget proceeds to a fresh reservation
    # (the released one no longer blocks the retry).
    calls = []

    def respond_200(request):
        calls.append(request)
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "gen-second",
                "model": "model-x",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "[]"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            },
        )

    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: default_client(
            transport=cast(Any, httpx2.MockTransport(respond_200)), **kwargs
        ),
    )
    monkeypatch.setattr(
        client_mod.providers,
        "openrouter_inline_spend_facts",
        lambda *a, **kw: {},
    )
    # The live OpenRouter path crosses the catalog attestation; stub the
    # stats cross-check read so the settled attempt attests offline.
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda *a, **kw: {
            "id": "gen-second",
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": "0.0000005",
            "tokens_prompt": 10,
            "tokens_completion": 20,
            "native_tokens_prompt": 10,
            "native_tokens_completion": 20,
        },
    )

    assert client_mod.chat(
        [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
    ) == "[]"
    assert len(calls) == 1
    final = store.spend_attempts(job.job_id)
    assert final[-1]["state"] == "settled"
    assert final[-1]["details"]["attestation_valid"] is True

    # A 402 keeps the reservation, as before.
    store2 = DeliveryStore(tmp_path / "delivery-402.sqlite3")
    job2 = store2.enqueue_review(
        delivery_id="delivery-402",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=2,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v7",
    )
    store2.set_review_budget(job2.job_id, "0.01")
    budget2 = ReviewBudget(ledger=store2, job_id=job2.job_id, max_completion_tokens=100)

    def respond_402(request):
        return httpx2.Response(
            402, request=request, json={"error": {"message": "synthetic quota"}}
        )

    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: default_client(
            transport=cast(Any, httpx2.MockTransport(respond_402)), **kwargs
        ),
    )

    with pytest.raises(
        SpendAttemptUnsettled, match=r"status=402\b"
    ) as exc_402:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget2
        )
    assert exc_402.value.recoverable is False
    assert exc_402.value.not_sent_proof is None
    assert store2.spend_state(job2.job_id)["reserved_usd"] == "0.001200"
    assert store2.spend_attempts(job2.job_id)[-1]["state"] == "reserved"


def test_budgeted_length_truncation_settles_spend_and_refuses_the_review(
    tmp_path, monkeypatch
):
    """finish_reason=length is a truncated non-review: settle the billed
    tokens, refuse the content, and surface a non-recoverable error."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery-trunc.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-trunc",
        payload_sha256="d" * 64,
        repo="owner/repo",
        number=3,
        head_sha="c" * 40,
        installation_id=1,
        prompt_version="v7",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )
    quote = _bound(completion_limit_parameter="max_completion_tokens")
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )
    monkeypatch.setattr(
        client_mod.providers,
        "openrouter_inline_spend_facts",
        lambda *a, **kw: {},
    )
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda *a, **kw: {
            "id": "gen-trunc",
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": "0.0000005",
            "tokens_prompt": 10,
            "tokens_completion": 100,
            "native_tokens_prompt": 10,
            "native_tokens_completion": 100,
        },
    )

    def respond_truncated(request):
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "gen-trunc",
                "model": "model-x",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "[{\"path\":"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 100,
                    "total_tokens": 110,
                },
            },
        )

    default_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: default_client(
            transport=cast(Any, httpx2.MockTransport(respond_truncated)), **kwargs
        ),
    )

    with pytest.raises(SpendAttemptUnsettled, match="truncated at max_completion_tokens"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )
    state = store.spend_attempts(job.job_id)[-1]
    assert state["state"] == "settled"
    assert state["actual_usd"] != "0"


def test_budgeted_nvidia_free_endpoint_uses_max_tokens_and_settles_zero(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-nvidia-free",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=1,
        head_sha="d" * 40,
        installation_id=1,
        prompt_version="free-route-test",
    )
    store.set_review_budget(job.job_id, "0.50")
    budget = ReviewBudget(
        ledger=store,
        job_id=job.job_id,
        max_completion_tokens=100,
        max_rpc_cost_usd=Decimal("0.50"),
    )
    model = "stepfun-ai/step-5-preview"
    base_url = "https://integrate.api.nvidia.com/v1"
    settings = Settings(
        base_url=base_url,
        api_key="test-key",
        model=model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(Route("nvidia", base_url, (model,), "test-key"),),
    )
    sent = []

    def respond(request):
        payload = json.loads(request.content)
        sent.append(payload)
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "nim-generation",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "[]"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            },
        )

    default_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: default_client(
            transport=cast(Any, httpx2.MockTransport(respond)), **kwargs
        ),
    )

    assert client_mod.chat(
        [{"role": "user", "content": "hi"}], settings, "v6", budget=budget
    ) == "[]"
    assert len(sent) == 1
    assert sent[0]["max_tokens"] == 100
    assert "max_completion_tokens" not in sent[0]
    attempt = store.spend_attempts(job.job_id)[0]
    assert attempt["state"] == "settled"
    assert attempt["details"]["price_policy_id"] == (
        "nvidia-nim-free-endpoint-prototyping-2026-10-19"
    )
    assert store.spend_state(job.job_id)["charged_usd"] == "0.000000"


def test_client_blocks_rpc_whose_conservative_bound_exceeds_cap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="over-rpc-cap",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=2,
        head_sha="e" * 40,
        installation_id=1,
        prompt_version="rpc-cap-test",
    )
    store.set_review_budget(job.job_id, "300.00")
    budget = ReviewBudget(
        ledger=store,
        job_id=job.job_id,
        max_completion_tokens=100,
        max_rpc_cost_usd=Decimal("0.50"),
    )
    model = "test-model"
    base_url = "https://integrate.api.nvidia.com/v1"
    settings = Settings(
        base_url=base_url,
        api_key="test-key",
        model=model,
        min_confidence=0.5,
        allow_nits=False,
        max_blended_rate=1000.0,
        routes=(Route("nvidia", base_url, (model,), "test-key"),),
    )
    sends = []

    def respond(request):
        sends.append(request)
        return httpx2.Response(500, request=request)

    real_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: real_client(
            transport=cast(Any, httpx2.MockTransport(respond)), **kwargs
        ),
    )
    monkeypatch.setattr(
        client_mod.providers,
        "direct_cost_bounds",
        lambda *args, **kwargs: _bound(
            "0.001", "0", completion_limit_parameter="max_tokens",
            price_policy_id="test-high-rate",
        ),
    )

    with pytest.raises(RpcBudgetExceeded, match="per-RPC cap"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v6", budget=budget
        )

    assert sends == []
    assert store.spend_attempts(job.job_id) == []


def test_budget_fallback_skips_expensive_route_before_send(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    routes = (
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("model-expensive",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("model-cheap",),
        ),
    )
    settings = Settings(
        base_url=routes[0].base_url,
        api_key="key",
        model=routes[0].model,
        min_confidence=0.5,
        allow_nits=False,
        routes=routes,
        max_blended_rate=10.0,
    )
    expensive = _bound("0.00001", "0.00001")
    cheap = _bound("0.0000005", "0.0000005", completion_limit_parameter="max_tokens")
    selected = {
        "model-expensive": ("model-expensive", "ProviderX", 0.00001),
        "model-cheap": ("model-cheap", "ProviderY", 0.0000005),
    }
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda _base, models, *_a, **_kw: selected[models[0]],
    )
    monkeypatch.setattr(
        client_mod.providers,
        "provider_cost_bounds",
        lambda _base, model, *_a, **_kw: (
            expensive if model == "model-expensive" else cheap
        ),
    )
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda _base, _key, generation_id, **_kwargs: {
            "id": generation_id,
            "model": "model-cheap",
            "provider_name": "ProviderY",
            "total_cost": Decimal("0.0003"),
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
    )
    calls = []
    token_parameters = []
    fake_openai = types.ModuleType("openai")

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

    class FakeCompletion:
        def create(self, **kwargs):
            calls.append(kwargs["model"])
            token_parameters.append(
                (kwargs.get("max_tokens"), kwargs.get("max_completion_tokens"))
            )
            return types.SimpleNamespace(
                id="gen-model-cheap",
                model="model-cheap",
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ],
            )

    class FakeOpenAI:
        def __init__(self, **_kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    monkeypatch.setattr(
        fake_openai, "DefaultHttpxClient", FakeHTTPClient, raising=False
    )
    monkeypatch.setattr(fake_openai, "OpenAI", FakeOpenAI, raising=False)
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "[]"
    )

    assert calls == ["model-cheap"]
    assert token_parameters == [(100, None)]
    attempts = store.spend_attempts(job.job_id)
    assert len(attempts) == 1
    assert attempts[0]["details"]["requested_provider"] == "ProviderY"
    assert store.spend_state(job.job_id)["charged_usd"] == "0.0003"


def test_budgeted_fallback_resolves_own_model_and_slug_per_route(
    tmp_path, monkeypatch
):
    """Regression #46: fallback routes get their OWN resolved target.

    Route 1 (OpenRouter) fails provably-not-sent 404; route 2 (direct)
    must be called with its own model/provider slug — never route 1's.
    """
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    routes = (
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("or-model",),
        ),
        Route(
            provider="nvidia",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="key2",
            models=("nv-model",),
        ),
    )
    settings = Settings(
        base_url=routes[0].base_url,
        api_key="key",
        model=routes[0].model,
        min_confidence=0.5,
        allow_nits=False,
        routes=routes,
        max_blended_rate=10.0,
    )
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda _base, models, *_a, **_kw: ("or-model", "ProviderOR", 0.000001),
    )
    monkeypatch.setattr(
        client_mod.providers,
        "direct_cost_bounds",
        lambda *_a, **_kw: _bound(),
    )
    monkeypatch.setattr(client_mod.batch, "reconcile", lambda *a, **k: None)
    # One attempt per route: this pins target resolution, not retry policy.
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 1)
    calls = []

    def fake_budgeted_route(route, messages, settings_, model, slug,
                            prompt_version, budget_, route_index):
        calls.append((route.provider, model, slug))
        if route.provider == "openrouter":
            raise SpendAttemptUnsettled(
                "not sent", status_code=404, not_sent_proof="proof-404",
            )
        return "[]"

    monkeypatch.setattr(client_mod, "_call_budgeted_route", fake_budgeted_route)

    result = client_mod.chat(
        [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
    )
    assert result == "[]"
    assert calls == [
        ("openrouter", "or-model", "ProviderOR"),
        ("nvidia", "nv-model", "nvidia"),
    ]


def test_budgeted_chat_rejects_usage_above_explicit_token_bounds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )
    quote = _bound()
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda *a, **kw: {
            "id": "gen-test",
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": Decimal("0.0003"),
            "tokens_prompt": 10,
            "tokens_completion": 101,
        },
    )
    fake_openai = types.ModuleType("openai")

    class FakeHTTPClient:
        def __init__(self, **_kwargs):
            pass

    class FakeCompletion:
        def create(self, **_kwargs):
            return types.SimpleNamespace(
                id="gen-test",
                model="model-x",
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ],
            )

    class FakeOpenAI:
        def __init__(self, **_kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    monkeypatch.setattr(
        fake_openai, "DefaultHttpxClient", FakeHTTPClient, raising=False
    )
    monkeypatch.setattr(fake_openai, "OpenAI", FakeOpenAI, raising=False)
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)

    with pytest.raises(SpendAttemptUnsettled, match="usage"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )

    attempts = store.spend_attempts(job.job_id)
    assert attempts[0]["state"] == "settled"
    assert attempts[0]["details"]["attestation_valid"] is False
    assert store.spend_state(job.job_id)["charged_usd"] == "0.0003"


def test_concurrent_same_request_reuses_one_settled_send(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )
    quote = _bound()
    late_at_bounds = threading.Event()
    release_late = threading.Event()
    sends = []
    send_lock = threading.Lock()
    results = {}

    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.000001),
    )

    def delayed_bounds(*args, **kwargs):
        if threading.current_thread().name == "late":
            late_at_bounds.set()
            if not release_late.wait(10):
                raise TimeoutError("probe synchronization timed out")
        return quote

    monkeypatch.setattr(client_mod.providers, "provider_cost_bounds", delayed_bounds)
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda _url, _key, generation_id, **_kwargs: {
            "id": generation_id,
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": Decimal("0.0003"),
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
    )

    def respond(request):
        with send_lock:
            generation_id = f"gen-{len(sends) + 1}"
            sends.append(generation_id)
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": generation_id,
                "object": "chat.completion",
                "created": 1,
                "model": "model-x",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "[]"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    transport = httpx2.MockTransport(respond)
    real_default_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: real_default_client(transport=cast(Any, transport), **kwargs),
    )
    messages = [{"role": "user", "content": "same request"}]

    def late_call():
        results["late"] = client_mod.chat(messages, settings, "v5", budget=budget)

    thread = threading.Thread(name="late", target=late_call)
    thread.start()
    try:
        assert late_at_bounds.wait(10)
        results["first"] = client_mod.chat(messages, settings, "v5", budget=budget)
    finally:
        release_late.set()
        thread.join(10)

    assert not thread.is_alive()
    assert results == {"first": "[]", "late": "[]"}
    assert len(sends) == 1
    assert len(store.spend_attempts(job.job_id)) == 1


@pytest.mark.parametrize(
    "usage, succeeds",
    [
        (
            types.SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=50,
                prompt_tokens_details=types.SimpleNamespace(cached_tokens=0),
                completion_tokens_details=types.SimpleNamespace(reasoning_tokens=20),
            ),
            True,
        ),
        (None, False),
    ],
)
def test_budgeted_openai_route_reserves_and_settles_from_usage(
    tmp_path, monkeypatch, usage, succeeds
):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="openai-delivery-1",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=7,
        head_sha="d" * 40,
        installation_id=1,
        prompt_version="openai-v1",
    )
    store.set_review_budget(job.job_id, "0.10")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=1024)
    route = Route(
        provider="openai",
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        models=("gpt-6-luna",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        reasoning="medium",
        routes=(route,),
    )
    calls = []

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

    class FakeCompletion:
        def create(self, **kwargs):
            calls.append(kwargs)
            assert store.spend_state(job.job_id)["reserved_usd"] != "0"
            return types.SimpleNamespace(
                id="chatcmpl-openai-test",
                model="gpt-6-luna",
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="[]")
                    )
                ],
                usage=usage,
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            assert kwargs["base_url"] == "https://api.openai.com/v1"
            assert kwargs["max_retries"] == 0
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    monkeypatch.setattr(openai, "DefaultHttpxClient", FakeHTTPClient)
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)

    if not succeeds:
        with pytest.raises(SpendAttemptUnsettled, match="usage"):
            client_mod.chat(
                [{"role": "user", "content": "hi"}],
                settings,
                "openai-v1",
                budget=budget,
            )
        # The request was billed, so the spend is settled at the
        # conservative reservation maximum rather than left reserved
        # forever: the money is accounted for and the review is refused.
        attempt = store.spend_attempts(job.job_id)[0]
        assert attempt["state"] == "settled"
        assert attempt["details"]["attestation_valid"] is False
        assert (
            attempt["details"]["cost_basis"]
            == client_mod.RESERVATION_MAXIMUM_COST_BASIS
        )
        assert Decimal(attempt["actual_usd"]) > 0
        assert store.spend_state(job.job_id)["reserved_usd"] == "0"
        # The settled-but-unattested response must never be reused.
        with pytest.raises(SpendAttemptUnsettled):
            client_mod.chat(
                [{"role": "user", "content": "hi"}],
                settings,
                "openai-v1",
                budget=budget,
            )
        assert len(calls) == 1
        return

    assert client_mod.chat(
        [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
    ) == "[]"
    assert len(calls) == 1
    assert calls[0]["max_completion_tokens"] == 1024
    assert "temperature" not in calls[0]
    assert calls[0]["reasoning_effort"] == "medium"
    assert "extra_body" not in calls[0]
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"
    assert Decimal(store.spend_state(job.job_id)["charged_usd"]) == Decimal("0.000035")


def test_budgeted_openai_http_payload_omits_temperature_for_reasoning(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="openai-http-temperature",
        payload_sha256="1" * 64,
        repo="owner/repo",
        number=9,
        head_sha="2" * 40,
        installation_id=1,
        prompt_version="openai-v1",
    )
    store.set_review_budget(job.job_id, "0.10")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=1024)
    route = Route(
        provider="openai",
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        models=("gpt-6-luna",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        reasoning="medium",
        routes=(route,),
    )
    request_bodies = []

    def respond(request):
        assert store.spend_state(job.job_id)["reserved_usd"] != "0"
        request_bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "chatcmpl-temperature-test",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-6-luna",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "[]"},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "total_tokens": 150,
                },
            },
        )

    transport = httpx2.MockTransport(respond)
    default_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: default_client(transport=cast(Any, transport), **kwargs),
    )

    assert client_mod.chat(
        [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
    ) == "[]"
    assert len(request_bodies) == 1
    assert "temperature" not in request_bodies[0]
    assert request_bodies[0]["reasoning_effort"] == "medium"
    assert request_bodies[0]["max_completion_tokens"] == 1024


def test_budgeted_openai_recovers_journaled_usage_without_resending(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="openai-delivery-recovery",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=8,
        head_sha="f" * 40,
        installation_id=1,
        prompt_version="openai-v1",
    )
    store.set_review_budget(job.job_id, "0.10")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=1024)
    route = Route(
        provider="openai",
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        models=("gpt-6-luna",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        reasoning="medium",
        routes=(route,),
    )
    sends = []

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

    class FakeCompletion:
        def create(self, **kwargs):
            sends.append(kwargs)
            return types.SimpleNamespace(
                id="chatcmpl-openai-recovery",
                model="gpt-6-luna",
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))],
                usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=50),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    monkeypatch.setattr(openai, "DefaultHttpxClient", FakeHTTPClient)
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    real_settle = store.settle_attempt

    def fail_settle(*args, **kwargs):
        raise OSError("simulated interruption after response journal")

    monkeypatch.setattr(store, "settle_attempt", fail_settle)
    with pytest.raises(SpendAttemptUnsettled):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
    assert store.spend_attempts(job.job_id)[0]["state"] == "reserved"

    monkeypatch.setattr(store, "settle_attempt", real_settle)
    assert client_mod.chat(
        [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
    ) == "[]"
    assert len(sends) == 1
    assert store.spend_attempts(job.job_id)[0]["state"] == "settled"
    wrong_provider = replace(route, provider="other-direct-provider")
    with pytest.raises(SpendAttemptUnsettled, match="configured route"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            replace(settings, routes=(wrong_provider,)),
            "openai-v1",
            budget=budget,
        )
    assert len(sends) == 1


def test_budgeted_settle_breach_propagates_as_breach_not_retryable(
    tmp_path, monkeypatch
):
    """Regression #655: actual cost above the reservation commits a
    `breach` in the store and raises BudgetExceeded. The budgeted
    route must surface that breach as itself (SpendBreachError) —
    not as a retryable SpendAttemptUnsettled claiming the
    reservation is retained."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="breach-delivery-1",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=7,
        head_sha="d" * 40,
        installation_id=1,
        prompt_version="openai-v1",
    )
    store.set_review_budget(job.job_id, "0.10")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=1024)
    route = Route(
        provider="openai",
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        models=("gpt-6-luna",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
    )

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

    class FakeCompletion:
        def create(self, **kwargs):
            # Usage priced far above the reservation bound: the
            # settle commits a breach and raises.
            return types.SimpleNamespace(
                id="chatcmpl-breach",
                model="gpt-6-luna",
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="[]")
                    )
                ],
                usage=types.SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=99999,
                ),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    monkeypatch.setattr(openai, "DefaultHttpxClient", FakeHTTPClient)
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)

    with pytest.raises(SpendBreachError):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            settings,
            "openai-v1",
            budget=budget,
        )
    attempts = store.spend_attempts(job.job_id)
    assert [a["state"] for a in attempts] == ["breach"]


@pytest.mark.parametrize("status", [400, 401, 403])
def test_budgeted_definitive_4xx_releases_reservation_and_falls_through(
    tmp_path, monkeypatch, status
):
    """Regression #653: a definitive pre-dispatch 4xx (400/401/403)
    proves nothing was billed, like 404/429 — the reservation must
    be released with proof, the exception must carry status + proof
    + recoverable, and a later call under the same budget must be
    able to proceed instead of wedging at recovery forever."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / f"delivery-{status}.sqlite3")
    job = store.enqueue_review(
        delivery_id=f"delivery-{status}",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=1,
        head_sha="f" * 40,
        installation_id=1,
        prompt_version="v7",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )
    quote = _bound(completion_limit_parameter="max_completion_tokens")
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)

    def respond_refusal(request):
        return httpx2.Response(
            status,
            request=request,
            json={"error": {"message": "synthetic refusal"}},
        )

    default_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: default_client(
            transport=cast(Any, httpx2.MockTransport(respond_refusal)), **kwargs
        ),
    )
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )

    with pytest.raises(SpendAttemptUnsettled, match=rf"status={status}\b") as exc_info:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )
    assert exc_info.value.status_code == status
    assert exc_info.value.recoverable is True
    assert exc_info.value.not_sent_proof is not None
    assert "synthetic refusal" not in str(exc_info.value)

    state = store.spend_state(job.job_id)
    assert state["reserved_usd"] == "0"
    attempts = store.spend_attempts(job.job_id)
    assert attempts[-1]["state"] == "not_sent"
    assert attempts[-1]["details"]["not_sent_proof"] == exc_info.value.not_sent_proof

    # Operator fixed the cause: a second call under the same budget
    # proceeds to a fresh reservation instead of wedging at recovery.
    calls = []

    def respond_200(request):
        calls.append(request)
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "gen-second",
                "model": "model-x",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "[]"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            },
        )

    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: default_client(
            transport=cast(Any, httpx2.MockTransport(respond_200)), **kwargs
        ),
    )
    monkeypatch.setattr(
        client_mod.providers, "openrouter_inline_spend_facts", lambda *a, **kw: {}
    )
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda *a, **kw: {
            "id": "gen-second",
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": "0.0000005",
            "tokens_prompt": 10,
            "tokens_completion": 20,
            "native_tokens_prompt": 10,
            "native_tokens_completion": 20,
        },
    )

    assert client_mod.chat(
        [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
    ) == "[]"
    assert len(calls) == 1
    assert store.spend_attempts(job.job_id)[-1]["state"] == "settled"


def test_budgeted_definitive_4xx_falls_through_to_next_route(tmp_path, monkeypatch):
    """Regression #653: a provably-not-sent 401 on the first route
    releases its reservation and falls through to the next route
    within the same chat() call — the fallback behavior, pinned
    separately from the release behavior."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery-fallthrough.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-fallthrough",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=1,
        head_sha="f" * 40,
        installation_id=1,
        prompt_version="v7",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    # Both routes target the real OpenRouter host (is_openrouter is
    # hostname-scoped); the bad key distinguishes the first route.
    bad_route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="bad-key",
        models=("model-x",),
    )
    good_route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    settings = Settings(
        base_url=good_route.base_url,
        api_key=good_route.api_key,
        model=good_route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(bad_route, good_route),
        max_blended_rate=10.0,
    )
    quote = _bound(completion_limit_parameter="max_completion_tokens")
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)

    def respond(request):
        if request.headers.get("authorization") == "Bearer bad-key":
            return httpx2.Response(
                401,
                request=request,
                json={"error": {"message": "synthetic bad key"}},
            )
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "gen-fallback",
                "model": "model-x",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "[]"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            },
        )

    default_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: default_client(
            transport=cast(Any, httpx2.MockTransport(respond)), **kwargs
        ),
    )
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )
    monkeypatch.setattr(
        client_mod.providers, "openrouter_inline_spend_facts", lambda *a, **kw: {}
    )
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda *a, **kw: {
            "id": "gen-fallback",
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": "0.0000005",
            "tokens_prompt": 10,
            "tokens_completion": 20,
            "native_tokens_prompt": 10,
            "native_tokens_completion": 20,
        },
    )

    assert client_mod.chat(
        [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
    ) == "[]"
    attempts = store.spend_attempts(job.job_id)
    # The bad route burns its retries (each released as not_sent),
    # then the good route settles — recovery is never wedged.
    assert attempts[-1]["state"] == "settled"
    assert all(a["state"] == "not_sent" for a in attempts[:-1])
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"
