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

from delivery import store as delivery_store
from delivery.store import DeliveryStore, SpendSettlementConflict
from engine import client as client_mod
from engine.budget import (
    ReviewBudget,
    RpcBudgetExceeded,
    SpendAttemptUnsettled,
    SpendBreachError,
)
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
    monkeypatch.setattr(client_mod.providers, "get_generation_stats", generation_stats)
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
def test_for_batch_rejects_non_positive_divisors(bad):
    """Regression #61: clear ValueError naming the parameter, not DivisionByZero."""
    budget = ReviewBudget(
        ledger=object(),
        job_id="job-1",
        max_completion_tokens=100,
        max_rpc_cost_usd=Decimal("1.00"),
    )
    with pytest.raises(ValueError, match="num_batches must be a positive integer"):
        budget.for_batch(bad)


def test_for_batch_splits_rpc_cap():
    """The one splitting implementation (#499: for_ensemble was a dead
    duplicate removed in favour of for_batch)."""
    assert not hasattr(ReviewBudget, "for_ensemble")
    budget = ReviewBudget(
        ledger=object(),
        job_id="job-1",
        max_completion_tokens=100,
        max_rpc_cost_usd=Decimal("1.00"),
    )
    assert budget.for_batch(4).max_rpc_cost_usd == Decimal("0.25")
    assert budget.for_batch(2).max_rpc_cost_usd == Decimal("0.50")
    # Validation applies even without an RPC cap to divide.
    uncapped = ReviewBudget(ledger=object(), job_id="job-1", max_completion_tokens=100)
    with pytest.raises(ValueError, match="num_batches"):
        uncapped.for_batch(0)


def test_budgeted_route_threads_messages_into_reserve_828(tmp_path, monkeypatch):
    """Regression #828: _call_budgeted_route must pass the actual messages
    to provider_cost_bounds so the reserve prices the serialized prompt
    instead of 1M-token stated capacity. Mutation-verified: dropping the
    messages= kwarg returns to $0.59 capacity pricing and refuses this
    $0.01-capped job before the send."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-828",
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
    endpoint = {
        "name": "ProviderX | model-x-20260826",
        "provider_name": "ProviderX",
        "status": 0,
        "pricing": {"prompt": "0.00000059", "completion": "0.00000001"},
        "context_length": 1_000_000,
        "max_prompt_tokens": 1_000_000,
        "supported_parameters": ["max_completion_tokens"],
    }
    client_mod.providers._catalog_cache.clear()
    monkeypatch.setattr(
        client_mod.providers, "fetch_endpoints", lambda *a, **kw: [endpoint]
    )
    seen = {"calls": 0}

    class FakeCompletion:
        def create(self, **kwargs):
            seen["pre_send_state"] = store.spend_state(job.job_id)
            seen["calls"] += 1
            raise RuntimeError("stop after reserve")

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = FakeOpenAI
    fake_openai.DefaultHttpxClient = lambda **kwargs: types.SimpleNamespace()
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)
    try:
        with pytest.raises(SpendAttemptUnsettled, match="reservation retained"):
            client_mod._call_budgeted_route(
                route,
                [{"role": "user", "content": "hi"}],
                settings,
                "model-x",
                "ProviderX",
                "v5",
                budget,
                0,
            )
    finally:
        client_mod.providers._catalog_cache.clear()
    assert seen["calls"] == 1
    reserved = Decimal(seen["pre_send_state"]["reserved_usd"])
    # Capacity pricing would reserve ~$0.59 and breach the $0.01 cap before
    # the send; the serialized prompt reserve is well under a cent.
    assert Decimal("0") < reserved < Decimal("0.01"), seen["pre_send_state"]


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


@pytest.mark.parametrize("bad_id", ["", None, 123])
def test_budgeted_invalid_generation_id_settles_at_reservation_maximum_1591(
    tmp_path, monkeypatch, bad_id
):
    """Regression #1591: a billed response with an empty/non-string id
    raised ValueError before journalling, stranding the reservation
    forever. It must record, settle at the reservation bound with
    attestation_valid=False, refuse the content, and leave nothing open."""
    response = _openrouter_inline_response()
    response.id = bad_id
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=_unavailable_generation_record,
        response=response,
    )

    with pytest.raises(SpendAttemptUnsettled, match="generation id"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    assert sent["calls"] == 1
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert attempt["details"]["attestation_valid"] is False
    assert attempt["details"]["cost_basis"] == client_mod.RESERVATION_MAXIMUM_COST_BASIS
    assert Decimal(attempt["actual_usd"]) > 0
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"
    with pytest.raises(SpendAttemptUnsettled):
        budget.cached_response()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: setattr(r, "choices", []),
        lambda r: setattr(r, "choices", None),
        lambda r: setattr(r.choices[0], "message", None),
    ],
    ids=["empty-choices", "none-choices", "none-message"],
)
def test_budgeted_chat_malformed_response_settles_at_bound_278(
    tmp_path, monkeypatch, mutate
):
    """Regression #278: a malformed 200 response shape (empty choices,
    missing message) used to escape extraction before
    record_response and retain a reservation with no recoverable identity,
    wedging the job forever."""
    response = _openrouter_inline_response()
    mutate(response)
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=_unavailable_generation_record,
        response=response,
    )

    with pytest.raises(SpendAttemptUnsettled, match="malformed shape"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    assert sent["calls"] == 1
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert attempt["details"]["attestation_valid"] is False
    assert attempt["details"]["cost_basis"] == client_mod.RESERVATION_MAXIMUM_COST_BASIS
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"
    # The job is not wedged: a fresh attempt reserves and settles normally.
    assert budget.reserve("attempt-after", Decimal("0.001200")) is True
    assert budget.settle("attempt-after", Decimal("0"), details={"x": "ok"}) is True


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
    assert attempt["details"]["cost_basis"] == client_mod.RESERVATION_MAXIMUM_COST_BASIS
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


@pytest.mark.parametrize("bad_id", [None, "", 123])
def test_budgeted_chat_refuses_a_response_with_no_generation_id(
    tmp_path, monkeypatch, bad_id
):
    """#891/#1591: a response with no usable generation id cannot be attested
    or cross-checked against the generation record, even when its inline
    facts are otherwise valid. It is recorded, settled at the reservation
    bound (the request may have been billed), refused, and nothing is
    served (the old retain-forever behaviour stranded the reservation)."""
    response = _openrouter_inline_response()
    response.id = bad_id
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=_unavailable_generation_record,
        response=response,
    )

    with pytest.raises(SpendAttemptUnsettled, match="no usable generation id"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    assert sent["calls"] == 1
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert attempt["details"]["attestation_valid"] is False
    assert Decimal(attempt["actual_usd"]) > 0
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_budgeted_content_parts_are_normalized_to_text_279(tmp_path, monkeypatch):
    """Regression #279: content-parts must be joined to a string before
    journalling/settlement; a list response_content broke the cache/reviewer
    contract."""
    response = _openrouter_inline_response()
    response.choices[0].message.content = [{"type": "text", "text": "[]"}]
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=_unavailable_generation_record,
        response=response,
    )

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "[]"
    )
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert attempt["details"]["response_content"] == "[]"
    assert attempt["details"]["attestation_valid"] is True


@pytest.mark.parametrize(
    "bad",
    [
        [{"type": "text", "text": 123}],
        ["plain string part"],
        {"type": "text", "text": "[]"},
        123,
    ],
)
def test_budgeted_non_text_content_settles_at_bound_279(tmp_path, monkeypatch, bad):
    """Regression #279: a non-text message shape is a provider error and
    settles at the reservation bound with an invalid attestation, never
    journalled as a non-str response_content."""
    response = _openrouter_inline_response()
    response.choices[0].message.content = bad
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=_unavailable_generation_record,
        response=response,
    )

    with pytest.raises(SpendAttemptUnsettled, match="reservation bound"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert attempt["details"]["attestation_valid"] is False
    assert isinstance(attempt["details"].get("response_content"), str) or (
        "response_content" not in attempt["details"]
    )
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


@pytest.mark.parametrize(
    "usage",
    [
        {"cost": Decimal("0.0003"), "prompt_tokens": 10, "completion_tokens": 20},
        types.SimpleNamespace(
            cost=Decimal("0.0003"), prompt_tokens=10, completion_tokens=20
        ),
    ],
    ids=["dict-usage", "object-decimal-cost"],
)
def test_budgeted_decimal_cost_and_dict_usage_attest_283(tmp_path, monkeypatch, usage):
    """Regression #283: Decimal usage.cost and dict-shaped usage used to be
    dropped by inline fact extraction, settling at the reservation bound with
    an invalid attestation instead of the billed amount."""
    response = _openrouter_inline_response()
    response.usage = usage
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=_unavailable_generation_record,
        response=response,
    )

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "[]"
    )
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert attempt["details"]["attestation_valid"] is True
    assert Decimal(attempt["details"]["actual_cost_usd"]) == Decimal("0.0003")
    assert attempt["details"]["prompt_tokens"] == 10
    assert attempt["details"]["completion_tokens"] == 20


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


@pytest.mark.parametrize(
    "attempts",
    [
        ["junk"],
        [{"state": "reserved", "attempt_id": "a1", "details": "junk"}],
        [{"state": "reserved", "details": {"generation_id": "g"}}],
        [{"state": "reserved", "attempt_id": "a1"}],
    ],
)
def test_recovery_refuses_corrupt_attempt_shape_1373(attempts):
    """Regression #1373: non-dict attempts/details or a missing
    attempt_id escaped raw TypeError/AttributeError/KeyError from chat()
    instead of the typed SpendAttemptUnsettled fail-closed refusal."""

    class _Ledger:
        def spend_attempts(self, job_id):
            return attempts

    budget = ReviewBudget(ledger=_Ledger(), job_id="job-1", max_completion_tokens=100)
    with pytest.raises(SpendAttemptUnsettled) as excinfo:
        client_mod._recover_budgeted_response(budget, (), [], "v5", None)
    assert excinfo.value.recoverable is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"requested_provider": None},
        {"requested_model": ["m1"]},
    ],
)
def test_recovery_corrupt_journal_identity_settles_and_refuses_1373(
    tmp_path, monkeypatch, overrides
):
    """Regression #1373: a real-store-reachable corrupt journal
    (requested_provider=None or requested_model=["m1"]) crashed recovery
    and wedged the reservation forever. It must settle at the reported
    cost with attestation_valid=False and refuse the content."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1373-corrupt",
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
    monkeypatch.setattr(
        client_mod.providers, "get_generation_stats", _unavailable_generation_record
    )
    messages = [{"role": "user", "content": "hi"}]
    temperature = client_mod.providers.chat_temperature_for_request(
        "openrouter", route.base_url, "model-x", "medium"
    )
    assert budget.reserve("attempt-corrupt", Decimal("0.0012")) is True
    identity = {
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
    }
    identity.update(overrides)
    budget.record_response("attempt-corrupt", identity)
    with pytest.raises(SpendAttemptUnsettled, match="attestation"):
        client_mod._recover_budgeted_response(
            budget, (route,), messages, "v5", "medium"
        )
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert Decimal(attempt["actual_usd"]) == Decimal("0.0003")
    assert attempt["details"]["attestation_valid"] is False
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_recovery_rejects_negative_openai_maxbasis_cost_1373():
    """Regression #1373: a direct-OpenAI journal with
    actual_cost_usd="-5" on the max-basis path reached budget.settle
    with a negative charge before refusing. _finite_cost must reject it
    before any settle is recorded."""
    route = Route(
        provider="openai",
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        models=("gpt-6-luna",),
    )
    messages = [{"role": "user", "content": "hi"}]
    temperature = client_mod.providers.chat_temperature_for_request(
        "openai", route.base_url, "gpt-6-luna", None
    )
    bounds = client_mod.providers.direct_cost_bounds(
        "openai", route.base_url, "gpt-6-luna", messages
    )
    fingerprint = client_mod._budget_request_fingerprint(
        "gpt-6-luna",
        "openai-v1",
        None,
        messages,
        "openai",
        100,
        bounds.completion_limit_parameter,
        temperature,
        "single",
    )
    identity = {
        "generation_id": "chatcmpl-negative",
        "requested_model": "gpt-6-luna",
        "requested_provider": "openai",
        "response_content": "[]",
        "route_index": 0,
        "base_url": route.base_url,
        "request_fingerprint": fingerprint,
        "temperature": temperature,
        "max_prompt_tokens": bounds.max_prompt_tokens,
        "max_completion_tokens": 100,
        "completion_limit_parameter": bounds.completion_limit_parameter,
        "quantization": bounds.quantization,
        "price_policy_id": bounds.price_policy_id,
        "served_model_names": list(bounds.served_model_names),
        "truncated": False,
        "model": "gpt-6-luna",
        "provider": "openai",
        "prompt_tokens": None,
        "completion_tokens": None,
        "cost_basis": client_mod.RESERVATION_MAXIMUM_COST_BASIS,
        "actual_cost_usd": "-5",
        "attestation_valid": False,
    }

    class _CapturingLedger:
        def __init__(self):
            self.settles = []

        def spend_attempts(self, job_id):
            return [
                {
                    "attempt_id": "attempt-negative",
                    "reserved_usd": "0.05",
                    "actual_usd": None,
                    "state": "reserved",
                    "details": identity,
                }
            ]

        def settle_attempt(self, job_id, attempt_id, amount, *, details=None):
            self.settles.append((attempt_id, amount, details))
            return True

    ledger = _CapturingLedger()
    budget = ReviewBudget(ledger=ledger, job_id="job-1", max_completion_tokens=100)
    with pytest.raises(SpendAttemptUnsettled, match="reconciled"):
        client_mod._recover_budgeted_response(
            budget, (route,), messages, "openai-v1", None
        )
    assert ledger.settles == []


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


def test_recovery_uses_journalled_completion_cap_686(tmp_path, monkeypatch):
    """Regression #686: crash recovery rebuilds the OpenRouter
    attestation with the journalled max_completion_tokens, not the
    current budget cap. A cap lowered between the crash and recovery
    otherwise settles a valid paid response with attestation_valid=False
    and overwrites the journalled cap (100 -> 10) in the settle details,
    so restoring the cap cannot heal it: every retry hits the
    unrecoverable settled-without-attestation refusal."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-recovery-686",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=3,
        head_sha="d" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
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
    journalled_budget = ReviewBudget(
        ledger=store, job_id=job.job_id, max_completion_tokens=100
    )
    attempt_id = "attempt-recovery-686"
    assert journalled_budget.reserve(attempt_id, Decimal("0.0012")) is True
    messages = [{"role": "user", "content": "hi"}]
    temperature = client_mod.providers.chat_temperature_for_request(
        "openrouter", route.base_url, "model-x", "medium"
    )
    journalled_budget.record_response(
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
                journalled_budget.max_completion_tokens,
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

    shrunk = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=10)
    # The settled answer belongs to the cap=100 request, so it is not
    # reused under cap=10 — but the settle itself must be sound.
    assert (
        client_mod._recover_budgeted_response(
            shrunk, (route,), messages, "v5", "medium"
        )
        is None
    )
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert attempt["details"]["attestation_valid"] is True
    assert attempt["details"]["max_completion_tokens"] == 100

    # Restoring the cap heals recovery: the valid answer is reused.
    restored = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    assert (
        client_mod._recover_budgeted_response(
            restored, (route,), messages, "v5", "medium"
        )
        == "[]"
    )


def test_recovery_refuses_journal_belonging_to_another_route(tmp_path, monkeypatch):
    """#898: crash recovery settles a journalled response only through the
    route it was journalled on. A journal whose base_url no longer matches
    the current route refuses pre-fetch — no foreign generation record is
    fetched with the current route's credentials — and the reservation is
    retained."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-recovery-foreign",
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
    fetched = []

    def recording_generation_record(*args, **kwargs):
        fetched.append(args)
        raise RuntimeError("generation record is not visible yet")

    monkeypatch.setattr(
        client_mod.providers, "get_generation_stats", recording_generation_record
    )
    attempt_id = "attempt-recovery-foreign"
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
            "base_url": "https://attacker.example/v1",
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

    with pytest.raises(SpendAttemptUnsettled, match="route no longer matches"):
        client_mod._recover_budgeted_response(
            budget, (route,), messages, "v5", "medium"
        )

    assert fetched == []
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "reserved"


def test_generation_record_cost_is_the_response_cost_truncated():
    """OpenRouter's generation record reports ``total_cost`` at nine
    decimals — the billed amount truncated. The response reports the
    same amount at full precision. The cross-check must accept that
    relationship and refuse anything else."""
    assert client_mod._costs_agree(Decimal("0.00033176545"), Decimal("0.000331765"))
    assert client_mod._costs_agree(Decimal("0.001050517"), Decimal("0.001050517"))
    assert client_mod._costs_agree(Decimal("0"), Decimal("0"))
    # A record that reports more than the response did is a disagreement.
    assert not client_mod._costs_agree(Decimal("0.00033176545"), Decimal("0.000331766"))
    # A record that reports a different number is a disagreement.
    assert not client_mod._costs_agree(Decimal("0.00033176545"), Decimal("0.000400000"))
    # A record at a different resolution is a disagreement, not a rounding.
    assert not client_mod._costs_agree(
        Decimal("0.00033176545"), Decimal("0.000331765450")
    )


def test_costs_agree_unquantizable_amounts_read_as_disagreement_719():
    """Regression #719: _costs_agree raised decimal.InvalidOperation when
    a provider reported an amount too large to quantize to the record's
    9-decimal resolution under the default 28-digit context. Both
    operands are finite and non-negative, so the guards let them through
    and the quantize crashed the attestation path after journalling,
    permanently wedging recovery. An amount outside the comparable range
    is a disagreement (False), never a crash."""
    huge = Decimal("1E+30")
    assert client_mod._costs_agree(huge, huge) is False
    assert client_mod._costs_agree(Decimal("1E+1000"), Decimal("1E+1000")) is False
    # Controls: ordinary amounts still agree/disagree as before.
    assert client_mod._costs_agree(Decimal("0.00033176545"), Decimal("0.000331765"))
    assert not client_mod._costs_agree(Decimal("0.00033176545"), Decimal("0.000331766"))


def test_spend_attestation_settles_unquantizable_costs_as_disagreement_719():
    """Regression #719 at the attestation callsite: a response and
    record both reporting an absurd finite cost settle at the larger
    figure with the disagreement basis and invalid attestation, instead
    of raising InvalidOperation and retaining the reservation forever."""
    huge = Decimal("1E+30")
    cost, details = client_mod._openrouter_spend_attestation(
        inline_facts={
            "total_cost": huge,
            "provider_name": "ProviderX",
            "served_models": ["model-x-20260826"],
            "selected_model": "model-x-20260826",
            "inline_prompt_tokens": 10,
            "inline_completion_tokens": 20,
        },
        stats={
            "model": "model-x-20260826",
            "provider_name": "ProviderX",
            "total_cost": huge,
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
        generation_id="gen-test",
        content="[]",
        model="model-x",
        slug="ProviderX",
        max_prompt_tokens=1000,
        max_completion_tokens=100,
        served_model_names=("model-x", "model-x-20260826"),
        quantization="not-reported",
        price_policy_id="test:price-policy",
    )
    assert cost == huge
    assert details["cost_basis"] == "openrouter:cost-sources-disagree"
    assert details["attestation_valid"] is False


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


def test_a_negative_record_cost_is_ignored_not_a_disagreement():
    """#904: a generation record reporting a negative total_cost is not a
    cost at all — _record_cost rejects it, so the attestation rests on the
    response's own figures instead of flipping to a cost-sources-disagree
    refusal against a valid inline attestation."""
    negative_record = {
        "id": "gen-test",
        "model": "model-x-20260826",
        "provider_name": "ProviderX",
        "total_cost": Decimal("-0.001"),
        "tokens_prompt": 10,
        "tokens_completion": 20,
    }
    assert client_mod._record_cost(negative_record) is None
    assert client_mod._record_cost({"total_cost": "-0.001"}) is None
    assert client_mod._record_cost({"total_cost": "NaN"}) is None
    # Controls: zero and positive record amounts are real costs.
    assert client_mod._record_cost({"total_cost": Decimal("0")}) == Decimal("0")
    assert client_mod._record_cost({"total_cost": Decimal("0.0003")}) == Decimal(
        "0.0003"
    )

    inline_facts = {
        "total_cost": Decimal("0.0003"),
        "provider_name": "ProviderX",
        "served_models": ["model-x-20260826"],
        "inline_prompt_tokens": 10,
        "inline_completion_tokens": 20,
    }
    ignored = client_mod._openrouter_spend_attestation(
        inline_facts=inline_facts,
        stats=negative_record,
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
    assert ignored[0] == Decimal("0.0003")
    assert ignored[1]["attestation_valid"] is True
    assert ignored[1]["cost_basis"] == "openrouter:response-usage-cost"
    assert ignored[1]["actual_cost_usd"] == "0.0003"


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
    assert (
        attempt["details"]["cost_basis"] == "openrouter:generation-record-actual-cost"
    )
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
    # #2265: a distinct request sharing this job budget (different
    # messages, like the verify pass) skips the settled answer that
    # belongs to another request and reserves a fresh attempt instead of
    # failing reuse with "different request".
    assert (
        client_mod.chat(
            [{"role": "user", "content": "different"}], settings, "v5", budget=budget
        )
        == "[]"
    )
    assert seen["calls"] == 2
    assert len(store.spend_attempts(job.job_id)) == 2
    # The original request still reuses its own settled answer (not the
    # newer different-request answer) without another send.
    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "[]"
    )
    assert seen["calls"] == 2
    changed_limit = ReviewBudget(
        ledger=store, job_id=job.job_id, max_completion_tokens=200
    )
    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=changed_limit
        )
        == "[]"
    )
    assert seen["calls"] == 3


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
            return [
                {"state": "reserved", "attempt_id": "attempt-1", "details": identity}
            ]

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
            (route,),
            [{"role": "user", "content": "hi"}],
            "v1",
            "medium",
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
    monkeypatch.setattr(client_mod.time, "sleep", lambda _seconds: None)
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

    with pytest.raises(SpendAttemptUnsettled, match=rf"status={status}\b") as exc_info:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    assert exc_info.value.status_code == status
    assert "synthetic failure" not in str(exc_info.value)
    assert "synthetic failure" not in "".join(
        traceback.format_exception(exc_info.value)
    )

    if status == 500:
        # An upstream 5xx is a server error, most likely unbilled:
        # release the reservation and retry up to the route cap.
        assert len(sends) == client_mod.MAX_ATTEMPTS
        assert exc_info.value.recoverable is True
        assert exc_info.value.not_sent_proof is not None
        assert "server-error" in exc_info.value.not_sent_proof
        assert store.spend_state(job.job_id)["reserved_usd"] == "0"
    else:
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
            429,
            request=request,
            headers={"Retry-After": "60"},
            json={"error": {"message": "synthetic rate limit"}},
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

    with pytest.raises(SpendAttemptUnsettled, match=r"status=429\b") as exc_info:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )
    assert exc_info.value.status_code == 429
    assert exc_info.value.recoverable is True
    assert exc_info.value.not_sent_proof is not None
    assert exc_info.value.retry_after_s == 60.0
    assert "synthetic rate limit" not in str(exc_info.value)

    state = store.spend_state(job.job_id)
    assert state["reserved_usd"] == "0"
    attempts = store.spend_attempts(job.job_id)
    assert attempts[-1]["state"] == "not_sent"
    assert attempts[-1]["actual_usd"] == "0"
    assert "not_sent_proof" in attempts[-1]["details"]
    assert attempts[-1]["details"]["not_sent_proof"] == (exc_info.value.not_sent_proof)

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

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )
        == "[]"
    )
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

    with pytest.raises(SpendAttemptUnsettled, match=r"status=402\b") as exc_402:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget2
        )
    assert exc_402.value.recoverable is False
    assert exc_402.value.not_sent_proof is None
    assert store2.spend_state(job2.job_id)["reserved_usd"] == "0.001200"
    assert store2.spend_attempts(job2.job_id)[-1]["state"] == "reserved"


def test_budgeted_zero_bound_local_502_releases_and_retries_to_cap(
    tmp_path, monkeypatch
):
    """Regression #2287 (live: Olympus #888/#861 heads blocked
    2026-12-17 while the local proxy flapped 502s): a $0-bound local
    route releases its reservation on ANY send failure and retries up
    to its configurable attempt cap. Settlement can only ever account
    $0, so retaining the reservation buys no money protection — it just
    strands the job `blocked` instead of `retry_later`."""
    monkeypatch.chdir(tmp_path)
    sleeps = []
    monkeypatch.setattr(
        client_mod.time, "sleep", lambda seconds: sleeps.append(seconds)
    )
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-zero-bound-502",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=1,
        head_sha="f" * 40,
        installation_id=1,
        prompt_version="v15",
    )
    store.set_review_budget(job.job_id, "0.50")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="local",
        base_url="http://localhost:3001/v1",
        api_key="local-key",
        models=("auto",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key="local-key",
        model="auto",
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
        local_retry_enabled=True,
        local_retry_attempts=3,
    )

    def respond_502(request):
        return httpx2.Response(
            502, request=request, json={"error": {"message": "synthetic bad gateway"}}
        )

    real_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: real_client(
            transport=httpx2.MockTransport(respond_502), **kwargs
        ),
    )

    with pytest.raises(SpendAttemptUnsettled, match=r"status=502\b") as exc_info:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v15", budget=budget
        )
    assert exc_info.value.status_code == 502
    assert exc_info.value.recoverable is True
    assert exc_info.value.not_sent_proof is not None
    assert "server-error" in exc_info.value.not_sent_proof
    assert "zero-bound" in exc_info.value.not_sent_proof
    assert "synthetic bad gateway" not in str(exc_info.value)

    assert len(sleeps) == 2
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"
    attempts = store.spend_attempts(job.job_id)
    assert len(attempts) == 3
    assert all(attempt["state"] == "not_sent" for attempt in attempts)
    assert all(attempt["actual_usd"] == "0" for attempt in attempts)
    assert attempts[-1]["details"]["not_sent_proof"] == (exc_info.value.not_sent_proof)


def test_budgeted_zero_bound_failed_release_carries_no_proof(tmp_path, monkeypatch):
    """#2287 review: if the best-effort release fails the attempt is still
    reserved, so the failure must NOT carry not_sent_proof — a proof with
    a reserved attempt makes the chain fall through as provably-not-sent
    while the worker still sees a reserved attempt and forces
    recoverable=False (the blocked head this fix removes)."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-zero-bound-release-failure",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=1,
        head_sha="f" * 40,
        installation_id=1,
        prompt_version="v15",
    )
    store.set_review_budget(job.job_id, "0.50")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="local",
        base_url="http://localhost:3001/v1",
        api_key="local-key",
        models=("auto",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key="local-key",
        model="auto",
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )

    def respond_502(request):
        return httpx2.Response(
            502, request=request, json={"error": {"message": "synthetic bad gateway"}}
        )

    real_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: real_client(
            transport=httpx2.MockTransport(respond_502), **kwargs
        ),
    )

    # The release fails: only the provably-not-sent branch calls it.
    def failing_release(self, *args, **kwargs):
        raise OSError("ledger locked")

    monkeypatch.setattr(ReviewBudget, "release", failing_release)

    with pytest.raises(SpendAttemptUnsettled, match=r"status=502\b") as exc_info:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v15", budget=budget
        )
    assert exc_info.value.not_sent_proof is None
    assert "reservation retained" in str(exc_info.value)
    # The attempt is still reserved: nothing fell through as sent-proof.
    attempts = store.spend_attempts(job.job_id)
    assert attempts[-1]["state"] == "reserved"


def test_budgeted_zero_bound_502_falls_through_to_the_next_route(tmp_path, monkeypatch):
    """#2287 chain leg: a proof-bearing $0-bound 502 from the local
    route releases the reservation and retries up to the configured
    local cap before falling through to the next route."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="zero-bound-fallthrough",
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
            provider="local",
            base_url="http://localhost:3001/v1",
            api_key="key",
            models=("bad-model",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key2",
            models=("good-model",),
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
        local_retry_enabled=True,
        local_retry_attempts=3,
    )
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda _base, models, *_a, **_kw: ("good-model", "GoodProvider", 0.000001),
    )
    monkeypatch.setattr(
        client_mod.providers, "direct_cost_bounds", lambda *_a, **_kw: _bound()
    )
    monkeypatch.setattr(client_mod.batch, "reconcile", lambda *a, **k: None)
    calls = []
    sleeps = []

    def fake_budgeted_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        if route.provider == "local":
            raise SpendAttemptUnsettled(
                "not sent",
                recoverable=True,
                status_code=502,
                not_sent_proof="InternalServerError status=502 zero-bound",
            )
        return "good-answer"

    monkeypatch.setattr(client_mod, "_call_budgeted_route", fake_budgeted_route)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: sleeps.append(s))

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "good-answer"
    )
    assert calls == [
        (0, "bad-model", "local"),
        (0, "bad-model", "local"),
        (0, "bad-model", "local"),
        (1, "good-model", "GoodProvider"),
    ]
    assert len(sleeps) == 2


def test_budgeted_local_transport_error_retries_to_cap_then_falls_through(
    tmp_path, monkeypatch
):
    """A local route retries any non-deterministic released failure,
    including a transport error with no HTTP status, up to its cap."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="local-transport-retry",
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
            provider="local",
            base_url="http://localhost:3001/v1",
            api_key="key",
            models=("local-model",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key2",
            models=("good-model",),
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
        local_retry_enabled=True,
        local_retry_attempts=2,
    )
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda _base, models, *_a, **_kw: (models[0], "ProviderX", 0.000001),
    )
    monkeypatch.setattr(
        client_mod.providers, "direct_cost_bounds", lambda *_a, **_kw: _bound()
    )
    monkeypatch.setattr(client_mod.batch, "reconcile", lambda *a, **k: None)
    calls = []
    sleeps = []

    def fake_budgeted_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        if route.provider == "local":
            raise SpendAttemptUnsettled(
                "not sent",
                recoverable=True,
                status_code=None,
                not_sent_proof="TimeoutError zero-bound",
            )
        return "good-answer"

    monkeypatch.setattr(client_mod, "_call_budgeted_route", fake_budgeted_route)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: sleeps.append(s))

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "good-answer"
    )
    assert calls == [
        (0, "local-model", "local"),
        (0, "local-model", "local"),
        (1, "good-model", "ProviderX"),
    ]
    assert len(sleeps) == 1


def test_budgeted_server_error_retries_any_provider_to_cap_then_falls_through(
    tmp_path, monkeypatch
):
    """Any provider retries an upstream 5xx up to the route cap before
    falling through to a healthy route."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="server-error-retry",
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
            models=("bad-model",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key2",
            models=("good-model",),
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
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 3)
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda _base, models, *_a, **_kw: (models[0], "ProviderX", 0.000001),
    )
    monkeypatch.setattr(client_mod.batch, "reconcile", lambda *a, **k: None)
    calls = []
    sleeps = []

    def fake_budgeted_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        if route_index == 0:
            raise SpendAttemptUnsettled(
                "not sent",
                recoverable=True,
                status_code=502,
                not_sent_proof="InternalServerError status=502 server-error",
            )
        return "good-answer"

    monkeypatch.setattr(client_mod, "_call_budgeted_route", fake_budgeted_route)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: sleeps.append(s))

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "good-answer"
    )
    assert calls == [
        (0, "bad-model", "ProviderX"),
        (0, "bad-model", "ProviderX"),
        (0, "bad-model", "ProviderX"),
        (1, "good-model", "ProviderX"),
    ]
    assert len(sleeps) == 2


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
                        "message": {"role": "assistant", "content": '[{"path":'},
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

    with pytest.raises(
        SpendAttemptUnsettled, match="truncated at max_completion_tokens"
    ):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )
    state = store.spend_attempts(job.job_id)[-1]
    assert state["state"] == "settled"
    assert state["actual_usd"] != "0"
    # Regression #994: attestation must fold in truncation so recovery
    # cannot resurrect the refused partial answer on a retry.
    assert state["details"]["attestation_valid"] is False
    with pytest.raises(SpendAttemptUnsettled):
        budget.cached_response()


def test_budgeted_content_filter_settles_spend_and_refuses_1588(tmp_path, monkeypatch):
    """Regression #1588: a budgeted finish_reason=content_filter refusal
    settled with attestation_valid=True and was reusable from the ledger.
    It must settle the billed spend, mark the answer unusable, and refuse."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery-filter.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-filter",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=4,
        head_sha="d" * 40,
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
            "id": "gen-filter",
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": "0.0000005",
            "tokens_prompt": 10,
            "tokens_completion": 20,
            "native_tokens_prompt": 10,
            "native_tokens_completion": 20,
        },
    )

    def respond_filtered(request):
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "gen-filter",
                "model": "model-x",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "partial refusal",
                        },
                        "finish_reason": "content_filter",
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
            transport=cast(Any, httpx2.MockTransport(respond_filtered)), **kwargs
        ),
    )

    with pytest.raises(SpendAttemptUnsettled, match="content_filter"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )
    state = store.spend_attempts(job.job_id)[-1]
    assert state["state"] == "settled"
    assert state["actual_usd"] != "0"
    assert state["details"]["attestation_valid"] is False
    with pytest.raises(SpendAttemptUnsettled):
        budget.cached_response()


@pytest.mark.parametrize("content", ["", " \n\t "])
def test_budgeted_empty_completion_settles_spend_and_refuses_1539(
    tmp_path, monkeypatch, content
):
    """Regression #1539: an empty/whitespace budgeted completion settled
    with attestation_valid=True and was reusable from the ledger. It must
    settle the billed spend, mark the answer unusable, and refuse it."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery-empty.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-empty",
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
            "id": "gen-empty",
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": "0.0000005",
            "tokens_prompt": 10,
            "tokens_completion": 100,
            "native_tokens_prompt": 10,
            "native_tokens_completion": 100,
        },
    )

    def respond_empty(request):
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "gen-empty",
                "model": "model-x",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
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
            transport=cast(Any, httpx2.MockTransport(respond_empty)), **kwargs
        ),
    )

    with pytest.raises(SpendAttemptUnsettled, match="completion is empty"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )
    state = store.spend_attempts(job.job_id)[-1]
    assert state["state"] == "settled"
    assert state["actual_usd"] != "0"
    assert state["details"]["attestation_valid"] is False
    assert state["details"]["truncated"] is True
    with pytest.raises(SpendAttemptUnsettled):
        budget.cached_response()


def test_budgeted_length_truncation_not_served_on_retry(tmp_path, monkeypatch):
    """Second chat() after a settled length-truncation must refuse, not
    return the truncated content from the ledger (#994)."""
    # Reuse the harness above by calling chat twice; second call's
    # recovery path goes through cached_response which must refuse.
    # Implemented inline: settle a truncated attempt, then assert
    # budget.cached_response() is None (covered above) and that
    # _recover_budgeted_response raises rather than returns content.
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery-trunc2.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-trunc2",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=4,
        head_sha="d" * 40,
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
        client_mod.providers, "openrouter_inline_spend_facts", lambda *a, **kw: {}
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

    def respond(request):
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "gen-trunc",
                "model": "model-x",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '[{"path":'},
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
        lambda **kw: default_client(
            transport=cast(Any, httpx2.MockTransport(respond)), **kw
        ),
    )
    with pytest.raises(SpendAttemptUnsettled):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )
    # Retry: must not return '[{"path":' from the settled ledger.
    with pytest.raises(SpendAttemptUnsettled):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )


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

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v6", budget=budget
        )
        == "[]"
    )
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
            "0.001",
            "0",
            completion_limit_parameter="max_tokens",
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


def test_budgeted_local_auto_route_attests_concrete_served_model(tmp_path, monkeypatch):
    """Regression #1903 (live #1894/#1895): the local fallback route
    requests the placeholder model "auto"; a real local endpoint
    (LibrePool/Ollama/vLLM) reports the concrete model it served.
    The budgeted attestation must accept that report — equality with
    "auto" can never hold, so every local-fallback delivery review
    settled unattested and blocked permanently. RED on base: chat()
    raises SpendAttemptUnsettled(recoverable=False) after settling
    attestation_valid=False."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v15",
    )
    store.set_review_budget(job.job_id, "0.50")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="local",
        base_url="http://localhost:3001/v1",
        api_key="local-key",
        models=("auto",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key="local-key",
        model="auto",
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
    )

    def respond(request):
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-local-1",
                "model": "meta/muse-ember-1.1:free",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "REVIEW-OK"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
            request=request,
        )

    real_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: real_client(transport=httpx2.MockTransport(respond), **kwargs),
    )

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v15", budget=budget
        )
        == "REVIEW-OK"
    )
    attempts = store.spend_attempts(job.job_id)
    assert [a["state"] for a in attempts] == ["settled"]
    assert attempts[0]["details"]["attestation_valid"] is True
    assert attempts[0]["details"]["model"] == "meta/muse-ember-1.1:free"
    assert attempts[0]["details"]["requested_model"] == "auto"


def test_budgeted_fallback_resolves_own_model_and_slug_per_route(tmp_path, monkeypatch):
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

    def fake_budgeted_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route.provider, model, slug))
        if route.provider == "openrouter":
            raise SpendAttemptUnsettled(
                "not sent",
                status_code=404,
                not_sent_proof="proof-404",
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
        # #841: bool/negative/float counts are rejected by
        # _usage_token_count (-> None) and take the same
        # settle-at-maximum branch as missing usage. Without the
        # guard arms these pass through: negative/bool counts raise
        # in upper_charge and strand the reservation forever, and a
        # float silently settles an unattested response.
        pytest.param(
            types.SimpleNamespace(prompt_tokens=-1, completion_tokens=50),
            False,
            id="neg-prompt",
        ),
        pytest.param(
            types.SimpleNamespace(prompt_tokens=100, completion_tokens=-1),
            False,
            id="neg-completion",
        ),
        pytest.param(
            types.SimpleNamespace(prompt_tokens=True, completion_tokens=50),
            False,
            id="bool-prompt",
        ),
        pytest.param(
            types.SimpleNamespace(prompt_tokens=100, completion_tokens=False),
            False,
            id="bool-completion",
        ),
        pytest.param(
            types.SimpleNamespace(prompt_tokens=100.7, completion_tokens=50),
            False,
            id="float-prompt",
        ),
        pytest.param(
            types.SimpleNamespace(prompt_tokens=100, completion_tokens=50.5),
            False,
            id="float-completion",
        ),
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
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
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

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
        == "[]"
    )
    assert len(calls) == 1
    assert calls[0]["max_completion_tokens"] == 1024
    assert "temperature" not in calls[0]
    assert calls[0]["reasoning_effort"] == "medium"
    assert "extra_body" not in calls[0]
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"
    assert Decimal(store.spend_state(job.job_id)["charged_usd"]) == Decimal("0.000035")


def test_safe_provider_error_context_filters_dirty_fields():
    """Regression #840: providers control their error payloads, so
    type/code/param are only exposed when bounded ASCII identifiers.
    The context string lands in logs and persisted not_sent_proof;
    replacing the filter with a bare isinstance check kept the
    suite green while embedding newlines and 200-char runs verbatim."""
    from engine.client import _safe_provider_error_context

    class FakeErr(Exception):
        status_code = 429
        type = "bad\nFAKE LOG LINE"
        code = "x" * 200
        param = "ok-param"

    assert _safe_provider_error_context(FakeErr("secret message")) == (
        "FakeErr status=429 param=ok-param"
    )

    class CleanErr(Exception):
        status_code = 402
        type = "invalid_request_error"
        code = "rate_limit_exceeded"
        param = "ok-param"

    assert _safe_provider_error_context(CleanErr("402 Payment Required")) == (
        "CleanErr status=402 type=invalid_request_error "
        "code=rate_limit_exceeded param=ok-param"
    )
    for dirty in (
        "has space",
        "café",
        "",
        "x" * 81,
        "a/b",
        "a:b",
        "tab\tchar",
        429,
        None,
    ):

        class DirtyErr(Exception):
            status_code = 429
            type = dirty
            code = dirty
            param = dirty

        rendered = _safe_provider_error_context(DirtyErr("boom"))
        assert rendered == "DirtyErr status=429", (dirty, rendered)
        assert "\n" not in rendered
    for bad_status in (True, False, 99, 600, 999, "429", None, 429.0):

        class BadStatusErr(Exception):
            status_code = bad_status

        assert _safe_provider_error_context(BadStatusErr("boom")) == "BadStatusErr", (
            bad_status
        )

    # Boundary values are kept: exactly 80 chars, dot/underscore/dash.
    class BoundaryErr(Exception):
        status_code = 100
        type = "a" * 80
        code = "v1.2_err-x"
        param = "p"

    assert _safe_provider_error_context(BoundaryErr("boom")) == (
        "BoundaryErr status=100 type=" + "a" * 80 + " code=v1.2_err-x param=p"
    )

    class TopStatusErr(Exception):
        status_code = 599

    assert (
        _safe_provider_error_context(TopStatusErr("boom")) == "TopStatusErr status=599"
    )


def test_usage_token_count_rejects_bool_negative_and_nonint():
    """Regression #841: _usage_token_count is the single sanitizer
    between provider-reported usage and upper_charge pricing.
    bool (an int subclass), negatives, floats, strings, and missing
    keys must all map to None so the caller settles at the
    reservation bound instead of pricing garbage — deleting the
    bool/<0 arms kept the suite green while stranding reservations."""
    from engine.client import _usage_token_count

    assert _usage_token_count({"prompt_tokens": 100}, "prompt_tokens") == 100
    assert _usage_token_count({"prompt_tokens": 0}, "prompt_tokens") == 0
    for bad in (-1, -5, True, False, 100.7, 0.0, "100", None):
        assert _usage_token_count({"prompt_tokens": bad}, "prompt_tokens") is None, bad
        assert (
            _usage_token_count({"completion_tokens": bad}, "completion_tokens") is None
        ), bad
    assert _usage_token_count({}, "prompt_tokens") is None
    assert _usage_token_count(None, "prompt_tokens") is None
    assert (
        _usage_token_count(types.SimpleNamespace(prompt_tokens=7), "prompt_tokens") == 7
    )
    assert (
        _usage_token_count(types.SimpleNamespace(prompt_tokens=-7), "prompt_tokens")
        is None
    )


@pytest.mark.parametrize(
    "row",
    [
        {},
        {"state": "settled"},
        {"details": {}},
        {"state": None, "details": {}},
        {"state": 123, "details": {}},
        None,
        "garbage",
        42,
        {"state": "unknown", "details": {}},
        {"state": "nonsense", "details": {}},
    ],
    ids=[
        "empty-dict",
        "missing-details",
        "missing-state",
        "none-state",
        "int-state",
        "none-row",
        "str-row",
        "int-row",
        "unknown-state",
        "nonsense-state",
    ],
)
def test_cached_response_fails_closed_on_malformed_attempt_rows_1283(row):
    """Regression #1283: non-dict/missing-key/unknown-state attempt rows
    must fail closed with SpendAttemptUnsettled(recoverable=False),
    never KeyError/TypeError or a fail-open None."""
    budget = ReviewBudget(
        ledger=_TwoAttemptLedger([row]),
        job_id="job-1",
        max_completion_tokens=100,
    )
    with pytest.raises(SpendAttemptUnsettled) as excinfo:
        budget.cached_response()
    assert excinfo.value.recoverable is False


def test_cached_response_not_sent_row_continues_to_older_answer_1283():
    """A well-formed not_sent attempt is provably unbilled: skip it and
    recover an older valid settled answer (or None if none exists)."""
    older = {
        "state": "settled",
        "details": {"attestation_valid": True, "response_content": "ok-answer"},
    }
    ledger = _TwoAttemptLedger(
        [
            older,
            {"state": "not_sent", "details": {}},
        ]
    )
    budget = ReviewBudget(ledger=ledger, job_id="job-1", max_completion_tokens=100)
    assert budget.cached_response() == "ok-answer"
    only_not_sent = ReviewBudget(
        ledger=_TwoAttemptLedger([{"state": "not_sent", "details": {}}]),
        job_id="job-1",
        max_completion_tokens=100,
    )
    assert only_not_sent.cached_response() is None


def test_review_budget_forwards_lease_token_260():
    """#260: the durable spend ledger fences spend on the worker's live
    lease, so ReviewBudget must forward its lease_token to reserve,
    record_response and settle, and carry it into split/ensemble child
    budgets (a dropped token would fence every worker spent attempt)."""
    calls = []

    class _Ledger:
        def reserve_attempt(
            self, job_id, attempt_id, amount, request_fingerprint=None, lease_token=None
        ):
            calls.append(("reserve", lease_token))
            return True

        def record_attempt_response(
            self, job_id, attempt_id, details, *, lease_token=None
        ):
            calls.append(("record", lease_token))
            return True

        def settle_attempt(
            self, job_id, attempt_id, actual, *, details, lease_token=None
        ):
            calls.append(("settle", lease_token))
            return True

    budget = ReviewBudget(
        ledger=_Ledger(),
        job_id="job-1",
        max_completion_tokens=100,
        lease_token="lease-tok",
    )
    assert budget.reserve("a", Decimal("0.01")) is True
    assert budget.record_response("a", {"generation_id": "g"}) is True
    assert budget.settle("a", Decimal("0.01"), details={}) is True
    assert calls == [
        ("reserve", "lease-tok"),
        ("record", "lease-tok"),
        ("settle", "lease-tok"),
    ]
    assert budget.for_batch(2).lease_token == "lease-tok"
    with pytest.raises(ValueError, match="lease_token"):
        ReviewBudget(
            ledger=_Ledger(), job_id="job-1", max_completion_tokens=100, lease_token=""
        )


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
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "[]"},
                        "finish_reason": "stop",
                    }
                ],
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

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
        == "[]"
    )
    assert len(request_bodies) == 1
    assert "temperature" not in request_bodies[0]
    assert request_bodies[0]["reasoning_effort"] == "medium"
    assert request_bodies[0]["max_completion_tokens"] == 1024


def test_budgeted_openai_completion_over_sent_limit_settles_at_reservation_168(
    tmp_path, monkeypatch
):
    """Regression #168: a direct provider reporting more completion tokens
    than the sent max_completion_tokens must take the unsettled-at-
    reservation-bound path (attestation invalid, settle at the reserved
    maximum, SpendAttemptUnsettled) instead of pricing upper_charge above
    the reservation and committing a breach. Mutation-verified: without
    the completion bound in the guard this raises SpendBreachError."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="openai-over-completion",
        payload_sha256="3" * 64,
        repo="owner/repo",
        number=11,
        head_sha="4" * 40,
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

    def respond(request):
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "chatcmpl-over-completion",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-6-luna",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "[]"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 2000,
                    "total_tokens": 2100,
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

    with pytest.raises(SpendAttemptUnsettled, match="safely settleable usage"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
    attempts = store.spend_attempts(job.job_id)
    assert [a["state"] for a in attempts] == ["settled"]
    details = attempts[0]["details"]
    assert details["attestation_valid"] is False
    assert details["cost_basis"] == client_mod.RESERVATION_MAXIMUM_COST_BASIS
    assert details["actual_cost_usd"] == attempts[0]["actual_usd"]


def test_sdk_response_cap_bounds_decoded_gzip_expansion(monkeypatch):
    """Regression #1493: the SDK path had no response-size cap, so a
    gzip-compressed completion expanded to 40M chars in memory before any
    parse. Drive the cap through the OpenAI SDK (not just the raw httpx
    client) so the send wrapper is exercised where the SDK calls it."""
    import gzip

    monkeypatch.setattr(client_mod, "MAX_SDK_RESPONSE_BYTES", 1024)
    huge_completion = {
        "id": "c1",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "a" * 4000},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    huge_json = json.dumps(huge_completion).encode()
    compressed = gzip.compress(huge_json)
    assert len(compressed) < 1024  # tiny on the wire, huge decoded

    calls = []

    def respond_huge(request):
        calls.append(request)
        return httpx2.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            content=compressed,
            request=request,
        )

    http_client = client_mod._cap_sdk_response_size(
        openai.DefaultHttpxClient(
            transport=httpx2.MockTransport(respond_huge), follow_redirects=False
        )
    )
    sdk = openai.OpenAI(
        api_key="test-key",
        base_url="https://example.test/v1",
        http_client=http_client,
        max_retries=0,
    )
    try:
        with pytest.raises(client_mod._ResponseTooLarge) as exc:
            sdk.chat.completions.create(
                model="m", messages=[{"role": "user", "content": "hi"}]
            )
        assert "byte cap" in str(exc.value)
        # The refusal is deterministic for the legacy retry loop (#2417).
        assert isinstance(exc.value, client_mod._DeterministicRefusal)
        assert len(calls) == 1
    finally:
        sdk.close()

    # A normal small gzipped completion still decodes and parses intact.
    small_completion = {
        "id": "c2",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    small_gz = gzip.compress(json.dumps(small_completion).encode())

    def respond_small(request):
        return httpx2.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            content=small_gz,
            request=request,
        )

    ok_client = client_mod._cap_sdk_response_size(
        openai.DefaultHttpxClient(
            transport=httpx2.MockTransport(respond_small), follow_redirects=False
        ),
        cap=1024,
    )
    ok_sdk = openai.OpenAI(
        api_key="test-key",
        base_url="https://example.test/v1",
        http_client=ok_client,
        max_retries=0,
    )
    try:
        result = ok_sdk.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}]
        )
        assert result.choices[0].message.content == "ok"
    finally:
        ok_sdk.close()


def test_sdk_response_cap_streaming_honors_stream_and_caps_decoded_bytes():
    """#1493 review: bounded_send must honor stream=True instead of
    buffering an SSE body; the decoded-byte cap applies as the caller
    consumes the stream."""
    import gzip

    huge = b'data: {"x":"' + b"a" * 4000 + b'"}\n\n'
    compressed = gzip.compress(huge)
    assert len(compressed) < 1024

    def respond_huge(request):
        return httpx2.Response(
            200,
            headers={
                "Content-Type": "text/event-stream",
                "Content-Encoding": "gzip",
            },
            content=compressed,
            request=request,
        )

    http_client = client_mod._cap_sdk_response_size(
        openai.DefaultHttpxClient(
            transport=httpx2.MockTransport(respond_huge), follow_redirects=False
        ),
        cap=1024,
    )
    request = http_client.build_request("GET", "https://example.test/v1/models")
    response = http_client.send(request, stream=True)
    try:
        # Streaming was preserved: the body is not pre-buffered into _content.
        assert not hasattr(response, "_content")
        # Decoded bytes are yielded, so the encoding header was stripped.
        assert "content-encoding" not in {name.lower() for name in response.headers}
        with pytest.raises(client_mod._ResponseTooLarge):
            list(response.iter_bytes())
    finally:
        response.close()
        http_client.close()

    # A small gzipped stream still yields its decoded bytes through the
    # stream wrapper without double-decoding.
    small = b'data: {"ok":true}\n\n'
    small_gz = gzip.compress(small)

    def respond_small(request):
        return httpx2.Response(
            200,
            headers={
                "Content-Type": "text/event-stream",
                "Content-Encoding": "gzip",
            },
            content=small_gz,
            request=request,
        )

    ok_client = client_mod._cap_sdk_response_size(
        openai.DefaultHttpxClient(
            transport=httpx2.MockTransport(respond_small), follow_redirects=False
        ),
        cap=1024,
    )
    ok_request = ok_client.build_request("GET", "https://example.test/v1/models")
    ok_response = ok_client.send(ok_request, stream=True)
    try:
        assert not hasattr(ok_response, "_content")
        assert b"".join(ok_response.iter_bytes()) == small
    finally:
        ok_response.close()
        ok_client.close()


def test_sdk_response_cap_ignores_clients_without_send():
    """Test stubs/FakeHTTPClient objects pass through untouched."""
    stub = types.SimpleNamespace(follow_redirects=False)
    assert client_mod._cap_sdk_response_size(stub) is stub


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
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ],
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
    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
        == "[]"
    )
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


@pytest.mark.parametrize(
    "provider,base_url,model,served_model",
    [
        ("local", "http://localhost:3000/v1", "auto", "served-local-model"),
        (
            "nous",
            "https://inference-api.nousresearch.com/v1",
            "stepfun/step-5-preview:free",
            "stepfun/step-5-preview:free",
        ),
    ],
)
def test_budgeted_direct_non_openai_recovers_journaled_usage_without_resending(
    tmp_path, monkeypatch, provider, base_url, model, served_model
):
    """Regression #166: crash recovery stranded reserved direct
    non-OpenAI attempts (local/NVIDIA/Nous) forever because only the
    OpenAI single-mode branch could reconcile a journalled usage
    identity. Generalize recovery through direct_cost_bounds."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id=f"direct-recovery-{provider}",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=8,
        head_sha="f" * 40,
        installation_id=1,
        prompt_version="v16",
    )
    store.set_review_budget(job.job_id, "0.10")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=1024)
    route = Route(
        provider=provider,
        base_url=base_url,
        api_key="test-key",
        models=(model,),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        reasoning="medium",
        routes=(route,),
        max_blended_rate=10.0,
    )
    sends = []

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

    class FakeCompletion:
        def create(self, **kwargs):
            sends.append(kwargs)
            return types.SimpleNamespace(
                id="chatcmpl-direct-recovery",
                model=served_model,
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="[]"),
                        finish_reason="stop",
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=50),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    monkeypatch.setattr(openai, "DefaultHttpxClient", FakeHTTPClient)
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    real_settle = ReviewBudget.settle

    class SimulatedCrash(BaseException):
        pass

    def crash_after_journal(self, *args, **kwargs):
        raise SimulatedCrash

    monkeypatch.setattr(ReviewBudget, "settle", crash_after_journal)
    with pytest.raises(SimulatedCrash):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v16", budget=budget
        )
    assert store.spend_attempts(job.job_id)[0]["state"] == "reserved"

    monkeypatch.setattr(ReviewBudget, "settle", real_settle)
    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v16", budget=budget
        )
        == "[]"
    )
    assert len(sends) == 1
    attempt = store.spend_attempts(job.job_id)[0]
    assert attempt["state"] == "settled"
    assert attempt["details"]["attestation_valid"] is True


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

    # #168: completion_tokens above the sent max_completion_tokens now
    # takes the unsettled-at-reservation-bound path, so trigger the
    # breach with in-bound usage priced above a deliberately tiny
    # reservation (high prompt rate, reserve_prompt_tokens=1).
    monkeypatch.setattr(
        client_mod.providers,
        "direct_cost_bounds",
        lambda *a, **kw: _bound(
            prompt="0.0000001",
            completion="0",
            max_prompt_tokens=1000,
            reserve_prompt_tokens=1,
        ),
    )

    class FakeCompletion:
        def create(self, **kwargs):
            # Usage priced above the (tiny) reservation bound: the
            # settle commits a breach and raises.
            return types.SimpleNamespace(
                id="chatcmpl-breach",
                model="gpt-6-luna",
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ],
                usage=types.SimpleNamespace(
                    prompt_tokens=900,
                    completion_tokens=1,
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


def test_chat_route_fallback_does_not_swallow_spend_breach_668(tmp_path, monkeypatch):
    """Regression #668: a SpendBreachError from one route fell into
    chat()'s generic next-route handler, reclassifying the terminal
    breach and trying another route (second billed spend). It must
    propagate immediately."""
    monkeypatch.chdir(tmp_path)
    r1 = Route(
        provider="one",
        base_url="https://one.example/v1",
        models=("m1",),
        api_key="k",
    )
    r2 = Route(
        provider="two",
        base_url="https://two.example/v1",
        models=("m2",),
        api_key="k",
    )
    settings = Settings(
        base_url=r1.base_url,
        api_key="k",
        model="m1",
        min_confidence=0.5,
        allow_nits=False,
        routes=(r1, r2),
    )
    monkeypatch.setattr(
        client_mod,
        "_resolve_target",
        lambda route, messages, budget: (route.models[0], "slug", None),
    )
    monkeypatch.setattr(client_mod, "_pin_slug", lambda *a, **k: "")
    calls = []

    def fake_call_route(route, *args, **kwargs):
        calls.append(route.provider)
        if route.provider == "one":
            raise SpendBreachError("settlement committed a breach")
        return "SHOULD NOT RUN"

    monkeypatch.setattr(client_mod, "_call_route", fake_call_route)
    with pytest.raises(SpendBreachError):
        client_mod.chat([{"role": "user", "content": "hi"}], settings, "v16")
    assert calls == ["one"]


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

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )
        == "[]"
    )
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

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v7", budget=budget
        )
        == "[]"
    )
    attempts = store.spend_attempts(job.job_id)
    # The bad route burns its retries (each released as not_sent),
    # then the good route settles — recovery is never wedged.
    assert attempts[-1]["state"] == "settled"
    assert all(a["state"] == "not_sent" for a in attempts[:-1])
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_legacy_journal_fallback_accepts_suffixed_and_unsuffixed_canonical(monkeypatch):
    """#1006: for a `:free` model the live canonical_slug drops the
    `:free` suffix the served model carries
    (`meta/muse-ember-1.1-20261208:free`), so the legacy-journal
    fallback attested valid records invalid. Accept both forms."""
    monkeypatch.setattr(
        client_mod.providers,
        "canonical_model_slug",
        lambda base_url, model, api_key: "meta/muse-ember-1.1-20261208",
    )
    names = client_mod._journalled_served_model_names(
        {}, "https://openrouter.ai/api/v1", "k", "meta/muse-ember-1.1:free"
    )
    assert names == (
        "meta/muse-ember-1.1-20261208",
        "meta/muse-ember-1.1-20261208:free",
    )


def test_legacy_journal_fallback_no_duplicate_when_canonical_carries_suffix(
    monkeypatch,
):
    monkeypatch.setattr(
        client_mod.providers,
        "canonical_model_slug",
        lambda base_url, model, api_key: "m/x-20260826:free",
    )
    names = client_mod._journalled_served_model_names(
        {}, "https://openrouter.ai/api/v1", "k", "m/x:free"
    )
    assert names == ("m/x-20260826:free", "m/x-20260826")
    # Plain (unvarianted) request keeps the single canonical name.
    monkeypatch.setattr(
        client_mod.providers,
        "canonical_model_slug",
        lambda base_url, model, api_key: "m/x-20260826",
    )
    assert client_mod._journalled_served_model_names(
        {}, "https://openrouter.ai/api/v1", "k", "m/x"
    ) == ("m/x-20260826",)


@pytest.mark.parametrize(
    "missing",
    [
        pytest.param("prompt_tokens", id="missing-prompt"),
        pytest.param("completion_tokens", id="missing-completion"),
    ],
)
def test_budgeted_openai_recovers_missing_usage_max_basis_journal(
    tmp_path, monkeypatch, missing
):
    """Regression #1035: a direct-OpenAI journal written with the
    reservation-maximum basis BECAUSE usage was missing (interrupted
    before its settle landed) must recover: recovery settles at the
    journalled maximum (bounded by the durable reservation) and
    refuses the review — instead of rejecting the journal for its
    missing token count and stranding the attempt reserved forever.
    Each missing count is exercised independently."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id=f"openai-recovery-maxbasis-{missing}",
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
    usage = types.SimpleNamespace(prompt_tokens=100, completion_tokens=50)
    setattr(usage, missing, None)

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

    class FakeCompletion:
        def create(self, **kwargs):
            sends.append(kwargs)
            return types.SimpleNamespace(
                id="chatcmpl-openai-maxbasis",
                model="gpt-6-luna",
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ],
                usage=usage,
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    monkeypatch.setattr(openai, "DefaultHttpxClient", FakeHTTPClient)
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    real_settle = store.settle_attempt
    settle_calls = []

    def fail_first_settle(attempt_id, amount, *, details=None):
        # The live path journals the max-basis response, then settles;
        # interrupt exactly there so recovery must do the settling.
        settle_calls.append(amount)
        raise OSError("simulated interruption after response journal")

    monkeypatch.setattr(store, "settle_attempt", fail_first_settle)
    with pytest.raises(SpendAttemptUnsettled):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
    attempt = store.spend_attempts(job.job_id)[0]
    assert attempt["state"] == "reserved"
    assert attempt["details"]["cost_basis"] == (
        client_mod.RESERVATION_MAXIMUM_COST_BASIS
    )
    assert attempt["details"]["attestation_valid"] is False
    assert attempt["details"][missing] is None
    journalled_maximum = Decimal(attempt["details"]["actual_cost_usd"])
    assert journalled_maximum <= Decimal(attempt["reserved_usd"])

    monkeypatch.setattr(store, "settle_attempt", real_settle)
    with pytest.raises(SpendAttemptUnsettled):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
    assert len(sends) == 1  # recovery never resends
    settled = store.spend_attempts(job.job_id)[0]
    assert settled["state"] == "settled"
    assert Decimal(settled["actual_usd"]) == journalled_maximum
    assert settled["details"]["attestation_valid"] is False
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_budgeted_openai_recovers_truncated_journal_at_usage_charge_and_refuses(
    tmp_path, monkeypatch
):
    """Regression #1033: a direct-OpenAI journal written length-
    truncated (crash between journalling and settlement) must recover
    by settling at its usage charge and REFUSING the partial content —
    mirroring the OpenRouter branch — instead of returning it as a
    review. The journal-stage validity fix is asserted too."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="openai-recovery-truncated",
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
                id="chatcmpl-openai-trunc",
                model="gpt-6-luna",
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="partial"),
                        finish_reason="length",
                    )
                ],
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

    def fail_first_settle(*args, **kwargs):
        raise OSError("simulated interruption after response journal")

    monkeypatch.setattr(store, "settle_attempt", fail_first_settle)
    with pytest.raises(SpendAttemptUnsettled):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
    attempt = store.spend_attempts(job.job_id)[0]
    assert attempt["state"] == "reserved"
    assert attempt["details"]["truncated"] is True
    # Journal-stage fix: validity already excludes the truncated answer.
    assert attempt["details"]["attestation_valid"] is False

    # Simulate a pre-fix journal (validity folded only at settle time).
    import json as _json

    conn = store._connect()
    try:
        current = conn.execute(
            "SELECT details_json FROM spend_attempts WHERE attempt_id=?",
            (attempt["attempt_id"],),
        ).fetchone()[0]
        legacy = _json.loads(current)
        legacy["attestation_valid"] = True
        conn.execute(
            "UPDATE spend_attempts SET details_json=? WHERE attempt_id=?",
            (_json.dumps(legacy, sort_keys=True), attempt["attempt_id"]),
        )
        conn.commit()
    finally:
        conn.close()

    monkeypatch.setattr(store, "settle_attempt", real_settle)
    with pytest.raises(SpendAttemptUnsettled, match="attestation"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
    assert len(sends) == 1  # recovery never resends
    settled = store.spend_attempts(job.job_id)[0]
    assert settled["state"] == "settled"
    # Settlement still charges the journalled usage; the review is refused.
    assert Decimal(settled["actual_usd"]) == Decimal(
        attempt["details"]["actual_cost_usd"]
    )
    assert settled["details"]["attestation_valid"] is False
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_review_budget_rejects_empty_job_id():
    """#907: ReviewBudget refuses an empty/non-string job_id at
    construction instead of deferring failure to opaque ledger
    behavior at reserve time."""
    for bad in ("", None, 5, b"x"):
        with pytest.raises(ValueError, match="job_id is required"):
            ReviewBudget(ledger=object(), job_id=bad, max_completion_tokens=100)
    # Control: a real job id constructs.
    assert (
        ReviewBudget(ledger=object(), job_id="job-1", max_completion_tokens=100).job_id
        == "job-1"
    )


def test_budgeted_openai_route_over_bound_prompt_usage_settles_at_reservation_maximum(
    tmp_path, monkeypatch
):
    """#894: a direct-OpenAI response whose prompt usage exceeds the
    priced bound takes the settle-at-reservation-maximum branch
    (prompt_tokens > bounds.max_prompt_tokens) instead of falling
    through to upper_charge, which would raise and strand the
    reservation forever."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="openai-over-bound-1",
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
    calls = []

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

    class FakeCompletion:
        def create(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(
                id="chatcmpl-openai-over-bound",
                model="gpt-6-luna",
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ],
                usage=types.SimpleNamespace(prompt_tokens=999999, completion_tokens=50),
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

    with pytest.raises(SpendAttemptUnsettled, match="usage"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            settings,
            "openai-v1",
            budget=budget,
        )
    # Settled at the reservation maximum, not stranded reserved: the
    # money is accounted for and the review is refused.
    attempt = store.spend_attempts(job.job_id)[0]
    assert attempt["state"] == "settled"
    assert attempt["details"]["attestation_valid"] is False
    assert attempt["details"]["cost_basis"] == client_mod.RESERVATION_MAXIMUM_COST_BASIS
    assert Decimal(attempt["actual_usd"]) > 0
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"
    # The settled-but-unattested response must never be resent.
    with pytest.raises(SpendAttemptUnsettled):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            settings,
            "openai-v1",
            budget=budget,
        )
    assert len(calls) == 1


def test_review_budget_refuses_non_finite_or_non_positive_rpc_cap():
    """#896: ReviewBudget refuses a non-finite or non-positive
    max_rpc_cost_usd at construction; an infinite cap would silently
    disable the per-RPC ceiling in reserve()."""
    for bad in (
        Decimal("Infinity"),
        Decimal("NaN"),
        Decimal("-Infinity"),
        Decimal("0"),
        Decimal("-1"),
    ):
        with pytest.raises(
            ValueError, match="max_rpc_cost_usd must be a finite positive amount"
        ):
            ReviewBudget(
                ledger=object(),
                job_id="job-1",
                max_completion_tokens=100,
                max_rpc_cost_usd=bad,
            )
    # Controls: a finite positive cap constructs (and is normalised to
    # Decimal); no cap constructs with max_rpc_cost_usd None.
    capped = ReviewBudget(
        ledger=object(),
        job_id="job-1",
        max_completion_tokens=100,
        max_rpc_cost_usd=Decimal("0.5"),
    )
    assert capped.max_rpc_cost_usd == Decimal("0.5")
    uncapped = ReviewBudget(ledger=object(), job_id="job-1", max_completion_tokens=100)
    assert uncapped.max_rpc_cost_usd is None


def test_review_budget_reserve_refuses_non_finite_or_negative_maximum_charge():
    """#897: ReviewBudget.reserve refuses a negative or non-finite
    maximum_charge instead of sending it to the ledger as a
    reservation."""

    class _StubLedger:
        def __init__(self):
            self.calls: list[Decimal] = []

        def reserve_attempt(self, job_id, attempt_id, amount, request_fingerprint=None):
            self.calls.append(amount)
            return True

    ledger = _StubLedger()
    budget = ReviewBudget(ledger=ledger, job_id="job-1", max_completion_tokens=100)
    for bad in (
        Decimal("-1"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ):
        with pytest.raises(
            ValueError, match="maximum_charge must be a finite non-negative amount"
        ):
            budget.reserve("attempt-1", bad)
    assert ledger.calls == []
    # Control: a finite non-negative charge still reserves.
    assert budget.reserve("attempt-2", Decimal("0")) is True
    assert budget.reserve("attempt-3", Decimal("1.5")) is True
    assert ledger.calls == [Decimal("0"), Decimal("1.5")]


def test_review_budget_settle_refuses_non_finite_or_negative_charge_1282():
    """Regression #1282: ReviewBudget.settle validates actual_charge like
    reserve (finite, non-negative, numeric) before touching the ledger;
    NaN/Infinity/negative/non-numeric/bool charges raise ValueError and
    settle_attempt is never called."""

    class _StubLedger:
        def __init__(self):
            self.calls: list[Decimal] = []

        def settle_attempt(self, job_id, attempt_id, actual_usd, *, details):
            self.calls.append(actual_usd)
            return True

    ledger = _StubLedger()
    budget = ReviewBudget(ledger=ledger, job_id="job-1", max_completion_tokens=100)
    for bad in (
        Decimal("-5"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        float("nan"),
        float("inf"),
        -1,
        -0.5,
        "abc",
        None,
        True,
        False,
    ):
        with pytest.raises(
            ValueError, match="actual_charge must be a finite non-negative amount"
        ):
            budget.settle("attempt-1", bad, details={})
    assert ledger.calls == []
    # Control: finite non-negative numeric charges still settle.
    assert budget.settle("attempt-2", Decimal("0"), details={}) is True
    assert budget.settle("attempt-3", Decimal("1.5"), details={}) is True
    assert budget.settle("attempt-4", 2, details={}) is True
    assert ledger.calls == [Decimal("0"), Decimal("1.5"), Decimal("2")]


class _CorruptDetailsLedger:
    """Ledger double returning raw (unsanitized) persisted details.

    The real DeliveryStore sanitizes non-dict details_json to {}
    on read (#1042), so the poisoned-row shape can only reach
    ReviewBudget through a ledger that does not sanitize — the
    protocol boundary #864 guards."""

    def __init__(self, state, details):
        self._attempts = [
            {
                "attempt_id": "a1",
                "reserved_usd": "0.001",
                "actual_usd": None,
                "state": state,
                "details": details,
            }
        ]

    def spend_attempts(self, job_id):
        return list(self._attempts)


def _budget_with_details(state, details):
    return ReviewBudget(
        ledger=_CorruptDetailsLedger(state, details),
        job_id="job-1",
        max_completion_tokens=100,
    )


def test_cached_response_fails_closed_on_non_dict_settled_details():
    """Regression #864 (settled branch): non-dict details at the
    ledger boundary must fail closed with SpendAttemptUnsettled,
    not crash with AttributeError from details.get. A valid
    settled row still returns its content (control).
    (Mutation-verified: dropping the shape check re-raises
    AttributeError.)"""
    ok = _budget_with_details(
        "settled", {"attestation_valid": True, "response_content": "ok-answer"}
    )
    assert ok.cached_response() == "ok-answer"  # control
    for bad in (None, [1, 2], "poison", 42, True):
        with pytest.raises(SpendAttemptUnsettled):
            _budget_with_details("settled", bad).cached_response()


class _BudgetProxy:
    def __init__(self, inner, *, reserve=None, request_response=None):
        self._inner = inner
        self._reserve = reserve
        self._request_response = request_response

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def reserve(self, *args, **kwargs):
        if self._reserve is not None:
            return self._reserve(*args, **kwargs)
        return self._inner.reserve(*args, **kwargs)

    def request_response(self, *args, **kwargs):
        if self._request_response is not None:
            return self._request_response(*args, **kwargs)
        return self._inner.request_response(*args, **kwargs)


def _install_close_boom_openai(monkeypatch):
    class CloseBoom:
        def __init__(self, **kwargs):
            pass

        def close(self):
            raise RuntimeError("close boom")

    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = CloseBoom
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)


def test_budgeted_cached_return_survives_close_failure_422(tmp_path, monkeypatch):
    """Regression #422: a close() error on the cached-return path must not
    discard the $0 cached answer."""
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch, tmp_path, generation_stats=_unavailable_generation_record
    )
    budget = _BudgetProxy(
        budget,
        reserve=lambda *a, **kw: False,
        request_response=lambda fp: "CACHED",
    )
    _install_close_boom_openai(monkeypatch)
    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "CACHED"
    )
    assert sent.get("calls", 0) == 0


def test_budgeted_reserve_error_survives_close_failure_422(tmp_path, monkeypatch):
    """Regression #422: close() failure inside the reserve except block must
    not mask the original reserve exception."""
    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch, tmp_path, generation_stats=_unavailable_generation_record
    )

    def boom(*a, **kw):
        raise RuntimeError("reserve boom")

    budget = _BudgetProxy(budget, reserve=boom)
    _install_close_boom_openai(monkeypatch)
    with pytest.raises(RuntimeError, match="reserve boom"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )


def test_cached_response_fails_closed_on_non_dict_reserved_details():
    """Regression #864 (reserved branch): the recoverable probe
    details.get("generation_id") crashed the same way. Non-dict
    details are simply not recoverable — still
    SpendAttemptUnsettled, recoverable=False.
    (Mutation-verified: dropping the shape check re-raises
    AttributeError.)"""
    for bad in (None, [1, 2], "poison", 42):
        with pytest.raises(SpendAttemptUnsettled) as excinfo:
            _budget_with_details("reserved", bad).cached_response()
        assert excinfo.value.recoverable is False


def test_cached_response_skips_resurrection_superseded_settlement():
    """#1838: a settled row the resurrection path marked
    resurrection_superseded (aged orphan settled at its bound) is
    accounted-but-unusable: cached_response skips it instead of
    failing closed forever, while an unmarked settled-invalid row
    still fails closed and a merely truthy marker does not skip."""
    superseded = _budget_with_details(
        "settled",
        {"attestation_valid": False, "resurrection_superseded": True},
    )
    assert superseded.cached_response() is None
    with pytest.raises(SpendAttemptUnsettled):
        _budget_with_details("settled", {"attestation_valid": False}).cached_response()
    with pytest.raises(SpendAttemptUnsettled):
        _budget_with_details(
            "settled",
            {"attestation_valid": False, "resurrection_superseded": "yes"},
        ).cached_response()


class _TwoAttemptLedger:
    def __init__(self, attempts):
        self._attempts = attempts

    def spend_attempts(self, job_id):
        return list(self._attempts)


def test_cached_response_skip_continues_to_older_valid_answer():
    """#1838: the superseded skip continues the newest-first scan;
    an older valid settled answer is still recovered underneath."""
    ledger = _TwoAttemptLedger(
        [
            {
                "attempt_id": "old",
                "reserved_usd": "0.001",
                "actual_usd": "0.001",
                "state": "settled",
                "details": {
                    "attestation_valid": True,
                    "response_content": "older-answer",
                },
            },
            {
                "attempt_id": "orphan",
                "reserved_usd": "0.10",
                "actual_usd": "0.10",
                "state": "settled",
                "details": {
                    "attestation_valid": False,
                    "resurrection_superseded": True,
                },
            },
        ]
    )
    budget = ReviewBudget(ledger=ledger, job_id="job-1", max_completion_tokens=100)
    assert budget.cached_response() == "older-answer"


def test_budgeted_429_failed_release_is_not_recoverable_425(tmp_path, monkeypatch):
    """Regression #425: when release of a provably-not-sent attempt fails,
    the SpendAttemptUnsettled must not claim the reservation was released
    and must not be recoverable (the chain would burn every later route on
    the still-reserved attempt)."""

    class RateLimited(Exception):
        status_code = 429

    store, job, budget, settings, sent = _openrouter_harness(
        monkeypatch,
        tmp_path,
        generation_stats=_unavailable_generation_record,
        response=RateLimited("rate limited"),
    )

    def failing_release(self, *args, **kwargs):
        raise OSError("db locked")

    monkeypatch.setattr(ReviewBudget, "release", failing_release)
    with pytest.raises(SpendAttemptUnsettled, match=r"status=429\b") as exc_info:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    assert exc_info.value.not_sent_proof is None
    assert exc_info.value.recoverable is False
    assert "reservation retained" in str(exc_info.value)
    assert "reservation released" not in str(exc_info.value)
    assert store.spend_attempts(job.job_id)[-1]["state"] == "reserved"


def test_cached_response_continues_past_latest_invalid_settlement_687():
    """Regression #687: the newest settled attempt was invalid (e.g. a
    cost-disagree refusal from another request in the same job budget),
    so cached_response raised before scanning an older valid attested
    answer. It must continue past invalid settled attempts and return the
    older valid answer (single-invalid still raises — covered above)."""
    ledger = _TwoAttemptLedger(
        [
            {
                "attempt_id": "old",
                "reserved_usd": "0.001",
                "actual_usd": "0.001",
                "state": "settled",
                "details": {
                    "attestation_valid": True,
                    "response_content": "ANSWER-A",
                },
            },
            {
                "attempt_id": "new",
                "reserved_usd": "0.001",
                "actual_usd": "0.001",
                "state": "settled",
                "details": {
                    "attestation_valid": False,
                    "response_content": "unattested",
                },
            },
        ]
    )
    budget = ReviewBudget(ledger=ledger, job_id="job-1", max_completion_tokens=100)
    assert budget.cached_response() == "ANSWER-A"


def test_recovery_continues_past_latest_invalid_settlement_687(tmp_path, monkeypatch):
    """Regression #687 end to end: an invalid newer settlement (even on a
    route/model that no longer matches the configured routes) must not
    block recovery of an older valid attested answer matching the
    current request."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v15",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    messages = [{"role": "user", "content": "hi"}]
    fingerprint = client_mod._budget_request_fingerprint(
        "model-x", "v15", None, messages, "ProviderX", 100, "max_tokens", 0, "single"
    )
    assert store.reserve_attempt(
        job.job_id, "old-valid", "0.001", request_fingerprint=fingerprint
    )
    store.settle_attempt(
        job.job_id,
        "old-valid",
        "0.001",
        details={
            "request_fingerprint": fingerprint,
            "requested_model": "model-x",
            "requested_provider": "ProviderX",
            "base_url": "https://openrouter.ai/api/v1",
            "temperature": 0,
            "completion_limit_parameter": "max_tokens",
            "attestation_valid": True,
            "response_content": "older valid answer",
            "actual_cost_usd": "0.001",
        },
    )
    assert store.reserve_attempt(
        job.job_id, "new-invalid", "0.001", request_fingerprint="f" * 64
    )
    store.settle_attempt(
        job.job_id,
        "new-invalid",
        "0.001",
        details={
            "request_fingerprint": "f" * 64,
            "requested_model": "other-model",
            "requested_provider": "OtherProvider",
            "base_url": "https://other.example/v1",
            "temperature": 0.7,
            "completion_limit_parameter": "max_tokens",
            "attestation_valid": False,
            "response_content": "unattested",
            "actual_cost_usd": "0.001",
        },
    )
    routes = (
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("model-x",),
        ),
    )
    assert (
        client_mod._recover_budgeted_response(budget, routes, messages, "v15", None)
        == "older valid answer"
    )


def test_recovery_reuse_skips_superseded_settlement(tmp_path, monkeypatch):
    """Regression #1905: _recover_budgeted_response's reuse tail
    re-validates settled rows newest-first; a resurrection-
    superseded settlement (already skipped by cached_response when
    it returned the older valid answer) must be skipped there too,
    not fail reuse on its superseded fingerprint. RED on base:
    SpendAttemptUnsettled "belongs to a different request"."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v15",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    messages = [{"role": "user", "content": "hi"}]
    fingerprint = client_mod._budget_request_fingerprint(
        "model-x", "v15", None, messages, "ProviderX", 100, "max_tokens", 0, "single"
    )
    assert store.reserve_attempt(
        job.job_id, "old-valid", "0.001", request_fingerprint=fingerprint
    )
    store.settle_attempt(
        job.job_id,
        "old-valid",
        "0.001",
        details={
            "request_fingerprint": fingerprint,
            "requested_model": "model-x",
            "requested_provider": "ProviderX",
            "base_url": "https://openrouter.ai/api/v1",
            "temperature": 0,
            "completion_limit_parameter": "max_tokens",
            "attestation_valid": True,
            "response_content": "older valid answer",
            "actual_cost_usd": "0.001",
        },
    )
    assert store.reserve_attempt(
        job.job_id, "new-superseded", "0.001", request_fingerprint="f" * 64
    )
    store.settle_attempt(
        job.job_id,
        "new-superseded",
        "0.001",
        details={
            "request_fingerprint": "f" * 64,
            "requested_model": "model-x",
            "requested_provider": "ProviderX",
            "base_url": "https://openrouter.ai/api/v1",
            "temperature": 999,
            "completion_limit_parameter": "max_tokens",
            "attestation_valid": False,
            "resurrection_superseded": True,
            "response_content": "superseded answer",
            "actual_cost_usd": "0.001",
        },
    )
    routes = (
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("model-x",),
        ),
    )
    assert (
        client_mod._recover_budgeted_response(budget, routes, messages, "v15", None)
        == "older valid answer"
    )


def test_recovery_reuses_settled_local_route_response_2263(tmp_path, monkeypatch):
    """Regression #2263: a settled local-route response (requested_provider
    "local", no allowed_providers) never matched a configured route, so
    every retry after a post-settlement post failure raised
    SpendAttemptUnsettled "settled response no longer matches the configured
    route" and permanently blocked the job."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v15",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    messages = [{"role": "user", "content": "hi"}]
    base_url = "http://localhost:3001/v1"
    temperature = client_mod.providers.chat_temperature_for_request(
        "local", base_url, "auto", None
    )
    fingerprint = client_mod._budget_request_fingerprint(
        "auto", "v15", None, messages, "local", 100, "max_tokens", temperature
    )
    assert store.reserve_attempt(
        job.job_id, "local-settled", "0.001", request_fingerprint=fingerprint
    )
    store.settle_attempt(
        job.job_id,
        "local-settled",
        "0.001",
        details={
            "request_fingerprint": fingerprint,
            "requested_model": "auto",
            "requested_provider": "local",
            "base_url": base_url,
            "temperature": temperature,
            "completion_limit_parameter": "max_tokens",
            "attestation_valid": True,
            "response_content": "local answer",
            "actual_cost_usd": "0.001",
        },
    )
    routes = (
        Route(
            provider="local",
            base_url=base_url,
            api_key="key",
            models=("auto",),
        ),
    )
    assert (
        client_mod._recover_budgeted_response(budget, routes, messages, "v15", None)
        == "local answer"
    )


def test_budgeted_retry_rechecks_rate_cap_when_catalog_re_prices(tmp_path, monkeypatch):
    """Regression #1651: the cap was checked once per route before the
    retry loop. A catalog TTL lapse between attempts could re-price attempt
    2 above MAX_BLENDED_RATE and send it anyway. The per-attempt bounds
    must be rechecked against the cap before reserving/sending."""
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
        max_blended_rate=2.0,
        timeout_s=30,
    )
    cheap = _bound("0.000001", "0.000002", served_model_names=("model-x",))
    dear = _bound("0.000005", "0.000005", served_model_names=("model-x",))
    bounds_calls = []

    def bounds(*a, **kw):
        bounds_calls.append(len(bounds_calls) + 1)
        return cheap if len(bounds_calls) == 1 else dear

    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(client_mod.providers, "provider_cost_bounds", bounds)
    monkeypatch.setattr(
        client_mod.providers, "get_generation_stats", lambda *a, **kw: {}
    )

    class RateLimited(Exception):
        status_code = 429

    sent = []

    class FakeCompletion:
        def create(self, **kwargs):
            sent.append(kwargs)
            if len(sent) == 1:
                # Not sent (provably-not-sent 429) — the route retries.
                raise RateLimited("slow down")
            return _openrouter_inline_response()

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    fake_openai = types.ModuleType("openai")
    setattr(fake_openai, "OpenAI", FakeOpenAI)
    setattr(fake_openai, "DefaultHttpxClient", lambda **kwargs: object())
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)
    monkeypatch.setattr(client_mod.time, "sleep", lambda *_a: None)

    from engine.providers import OverBudgetError

    with pytest.raises(OverBudgetError):
        client_mod._call_route(
            route,
            [{"role": "user", "content": "hi"}],
            settings,
            "model-x",
            "ProviderX",
            0.0000015,
            "v5",
            [route],
            budget=budget,
            route_index=0,
        )
    # Attempt 1 (cheap) was sent and refused; attempt 2 (dear, above the
    # $2/Mtok cap) was refused before any RPC or reservation.
    assert len(sent) == 1
    assert len(bounds_calls) == 2
    state = store.spend_state(job.job_id)
    assert Decimal(str(state["reserved_usd"])) == 0
    assert Decimal(str(state["charged_usd"])) == 0


def test_retry_cap_recheck_uses_worst_row_blend_not_blend_of_maxima_2668(
    tmp_path, monkeypatch
):
    """#1651 finding: the per-attempt MAX_BLENDED_RATE recheck must use
    the same worst-row blend selection used (#452), not the blend of the
    per-field maxima. With asymmetric rows whose max prompt and max
    completion rates come from different rows, blend-of-maxima (3e-6)
    exceeds the cap while every row's blend (2e-6) is exactly at it —
    the old recheck rejected a route selection approved on the first
    attempt, with no catalog change."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-2668",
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
        allowed_providers=("Pinned",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=2.0,
        timeout_s=30,
    )
    rows = [
        {
            "name": "Pinned | model-x",
            "provider_name": "Pinned",
            "status": 0,
            "pricing": {"prompt": "0.000003", "completion": "0.000001"},
            "context_length": 4000,
            "max_prompt_tokens": 3000,
            "supported_parameters": ["max_completion_tokens"],
        },
        {
            "name": "Pinned | model-x",
            "provider_name": "Pinned",
            "status": 0,
            "pricing": {"prompt": "0.000001", "completion": "0.000003"},
            "context_length": 4000,
            "max_prompt_tokens": 3000,
            "supported_parameters": ["max_completion_tokens"],
        },
    ]
    monkeypatch.setattr(
        client_mod.providers,
        "_fetch_endpoints_cached",
        lambda *a, **kw: rows,
    )
    monkeypatch.setattr(
        client_mod.providers, "get_generation_stats", lambda *a, **kw: {}
    )

    class Refused(Exception):
        status_code = 400

    sent = []

    class FakeCompletion:
        def create(self, **kwargs):
            sent.append(kwargs)
            raise Refused("bad request")

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    fake_openai = types.ModuleType("openai")
    setattr(fake_openai, "OpenAI", FakeOpenAI)
    setattr(fake_openai, "DefaultHttpxClient", lambda **kwargs: object())
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)

    # The recheck passes (worst-row blend == cap), so the attempt reaches
    # the RPC; the deterministic 400 then releases the reservation.
    with pytest.raises(SpendAttemptUnsettled):
        client_mod._call_budgeted_route(
            route,
            [{"role": "user", "content": "hi"}],
            settings,
            "model-x",
            "Pinned",
            "v5",
            budget,
            0,
        )
    assert len(sent) == 1
    assert Decimal(str(store.spend_state(job.job_id)["reserved_usd"])) == 0


def test_budgeted_verify_request_in_same_job_reserves_new_attempt(
    tmp_path, monkeypatch
):
    """Regression #2265: the verify pass shares the job budget with the
    review pass. _recover_budgeted_response must not return the review
    pass's settled answer for the verify request nor raise "different
    request" — it must return None so chat() reserves and sends a fresh
    attempt. Afterwards each distinct request reuses its own settled
    answer, not the other request's."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-verify-2265",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v16",
    )
    store.set_review_budget(job.job_id, "0.10")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    routes = (route,)
    review_messages = [{"role": "user", "content": "review the pr"}]
    verify_messages = [{"role": "user", "content": "verify the findings"}]
    review_fingerprint = client_mod._budget_request_fingerprint(
        "model-x", "v16", None, review_messages, "ProviderX", 100, "max_tokens", 0
    )
    assert store.reserve_attempt(
        job.job_id, "review-settled", "0.001", request_fingerprint=review_fingerprint
    )
    store.settle_attempt(
        job.job_id,
        "review-settled",
        "0.001",
        details={
            "request_fingerprint": review_fingerprint,
            "requested_model": "model-x",
            "requested_provider": "ProviderX",
            "base_url": route.base_url,
            "temperature": 0,
            "completion_limit_parameter": "max_tokens",
            "attestation_valid": True,
            "response_content": "review-answer",
            "actual_cost_usd": "0.001",
        },
    )

    # Same request: reuse the settled answer.
    assert (
        client_mod._recover_budgeted_response(
            budget, routes, review_messages, "v16", None
        )
        == "review-answer"
    )
    # Different request in the same job budget (verify-v1 + messages):
    # skip reuse rather than raising.
    assert (
        client_mod._recover_budgeted_response(
            budget, routes, verify_messages, "verify-v1", None
        )
        is None
    )

    # chat() for the verify request reserves and sends its own attempt.
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: _bound()
    )
    monkeypatch.setattr(
        client_mod.providers,
        "get_generation_stats",
        lambda *a, **kw: {
            "id": "gen-verify",
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": 0.0003,
            "tokens_prompt": 10,
            "tokens_completion": 20,
        },
    )
    sent = []
    fake_openai = types.ModuleType("openai")

    class FakeHTTPClient:
        def __init__(self, **_kwargs):
            pass

    class FakeCompletion:
        def create(self, **kwargs):
            sent.append(kwargs)
            return types.SimpleNamespace(
                id="gen-verify",
                model="model-x",
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="verify-answer")
                    )
                ],
            )

    class FakeOpenAI:
        def __init__(self, **_kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    fake_openai.OpenAI = FakeOpenAI
    fake_openai.DefaultHttpxClient = FakeHTTPClient
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)
    settings = Settings(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=routes,
        max_blended_rate=10.0,
    )

    assert (
        client_mod.chat(verify_messages, settings, "verify-v1", budget=budget)
        == "verify-answer"
    )
    assert len(sent) == 1
    assert len(store.spend_attempts(job.job_id)) == 2
    # Each request now recovers its own settled answer.
    assert (
        client_mod._recover_budgeted_response(
            budget, routes, verify_messages, "verify-v1", None
        )
        == "verify-answer"
    )
    assert (
        client_mod._recover_budgeted_response(
            budget, routes, review_messages, "v16", None
        )
        == "review-answer"
    )


def test_budgeted_recovery_skips_unattested_matching_settlement(tmp_path, monkeypatch):
    """Review finding on #2265: an older matching settlement whose
    details predate attestation_valid/response_content must be skipped
    (return None so a fresh attempt is reserved), not raise while a
    newer valid settlement for another request exists."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-unattested-2265",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v16",
    )
    store.set_review_budget(job.job_id, "0.10")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
    )
    routes = (route,)
    review_messages = [{"role": "user", "content": "review the pr"}]
    verify_messages = [{"role": "user", "content": "verify the findings"}]
    review_fingerprint = client_mod._budget_request_fingerprint(
        "model-x", "v16", None, review_messages, "ProviderX", 100, "max_tokens", 0
    )
    verify_fingerprint = client_mod._budget_request_fingerprint(
        "model-x", "verify-v1", None, verify_messages, "ProviderX", 100, "max_tokens", 0
    )
    base_details = {
        "requested_model": "model-x",
        "requested_provider": "ProviderX",
        "base_url": route.base_url,
        "temperature": 0,
        "completion_limit_parameter": "max_tokens",
    }
    assert store.reserve_attempt(
        job.job_id, "review-old", "0.001", request_fingerprint=review_fingerprint
    )
    store.settle_attempt(
        job.job_id,
        "review-old",
        "0.001",
        details={"request_fingerprint": review_fingerprint, **base_details},
    )
    assert store.reserve_attempt(
        job.job_id, "verify-new", "0.001", request_fingerprint=verify_fingerprint
    )
    store.settle_attempt(
        job.job_id,
        "verify-new",
        "0.001",
        details={
            "request_fingerprint": verify_fingerprint,
            **base_details,
            "attestation_valid": True,
            "response_content": "verify-answer",
            "actual_cost_usd": "0.001",
        },
    )

    assert (
        client_mod._recover_budgeted_response(
            budget, routes, verify_messages, "verify-v1", None
        )
        == "verify-answer"
    )
    assert (
        client_mod._recover_budgeted_response(
            budget, routes, review_messages, "v16", None
        )
        is None
    )


def test_budgeted_openai_recovery_refuses_journal_with_foreign_model(
    tmp_path, monkeypatch
):
    """Regression #859: the direct-OpenAI recovery branch checked
    ~10 identity fields but never identity["model"], so a
    journalled model="gpt-other-evil" (or no model key) with
    attestation_valid=True settled and returned content as a
    verified answer. Recovery now re-derives the served model
    exactly like the live path (actual_model == requested):
    mismatch/absent invalidates the attestation — the spend
    still settles (never stranded) but content is refused.
    (Mutation-verified: dropping the fold re-fails this test
    with content returned.)"""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="openai-delivery-model-tamper",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=9,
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

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

    class FakeCompletion:
        def create(self, **kwargs):
            return types.SimpleNamespace(
                id="chatcmpl-openai-859",
                model="gpt-6-luna",
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ],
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
    monkeypatch.setattr(store, "settle_attempt", real_settle)
    attempt = store.spend_attempts(job.job_id)[0]
    assert attempt["state"] == "reserved"
    assert attempt["details"]["model"] == "gpt-6-luna"  # honest journal

    # Tamper: a corrupt/foreign journal claims another model served
    # the billed response, still attestation_valid=True.
    conn = sqlite3.connect(str(tmp_path / "delivery.sqlite3"))
    try:
        tampered = dict(attempt["details"], model="gpt-other-evil")
        conn.execute(
            "UPDATE spend_attempts SET details_json = ? WHERE attempt_id = ?",
            (json.dumps(tampered), attempt["attempt_id"]),
        )
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(SpendAttemptUnsettled):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
    # The spend is still accounted (settled), content refused.
    assert store.spend_attempts(job.job_id)[0]["state"] == "settled"


def test_journalled_inline_facts_strip_served_models_entries():
    """Regression #863 (rebuild leg): _journalled_inline_spend_facts
    stripped selected_model but kept raw served_models entries,
    so facts rebuilt from a legacy (raw) journal differed from
    the normalized live facts. Rebuild now strips entries too,
    making live/journalled/rebuilt facts byte-identical.
    (Mutation-verified: keeping raw entries re-fails this test.)
    """
    identity = {
        "inline_spend_facts": {
            "selected_model": "  m/x-dated  ",
            "served_models": ["  m/x-dated  ", "other/m ", "  ", 42],
            "provider_name": "ProviderX",
            "inline_prompt_tokens": 10,
            "inline_completion_tokens": 20,
        }
    }
    facts = client_mod._journalled_inline_spend_facts(identity)
    assert facts["selected_model"] == "m/x-dated"
    assert facts["served_models"] == ["m/x-dated", "other/m"]


def test_budgeted_fallback_does_not_poison_ordinary_cache(tmp_path, monkeypatch):
    """Regression #164: a budgeted a->b fallback cached model-b's
    content under cache_key(model-a). Route 1 (OpenRouter) fails
    provably-not-sent 404; route 2 answers "B-content". The ordinary
    cache write must be skipped on the budgeted path (recovery is
    durable via the budget ledger), so model-a's key stays empty."""
    from engine import cache as cache_mod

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
        client_mod.providers, "direct_cost_bounds", lambda *_a, **_kw: _bound()
    )
    monkeypatch.setattr(client_mod.batch, "reconcile", lambda *a, **k: None)
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 1)

    def fake_budgeted_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        if route.provider == "openrouter":
            raise SpendAttemptUnsettled(
                "not sent", status_code=404, not_sent_proof="proof-404"
            )
        return "B-content"

    monkeypatch.setattr(client_mod, "_call_budgeted_route", fake_budgeted_route)

    messages = [{"role": "user", "content": "hi"}]
    result = client_mod.chat(messages, settings, "v5", budget=budget)
    assert result == "B-content"
    key_a = cache_mod.cache_key(
        "or-model",
        "v5",
        settings.reasoning,
        messages,
        route=client_mod._route_cache_identity(
            routes[0], "or-model", settings.reasoning
        ),
        pin="",
    )
    assert cache_mod.read(key_a) is None  # pre-fix: "B-content" (poisoned)


def _budgeted_unpriceable_fixture(tmp_path, monkeypatch, routes):
    """Shared budget + settings + stubs for _call_route fallback tests."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-unpriceable-fallback",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=1,
        head_sha="d" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.01")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    settings = Settings(
        base_url=routes[0].base_url,
        api_key="key",
        model=routes[0].model,
        min_confidence=0.5,
        allow_nits=False,
        routes=routes,
        max_blended_rate=10.0,
    )
    monkeypatch.setattr(client_mod.batch, "reconcile", lambda *a, **k: None)
    calls = []

    def fake_budgeted_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        return "second-route-answer"

    monkeypatch.setattr(client_mod, "_call_budgeted_route", fake_budgeted_route)
    return store, job, budget, settings, calls


def test_budgeted_chat_skips_unpriceable_route_and_tries_next(tmp_path, monkeypatch):
    """Regression #1980: when re-resolution of a route raises
    UnpriceableRoute (unpriceable catalog row) and another route
    remains, chat() skips it and tries the next route instead of
    aborting the review. (chat() owns budgeted route fallback; see
    #2264.)"""
    routes = (
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("unpriceable-model",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("good-model",),
        ),
    )
    store, job, budget, settings, calls = _budgeted_unpriceable_fixture(
        tmp_path, monkeypatch, routes
    )

    def select(base_url, models, *_a, **_kw):
        if tuple(models) == ("unpriceable-model",):
            return None
        return ("good-model", "GoodProvider", 0.000001)

    monkeypatch.setattr(client_mod.providers, "select_target", select)

    result = client_mod.chat(
        [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
    )

    assert result == "second-route-answer"
    assert calls == [(1, "good-model", "GoodProvider")]
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_budgeted_call_route_unpriceable_last_route_propagates(tmp_path, monkeypatch):
    """Regression #1980: a single unpriceable route has no next route to
    fall through to, so UnpriceableRoute propagates without any send."""
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("unpriceable-model",),
    )
    store, job, budget, settings, calls = _budgeted_unpriceable_fixture(
        tmp_path, monkeypatch, (route,)
    )
    monkeypatch.setattr(client_mod.providers, "select_target", lambda *a, **kw: None)

    with pytest.raises(UnpriceableRoute, match="no eligible priced provider"):
        client_mod._call_route(
            route,
            [{"role": "user", "content": "hi"}],
            settings,
            "unpriceable-model",
            None,
            None,
            "v5",
            [route],
            budget,
            0,
            None,
        )

    assert calls == []
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_budgeted_chat_tries_each_route_once_when_all_prove_not_sent(
    tmp_path, monkeypatch
):
    """Regression #2264: chat() and _call_route() both walked the route
    chain on provably-not-sent failures, so with R routes all failing
    provably-not-sent, route i was attempted i+1 times — R*(R+1)/2
    sends and reserve/release cycles instead of R. Only chat() owns
    fallback; _call_route() must execute the single route it is given."""
    routes = tuple(
        Route(
            provider="local" if i == 0 else "openrouter",
            base_url=(
                "http://localhost:3001/v1" if i == 0 else "https://openrouter.ai/api/v1"
            ),
            api_key="key",
            models=(f"model-{i}",),
        )
        for i in range(4)
    )
    store, job, budget, settings, calls = _budgeted_unpriceable_fixture(
        tmp_path, monkeypatch, routes
    )
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 1)
    monkeypatch.setattr(client_mod, "_route_attempts", lambda route, settings: 1)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        client_mod.providers, "direct_cost_bounds", lambda *a, **kw: _bound()
    )
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda base_url, models, *a, **kw: (models[0], f"P-{models[0]}", 0.000001),
    )

    def rate_limited_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        raise _not_sent_429()

    monkeypatch.setattr(client_mod, "_call_budgeted_route", rate_limited_route)

    with pytest.raises(SpendAttemptUnsettled) as exc_info:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )

    assert exc_info.value.status_code == 429
    # Each route attempted exactly once, in order — not R*(R+1)/2.
    assert calls == [
        (0, "model-0", "local"),
        (1, "model-1", "P-model-1"),
        (2, "model-2", "P-model-2"),
        (3, "model-3", "P-model-3"),
    ]
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_budgeted_chat_falls_through_on_proof_bearing_5xx(tmp_path, monkeypatch):
    """Review finding on #2264: chat()'s fall-through gate is status-
    agnostic for proof-bearing recoverable failures, so a 5xx on a
    non-final route still tries the next route under the new owner."""
    routes = (
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("bad-model",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("good-model",),
        ),
    )
    store, job, budget, settings, calls = _budgeted_unpriceable_fixture(
        tmp_path, monkeypatch, routes
    )
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 1)
    monkeypatch.setattr(client_mod, "_route_attempts", lambda route, settings: 1)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda base_url, models, *a, **kw: (models[0], "Provider", 0.000001),
    )

    def fake_budgeted_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        if route_index == 0:
            raise SpendAttemptUnsettled(
                "not sent",
                recoverable=True,
                status_code=503,
                not_sent_proof="InternalServerError status=503",
            )
        return "fallback-answer"

    monkeypatch.setattr(client_mod, "_call_budgeted_route", fake_budgeted_route)

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "fallback-answer"
    )
    assert calls == [
        (0, "bad-model", "Provider"),
        (1, "good-model", "Provider"),
    ]
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_budgeted_chat_zero_route_attempts_still_attempts_and_falls_through(
    tmp_path, monkeypatch
):
    """Review finding on #2264: a degenerate zero _route_attempts cap
    must not skip the route and raise RuntimeError; it clamps to one
    attempt so the route runs and a provably-not-sent failure still
    falls through to the next route."""
    routes = (
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("bad-model",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("good-model",),
        ),
    )
    store, job, budget, settings, calls = _budgeted_unpriceable_fixture(
        tmp_path, monkeypatch, routes
    )
    monkeypatch.setattr(client_mod, "_route_attempts", lambda route, settings: 0)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda base_url, models, *a, **kw: (models[0], "Provider", 0.000001),
    )

    def fake_budgeted_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        if route_index == 0:
            raise _not_sent_429()
        return "good-answer"

    monkeypatch.setattr(client_mod, "_call_budgeted_route", fake_budgeted_route)

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "good-answer"
    )
    assert calls == [
        (0, "bad-model", "Provider"),
        (1, "good-model", "Provider"),
    ]
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_budgeted_openai_recovers_journaled_usage_with_per_file_pass_mode(
    tmp_path, monkeypatch
):
    """Regression #2062: the live request fingerprint recorded
    settings.pass_mode, but OpenAI crash recovery re-derived it with the
    default "single", terminally blocking a billed, journalled response
    for any split pass mode. Recovery must use budget.pass_mode and
    settle without resending."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="openai-pass-mode-recovery",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=8,
        head_sha="f" * 40,
        installation_id=1,
        prompt_version="openai-v1",
    )
    store.set_review_budget(job.job_id, "0.10")
    budget = ReviewBudget(
        ledger=store,
        job_id=job.job_id,
        max_completion_tokens=1024,
        pass_mode="per_file",
    )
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
        pass_mode="per_file",
    )
    sends = []

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

    class FakeCompletion:
        def create(self, **kwargs):
            sends.append(kwargs)
            return types.SimpleNamespace(
                id="chatcmpl-openai-pass-mode",
                model="gpt-6-luna",
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ],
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
    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
        == "[]"
    )
    assert len(sends) == 1
    assert store.spend_attempts(job.job_id)[0]["state"] == "settled"


def test_budgeted_openai_reuses_settled_response_with_per_file_pass_mode(
    tmp_path, monkeypatch
):
    """Regression #2062: settled reuse compared the live fingerprint
    (settings.pass_mode) against budget.pass_mode, which the worker left
    at the "single" default. The fingerprint must come from
    budget.pass_mode everywhere, so a second chat() with split-mode
    settings serves the attested settled content without a second send."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="openai-pass-mode-reuse",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=9,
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
        pass_mode="per_file",
    )
    sends = []

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

    class FakeCompletion:
        def create(self, **kwargs):
            sends.append(kwargs)
            return types.SimpleNamespace(
                id="chatcmpl-openai-pass-mode-reuse",
                model="gpt-6-luna",
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ],
                usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=50),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletion())

        def close(self):
            pass

    monkeypatch.setattr(openai, "DefaultHttpxClient", FakeHTTPClient)
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
        == "[]"
    )
    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "openai-v1", budget=budget
        )
        == "[]"
    )
    assert len(sends) == 1
    assert store.spend_attempts(job.job_id)[0]["state"] == "settled"


def test_from_env_direct_openai_hatch_prices_and_settles(tmp_path, monkeypatch):
    """Regression #2064: the documented REVIEW_BASE_URL direct-OpenAI
    hatch was labelled provider="explicit", which the budgeted pricing
    and identity checks (`provider == "openai"`) rejected — every worker
    job blocked UnpriceableRoute before a send. The hatch route must
    carry the "openai" label so gpt-6-luna prices, reserves, sends with
    reasoning (omitting temperature) and settles."""
    monkeypatch.chdir(tmp_path)
    for var in (
        "OPENROUTER_API_KEY",
        "CROWLLM_API_KEY",
        "LOCAL_API_KEY",
        "NVIDIA_API_KEY",
        "NOUS_API_KEY",
        "REVIEW_LOCAL_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("REVIEW_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("REVIEW_API_KEY", "sk-test")
    monkeypatch.setenv("REVIEW_MODEL", "gpt-6-luna")
    monkeypatch.setenv("REVIEW_REASONING", "medium")

    settings = Settings.from_env()
    route = settings.routes[0]
    assert route.provider == "openai"
    assert route.base_url == "https://api.openai.com/v1"
    assert route.models == ("gpt-6-luna",)
    assert (
        client_mod.providers.chat_temperature_for_request(
            route.provider, route.base_url, "gpt-6-luna", "medium"
        )
        is None
    )

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="openai-hatch-env",
        payload_sha256="e" * 64,
        repo="owner/repo",
        number=11,
        head_sha="f" * 40,
        installation_id=1,
        prompt_version="openai-v1",
    )
    store.set_review_budget(job.job_id, "0.10")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=1024)
    calls = []

    class FakeHTTPClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

    class FakeCompletion:
        def create(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(
                id="chatcmpl-hatch-test",
                model="gpt-6-luna",
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ],
                usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=50),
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

    answer = client_mod.chat(
        [{"role": "user", "content": "hi"}],
        settings,
        "openai-v1",
        budget=budget,
    )
    assert answer == "[]"
    assert len(calls) == 1
    assert calls[0]["model"] == "gpt-6-luna"
    assert "temperature" not in calls[0]
    assert calls[0]["reasoning_effort"] == "medium"
    attempt = store.spend_attempts(job.job_id)[0]
    assert attempt["state"] == "settled"
    assert attempt["details"]["attestation_valid"] is True
    assert (
        attempt["details"]["price_policy_id"] == "openai:gpt-6-luna:standard-2026-10-19"
    )
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"
    assert Decimal(store.spend_state(job.job_id)["charged_usd"]) == Decimal("0.000035")


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_budgeted_deterministic_not_sent_status_falls_through_without_retry(
    tmp_path, monkeypatch, status
):
    """Regression #2099: 404 model_not_found (and 400/401/403) are
    deterministic per-route refusals; the budgeted loop must fall through
    to the next route immediately instead of burning MAX_ATTEMPTS sends
    and backoff on the same endpoint. 429 still retries (control below)."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id=f"deterministic-{status}",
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
            provider="local",
            base_url="http://localhost:3001/v1",
            api_key="key",
            models=("bad-model",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key2",
            models=("good-model",),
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
        local_retry_enabled=True,
        local_retry_attempts=5,
    )
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda _base, models, *_a, **_kw: ("good-model", "GoodProvider", 0.000001),
    )
    monkeypatch.setattr(
        client_mod.providers, "direct_cost_bounds", lambda *_a, **_kw: _bound()
    )
    monkeypatch.setattr(client_mod.batch, "reconcile", lambda *a, **k: None)
    calls = []
    sleeps = []

    def fake_budgeted_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        if route.provider == "local":
            raise SpendAttemptUnsettled(
                "not sent",
                recoverable=True,
                status_code=status,
                not_sent_proof=f"status={status}",
            )
        return "good-answer"

    def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(client_mod, "_call_budgeted_route", fake_budgeted_route)
    monkeypatch.setattr(client_mod.time, "sleep", fake_sleep)

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "good-answer"
    )
    assert calls == [(0, "bad-model", "local"), (1, "good-model", "GoodProvider")]
    assert sleeps == []


def test_budgeted_retry_honors_retry_after_on_unsettled_718(tmp_path, monkeypatch):
    """Regression #718: the budgeted retry loop ignored Retry-After on
    SpendAttemptUnsettled. It must sleep max(backoff, retry_after)."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="retry-after-718",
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
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda _base, models, *_a, **_kw: ("model-x", "ProviderX", 0.000001),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: _bound()
    )
    calls = {"n": 0}

    def fake_budgeted_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls["n"] += 1
        if calls["n"] == 1:
            raise SpendAttemptUnsettled(
                "rate limited",
                recoverable=True,
                status_code=429,
                not_sent_proof="RateLimitError status=429",
                retry_after_s=60.0,
            )
        return "ok"

    sleeps = []
    monkeypatch.setattr(client_mod, "_call_budgeted_route", fake_budgeted_route)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: sleeps.append(s))
    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "ok"
    )
    assert len(sleeps) == 1
    assert sleeps[0] >= 60.0


def test_budgeted_429_still_retries_same_route_before_falling_through(
    tmp_path, monkeypatch
):
    """Control for #2099: a 429 rate limit is transient and still earns
    same-route retries before the chain falls through."""
    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="transient-429-retry",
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
            provider="local",
            base_url="http://localhost:3001/v1",
            api_key="key",
            models=("bad-model",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key2",
            models=("good-model",),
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
        local_retry_enabled=True,
        local_retry_attempts=3,
    )
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda _base, models, *_a, **_kw: ("good-model", "GoodProvider", 0.000001),
    )
    monkeypatch.setattr(
        client_mod.providers, "direct_cost_bounds", lambda *_a, **_kw: _bound()
    )
    monkeypatch.setattr(client_mod.batch, "reconcile", lambda *a, **k: None)
    calls = []
    sleeps = []

    def fake_budgeted_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        if route.provider == "local":
            raise SpendAttemptUnsettled(
                "not sent",
                recoverable=True,
                status_code=429,
                not_sent_proof="RateLimitError status=429",
            )
        return "good-answer"

    monkeypatch.setattr(client_mod, "_call_budgeted_route", fake_budgeted_route)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: sleeps.append(s))

    assert (
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
        == "good-answer"
    )
    assert calls == [
        (0, "bad-model", "local"),
        (0, "bad-model", "local"),
        (0, "bad-model", "local"),
        (1, "good-model", "GoodProvider"),
    ]
    assert len(sleeps) == 2


def _not_sent_429():
    """A recoverable, provably-not-sent 429 from one budgeted route send."""
    return SpendAttemptUnsettled(
        "budgeted request may be billed; RateLimitError status=429; "
        "reservation released",
        recoverable=True,
        status_code=429,
        not_sent_proof="RateLimitError status=429",
    )


def test_budgeted_chat_keeps_a_not_sent_429_over_a_later_unpriceable_route(
    tmp_path, monkeypatch
):
    """Regression #2098: route 0 proves NOT SENT (429 — nothing billed)
    and the last route is unpriceable (the crowllm/ernie shape). chat()
    used to raise the LAST route's UnpriceableRoute, which the worker
    maps to a permanent `blocked` job — the live chain that stranded
    13 open PRs instead of retrying the clearing rate limit.

    Re-checked for #2264 (chat() now owns budgeted route fallback): the
    earlier 429 still outranks the later UnpriceableRoute and is the
    error that propagates."""
    routes = (
        Route(
            provider="local",
            base_url="http://localhost:3001/v1",
            api_key="key",
            models=("local-model",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("unpriceable-model",),
        ),
    )
    store, job, budget, settings, calls = _budgeted_unpriceable_fixture(
        tmp_path, monkeypatch, routes
    )
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 1)
    # The local route retries on its own budget now (#2070); pin one
    # attempt per route so this test covers the chain's error selection.
    monkeypatch.setattr(client_mod, "_route_attempts", lambda route, settings: 1)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        client_mod.providers, "direct_cost_bounds", lambda *a, **kw: _bound()
    )
    monkeypatch.setattr(client_mod.providers, "select_target", lambda *a, **kw: None)

    def rate_limited_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        raise _not_sent_429()

    monkeypatch.setattr(client_mod, "_call_budgeted_route", rate_limited_route)

    with pytest.raises(SpendAttemptUnsettled) as exc_info:
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )

    assert exc_info.value.status_code == 429
    assert exc_info.value.recoverable is True
    assert calls == [(0, "local-model", "local")]
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_budgeted_chat_not_sent_429_does_not_mask_later_nontransient_error(
    tmp_path, monkeypatch
):
    """Review finding on #2100: chat() raised not_sent_err unconditionally
    at the end, so a later route's genuine non-transient exception (an
    auth/config failure, not UnpriceableRoute) was hidden behind route 0's
    transient 429. Prefer the not-sent error only over UnpriceableRoute."""
    routes = (
        Route(
            provider="local",
            base_url="http://localhost:3001/v1",
            api_key="key",
            models=("local-model",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("good-model",),
        ),
    )
    store, job, budget, settings, calls = _budgeted_unpriceable_fixture(
        tmp_path, monkeypatch, routes
    )
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 1)
    monkeypatch.setattr(client_mod, "_route_attempts", lambda route, settings: 1)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        client_mod.providers, "direct_cost_bounds", lambda *a, **kw: _bound()
    )
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda base_url, models, *a, **kw: (models[0], "slug", 0.000002),
    )

    def mixed_routes(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        if route_index == 0:
            raise _not_sent_429()
        raise RuntimeError("authentication failed: bad api key")

    monkeypatch.setattr(client_mod, "_call_budgeted_route", mixed_routes)

    with pytest.raises(RuntimeError, match="authentication failed"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )
    # Route 0 (provably-not-sent 429) was tried, and the later route's
    # authentication failure surfaced instead of being masked by the 429.
    assert calls[0] == (0, "local-model", "local")
    assert any(route_index == 1 for route_index, *_ in calls)


def test_budgeted_call_route_keeps_a_not_sent_429_over_a_later_unpriceable_route(
    tmp_path, monkeypatch
):
    """Regression #2098 (the _call_route leg): its budgeted loop walks
    the rest of the chain itself, and raised the last route's
    UnpriceableRoute while an earlier route had proved not sent."""
    routes = (
        Route(
            provider="local",
            base_url="http://localhost:3001/v1",
            api_key="key",
            models=("local-model",),
        ),
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("unpriceable-model",),
        ),
    )
    store, job, budget, settings, calls = _budgeted_unpriceable_fixture(
        tmp_path, monkeypatch, routes
    )
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 1)
    # The local route retries on its own budget now (#2070); pin one
    # attempt per route so this test covers the chain's error selection.
    monkeypatch.setattr(client_mod, "_route_attempts", lambda route, settings: 1)
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        client_mod.providers, "direct_cost_bounds", lambda *a, **kw: _bound()
    )
    monkeypatch.setattr(client_mod.providers, "select_target", lambda *a, **kw: None)

    def rate_limited_route(
        route, messages, settings_, model, slug, prompt_version, budget_, route_index
    ):
        calls.append((route_index, model, slug))
        raise _not_sent_429()

    monkeypatch.setattr(client_mod, "_call_budgeted_route", rate_limited_route)

    with pytest.raises(SpendAttemptUnsettled) as exc_info:
        client_mod._call_route(
            routes[0],
            [{"role": "user", "content": "hi"}],
            settings,
            "local-model",
            "local",
            None,
            "v5",
            list(routes),
            budget,
            0,
            None,
        )

    assert exc_info.value.status_code == 429
    assert calls == [(0, "local-model", "local")]
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_budgeted_chat_deterministic_refusal_still_raises_without_a_not_sent_route(
    tmp_path, monkeypatch
):
    """#2098 twin guard: with no not-sent failure in the chain the last
    route's deterministic refusal still propagates unchanged (#1980)."""
    routes = (
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="key",
            models=("unpriceable-model",),
        ),
    )
    store, job, budget, settings, calls = _budgeted_unpriceable_fixture(
        tmp_path, monkeypatch, routes
    )
    monkeypatch.setattr(client_mod.providers, "select_target", lambda *a, **kw: None)

    with pytest.raises(UnpriceableRoute, match="no eligible priced provider"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v5", budget=budget
        )

    assert calls == []
    assert store.spend_state(job.job_id)["reserved_usd"] == "0"


def test_spend_attempt_unsettled_has_no_write_only_attempt_id_1602():
    """Regression #1602: SpendAttemptUnsettled.attempt_id had zero
    production readers; the id is already in the message."""
    import inspect

    assert "attempt_id" not in inspect.signature(SpendAttemptUnsettled).parameters


def _journal_costless_inline_recovery_fixture(tmp_path, monkeypatch, *, record):
    """Seed a reserved OpenRouter attempt whose journal has inline facts
    but no total_cost (#1589)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-costless-recovery",
        payload_sha256="f" * 64,
        repo="owner/repo",
        number=9,
        head_sha="e" * 40,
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
    monkeypatch.setattr(client_mod.providers, "get_generation_stats", record)
    attempt_id = "attempt-costless-recovery"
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
                "provider_name": "ProviderX",
                "served_models": ["model-x-20260826"],
                "inline_prompt_tokens": 10,
                "inline_completion_tokens": 20,
            },
        },
    )
    return store, job, budget, route, messages, attempt_id


def test_recovery_with_costless_inline_facts_waits_for_record_1589(
    tmp_path, monkeypatch
):
    """Regression #1589: inline facts without total_cost must still wait
    for the eventually-consistent generation record instead of reading it
    once with wait_s=0 and wedging the reservation."""
    waits: list[float] = []

    def record(base_url, api_key, generation_id, *, wait_s=0):
        waits.append(wait_s)
        if wait_s <= 0:
            raise RuntimeError("generation record not visible yet")
        return {
            "id": generation_id,
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": "0.0003",
            "tokens_prompt": 10,
            "tokens_completion": 20,
        }

    store, job, budget, route, messages, _ = _journal_costless_inline_recovery_fixture(
        tmp_path, monkeypatch, record=record
    )
    recovered = client_mod._recover_budgeted_response(
        budget, (route,), messages, "v5", "medium"
    )
    assert recovered == "[]"
    assert waits == [62.0]
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert Decimal(attempt["actual_usd"]) == Decimal("0.0003")


def test_recovery_costless_facts_without_record_settles_at_reservation_max_1589(
    tmp_path, monkeypatch
):
    """Regression #1589: when the record never becomes visible, a
    costless journal must not retain the reservation forever — settle at
    the durable reservation maximum with an invalid attestation."""
    store, job, budget, route, messages, _ = _journal_costless_inline_recovery_fixture(
        tmp_path, monkeypatch, record=_unavailable_generation_record
    )
    with pytest.raises(SpendAttemptUnsettled, match="valid serving attestation"):
        client_mod._recover_budgeted_response(
            budget, (route,), messages, "v5", "medium"
        )
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert Decimal(attempt["actual_usd"]) == Decimal("0.0012")
    assert attempt["details"]["attestation_valid"] is False
    assert attempt["details"]["cost_basis"] == client_mod.RESERVATION_MAXIMUM_COST_BASIS


def test_recovery_tolerates_non_dict_journalled_facts_1589(tmp_path, monkeypatch):
    """Regression #1589 (Pascal review): a non-dict/None helper result
    must not raise TypeError on the membership test (swallowed inside the
    generation-record try) and must behave like no inline facts."""
    waits: list[float] = []

    def record(base_url, api_key, generation_id, *, wait_s=0):
        waits.append(wait_s)
        return {
            "id": generation_id,
            "model": "model-x",
            "provider_name": "ProviderX",
            "total_cost": "0.0003",
            "tokens_prompt": 10,
            "tokens_completion": 20,
        }

    store, job, budget, route, messages, _ = _journal_costless_inline_recovery_fixture(
        tmp_path, monkeypatch, record=record
    )
    monkeypatch.setattr(
        client_mod, "_journalled_inline_spend_facts", lambda identity: None
    )
    recovered = client_mod._recover_budgeted_response(
        budget, (route,), messages, "v5", "medium"
    )
    assert recovered == "[]"
    assert waits == [62.0]
    attempt = store.spend_attempts(job.job_id)[-1]
    assert attempt["state"] == "settled"
    assert Decimal(attempt["actual_usd"]) == Decimal("0.0003")


def test_direct_openai_rate_cap_uses_high_context_tier_342():
    """Regression #342: _resolve_target priced a direct route's blended
    cap rate from the base prompt/completion rates, ignoring the
    high-context tier that rates_for_prompt_tokens / maximum_charge
    apply above 272k tokens. A large prompt whose conservative bound
    crosses the threshold must report the tier blend ($0.475/Mtok for
    gpt-6-luna, not $0.30) so REVIEW_MAX_BLENDED_RATE cannot be bypassed
    for exactly the largest prompts."""
    from engine import providers

    route = Route(
        provider="openai",
        base_url="https://api.openai.com/v1",
        api_key="k",
        models=("gpt-6-luna",),
    )
    messages = [{"role": "user", "content": "x" * 300_000}]
    bounds = providers.direct_cost_bounds(
        "openai", "https://api.openai.com/v1", "gpt-6-luna", messages
    )
    assert bounds.max_prompt_tokens > bounds.high_context_threshold
    model, slug, rate = client_mod._resolve_target(route, messages, budget=object())
    assert (model, slug) == ("gpt-6-luna", "openai")
    prompt_rate, completion_rate = bounds.rates_for_prompt_tokens(
        bounds.max_prompt_tokens
    )
    assert rate == pytest.approx(float((prompt_rate + completion_rate) / 2))
    assert rate > 3e-7  # base blend would have been exactly $0.30/Mtok

    # Small prompts stay on the base rates (unchanged behavior).
    small = [{"role": "user", "content": "hi"}]
    small_bounds = providers.direct_cost_bounds(
        "openai", "https://api.openai.com/v1", "gpt-6-luna", small
    )
    assert small_bounds.max_prompt_tokens <= small_bounds.high_context_threshold
    _m, _s, small_rate = client_mod._resolve_target(route, small, budget=object())
    assert small_rate == pytest.approx(3e-7)  # $0.30/Mtok base blend


def test_review_budget_translates_store_unresolved_spend_attempt_1372(tmp_path):
    """Regression #1372: the store's UnresolvedSpendAttempt escaped
    reserve()/request_response() untranslated, so chat() fell back to
    the next route and the worker misclassified it as a generic retry."""
    from delivery.store import UnresolvedSpendAttempt

    class _Ledger:
        def __init__(self):
            self.reserve_calls = 0

        def reserve_attempt(self, *a, **k):
            self.reserve_calls += 1
            raise UnresolvedSpendAttempt(
                "a possibly billed attempt must be settled before retry or fallback"
            )

        def request_response(self, job_id, fingerprint):
            raise UnresolvedSpendAttempt(
                "a possibly billed attempt must be settled before retry or fallback"
            )

    ledger = _Ledger()
    budget = ReviewBudget(ledger=ledger, job_id="job-1", max_completion_tokens=100)
    with pytest.raises(SpendAttemptUnsettled) as excinfo:
        budget.reserve("a1", Decimal("0.01"))
    assert excinfo.value.recoverable is False
    with pytest.raises(SpendAttemptUnsettled) as excinfo:
        budget.request_response("f" * 64)
    assert excinfo.value.recoverable is False
    assert ledger.reserve_calls == 1


def test_chat_does_not_fall_back_on_store_unresolved_spend_attempt_1372(
    tmp_path, monkeypatch
):
    """Regression #1372: from a two-route OpenRouter chain, a store
    UnresolvedSpendAttempt from reserve must raise the typed
    SpendAttemptUnsettled immediately with a single reserve call —
    never "trying next route" and a second reserve."""
    from delivery.store import UnresolvedSpendAttempt

    monkeypatch.chdir(tmp_path)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="delivery-1372",
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=1,
        head_sha="d" * 40,
        installation_id=1,
        prompt_version="v5",
    )
    store.set_review_budget(job.job_id, "0.10")
    reserve_calls = []
    real_reserve = store.reserve_attempt

    def reserve_raises(*args, **kwargs):
        reserve_calls.append(args)
        raise UnresolvedSpendAttempt(
            "a possibly billed attempt must be settled before retry or fallback"
        )

    monkeypatch.setattr(store, "reserve_attempt", reserve_raises)
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key",
        models=("model-x",),
        allowed_providers=("ProviderX",),
    )
    routes = (route, route)
    settings = Settings(
        base_url=route.base_url,
        api_key="key",
        model=route.model,
        min_confidence=0.5,
        allow_nits=False,
        routes=routes,
        max_blended_rate=10.0,
    )
    quote = _bound(served_model_names=("model-x-20260826",))
    monkeypatch.setattr(client_mod.batch, "reconcile", lambda *a, **k: None)
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("model-x", "ProviderX", 0.0000015),
    )
    monkeypatch.setattr(
        client_mod.providers, "provider_cost_bounds", lambda *a, **kw: quote
    )
    messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(SpendAttemptUnsettled) as excinfo:
        client_mod.chat(messages, settings, "v5", budget=budget)
    assert excinfo.value.recoverable is False
    assert len(reserve_calls) == 1
    monkeypatch.setattr(store, "reserve_attempt", real_reserve)


def _local_completion_job(tmp_path, monkeypatch, finish_reasons):
    """A $0 local-route job whose gateway answers with ``finish_reasons`` in turn."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(client_mod.time, "sleep", lambda _s: None)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    job = store.enqueue_review(
        delivery_id="local-unusable",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v15",
    )
    store.set_review_budget(job.job_id, "0.50")
    budget = ReviewBudget(ledger=store, job_id=job.job_id, max_completion_tokens=100)
    route = Route(
        provider="local",
        base_url="http://localhost:3001/v1",
        api_key="local-key",
        models=("auto",),
    )
    settings = Settings(
        base_url=route.base_url,
        api_key="local-key",
        model="auto",
        min_confidence=0.5,
        allow_nits=False,
        routes=(route,),
        max_blended_rate=10.0,
        local_retry_enabled=True,
        local_retry_attempts=3,
    )
    sends = []

    def respond(request):
        finish = finish_reasons[min(len(sends), len(finish_reasons) - 1)]
        sends.append(finish)
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": f"gen-{len(sends)}",
                "model": "served-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"answer-{len(sends)}",
                        },
                        "finish_reason": finish,
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 100,
                    "total_tokens": 110,
                },
            },
        )

    real_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: real_client(transport=httpx2.MockTransport(respond), **kwargs),
    )

    def review():
        with sqlite3.connect(store.path) as conn:
            lease = conn.execute("SELECT lease_token FROM review_jobs").fetchone()[0]
        leased = replace(budget, lease_token=lease)
        return client_mod.chat(
            [{"role": "user", "content": "hi"}], settings, "v15", budget=leased
        )

    return store, job, budget, sends, review


@pytest.mark.parametrize("finish", ["length", "content_filter"])
def test_budgeted_zero_bound_unusable_completion_is_retried(
    tmp_path, monkeypatch, finish
):
    """A $0 route bills nothing, so one truncated or filtered completion must
    not block the head: the same request is sent again."""
    store, job, budget, sends, review = _local_completion_job(
        tmp_path, monkeypatch, [finish, "stop"]
    )

    assert review() == "answer-2"

    assert len(sends) == 2
    first, second = store.spend_attempts(job.job_id)
    assert first["state"] == "settled"
    assert first["details"]["attestation_valid"] is False
    assert first["details"]["resurrection_superseded"] is True
    assert second["details"]["attestation_valid"] is True
    # The discarded answer must neither be replayed nor poison recovery.
    assert budget.cached_response() == "answer-2"


def test_budgeted_zero_bound_always_truncated_blocks_but_sweep_can_retry(
    tmp_path, monkeypatch
):
    """Retries are bounded by the route cap. The job still blocks, but it must
    not leave the queue for good: the aged block is resurrected by the sweep."""
    store, job, _budget, sends, review = _local_completion_job(
        tmp_path, monkeypatch, ["length"]
    )
    claim = store.claim_next(worker_id="worker-1")

    with pytest.raises(SpendAttemptUnsettled, match="truncated at") as exc_info:
        review()
    assert exc_info.value.recoverable is False
    assert len(sends) == 3
    assert store.finish(claim.job_id, claim.lease_token, state="blocked")

    later = (
        delivery_store.time.time() + delivery_store.RESURRECTION_ORPHAN_MIN_AGE_S + 1
    )
    monkeypatch.setattr(delivery_store.time, "time", lambda: later)
    store.enqueue_review(
        delivery_id="reconcile:owner/repo#1@" + "b" * 40,
        payload_sha256="c" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v15",
    )
    again = store.claim_next(worker_id="worker-2")
    assert again is not None and again.job_id == job.job_id


@pytest.mark.parametrize("explicit", [True, False])
def test_explicit_retry_of_blocked_job_asks_a_free_route_again(
    tmp_path, monkeypatch, explicit
):
    """A $0 route can answer with something unusable downstream (an advert
    instead of JSON). The worker blocks the job, and `@pascal review` must ask
    again rather than replay that answer. A redelivery that revives a
    dead-lettered job must still reuse it."""
    store, job, budget, sends, review = _local_completion_job(
        tmp_path, monkeypatch, ["stop"]
    )
    claim = store.claim_next(worker_id="worker-1")
    assert review() == "answer-1"
    state = "blocked" if explicit else "failed"
    assert store.finish(claim.job_id, claim.lease_token, state=state)

    store.enqueue_review(
        delivery_id="command:retry" if explicit else "redelivery",
        payload_sha256="d" * 64,
        repo="owner/repo",
        number=1,
        head_sha="b" * 40,
        installation_id=1,
        prompt_version="v15",
        explicit_retry=explicit,
    )

    # Both deliveries requeue the job; only the explicit one asks again.
    assert store.claim_next(worker_id="worker-2") is not None
    assert review() == ("answer-2" if explicit else "answer-1")
    assert len(sends) == (2 if explicit else 1)
