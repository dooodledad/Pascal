"""TDD for engine.client: caching, lazy SDK import, and route fallthrough."""
import json
import sys
import types
from decimal import Decimal

import pytest

from engine import batch
from engine import cache
from engine import client as client_mod
from engine import providers
from engine.config import Route, Settings


def _settings(reasoning=None, routes=None, max_rate=0.3):
    if routes is None:
        routes = (Route(provider="t", base_url="https://example.invalid/v1",
                        api_key="k", models=("m",)),)
    return Settings(base_url=routes[0].base_url, api_key=routes[0].api_key,
                    model=routes[0].model, min_confidence=0.7, allow_nits=False,
                    reasoning=reasoning, routes=routes, max_blended_rate=max_rate)


class _FakeCompletions:
    def __init__(self, store):
        self.store = store

    def create(self, **kwargs):
        self.store.update(kwargs)          # capture timeout etc. for assertions
        self.store["n"] = self.store.get("n", 0) + 1
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content="[]"))])


def _install_fake_openai(monkeypatch, store):
    fake_openai = types.ModuleType("openai")

    class _FakeClient:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(
                completions=_FakeCompletions(store))

        def close(self):
            store["closed"] = store.get("closed", 0) + 1

    fake_openai.OpenAI = _FakeClient
    monkeypatch.setitem(sys.modules, "openai", fake_openai)


def test_legacy_client_closed_on_success_and_on_exhausted_retries(
    tmp_path, monkeypatch
):
    """Regression #60: the legacy OpenAI client must always be closed."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)
    msgs = [{"role": "user", "content": "hi"}]
    assert client_mod.chat(msgs, _settings(), "v1") == "[]"
    assert calls["closed"] == 1

    failing = {"n": 0}
    _install_failing_openai(monkeypatch, failing, fail_n=99)
    with pytest.raises(Exception):
        client_mod.chat(
            [{"role": "user", "content": "other"}], _settings(), "v1"
        )
    assert failing["closed"] == 1


def test_cache_hit_skips_api(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)

    msgs = [{"role": "user", "content": "hi"}]
    first = client_mod.chat(msgs, _settings(), "v1")
    second = client_mod.chat(msgs, _settings(), "v1")
    assert first == second == "[]"
    assert calls["n"] == 1                      # second call served from cache
    assert (tmp_path / "data/cache").exists()


def test_prompt_version_change_misses_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)

    msgs = [{"role": "user", "content": "hi"}]
    client_mod.chat(msgs, _settings(), "v1")
    client_mod.chat(msgs, _settings(), "v2")
    assert calls["n"] == 2


def test_reasoning_level_change_misses_cache(tmp_path, monkeypatch):
    """reasoning effort changes the API call, so it must be in the cache key."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)

    msgs = [{"role": "user", "content": "hi"}]
    client_mod.chat(msgs, _settings(reasoning="low"), "v1")
    client_mod.chat(msgs, _settings(reasoning="medium"), "v1")
    assert calls["n"] == 2                      # not served from the low cache


def test_request_timeout_is_passed(tmp_path, monkeypatch):
    """A provider-side queue wedge must surface as a retryable failure, not
    an unbounded socket read that silently freezes the whole run."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)

    msgs = [{"role": "user", "content": "hi"}]
    settings = _settings()
    client_mod.chat(msgs, settings, "v1")

    assert "timeout" in seen, "create() was called without a timeout kwarg"
    assert seen["timeout"] == settings.timeout_s
    assert seen["timeout"] > 0


def test_timeout_default_covers_measured_worst_case(tmp_path, monkeypatch):
    """The default must exceed the measured 576.7s worst-case completion
    (medium effort, 14.2K-token prompt) — a shorter default converts every
    long request into timeout-retry churn."""
    monkeypatch.chdir(tmp_path)
    assert _settings().timeout_s >= 1000


def test_timeout_env_override(tmp_path, monkeypatch):
    """Higher effort levels need longer timeouts; the run must be able to
    raise it without a code change."""
    monkeypatch.chdir(tmp_path)  # isolate from the project .env
    for var in ("REVIEW_MODEL", "REVIEW_BASE_URL", "REVIEW_API_KEY",
                "NOUS_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    monkeypatch.setenv("REVIEW_TIMEOUT_S", "2400")
    assert Settings.from_env().timeout_s == 2400.0
    monkeypatch.delenv("REVIEW_TIMEOUT_S")
    assert Settings.from_env().timeout_s == 1200.0


class _FailingCompletions:
    """Raises for the first `fail_n` create() calls, then succeeds."""

    def __init__(self, store, fail_n):
        self.store = store
        self.fail_n = fail_n

    def create(self, **kwargs):
        self.store["n"] = self.store.get("n", 0) + 1
        if self.store["n"] <= self.fail_n:
            raise RuntimeError(f"boom {self.store['n']}")
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content="[]"))])


def _install_failing_openai(monkeypatch, store, fail_n):
    fake_openai = types.ModuleType("openai")

    class _FakeClient:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(
                completions=_FailingCompletions(store, fail_n))

        def close(self):
            store["closed"] = store.get("closed", 0) + 1

    fake_openai.OpenAI = _FakeClient
    monkeypatch.setitem(sys.modules, "openai", fake_openai)


def test_route_failure_falls_through_to_next_route(tmp_path, monkeypatch):
    """A dead primary must not kill the run: the next route answers and the
    answer is cached under ITS model, never the dead primary's."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    routes = (
        Route(provider="dead", base_url="https://dead.invalid/v1",
              api_key="k1", models=("dead-model",)),
        Route(provider="live", base_url="https://live.invalid/v1",
              api_key="k2", models=("live-model",)),
    )
    # fail_n=6 exhausts the dead route's MAX_ATTEMPTS; call 7 hits the live route
    _install_failing_openai(monkeypatch, calls, fail_n=6)
    msgs = [{"role": "user", "content": "hi"}]
    out = client_mod.chat(msgs, _settings(routes=routes), "v1")
    assert out == "[]"
    assert calls["n"] == 7                       # 6 failures + 1 success
    # cached under the live model, not the dead one
    import hashlib
    import json
    live_key = hashlib.sha1(
        ("live-model::v1::None::" + json.dumps(msgs, sort_keys=True)).encode()).hexdigest()
    assert (tmp_path / "data" / "cache" / f"{live_key}.json").exists()


def test_all_routes_failing_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    routes = (
        Route(provider="dead", base_url="https://dead.invalid/v1",
              api_key="k1", models=("dead-model",)),
        Route(provider="dead2", base_url="https://dead2.invalid/v1",
              api_key="k2", models=("dead2-model",)),
    )
    _install_failing_openai(monkeypatch, calls, fail_n=10**9)
    with pytest.raises(RuntimeError, match="boom"):
        client_mod.chat([{"role": "user", "content": "hi"}],
                        _settings(routes=routes), "v1")
    assert calls["n"] == 12                      # both routes fully retried


def test_cached_route_skips_api_without_falling_through(tmp_path, monkeypatch):
    """A cache hit on the primary must return immediately — no next-route call."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)
    msgs = [{"role": "user", "content": "hi"}]
    routes = (
        Route(provider="a", base_url="https://a.invalid/v1", api_key="k", models=("m",)),
        Route(provider="b", base_url="https://b.invalid/v1", api_key="k", models=("m2",)),
    )
    client_mod.chat(msgs, _settings(routes=routes), "v1")
    n_after_first = calls["n"]
    client_mod.chat(msgs, _settings(routes=routes), "v1")
    assert calls["n"] == n_after_first            # second call served from cache


# ── cheapest-provider pin (engine/providers.py) ───────────────────────

def _or_route():
    return (Route(provider="openrouter", base_url="https://openrouter.ai/api/v1",
                  api_key="k", models=("m",)),)


def test_pin_travels_in_extra_body_not_top_level(tmp_path, monkeypatch):
    """The provider block must ride in extra_body, never as a top-level
    kwarg: the OpenAI SDK rejects unknown top-level arguments before the
    request reaches OpenRouter (the sibling-repo bug this guards)."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(
        client_mod.providers, "provider_pin",
        lambda *a, **kw: {"provider": {"only": ["Cheap"], "allow_fallbacks": False}})

    client_mod.chat([{"role": "user", "content": "hi"}], _settings(routes=_or_route()), "v1")

    assert "provider" not in seen, "provider leaked as a top-level kwarg"
    assert seen["extra_body"]["provider"] == {"only": ["Cheap"], "allow_fallbacks": False}


def test_pin_merges_with_reasoning(tmp_path, monkeypatch):
    """Both blocks share extra_body; neither clobbers the other."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(
        client_mod.providers, "provider_pin",
        lambda *a, **kw: {"provider": {"only": ["Cheap"], "allow_fallbacks": False}})

    client_mod.chat([{"role": "user", "content": "hi"}],
                    _settings(reasoning="medium", routes=_or_route()), "v1")

    assert seen["extra_body"] == {
        "reasoning": {"effort": "medium"},
        "provider": {"only": ["Cheap"], "allow_fallbacks": False},
    }


def test_pin_absent_leaves_no_extra_body(tmp_path, monkeypatch):
    """No reasoning and no pin → create() called without extra_body."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(client_mod.providers, "provider_pin", lambda *a, **kw: None)

    client_mod.chat([{"role": "user", "content": "hi"}], _settings(routes=_or_route()), "v1")

    assert "extra_body" not in seen


def test_openrouter_spend_details_carry_attestation_fields():
    """The OpenRouter spend path must populate the attestation fields the
    benchmark's completeness validator requires (quantization,
    price_policy_id, cost_basis). Missing them makes every OpenRouter row
    structurally incomplete, so the cohort can never be served-validated."""
    details = client_mod._spend_details(
        {
            "total_cost": 0.0011,
            "model": "z-ai/glm-5.3-flash-20260826",
            "provider_name": "Sail Research",
            "tokens_prompt": 12000,
            "tokens_completion": 3183,
        },
        actual_cost=Decimal("0.0011"),
        generation_id="gen-1",
        content="[]",
        model="z-ai/glm-5.3-flash",
        slug="Sail Research",
        max_prompt_tokens=100000,
        max_completion_tokens=65536,
        served_model_names=("z-ai/glm-5.3-flash-20260826",),
        quantization="not-reported",
        price_policy_id="openrouter:live-provider-catalog",
    )

    assert details["quantization"] == "not-reported"
    assert details["price_policy_id"] == "openrouter:live-provider-catalog"
    assert details["cost_basis"] == "openrouter:generation-record-actual-cost"
    assert details["attestation_valid"] is True


def test_free_tier_served_model_is_attested_from_the_catalog_names():
    """A ``:free`` route serves the dated snapshot with the tier suffix
    (e.g. ``minimax/minimax-m3.1-flash-20261019:free``), which matches
    neither the requested alias nor the bare canonical slug. The catalog
    names that exact served model, so the attestation must accept it —
    otherwise the free route, the group's price winner, could never
    produce a valid attestation."""
    details = client_mod._spend_details(
        {
            "total_cost": 0,
            "model": "minimax/minimax-m3.1-flash-20261019:free",
            "provider_name": "Minimax",
            "tokens_prompt": 1000,
            "tokens_completion": 100,
        },
        actual_cost=Decimal("0"),
        generation_id="gen-free",
        content="[]",
        model="minimax/minimax-m3.1-flash:free",
        slug="Minimax",
        max_prompt_tokens=100000,
        max_completion_tokens=65536,
        served_model_names=("minimax/minimax-m3.1-flash-20261019:free",),
        quantization="not-reported",
        price_policy_id="openrouter:live-provider-catalog",
    )

    assert details["attestation_valid"] is True
    assert details["model"] == "minimax/minimax-m3.1-flash-20261019:free"


def test_served_model_outside_the_catalog_names_is_refused():
    """A generation record naming a model the priced catalog entry never
    served must not be attested, whatever the alias was."""
    details = client_mod._spend_details(
        {
            "total_cost": 0.0011,
            "model": "z-ai/glm-5.3-flash-99999999",
            "provider_name": "Sail Research",
            "tokens_prompt": 12000,
            "tokens_completion": 3183,
        },
        actual_cost=Decimal("0.0011"),
        generation_id="gen-other",
        content="[]",
        model="z-ai/glm-5.3-flash",
        slug="Sail Research",
        max_prompt_tokens=100000,
        max_completion_tokens=65536,
        served_model_names=("z-ai/glm-5.3-flash-20260826",),
        quantization="not-reported",
        price_policy_id="openrouter:live-provider-catalog",
    )

    assert details["attestation_valid"] is False


def test_non_openrouter_route_never_queries_catalog(tmp_path, monkeypatch):
    """Only OpenRouter routes pin; other providers have no catalog."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)

    def fail(*a, **kw):
        raise AssertionError("catalog queried for a non-OpenRouter route")
    monkeypatch.setattr(client_mod.providers, "provider_pin", fail)

    routes = (Route(provider="nvidia", base_url="https://integrate.api.nvidia.com/v1",
                    api_key="k", models=("m",)),)
    client_mod.chat([{"role": "user", "content": "hi"}], _settings(routes=routes), "v1")
    assert calls["n"] == 1


def test_direct_openai_reasoning_omits_temperature_and_uses_native_effort(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    route = Route(
        provider="openai",
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        models=("gpt-6-luna",),
    )

    client_mod.chat(
        [{"role": "user", "content": "hi"}],
        _settings(reasoning="medium", routes=(route,)),
        "v1",
    )

    assert "temperature" not in seen
    assert seen["reasoning_effort"] == "medium"
    assert "extra_body" not in seen


# ── route groups (lists of models/providers) ──────────────────────────

def _group_route(models, provider="openrouter",
                 base_url="https://openrouter.ai/api/v1"):
    return Route(provider=provider, base_url=base_url, api_key="k",
                 models=tuple(models))


def test_group_selects_cheapest_pins_provider_and_caches_under_it(
        tmp_path, monkeypatch):
    """The group answer must be cached under the member that answered —
    never under the group's first entry."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(client_mod.providers, "select_target",
                        lambda *a, **kw: ("pricey-model", "Cheap", 0.0000001))

    client_mod.chat([{"role": "user", "content": "hi"}],
                    _settings(routes=(_group_route(["cheap-model", "pricey-model"]),)),
                    "v1")

    assert seen["model"] == "pricey-model"
    assert seen["extra_body"]["provider"] == {"only": ["Cheap"],
                                              "allow_fallbacks": False}
    key = cache.cache_key("pricey-model", "v1", None,
                          [{"role": "user", "content": "hi"}])
    assert (tmp_path / "data" / "cache" / f"{key}.json").exists()


def test_group_free_winner_stays_unpinned(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(client_mod.providers, "select_target",
                        lambda *a, **kw: ("free-model:free", "Whatever", 0.0))

    client_mod.chat([{"role": "user", "content": "hi"}],
                    _settings(routes=(_group_route(["free-model:free"]),)), "v1")

    assert seen["model"] == "free-model:free"
    assert "provider" not in seen.get("extra_body", {})


def test_group_over_budget_falls_through_to_next_route(tmp_path, monkeypatch):
    """A known over-cap rate refuses the route — it never bills — and the
    chain continues with the next route."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(client_mod.providers, "select_target",
                        lambda *a, **kw: ("pricey-model", "P", 0.0000005))  # $0.50/M
    routes = (_group_route(["cheap-model", "pricey-model"]),
              _group_route(["fallback-model"], provider="nvidia",
                           base_url="https://integrate.api.nvidia.com/v1"))

    out = client_mod.chat([{"role": "user", "content": "hi"}],
                          _settings(routes=routes, max_rate=0.3), "v1")

    assert out == "[]"
    assert seen["model"] == "fallback-model"


def test_group_all_over_budget_raises(tmp_path, monkeypatch):
    """Every route above the cap: the run fails loudly instead of silently
    overbilling (mirrors the keyless-run refusal)."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)
    monkeypatch.setattr(client_mod.providers, "select_target",
                        lambda *a, **kw: ("pricey-model", "P", 0.0000005))

    with pytest.raises(providers.OverBudgetError):
        client_mod.chat([{"role": "user", "content": "hi"}],
                        _settings(routes=(_group_route(["m/a", "pricey-model"],),
                                          ), max_rate=0.3), "v1")
    assert calls["n"] == 0  # refused before any RPC


def test_group_without_eligible_endpoint_degrades_to_first_model(
        tmp_path, monkeypatch):
    """Selection needs a readable catalog; when nothing ranks, the group's
    first model runs unpinned — availability beats optimality, same as the
    single-model unpinned degradation."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(client_mod.providers, "select_target",
                        lambda *a, **kw: None)

    client_mod.chat([{"role": "user", "content": "hi"}],
                    _settings(routes=(_group_route(["first-model", "second-model"]),)),
                    "v1")

    assert seen["model"] == "first-model"
    assert "provider" not in seen.get("extra_body", {})


def test_group_on_non_openrouter_never_ranks(tmp_path, monkeypatch):
    """Config expands non-OpenRouter lists; a hand-built one degrades to
    its first model without any catalog traffic."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)

    def fail(*a, **kw):
        raise AssertionError("catalog queried for a non-OpenRouter group")
    monkeypatch.setattr(client_mod.providers, "select_target", fail)

    routes = (_group_route(["first-model", "second-model"], provider="nvidia",
                           base_url="https://integrate.api.nvidia.com/v1"),)
    client_mod.chat([{"role": "user", "content": "hi"}], _settings(routes=routes), "v1")
    assert seen["model"] == "first-model"


def test_single_model_openrouter_over_cap_raises(tmp_path, monkeypatch):
    """The cap also gates the plain single-model pin path (call time, after
    the cache check)."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)

    def over(*a, **kw):
        raise providers.OverBudgetError("cheapest blended rate exceeds cap")
    monkeypatch.setattr(client_mod.providers, "provider_pin", over)

    with pytest.raises(providers.OverBudgetError):
        client_mod.chat([{"role": "user", "content": "hi"}],
                        _settings(routes=_or_route(), max_rate=0.3), "v1")
    assert calls["n"] == 0


def _seed_cache(tmp_path, model, prompt_version, reasoning, messages, content):
    key = cache.cache_key(model, prompt_version, reasoning, messages)
    d = tmp_path / "data" / "cache"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{key}.json").write_text(json.dumps({"content": content}))


def test_group_serves_any_members_cached_answer_on_price_flip(tmp_path, monkeypatch):
    """Round-1 finding 1 (leg a): the cache is consulted across EVERY
    group member before ranking — a price flip reuses the already-paid
    answer instead of re-billing the corpus under the new winner."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(client_mod.providers, "select_target",
                        lambda *a, **kw: ("m/b", "Beta", 0.00000005))  # today's winner
    msgs = [{"role": "user", "content": "hi"}]
    _seed_cache(tmp_path, "m/a", "v1", None, msgs, "cached-from-a")

    out = client_mod.chat(msgs,
                          _settings(routes=(_group_route(["m/a", "m/b"]),)), "v1")

    assert out == "cached-from-a"           # the cached member, not a new RPC
    assert seen.get("n", 0) == 0             # $0 reuse — no billed call


def test_group_cached_member_beats_over_cap_winner(tmp_path, monkeypatch):
    """Round-1 finding 1 (leg b): an over-cap winner must never strand a
    free cached answer behind it — the cached member serves and the route
    never refuses."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(client_mod.providers, "select_target",
                        lambda *a, **kw: ("pricey", "P", 0.0000005))  # $0.50/M > cap
    msgs = [{"role": "user", "content": "hi"}]
    _seed_cache(tmp_path, "m/a", "v1", None, msgs, "cached-from-a")

    out = client_mod.chat(
        msgs, _settings(routes=(_group_route(["m/a", "pricey"]),), max_rate=0.3),
        "v1")

    assert out == "cached-from-a"
    assert seen.get("n", 0) == 0


def test_group_survives_raising_catalog_unpinned(tmp_path, monkeypatch):
    """Round-1 finding 2 (executed): a catalog read that raises — not just
    one that returns [] — must degrade to an unpinned call, never abort
    the run. The stub sits at the catalog transport, so the real
    fetch_endpoints — where the degrade policy is enforced — runs."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)

    def boom(*a, **kw):
        raise RuntimeError("simulated catalog infrastructure failure")

    class FakeOpener:
        def open(self, *args, **kwargs):
            return boom(*args, **kwargs)

    monkeypatch.setattr(
        client_mod.providers.urllib.request,
        "build_opener",
        lambda *_: FakeOpener(),
    )

    out = client_mod.chat([{"role": "user", "content": "hi"}],
                          _settings(routes=(_group_route(["m/a", "m/b"]),)), "v1")

    assert out == "[]"                       # answered
    assert seen.get("n") == 1                 # one unpinned RPC on the first member
    assert "provider" not in seen.get("extra_body", {})   # unpinned, no pin attempted


# ── batch winners (engine/batch.py) ───────────────────────────────────

def test_batch_winner_goes_through_the_batch_api(tmp_path, monkeypatch):
    """A :batch ref that wins the price ranking rides the Batch API, not
    the sync endpoint — the transition is price-driven per call."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    calls = {}

    def fake_batch_call(**kw):
        calls.update(kw)
        return "batch-answer"
    monkeypatch.setattr(client_mod.batch, "call", fake_batch_call)
    monkeypatch.setattr(client_mod.providers, "select_target",
                        lambda *a, **kw: ("m/x:batch", "Anthropic", 0.00000015))

    msgs = [{"role": "user", "content": "hi"}]
    out = client_mod.chat(msgs,
                          _settings(routes=(_group_route(["m/x", "m/x:batch"]),)),
                          "v1")

    assert out == "batch-answer"
    assert seen.get("n", 0) == 0                # zero sync RPCs
    assert calls["model"] == "m/x:batch"
    assert calls["provider_only"] == ["Anthropic"]        # pin from ranking
    assert calls["wait_s"] == 1800.0                      # default budget
    assert calls["custom_id"] == cache.cache_key("m/x:batch", "v1", None, msgs)
    assert cache.read(calls["custom_id"]) == "batch-answer"  # filed + cached


def test_batch_pending_falls_through_to_next_route(tmp_path, monkeypatch):
    """A batch still open when the wait budget expires behaves like a slow
    route: the chain answers with the next standard route."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)

    def pending(**kw):
        raise batch.BatchPendingError("still open")
    monkeypatch.setattr(client_mod.batch, "call", pending)
    monkeypatch.setattr(client_mod.providers, "select_target",
                        lambda *a, **kw: ("m/x:batch", "Anthropic", 0.00000015))
    routes = (_group_route(["m/x:batch", "m/x"]),
              _group_route(["fallback-model"], provider="nvidia",
                           base_url="https://integrate.api.nvidia.com/v1"))

    out = client_mod.chat([{"role": "user", "content": "hi"}],
                          _settings(routes=routes), "v1")

    assert out == "[]" and seen["model"] == "fallback-model"


def test_batch_winner_over_cap_never_submits(tmp_path, monkeypatch):
    """The cap gate runs BEFORE the batch branch — an over-cap batch is
    never submitted."""
    monkeypatch.chdir(tmp_path)

    def fail(**kw):
        raise AssertionError("over-cap batch must never be submitted")
    monkeypatch.setattr(client_mod.batch, "call", fail)
    monkeypatch.setattr(client_mod.providers, "select_target",
                        lambda *a, **kw: ("m/x:batch", "Anthropic", 0.0000005))

    with pytest.raises(providers.OverBudgetError):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            _settings(routes=(_group_route(["m/x", "m/x:batch"]),),
                      max_rate=0.3), "v1")


def test_single_model_batch_route_uses_the_batch_api(tmp_path, monkeypatch):
    """A lone :batch route also flows through the batch path — the sync
    endpoint 404s those refs; the pin re-resolves from the batch catalog
    (which also cap-checks it)."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    calls = {}

    def fake_batch_call(**kw):
        calls.update(kw)
        return "batch-answer"
    monkeypatch.setattr(client_mod.batch, "call", fake_batch_call)
    monkeypatch.setattr(client_mod.providers, "provider_pin",
                        lambda *a, **kw: {"provider": {"only": ["Anthropic"],
                                                        "allow_fallbacks": False}})

    routes = (Route(provider="openrouter", base_url="https://openrouter.ai/api/v1",
                   api_key="k", models=("m/x:batch",)),)
    out = client_mod.chat([{"role": "user", "content": "hi"}],
                          _settings(routes=routes), "v1")

    assert out == "batch-answer"
    assert calls["provider_only"] == ["Anthropic"]    # pin re-resolved
    assert seen.get("n", 0) == 0


def test_chat_reconciles_open_batches(tmp_path, monkeypatch):
    """chat() entry reconciles the ledger (with the first OpenRouter
    route's credentials) so answers that landed are filed before the
    sweep — and never when no OpenRouter route exists."""
    monkeypatch.chdir(tmp_path)
    _install_fake_openai(monkeypatch, {})
    n = {"calls": 0}

    def fake_reconcile(base_url, api_key):
        n["calls"] += 1
        assert base_url == "https://openrouter.ai/api/v1"
        return []
    monkeypatch.setattr(client_mod.batch, "reconcile", fake_reconcile)
    monkeypatch.setattr(client_mod.providers, "select_target",
                        lambda *a, **kw: ("m/b", "B", 0.0000001))

    client_mod.chat([{"role": "user", "content": "hi"}],
                    _settings(routes=(_group_route(["m/a", "m/b"]),)), "v1")
    assert n["calls"] == 1

    nv = (Route(provider="nvidia", base_url="https://integrate.api.nvidia.com/v1",
                api_key="k", models=("m/nv",)),)
    client_mod.chat([{"role": "user", "content": "hi"}], _settings(routes=nv), "v2")
    assert n["calls"] == 1                    # unchanged — no OpenRouter route
