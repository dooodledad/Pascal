"""TDD for engine.client: caching, lazy SDK import, and route fallthrough."""

import dataclasses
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


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch):
    """#336: the legacy retry loop sleeps min(2 ** attempt, 30) + random
    seconds between attempts. Tests that intentionally exhaust the loop
    must not pay ~31s per route in real wall-clock time; tests that assert
    the backoff sequence still override this with their own sleep patch."""
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)


def _settings(reasoning=None, routes=None, max_rate=0.3, **kwargs):
    if routes is None:
        routes = (
            Route(
                provider="t",
                base_url="https://example.invalid/v1",
                api_key="k",
                models=("m",),
            ),
        )
    return Settings(
        base_url=routes[0].base_url,
        api_key=routes[0].api_key,
        model=routes[0].model,
        min_confidence=0.7,
        allow_nits=False,
        reasoning=reasoning,
        routes=routes,
        max_blended_rate=max_rate,
        **kwargs,
    )


class _FakeCompletions:
    def __init__(self, store):
        self.store = store

    def create(self, **kwargs):
        self.store.update(kwargs)  # capture timeout etc. for assertions
        self.store["n"] = self.store.get("n", 0) + 1
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))]
        )


def _install_fake_openai(monkeypatch, store):
    fake_openai = types.ModuleType("openai")

    class _FakeClient:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=_FakeCompletions(store))

        def close(self):
            store["closed"] = store.get("closed", 0) + 1

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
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
        client_mod.chat([{"role": "user", "content": "other"}], _settings(), "v1")
    assert failing["closed"] == 1


def test_cache_hit_skips_api(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)

    msgs = [{"role": "user", "content": "hi"}]
    first = client_mod.chat(msgs, _settings(), "v1")
    second = client_mod.chat(msgs, _settings(), "v1")
    assert first == second == "[]"
    assert calls["n"] == 1  # second call served from cache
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
    assert calls["n"] == 2  # not served from the low cache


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
    for var in (
        "REVIEW_MODEL",
        "REVIEW_BASE_URL",
        "REVIEW_API_KEY",
        "NOUS_API_KEY",
        "OPENROUTER_API_KEY",
        "CROWLLM_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CROWLLM_API_KEY", "crow")
    monkeypatch.setenv("REVIEW_TIMEOUT_S", "2400")
    assert Settings.from_env().timeout_s == 2400.0
    monkeypatch.delenv("REVIEW_TIMEOUT_S")
    assert Settings.from_env().timeout_s == 1200.0


class _TransientProviderError(RuntimeError):
    """Fake transient provider failure (upstream 5xx)."""

    status_code = 503


class _PermanentProviderError(RuntimeError):
    """Fake permanent provider refusal (bad request)."""

    default_status_code = 400

    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


class _FailingCompletions:
    """Raises for the first `fail_n` create() calls, then succeeds."""

    def __init__(self, store, fail_n):
        self.store = store
        self.fail_n = fail_n

    def create(self, **kwargs):
        self.store["n"] = self.store.get("n", 0) + 1
        if self.store["n"] <= self.fail_n:
            raise _TransientProviderError(f"boom {self.store['n']}")
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))]
        )


def _install_failing_openai(monkeypatch, store, fail_n):
    fake_openai = types.ModuleType("openai")

    class _FakeClient:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(
                completions=_FailingCompletions(store, fail_n)
            )

        def close(self):
            store["closed"] = store.get("closed", 0) + 1

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)


def test_legacy_retry_honors_retry_after_718(tmp_path, monkeypatch):
    """Regression #718: the legacy retry loop slept a blind exponential
    backoff and ignored the provider's Retry-After: 60, re-sending
    billed calls inside the rate-limit window."""
    monkeypatch.chdir(tmp_path)
    sleeps: list[float] = []
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(client_mod.random, "random", lambda: 0.0)

    class RateLimited(RuntimeError):
        def __init__(self):
            self.status_code = 429
            self.response = types.SimpleNamespace(headers={"Retry-After": "60"})

    calls = {"n": 0}

    class RateLimitedCompletions:
        def create(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RateLimited()
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content="[]"))
                ]
            )

    fake_openai = types.ModuleType("openai")

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=RateLimitedCompletions())

        def close(self):
            pass

    fake_openai.OpenAI = FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    out = client_mod.chat([{"role": "user", "content": "hi"}], _settings(), "v1")
    assert out == "[]"
    assert len(sleeps) == 1
    assert sleeps[0] >= 60.0


def test_retry_after_seconds_parser_718():
    """#718: parse delta seconds, HTTP-date, response.headers, and clamp
    the hint to the bounded cap; invalid values return None."""
    import datetime
    from email.utils import format_datetime

    assert (
        client_mod._retry_after_seconds(
            types.SimpleNamespace(headers={"Retry-After": "60"})
        )
        == 60.0
    )
    assert (
        client_mod._retry_after_seconds(
            types.SimpleNamespace(headers={"retry-after": "5"})
        )
        == 5.0
    )
    assert (
        client_mod._retry_after_seconds(
            types.SimpleNamespace(
                response=types.SimpleNamespace(headers={"Retry-After": "9999"})
            )
        )
        == client_mod._MAX_RETRY_AFTER_S
    )
    when = datetime.datetime(2026, 1, 1, 0, 1, 0, tzinfo=datetime.timezone.utc)
    header = format_datetime(when, usegmt=True)
    assert (
        client_mod._retry_after_seconds(
            types.SimpleNamespace(headers={"Retry-After": header}),
            now=when.timestamp() - 30,
        )
        == 30.0
    )
    assert (
        client_mod._retry_after_seconds(
            types.SimpleNamespace(headers={"Retry-After": "soon"})
        )
        is None
    )
    # #718 review: a non-None but empty error.headers must not hide the
    # hint carried on error.response.headers.
    assert (
        client_mod._retry_after_seconds(
            types.SimpleNamespace(
                headers={},
                response=types.SimpleNamespace(headers={"Retry-After": "7"}),
            )
        )
        == 7.0
    )
    assert (
        client_mod._retry_after_seconds(
            types.SimpleNamespace(
                headers={"X-Other": "1"},
                response=types.SimpleNamespace(headers={"X-RateLimit-Reset": "1060"}),
            ),
            now=1000.0,
        )
        == 60.0
    )
    assert client_mod._retry_after_seconds(RuntimeError("boom")) is None
    assert (
        client_mod._retry_after_seconds(
            types.SimpleNamespace(headers={"X-RateLimit-Reset": "1060"}),
            now=1000.0,
        )
        == 60.0
    )


def test_route_failure_falls_through_to_next_route(tmp_path, monkeypatch):
    """A dead primary must not kill the run: the next route answers and the
    answer is cached under ITS model, never the dead primary's."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    routes = (
        Route(
            provider="dead",
            base_url="https://dead.invalid/v1",
            api_key="k1",
            models=("dead-model",),
        ),
        Route(
            provider="live",
            base_url="https://live.invalid/v1",
            api_key="k2",
            models=("live-model",),
        ),
    )
    # fail_n=6 exhausts the dead route's MAX_ATTEMPTS; call 7 hits the live route
    _install_failing_openai(monkeypatch, calls, fail_n=6)
    msgs = [{"role": "user", "content": "hi"}]
    out = client_mod.chat(msgs, _settings(routes=routes), "v1")
    assert out == "[]"
    assert calls["n"] == 7  # 6 failures + 1 success
    # cached under the live model, not the dead one
    live_key = cache.cache_key(
        "live-model",
        "v1",
        None,
        msgs,
        route=client_mod._route_cache_identity(routes[1], "live-model", None),
    )
    assert (tmp_path / "data" / "cache" / f"{live_key}.json").exists()


def test_all_routes_failing_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    routes = (
        Route(
            provider="dead",
            base_url="https://dead.invalid/v1",
            api_key="k1",
            models=("dead-model",),
        ),
        Route(
            provider="dead2",
            base_url="https://dead2.invalid/v1",
            api_key="k2",
            models=("dead2-model",),
        ),
    )
    _install_failing_openai(monkeypatch, calls, fail_n=10**9)
    with pytest.raises(RuntimeError, match="boom"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], _settings(routes=routes), "v1"
        )
    assert calls["n"] == 12  # both routes fully retried


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_legacy_permanent_provider_error_not_retried_176(monkeypatch, status):
    """Regression #176: a permanent provider refusal (e.g. 400 bad request)
    must fail the route immediately — one send per route, no MAX_ATTEMPTS
    retry storm or backoff sleeps. Only 408/429/5xx/timeout are transient."""
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 3)
    calls = {"n": 0}

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            raise _PermanentProviderError("bad request", status_code=status)

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    routes = (
        Route(
            provider="t", base_url="https://a.invalid/v1", api_key="k", models=("m",)
        ),
        Route(
            provider="t", base_url="https://b.invalid/v1", api_key="k", models=("m",)
        ),
    )
    with pytest.raises(_PermanentProviderError, match="bad request"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], _settings(routes=routes), "v1"
        )
    assert calls["n"] == 2  # one send per route, never retried


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503])
def test_legacy_transient_provider_error_is_retried_176(monkeypatch, status):
    """Guard: transient statuses and timeouts keep the existing per-route
    retry budget (#176)."""
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 3)
    calls = {"n": 0}

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            raise _PermanentProviderError("try later", status_code=status)

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    with pytest.raises(_PermanentProviderError, match="try later"):
        client_mod.chat([{"role": "user", "content": "hi"}], _settings(), "v1")
    assert calls["n"] == 3


def test_legacy_timeout_error_is_retried_176(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 3)
    calls = {"n": 0}

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            raise TimeoutError("slow provider")

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    with pytest.raises(TimeoutError):
        client_mod.chat([{"role": "user", "content": "hi"}], _settings(), "v1")
    assert calls["n"] == 3


def test_cached_route_skips_api_without_falling_through(tmp_path, monkeypatch):
    """A cache hit on the primary must return immediately — no next-route call."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)
    msgs = [{"role": "user", "content": "hi"}]
    routes = (
        Route(
            provider="a", base_url="https://a.invalid/v1", api_key="k", models=("m",)
        ),
        Route(
            provider="b", base_url="https://b.invalid/v1", api_key="k", models=("m2",)
        ),
    )
    client_mod.chat(msgs, _settings(routes=routes), "v1")
    n_after_first = calls["n"]
    client_mod.chat(msgs, _settings(routes=routes), "v1")
    assert calls["n"] == n_after_first  # second call served from cache


# ── cheapest-provider pin (engine/providers.py) ───────────────────────


def _or_route():
    return (
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="k",
            models=("m",),
        ),
    )


def test_pin_travels_in_extra_body_not_top_level(tmp_path, monkeypatch):
    """The provider block must ride in extra_body, never as a top-level
    kwarg: the OpenAI SDK rejects unknown top-level arguments before the
    request reaches OpenRouter (the sibling-repo bug this guards)."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(
        client_mod.providers,
        "provider_pin",
        lambda *a, **kw: {"provider": {"only": ["Cheap"], "allow_fallbacks": False}},
    )

    client_mod.chat(
        [{"role": "user", "content": "hi"}], _settings(routes=_or_route()), "v1"
    )

    assert "provider" not in seen, "provider leaked as a top-level kwarg"
    assert seen["extra_body"]["provider"] == {
        "only": ["Cheap"],
        "allow_fallbacks": False,
    }


def test_pin_merges_with_reasoning(tmp_path, monkeypatch):
    """Both blocks share extra_body; neither clobbers the other."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(
        client_mod.providers,
        "provider_pin",
        lambda *a, **kw: {"provider": {"only": ["Cheap"], "allow_fallbacks": False}},
    )

    client_mod.chat(
        [{"role": "user", "content": "hi"}],
        _settings(reasoning="medium", routes=_or_route()),
        "v1",
    )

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

    client_mod.chat(
        [{"role": "user", "content": "hi"}], _settings(routes=_or_route()), "v1"
    )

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

    routes = (
        Route(
            provider="nvidia",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="k",
            models=("m",),
        ),
    )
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


def _group_route(
    models, provider="openrouter", base_url="https://openrouter.ai/api/v1"
):
    return Route(
        provider=provider, base_url=base_url, api_key="k", models=tuple(models)
    )


def test_group_selects_cheapest_pins_provider_and_caches_under_it(
    tmp_path, monkeypatch
):
    """The group answer must be cached under the member that answered —
    never under the group's first entry."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("pricey-model", "Cheap", 0.0000001),
    )

    client_mod.chat(
        [{"role": "user", "content": "hi"}],
        _settings(routes=(_group_route(["cheap-model", "pricey-model"]),)),
        "v1",
    )

    assert seen["model"] == "pricey-model"
    assert seen["extra_body"]["provider"] == {
        "only": ["Cheap"],
        "allow_fallbacks": False,
    }
    _route = _group_route(["cheap-model", "pricey-model"])
    # Union of #981 (pin="Cheap") and #982 (route identity): the sweep
    # reads and the send writes both components.
    key = cache.cache_key(
        "pricey-model",
        "v1",
        None,
        [{"role": "user", "content": "hi"}],
        route=client_mod._route_cache_identity(_route, "pricey-model", None),
        pin="Cheap",
    )
    assert (tmp_path / "data" / "cache" / f"{key}.json").exists()


def test_group_free_winner_stays_unpinned(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("free-model:free", "Whatever", 0.0),
    )

    client_mod.chat(
        [{"role": "user", "content": "hi"}],
        _settings(routes=(_group_route(["free-model:free"]),)),
        "v1",
    )

    assert seen["model"] == "free-model:free"
    assert "provider" not in seen.get("extra_body", {})


def test_group_over_budget_falls_through_to_next_route(tmp_path, monkeypatch):
    """A known over-cap rate refuses the route — it never bills — and the
    chain continues with the next route."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("pricey-model", "P", 0.0000005),
    )  # $0.50/M
    routes = (
        _group_route(["cheap-model", "pricey-model"]),
        _group_route(
            ["fallback-model"],
            provider="nvidia",
            base_url="https://integrate.api.nvidia.com/v1",
        ),
    )

    out = client_mod.chat(
        [{"role": "user", "content": "hi"}],
        _settings(routes=routes, max_rate=0.3),
        "v1",
    )

    assert out == "[]"
    assert seen["model"] == "fallback-model"


def test_group_all_over_budget_raises(tmp_path, monkeypatch):
    """Every route above the cap: the run fails loudly instead of silently
    overbilling (mirrors the keyless-run refusal)."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("pricey-model", "P", 0.0000005),
    )

    with pytest.raises(providers.OverBudgetError):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            _settings(
                routes=(
                    _group_route(
                        ["m/a", "pricey-model"],
                    ),
                ),
                max_rate=0.3,
            ),
            "v1",
        )
    assert calls["n"] == 0  # refused before any RPC


def test_group_without_eligible_endpoint_degrades_to_first_model(tmp_path, monkeypatch):
    """Selection needs a readable catalog; when nothing ranks, the group's
    first model runs unpinned — availability beats optimality, same as the
    single-model unpinned degradation."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(client_mod.providers, "select_target", lambda *a, **kw: None)

    client_mod.chat(
        [{"role": "user", "content": "hi"}],
        _settings(routes=(_group_route(["first-model", "second-model"]),)),
        "v1",
    )

    assert seen["model"] == "first-model"
    assert "provider" not in seen.get("extra_body", {})


def test_group_rank_failure_degrades_to_first_model(tmp_path, monkeypatch):
    """Regression #1984: the legacy non-budgeted group branch's
    except-degrade leg was untested — replacing it with a bare raise
    kept the suite green. A catalog/ranking failure on a multi-model
    OpenRouter route must run the route's first model unpinned, not
    abort the call (the budgeted branch intentionally fails closed;
    this pins the legacy side of that asymmetry)."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)

    rank_calls = []

    def broken_rank(*a, **kw):
        rank_calls.append((a, kw))
        raise RuntimeError("catalog hiccup")

    monkeypatch.setattr(client_mod.providers, "select_target", broken_rank)

    client_mod.chat(
        [{"role": "user", "content": "hi"}],
        _settings(routes=(_group_route(["first-model", "second-model"]),)),
        "v1",
    )

    assert rank_calls  # ranking hook actually ran (not skipped)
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

    routes = (
        _group_route(
            ["first-model", "second-model"],
            provider="nvidia",
            base_url="https://integrate.api.nvidia.com/v1",
        ),
    )
    client_mod.chat([{"role": "user", "content": "hi"}], _settings(routes=routes), "v1")
    assert seen["model"] == "first-model"


def test_legacy_empty_choices_response_is_not_retried_332(monkeypatch):
    """Regression #332: a 200 response with choices=[] raised IndexError
    inside the legacy retry loop, which caught every Exception and burned
    MAX_ATTEMPTS billed calls before surfacing the raw IndexError. A
    malformed-success shape is deterministic: fail the route once with a
    typed _MalformedResponse."""
    fake_openai = types.ModuleType("openai")
    calls = {"n": 0}

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            return types.SimpleNamespace(choices=[])

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 4)
    with pytest.raises(RuntimeError, match="malformed completion") as excinfo:
        client_mod.chat([{"role": "user", "content": "hi"}], _settings(), "v1")
    assert isinstance(excinfo.value, client_mod._MalformedResponse)
    assert not isinstance(excinfo.value, IndexError)
    assert calls["n"] == 1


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
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            _settings(routes=_or_route(), max_rate=0.3),
            "v1",
        )
    assert calls["n"] == 0


def test_write_pin_does_not_reresolve_after_billed_rpc_1371(tmp_path, monkeypatch):
    """Regression #1371: an unpinned ("") send pin was treated as
    unresolved after the billed RPC, re-calling _pin_slug; a catalog
    OverBudgetError there discarded the paid answer, and a flipped pin
    filed the answer under a pin never sent."""
    monkeypatch.chdir(tmp_path)
    calls = {"rpc": 0, "pins": 0}
    monkeypatch.setattr(
        client_mod.providers, "select_target", lambda *a, **kw: ("m", "P", 0.000001)
    )

    def pin_stub(*a, **kw):
        calls["pins"] += 1
        if calls["rpc"]:
            raise client_mod.providers.OverBudgetError("cheapest now over cap")
        return ""

    monkeypatch.setattr(client_mod.providers, "provider_pin", pin_stub)

    def fake_call_route(*a, **kw):
        calls["rpc"] += 1
        return "ANSWER"

    monkeypatch.setattr(client_mod, "_call_route", fake_call_route)

    out = client_mod.chat(
        [{"role": "user", "content": "hi"}], _settings(routes=_or_route()), "v1"
    )
    assert out == "ANSWER"
    assert calls["rpc"] == 1
    # No _pin_slug re-resolution after the RPC (before it: at most the
    # sweep members and the strict send resolve).
    assert calls["pins"] <= 2


def _seed_cache(tmp_path, model, prompt_version, reasoning, messages, content):
    # Seed under the union sweep key (#981 pin + #982 route identity):
    # the default OpenRouter group route used by the seeding tests,
    # with the member's would-be pin ("" for non-winner members —
    # unpriceable in tests, so they resolve unpinned). See
    # client._pin_slug / client._route_cache_identity.
    route = _group_route([model])
    key = cache.cache_key(
        model,
        prompt_version,
        reasoning,
        messages,
        route=client_mod._route_cache_identity(route, model, reasoning),
        pin="",
    )
    d = tmp_path / "data" / "cache"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{key}.json").write_text(json.dumps({"content": content}))


def test_pin_flip_misses_cached_entry(tmp_path, monkeypatch):
    """Regression #981: pin A->B flip must miss A's entry, send under B."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    msgs = [{"role": "user", "content": "hi"}]
    route = _or_route()
    # provider_pin flips between calls via a mutable holder
    holder = {"slug": "ProviderA"}

    def pin_stub(*a, **kw):
        return {"provider": {"only": [holder["slug"]], "allow_fallbacks": False}}

    monkeypatch.setattr(client_mod.providers, "provider_pin", pin_stub)
    out1 = client_mod.chat(msgs, _settings(routes=route), "v1")
    assert out1 == "[]"
    assert seen["n"] == 1
    assert seen["extra_body"]["provider"] == {
        "only": ["ProviderA"],
        "allow_fallbacks": False,
    }
    holder["slug"] = "ProviderB"
    client_mod.chat(msgs, _settings(routes=route), "v1")
    assert seen["n"] == 2  # missed A's entry, re-sent under B
    assert seen["extra_body"]["provider"] == {
        "only": ["ProviderB"],
        "allow_fallbacks": False,
    }
    # Same pin again -> cached hit
    client_mod.chat(msgs, _settings(routes=route), "v1")
    assert seen["n"] == 2


def test_batch_custom_id_is_pin_independent_across_pin_flip_1540(tmp_path, monkeypatch):
    """Regression #1540: batch identity was keyed by the ephemeral
    catalog pin, so a pin flip between submit and poll/reconcile made
    the new call miss the open claim and submit a duplicate billed
    batch. custom_id must stay the same; the pin stays in provider_only."""
    monkeypatch.chdir(tmp_path)
    _install_fake_openai(monkeypatch, {})
    monkeypatch.setattr(client_mod.batch, "reconcile", lambda *a, **kw: [])
    state = {"pin": "SlugA"}
    seen = []

    def fake_batch_call(**kw):
        seen.append(kw)
        if len(seen) == 1:
            raise batch.BatchPendingError("claim kept")
        return "batch-answer"

    monkeypatch.setattr(client_mod.batch, "call", fake_batch_call)
    monkeypatch.setattr(
        client_mod.providers,
        "provider_pin",
        lambda *a, **kw: {
            "provider": {"only": [state["pin"]], "allow_fallbacks": False}
        },
    )
    msgs = [{"role": "user", "content": "hi"}]
    routes = (_group_route(["m/x:batch"]),)
    with pytest.raises(batch.BatchPendingError):
        client_mod.chat(msgs, _settings(routes=routes), "v1")
    state["pin"] = "SlugB"
    assert client_mod.chat(msgs, _settings(routes=routes), "v1") == "batch-answer"
    assert len(seen) == 2
    assert seen[0]["custom_id"] == seen[1]["custom_id"]
    assert seen[0]["provider_only"] == ["SlugA"]
    assert seen[1]["provider_only"] == ["SlugB"]


def test_batch_filed_answer_is_swept_after_pin_flip_1540(tmp_path, monkeypatch):
    """Regression #1540 (Pascal review): a batch answer filed under pin A
    keeps the pin-independent key, but the member sweep must not serve
    it to a caller pinned to provider B. The sweep gates on the recorded
    producing pin and falls through to the #983 cross-pin refusal
    instead of serving another provider's answer or resubmitting."""
    monkeypatch.chdir(tmp_path)
    _install_fake_openai(monkeypatch, {})
    monkeypatch.setattr(client_mod.batch, "reconcile", lambda *a, **kw: [])
    state = {"pin": "SlugA"}
    calls = []
    base_url = str(_group_route(["m/x:batch"]).base_url)

    def fake_batch_call(**kw):
        calls.append(kw)
        if len(calls) == 1:
            cache.write(kw["custom_id"], "batch-answer")
            client_mod.batch._record_cached_owner(kw["custom_id"], f"{base_url}|SlugA")
            return "batch-answer"
        raise client_mod.batch.BatchError("refusing cross-pin reuse")

    monkeypatch.setattr(client_mod.batch, "call", fake_batch_call)
    monkeypatch.setattr(
        client_mod.providers,
        "provider_pin",
        lambda *a, **kw: {
            "provider": {"only": [state["pin"]], "allow_fallbacks": False}
        },
    )
    msgs = [{"role": "user", "content": "hi"}]
    routes = (_group_route(["m/x:batch"]),)
    assert client_mod.chat(msgs, _settings(routes=routes), "v1") == "batch-answer"
    state["pin"] = "SlugB"
    with pytest.raises(client_mod.batch.BatchError, match="cross-pin"):
        client_mod.chat(msgs, _settings(routes=routes), "v1")
    # The sweep did not return SlugA's cached answer to SlugB; the send
    # path was reached (and refused) instead.
    assert len(calls) == 2


def test_group_serves_any_members_cached_answer_on_price_flip(tmp_path, monkeypatch):
    """Round-1 finding 1 (leg a): the cache is consulted across EVERY
    group member before ranking — a price flip reuses the already-paid
    answer instead of re-billing the corpus under the new winner."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("m/b", "Beta", 0.00000005),
    )  # today's winner
    msgs = [{"role": "user", "content": "hi"}]
    _seed_cache(tmp_path, "m/a", "v1", None, msgs, "cached-from-a")

    out = client_mod.chat(msgs, _settings(routes=(_group_route(["m/a", "m/b"]),)), "v1")

    assert out == "cached-from-a"  # the cached member, not a new RPC
    assert seen.get("n", 0) == 0  # $0 reuse — no billed call


def test_legacy_allowlist_disallowed_only_catalog_refuses_sync_and_batch_1399(
    tmp_path, monkeypatch
):
    """Regression #1399: with allowed_providers=("Good",) and a readable
    catalog containing only Bad, the legacy sync and batch paths sent
    unpinned (no provider pin). Both must refuse with zero SDK calls /
    zero batch POSTs."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}
    _install_fake_openai(monkeypatch, calls)
    providers = client_mod.providers
    endpoints = [
        {
            "provider_name": "Bad",
            "status": 0,
            "pricing": {"prompt": "0.0000001", "completion": "0.0000001"},
        }
    ]
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: endpoints)
    providers._catalog_cache.clear()

    def settings_for(model):
        route = Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="k",
            models=(model,),
            allowed_providers=("Good",),
        )
        return _settings(routes=(route,))

    messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(providers.UnpriceableRoute):
        client_mod.chat(messages, settings_for("m/x"), "v1")
    assert calls["n"] == 0

    import engine.batch as batch_mod

    batch_calls = []

    def fake_batch_call(**kwargs):
        batch_calls.append(kwargs)
        return "[]"

    monkeypatch.setattr(batch_mod, "call", fake_batch_call)
    with pytest.raises(providers.UnpriceableRoute):
        client_mod.chat(messages, settings_for("m/x:batch"), "v1")
    assert batch_calls == []


def test_group_cached_member_beats_over_cap_winner(tmp_path, monkeypatch):
    """Round-1 finding 1 (leg b): an over-cap winner must never strand a
    free cached answer behind it — the cached member serves and the route
    never refuses."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("pricey", "P", 0.0000005),
    )  # $0.50/M > cap
    msgs = [{"role": "user", "content": "hi"}]
    _seed_cache(tmp_path, "m/a", "v1", None, msgs, "cached-from-a")

    out = client_mod.chat(
        msgs, _settings(routes=(_group_route(["m/a", "pricey"]),), max_rate=0.3), "v1"
    )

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

    out = client_mod.chat(
        [{"role": "user", "content": "hi"}],
        _settings(routes=(_group_route(["m/a", "m/b"]),)),
        "v1",
    )

    assert out == "[]"  # answered
    assert seen.get("n") == 1  # one unpinned RPC on the first member
    assert "provider" not in seen.get("extra_body", {})  # unpinned, no pin attempted


# ── batch winners (engine/batch.py) ───────────────────────────────────


def test_single_model_over_cap_flip_serves_cached_answer_1400(tmp_path, monkeypatch):
    """Regression #1400: on a single-model route, an over-cap price flip
    made _pin_slug raise during the sweep, erasing the pin to "" so a
    paid cached answer filed under the priced slug was missed and chat()
    refused. The cap gates the RPC, not the cache: the cached answer
    must serve with zero SDK calls; uncached still refuses."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    providers = client_mod.providers
    endpoints = [
        {
            "provider_name": "Foo",
            "status": 0,
            "pricing": {"prompt": "0.000001", "completion": "0.000001"},
        }
    ]  # $1.00/Mtok > cap $0.30/Mtok
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: endpoints)
    providers._catalog_cache.clear()
    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="k",
        models=("m/x",),
    )
    msgs = [{"role": "user", "content": "hi"}]
    key = cache.cache_key(
        "m/x",
        "v1",
        None,
        msgs,
        route=client_mod._route_cache_identity(route, "m/x", None),
        pin="Foo",
    )
    d = tmp_path / "data" / "cache"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{key}.json").write_text(
        json.dumps({"content": "cached-from-foo"}), encoding="utf-8"
    )
    settings = _settings(routes=(route,), max_rate=0.3)
    out = client_mod.chat(msgs, settings, "v1")
    assert out == "cached-from-foo"
    assert seen.get("n", 0) == 0

    # Control: with no cached entry, the over-cap single-model route still
    # refuses without any SDK send.
    msgs2 = [{"role": "user", "content": "other"}]
    with pytest.raises(providers.OverBudgetError):
        client_mod.chat(msgs2, settings, "v1")
    assert seen.get("n", 0) == 0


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
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("m/x:batch", "Anthropic", 0.00000015),
    )

    msgs = [{"role": "user", "content": "hi"}]
    out = client_mod.chat(
        msgs, _settings(routes=(_group_route(["m/x", "m/x:batch"]),)), "v1"
    )

    assert out == "batch-answer"
    assert seen.get("n", 0) == 0  # zero sync RPCs
    assert calls["model"] == "m/x:batch"
    assert calls["provider_only"] == ["Anthropic"]  # pin from ranking
    assert calls["wait_s"] == 1800.0  # default budget
    # #1540: batch identity is pin-independent; the pin rides provider_only.
    assert calls["custom_id"] == cache.cache_key(
        "m/x:batch",
        "v1",
        None,
        msgs,
        route=client_mod._route_cache_identity(
            _group_route(["m/x", "m/x:batch"]), "m/x:batch", None
        ),
        pin="",
    )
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
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("m/x:batch", "Anthropic", 0.00000015),
    )
    routes = (
        _group_route(["m/x:batch", "m/x"]),
        _group_route(
            ["fallback-model"],
            provider="nvidia",
            base_url="https://integrate.api.nvidia.com/v1",
        ),
    )

    out = client_mod.chat(
        [{"role": "user", "content": "hi"}], _settings(routes=routes), "v1"
    )

    assert out == "[]" and seen["model"] == "fallback-model"


def test_batch_winner_over_cap_never_submits(tmp_path, monkeypatch):
    """The cap gate runs BEFORE the batch branch — an over-cap batch is
    never submitted."""
    monkeypatch.chdir(tmp_path)

    def fail(**kw):
        raise AssertionError("over-cap batch must never be submitted")

    monkeypatch.setattr(client_mod.batch, "call", fail)
    monkeypatch.setattr(
        client_mod.providers,
        "select_target",
        lambda *a, **kw: ("m/x:batch", "Anthropic", 0.0000005),
    )

    with pytest.raises(providers.OverBudgetError):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            _settings(routes=(_group_route(["m/x", "m/x:batch"]),), max_rate=0.3),
            "v1",
        )


def test_slugless_batch_target_without_pin_slug_submits_unpinned(tmp_path, monkeypatch):
    """Regression #1981: _call_route no longer re-resolves a provider pin
    for a slug-less batch target when pin_slug is None — that branch was
    unreachable from chat(), whose _pin_slug resolution is the real
    policy. Direct callers get an unpinned submission, with no
    provider_pin lookup."""
    monkeypatch.chdir(tmp_path)
    _install_fake_openai(monkeypatch, {})
    calls = {}

    def fake_batch_call(**kw):
        calls.update(kw)
        return "batch-answer"

    monkeypatch.setattr(client_mod.batch, "call", fake_batch_call)
    pin_calls = []

    def pin_stub(*a, **kw):
        pin_calls.append((a, kw))
        return {"provider": {"only": ["Anthropic"], "allow_fallbacks": False}}

    monkeypatch.setattr(client_mod.providers, "provider_pin", pin_stub)

    route = Route(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="k",
        models=("m/x:batch",),
    )
    out = client_mod._call_route(
        route,
        [{"role": "user", "content": "hi"}],
        _settings(routes=(route,)),
        "m/x:batch",
        None,
        None,
        "v1",
        [route],
        None,
        0,
        None,
    )

    assert out == "batch-answer"
    assert calls["provider_only"] is None
    assert pin_calls == []


def test_single_model_batch_route_uses_the_batch_api(tmp_path, monkeypatch):
    """A lone :batch route also flows through the batch path — the sync
    endpoint 404s those refs; chat() resolves the pin from the batch
    catalog before submission (which also cap-checks it)."""
    monkeypatch.chdir(tmp_path)
    seen = {}
    _install_fake_openai(monkeypatch, seen)
    calls = {}

    def fake_batch_call(**kw):
        calls.update(kw)
        return "batch-answer"

    monkeypatch.setattr(client_mod.batch, "call", fake_batch_call)
    monkeypatch.setattr(
        client_mod.providers,
        "provider_pin",
        lambda *a, **kw: {
            "provider": {"only": ["Anthropic"], "allow_fallbacks": False}
        },
    )

    routes = (
        Route(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="k",
            models=("m/x:batch",),
        ),
    )
    out = client_mod.chat(
        [{"role": "user", "content": "hi"}], _settings(routes=routes), "v1"
    )

    assert out == "batch-answer"
    assert calls["provider_only"] == ["Anthropic"]  # pin from chat() resolution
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
    monkeypatch.setattr(
        client_mod.providers, "select_target", lambda *a, **kw: ("m/b", "B", 0.0000001)
    )

    client_mod.chat(
        [{"role": "user", "content": "hi"}],
        _settings(routes=(_group_route(["m/a", "m/b"]),)),
        "v1",
    )
    assert n["calls"] == 1

    nv = (
        Route(
            provider="nvidia",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="k",
            models=("m/nv",),
        ),
    )
    client_mod.chat([{"role": "user", "content": "hi"}], _settings(routes=nv), "v2")
    assert n["calls"] == 1  # unchanged — no OpenRouter route


def test_legacy_chat_refuses_length_truncated_and_never_caches_it(
    tmp_path, monkeypatch
):
    """Regression #995/#1542: legacy chat() must refuse finish_reason=length,
    never cache/return the partial, and not bill the same deterministic
    truncation MAX_ATTEMPTS times on one route."""
    monkeypatch.chdir(tmp_path)
    fake_openai = types.ModuleType("openai")
    calls = {"n": 0}

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        finish_reason="length",
                        message=types.SimpleNamespace(content='{"cut'),
                    )
                ]
            )

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 2)
    msgs = [{"role": "user", "content": "hi"}]
    with pytest.raises(Exception, match="truncated"):
        client_mod.chat(msgs, _settings(), "v1")
    assert calls["n"] == 1  # #1542: deterministic truncation not retried
    key = cache.cache_key("m", "v1", None, msgs)
    assert cache.read(key) is None  # truncated text never cached


def test_legacy_chat_refuses_content_filter_and_never_caches_it_1588(
    tmp_path, monkeypatch
):
    """Regression #1588: a legacy finish_reason=content_filter refusal was
    returned and cached as a valid answer; it must be refused, not retried
    on the route, and never cached."""
    monkeypatch.chdir(tmp_path)
    fake_openai = types.ModuleType("openai")
    calls = {"n": 0}

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        finish_reason="content_filter",
                        message=types.SimpleNamespace(content="partial refusal"),
                    )
                ]
            )

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 2)
    msgs = [{"role": "user", "content": "hi"}]
    with pytest.raises(Exception, match="content_filter"):
        client_mod.chat(msgs, _settings(), "v1")
    assert calls["n"] == 1
    key = cache.cache_key("m", "v1", None, msgs)
    assert cache.read(key) is None


def test_sdk_decode_error_not_retried_1495(tmp_path, monkeypatch):
    """Regression #1495: a lying Content-Encoding makes the SDK raise
    APIConnectionError wrapping a decode error; legacy retried it 18x
    (6 Pascal attempts x 3 SDK retries). It must send once: SDK retries
    disabled and the decode failure classified non-retryable here."""
    monkeypatch.chdir(tmp_path)
    store = {"n": 0, "client_kwargs": []}
    fake_openai = types.ModuleType("openai")

    class DecodingError(Exception):
        pass

    DecodingError.__name__ = "DecodingError"
    DecodingError.__module__ = "httpx2"

    class _Completions:
        def create(self, **kwargs):
            store["n"] += 1
            err = ConnectionError("Connection error.")
            err.__cause__ = DecodingError("Attempted to decode gzipped body")
            raise err

    class _FakeClient:
        def __init__(self, **kwargs):
            store["client_kwargs"].append(kwargs)
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    with pytest.raises(Exception, match="decod"):
        client_mod.chat([{"role": "user", "content": "hi"}], _settings(), "v1")
    assert store["n"] == 1
    assert store["client_kwargs"][0].get("max_retries") == 0


def test_legacy_truncation_falls_through_each_route_once_1542(monkeypatch):
    """Regression #1542: a truncated completion must not burn
    MAX_ATTEMPTS per route; each route in the chain is sent once."""
    fake_openai = types.ModuleType("openai")
    calls = {"n": 0}

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        finish_reason="length",
                        message=types.SimpleNamespace(content='{"cut'),
                    )
                ]
            )

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 3)
    routes = (
        Route(
            provider="t", base_url="https://a.invalid/v1", api_key="k", models=("m",)
        ),
        Route(
            provider="t", base_url="https://b.invalid/v1", api_key="k", models=("m",)
        ),
    )
    with pytest.raises(Exception, match="truncated"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], _settings(routes=routes), "v1"
        )
    assert calls["n"] == 2  # one send per route, no per-route retry storm


def test_legacy_empty_completion_refusal_is_not_retried_2417(monkeypatch):
    """Regression #2417: the #1539 empty-completion refusal is deterministic
    but raised a plain RuntimeError, so the transient retry arm re-billed
    MAX_ATTEMPTS generations per route before it propagated."""
    fake_openai = types.ModuleType("openai")
    calls = {"n": 0}

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        finish_reason="stop",
                        message=types.SimpleNamespace(content=""),
                    )
                ]
            )

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 3)
    routes = (
        Route(
            provider="t", base_url="https://a.invalid/v1", api_key="k", models=("m",)
        ),
        Route(
            provider="t", base_url="https://b.invalid/v1", api_key="k", models=("m",)
        ),
    )
    with pytest.raises(Exception, match="empty"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], _settings(routes=routes), "v1"
        )
    assert calls["n"] == 2  # one send per route, no per-route retry storm


@pytest.mark.parametrize("content", ["", " \n\t "])
def test_legacy_chat_refuses_empty_completion_and_never_caches_it_1539(
    tmp_path, monkeypatch, content
):
    """Regression #1539: an empty/whitespace legacy completion was returned
    and cached for 30 days, poisoning that cache key. It must be refused
    and never cached."""
    monkeypatch.chdir(tmp_path)
    fake_openai = types.ModuleType("openai")
    calls = {"n": 0}

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        finish_reason="stop",
                        message=types.SimpleNamespace(content=content),
                    )
                ]
            )

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    msgs = [{"role": "user", "content": "hi"}]
    with pytest.raises(Exception, match="empty"):
        client_mod.chat(msgs, _settings(), "v1")
    assert calls["n"] >= 1
    key = cache.cache_key("m", "v1", None, msgs)
    assert cache.read(key) is None  # empty text never cached


def test_spend_details_refuses_record_served_by_another_provider():
    """#893: _spend_details must not attest a generation record served
    by a provider other than the priced slug; the provider match is
    case-insensitive."""
    common = dict(
        actual_cost=Decimal("0.0011"),
        generation_id="gen-893",
        content="[]",
        model="model-x",
        slug="ProviderX",
        max_prompt_tokens=1000,
        max_completion_tokens=100,
        served_model_names=(),
        quantization="not-reported",
        price_policy_id="openrouter:live-provider-catalog",
    )
    wrong = client_mod._spend_details(
        {
            "model": "model-x",
            "provider_name": "OtherProvider",
            "tokens_prompt": 10,
            "tokens_completion": 5,
        },
        **common,
    )
    assert wrong["attestation_valid"] is False
    right = client_mod._spend_details(
        {
            "model": "model-x",
            "provider_name": "providerx",
            "tokens_prompt": 10,
            "tokens_completion": 5,
        },
        **common,
    )
    assert right["attestation_valid"] is True


def test_inline_spend_details_refuses_record_served_by_another_provider():
    """#893 twin: _inline_spend_details must not attest inline facts
    served by a provider other than the priced slug; the provider
    match is case-insensitive."""
    common = dict(
        generation_id="gen-893-inline",
        content="[]",
        model="model-x",
        slug="ProviderX",
        max_prompt_tokens=1000,
        max_completion_tokens=100,
        served_model_names=(),
        quantization="not-reported",
        price_policy_id="openrouter:live-provider-catalog",
    )
    wrong_facts = {
        "total_cost": Decimal("0.0011"),
        "provider_name": "OtherProvider",
        "served_models": ["model-x"],
        "selected_model": "model-x",
        "inline_prompt_tokens": 10,
        "inline_completion_tokens": 5,
    }
    _, wrong = client_mod._inline_spend_details(wrong_facts, **common)
    assert wrong["attestation_valid"] is False
    right_facts = dict(wrong_facts, provider_name="providerx")
    _, right = client_mod._inline_spend_details(right_facts, **common)
    assert right["attestation_valid"] is True


def test_inline_spend_details_refuses_garbage_costs():
    """Regression #860: _inline_spend_details attested
    total_cost=Decimal("-1") / "garbage" / NaN as valid and
    returned the garbage as the settle amount — unlike sibling
    _record_cost it never validated finite/non-negative. Invalid
    costs now yield attestation_valid=False and a None settle
    amount; a valid cost still attests (control).
    (Mutation-verified: restoring the raw cost re-fails this
    test.)"""
    common = dict(
        generation_id="gen-860",
        content="[]",
        model="model-x",
        slug="ProviderX",
        max_prompt_tokens=1000,
        max_completion_tokens=100,
        served_model_names=("model-x-dated",),
        quantization="not-reported",
        price_policy_id="p",
    )
    good = {
        "total_cost": Decimal("0.0003"),
        "provider_name": "ProviderX",
        "served_models": ["model-x-dated"],
        "selected_model": "model-x-dated",
        "inline_prompt_tokens": 10,
        "inline_completion_tokens": 20,
    }
    cost, ok = client_mod._inline_spend_details(good, **common)
    assert ok["attestation_valid"] is True
    assert cost == Decimal("0.0003")
    for bad in (
        Decimal("-1"),
        "garbage",
        float("nan"),
        float("inf"),
        True,
        [1],
        {"a": 1},
    ):
        c, details = client_mod._inline_spend_details(
            dict(good, total_cost=bad), **common
        )
        assert details["attestation_valid"] is False, bad
        assert c is None, bad


def test_inline_spend_details_tolerates_non_list_served_models():
    """Regression #860 (crash leg): served_models as a dict/int
    raised KeyError/TypeError out of the builder at
    served_models[0]. A non-list served_models now degrades to
    "no served models reported" (the selected_model/requested
    fallback still applies) instead of crashing.
    (Mutation-verified: dropping the isinstance guard re-raises
    KeyError/TypeError.)"""
    common = dict(
        generation_id="gen-860b",
        content="[]",
        model="model-x",
        slug="ProviderX",
        max_prompt_tokens=1000,
        max_completion_tokens=100,
        served_model_names=("model-x-dated",),
        quantization="not-reported",
        price_policy_id="p",
    )
    # No selected_model: the builder falls back to
    # served_models[0] — exactly where a non-list served_models
    # used to crash (KeyError/TypeError) before the guard.
    # With the guard, a non-list degrades to "none reported"
    # (actual_model None -> invalid, fail-closed, no crash);
    # a real list still names the served model (control).
    base_facts = {
        "total_cost": Decimal("0.0003"),
        "provider_name": "ProviderX",
        "selected_model": None,
        "inline_prompt_tokens": 10,
        "inline_completion_tokens": 20,
    }
    for bad in ({"a": 1}, 5, "model-x-dated", None):
        cost, details = client_mod._inline_spend_details(
            dict(base_facts, served_models=bad), **common
        )
        assert details["attestation_valid"] is False, bad
        assert cost == Decimal("0.0003"), bad
    cost, details = client_mod._inline_spend_details(
        dict(base_facts, served_models=["model-x-dated"]), **common
    )
    assert details["attestation_valid"] is True
    assert cost == Decimal("0.0003")


def test_local_route_retries_with_configured_exponential_backoff(tmp_path, monkeypatch):
    """The local route retries up to its configured attempt count with
    exponential backoff (5 attempts by default)."""
    monkeypatch.chdir(tmp_path)
    sleeps: list[float] = []
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(client_mod.random, "random", lambda: 0.0)
    calls = {"n": 0}
    routes = (
        Route(
            provider="local",
            base_url="http://localhost:8080/v1",
            api_key="local-key",
            models=("auto",),
        ),
    )
    _install_failing_openai(monkeypatch, calls, fail_n=10**9)
    with pytest.raises(RuntimeError, match="boom"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}], _settings(routes=routes), "v1"
        )
    assert calls["n"] == 5
    assert sleeps == [1.0, 2.0, 4.0, 8.0]


def test_local_route_retry_switch_and_attempt_count(tmp_path, monkeypatch):
    """Disabling the switch sends once; a configured count bounds attempts;
    cloud routes keep the existing MAX_ATTEMPTS budget."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    routes = (
        Route(
            provider="local",
            base_url="http://localhost:8080/v1",
            api_key="local-key",
            models=("auto",),
        ),
    )

    calls = {"n": 0}
    _install_failing_openai(monkeypatch, calls, fail_n=10**9)
    with pytest.raises(RuntimeError, match="boom"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            _settings(routes=routes, local_retry_enabled=False),
            "v1",
        )
    assert calls["n"] == 1

    calls = {"n": 0}
    _install_failing_openai(monkeypatch, calls, fail_n=10**9)
    with pytest.raises(RuntimeError, match="boom"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            _settings(routes=routes, local_retry_attempts=3),
            "v2",
        )
    assert calls["n"] == 3

    cloud = (
        Route(
            provider="t",
            base_url="https://example.invalid/v1",
            api_key="k",
            models=("m",),
        ),
    )
    calls = {"n": 0}
    _install_failing_openai(monkeypatch, calls, fail_n=10**9)
    with pytest.raises(RuntimeError, match="boom"):
        client_mod.chat(
            [{"role": "user", "content": "hi"}],
            _settings(routes=cloud, local_retry_enabled=False),
            "v3",
        )
    assert calls["n"] == client_mod.MAX_ATTEMPTS


def test_budget_fingerprint_hostile_messages_refuse_not_crash():
    """Regression #1243: _budget_request_fingerprint crashed raw
    (RecursionError/TypeError) on hostile messages before any
    reserve. It must fail closed as UnpriceableRoute (the
    write-ahead identity is never fabricated)."""
    import pytest as _pytest

    from engine import providers as _providers
    from engine.client import _budget_request_fingerprint

    deep = {}
    cur = deep
    for _ in range(3000):
        cur["a"] = {}
        cur = cur["a"]
    for msgs in ([{"content": deep}], [{"content": {1, 2}}]):
        with _pytest.raises(_providers.UnpriceableRoute):
            _budget_request_fingerprint(
                "m", "v6", None, msgs, "prov", 100, "max_tokens", None
            )


def test_spend_details_coerces_float_token_counts_1465():
    """Regression #1465: a generation record parsed with
    parse_float=Decimal turned 100.0 token counts into Decimal values
    stored raw in spend details, failing settle_attempt's JSON dump.
    Non-int token counts now become None (attestation stays invalid)."""
    import json
    from decimal import Decimal

    details = client_mod._spend_details(
        {
            "model": "m",
            "provider_name": "p",
            "tokens_prompt": Decimal("100.0"),
            "tokens_completion": Decimal("50.0"),
        },
        actual_cost=Decimal("0.001"),
        generation_id="gen-1",
        content="hi",
        model="m",
        slug="p",
        max_prompt_tokens=1000,
        max_completion_tokens=1000,
        quantization="fp16",
        price_policy_id="pp",
    )
    assert details["prompt_tokens"] is None
    assert details["completion_tokens"] is None
    assert details["attestation_valid"] is False
    json.dumps(details)


def test_legacy_malformed_json_response_is_not_retried_1496(monkeypatch):
    """Regression #1496: a 200 with a non-JSON body raised raw
    JSONDecodeError and burned the full retry loop (6 sends + backoff).
    Decode failures are now a single-send typed route failure."""
    fake_openai = types.ModuleType("openai")
    calls = {"n": 0}

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            raise json.JSONDecodeError("Expecting value", "not json{", 0)

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 4)
    with pytest.raises(RuntimeError, match="malformed JSON") as excinfo:
        client_mod.chat([{"role": "user", "content": "hi"}], _settings(), "v1")
    assert isinstance(excinfo.value, client_mod._MalformedResponse)
    assert isinstance(excinfo.value, client_mod._DeterministicRefusal)
    assert calls["n"] == 1


def test_legacy_openai_client_disables_redirects_483(tmp_path, monkeypatch):
    """Regression #483: the legacy (non-budgeted) OpenAI client followed
    redirects, forwarding the full prompt body to the redirect target.
    It must pass a DefaultHttpxClient(follow_redirects=False), matching
    the budgeted path."""
    monkeypatch.chdir(tmp_path)
    fake_openai = types.ModuleType("openai")
    seen = {}
    sentinel = object()

    def make_http_client(**kwargs):
        seen["http_client_kwargs"] = kwargs
        return sentinel

    class _Client:
        def __init__(self, **kwargs):
            seen["openai_kwargs"] = kwargs
            self.chat = types.SimpleNamespace(completions=_FakeCompletions(seen))

        def close(self):
            pass

    fake_openai.OpenAI = _Client
    fake_openai.DefaultHttpxClient = make_http_client
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    msgs = [{"role": "user", "content": "hi"}]
    assert client_mod.chat(msgs, _settings(), "v1") == "[]"
    assert seen["http_client_kwargs"] == {"follow_redirects": False}
    assert seen["openai_kwargs"]["http_client"] is sentinel


def test_legacy_content_parts_are_normalized_and_cached_279(tmp_path, monkeypatch):
    """Regression #279: OpenAI content-parts lists are valid assistant
    content; they must be joined to text, cached as a string and served on
    the next call instead of violating chat() -> str / re-billing forever."""
    monkeypatch.chdir(tmp_path)
    fake_openai = types.ModuleType("openai")
    calls = {"n": 0}
    parts = [
        {"type": "text", "text": "[]"},
        {"type": "image_url", "image_url": {"url": "x"}},
    ]

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content=parts))
                ]
            )

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    msgs = [{"role": "user", "content": "hi"}]
    assert client_mod.chat(msgs, _settings(), "v1") == "[]"
    assert client_mod.chat(msgs, _settings(), "v1") == "[]"
    assert calls["n"] == 1  # second call served from the string cache
    cached = list((tmp_path / "data/cache").glob("*.json"))
    assert len(cached) == 1
    assert json.loads(cached[0].read_text())["content"] == "[]"


@pytest.mark.parametrize(
    "bad",
    [
        [{"type": "text", "text": 123}],
        ["plain string part"],
        {"type": "text", "text": "[]"},
        123,
    ],
)
def test_legacy_non_text_content_is_deterministic_provider_error_279(
    tmp_path, monkeypatch, bad
):
    """Regression #279: a non-string, non-content-parts answer is a
    provider error: deterministic (one send, typed refusal), never returned
    as non-str and never cached."""
    monkeypatch.chdir(tmp_path)
    fake_openai = types.ModuleType("openai")
    calls = {"n": 0}

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content=bad))
                ]
            )

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=_Completions())

        def close(self):
            pass

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setattr(client_mod.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(client_mod, "MAX_ATTEMPTS", 3)
    msgs = [{"role": "user", "content": "hi"}]
    with pytest.raises(Exception, match="non-text message content") as excinfo:
        client_mod.chat(msgs, _settings(), "v1")
    assert isinstance(excinfo.value, client_mod._MalformedResponse)
    assert calls["n"] == 1
    assert list((tmp_path / "data/cache").glob("*.json")) == []


def test_legacy_close_failure_does_not_discard_billed_response_422(
    tmp_path, monkeypatch
):
    """Regression #422: a close() error must not replace a successful answer."""
    monkeypatch.chdir(tmp_path)
    fake_openai = types.ModuleType("openai")

    class _CloseBoomClient:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=_FakeCompletions({"n": 0}))

        def close(self):
            raise RuntimeError("close boom")

    fake_openai.OpenAI = _CloseBoomClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    assert (
        client_mod.chat([{"role": "user", "content": "hi"}], _settings(), "v1") == "[]"
    )


def test_legacy_openai_client_disables_sdk_internal_retries_344(tmp_path, monkeypatch):
    """Regression #344: the legacy path constructed OpenAI() without
    max_retries=0, so the SDK's default 2 internal retries multiplied the
    manual MAX_ATTEMPTS=6 loop into up to 18 sends per route. The budgeted
    path already passes max_retries=0; the legacy path must too."""
    monkeypatch.chdir(tmp_path)
    captured = {}
    fake_openai = types.ModuleType("openai")

    class _FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=lambda **k: types.SimpleNamespace(
                        choices=[
                            types.SimpleNamespace(
                                message=types.SimpleNamespace(content="[]")
                            )
                        ]
                    )
                )
            )

        def close(self):
            pass

    fake_openai.OpenAI = _FakeClient
    fake_openai.DefaultHttpxClient = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    assert (
        client_mod.chat([{"role": "user", "content": "hi"}], _settings(), "v1") == "[]"
    )
    assert captured.get("max_retries") == 0


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("encoding", ["gzip", "deflate", "identity"])
def test_capped_response_is_decoded_exactly_once_1493(encoding, stream):
    """iter_bytes() already undoes every encoding, so the rebuilt response
    must carry the plain body whatever encoding the server chose."""
    import gzip
    import zlib

    import httpx2

    from engine.client import _cap_sdk_response_size

    plain = b'{"ok": true}' * 50
    encode = {"gzip": gzip.compress, "deflate": zlib.compress, "identity": bytes}
    headers = {} if encoding == "identity" else {"content-encoding": encoding}

    def handler(request):
        return httpx2.Response(200, headers=headers, content=encode[encoding](plain))

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as http_client:
        _cap_sdk_response_size(http_client)
        request = http_client.build_request("GET", "https://example.test/")
        response = http_client.send(request, stream=stream)
        assert response.read() == plain
        assert "content-encoding" not in response.headers
        response.close()


@pytest.mark.parametrize("api_key", ["", "real-key"])
def test_keyless_route_sends_no_authorization_header(api_key, tmp_path, monkeypatch):
    """A keyless endpoint rejects a made-up bearer token with 401, so a
    route without a key must send no Authorization header at all. Uses
    the real SDK: a stub client cannot show what reaches the wire."""
    import httpx2
    import openai

    monkeypatch.chdir(tmp_path)
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx2.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "[]"},
                    }
                ],
            },
        )

    real_client = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kw: real_client(transport=httpx2.MockTransport(handler), **kw),
    )
    route = Route(
        provider="kilo",
        base_url="https://keyless.test/v1",
        models=("m",),
        api_key=api_key,
    )
    settings = dataclasses.replace(
        _settings(),
        base_url=route.base_url,
        api_key=api_key,
        model="m",
        routes=(route,),
    )
    assert client_mod.chat([{"role": "user", "content": "hi"}], settings, "v1") == "[]"
    assert seen == [f"Bearer {api_key}" if api_key else None]
