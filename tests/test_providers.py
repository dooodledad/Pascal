"""Tests for cheapest-provider pinning (engine/providers.py).

The blended rate, eligibility filters, and the pin shape are the
contract; the catalog fetch is mocked so tests never touch the network.
"""

from __future__ import annotations

import email.message
import json
import threading
import urllib.error
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from engine import providers


def _ep(name, prompt, completion, status=0, **extra):
    e = {
        "name": f"{name} | m-v",
        "provider_name": name,
        "status": status,
        "pricing": {"prompt": prompt, "completion": completion},
    }
    e.update(extra)
    return e


ENDPOINTS = {
    "data": {
        "endpoints": [
            _ep("PricyPrompt", "0.0000001", "0.0000001"),
            _ep("CheapBlend", "0.00000004", "0.00000012"),
            _ep("Expensive", "0.000001", "0.000001"),
        ]
    }
}


@pytest.fixture(autouse=True)
def clear_catalog_cache():
    providers._catalog_cache.clear()
    yield
    providers._catalog_cache.clear()


# ── blended rate ──────────────────────────────────────────────────────


def test_blended_rate_applies_pricing_discount():
    """Regression #1005: Crusoe-shaped pricing with discount 0.2."""
    pricing = {"prompt": "0.00000012", "completion": "0.0000004", "discount": 0.2}
    assert providers.blended_rate(pricing) == pytest.approx(0.000000208)
    # No discount keeps the undiscounted blend.
    assert providers.blended_rate(
        {"prompt": "0.00000012", "completion": "0.0000004"}
    ) == pytest.approx(0.00000026)
    # Markup / out-of-range / bool discounts are unusable, never under-reserve.
    for bad in (-0.1, 1.0, True, "x"):
        assert (
            providers.blended_rate(
                {"prompt": "0.00000012", "completion": "0.0000004", "discount": bad}
            )
            is None
        )


def test_cost_bounds_apply_pricing_discount(monkeypatch):
    """Regression #1005: bounded rates are discounted; markup refuses."""
    ep = _ep(
        "Crusoe",
        "0.00000012",
        "0.0000004",
        context_length=4000,
        max_prompt_tokens=3000,
        supported_parameters=["max_completion_tokens"],
    )
    ep["pricing"]["discount"] = 0.2
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: [ep])
    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1", "m/x", "Crusoe", "k"
    )
    assert bounds.prompt_rate == Decimal("0.000000096")
    assert bounds.completion_rate == Decimal("0.00000032")
    ep["pricing"]["discount"] = -0.1
    with pytest.raises(providers.UnpriceableRoute):
        providers.provider_cost_bounds(
            "https://openrouter.ai/api/v1", "m/x", "Crusoe", "k"
        )


def test_blended_rate_equal_weights():
    assert (
        providers.blended_rate({"prompt": "0.0000002", "completion": "0.0000004"})
        == 0.0000003
    )


@pytest.mark.parametrize(
    "pricing",
    [
        {},
        {"prompt": "x", "completion": "y"},
        {"prompt": None, "completion": None},
        None,
    ],
)
def test_blended_rate_unpriced_returns_none(pricing):
    assert providers.blended_rate(pricing) is None


@pytest.mark.parametrize(
    "pricing",
    [
        {"prompt": "-0.001", "completion": "-0.001"},
        {"prompt": "-0.001", "completion": "0.001"},
        {"prompt": "0.001", "completion": "-0.001"},
        {"prompt": True, "completion": True},
        {"prompt": True, "completion": "0.001"},
        {"prompt": "0.001", "completion": False},
    ],
)
def test_blended_rate_rejects_negative_and_bool_prices_177(pricing):
    """Regression #177: negative catalog prices must not produce a negative
    blended rate (they would win cheapest selection and pass any cap), and
    JSON booleans must not coerce via float(True)==1.0. Both are unusable
    pricing → None. Mutation-verified: without the <0 / bool guards the
    negative rows return a negative rate and bool rows return 1.0."""
    assert providers.blended_rate(pricing) is None


@pytest.mark.parametrize("rate", ["NaN", "Infinity", "-Infinity", 10**400])
def test_blended_rate_rejects_non_finite_and_overflow(rate):
    """NaN compares false against everything, so a NaN-priced candidate
    would silently win the min(); an oversized int overflows float()."""
    assert providers.blended_rate({"prompt": rate, "completion": rate}) is None


def test_nan_first_does_not_poison_selection():
    """A non-finite first candidate must not stay selected against a
    later finite one."""
    eps = [_ep("Invalid", "NaN", "NaN"), _ep("Valid", "0.0000001", "0.0000001")]
    assert providers.cheapest_provider_slug(eps) == "Valid"


# ── provider slug ─────────────────────────────────────────────────────


def test_provider_slug_prefers_provider_name():
    assert (
        providers._provider_slug(
            {"provider_name": "Sail Research", "name": "Sail Research | v"}
        )
        == "Sail Research"
    )


def test_provider_slug_falls_back_to_name_prefix():
    assert (
        providers._provider_slug({"name": "StreamLake | z-ai/glm-5.3-flash-20260826"})
        == "StreamLake"
    )
    assert providers._provider_slug({"name": "StreamLake"}) == "StreamLake"


def test_provider_slug_none_when_unidentifiable():
    assert providers._provider_slug({}) is None
    assert providers._provider_slug({"name": "   "}) is None


def test_provider_slug_none_when_name_prefix_blank():
    """A blank provider prefix is no slug, not an empty-string one (#454)."""
    assert providers._provider_slug({"name": " | m/x-1"}) is None
    assert providers._provider_slug({"name": "   | m/x-1"}) is None
    # A usable dedicated field still wins over a blank-prefixed name.
    assert (
        providers._provider_slug({"provider_name": "Good", "name": " | m/x-1"})
        == "Good"
    )


def test_blank_prefix_row_does_not_shadow_legitimate_provider():
    """The cheapest row with a blank provider prefix must not win (#454)."""
    eps = [
        {
            "name": " | m/x-1",
            "status": 0,
            "pricing": {"prompt": "0.0000001", "completion": "0.0000001"},
        },
        _ep("Good", "0.001", "0.001"),
    ]
    assert providers.cheapest_provider_slug(eps) == "Good"
    candidates = providers._endpoint_candidates(eps)
    assert [c[3] for c in candidates] == ["Good"]


# ── eligibility: status, capacity, price ──────────────────────────────


def test_cheapest_slug_picks_lowest_blend():
    assert (
        providers.cheapest_provider_slug(ENDPOINTS["data"]["endpoints"]) == "CheapBlend"
    )


def test_disrupted_provider_is_skipped():
    """status != 0 plus allow_fallbacks: false strands the request; the
    cheapest live endpoint for the benchmark model is currently -2, so
    this filter is load-bearing."""
    eps = [
        _ep("CheapButDisrupted", "0.00000001", "0.00000001", status=-2),
        _ep("Healthy", "0.0000001", "0.0000001"),
    ]
    assert providers.cheapest_provider_slug(eps) == "Healthy"


def test_provider_pin_never_pins_empty_slug():
    """provider_pin emits no pin when only blank-prefix rows exist (#454)."""
    import unittest.mock as mock

    eps = [
        {
            "name": " | m/x-1",
            "status": 0,
            "pricing": {"prompt": "0.0000001", "completion": "0.0000001"},
        }
    ]
    with mock.patch.object(providers, "fetch_endpoints", return_value=eps):
        assert (
            providers.provider_pin("https://openrouter.ai/api", "m/x-1", "key") is None
        )


def test_duplicate_slug_rows_price_the_slug_at_its_worst_row():
    """A slug with a cheap row and a dear row is priced at the dear
    row: a provider pin selects the upstream, not the row (#452)."""
    eps = [
        _ep("Dup", "0.0000001", "0.0000001"),  # $0.10/Mtok blended
        _ep("Dup", "0.00002", "0.00002"),  # $20/Mtok blended
        _ep("Good", "0.000001", "0.000001"),  # $1.00/Mtok blended
    ]
    candidates = providers._endpoint_candidates(eps)
    assert [(round(c[0] * 1e6, 2), c[3]) for c in candidates] == [
        (20.0, "Dup"),
        (1.0, "Good"),
    ]  # catalog order of each slug's first row; Dup priced at $20


def test_duplicate_slug_cap_checked_against_worst_row():
    """The cap must refuse a slug whose dearest serveable row is over
    it, even when its cheapest row is under (#452)."""
    eps = [
        _ep("Dup", "0.0000001", "0.0000001"),
        _ep("Dup", "0.00002", "0.00002"),
    ]
    cap = 0.30 / 1_000_000  # $0.30/Mtok
    with pytest.raises(providers.OverBudgetError):
        providers.cheapest_provider_slug(eps, max_rate=cap)
    # ...while a cap above the worst row still passes and pins Dup.
    assert providers.cheapest_provider_slug(eps, max_rate=25.0 / 1_000_000) == "Dup"


def test_duplicate_slug_does_not_win_selection_on_its_cheap_row():
    """Selection compares slugs at worst-row rates, so a legitimately
    cheaper single-row provider beats a dup slug whose dearest row
    costs more (#452). (Dup at $20/Mtok vs Good at $1/Mtok.)"""
    eps = [
        _ep("Dup", "0.0000001", "0.0000001"),
        _ep("Dup", "0.00002", "0.00002"),
        _ep("Good", "0.000001", "0.000001"),
    ]
    assert providers.cheapest_provider_slug(eps) == "Good"


def test_all_disrupted_returns_none():
    eps = [_ep("A", "0.00000001", "0.00000001", status=-2)]
    assert providers.cheapest_provider_slug(eps) is None


@pytest.mark.parametrize("status", ["missing", None, False, 0.0, "0", 1, -2])
def test_endpoint_is_eligible_only_with_explicit_integer_zero_status(
    monkeypatch, status
):
    endpoint = _ep("A", "0.00000001", "0.00000001")
    if status == "missing":
        endpoint.pop("status")
    else:
        endpoint["status"] = status
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *_: [endpoint])

    assert (
        providers.select_target("https://openrouter.ai/api/v1", ["m/x"], "test-key")
        is None
    )
    with pytest.raises(providers.UnpriceableRoute, match="no eligible endpoint"):
        providers.provider_cost_bounds(
            "https://openrouter.ai/api/v1", "m/x", "A", "test-key"
        )


def test_unpriced_and_slugless_skipped():
    eps = ENDPOINTS["data"]["endpoints"] + [
        {"pricing": {"prompt": "0", "completion": "0"}},  # no slug
        _ep("NoPrice", None, None) | {"pricing": {}},  # unpriced
    ]
    assert providers.cheapest_provider_slug(eps) == "CheapBlend"


def test_capacity_moves_pin_to_provider_that_fits():
    """Providers serve the same model at different context sizes; a pin
    on a too-small provider fails outright when fallbacks are off."""
    eps = [
        _ep("Small", "0.00000001", "0.00000001", context_length=4096),
        _ep("Large", "0.0000001", "0.0000001", context_length=200000),
    ]
    small_prompt = providers.estimate_prompt_tokens(
        [{"role": "user", "content": "x" * 300}]
    )  # ~100 tokens
    big_prompt = providers.estimate_prompt_tokens(
        [{"role": "user", "content": "x" * 60000}]
    )  # ~20000 tokens
    assert providers.cheapest_provider_slug(eps, small_prompt) == "Small"
    assert providers.cheapest_provider_slug(eps, big_prompt) == "Large"


def test_capacity_too_small_everywhere_drops_pin():
    eps = [_ep("A", "0.00000001", "0.00000001", context_length=4096)]
    big_prompt = providers.estimate_prompt_tokens(
        [{"role": "user", "content": "x" * 60000}]
    )
    assert providers.cheapest_provider_slug(eps, big_prompt) is None


def test_capacity_filter_keeps_worst_rate_across_all_rows_1570():
    """Regression #1570: the capacity filter ran before worst-rate
    grouping, so a cheap too-small row priced a slug while its pin could
    still serve the dearest row. Group over every priced healthy row
    first, then drop slugs with no capacity-fitting row."""
    eps = [
        _ep("Dup", "0.00000005", "0.00000005", context_length=200000),
        _ep("Dup", "0.000005", "0.000005", context_length=4096),
    ]
    candidates = providers._endpoint_candidates(eps, est_prompt_tokens=4000)
    assert [(c[0], c[3]) for c in candidates] == [(5e-06, "Dup")]
    with pytest.raises(providers.OverBudgetError):
        providers.cheapest_provider_slug(eps, est_prompt_tokens=4000, max_rate=1e-06)
    # A fitting cheaper slug now wins instead of the mispriced Dup.
    eps_with_fit = eps + [_ep("Fit", "0.00000025", "0.00000025", context_length=200000)]
    assert (
        providers.cheapest_provider_slug(
            eps_with_fit, est_prompt_tokens=4000, max_rate=1e-06
        )
        == "Fit"
    )
    # A slug with no capacity-fitting row at all is still dropped.
    small = [_ep("Tiny", "0.00000005", "0.00000005", context_length=4096)]
    assert providers._endpoint_candidates(small, est_prompt_tokens=4000) == []


def test_capacity_uses_stricter_of_two_fields():
    ep = _ep(
        "A", "0.00000001", "0.00000001", context_length=200000, max_prompt_tokens=4096
    )
    assert providers._usable_capacity(ep) == 4096
    assert not providers._capacity_fits(ep, 4000)


@pytest.mark.parametrize("capacity", [None, "1048576", 0, True, 1048576.5])
def test_unusable_capacity_field_treated_as_unstated(capacity):
    """Only real ints act; malformed fields leave the endpoint eligible
    rather than filtering on data the payload does not provide."""
    ep = _ep("A", "0.00000001", "0.00000001", context_length=capacity)
    assert providers._usable_capacity(ep) is None
    assert providers._capacity_fits(ep, 10**6)


def test_huge_capacity_integer_does_not_overflow_240():
    """Regression #240: capacity * CAPACITY_MARGIN converted a huge JSON
    int (10**400) to float and raised OverflowError, killing provider
    selection instead of treating the capacity as ample."""
    huge = 10**400
    for ep in (
        _ep("HugePrompt", "0.0000001", "0.0000001", max_prompt_tokens=huge),
        _ep("HugeContext", "0.0000001", "0.0000001", context_length=huge),
    ):
        assert providers._capacity_fits(ep, 1000) is True
        assert providers.cheapest_provider_slug([ep], est_prompt_tokens=1000)
    # Normal boundary semantics are unchanged (10000 * 0.9 == 9000).
    normal = _ep("Normal", "0.0000001", "0.0000001", context_length=10000)
    assert providers._capacity_fits(normal, 9000) is True
    assert providers._capacity_fits(normal, 9001) is False


def test_capacity_boundary_at_margin():
    ep = _ep("A", "0.00000001", "0.00000001", context_length=10000)
    assert providers._capacity_fits(ep, 9000)  # 10000 * 0.9 == 9000
    assert not providers._capacity_fits(ep, 9001)


# ── prompt-size estimate ──────────────────────────────────────────────


def test_estimate_prompt_tokens_conservative():
    msgs = [{"role": "user", "content": "x" * 3000}]
    est = providers.estimate_prompt_tokens(msgs)
    assert est == 1000  # chars/3


def test_estimate_prompt_tokens_counts_non_ascii_utf8_bytes_1572():
    """Regression #1572: the string branch counted codepoints, so CJK
    and emoji prompts were badly undercounted against provider
    capacity. Count UTF-8 bytes; ASCII is unchanged."""
    assert (
        providers.estimate_prompt_tokens([{"role": "user", "content": "x" * 3000}])
        == 1000
    )
    # 3000 CJK chars = 9000 UTF-8 bytes -> 3000 tokens.
    assert (
        providers.estimate_prompt_tokens([{"role": "user", "content": "中" * 3000}])
        == 3000
    )
    # 3000 emoji = 12000 UTF-8 bytes -> 4000 tokens.
    assert (
        providers.estimate_prompt_tokens([{"role": "user", "content": "😀" * 3000}])
        == 4000
    )


def test_estimate_prompt_tokens_multimodal_content():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "y" * 90}]}]
    assert providers.estimate_prompt_tokens(msgs) > 0


def test_estimate_prompt_tokens_empty():
    assert providers.estimate_prompt_tokens([]) == 0
    assert providers.estimate_prompt_tokens([{"role": "user"}]) == 0


# ── the pin ───────────────────────────────────────────────────────────


def test_provider_pin_shape_and_selection(monkeypatch):
    monkeypatch.setattr(
        providers,
        "fetch_endpoints",
        lambda base_url, model, api_key: ENDPOINTS["data"]["endpoints"],
    )
    pin = providers.provider_pin("https://openrouter.ai/api/v1", "m/x", "k")
    assert pin == {"provider": {"only": ["CheapBlend"], "allow_fallbacks": False}}


def test_provider_pin_caches_per_model(monkeypatch):
    calls = []

    def fake_fetch(base_url, model, api_key):
        calls.append(model)
        return ENDPOINTS["data"]["endpoints"]

    monkeypatch.setattr(providers, "fetch_endpoints", fake_fetch)
    for _ in range(3):
        providers.provider_pin("https://openrouter.ai/api/v1", "m/x", "k")
    assert calls == ["m/x"]  # one catalog fetch, then served from cache


def test_provider_pin_reselects_without_refetch(monkeypatch):
    """Eligibility is re-evaluated per call against the cached catalog —
    a prompt-size change re-selects with no second fetch."""
    fetches = []
    eps = [
        _ep("Small", "0.00000001", "0.00000001", context_length=4096),
        _ep("Large", "0.0000001", "0.0000001", context_length=200000),
    ]
    monkeypatch.setattr(
        providers, "fetch_endpoints", lambda *a: (fetches.append(1), eps)[1]
    )
    small = providers.provider_pin("https://openrouter.ai/api/v1", "m/x", "k", 100)
    big = providers.provider_pin("https://openrouter.ai/api/v1", "m/x", "k", 10**6)
    assert small is not None and small["provider"]["only"] == ["Small"]
    assert big is None
    assert len(fetches) == 1


def test_provider_pin_free_model_never_pinned(monkeypatch):
    def fail(*a, **kw):
        raise AssertionError("catalog must not be queried for :free models")

    monkeypatch.setattr(providers, "fetch_endpoints", fail)
    assert (
        providers.provider_pin("https://openrouter.ai/api/v1", "m/x:free", "k") is None
    )


def test_provider_pin_none_when_catalog_empty(monkeypatch):
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a, **kw: [])
    assert providers.provider_pin("https://openrouter.ai/api/v1", "m/x", "k") is None


def test_catalog_keys_on_the_full_model_ref(monkeypatch):
    """Variants own their endpoint lists (:free/:floor/:batch verified
    live; a suffix must never be stripped or the variant would inherit
    the base id's prices)."""
    seen = {}

    class _Resp:
        def __init__(self):
            self._b = b'{"data": {"endpoints": []}}'

        def read(self):
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_open(req, timeout=None):
        seen["url"] = req.full_url
        return _Resp()

    _patch_catalog_open(monkeypatch, fake_open)
    providers.fetch_endpoints(
        "https://openrouter.ai/api/v1", "nvidia/nemotron-3-ultra-550b-a55b:free", "k"
    )
    assert seen["url"].endswith(
        "/models/nvidia/nemotron-3-ultra-550b-a55b:free/endpoints"
    )


def test_select_target_prices_free_variant_from_its_own_catalog(monkeypatch):
    monkeypatch.setattr(
        providers,
        "fetch_endpoints",
        _catalog(
            {
                "m/paid": [_ep("P", "0.000001", "0.000001")],
                "m/free:free": [_ep("F", "0", "0")],  # the variant's OWN endpoints
            }
        ),
    )
    picked = providers.select_target(
        "https://openrouter.ai/api/v1", ["m/paid", "m/free:free"], "k"
    )
    assert picked == ("m/free:free", "F", 0.0)


def test_select_target_free_variant_with_no_catalog_does_not_rank(monkeypatch):
    """A ``:free`` ref with no endpoint list of its own is skipped — it
    must not inherit the base model's paid prices."""
    monkeypatch.setattr(
        providers,
        "fetch_endpoints",
        _catalog(
            {
                "m/paid": [_ep("P", "0.000001", "0.000001")],
                "m/ghost:free": [],  # no free variant served
            }
        ),
    )
    picked = providers.select_target(
        "https://openrouter.ai/api/v1", ["m/paid", "m/ghost:free"], "k"
    )
    assert picked == ("m/paid", "P", 0.000001)


@pytest.mark.parametrize(
    "base_url, expected",
    [
        ("https://openrouter.ai/api/v1", True),
        ("https://integrate.api.nvidia.com/v1", False),
        ("https://openrouter.ai.attacker.invalid/v1", False),
        ("https://attacker.invalid/openrouter.ai/v1", False),
        ("http://openrouter.ai/api/v1", False),
    ],
)
def test_is_openrouter_requires_the_official_https_host(base_url, expected):
    assert providers.is_openrouter(base_url) is expected


# ── latency/throughput metadata ───────────────────────────────────────


@pytest.mark.parametrize(
    "value,expected",
    [
        ("12.5", 12.5),
        (12, 12.0),
        (0, 0.0),
        (None, None),
        (True, None),
        (False, None),
        ("x", None),
        ("NaN", None),
        ("-1", None),
        (float("inf"), None),
        (float("-inf"), None),
        (10**400, None),
    ],
)
def test_meta_float_coercion(value, expected):
    """Garbage metadata is treated as absent so it can never win a
    tie-break it should not even enter."""
    assert providers._meta_float(value) == expected


# ── upstream allowlist ────────────────────────────────────────────────


def test_allowlist_restricts_candidates_case_insensitively():
    eps = [
        _ep("StreamLake", "0.0000001", "0.0000001"),
        _ep("Other", "0.00000001", "0.00000001"),
    ]
    assert (
        providers.cheapest_provider_slug(eps, allowed_providers=("streamlake",))
        == "StreamLake"
    )
    assert providers.cheapest_provider_slug(eps, allowed_providers=("Nobody",)) is None


def test_allowlist_blank_only_fails_closed_290():
    """Regression #290: a non-empty allowlist that filters to nothing
    (blank/None entries) used to become unrestricted, failing open to any
    provider. It now names no provider, so nothing is eligible."""
    eps = [_ep("Evil", "0.0000001", "0.0000001")]
    for blank in (("", "  "), ("", None), ("\t",), [" "]):
        assert providers.cheapest_provider_slug(eps, allowed_providers=blank) is None
        assert providers._endpoint_candidates(eps, allowed_providers=blank) == []
    # No restriction passed at all remains unrestricted.
    assert providers.cheapest_provider_slug(eps, allowed_providers=()) == "Evil"
    assert providers.cheapest_provider_slug(eps) == "Evil"
    # Blank entries alongside a real slug still restrict to that slug.
    assert (
        providers.cheapest_provider_slug(eps, allowed_providers=("", "evil")) == "Evil"
    )
    assert (
        providers._endpoint_candidates(eps, allowed_providers=("", "evil"))[0][3]
        == "Evil"
    )


# ── price cap ─────────────────────────────────────────────────────────


def test_cap_boundary_equal_passes_above_raises():
    eps = [_ep("A", "0.0000003", "0.0000003")]  # blended $0.30/Mtok
    assert providers.cheapest_provider_slug(eps, max_rate=0.3e-6) == "A"
    with pytest.raises(providers.OverBudgetError):
        providers.cheapest_provider_slug(eps, max_rate=0.29e-6)


def test_cap_with_no_eligible_candidate_degrades_not_raises():
    """A catalog with nothing eligible is today's unpinned degradation —
    only a KNOWN over-cap price refuses the route."""
    eps = [_ep("A", "0.00000001", "0.00000001", status=-2)]
    assert providers.cheapest_provider_slug(eps, max_rate=0.0) is None


def test_provider_pin_honors_cap(monkeypatch):
    monkeypatch.setattr(
        providers, "fetch_endpoints", lambda *a: ENDPOINTS["data"]["endpoints"]
    )
    # cheapest blend in ENDPOINTS is $0.08/Mtok
    assert (
        providers.provider_pin(
            "https://openrouter.ai/api/v1", "m/x", "k", max_rate=0.08e-6
        )
        is not None
    )
    with pytest.raises(providers.OverBudgetError):
        providers.provider_pin(
            "https://openrouter.ai/api/v1", "m/x", "k", max_rate=0.05e-6
        )


def test_provider_pin_honors_allowlist(monkeypatch):
    monkeypatch.setattr(
        providers, "fetch_endpoints", lambda *a: ENDPOINTS["data"]["endpoints"]
    )
    pin = providers.provider_pin(
        "https://openrouter.ai/api/v1", "m/x", "k", allowed_providers=("PricyPrompt",)
    )
    assert pin == {"provider": {"only": ["PricyPrompt"], "allow_fallbacks": False}}


# ── equal-price tie-break: latency, then throughput ───────────────────


def test_equal_price_breaks_on_lower_latency():
    eps = [
        _ep("Slow", "0.0000001", "0.0000001", latency=2.0, throughput=100.0),
        _ep("Fast", "0.0000001", "0.0000001", latency=0.5, throughput=100.0),
    ]
    assert providers.cheapest_provider_slug(eps) == "Fast"


def test_equal_price_and_latency_breaks_on_higher_throughput():
    eps = [
        _ep("Slower", "0.0000001", "0.0000001", latency=1.0, throughput=50.0),
        _ep("Faster", "0.0000001", "0.0000001", latency=1.0, throughput=80.0),
    ]
    assert providers.cheapest_provider_slug(eps) == "Faster"


def test_boolean_metadata_never_wins_tie_break_691():
    """Regression #691 (and #241): JSON booleans in latency/throughput
    metadata passed float() (True->1.0, False->0.0), making a False row
    look instant and win every equal-price tie-break. Booleans are not
    numbers here and must read as absent."""
    for endpoint in (
        {"latency": False},
        {"latency": True},
        {"latency_last_30m": {"p50": False}},
        {"latency_last_30m": {"p50": True}},
    ):
        assert providers._endpoint_latency(endpoint) is None, endpoint
    for endpoint in (
        {"throughput": False},
        {"throughput": True},
        {"throughput_last_30m": {"p50": False}},
        {"throughput_last_30m": {"p50": True}},
    ):
        assert providers._endpoint_throughput(endpoint) is None, endpoint

    bool_row = _ep("BoolRow", "0.0000001", "0.0000001", latency=False, throughput=False)
    honest = _ep("Honest", "0.0000001", "0.0000001", latency=5000.0, throughput=10.0)
    assert providers.cheapest_provider_slug([bool_row, honest]) == "Honest"


def test_unreported_metadata_ranks_last():
    eps = [
        _ep("NoMeta", "0.0000001", "0.0000001"),
        _ep("WithMeta", "0.0000001", "0.0000001", latency=5.0, throughput=1.0),
    ]
    assert providers.cheapest_provider_slug(eps) == "WithMeta"


def test_tie_break_reads_live_percentile_stats():
    """The live payload reports latency/throughput as last-30m percentile
    objects, not flat numbers — the p50s decide the tie."""
    eps = [
        {
            "name": "Morph | m",
            "provider_name": "Morph",
            "status": 0,
            "pricing": {"prompt": "0.0000001", "completion": "0.0000001"},
            "latency_last_30m": {"p50": 2344, "p99": 28707},
            "throughput_last_30m": {"p50": 10, "p99": 2},
        },
        {
            "name": "Reka | m",
            "provider_name": "Reka",
            "status": 0,
            "pricing": {"prompt": "0.0000001", "completion": "0.0000001"},
            "latency_last_30m": {"p50": 1202, "p99": 8087},
            "throughput_last_30m": {"p50": 31, "p99": 5},
        },
    ]
    assert providers.cheapest_provider_slug(eps) == "Reka"  # lower p50 latency


def test_live_p50_outranks_flat_latency_and_throughput_498():
    """Regression #498: the documented primary evidence is the last-30m
    p50, so a flat latency/throughput number — even a fast-looking one —
    must not outrank a measured median. Reordering the fallback ahead of
    the p50 branch reintroduces the bug and this test pins it."""
    endpoint = {
        "latency": 1.0,
        "latency_last_30m": {"p50": 9999},
        "throughput": 9999.0,
        "throughput_last_30m": {"p50": 2},
    }
    assert providers._endpoint_latency(endpoint) == 9999.0
    assert providers._endpoint_throughput(endpoint) == 2.0

    # The tie-break follows the same evidence order: a row advertising a
    # flat "instant" latency but a slow measured p50 must lose to a row
    # whose measured p50 is faster.
    eps = [
        _ep(
            "StaleFlat",
            "0.0000001",
            "0.0000001",
            latency=1.0,
            latency_last_30m={"p50": 3000},
        ),
        _ep(
            "MeasuredFast",
            "0.0000001",
            "0.0000001",
            latency=5000.0,
            latency_last_30m={"p50": 1200},
        ),
    ]
    assert providers.cheapest_provider_slug(eps) == "MeasuredFast"


def test_full_tie_keeps_catalog_order():
    eps = [
        _ep("First", "0.0000001", "0.0000001", latency=1.0, throughput=10.0),
        _ep("Second", "0.0000001", "0.0000001", latency=1.0, throughput=10.0),
    ]
    assert providers.cheapest_provider_slug(eps) == "First"


# ── fetch failure policy ──────────────────────────────────────────────


class _FakeResp:
    def __init__(self, body, headers=None):
        self._body = body
        self.headers = headers or {}
        self._offset = 0

    def read(self, size=-1):
        # http.client.HTTPResponse.read(n) semantics (#146): up to n
        # bytes, short reads allowed; read_bounded chunks at 64KiB.
        if size is None or size < 0:
            out = self._body[self._offset :]
            self._offset = len(self._body)
            return out
        out = self._body[self._offset : self._offset + size]
        self._offset += len(out)
        return out

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _patch_catalog_open(monkeypatch, open_fn):
    class FakeOpener:
        def open(self, request, timeout=None):
            return open_fn(request, timeout)

    monkeypatch.setattr(
        providers.urllib.request, "build_opener", lambda *_: FakeOpener()
    )


def test_fetch_endpoints_empty_on_valid_json_non_object(monkeypatch):
    """Round-1 finding 2 (executed): a 200 body that is valid JSON but not
    an object escaped the except-tuple as AttributeError and aborted runs;
    the documented policy degrades ANY fetch failure to [] (unpinned)."""
    _patch_catalog_open(
        monkeypatch, lambda *a, **kw: _FakeResp(b'["unexpected","shape"]')
    )
    assert providers.fetch_endpoints("https://openrouter.ai/api/v1", "m/x", "k") == []


def test_fetch_endpoints_empty_on_oversized_body(monkeypatch):
    """#146: an over-cap catalog body degrades to [] (unpinned)."""
    oversized = b"x" * (providers.MAX_FETCH_BYTES + 1)
    _patch_catalog_open(monkeypatch, lambda *a, **kw: _FakeResp(oversized))
    assert providers.fetch_endpoints("https://openrouter.ai/api/v1", "m/x", "k") == []


def test_canonical_model_slug_none_on_oversized_body(monkeypatch):
    """#146: a 5MB canonical_slug must not be accepted verbatim."""
    payload = json.dumps({"data": {"canonical_slug": "m/" + "x" * 5_000_000}}).encode()
    assert len(payload) > providers.MAX_FETCH_BYTES
    _patch_catalog_open(monkeypatch, lambda *a, **kw: _FakeResp(payload))
    assert (
        providers.canonical_model_slug("https://openrouter.ai/api/v1", "m/x", "k")
        is None
    )


def test_endpoint_candidates_rejects_malformed_allowed_providers_2497():
    """Regression #2497: non-iterable and dict allowlists raised raw
    TypeError / silently used dict keys; both must raise the named error."""
    eps = [_ep("StreamLake", "0.000001", "0.000001")]
    for bad in (123, {"StreamLake": 1}):
        with pytest.raises(TypeError, match="allowed_providers"):
            providers._endpoint_candidates(eps, None, bad)
    with pytest.raises(TypeError, match="allowed_providers"):
        providers.provider_cost_bounds(
            "https://openrouter.ai/api/v1",
            "m",
            "StreamLake",
            "k",
            allowed_providers=123,
        )


def test_generation_stats_raises_on_oversized_body(monkeypatch):
    """#146: over-cap generation record raises ValueError (propagates)."""
    oversized = b"x" * (providers.MAX_FETCH_BYTES + 1)

    class FakeOpener:
        def open(self, request, timeout):
            return _FakeResp(oversized)

    monkeypatch.setattr(
        providers.urllib.request, "build_opener", lambda *_: FakeOpener()
    )
    with pytest.raises(ValueError, match="exceeds"):
        providers.get_generation_stats(
            "https://openrouter.ai/api/v1", "secret-test", "gen-abc"
        )


def test_read_bounded_boundary():
    """#146: exactly-cap passes, cap+1 raises, empty returns b''."""

    class _Chunky:
        def __init__(self, data, chunk=7):
            self._data, self._chunk, self._off = data, chunk, 0

        def read(self, size=-1):
            if self._off >= len(self._data):
                return b""
            n = self._chunk if size < 0 else min(size, self._chunk)
            out = self._data[self._off : self._off + n]
            self._off += len(out)
            return out

    cap = 100
    assert providers.read_bounded(_Chunky(b"x" * cap), cap=cap) == b"x" * cap
    with pytest.raises(ValueError, match="exceeds 100 byte cap"):
        providers.read_bounded(_Chunky(b"x" * (cap + 1)), cap=cap)
    assert providers.read_bounded(_Chunky(b""), cap=cap) == b""


def test_read_bounded_keeps_parseable_partial_on_incomplete_chunked_read():
    """Regression #1494: a chunked body missing only its terminal chunk
    raised IncompleteRead from response.read() and discarded the complete
    JSON payload in .partial. Keep it (still capped) so callers parse it."""
    import http.client as _hc

    class _PartialReader:
        chunked = True

        def __init__(self, chunks, partial, cap=None):
            self._chunks = list(chunks)
            self._partial = partial

        def read(self, size=-1):
            if self._chunks:
                return self._chunks.pop(0)
            raise _hc.IncompleteRead(self._partial)

    payload = b'{"ok": true, "value": 1}'
    # Payload arrives entirely in the .partial (one read raised).
    assert providers.read_bounded(_PartialReader([], payload), cap=1000) == payload
    # Earlier chunks plus the partial are combined.
    assert (
        providers.read_bounded(_PartialReader([b'{"ok":'], b" true}"), cap=1000)
        == b'{"ok": true}'
    )
    # An empty partial still ends the read as b"".
    assert providers.read_bounded(_PartialReader([], b""), cap=1000) == b""
    # The cap still applies to the partial.
    with pytest.raises(ValueError, match="exceeds 10 byte cap"):
        providers.read_bounded(_PartialReader([], b"x" * 11), cap=10)
    # A partial with nothing beyond an early EOF still returns what arrived.
    assert providers.read_bounded(_PartialReader([b"a", b"b"], b"c"), cap=4) == b"abc"


def test_read_bounded_reraise_incomplete_read_on_content_length_truncation():
    """Regression #2674: a non-chunked (Content-Length) body cut short
    also raises IncompleteRead, but its .partial is only a prefix of a
    truncated body — not recoverable decoded payload. It must surface as
    an error rather than being returned as a successful short read. A
    real-like response without .chunked (or chunked=False) must raise."""
    import http.client as _hc

    class _CutShort:
        chunked = False

        def __init__(self, partial):
            self._partial = partial
            self._raised = False

        def read(self, size=-1):
            if not self._raised:
                self._raised = True
                raise _hc.IncompleteRead(self._partial, 1000)
            return b""

    with pytest.raises(_hc.IncompleteRead):
        providers.read_bounded(_CutShort(b'{"ok": true}'), cap=1000)

    # No chunked attribute at all is treated as non-chunked too.
    class _Bare:
        def read(self, size=-1):
            raise _hc.IncompleteRead(b"prefix", 1000)

    with pytest.raises(_hc.IncompleteRead):
        providers.read_bounded(_Bare(), cap=1000)


def test_read_bounded_slow_drip_times_out():
    """#547: a body dripping 1 byte per 0.05s must trip the total
    deadline (TimeoutError) instead of outliving the per-recv
    socket timeout, which each dripped byte resets. The drip
    self-terminates after 40 bytes so a broken deadline fails
    cleanly (DID NOT RAISE) instead of hanging the suite."""
    import threading
    import time as _time

    class _Drip:
        def __init__(self):
            self._stop = threading.Event()
            self._n = 0

        def read(self, size=-1):
            if self._stop.wait(0.05):
                return b""
            self._n += 1
            return b"" if self._n > 40 else b"x"

    drip = _Drip()
    started = _time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            providers.read_bounded(drip, timeout_s=0.2)
    finally:
        drip._stop.set()
    assert _time.monotonic() - started < 2.0


def test_read_bounded_within_deadline_reads_fully():
    """#547: a body that finishes inside the deadline is unaffected."""

    class _Chunky:
        def __init__(self, data, chunk=7):
            self._data, self._chunk, self._off = data, chunk, 0

        def read(self, size=-1):
            if self._off >= len(self._data):
                return b""
            n = self._chunk if size < 0 else min(size, self._chunk)
            out = self._data[self._off : self._off + n]
            self._off += len(out)
            return out

    assert (
        providers.read_bounded(_Chunky(b"x" * 100), cap=100, timeout_s=30.0)
        == b"x" * 100
    )


def test_fetch_endpoints_empty_on_raising_transport(monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("simulated catalog infrastructure failure")

    _patch_catalog_open(monkeypatch, boom)
    assert providers.fetch_endpoints("https://openrouter.ai/api/v1", "m/x", "k") == []


# ── select_target: route groups ───────────────────────────────────────


def _catalog(model_endpoints):
    def fake_fetch(base_url, model, api_key):
        return model_endpoints[model]

    return fake_fetch


def test_select_target_picks_cheapest_across_models(monkeypatch):
    monkeypatch.setattr(
        providers,
        "fetch_endpoints",
        _catalog(
            {
                "m/pricey": [_ep("P", "0.000001", "0.000001")],
                "m/cheap": [_ep("C", "0.0000001", "0.0000001")],
            }
        ),
    )
    assert providers.select_target(
        "https://openrouter.ai/api/v1", ["m/pricey", "m/cheap"], "k"
    ) == ("m/cheap", "C", 0.0000001)


def test_select_target_generator_allowed_providers_not_consumed_2492(monkeypatch):
    """Regression #2492: a generator allowlist was consumed by the first
    model, so later models saw an empty iterator and failed open to a
    disallowed (cheaper) provider."""
    monkeypatch.setattr(
        providers,
        "fetch_endpoints",
        _catalog(
            {
                "m/one": [_ep("Allowed", "0.000001", "0.000001")],
                "m/two": [_ep("Blocked", "0.00000001", "0.00000001")],
            }
        ),
    )
    allowed = (p for p in ["allowed"])
    assert providers.select_target(
        "https://openrouter.ai/api/v1",
        ["m/one", "m/two"],
        "k",
        allowed_providers=allowed,
    ) == ("m/one", "Allowed", 0.000001)


def test_select_target_free_wins_by_reported_price(monkeypatch):
    """A quietly-free model wins by its reported 0 price, never by slug."""
    monkeypatch.setattr(
        providers,
        "fetch_endpoints",
        _catalog(
            {
                "m/free": [_ep("F", "0", "0")],
                "m/paid": [_ep("P", "0.0000001", "0.0000001")],
            }
        ),
    )
    assert providers.select_target(
        "https://openrouter.ai/api/v1", ["m/paid", "m/free"], "k"
    ) == ("m/free", "F", 0.0)


def test_select_target_tie_breaks_on_speed_then_order(monkeypatch):
    eps = {
        "m/a": [_ep("A", "0.0000001", "0.0000001", latency=1.0)],
        "m/b": [_ep("B", "0.0000001", "0.0000001", latency=0.5)],
    }
    monkeypatch.setattr(providers, "fetch_endpoints", _catalog(eps))
    faster = providers.select_target(
        "https://openrouter.ai/api/v1", ["m/a", "m/b"], "k"
    )
    assert faster is not None and faster[0] == "m/b"
    # full tie → the configured order decides (fresh cache: the catalogs
    # above were frozen into the TTL cache by the first selection)
    eps["m/b"] = [_ep("B", "0.0000001", "0.0000001", latency=1.0)]
    providers._catalog_cache.clear()
    tied = providers.select_target("https://openrouter.ai/api/v1", ["m/a", "m/b"], "k")
    assert tied is not None and tied[0] == "m/a"


def test_select_target_skips_unrankable_models(monkeypatch):
    """A failed fetch or a model with no eligible endpoint just doesn't
    rank; the group still resolves from the survivors."""
    monkeypatch.setattr(
        providers,
        "fetch_endpoints",
        _catalog(
            {
                "m/dead": [],  # fetch failed / unknown
                "m/disrupted": [_ep("D", "0", "0", status=-2)],  # nothing eligible
                "m/live": [_ep("L", "0.0000001", "0.0000001")],
            }
        ),
    )
    assert providers.select_target(
        "https://openrouter.ai/api/v1", ["m/dead", "m/disrupted", "m/live"], "k"
    ) == ("m/live", "L", 0.0000001)


def test_select_target_prices_slug_by_worst_row(monkeypatch):
    """select_target's returned rate is the slug's worst serveable
    row, so client.check_rate gates the dearest quantization the
    pin may serve (#452)."""
    monkeypatch.setattr(
        providers,
        "fetch_endpoints",
        _catalog(
            {
                "m/dup": [
                    _ep("Dup", "0.0000001", "0.0000001"),
                    _ep("Dup", "0.00002", "0.00002"),
                ],
                "m/pricey": [_ep("P", "0.000001", "0.000001")],
            }
        ),
    )
    # Dup prices at its worst row ($20/Mtok), so the $1/Mtok model wins.
    assert providers.select_target(
        "https://openrouter.ai/api/v1", ["m/dup", "m/pricey"], "k"
    ) == ("m/pricey", "P", 0.000001)
    providers._catalog_cache.clear()
    assert providers.select_target("https://openrouter.ai/api/v1", ["m/dup"], "k") == (
        "m/dup",
        "Dup",
        0.00002,
    )


def test_select_target_none_when_nothing_eligible(monkeypatch):
    monkeypatch.setattr(providers, "fetch_endpoints", _catalog({"m/x": []}))
    assert providers.select_target("https://openrouter.ai/api/v1", ["m/x"], "k") is None
    assert providers.select_target("https://openrouter.ai/api/v1", [], "k") is None


def test_case_variant_duplicate_slug_rows_price_as_one_slug_478():
    """Regression #478: provider_name casing varies between rows, so
    grouping by exact slug let a 'Dup' cheap row price the pin while the
    dearest 'DUP' row remained serveable under the same case-insensitive
    pin. The group is priced, and spelled, like its dearest row."""
    eps = [
        _ep("Dup", "0.0000001", "0.0000001"),  # $0.10/Mtok
        _ep("DUP", "0.00002", "0.00002"),  # $20/Mtok
        _ep("Good", "0.000001", "0.000001"),  # $1/Mtok
    ]
    candidates = providers._endpoint_candidates(eps)
    assert [(round(c[0] * 1e6, 2), c[3]) for c in candidates] == [
        (20.0, "DUP"),
        (1.0, "Good"),
    ]
    cap = 0.30 / 1_000_000
    with pytest.raises(providers.OverBudgetError):
        providers.cheapest_provider_slug(eps, max_rate=cap)
    # Cap above the dearest row passes.
    dup_only = eps[:2]
    assert (
        providers.cheapest_provider_slug(dup_only, max_rate=25.0 / 1_000_000) == "DUP"
    )
    # Selection compares the worst-row price, so Good wins.
    assert providers.cheapest_provider_slug(eps) == "Good"


def test_select_target_caches_one_fetch_per_model(monkeypatch):
    calls = []

    def fake_fetch(base_url, model, api_key):
        calls.append(model)
        return [_ep("A", "0.0000001", "0.0000001")]

    monkeypatch.setattr(providers, "fetch_endpoints", fake_fetch)
    for _ in range(3):
        providers.select_target(
            "https://openrouter.ai/api/v1", ["m/a", "m/a", "m/b"], "k"
        )
    assert calls == ["m/a", "m/b"]  # deduped, one fetch per TTL window


def test_select_target_respects_allowlist(monkeypatch):
    monkeypatch.setattr(
        providers,
        "fetch_endpoints",
        _catalog(
            {
                "m/x": [
                    _ep("Sneaky", "0.00000001", "0.00000001"),
                    _ep("Approved", "0.0000001", "0.0000001"),
                ],
            }
        ),
    )
    assert providers.select_target(
        "https://openrouter.ai/api/v1", ["m/x"], "k", allowed_providers=("Approved",)
    ) == ("m/x", "Approved", 0.0000001)


def test_cost_bound_covers_every_live_quantization_for_pinned_provider(monkeypatch):
    eps = [
        _ep(
            "Pinned",
            "0.000001",
            "0.000002",
            context_length=4000,
            max_prompt_tokens=3000,
            quantization="int4",
            supported_parameters=["max_completion_tokens"],
        ),
        _ep(
            "Pinned",
            "0.000003",
            "0.000004",
            context_length=8000,
            max_prompt_tokens=6000,
            quantization="fp16",
            supported_parameters=["max_completion_tokens"],
        ),
        _ep("Other", "0.0000001", "0.0000001", context_length=20000),
        _ep("Pinned", None, None, status=-2, context_length=9000),
    ]
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: eps)

    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
    )

    assert bounds.prompt_rate == Decimal("0.000003")
    assert bounds.completion_rate == Decimal("0.000004")
    assert bounds.max_prompt_tokens == 6000
    assert bounds.completion_limit_parameter == "max_completion_tokens"
    assert bounds.maximum_charge(500) == Decimal("0.020000")
    # The attestation needs a stable price policy and quantization label on
    # every OpenRouter route: a provider pin does not select a
    # quantization, so the label is "not-reported", never a claim that the
    # serving quantization was verified.
    assert bounds.price_policy_id == "openrouter:live-provider-catalog"
    assert bounds.quantization == "not-reported"


def test_cost_bound_carries_worst_row_blend_not_blend_of_maxima(monkeypatch):
    """#1651 finding: bounds must carry the worst-row equal-weight blend
    selection used (#452), not the blend of the per-field maxima. With
    asymmetric rows whose max prompt and max completion rates come from
    different rows, the two metrics differ (2e-6 vs 3e-6) and a recheck
    on the blend of maxima rejects a route selection already approved."""
    eps = [
        _ep(
            "Pinned",
            "0.000003",
            "0.000001",
            context_length=4000,
            max_prompt_tokens=3000,
            supported_parameters=["max_completion_tokens"],
        ),
        _ep(
            "Pinned",
            "0.000001",
            "0.000003",
            context_length=4000,
            max_prompt_tokens=3000,
            supported_parameters=["max_completion_tokens"],
        ),
    ]
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: eps)
    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
    )
    assert bounds.prompt_rate == Decimal("0.000003")
    assert bounds.completion_rate == Decimal("0.000003")
    assert bounds.worst_row_blended_rate == Decimal("0.000002")
    assert bounds.blended_rate_for_cap() == pytest.approx(0.000002)
    # Direct / hand-built bounds without row data keep the field blend.
    stub = providers.ProviderCostBounds(
        Decimal("0.000003"),
        Decimal("0.000001"),
        1000,
        price_policy_id="test:price-policy",
        quantization="not-reported",
    )
    assert stub.worst_row_blended_rate is None
    assert stub.blended_rate_for_cap() == pytest.approx(0.000002)


def test_cost_bound_carries_the_catalog_served_model_names(monkeypatch):
    """The bound must name the served models the priced catalog entry can
    serve. A tier route serves the dated snapshot with the tier suffix
    (e.g. ``minimax/minimax-m3.1-flash-20261019:free``), which matches
    neither the requested alias nor the bare canonical slug — the catalog
    is the only authoritative source of that name."""
    eps = [
        _ep(
            "Pinned",
            "0.000001",
            "0.000002",
            context_length=4000,
            max_prompt_tokens=3000,
            supported_parameters=["max_completion_tokens"],
        ),
    ]
    eps[0]["name"] = "Pinned | m/x-20260826"
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: eps)

    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
    )

    assert bounds.served_model_names == ("m/x-20260826",)


def test_cost_bound_served_model_names_cover_the_free_tier_variant(monkeypatch):
    """The free route's endpoint names the served model with the tier
    suffix; the bound must carry it so the attestation can accept the
    generation record."""
    eps = [
        _ep(
            "Minimax",
            "0",
            "0",
            context_length=4000,
            max_prompt_tokens=3000,
            supported_parameters=["max_completion_tokens"],
        ),
    ]
    eps[0]["name"] = "Minimax | minimax/m3.1-flash-20261019:free"
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: eps)

    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1", "minimax/m3.1-flash:free", "Minimax", "k"
    )

    assert bounds.served_model_names == ("minimax/m3.1-flash-20261019:free",)


def test_served_model_name_without_delimiter_contributes_no_name():
    """#903: an endpoint whose catalog name has no " | " delimiter is
    malformed — it contributes no served model name instead of crashing
    the split in _served_model_name (one bad catalog row must not wedge
    provider_cost_bounds)."""
    assert providers._served_model_name({"name": "plainname"}) is None
    assert providers._served_model_name({"name": "Provider|model-x"}) is None
    assert providers._served_model_name({"name": ""}) is None
    assert providers._served_model_name({"name": None}) is None
    assert providers._served_model_name({"name": 5}) is None
    assert providers._served_model_name({}) is None
    assert providers._served_model_name({"name": "trail | "}) is None
    # Controls: a delimited name yields the served model verbatim.
    assert providers._served_model_name({"name": "Provider | model-x"}) == "model-x"
    assert providers._served_model_name({"name": "Provider | m | extra"}) == "m | extra"
    assert (
        providers._served_model_name(
            {"name": "Minimax | minimax/m3.1-flash-20261019:free"}
        )
        == "minimax/m3.1-flash-20261019:free"
    )


@pytest.mark.parametrize(
    "endpoint",
    [
        _ep("Pinned", None, None, context_length=4000),
        _ep("Pinned", "0.000001", "0.000002"),
    ],
)
def test_cost_bound_refuses_unpriced_or_unbounded_eligible_endpoint(
    monkeypatch, endpoint
):
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: [endpoint])
    with pytest.raises(providers.UnpriceableRoute):
        providers.provider_cost_bounds(
            "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
        )


def test_cost_bound_requires_an_advertised_output_limit_parameter(monkeypatch):
    endpoint = _ep(
        "Pinned",
        "0.000001",
        "0.000002",
        context_length=4000,
        supported_parameters=["temperature"],
    )
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: [endpoint])

    with pytest.raises(providers.UnpriceableRoute, match="completion limit"):
        providers.provider_cost_bounds(
            "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
        )


def test_cost_bound_refuses_endpoint_without_supported_parameter_list(monkeypatch):
    """#902: an eligible endpoint whose supported_parameters is missing or
    not a list of strings has no sound completion-limit list —
    provider_cost_bounds refuses it as UnpriceableRoute instead of
    crashing on set(supported) and escaping the route fallback loop."""

    def endpoint_with(supported):
        endpoint = _ep(
            "Pinned",
            "0.000001",
            "0.000002",
            context_length=4000,
            supported_parameters=supported,
        )
        if supported is _MISSING:
            del endpoint["supported_parameters"]
        return endpoint

    class _Missing:
        pass

    _MISSING = _Missing()
    for supported in (
        _MISSING,
        None,
        "max_completion_tokens",
        ("max_completion_tokens",),
        [5],
        ["max_completion_tokens", None],
    ):
        monkeypatch.setattr(
            providers, "fetch_endpoints", lambda *a, e=endpoint_with(supported): [e]
        )
        with pytest.raises(
            providers.UnpriceableRoute, match="no supported-parameter list"
        ):
            providers._catalog_cache.clear()
            providers.provider_cost_bounds(
                "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
            )
    # Control: a proper list prices and names its limit parameter.
    monkeypatch.setattr(
        providers,
        "fetch_endpoints",
        lambda *a: [endpoint_with(["max_completion_tokens"])],
    )
    providers._catalog_cache.clear()
    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
    )
    assert bounds.completion_limit_parameter == "max_completion_tokens"


def test_cost_bound_refuses_provider_outside_route_allowlist(monkeypatch):
    """#900/#290: a pinned provider not in the route allowlist is refused by
    provider_cost_bounds itself (the last-line guard after upstream
    filtering); an allowlist entry matching case-insensitively still
    prices, while a blank-only allowlist fails closed (#290)."""
    endpoint = _ep(
        "Pinned",
        "0.000001",
        "0.000002",
        context_length=4000,
        supported_parameters=["max_completion_tokens"],
    )
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: [endpoint])
    with pytest.raises(
        providers.UnpriceableRoute, match="violates the route allowlist"
    ):
        providers._catalog_cache.clear()
        providers.provider_cost_bounds(
            "https://openrouter.ai/api/v1",
            "m/x",
            "Pinned",
            "k",
            allowed_providers=("Other",),
        )
    # Control: case-insensitive match, and blank-only allowlist, price.
    providers._catalog_cache.clear()
    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1",
        "m/x",
        "Pinned",
        "k",
        allowed_providers=("pinned",),
    )
    assert bounds.prompt_rate == Decimal("0.000001")
    providers._catalog_cache.clear()
    for blank in (("", None), ("  ",)):
        with pytest.raises(providers.UnpriceableRoute, match="allowlist"):
            providers._catalog_cache.clear()
            providers.provider_cost_bounds(
                "https://openrouter.ai/api/v1",
                "m/x",
                "Pinned",
                "k",
                allowed_providers=blank,
            )
    # No allowlist passed at all still prices.
    providers._catalog_cache.clear()
    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
    )
    assert bounds.prompt_rate == Decimal("0.000001")


def test_cost_bound_uses_a_supported_token_limit_alias(monkeypatch):
    endpoint = _ep(
        "Pinned",
        "0.000001",
        "0.000002",
        context_length=4000,
        supported_parameters=["max_tokens"],
    )
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: [endpoint])

    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
    )

    assert bounds.completion_limit_parameter == "max_tokens"


def test_cost_bound_requires_a_limit_parameter_common_to_all_variants(monkeypatch):
    endpoints = [
        _ep(
            "Pinned",
            "0.000001",
            "0.000002",
            context_length=4000,
            supported_parameters=["max_completion_tokens"],
        ),
        _ep(
            "Pinned",
            "0.000002",
            "0.000003",
            context_length=5000,
            supported_parameters=["max_tokens"],
        ),
    ]
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: endpoints)

    with pytest.raises(providers.UnpriceableRoute, match="common completion limit"):
        providers.provider_cost_bounds(
            "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
        )


def test_generation_stats_reads_usd_cost_without_redirects(monkeypatch):
    seen = []

    class FakeOpener:
        def open(self, request, timeout):
            seen.append(request)
            assert timeout > 0
            assert request.get_header("Authorization") == "Bearer secret-test"
            return _FakeResp(
                json.dumps(
                    {
                        "data": {
                            "id": "gen-abc",
                            "total_cost": 0.0012,
                            "provider_name": "ProviderX",
                            "model": "m/x",
                        }
                    }
                ).encode()
            )

    monkeypatch.setattr(
        providers.urllib.request, "build_opener", lambda *_: FakeOpener()
    )
    result = providers.get_generation_stats(
        "https://openrouter.ai/api/v1", "secret-test", "gen-abc"
    )

    assert result["total_cost"] == Decimal("0.0012")
    assert result["provider_name"] == "ProviderX"
    assert seen[0].full_url.endswith("/generation?id=gen-abc")


def test_generation_stats_refuses_record_for_another_generation(monkeypatch):
    """#892: a generation record whose id does not match the requested
    generation must be refused, not accepted as the cost cross-check
    for this request."""

    class FakeOpener:
        def open(self, request, timeout):
            return _FakeResp(
                json.dumps(
                    {
                        "data": {
                            "id": "gen-OTHER",
                            "total_cost": 0.5,
                            "provider_name": "OtherProvider",
                            "model": "m/y",
                        }
                    }
                ).encode()
            )

    monkeypatch.setattr(
        providers.urllib.request, "build_opener", lambda *_: FakeOpener()
    )
    with pytest.raises(ValueError, match="does not match the request"):
        providers.get_generation_stats(
            "https://openrouter.ai/api/v1", "secret-test", "gen-abc", wait_s=0
        )

    # Control: a record for the requested generation is returned with
    # its cost parsed as Decimal.
    class MatchingOpener:
        def open(self, request, timeout):
            return _FakeResp(
                json.dumps(
                    {
                        "data": {
                            "id": "gen-abc",
                            "total_cost": 0.0012,
                            "provider_name": "ProviderX",
                            "model": "m/x",
                        }
                    }
                ).encode()
            )

    monkeypatch.setattr(
        providers.urllib.request, "build_opener", lambda *_: MatchingOpener()
    )
    result = providers.get_generation_stats(
        "https://openrouter.ai/api/v1", "secret-test", "gen-abc", wait_s=0
    )
    assert result["id"] == "gen-abc"
    assert result["total_cost"] == Decimal("0.0012")


def test_read_bounded_decodes_gzip_and_typed_rejects_unknown_encoding_1495():
    """Regression #1495: urllib readers never decoded Content-Encoding:
    gzip, so a valid gzipped body died as a raw UnicodeDecodeError (and
    fetch_endpoints silently degraded to []). Decode gzip with a bounded
    output cap and raise a typed ContentEncodingError for corrupt or
    unsupported encodings."""
    import gzip

    payload = json.dumps({"data": {"endpoints": [{"name": "p"}]}}).encode()

    class Resp:
        def __init__(self, body, headers):
            self._body, self.headers, self._offset = body, headers, 0

        def read(self, n=-1):
            if n is None or n < 0:
                out = self._body[self._offset :]
                self._offset = len(self._body)
                return out
            out = self._body[self._offset : self._offset + n]
            self._offset += len(out)
            return out

    gz = gzip.compress(payload)
    assert providers.read_bounded(Resp(gz, {"Content-Encoding": "gzip"})) == payload
    assert (
        providers.read_bounded(Resp(payload, {"Content-Encoding": "identity"}))
        == payload
    )
    # Unsupported encoding is a typed, catchable error (ValueError family).
    with pytest.raises(providers.ContentEncodingError):
        providers.read_bounded(Resp(payload, {"Content-Encoding": "br"}))
    # A body that lies about gzip is rejected, never accepted as identity.
    with pytest.raises(providers.ContentEncodingError):
        providers.read_bounded(Resp(payload, {"Content-Encoding": "gzip"}))
    # A gzip bomb is bounded by the decompressed cap, not held in memory.
    bomb = gzip.compress(b"x" * 10_000)
    with pytest.raises(ValueError, match="exceeds"):
        providers.read_bounded(Resp(bomb, {"Content-Encoding": "gzip"}), cap=1000)


def test_fetch_endpoints_decodes_gzipped_catalog_1495(monkeypatch):
    """Regression #1495: a gzipped catalog used to look like a failed
    fetch and silently return [] (unpinned/uncapped route)."""
    import gzip

    payload = json.dumps(
        {"data": {"endpoints": [{"name": "p", "pricing": {}}]}}
    ).encode()
    _patch_catalog_open(
        monkeypatch,
        lambda *a, **kw: _FakeResp(
            gzip.compress(payload), {"Content-Encoding": "gzip"}
        ),
    )
    eps = providers.fetch_endpoints("https://openrouter.ai/api/v1", "m/x", "k")
    assert eps == [{"name": "p", "pricing": {}}]


def test_generation_stats_decodes_gzipped_record_1495(monkeypatch):
    """Regression #1495: a gzipped generation record must parse, not die
    with a raw UnicodeDecodeError."""
    import gzip

    payload = json.dumps({"data": {"id": "gen-abc", "total_cost": 0.5}}).encode()

    class FakeOpener:
        def open(self, request, timeout):
            return _FakeResp(gzip.compress(payload), {"Content-Encoding": "gzip"})

    monkeypatch.setattr(
        providers.urllib.request, "build_opener", lambda *_: FakeOpener()
    )
    stats = providers.get_generation_stats(
        "https://openrouter.ai/api/v1", "k", "gen-abc", wait_s=0
    )
    from decimal import Decimal as _Decimal

    assert stats["total_cost"] == _Decimal("0.5")


def test_generation_stats_reads_once_when_the_record_is_not_yet_visible(monkeypatch):
    """The record is eventually consistent; a caller that already has the
    cost must not wait for it."""
    attempts = []

    class FakeOpener:
        def open(self, request, timeout):
            attempts.append(request)
            raise urllib.error.HTTPError(
                url=request.full_url,
                code=404,
                msg="not found",
                hdrs=email.message.Message(),
                fp=None,
            )

    monkeypatch.setattr(
        providers.urllib.request, "build_opener", lambda *_: FakeOpener()
    )
    monkeypatch.setattr(providers.time, "sleep", lambda _s: None)

    with pytest.raises(urllib.error.HTTPError):
        providers.get_generation_stats(
            "https://openrouter.ai/api/v1", "secret-test", "gen-abc", wait_s=0
        )

    assert len(attempts) == 1


def test_generation_stats_waits_within_its_budget_for_a_slow_record(monkeypatch):
    """A caller with no fallback still waits for the record, but only for
    the budget it was given."""
    attempts = []

    class FakeOpener:
        def open(self, request, timeout):
            attempts.append(request)
            raise urllib.error.HTTPError(
                url=request.full_url,
                code=404,
                msg="not found",
                hdrs=email.message.Message(),
                fp=None,
            )

    monkeypatch.setattr(
        providers.urllib.request, "build_opener", lambda *_: FakeOpener()
    )
    monkeypatch.setattr(providers.time, "sleep", lambda _s: None)

    with pytest.raises(urllib.error.HTTPError):
        providers.get_generation_stats(
            "https://openrouter.ai/api/v1", "secret-test", "gen-abc", wait_s=4.0
        )

    # The first read plus the 2s and 4s retries; the 8s retry would exceed
    # the 4s budget.
    assert len(attempts) == 2


def _raise_http_error_with_fp(fp, headers=None, code=500):
    import email.message
    import urllib.error

    hdrs = headers if headers is not None else email.message.Message()

    def raiser(request, *, timeout):
        raise urllib.error.HTTPError(request.full_url, code, "error", hdrs, fp)

    return raiser


def test_fetch_endpoints_closes_http_error_body_789(monkeypatch):
    """Regression #789: fetch_endpoints catches an HTTPError without
    closing its response body, leaking the socket until GC."""
    import io

    fp = io.BytesIO(b'{"error":"boom"}')
    monkeypatch.setattr(
        providers, "open_no_redirect", _raise_http_error_with_fp(fp, code=500)
    )
    assert providers.fetch_endpoints("https://openrouter.ai/api/v1", "m/x", "k") == []
    assert fp.closed


def test_canonical_model_slug_closes_http_error_body_789(monkeypatch):
    """Regression #789: canonical_model_slug catches an HTTPError without
    closing its response body."""
    import io

    fp = io.BytesIO(b'{"error":"boom"}')
    monkeypatch.setattr(
        providers, "open_no_redirect", _raise_http_error_with_fp(fp, code=503)
    )
    assert (
        providers.canonical_model_slug(
            "https://openrouter.ai/api/v1", "close-789/model", "close-789-key"
        )
        is None
    )
    assert fp.closed


def test_generation_stats_closes_http_error_body_789(monkeypatch):
    """Regression #789: get_generation_stats retains/raises HTTPError
    objects without closing their response bodies (404 wait loop and
    immediate non-404 raise)."""
    import email.message
    import io
    import urllib.error

    for code in (404, 500):
        headers = email.message.Message()
        headers["X-Probe"] = "1"
        fp = io.BytesIO(b'{"error":"boom"}')
        monkeypatch.setattr(
            providers,
            "open_no_redirect",
            _raise_http_error_with_fp(fp, headers=headers, code=code),
        )
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            providers.get_generation_stats(
                "https://openrouter.ai/api/v1", "secret-test", "gen-abc", wait_s=0
            )
        assert excinfo.value.code == code
        assert excinfo.value.headers["X-Probe"] == "1"
        assert fp.closed


def test_generation_stats_charges_request_time_against_wait_s_222(monkeypatch):
    """Regression #222: wait_s only charged the sleep schedule, so a slow
    endpoint answering 404 (up to 30s per request) could stretch a 62s
    wait to ~236s. Each attempt's duration must count against wait_s."""
    attempts = []
    clock = [0.0]

    class SlowFakeOpener:
        def open(self, request, timeout):
            attempts.append(request)
            clock[0] += 29.0  # slow 404 endpoint
            raise urllib.error.HTTPError(
                url=request.full_url,
                code=404,
                msg="not found",
                hdrs=email.message.Message(),
                fp=None,
            )

    monkeypatch.setattr(
        providers.urllib.request, "build_opener", lambda *_: SlowFakeOpener()
    )
    monkeypatch.setattr(providers.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        providers.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s)
    )

    with pytest.raises(urllib.error.HTTPError):
        providers.get_generation_stats(
            "https://openrouter.ai/api/v1", "secret-test", "gen-abc", wait_s=62.0
        )

    # Attempt 1: 0-29s, sleep 2 -> 31, attempt 2: 31-60s. The 4s sleep would
    # take spent time to 64 > 62, so polling stops after two attempts.
    assert len(attempts) == 2
    assert clock[0] <= 62.0


def test_validate_deadline_huge_int_raises_value_error_1356():
    """Regression #1356: a huge-int deadline escaped _validate_deadline
    as raw OverflowError from float(), breaking its ValueError contract."""
    import pytest

    with pytest.raises(ValueError, match="finite and non-negative"):
        providers._validate_deadline(10**400, "wait_s")
    assert providers._validate_deadline(30, "wait_s") == 30.0


def test_fetch_endpoints_does_not_forward_credentials_on_redirect():
    destination_authorization = []

    class DestinationHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            destination_authorization.append(self.headers.get("Authorization"))
            body = b'{"data":{"endpoints":[]}}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    destination = ThreadingHTTPServer(("127.0.0.1", 0), DestinationHandler)
    destination_thread = threading.Thread(
        target=destination.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    destination_thread.start()

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header(
                "Location",
                f"http://127.0.0.1:{destination.server_port}/capture",
            )
            self.end_headers()

        def log_message(self, format, *args):
            pass

    source = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    source_thread = threading.Thread(
        target=source.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    source_thread.start()
    try:
        result = providers.fetch_endpoints(
            f"http://127.0.0.1:{source.server_port}/v1", "m/x", "review-key-test"
        )

        assert result == []
        assert destination_authorization == []
    finally:
        source.shutdown()
        destination.shutdown()
        source.server_close()
        destination.server_close()
        source_thread.join(timeout=2)
        destination_thread.join(timeout=2)


def test_openai_cost_bounds_are_conservative_for_the_pinned_model():
    messages = [{"role": "user", "content": "hi"}]
    encoded = json.dumps(
        messages,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")

    bounds = providers.openai_cost_bounds(
        "https://api.openai.com/v1", "gpt-6-luna", messages
    )

    expected_prompt_bound = len(encoded) + 128 * len(messages) + 4096
    assert bounds.max_prompt_tokens == expected_prompt_bound
    assert bounds.completion_limit_parameter == "max_completion_tokens"
    assert bounds.price_policy_id == "openai:gpt-6-luna:standard-2026-10-19"
    assert bounds.quantization == "not-reported"
    assert bounds.maximum_charge(1024) == (
        Decimal("0.10") / Decimal("1000000") * expected_prompt_bound
        + Decimal("0.50") / Decimal("1000000") * 1024
    )


def test_direct_route_cost_bounds_pin_verified_free_and_portal_routes():
    messages = [{"role": "user", "content": "review a small diff"}]
    nvidia = providers.direct_cost_bounds(
        "nvidia",
        "https://integrate.api.nvidia.com/v1",
        "stepfun-ai/step-5-preview",
        messages,
    )
    nous = providers.direct_cost_bounds(
        "nous",
        "https://inference-api.nousresearch.com/v1",
        "stepfun/step-5-preview:free",
        messages,
    )

    assert nvidia.price_policy_id == "nvidia-nim-free-endpoint-prototyping-2026-10-19"
    assert nvidia.maximum_charge(1024) == 0
    assert nvidia.completion_limit_parameter == "max_tokens"
    # NIM does not report quantization; serving identity needs a stable label.
    assert nvidia.quantization == "not-reported"
    assert nous.price_policy_id == "nous-portal-step-5-preview-uncached-2026-10-19"
    assert nous.completion_limit_parameter == "max_tokens"
    # The Nous portal does not report the serving quantization; the
    # serving-identity check requires a stable non-empty label, same as
    # direct OpenAI and NIM. Without it every nous cohort row would be
    # structurally incomplete and could never be served-validated.
    assert nous.quantization == "not-reported"
    assert nous.maximum_charge(1024) < Decimal("0.50")
    assert nous.maximum_charge(600_000) > Decimal("0.50")


def test_every_direct_bound_carries_a_complete_attestation_identity():
    """Every priced route must be attributable to a price policy and a
    serving-quantization label. A bound that could omit them would let an
    incomplete attestation be built by accident — and such a row can never
    pass the benchmark's serving validator."""
    messages = [{"role": "user", "content": "review a small diff"}]
    routes = [
        ("openai", "https://api.openai.com/v1", "gpt-6-luna"),
        ("nvidia", "https://integrate.api.nvidia.com/v1", "stepfun-ai/step-5-preview"),
        (
            "nous",
            "https://inference-api.nousresearch.com/v1",
            "stepfun/step-5-preview:free",
        ),
    ]
    for provider, base_url, model in routes:
        bounds = providers.direct_cost_bounds(provider, base_url, model, messages)
        assert (
            isinstance(bounds.price_policy_id, str) and bounds.price_policy_id.strip()
        )
        assert isinstance(bounds.quantization, str) and bounds.quantization.strip()


def test_direct_route_bounds_refuse_deprecated_or_unknown_nvidia_models():
    messages = [{"role": "user", "content": "hi"}]

    with pytest.raises(providers.UnpriceableRoute, match="deprecated"):
        providers.direct_cost_bounds(
            "nvidia",
            "https://integrate.api.nvidia.com/v1",
            "moonshotai/kimi-k3",
            messages,
        )
    with pytest.raises(providers.UnpriceableRoute, match="no verified price bound"):
        providers.direct_cost_bounds(
            "nvidia",
            "https://integrate.api.nvidia.com/v1",
            "unknown-model",
            messages,
        )


def test_chat_temperature_policy_omits_temperature_for_reasoning_gpt6():
    api_url = "https://api.openai.com/v1"

    assert (
        providers.chat_temperature_for_request(
            "openai", api_url, "gpt-6-luna", "medium"
        )
        is None
    )
    assert (
        providers.chat_temperature_for_request("openai", api_url, "gpt-6-luna", None)
        is None
    )
    assert (
        providers.chat_temperature_for_request("openai", api_url, "gpt-6-luna", "none")
        == 0
    )
    assert (
        providers.chat_temperature_for_request(
            "openrouter", "https://openrouter.ai/api/v1", "gpt-6-luna", "medium"
        )
        == 0
    )


def test_openai_cost_bounds_apply_the_high_context_price_tier():
    messages = [{"role": "user", "content": "x" * 273_000}]
    bounds = providers.openai_cost_bounds(
        "https://api.openai.com/v1", "gpt-6-luna", messages
    )

    assert bounds.max_prompt_tokens > 272_000
    assert bounds.maximum_charge(1024) == (
        Decimal("0.20") / Decimal("1000000") * bounds.max_prompt_tokens
        + Decimal("0.75") / Decimal("1000000") * 1024
    )


def test_openai_cost_bounds_refuse_prompt_bound_beyond_luna_context():
    """#899: a serialized prompt bound over 1,050,000 exceeds the direct
    GPT-6 Luna context — openai_cost_bounds refuses it as UnpriceableRoute
    instead of pricing prompts beyond the model's context. A small prompt
    still prices with its conservative bound."""
    over_context = [{"role": "user", "content": "x" * 1_100_000}]
    with pytest.raises(
        providers.UnpriceableRoute,
        match="conservative prompt bound exceeds GPT-6 Luna context",
    ):
        providers.openai_cost_bounds(
            "https://api.openai.com/v1", "gpt-6-luna", over_context
        )
    # Control: a small prompt prices at its serialized bound.
    bounds = providers.openai_cost_bounds(
        "https://api.openai.com/v1",
        "gpt-6-luna",
        [{"role": "user", "content": "hello"}],
    )
    assert bounds.max_prompt_tokens == 4259


def test_openai_usage_cost_upper_bound_uses_actual_context_tier():
    messages = [{"role": "user", "content": "x" * 273_000}]
    bounds = providers.openai_cost_bounds(
        "https://api.openai.com/v1", "gpt-6-luna", messages
    )

    assert bounds.upper_charge(272_001, 100) == (
        Decimal("0.20") / Decimal("1000000") * 272_001
        + Decimal("0.75") / Decimal("1000000") * 100
    )


def test_bounded_cache_put_clears_on_overflow():
    """Regression #1047: one new key at capacity evicts ONE entry, not all.

    #56's clear-all bound discarded every warm entry on the 65th key,
    forcing a refetch per key on the next pass; FIFO-by-insertion keeps
    the bound while retaining the other 63 warm entries."""
    cache_dict: dict = {}
    for i in range(providers._MAX_CATALOG_CACHE_ENTRIES):
        providers._bounded_cache_put(
            cache_dict,
            ("u", f"m{i}"),
            (0.0, []),
            providers._MAX_CATALOG_CACHE_ENTRIES,
        )
    assert len(cache_dict) == providers._MAX_CATALOG_CACHE_ENTRIES
    # Next new key evicts exactly the oldest entry, never grows past bound.
    providers._bounded_cache_put(
        cache_dict,
        ("u", "overflow"),
        (0.0, []),
        providers._MAX_CATALOG_CACHE_ENTRIES,
    )
    assert len(cache_dict) == providers._MAX_CATALOG_CACHE_ENTRIES
    assert ("u", "overflow") in cache_dict
    assert ("u", "m0") not in cache_dict  # oldest evicted
    assert ("u", "m1") in cache_dict and ("u", "m63") in cache_dict
    # Updating an existing key never evicts another key.
    providers._bounded_cache_put(
        cache_dict,
        ("u", "overflow"),
        (1.0, []),
        providers._MAX_CATALOG_CACHE_ENTRIES,
    )
    assert cache_dict[("u", "overflow")] == (1.0, [])
    assert len(cache_dict) == providers._MAX_CATALOG_CACHE_ENTRIES
    assert ("u", "m1") in cache_dict


def test_bounded_cache_refresh_moves_entry_to_end_1421():
    """Regression #1421: updating an existing key kept its original dict
    position, so the just-refreshed entry was evicted as 'oldest' on the
    next overflow while stale entries survived. Refreshing moves it to
    the end (most recent)."""
    cache_dict: dict = {}
    for i in range(4):
        providers._bounded_cache_put(cache_dict, f"k{i}", (float(i), []), 4)
    # Refresh the oldest key k0 — it is now the freshest (ts 9).
    providers._bounded_cache_put(cache_dict, "k0", (9.0, []), 4)
    providers._bounded_cache_put(cache_dict, "k5", (5.0, []), 4)
    assert len(cache_dict) == 4
    assert "k0" in cache_dict and cache_dict["k0"] == (9.0, [])
    assert "k1" not in cache_dict  # true least-recently-refreshed evicted
    assert {"k2", "k3", "k5"} <= set(cache_dict)


def test_provider_pin_single_flights_cold_catalog_fetch(monkeypatch):
    """Regression #606: N concurrent workers on a cold cache each
    issued their own identical fetch_endpoints call. One leader
    fetches; followers share its result."""
    import threading
    import time

    providers._catalog_cache.clear()
    calls = {"n": 0}
    lock = threading.Lock()

    def slow_fetch(base_url, model, api_key):
        with lock:
            calls["n"] += 1
        time.sleep(0.2)
        return [_ep("prov-a", "0.000001", "0.000002", context_length=100_000)]

    monkeypatch.setattr(providers, "fetch_endpoints", slow_fetch)
    results = []

    def pin():
        results.append(
            providers.provider_pin("https://openrouter.ai/api/v1", "model-x", "key")
        )

    threads = [threading.Thread(target=pin) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads)
    assert calls["n"] == 1, f"expected single-flight, got {calls['n']} fetches"
    assert (
        results == [{"provider": {"only": ["prov-a"], "allow_fallbacks": False}}] * 10
    )


def test_transient_empty_catalog_is_not_cached_444(monkeypatch):
    """Regression #444: a transient empty catalog must not poison the TTL —
    the next call refetches and succeeds once the catalog recovers."""
    responses = iter([[], ENDPOINTS["data"]["endpoints"]])
    calls = []

    def fake_fetch(base_url, model, api_key):
        calls.append(model)
        return next(responses)

    monkeypatch.setattr(providers, "fetch_endpoints", fake_fetch)
    assert providers.provider_pin("https://openrouter.ai/api/v1", "m/x", "k") is None
    pin = providers.provider_pin("https://openrouter.ai/api/v1", "m/x", "k")
    assert pin == {"provider": {"only": ["CheapBlend"], "allow_fallbacks": False}}
    assert calls == ["m/x", "m/x"]


def test_select_target_recovers_after_empty_catalog_444(monkeypatch):
    responses = iter([[], ENDPOINTS["data"]["endpoints"]])
    calls = []

    def fake_fetch(base_url, model, api_key):
        calls.append(model)
        return next(responses)

    monkeypatch.setattr(providers, "fetch_endpoints", fake_fetch)
    if hasattr(providers, "select_target"):
        first = providers.select_target("https://openrouter.ai/api/v1", ["m/x"], "k")
        assert first is None
        second = providers.select_target("https://openrouter.ai/api/v1", ["m/x"], "k")
        assert second is not None
    assert len(calls) == 2


def test_empty_catalog_single_flight_does_not_cascade_444(monkeypatch):
    """Concurrent callers on an empty/hidden catalog share the leader's
    empty result instead of each refetching in turn."""
    import threading

    calls = []
    entered = threading.Event()
    release = threading.Event()

    def fake_fetch(base_url, model, api_key):
        calls.append(model)
        entered.set()
        assert release.wait(timeout=5)
        return []

    monkeypatch.setattr(providers, "fetch_endpoints", fake_fetch)
    results = []

    def call_pin():
        results.append(
            providers.provider_pin("https://openrouter.ai/api/v1", "m/x", "k")
        )

    threads = [threading.Thread(target=call_pin) for _ in range(4)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=3)
    import time as _time

    _time.sleep(0.1)
    release.set()
    for t in threads:
        t.join(timeout=5)
    assert results == [None, None, None, None]
    assert len(calls) == 1, calls


def test_catalog_single_flight_does_not_serialize_distinct_models(monkeypatch):
    """Regression #606: single-flight is per key — a slow fetch for
    model A must not block a fetch for model B (the parallel cold
    burst in _catalogs stays parallel)."""
    import threading
    import time

    providers._catalog_cache.clear()
    slow_started = threading.Event()

    def fake_fetch(base_url, model, api_key):
        if model == "slow-model":
            slow_started.set()
            time.sleep(1.0)
        return [_ep("prov-a", "0.000001", "0.000002", context_length=100_000)]

    monkeypatch.setattr(providers, "fetch_endpoints", fake_fetch)

    def pin_slow():
        providers.provider_pin("https://openrouter.ai/api/v1", "slow-model", "key")

    thread = threading.Thread(target=pin_slow)
    thread.start()
    try:
        assert slow_started.wait(timeout=5)
        started = time.monotonic()
        pin = providers.provider_pin(
            "https://openrouter.ai/api/v1", "fast-model", "key"
        )
        elapsed = time.monotonic() - started
        assert pin == {"provider": {"only": ["prov-a"], "allow_fallbacks": False}}
        assert elapsed < 0.8, (
            f"distinct model blocked behind slow fetch: {elapsed:.2f}s"
        )
    finally:
        thread.join(timeout=10)


def test_provider_reserve_prices_actual_prompt_not_capacity(monkeypatch):
    """Regression #768: the budgeted OpenRouter reserve priced the
    prompt at maximum stated capacity (1M tokens) instead of the
    actual serialized prompt, deterministically refusing under cap."""
    eps = [
        _ep(
            "Pinned",
            "0.00000059",
            "0.00000001",
            context_length=1_000_000,
            max_prompt_tokens=1_000_000,
            supported_parameters=["max_completion_tokens"],
        )
    ]
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: eps)
    messages = [{"role": "user", "content": "hello"}]
    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1", "m/x", "Pinned", "k", messages=messages
    )
    # Capacity stays the attestation bound...
    assert bounds.max_prompt_tokens == 1_000_000
    # ...but the reserve prices the actual prompt bound, not capacity.
    assert bounds.reserve_prompt_tokens is not None
    assert bounds.reserve_prompt_tokens < 100_000
    reserve = bounds.maximum_charge(2048)
    assert reserve < Decimal("0.01"), reserve
    # The reserve prompt term is exactly the serialized bound priced at
    # the worst-row prompt rate — not the 1M capacity charge ($0.59).
    assert reserve == (
        (bounds.prompt_rate * bounds.reserve_prompt_tokens)
        + bounds.completion_rate * 2048
    )
    assert reserve < bounds.prompt_rate * 1_000_000 / 100


def test_reserve_prompt_tokens_is_capped_at_max_prompt_tokens_827(monkeypatch):
    """Regression #827: an oversized prompt's serialized bound must be
    capped at the endpoint's max_prompt_tokens (the attestation capacity
    bound). Mutation-verified: dropping min(..., max_prompt_tokens) lets a
    20k-char prompt reserve ~24x the capacity bound."""
    eps = [
        _ep(
            "Pinned",
            "0.00000059",
            "0.00000001",
            context_length=1000,
            max_prompt_tokens=1000,
            supported_parameters=["max_completion_tokens"],
        )
    ]
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: eps)
    messages = [{"role": "user", "content": "x" * 20_000}]
    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1", "m/x", "Pinned", "k", messages=messages
    )
    assert bounds.max_prompt_tokens == 1000
    assert bounds.reserve_prompt_tokens == bounds.max_prompt_tokens


def test_cap_docs_name_worst_row_not_cheapest_endpoint():
    """Regression #772: README/.env.example described the blended-rate
    cap as a cheapest-endpoint test, but the code prices each slug at
    its worst serveable row (#452) — the cap gates the dearest
    quantization the pin may serve."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text()
    env_example = (root / ".env.example").read_text()
    for text, name in ((readme, "README.md"), (env_example, ".env.example")):
        assert "cheapest eligible endpoint" not in text, name
        assert "cheapest candidate" not in text, name
        assert "worst" in text, name


def test_local_route_cost_bounds_cover_docker_hostnames():
    """Regression: the documented Docker local setup points
    REVIEW_BASE_URL at http://host.docker.internal:8080/v1, but the
    free local bound only accepted http://localhost: hosts, so a
    budgeted local review refused as unpriceable."""
    messages = [{"role": "user", "content": "hi"}]
    for base_url in (
        "http://localhost:8080/v1",
        "http://localhost:11434/v1",
        "http://host.docker.internal:8080/v1",
        "http://host.docker.internal:11434/v1",
    ):
        bounds = providers.direct_cost_bounds("local", base_url, "model-a", messages)
        assert bounds.maximum_charge(1024) == 0
        assert bounds.price_policy_id == "local-free-local-model"


@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:8080@evil.example/v1",
        "http://host.docker.internal@evil.example/v1",
        "http://evil.example/v1",
        # Private IPs are NOT local (may be paid corporate gateways)
        "http://192.168.1.20:8000/v1",
        "http://10.0.0.5:8080/v1",
        "http://[::ffff:10.0.0.5]:8080/v1",
        # Dot-less service names are NOT local (may resolve to private IPs)
        "http://ollama:11434/v1",
    ],
)
def test_local_free_bound_rejects_nonlocal_url_authorities(base_url):
    with pytest.raises(providers.UnpriceableRoute):
        providers.direct_cost_bounds(
            "local", base_url, "model-a", [{"role": "user", "content": "hi"}]
        )


@pytest.mark.parametrize(
    "url",
    [
        # Loopback IP addresses
        "http://127.0.0.1:11434/v1",
        "http://[::1]:8080/v1",
        "https://127.0.0.1:8443/v1",
        "https://[::1]:8443/v1",
        # Loopback hostnames (http and https)
        "http://localhost:8080/v1",
        "https://localhost:8080/v1",
        "http://host.docker.internal:8080/v1",
        "https://host.docker.internal:8080/v1",
    ],
)
def test_local_route_on_this_machine_or_network_is_free_1230(url):
    """Regression #1230: local routes are decided by parsed host
    (loopback address or loopback hostname), not by two string
    prefixes. Private IPs and dot-less service names are NOT local."""
    bounds = providers.direct_cost_bounds(
        "local", url, "m", [{"role": "user", "content": "hi"}]
    )
    assert bounds.maximum_charge(100) == 0


@pytest.mark.parametrize(
    "url",
    [
        "https://api.example.com/v1",
        "http://example.com/v1",
        "http://localhost:8080@evil.example/v1",
        "http://8.8.8.8/v1",
        "http://[::ffff:8.8.8.8]/v1",
        # https://127.0.0.1:8443/v1 is now local (loopback)
        "http://user:pass@127.0.0.1:8080/v1",
        "not a url",
    ],
)
def test_local_route_to_a_public_host_is_still_unpriceable_1230(url):
    with pytest.raises(providers.UnpriceableRoute):
        providers.direct_cost_bounds(
            "local", url, "m", [{"role": "user", "content": "hi"}]
        )


def test_local_free_bound_requires_the_local_provider_conjunct_829():
    """Regression #829: the $0 local-free bound is for the ``local``
    provider only. A different provider pointed at a localhost / docker-host
    URL must not be priced at $0 (that would reserve nothing and never
    charge the spend cap). Mutation-verified: deleting ``provider ==
    "local" and`` from direct_cost_bounds makes this test fail."""
    messages = [{"role": "user", "content": "hi"}]
    for provider in ("hatch", "nvidia", "nous", "explicit"):
        for base_url in (
            "http://localhost:8080/v1",
            "http://localhost:11434/v1",
            "http://host.docker.internal:8080/v1",
            "http://host.docker.internal:11434/v1",
        ):
            with pytest.raises(providers.UnpriceableRoute):
                providers.direct_cost_bounds(provider, base_url, "model-a", messages)


def test_serialized_prompt_bound_refuses_deeply_nested_messages():
    """Regression #1044: deeply nested messages raise UnpriceableRoute,
    never leak RecursionError out of any pricing caller."""
    deep = 1
    # Scaled past any plausible recursion limit: CI runners raise the
    # interpreter limit (and 3.12's C encoder tolerates more), so a
    # fixed 5000 barely trips locally but not in CI (#1044 follow-on).
    for _ in range(100_000):
        deep = [deep]
    messages = [{"role": "user", "content": deep}]
    with pytest.raises(providers.UnpriceableRoute, match="not safely serializable"):
        providers._serialized_prompt_bound(messages, "OpenRouter")
    with pytest.raises(providers.UnpriceableRoute, match="not safely serializable"):
        providers.direct_cost_bounds(
            "openai", "https://api.openai.com/v1", "gpt-6-luna", messages
        )


def test_fetch_endpoints_rejects_traversal_and_quotes_segments_333(monkeypatch):
    """Regression #333: fetch_endpoints interpolated the model id into
    the URL unquoted, so crafted ids escaped the /models/<model>/endpoints
    path (traversal, query/fragment injection) or emitted whitespace and
    control characters. Traversal/invalid ids must never reach the
    transport, and reserved chars in valid ids must be percent-encoded
    per segment while keeping author/model slashes and the :variant."""
    seen = []

    class _Resp:
        def __init__(self):
            self._sent = False

        def read(self, n=-1):
            if self._sent:
                return b""
            self._sent = True
            return b'{"data": {"endpoints": []}}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_open(req, timeout=None):
        seen.append(req.full_url)
        return _Resp()

    _patch_catalog_open(monkeypatch, fake_open)
    for bad in (
        "../../generation?id=gen-secret",
        "a/../b",
        "..",
        "a b",
        "m\nBad: 1",
        "m?x=1",
        "m#frag",
        "m\x00x",
        "",
        "a//b",
        ".",
        "a/./b",
    ):
        assert (
            providers.fetch_endpoints("https://openrouter.ai/api/v1", bad, "k") == []
        ), bad
    assert seen == []

    providers.fetch_endpoints("https://openrouter.ai/api/v1", "author/m:free", "k")
    assert seen[-1] == "https://openrouter.ai/api/v1/models/author/m:free/endpoints"

    # Reserved chars inside a segment are percent-encoded; slashes and the
    # :variant suffix stay structural.
    providers.fetch_endpoints("https://openrouter.ai/api/v1", "author/m%2f:free", "k")
    assert seen[-1] == (
        "https://openrouter.ai/api/v1/models/author/m%252f:free/endpoints"
    )


def test_delayed_catalog_miss_does_not_overwrite_fresh_entry(monkeypatch):
    """Regression #1038: a caller paused between its cache read and
    leader registration must honor the entry a completed fetch
    published in between (double-check under the lock) — otherwise it
    becomes a second leader and overwrites the fresh result (possibly
    with []) while all three lookups return different catalogs."""
    import threading

    args = ("https://openrouter.ai/api/v1", "example/model", "")
    miss, resume = threading.Event(), threading.Event()
    real_get = providers._bounded_cache_get
    out = {}

    def pause(cache, key):
        value = real_get(cache, key)
        if threading.current_thread().name == "slow" and not miss.is_set():
            miss.set()
            assert resume.wait(5)
        return value

    def run_slow():
        out["slow"] = providers._fetch_endpoints_cached(*args)

    monkeypatch.setattr(providers, "_catalog_cache", {})
    monkeypatch.setattr(providers, "_bounded_cache_get", pause)
    fetches = []
    responses = [[{"status": 0}], []]

    def fake_fetch(base_url, model, api_key):
        fetches.append((base_url, model, api_key))
        return responses.pop(0)

    monkeypatch.setattr(providers, "fetch_endpoints", fake_fetch)

    slow = threading.Thread(target=run_slow, name="slow")
    slow.start()
    assert miss.wait(5)
    try:
        fast = providers._fetch_endpoints_cached(*args)
        assert len(providers._ENDPOINT_FLIGHTS) == 0
    finally:
        resume.set()
    slow.join(5)
    assert not slow.is_alive()

    assert fast == [{"status": 0}]
    assert out["slow"] == [{"status": 0}]
    assert providers._fetch_endpoints_cached(*args) == [{"status": 0}]
    assert len(fetches) == 1
    assert len(providers._catalog_cache) == 1


def test_catalog_single_flight_waiters_share_one_fetch(monkeypatch):
    """Callers arriving while a leader is mid-fetch still wait and
    share its single fetch (#606) — the #1038 double-check must not
    disturb the in-flight path; distinct keys fetch concurrently."""
    import threading

    started = threading.Event()
    release = threading.Event()
    counts = {"a/model": 0, "b/model": 0}

    def fake_fetch(base_url, model, api_key):
        counts[model] = counts.get(model, 0) + 1
        if model == "a/model":
            started.set()
            assert release.wait(5)
        return [{"model": model}]

    monkeypatch.setattr(providers, "_catalog_cache", {})
    monkeypatch.setattr(providers, "fetch_endpoints", fake_fetch)
    out = {}

    def run(name, model):
        out[name] = providers._fetch_endpoints_cached(
            "https://openrouter.ai/api/v1", model, ""
        )

    leader = threading.Thread(target=run, args=("leader", "a/model"), name="leader")
    leader.start()
    assert started.wait(5)
    waiter = threading.Thread(target=run, args=("waiter", "a/model"), name="waiter")
    waiter.start()
    # Distinct key must not block behind the a/model leader.
    other = threading.Thread(target=run, args=("other", "b/model"), name="other")
    other.start()
    other.join(5)
    assert not other.is_alive(), "distinct key blocked behind another key's flight"
    release.set()
    leader.join(5)
    waiter.join(5)
    assert not leader.is_alive() and not waiter.is_alive()
    assert out["leader"] == [{"model": "a/model"}]
    assert out["waiter"] == [{"model": "a/model"}]
    assert out["other"] == [{"model": "b/model"}]
    assert counts == {"a/model": 1, "b/model": 1}


def test_conservative_rates_refuse_unquantizable_amounts_169():
    """Regression #169: a finite non-negative rate too large for the
    default decimal context to scale/quantize to million-token quanta
    leaked decimal.InvalidOperation (or Overflow at absurd exponents)
    out of maximum_charge/upper_charge/max_price_per_mtok. The pricing
    bound must refuse with UnpriceableRoute instead."""
    for raw in ("1e30", "1e308", "1e999999"):
        bounds = providers.ProviderCostBounds(
            Decimal(raw),
            Decimal(raw),
            1000,
            price_policy_id="test:price-policy",
            quantization="not-reported",
        )
        with pytest.raises(providers.UnpriceableRoute):
            bounds.maximum_charge(10)
        with pytest.raises(providers.UnpriceableRoute):
            bounds.upper_charge(100, 10)
        with pytest.raises(providers.UnpriceableRoute):
            _ = bounds.max_price_per_mtok
    # Control: ordinary rates still price.
    ok = providers.ProviderCostBounds(
        Decimal("0.000001"),
        Decimal("0.000002"),
        1000,
        price_policy_id="test:price-policy",
        quantization="not-reported",
    )
    assert ok.maximum_charge(1000) == Decimal("0.003000")


def test_maximum_charge_rejects_non_positive_tokens():
    """#908: maximum_charge's positive-int guard refuses 0 / negative /
    bool / non-int token caps instead of pricing them (a zero-token
    completion cap would price prompt-only)."""
    from engine.providers import ProviderCostBounds

    bounds = ProviderCostBounds(
        Decimal("0.001"),
        Decimal("0.002"),
        1000,
        price_policy_id="test:p",
        quantization="not-reported",
    )
    for bad in (0, -5, True, 2.5, "100", None):
        with pytest.raises(ValueError, match="positive integer"):
            bounds.maximum_charge(bad)
    # Control: a positive int prices.
    assert bounds.maximum_charge(500) == Decimal("2.000000")


def test_provider_cost_bounds_validates_fields_at_construction_1262():
    """Regression #1262: negative/NaN/bool rates and token bounds must be
    rejected with ValueError at construction, not yield garbage charges or
    raw TypeError/InvalidOperation in the money path."""
    from decimal import Decimal

    from engine.providers import ProviderCostBounds

    def mk(**kw):
        base = dict(
            prompt_rate=Decimal("0.001"),
            completion_rate=Decimal("0.001"),
            max_prompt_tokens=100,
            price_policy_id="p",
            quantization="q",
        )
        base.update(kw)
        return ProviderCostBounds(**base)

    # Control: valid bound constructs and prices.
    assert mk().maximum_charge(10) == Decimal("0.110000")
    for bad in (
        dict(prompt_rate=Decimal("-1"), completion_rate=Decimal("0")),
        dict(prompt_rate=Decimal("NaN"), completion_rate=Decimal("0")),
        dict(prompt_rate=Decimal("Infinity"), completion_rate=Decimal("0")),
        dict(prompt_rate=True, completion_rate=Decimal("0")),
        dict(prompt_rate=0.001, completion_rate=0.001),
        dict(max_prompt_tokens=True),
        dict(max_prompt_tokens=0),
        dict(max_prompt_tokens=100.5),
        dict(max_prompt_tokens="100"),
        dict(high_context_threshold=-1),
        dict(high_context_threshold=True),
        dict(high_context_prompt_multiplier=Decimal("Infinity")),
        dict(high_context_completion_multiplier=Decimal("-2")),
        dict(reserve_prompt_tokens=-1),
        dict(reserve_prompt_tokens=True),
        dict(reserve_prompt_tokens=101),
    ):
        with pytest.raises(ValueError):
            mk(**bad)


def test_serialized_prompt_bound_rejects_empty_messages():
    """#906: _serialized_prompt_bound refuses empty/non-list messages
    instead of pricing an empty prompt (which would return a bound
    sized only by the constant slack)."""
    from engine.providers import (
        UnpriceableRoute,
        _serialized_prompt_bound,
        direct_cost_bounds,
    )

    for bad in ([], None, "x", 0):
        with pytest.raises(UnpriceableRoute, match="non-empty chat messages"):
            _serialized_prompt_bound(bad, "test-route")
    with pytest.raises(UnpriceableRoute, match="non-empty chat messages"):
        direct_cost_bounds("local", "http://localhost:1234/v1", "m", [])
    # Control: non-empty messages bound.
    assert (
        _serialized_prompt_bound([{"role": "user", "content": "hi"}], "test-route")
        == 4256
    )


def test_cost_bound_refuses_capacity_none_with_named_error_1406(monkeypatch):
    """Regression #1406: deleting the capacity-None guard still raised
    later (missing supported_parameters), so only the specific error
    message pins the fail-closed capacity invariant."""
    endpoint = _ep(
        "Pinned",
        "0.000001",
        "0.000002",
        supported_parameters=["max_completion_tokens"],
    )
    # Isolate the module-level catalog cache: clear it before the first
    # call and restore any prior entries afterward so this test neither
    # reads a stale entry nor leaks its fake endpoint to later tests.
    saved_cache = dict(providers._catalog_cache)
    providers._catalog_cache.clear()
    try:
        # No context_length / max_prompt_tokens at all.
        assert providers._usable_capacity(endpoint) is None
        monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: [endpoint])
        with pytest.raises(
            providers.UnpriceableRoute, match="no sound prompt-token bound"
        ):
            providers.provider_cost_bounds(
                "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
            )
        # Also a malformed nonzero-bool/negative capacity counts as None.
        for bad in (True, 0, -5, "4000"):
            endpoint["context_length"] = bad
            assert providers._usable_capacity(endpoint) is None
            providers._catalog_cache.clear()
            with pytest.raises(
                providers.UnpriceableRoute, match="no sound prompt-token bound"
            ):
                providers.provider_cost_bounds(
                    "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
                )
        # Control: a positive int capacity prices.
        endpoint["context_length"] = 4000
        providers._catalog_cache.clear()
        bounds = providers.provider_cost_bounds(
            "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
        )
        assert bounds.max_prompt_tokens == 4000
    finally:
        providers._catalog_cache.clear()
        providers._catalog_cache.update(saved_cache)


def test_upper_charge_rejects_out_of_bounds_usage():
    """#905: upper_charge's bounds guard refuses usage outside the
    priced route (over max_prompt_tokens, negative, bool, or non-int
    tokens) instead of pricing it."""
    from engine.providers import ProviderCostBounds

    bounds = ProviderCostBounds(
        Decimal("0.001"),
        Decimal("0.002"),
        1000,
        price_policy_id="test:p",
        quantization="not-reported",
    )
    for prompt_tokens, completion_tokens in (
        (2000, 10),
        (1001, 0),
        (-1, 0),
        (0, -1),
        (True, 0),
        (0, True),
        (2.5, 0),
        (0, 2.5),
        ("100", 0),
        (0, "100"),
        (None, 0),
        (0, None),
    ):
        with pytest.raises(ValueError, match="outside the priced route bounds"):
            bounds.upper_charge(prompt_tokens, completion_tokens)
    # Controls: in-bounds usage prices at the route rates.
    assert bounds.upper_charge(1000, 10) == Decimal("1.020000")
    assert bounds.upper_charge(0, 0) == Decimal("0.000000")


def test_provider_pin_refuses_disallowed_only_catalog_1399(monkeypatch):
    """Regression #1399: a non-empty allowlist with a readable catalog
    whose providers are all disallowed returned None (send unpinned);
    it must refuse instead. Blank-only allowlists and an unavailable
    catalog keep the unpinned degradation."""
    eps = [_ep("Bad", "0.0000001", "0.0000001")]
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: eps)
    providers._catalog_cache.clear()

    with pytest.raises(providers.UnpriceableRoute, match="allowlist"):
        providers.provider_pin(
            "https://openrouter.ai/api/v1",
            "m/x",
            "k",
            allowed_providers=("Good",),
            max_rate=0.3,
        )
    # Control: an allowed provider still pins.
    providers._catalog_cache.clear()
    assert providers.provider_pin(
        "https://openrouter.ai/api/v1",
        "m/x",
        "k",
        allowed_providers=("bad",),
        max_rate=0.3,
    ) == {"provider": {"only": ["Bad"], "allow_fallbacks": False}}
    # Control: a blank-only allowlist selects nothing (#290 on main) and
    # keeps the unpinned degradation here.
    providers._catalog_cache.clear()
    assert (
        providers.provider_pin(
            "https://openrouter.ai/api/v1", "m/x", "k", allowed_providers=("", "  ")
        )
        is None
    )
    # Control: unavailable catalog still degrades to unpinned.
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: [])
    providers._catalog_cache.clear()
    assert (
        providers.provider_pin(
            "https://openrouter.ai/api/v1", "m/x", "k", allowed_providers=("Good",)
        )
        is None
    )


def test_provider_pin_generator_allowlist_does_not_fail_open_3167(monkeypatch):
    """Regression #3167: a generator allowlist was consumed by the first
    reader, so the #1399 rebuild saw it empty and provider_pin returned
    None (send unpinned to a disallowed provider). Materializing once at
    entry makes the generator form match the tuple form."""
    eps = [_ep("Bad", "0.0000001", "0.0000001")]
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: eps)
    providers._catalog_cache.clear()
    with pytest.raises(providers.UnpriceableRoute, match="allowlist"):
        providers.provider_pin(
            "https://openrouter.ai/api/v1",
            "m/x",
            "k",
            allowed_providers=(p for p in ("Good",)),
            max_rate=0.3,
        )
    # Control: the generator form pins an allowed provider too.
    providers._catalog_cache.clear()
    assert providers.provider_pin(
        "https://openrouter.ai/api/v1",
        "m/x",
        "k",
        allowed_providers=iter(["Bad"]),
        max_rate=0.3,
    ) == {"provider": {"only": ["Bad"], "allow_fallbacks": False}}


def test_provider_pin_generator_allowlist_filters_unpriced_3167(monkeypatch):
    """Regression #3167: the unpriceable probe re-read the exhausted
    generator with an empty filter, so a disallowed provider's unpriced
    row made provider_pin refuse with the 'no valid pricing' error
    instead of the allowlist refusal the tuple form produces."""
    eps = [_ep("Other", None, None)]
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: eps)
    providers._catalog_cache.clear()
    with pytest.raises(providers.UnpriceableRoute, match="route allowlist"):
        providers.provider_pin(
            "https://openrouter.ai/api/v1",
            "m/x",
            "k",
            allowed_providers=(p for p in ("Good",)),
        )
    # Control: the tuple form takes the same allowlist refusal.
    providers._catalog_cache.clear()
    with pytest.raises(providers.UnpriceableRoute, match="route allowlist"):
        providers.provider_pin(
            "https://openrouter.ai/api/v1",
            "m/x",
            "k",
            allowed_providers=("Good",),
        )


def test_endpoint_candidates_rejects_string_allowed_providers():
    """Regression #865: allowed_providers="StreamLake" iterated
    char-by-char into the approved set {'s','t','r',...} — no
    slug matched, the legacy pin became None, and the call went
    unpinned to any provider (allowlist fail-open). A str/bytes
    where a sequence-of-strings is annotated must raise TypeError
    before iteration; tuples/lists/sets/None keep working.
    (Mutation-verified: dropping the guard re-fails this test.)"""
    eps = [
        _ep("StreamLake", "0.000001", "0.000001"),
        _ep("Other", "0.000002", "0.000002"),
    ]
    for bad in ("StreamLake", b"StreamLake"):
        with pytest.raises(TypeError, match="allowed_providers"):
            providers._endpoint_candidates(eps, None, bad)
    # Controls: real sequences restrict; empty/None unrestricted.
    assert providers._endpoint_candidates(eps, None, ("StreamLake",)) == [
        (1e-06, None, None, "StreamLake")
    ]
    assert providers._endpoint_candidates(eps, None, ["Other"]) == [
        (2e-06, None, None, "Other")
    ]
    assert len(providers._endpoint_candidates(eps, None, ())) == 2
    assert len(providers._endpoint_candidates(eps, None, None)) == 2


def test_fetch_endpoints_non_str_base_url_degrades_to_empty_1357():
    """Regression #1357: fetch_endpoints promises ANY failure degrades
    to [] (never abort a run), but a non-str base_url raised raw
    AttributeError at rstrip before the try block."""
    assert providers.fetch_endpoints(None, "m/x", "k") == []
    assert providers.fetch_endpoints(123, "m/x", "k") == []


def test_provider_cost_bounds_rejects_string_allowed_providers():
    """Regression #865 (bounds site): provider_cost_bounds built
    its approved set char-by-char from a string allowlist, so a
    pinned slug never matched the char set and raised the wrong
    error (or, with approved empty, skipped the check). Strings
    raise TypeError before iteration. (Mutation-verified:
    dropping the guard re-fails this test.)"""
    for bad in ("StreamLake", b"StreamLake"):
        with pytest.raises(TypeError, match="allowed_providers"):
            providers.provider_cost_bounds(
                "https://openrouter.ai/api/v1",
                "m",
                "StreamLake",
                "k",
                allowed_providers=bad,
            )


def test_get_generation_stats_rejects_bad_wait_s_before_polling(monkeypatch):
    """Regression #862: wait_s=NaN made the poll bound never
    fire (unbounded polling); wait_s="10" raised a raw
    TypeError mid-loop after the first open. Both now fail fast
    at entry — ValueError for non-finite/negative, TypeError
    for non-numeric — before any HTTP open. wait_s=0 still
    reads exactly once (control).
    (Mutation-verified: dropping the validation re-opens the
    unbounded poll / mid-loop TypeError.)"""
    import math

    opens = []

    class FakeOpener:
        def open(self, request, timeout=None):
            opens.append(request)
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(
        providers.urllib.request, "build_opener", lambda *_: FakeOpener()
    )
    for bad in (math.nan, math.inf, -1.0):
        with pytest.raises(ValueError):
            providers.get_generation_stats(
                "https://openrouter.ai/api/v1", "k", "gen-abc", wait_s=bad
            )
    for bad in ("10", True, None):
        with pytest.raises(TypeError):
            providers.get_generation_stats(
                "https://openrouter.ai/api/v1", "k", "gen-abc", wait_s=bad
            )
    assert opens == []  # validation precedes any I/O
    # Control: wait_s=0 reads exactly once, then surfaces the 404.
    with pytest.raises(urllib.error.HTTPError):
        providers.get_generation_stats(
            "https://openrouter.ai/api/v1", "k", "gen-abc", wait_s=0
        )
    assert len(opens) == 1


def test_read_bounded_rejects_non_finite_or_negative_timeout():
    """Regression #862: timeout_s=NaN made the deadline
    comparison never fire (reads past the promised hard bound);
    inf voids it the same way; a negative timeout is a nonsense
    deadline. All raise ValueError at entry, before any read,
    and a string/bool timeout raises TypeError. Valid timeouts
    still read (control). (Mutation-verified: dropping the
    validation re-reads past a NaN deadline.)"""
    import math

    for bad in (math.nan, math.inf, -math.inf, -1.0):
        resp = _FakeResp(b"x" * 10)
        with pytest.raises(ValueError):
            providers.read_bounded(resp, timeout_s=bad)
        assert resp._offset == 0  # nothing read
    for bad in ("10", True, object()):
        with pytest.raises(TypeError):
            providers.read_bounded(_FakeResp(b"x"), timeout_s=bad)
    # Controls: finite timeout and None still read to completion.
    assert providers.read_bounded(_FakeResp(b"abc"), timeout_s=5.0) == b"abc"
    assert providers.read_bounded(_FakeResp(b"abc"), timeout_s=None) == b"abc"
    # timeout_s=0 means the deadline is already expired: any
    # bytes read past it raise TimeoutError (existing semantics).
    with pytest.raises(TimeoutError):
        providers.read_bounded(_FakeResp(b"abc"), timeout_s=0)


def test_check_rate_refuses_non_finite_rate_and_cap():
    """Regression #861: check_rate(nan, cap) and
    check_rate(huge, nan) both returned silently — NaN compares
    false against everything, so a NaN rate rode the RPC past
    MAX_BLENDED_RATE and a NaN cap disabled the gate. The choke
    point now refuses any non-finite side (rate or cap) with
    OverBudgetError; finite comparisons and None semantics are
    unchanged (controls). (Mutation-verified: dropping the
    finite checks re-fails this test silently-passing.)"""
    import math

    cap = 2e-6
    for bad_rate in (math.nan, math.inf, -math.inf):
        with pytest.raises(providers.OverBudgetError):
            providers.check_rate(bad_rate, cap)
    for bad_cap in (math.nan, math.inf, -math.inf):
        with pytest.raises(providers.OverBudgetError):
            providers.check_rate(1e-6, bad_cap)
    # Controls: finite under-cap passes, over-cap refuses, None passes.
    providers.check_rate(1e-6, cap)
    providers.check_rate(None, cap)
    providers.check_rate(1e-6, None)
    providers.check_rate(None, None)
    with pytest.raises(providers.OverBudgetError):
        providers.check_rate(3e-6, cap)


def test_check_rate_huge_int_rate_and_cap_1574():
    """Regression #1574: huge ints overflow math.isfinite and leaked raw
    OverflowError instead of the #861 refusal. Both sides refuse with
    OverBudgetError, consistent with the float inf/NaN policy (a huge
    int cap is effectively +inf and must not silently disable the gate)."""
    huge = 10**400
    with pytest.raises(providers.OverBudgetError):
        providers.check_rate(huge, 1.0)
    with pytest.raises(providers.OverBudgetError):
        providers.check_rate(huge, huge)
    with pytest.raises(providers.OverBudgetError):
        providers.check_rate(1.0, huge)


def test_canonical_model_slug_returns_stripped_slug(monkeypatch):
    """Regression #863: canonical_model_slug returned a
    whitespace-padded canonical slug verbatim, so a clean
    generation-record model never matched it on the legacy
    recovery path (fail-closed availability loss). The returned
    slug is stripped; a clean slug is unchanged (control).
    (Mutation-verified: returning the raw canonical re-fails
    this test.)"""
    payload = json.dumps({"data": {"canonical_slug": "  z-ai/glm-x-2026  "}}).encode()
    _patch_catalog_open(monkeypatch, lambda *a, **kw: _FakeResp(payload))
    providers._canonical_slug_cache.clear()
    assert (
        providers.canonical_model_slug(
            "https://openrouter.ai/api/v1", "z-ai/glm-x", "k"
        )
        == "z-ai/glm-x-2026"
    )


def test_canonical_model_slug_negative_cache_short_ttl(monkeypatch):
    """Regression #2054: a failed canonical-slug lookup is cached for
    the short negative window (no per-call refetch/WARNING during an
    outage) and retried after it instead of pinning None for the full
    catalog TTL."""
    providers._canonical_slug_cache.clear()
    base = "https://openrouter.ai/api/v1"
    model = "meta/muse-ember-1.1:free"
    key = (base, model, "k")
    calls = {"n": 0}

    def failing_open(*a, **kw):
        calls["n"] += 1
        raise OSError("network down")

    _patch_catalog_open(monkeypatch, failing_open)
    assert providers.canonical_model_slug(base, model, "k") is None
    assert calls["n"] == 1
    cached = providers._canonical_slug_cache[key]
    assert cached[1] is None
    # Inside the negative window: cached failure, no new fetch.
    providers._canonical_slug_cache[key] = (
        cached[0] - (providers._NEGATIVE_SLUG_TTL_S - 1.0),
        cached[1],
    )
    assert providers.canonical_model_slug(base, model, "k") is None
    assert calls["n"] == 1
    # Past the negative window: a real retry happens and can succeed.
    providers._canonical_slug_cache[key] = (
        cached[0] - (providers._NEGATIVE_SLUG_TTL_S + 1.0),
        cached[1],
    )
    payload = json.dumps(
        {"data": {"canonical_slug": "meta/muse-ember-1.1-20261201"}}
    ).encode()
    successes = {"n": 0}

    def working_open(*a, **kw):
        successes["n"] += 1
        return _FakeResp(payload)

    _patch_catalog_open(monkeypatch, working_open)
    assert (
        providers.canonical_model_slug(base, model, "k")
        == "meta/muse-ember-1.1-20261201"
    )
    assert successes["n"] == 1


def test_canonical_slug_cache_key_includes_api_key(monkeypatch):
    """Regression #2202: a 401 is cached as None for the negative window,
    so keying the slug cache on (base_url, model) alone let a bad/rotated
    credential poison a good key for the same base+model. The api_key is
    part of the key, mirroring #1652's catalog cache."""
    providers._canonical_slug_cache.clear()
    base = "https://openrouter.ai/api/v1"
    model = "vendor/model:free"
    payload = json.dumps({"data": {"canonical_slug": "vendor/model-20261201"}}).encode()
    calls = []

    def fake_open(request, timeout=None):
        auth = request.get_header("Authorization")
        calls.append(auth)
        if auth == "Bearer bad-key":
            raise OSError("401 Unauthorized")
        return _FakeResp(payload)

    _patch_catalog_open(monkeypatch, fake_open)
    assert providers.canonical_model_slug(base, model, "bad-key") is None
    assert (
        providers.canonical_model_slug(base, model, "good-key")
        == "vendor/model-20261201"
    )
    assert calls == ["Bearer bad-key", "Bearer good-key"]
    # A repeat with the good key is served warm, not refetched.
    assert (
        providers.canonical_model_slug(base, model, "good-key")
        == "vendor/model-20261201"
    )
    assert len(calls) == 2


def test_canonical_model_slug_rejects_traversal_and_quotes_segments_365(monkeypatch):
    """Regression #365: canonical_model_slug spliced the journalled model
    id into /model/<model> verbatim, so `../../generation?id=gen-1`
    escaped the path (with the API-key bearer header attached) or spaces/
    newlines produced malformed requests. Same validation + per-segment
    quoting as fetch_endpoints (#333): refuse traversal/empty segments,
    whitespace/control chars, backslashes, ? and #; quote the rest while
    preserving `author/model` slashes and `:variant`."""
    providers._canonical_slug_cache.clear()
    base = "https://openrouter.ai/api/v1"
    seen = []
    payload = json.dumps({"data": {"canonical_slug": "ok/x"}}).encode()

    def fake_open(request, timeout=None):
        seen.append(request.full_url)
        return _FakeResp(payload)

    _patch_catalog_open(monkeypatch, fake_open)
    for bad in (
        "../../generation?id=gen-1",
        "a/../b",
        "a/./b",
        "a//b",
        "a b/c",
        "a\nb",
        "a\tb",
        "a?x=1",
        "a#frag",
        "a\\b",
        "author/",
        "/model",
        "   ",
    ):
        assert providers.canonical_model_slug(base, bad, "k") is None, bad
    assert seen == []  # no traversal/invalid request was ever issued

    # Valid model: slashes and :variant stay literal, reserved characters
    # are percent-encoded per segment.
    assert providers.canonical_model_slug(base, "author/model:free[x]", "k") == "ok/x"
    assert seen == [f"{base}/model/author/model:free%5Bx%5D"]


def test_canonical_model_slug_single_flights_concurrent_lookups(monkeypatch):
    """Regression #2054/#642: N concurrent cold-miss lookups share one
    /model fetch; all callers get the same slug."""
    import time as _time

    providers._canonical_slug_cache.clear()
    calls = {"n": 0}
    lock = threading.Lock()
    payload = json.dumps(
        {"data": {"canonical_slug": "meta/muse-ember-1.1-20261201"}}
    ).encode()

    def slow_open(*a, **kw):
        with lock:
            calls["n"] += 1
        _time.sleep(0.2)
        return _FakeResp(payload)

    _patch_catalog_open(monkeypatch, slow_open)
    results = []

    def resolve():
        results.append(
            providers.canonical_model_slug(
                "https://openrouter.ai/api/v1", "meta/muse-ember-1.1:free", "k"
            )
        )

    threads = [threading.Thread(target=resolve) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads)
    assert calls["n"] == 1, f"expected single-flight, got {calls['n']} fetches"
    assert results == ["meta/muse-ember-1.1-20261201"] * 10


def test_inline_spend_facts_strip_model_names():
    """Regression #863: openrouter_inline_spend_facts kept
    padded served/selected model names raw, while the journal
    rebuild strips selected_model — the same response attested
    False live and True after crash recovery. Facts are
    normalized at extraction so live, journalled, and rebuilt
    facts are byte-identical. (Mutation-verified: storing the
    raw names re-fails this test.)"""
    import types as _types

    response = _types.SimpleNamespace(
        usage=_types.SimpleNamespace(
            cost=0.0003, prompt_tokens=10, completion_tokens=20
        ),
        provider="ProviderX",
        openrouter_metadata={
            "endpoints": {
                "available": [
                    {"model": "  m/x-dated  ", "selected": True},
                    {"model": "other/m "},
                    {"model": "   "},
                    {"model": 42},
                ]
            }
        },
    )
    facts = providers.openrouter_inline_spend_facts(
        response, "https://openrouter.ai/api/v1"
    )
    assert facts["selected_model"] == "m/x-dated"
    assert facts["served_models"] == ["m/x-dated", "other/m"]


def _deep_content(depth=20000):
    node = []
    for _ in range(depth):
        node = [node]
    return node


@pytest.mark.parametrize(
    "messages",
    [
        [{"content": {"a": {1, 2}}}],
        [{"content": b"bytes"}],
        [None],
        "string-is-messages",
        None,
        [{"content": _deep_content()}],
    ],
)
def test_estimate_prompt_tokens_refuses_content_it_cannot_serialize(messages):
    """#1286: the third json.dumps-on-messages site refuses, it does not crash."""
    with pytest.raises(providers.UnpriceableRoute):
        providers.estimate_prompt_tokens(messages)


def test_catalog_cache_key_includes_api_key(monkeypatch):
    """Regression #1652: a 401 degrades a catalog fetch to [] and caches
    it for the TTL, so keying the catalog cache on (base_url, model)
    alone let a bad credential poison a second route carrying the same
    base+model with a good key inside one chat() call — the good key was
    never issued a fetch and the budgeted chain failed closed.

    The api_key is part of the cache key, so each credential gets its
    own fetch."""
    calls = []

    def fake_fetch(base_url, model, api_key):
        calls.append((model, api_key))
        if api_key == "bad-key":
            return []
        return [_ep("Good", "0.0000001", "0.0000001")]

    monkeypatch.setattr(providers, "fetch_endpoints", fake_fetch)
    base = "https://openrouter.ai/api/v1"
    assert providers._fetch_endpoints_cached(base, "model-x", "bad-key") == []
    good = providers._fetch_endpoints_cached(base, "model-x", "good-key")
    assert [ep["provider_name"] for ep in good] == ["Good"]
    assert calls == [("model-x", "bad-key"), ("model-x", "good-key")]
    # A repeat call for the good key is served warm, not refetched.
    assert providers._fetch_endpoints_cached(base, "model-x", "good-key") == good
    assert calls == [("model-x", "bad-key"), ("model-x", "good-key")]


# ── fetch_endpoints never-raises contract (#1573) ─────────────────────


def test_worst_rate_groups_provider_slug_case_insensitively_1541():
    """Regression #1541: rows under case-variant provider spellings
    (Acme/acme) are the same pinned provider, so the worst-rate cap
    gate must price them together; the emitted slug keeps the dearest
    row's original casing."""
    eps = [
        _ep("Acme", "0.000001", "0.000001", context_length=200000),
        _ep("acme", "0.0001", "0.0001", context_length=200000),
    ]
    assert [(c[0], c[3]) for c in providers._endpoint_candidates(eps)] == [
        (0.0001, "acme")
    ]
    with pytest.raises(providers.OverBudgetError):
        providers.cheapest_provider_slug(eps, max_rate=5e-05)
    # Capacity filter must also treat the variant rows as one provider:
    # the dearest acme row is too small for the prompt (2048 < 4000) but
    # the cheap Acme row fits, so the case-folded slug keeps the dearest
    # row priced — without the casefold the filter would drop it.
    eps_mixed = [
        _ep("Acme", "0.000001", "0.000001", context_length=200000),
        _ep("acme", "0.0001", "0.0001", context_length=2048),
    ]
    assert [
        (c[0], c[3])
        for c in providers._endpoint_candidates(eps_mixed, est_prompt_tokens=4000)
    ] == [(0.0001, "acme")]


@pytest.mark.parametrize("base_url", ["https://[::1", "https://[::1/"])
def test_fetch_endpoints_malformed_ipv6_base_url_degrades_to_empty(base_url, caplog):
    """A base URL that fails Request construction degrades to [] with a warning.

    #1573: the URL and Request were built outside the try, so a malformed
    IPv6 base URL raised ValueError and broke the never-raises contract.
    """
    with caplog.at_level("WARNING"):
        assert providers.fetch_endpoints(base_url, "m/x", "k") == []
    assert "provider catalog fetch failed" in caplog.text


def test_estimate_prompt_tokens_parts_count_utf8_bytes_2401():
    """Regression #2401 (#1572 residual): the non-string content branch
    still ran json.dumps with ensure_ascii=True, so a structured-parts
    prompt with CJK text was over-counted ~2x (escaped \\uXXXX chars)
    instead of counted in UTF-8 bytes like the string branch."""
    text = "中" * 3000
    parts = [{"type": "text", "text": text}]
    assert providers.estimate_prompt_tokens([{"role": "user", "content": text}]) == 3000
    assert (
        providers.estimate_prompt_tokens([{"role": "user", "content": parts}]) == 3010
    )


def test_serialized_prompt_bound_counts_raw_utf8_not_escaped_ascii_2479():
    """Regression #2479: ensure_ascii=True priced CJK/emoji at 6-12
    escaped ASCII bytes each, over-reserving direct routes 6x and
    refusing an ordinary 180k-char CJK prompt as over the context."""
    messages = [{"role": "user", "content": "中" * 200_000}]
    bound = providers._serialized_prompt_bound(messages, "test-route")
    # Raw UTF-8 is 3 bytes/char (600k), not the 6-byte \uXXXX escape
    # (1.2M) that over-reserved 2x and refused the prompt outright.
    assert 600_000 <= bound < 605_000
    bounds = providers.openai_cost_bounds(
        "https://api.openai.com/v1", "gpt-6-luna", messages
    )
    assert bounds.max_prompt_tokens == bound
    # The 180k-char CJK prompt from the report used to be refused at 6x.
    smaller = providers.openai_cost_bounds(
        "https://api.openai.com/v1",
        "gpt-6-luna",
        [{"role": "user", "content": "中" * 180_000}],
    )
    assert smaller.max_prompt_tokens < 545_000
    # Lone surrogates are handled instead of crashing the bound.
    surrogate = [{"role": "user", "content": "a\ud800b"}]
    assert providers._serialized_prompt_bound(surrogate, "test-route") > 0


@pytest.mark.parametrize("discount", [1.0, 1, "1", 1.5, "2"])
def test_cost_bound_refuses_discount_at_or_above_one_1407(monkeypatch, discount):
    """Regression #1407: dropping `_dv >= 1` let discount=1.0 reserve
    zero rates and >1 reserve negative rates instead of refusing."""
    endpoint = _ep(
        "Pinned",
        "0.000001",
        "0.000002",
        context_length=4000,
        supported_parameters=["max_completion_tokens"],
    )
    endpoint["pricing"]["discount"] = discount
    monkeypatch.setattr(providers, "fetch_endpoints", lambda *a: [endpoint])
    providers._catalog_cache.clear()
    with pytest.raises(providers.UnpriceableRoute, match="invalid pricing"):
        providers.provider_cost_bounds(
            "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
        )
    # Control: just below 1 still prices positively.
    providers._catalog_cache.clear()
    endpoint["pricing"]["discount"] = 0.999
    bounds = providers.provider_cost_bounds(
        "https://openrouter.ai/api/v1", "m/x", "Pinned", "k"
    )
    assert bounds.prompt_rate > 0


@pytest.mark.parametrize(
    "base_url, expected",
    [
        ("https://openrouter.ai:8443/api/v1", False),
        ("https://openrouter.ai:443/api/v1", True),
        ("https://user:pass@openrouter.ai/api/v1", False),
        ("https://user@openrouter.ai/api/v1", False),
        ("https://openrouter.ai/api/v1?x=1", False),
        ("https://openrouter.ai/api/v1#frag", False),
        ("https://OPENROUTER.AI:443/api/v1", True),
    ],
)
def test_is_openrouter_rejects_non_official_url_components_1408(base_url, expected):
    """Regression #1408: port, userinfo, query and fragment conjuncts
    must be pinned; dropping them accepted non-official URLs as official."""
    assert providers.is_openrouter(base_url) is expected


def test_unpriced_healthy_row_disqualifies_whole_slug_1401(monkeypatch):
    """Regression #1401: legacy grouping dropped unpriced healthy rows
    per-row, so the cap passed on a pin whose serveable set included the
    unpriced row. The whole slug must now be unpriceable: a mixed
    catalog skips it in favour of a fully priced slug, and a catalog
    with only unpriceable rows refuses instead of going unpinned."""
    foo_priced = _ep("Foo", "0.00000029", "0.00000029")
    foo_unpriced = _ep("Foo", "0", "0") | {"pricing": {}}
    bar = _ep("Bar", "0.00000025", "0.00000025")

    # Mixed: Foo is unpriceable as a whole; Bar is selected.
    assert providers.cheapest_provider_slug([foo_priced, foo_unpriced, bar]) == "Bar"
    # Only Foo: no priced candidate.
    assert providers.cheapest_provider_slug([foo_priced, foo_unpriced]) is None

    # Invalid discount on one healthy row is also unpriceable.
    foo_discount = _ep("Foo", "10", "10") | {
        "pricing": {"prompt": "10", "completion": "10", "discount": "garbage"}
    }
    assert providers.cheapest_provider_slug([foo_priced, foo_discount]) is None

    # provider_pin refuses instead of returning None (unpinned send).
    monkeypatch.setattr(
        providers, "fetch_endpoints", lambda *a: [foo_priced, foo_unpriced]
    )
    providers._catalog_cache.clear()
    with pytest.raises(providers.UnpriceableRoute, match="pricing"):
        providers.provider_pin("https://openrouter.ai/api/v1", "m/x", "k", max_rate=0.3)
    # With a fully priced alternative, provider_pin pins Bar.
    monkeypatch.setattr(
        providers, "fetch_endpoints", lambda *a: [foo_priced, foo_unpriced, bar]
    )
    providers._catalog_cache.clear()
    assert providers.provider_pin(
        "https://openrouter.ai/api/v1", "m/x", "k", max_rate=0.3
    ) == {"provider": {"only": ["Bar"], "allow_fallbacks": False}}


def test_inline_spend_facts_accepts_decimal_cost_and_dict_usage_283():
    """Regression #283: inline spend facts dropped Decimal usage.cost and
    read token fields via getattr only (missing dict-shaped usage), which
    overstated spend and falsely refused valid reviews."""
    import types as _types
    from decimal import Decimal

    response = _types.SimpleNamespace(
        usage=_types.SimpleNamespace(
            cost=Decimal("0.01"), prompt_tokens=5, completion_tokens=6
        ),
        provider="ProviderX",
        openrouter_metadata=None,
    )
    facts = providers.openrouter_inline_spend_facts(
        response, "https://openrouter.ai/api/v1"
    )
    assert facts["total_cost"] == Decimal("0.01")
    assert facts["inline_prompt_tokens"] == 5
    assert facts["inline_completion_tokens"] == 6

    response = _types.SimpleNamespace(
        usage={"cost": 0.01, "prompt_tokens": 7, "completion_tokens": 8},
        provider="ProviderX",
        openrouter_metadata=None,
    )
    facts = providers.openrouter_inline_spend_facts(
        response, "https://openrouter.ai/api/v1"
    )
    assert facts["total_cost"] == Decimal("0.01")
    assert facts["inline_prompt_tokens"] == 7
    assert facts["inline_completion_tokens"] == 8


def test_select_target_rejects_string_models_and_handles_none_1355(monkeypatch):
    """Regression #1355: models as a bare string was iterated
    char-by-char (burning one catalog fetch per character, then failing
    open to unpinned); None crashed raw instead of returning None."""
    import pytest

    fetches = []
    monkeypatch.setattr(
        providers,
        "fetch_endpoints",
        lambda base, model, key: (fetches.append(model), [])[1],
    )
    with pytest.raises(TypeError, match="models must be a sequence"):
        providers.select_target("https://openrouter.ai/api/v1", "m/x", "k")
    assert fetches == []
    assert providers.select_target("https://openrouter.ai/api/v1", None, "k") is None


def test_inline_spend_facts_still_rejects_bad_costs_283():
    import types as _types
    from decimal import Decimal

    for bad in (True, Decimal("-0.01"), Decimal("NaN"), Decimal("Infinity")):
        response = _types.SimpleNamespace(
            usage={"cost": bad, "prompt_tokens": 1, "completion_tokens": 2},
            provider="ProviderX",
            openrouter_metadata=None,
        )
        facts = providers.openrouter_inline_spend_facts(
            response, "https://openrouter.ai/api/v1"
        )
        assert "total_cost" not in facts, bad


@pytest.mark.parametrize("bad", [123, True, {"Provider": 1}, object()])
def test_check_provider_sequence_rejects_non_iterable_and_mapping_2497(bad):
    """Regression #2497: non-iterables and dicts passed as allowed_providers
    must raise the named TypeError instead of crashing raw or treating
    dict keys as an allowlist."""
    with pytest.raises(
        TypeError, match=r"allowed_providers must be a sequence of provider slugs"
    ):
        providers._endpoint_candidates([], None, bad)

    with pytest.raises(
        TypeError, match=r"allowed_providers must be a sequence of provider slugs"
    ):
        providers.provider_cost_bounds(
            "https://openrouter.ai/api/v1",
            "m/x",
            "Pinned",
            "k",
            allowed_providers=bad,
        )


def test_fetch_endpoints_lone_surrogate_model_id_degrades_333():
    """quote() cannot encode a lone surrogate; it must not raise."""
    assert (
        providers.fetch_endpoints("https://openrouter.ai/api/v1", "a/\ud800", "k") == []
    )


def test_decode_content_encoding_refuses_a_second_gzip_member_1495():
    """Only the first member was decoded and the rest silently dropped."""
    import gzip

    body = gzip.compress(b"a" * 10) + gzip.compress(b"b" * 10)
    with pytest.raises(providers.ContentEncodingError, match="trailing data"):
        providers.decode_content_encoding(body, "gzip", cap=100)
    assert (
        providers.decode_content_encoding(gzip.compress(b"a" * 100), "gzip", cap=100)
        == b"a" * 100
    )
