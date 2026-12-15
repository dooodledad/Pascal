"""TDD for engine.config: .env loading, the Hermes-conformant route chain
(including route groups), and explicit-arg override."""

import os
from dataclasses import replace

import pytest

from engine import config
from engine.config import RouteSpec, Settings, load_dotenv


def test_routes_model_lists_have_no_duplicate_entries():
    """Regression #63: a duplicated candidate is dead weight that
    misleads promotion/selection edits (the OpenRouter glm entry)."""
    from engine.config import ROUTES

    for spec in ROUTES:
        models = spec.model if isinstance(spec.model, list) else [spec.model]
        cleaned = [str(m).strip() for m in models if str(m or "").strip()]
        assert len(cleaned) == len(set(cleaned)), (spec.provider, cleaned)


def test_load_dotenv_reads_file_without_overriding_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "# comment\nREVIEW_BASE_URL=https://example.invalid/v1\nREVIEW_MODEL=from-dotenv\n"
    )
    monkeypatch.setenv("REVIEW_MODEL", "from-real-env")
    monkeypatch.setenv("REVIEW_BASE_URL", "https://real-env.example/v1")
    load_dotenv()
    # Regression #50: real env wins for REVIEW_BASE_URL too, not just .env.
    assert os.environ["REVIEW_BASE_URL"] == "https://real-env.example/v1"
    assert os.environ["REVIEW_MODEL"] == "from-real-env"  # real env wins
    # Without a real-env value, the .env value still fills in.
    monkeypatch.delenv("REVIEW_BASE_URL")
    load_dotenv()
    assert os.environ["REVIEW_BASE_URL"] == "https://example.invalid/v1"


def test_load_dotenv_strips_utf8_bom_from_first_key(tmp_path, monkeypatch):
    """Regression #345: a BOM'd .env stored the first variable under a
    \ufeff-prefixed key nothing reads; later lines were unaffected."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REVIEW_MIN_CONFIDENCE", raising=False)
    monkeypatch.delenv("REVIEW_TIMEOUT_S", raising=False)
    (tmp_path / ".env").write_bytes(
        b"\xef\xbb\xbfREVIEW_MIN_CONFIDENCE=0.99\nREVIEW_TIMEOUT_S=42\n"
    )
    load_dotenv()
    assert os.environ["REVIEW_MIN_CONFIDENCE"] == "0.99"
    assert os.environ["REVIEW_TIMEOUT_S"] == "42"
    assert not any(key.startswith("\ufeff") for key in os.environ)


def test_load_dotenv_skips_empty_key_lines(tmp_path, monkeypatch):
    """Regression #451: an empty-key line (=value) is the same junk
    class as blank/comment lines — skip it, don't abort the file
    with the OSError from putenv(""). Lines after it must load."""
    monkeypatch.chdir(tmp_path)
    for var in ("FUZZ_A", "FUZZ_B"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / ".env").write_text("=orphan\nFUZZ_A=one\n   =two\nFUZZ_B=three\n")
    load_dotenv()
    assert os.environ["FUZZ_A"] == "one"
    assert os.environ["FUZZ_B"] == "three"
    assert "" not in os.environ


def test_load_dotenv_only_strips_matched_quote_pair(tmp_path, monkeypatch):
    """Regression #984: partially-quoted values must not lose inner quotes."""
    monkeypatch.chdir(tmp_path)
    for var in ("PROBE_A", "PROBE_B", "PROBE_C", "PROBE_D"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / ".env").write_text(
        "PROBE_A=\"pytest -k 'slow'\"\n"
        'PROBE_B=pytest -k "slow"\n'
        'PROBE_C=""x""\n'
        "PROBE_D='pytest -k slow'\n"
    )
    load_dotenv()
    assert os.environ["PROBE_A"] == "pytest -k 'slow'"
    assert os.environ["PROBE_B"] == 'pytest -k "slow"'
    assert os.environ["PROBE_C"] == '"x"'
    assert os.environ["PROBE_D"] == "pytest -k slow"


def test_load_dotenv_directory_path_is_noop(tmp_path, monkeypatch):
    """Regression #451: a directory passed by mistake no-ops like a
    missing file instead of raising IsADirectoryError on read."""
    monkeypatch.chdir(tmp_path)
    load_dotenv(tmp_path)  # must not raise


def test_load_dotenv_unreadable_file_is_noop_with_warning(
    tmp_path, monkeypatch, caplog
):
    """Regression #1693: an existing-but-unreadable .env (chmod 000)
    must no-op with a warning like a missing file, not escape a raw
    PermissionError/OSError that traceback-tops every entrypoint."""
    import logging

    target = tmp_path / "noaccess.env"
    target.write_text("X1693=1\n")
    target.chmod(0)
    try:
        with caplog.at_level(logging.WARNING, logger="engine.config"):
            load_dotenv(target)  # must not raise
    finally:
        target.chmod(0o644)
    assert "X1693" not in os.environ
    assert "could not read .env" in caplog.text


def test_load_dotenv_missing_file_is_noop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REVIEW_BASE_URL", raising=False)
    load_dotenv()
    assert "REVIEW_BASE_URL" not in os.environ


def _clear_route_env(monkeypatch):
    for var in (
        "REVIEW_BASE_URL",
        "REVIEW_API_KEY",
        "REVIEW_MODEL",
        "REVIEW_MIN_CONFIDENCE",
        "REVIEW_ALLOW_NITS",
        "REVIEW_MAX_BLENDED_RATE",
        "REVIEW_TIMEOUT_S",
        "REVIEW_BATCH_WAIT_S",
        "REVIEW_REPO_CONTEXT",
        "NOUS_API_KEY",
        "NVIDIA_API_KEY",
        "CROWLLM_API_KEY",
        # #835: a present LOCAL_API_KEY builds a local route and
        # silently un-refuses the refusal tests; REVIEW_LOCAL_BASE_URL
        # similarly steers the local-auto default test.
        "LOCAL_API_KEY",
        "REVIEW_LOCAL_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    # Leave OPENROUTER_API_KEY alone since it's the primary route
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")


def test_expert_categories_env_parsing_and_settings_validation(tmp_path, monkeypatch):
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(
        "REVIEW_EXPERT_CATEGORIES", "security,performance,bogus,security"
    )
    assert Settings.from_env().expert_categories == ("security", "performance")

    monkeypatch.setenv("REVIEW_EXPERT_CATEGORIES", "bogus-only")
    assert Settings.from_env().expert_categories == (
        "correctness",
        "security",
        "performance",
    )

    route = Settings.from_env().routes[0]
    base = dict(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.7,
        allow_nits=False,
        routes=(route,),
    )
    with pytest.raises(ValueError):
        Settings(**base, expert_categories=("correctness",))
    deduped = Settings(
        **base, expert_categories=["security", "security", "performance"]
    )
    assert deduped.expert_categories == ("security", "performance")


def test_settings_expert_categories_normalized_and_validated(tmp_path, monkeypatch):
    """Regression #1013: direct construction must normalize case/
    whitespace and reject unknown specialists at the constructor,
    instead of storing them verbatim for the reviewer to silently
    intersect away (case-sensitively) and substitute the trio."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    route = Settings.from_env().routes[0]
    base = dict(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.7,
        allow_nits=False,
        routes=(route,),
    )

    normalized = Settings(
        **base, expert_categories=(" Correctness ", "SECURITY", "correctness")
    )
    assert normalized.expert_categories == ("correctness", "security")

    with pytest.raises(ValueError, match="bogus1.*bogus2"):
        Settings(**base, expert_categories=("bogus1", "bogus2"))
    with pytest.raises(ValueError, match="bogus"):
        Settings(**base, expert_categories=("correctness", "bogus"))
    # All known specialists are accepted.
    all_known = Settings(
        **base,
        expert_categories=(
            "correctness",
            "security",
            "performance",
            "style",
            "documentation",
            "maintainability",
        ),
    )
    assert len(all_known.expert_categories) == 6


def test_settings_reject_unknown_pass_mode_and_prompt_version(tmp_path, monkeypatch):
    """Regression #73: typos must fail fast, not silently downgrade."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    route = Settings.from_env().routes[0]
    base = dict(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.7,
        allow_nits=False,
        routes=(route,),
    )

    for mode in ("single", "per_file", "checklist", "experts"):
        assert Settings(**base, pass_mode=mode).pass_mode == mode
    for version in ("v6", "v7", "v8", "v9", "v10", "v11", "v12", "v14", "v15"):
        assert Settings(**base, prompt_version=version).prompt_version == version

    with pytest.raises(ValueError, match="unknown pass_mode"):
        Settings(**base, pass_mode="bogus-mode")
    with pytest.raises(ValueError, match="unknown pass_mode"):
        Settings(**base, pass_mode=None)
    for bad_version in ("v13", "v999", "", None):
        with pytest.raises(ValueError, match="unknown prompt_version"):
            Settings(**base, prompt_version=bad_version)

    assert Settings(**base, verify_exec_cmd="make test").verify_exec_cmd == "make test"
    with pytest.raises(ValueError, match="verify_exec_cmd"):
        Settings(**base, verify_exec_cmd="   ")
    with pytest.raises(ValueError, match="verify_exec_cmd"):
        Settings(**base, verify_exec_cmd="x" * 501)
    # Regression #940: the isinstance conjunct is load-bearing —
    # deleting it escapes AttributeError ('int' has no 'strip')
    # instead of ValueError on a non-string verify_exec_cmd.
    for bad_cmd in (123, b"make test", ["make", "test"]):
        with pytest.raises(ValueError, match="verify_exec_cmd"):
            Settings(**base, verify_exec_cmd=bad_cmd)

    # Regression #1349: reasoning gets the same hygiene as sibling
    # strings — non-string/blank refused at construction, padded
    # values stripped, whitespace-only env maps to None.
    assert Settings(**base, reasoning="medium").reasoning == "medium"
    assert Settings(**base, reasoning="none").reasoning == "none"
    assert Settings(**base, reasoning=" high ").reasoning == "high"
    for bad_reasoning in (123, b"high", ["high"], "   ", ""):
        with pytest.raises(ValueError, match="reasoning must be a non-empty"):
            Settings(**base, reasoning=bad_reasoning)
    # Regression #1597: the documented vocabulary is enforced —
    # garbage like "banana" fails fast at startup instead of being
    # forwarded verbatim as the provider effort param. "none" stays
    # valid: it is the deliberate sentinel engine/providers.py
    # special-cases (pinned-route temperature), pinned above.
    assert Settings(**base, reasoning="low").reasoning == "low"
    for garbage in ("banana", "LOW", "medium-high", "minimal"):
        with pytest.raises(ValueError, match="reasoning must be"):
            Settings(**base, reasoning=garbage)
    monkeypatch.setenv("REVIEW_REASONING", "   ")
    assert Settings.from_env().reasoning is None
    monkeypatch.setenv("REVIEW_REASONING", " high ")
    assert Settings.from_env().reasoning == "high"
    monkeypatch.delenv("REVIEW_REASONING", raising=False)

    # The env boundary goes through the same validation.
    monkeypatch.setenv("REVIEW_PASS_MODE", "bogus-mode")
    with pytest.raises(ValueError, match="unknown pass_mode"):
        Settings.from_env()


@pytest.mark.parametrize(
    "var",
    [
        "REVIEW_MIN_CONFIDENCE",
        "REVIEW_TIMEOUT_S",
        "REVIEW_MAX_BLENDED_RATE",
        "REVIEW_BATCH_WAIT_S",
    ],
)
def test_numeric_env_vars_name_the_variable_on_parse_error(tmp_path, monkeypatch, var):
    """Regression #93: typo'd numerics name the variable, not bare float()."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    monkeypatch.setenv(var, "banana")
    with pytest.raises(ValueError, match=rf"{var} must be a number, got 'banana'"):
        Settings.from_env()


def test_default_chain_is_the_keyed_hermes_routes_in_order(tmp_path, monkeypatch):
    """No pin: every keyed Hermes route, config order, first is primary."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CROWLLM_API_KEY", "crow")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    s = Settings.from_env()
    assert [(r.provider, r.model) for r in s.routes] == [
        # the OpenRouter route — Muse Ember only (ERNIE commented out)
        ("openrouter", "meta/muse-ember-1.1:free"),
        # the CrowLLM fallback — after OpenRouter, before local
        ("crowllm", "muse-ember-1-1:free"),
        # the Kilo fallback — keyless, after CrowLLM, before local
        ("kilo", "muse-ember-1.1:free"),
    ]
    assert s.routes[0].models == ("meta/muse-ember-1.1:free",)
    # the commented-out nvidia route and unkeyed nous route are skipped
    assert all(r.provider not in ("nvidia", "nous", "experiential") for r in s.routes)
    assert (s.model, s.base_url, s.api_key) == (
        "meta/muse-ember-1.1:free",
        "https://openrouter.ai/api/v1",
        "or",
    )


def test_a_key_for_a_route_outside_the_table_never_opens_a_provider(
    tmp_path, monkeypatch
):
    """The chain comes from ROUTES, and only from ROUTES.

    A key for a provider that is not in the table must not create a route
    for it: the operator curates the table, and an unused key (or a
    leftover env var) must never silently become a review destination.
    """
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")

    settings = Settings.from_env()

    assert all(route.provider != "nvidia" for route in settings.routes)
    assert all(route.provider != "nous" for route in settings.routes)


def test_review_model_pin_selects_in_set_route(tmp_path, monkeypatch):
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    s = Settings.from_env(model="meta/muse-ember-1.1:free")
    assert s.model == "meta/muse-ember-1.1:free"
    # the pin matches the OpenRouter group's first candidate: the whole group
    # is promoted, never collapsed to the single pinned member
    assert s.base_url == "https://openrouter.ai/api/v1"
    assert s.routes[0].model == "meta/muse-ember-1.1:free"
    assert len(s.routes[0].models) == 1
    # OpenRouter promoted to primary; the keyless Kilo route trails it
    # (NVIDIA stays commented out).
    assert [r.provider for r in s.routes] == ["openrouter", "kilo"]


def test_repo_context_is_opt_in(tmp_path, monkeypatch):
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    assert Settings.from_env().repo_context is False
    monkeypatch.setenv("REVIEW_REPO_CONTEXT", "true")
    assert Settings.from_env().repo_context is True


def test_review_model_outside_hermes_set_is_refused(tmp_path, monkeypatch):
    """A typo'd or invented model must fail loudly, never open a new provider."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    with pytest.raises(ValueError, match="not in the Hermes model set"):
        Settings.from_env(model="some/random-model")


def test_keyless_run_refuses_instead_of_silent_empty_key(tmp_path, monkeypatch):
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    # The keyless Kilo route always rides along, so a no-keys run resolves
    # to it alone — empty api_key is its documented contract — instead of
    # refusing with the no-key error.
    s = Settings.from_env()
    assert [(r.provider, r.model, r.api_key) for r in s.routes] == [
        ("kilo", "muse-ember-1.1:free", "")
    ]
    # With the keyless route removed from the table the old guard is
    # back: an all-keyed table with no key set refuses, naming the vars.
    monkeypatch.setattr(config, "ROUTES", [r for r in config.ROUTES if r.key_env])
    with pytest.raises(ValueError, match="no route in the Hermes model set has a key"):
        Settings.from_env()


def test_explicit_base_url_pins_single_route(tmp_path, monkeypatch):
    """The one-off-experiment hatch: an explicit endpoint bypasses the chain."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("REVIEW_API_KEY", "k")
    s = Settings.from_env(model="m")
    assert (s.base_url, s.model, s.api_key) == ("https://example.invalid/v1", "m", "k")
    assert len(s.routes) == 1


def test_explicit_hatch_without_model_defaults_to_endpoint_routestable_model(
    tmp_path, monkeypatch
):
    """Regression #746: the documented two-variable hatch (REVIEW_BASE_URL +
    REVIEW_API_KEY, no REVIEW_MODEL) used to fall back to the paid
    DEFAULT_MODEL (z-ai/glm-5.3, ~$0.73/Mtok) and die on its own
    guardrail at the default 0.3 cap. It must instead inherit the first
    candidate of the ROUTES entry serving that endpoint."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("REVIEW_API_KEY", "k")
    s = Settings.from_env()
    assert s.model == config._models_of(config.ROUTES[0])[0]
    assert s.model != "z-ai/glm-5.3"


def test_explicit_hatch_without_model_defaults_to_first_routestable_model_offtable(
    tmp_path, monkeypatch
):
    """Regression #746: an endpoint outside the ROUTES table still gets
    the chain HEAD's first candidate, not a paid hardcoded fallback."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("REVIEW_API_KEY", "k")
    s = Settings.from_env()
    assert s.model == config._models_of(config.ROUTES[0])[0]
    assert s.model != "z-ai/glm-5.3"


def test_settings_scalar_overrides(tmp_path, monkeypatch):
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    s = Settings.from_env()
    assert s.min_confidence == 0.7
    assert s.allow_nits is False
    s2 = Settings.from_env(min_confidence=0.9, allow_nits=True)
    assert (s2.min_confidence, s2.allow_nits) == (0.9, True)


@pytest.mark.parametrize(
    ("env_name", "field"),
    [
        ("REVIEW_MIN_CONFIDENCE", "min_confidence"),
        ("REVIEW_MAX_BLENDED_RATE", "max_blended_rate"),
        ("REVIEW_TIMEOUT_S", "timeout_s"),
        ("REVIEW_BATCH_WAIT_S", "batch_wait_s"),
    ],
)
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_settings_reject_non_finite_float_environment_values(
    tmp_path, monkeypatch, env_name, field, value
):
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    monkeypatch.setenv(env_name, value)

    with pytest.raises(ValueError, match=f"{field} must be finite"):
        Settings.from_env()


@pytest.mark.parametrize(
    "field", ["min_confidence", "max_blended_rate", "timeout_s", "batch_wait_s"]
)
def test_settings_reject_non_finite_explicit_overrides(tmp_path, monkeypatch, field):
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")

    settings = Settings.from_env()
    with pytest.raises(ValueError, match=f"{field} must be finite"):
        replace(settings, **{field: float("nan")})


# ── route groups (lists of models / providers) ────────────────────────

_OR = "https://openrouter.ai/api/v1"
_NV = "https://integrate.api.nvidia.com/v1"


def test_openrouter_group_stays_one_route(tmp_path, monkeypatch):
    """A model list on OpenRouter is one chain position, priced per call;
    the provider allowlist rides along and the mirror fields keep pointing
    at the group's first candidate."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        config,
        "ROUTES",
        [
            RouteSpec(
                "openrouter",
                _OR,
                [
                    "openai/gpt-6.2-astra-pro",
                    "openai/gpt-6.2-astra",
                    "anthropic/claude-fable-5.2",
                ],
                "OPENROUTER_API_KEY",
                ("StreamLake", "Sail Research"),
            ),
        ],
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    s = Settings.from_env()
    assert len(s.routes) == 1
    # stripped, de-duplicated, order kept
    assert s.routes[0].models == (
        "openai/gpt-6.2-astra-pro",
        "openai/gpt-6.2-astra",
        "anthropic/claude-fable-5.2",
    )
    assert s.routes[0].allowed_providers == ("StreamLake", "Sail Research")
    assert (s.model, s.base_url, s.api_key) == ("openai/gpt-6.2-astra-pro", _OR, "or")


def test_non_openrouter_list_expands_to_ordered_fallbacks(tmp_path, monkeypatch):
    """No pricing catalog to rank by → the list resolves to one single-model
    route per entry, in order."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        config,
        "ROUTES",
        [
            RouteSpec(
                "nvidia", _NV, ["moonshotai/kimi-k3", "z-ai/glm-5.3"], "NVIDIA_API_KEY"
            ),
        ],
    )
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    s = Settings.from_env()
    assert [r.model for r in s.routes] == ["moonshotai/kimi-k3", "z-ai/glm-5.3"]


def test_review_model_inside_group_selects_whole_route(tmp_path, monkeypatch):
    """REVIEW_MODEL promotes the route containing it to primary; the group
    stays whole (its members are the candidates it was defined to optimize
    over) and is not duplicated behind itself."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        config,
        "ROUTES",
        [
            RouteSpec("openrouter", _OR, ["m/one", "m/two"], "OPENROUTER_API_KEY"),
            RouteSpec("nvidia", _NV, "m/three", "NVIDIA_API_KEY"),
        ],
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    s = Settings.from_env(model="m/two")
    assert [r.models for r in s.routes] == [("m/one", "m/two"), ("m/three",)]


def test_review_model_outside_group_members_is_refused(tmp_path, monkeypatch):
    """The refusal set is the flattened model list — group members count."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        config,
        "ROUTES",
        [
            RouteSpec("openrouter", _OR, ["m/one", "m/two"], "OPENROUTER_API_KEY"),
        ],
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    with pytest.raises(ValueError, match="m/one.*m/two"):
        Settings.from_env(model="m/other")


def test_review_model_in_unkeyed_group_refuses_keyless(tmp_path, monkeypatch):
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        config,
        "ROUTES",
        [
            RouteSpec("openrouter", _OR, ["m/one", "m/two"], "OPENROUTER_API_KEY"),
        ],
    )
    with pytest.raises(ValueError, match="refusing to run keyless"):
        Settings.from_env(model="m/two")


def test_empty_model_list_is_refused(tmp_path, monkeypatch):
    """A route that names no models is a config error, not a skip."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        config,
        "ROUTES",
        [
            RouteSpec("openrouter", _OR, [], "OPENROUTER_API_KEY"),
        ],
    )
    with pytest.raises(ValueError, match="lists no models"):
        Settings.from_env()


# ── max blended rate / batch wait ─────────────────────────────────────


def test_max_blended_rate_default_env_and_arg(tmp_path, monkeypatch):
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    assert Settings.from_env().max_blended_rate == 0.3  # $0.30/Mtok default
    monkeypatch.setenv("REVIEW_MAX_BLENDED_RATE", "0.5")
    assert Settings.from_env().max_blended_rate == 0.5
    assert Settings.from_env(max_blended_rate=0.1).max_blended_rate == 0.1  # arg wins


def test_configure_logging_enables_info():
    """configure_logging is the shared entrypoint setup (#386): after
    it, a fresh logger reports INFO enabled (root default WARNING
    drops them). Runs against real logging state, restored after."""
    import logging

    from engine.config import configure_logging

    root = logging.getLogger()
    old_level, old_handlers = root.level, root.handlers[:]
    # basicConfig is a no-op once handlers exist, so clear them to
    # exercise the real path, then restore whatever was there.
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    try:
        probe = logging.getLogger("delivery.worker")
        assert probe.getEffectiveLevel() == logging.WARNING
        assert not probe.isEnabledFor(logging.INFO)
        configure_logging()
        assert probe.getEffectiveLevel() == logging.INFO
        assert probe.isEnabledFor(logging.INFO)
    finally:
        root.handlers[:] = old_handlers
        root.setLevel(old_level)


def test_configure_logging_writes_the_log_file(tmp_path, monkeypatch):
    """A blocked review must leave a trace on disk, not only on a stdout
    that died with the terminal: the file handler has to exist and be
    flushed by the same record path INFO logs use."""
    import logging

    from engine.config import configure_logging, log_file

    opened = []
    root = logging.getLogger()
    old_level, old_handlers = root.level, root.handlers[:]
    root.handlers.clear()
    try:
        configure_logging(log_to=tmp_path / "logs" / "worker.log")
        opened = list(root.handlers)
        logging.getLogger("delivery.worker").warning("blocked review trace")
        for handler in root.handlers:
            handler.flush()
    finally:
        root.handlers[:] = old_handlers
        root.setLevel(old_level)
        for handler in opened:
            handler.close()

    assert (tmp_path / "logs" / "worker.log").is_file()
    assert "blocked review trace" in (tmp_path / "logs" / "worker.log").read_text()

    # Both processes log beside the ledger, so a deployment needs no
    # second knob for rotation: REVIEW_DELIVERY_DB names the data dir.
    monkeypatch.setenv("REVIEW_DELIVERY_DB", str(tmp_path / "db" / "delivery.sqlite3"))
    assert log_file("worker") == tmp_path / "db" / "logs" / "worker.log"
    assert log_file("server") == tmp_path / "db" / "logs" / "server.log"


def test_batch_wait_s_default_env_and_arg(tmp_path, monkeypatch):
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    assert Settings.from_env().batch_wait_s == 1800.0
    monkeypatch.setenv("REVIEW_BATCH_WAIT_S", "60")
    assert Settings.from_env().batch_wait_s == 60.0
    assert Settings.from_env(batch_wait_s=5).batch_wait_s == 5.0  # arg wins


@pytest.mark.parametrize(
    "field", ["min_confidence", "timeout_s", "max_blended_rate", "batch_wait_s"]
)
@pytest.mark.parametrize("bad", [True, False])
def test_settings_rejects_bool_numeric_knobs(tmp_path, monkeypatch, field, bad):
    """Regression #607: __post_init__ checked only math.isfinite(),
    and bool subclasses int — True≡1.0, False≡0.0 silently passed,
    reprogramming timeouts/budgets. Every numeric knob must reject
    bools explicitly, like max_comments already does."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    settings = Settings.from_env()
    # 0.0 is a valid value for every knob except timeout_s, which
    # must be > 0 (#1241); use 0.5 there.
    for good in (0.5, 1.0, 0.0):
        if field == "timeout_s" and good == 0.0:
            continue
        replace(settings, **{field: good})  # real numbers still pass
    with pytest.raises(ValueError, match=f"{field} must be finite"):
        replace(settings, **{field: bad})


def test_env_example_model_examples_name_served_models():
    """Regression #771: .env.example advertised kimi-k3 / nemotron-3-ultra
    examples that the router refuses as not in the Hermes model set.
    The parentheticals must name models the active ROUTES serve."""
    from pathlib import Path

    from engine.config import ROUTES, _models_of

    text = (Path(__file__).resolve().parent.parent / ".env.example").read_text()
    served_by_key = {
        spec.key_env: set(_models_of(spec)) for spec in ROUTES if spec.key_env
    }
    for key_env, served in served_by_key.items():
        for line in text.splitlines():
            if key_env in line and "(" in line:
                for token in line.split("(", 1)[-1].split(")")[0].split(","):
                    token = token.strip().rstrip(".")
                    if token:
                        assert token in served, (line, token)
    assert "kimi-k3" not in text
    assert "nemotron" not in text


def test_env_example_precision_gate_names_no_cli_override():
    """Regression #770: .env.example claimed CLI flags override the
    precision gate, but no shipped CLI has such a flag. The real
    per-repo override is .pascal/review.toml (engine/rules.py
    effective_settings)."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / ".env.example").read_text()
    assert "CLI flags override" not in text
    assert "review.toml" in text


def test_local_model_pin_resolves_to_local_route(tmp_path, monkeypatch):
    """Regression: starting the local worker with LOCAL_API_KEY set and
    REVIEW_MODEL naming a local model (model-a) raised "not in the
    Hermes model set" — the documented local route was commented out
    of ROUTES and _resolve_routes never consulted LOCAL_API_KEY.
    A non-Hermes pin with a local key configured must resolve to the
    local route (REVIEW_LOCAL_BASE_URL override honored)."""
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    monkeypatch.setenv("REVIEW_MODEL", "model-a")
    monkeypatch.setenv("REVIEW_LOCAL_BASE_URL", "http://localhost:11434/v1")

    s = Settings.from_env()

    assert s.model == "model-a"
    assert s.base_url == "http://localhost:11434/v1"
    assert s.api_key == "local-key"
    assert s.routes[0].provider == "local"
    # No cloud key is set, so only the keyless Kilo route trails local.
    assert [r.provider for r in s.routes] == ["local", "kilo"]


def test_local_auto_model_uses_local_default_base_url(tmp_path, monkeypatch):
    """REVIEW_MODEL=auto (documented local selection) with LOCAL_API_KEY
    set resolves to the local route at DEFAULT_LOCAL_BASE_URL."""
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    monkeypatch.setenv("REVIEW_MODEL", "auto")

    s = Settings.from_env()

    assert s.routes[0].provider == "local"
    assert s.base_url == config.DEFAULT_LOCAL_BASE_URL
    assert s.api_key == "local-key"


def test_non_hermes_pin_without_local_key_still_refuses(tmp_path, monkeypatch):
    """Guard: the local escape requires LOCAL_API_KEY — a typo'd pin
    with no local key configured still fails loudly."""
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LOCAL_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")

    with pytest.raises(ValueError, match="not in the Hermes model set"):
        Settings.from_env(model="model-a")


def test_readme_config_table_lists_live_delivery_vars():
    """Regression #811: the README Configuration table omitted nine
    live vars — the GitHub App creds, provider keys, PASCAL_PLATFORM,
    the GitLab trio, and REVIEW_DRY_RUN (the live-posting safety
    switch). Each must appear as a table row. PASCAL_PLATFORM's
    `github` default is also stated in the table."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    for var in (
        "GITHUB_APP_ID",
        "GITHUB_APP_PRIVATE_KEY_PATH",
        "GITHUB_WEBHOOK_SECRET",
        "OPENROUTER_API_KEY",
        "NVIDIA_API_KEY",
        "PASCAL_PLATFORM",
        "GITLAB_TOKEN",
        "GITLAB_API_URL",
        "REVIEW_DRY_RUN",
    ):
        assert f"| `{var}` |" in text, var
    platform_row = next(
        line for line in text.splitlines() if line.startswith("| `PASCAL_PLATFORM`")
    )
    assert "github" in platform_row.split("|")[2]


def test_readme_structure_tree_describes_entrypoint_supervision():
    """Regression #887: the README structure tree described the Docker
    entrypoint as "server (bg) + worker (fg)", but delivery/entrypoint.sh
    backgrounds both children under shell supervision — a foreground
    worker would have hidden a server death (the very failure the
    supervision loop exists to catch)."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    tree_line = next(line for line in text.splitlines() if "entrypoint.sh #" in line)
    assert "worker (fg)" not in tree_line
    assert "server (bg)" in tree_line
    assert "worker (bg)" in tree_line


def test_install_dir_dotenv_anchors_load(tmp_path, monkeypatch):
    """Regression #809: load_dotenv() with install_dir=True reads the
    .env beside the engine package (the Pascal install), never the
    caller's cwd tree .env."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("REVIEW_BASE_URL=from-tree\n")
    for var in ("REVIEW_BASE_URL", "REVIEW_MODEL", "REVIEW_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("REVIEW_API_KEY", "k")
    # no .env beside the engine package in the test env (repo root may
    # or may not have one): the tree value must not leak in either way.
    saved_env = dict(os.environ)
    try:
        load_dotenv(install_dir=True)
        assert os.environ.get("REVIEW_BASE_URL") != "from-tree"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


def test_local_route_trails_cloud_chain_as_last_fallback(tmp_path, monkeypatch):
    """With LOCAL_API_KEY set, the local route is appended AFTER the
    keyed cloud chain (OpenRouter -> CrowLLM -> local), reached only
    when the cloud routes fail; the cloud primary is unchanged."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("CROWLLM_API_KEY", "crow-key")
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    monkeypatch.setenv("REVIEW_LOCAL_BASE_URL", "http://localhost:3001/v1")

    s = Settings.from_env()

    providers = [r.provider for r in s.routes]
    assert providers[0] == "openrouter"
    assert providers[-1] == "local"
    assert s.routes[-1].base_url == "http://localhost:3001/v1"
    assert s.routes[-1].model == "auto"
    assert s.base_url != s.routes[-1].base_url

    # Cloud routes ahead of local are the keyed ones, unchanged order:
    # CrowLLM trails OpenRouter and precedes local.
    assert "crowllm" in providers
    assert (
        providers.index("openrouter")
        < providers.index("crowllm")
        < providers.index("local")
    )
    assert "nvidia" not in providers


def test_local_fallback_opt_out_removes_trailing_local_route(tmp_path, monkeypatch):
    """REVIEW_LOCAL_FALLBACK=0|false|off|no removes the trailing local
    route; the cloud chain alone resolves (local still reachable via an
    explicit REVIEW_MODEL=auto pin)."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    for off in ("0", "false", "off", "no"):
        monkeypatch.setenv("REVIEW_LOCAL_FALLBACK", off)
        s = Settings.from_env()
        assert all(r.provider != "local" for r in s.routes), off

    monkeypatch.setenv("REVIEW_LOCAL_FALLBACK", "0")
    monkeypatch.setenv("REVIEW_MODEL", "auto")
    s = Settings.from_env()
    assert s.routes[0].provider == "local"


def test_local_fallback_absent_without_local_key(tmp_path, monkeypatch):
    """No LOCAL_API_KEY -> no trailing local route (chain is cloud only),
    and the no-key refusal message is unchanged."""
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("LOCAL_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")

    s = Settings.from_env()
    assert all(r.provider != "local" for r in s.routes)


def test_parse_category_thresholds_skips_invalid_entries_keeps_valid(
    monkeypatch, caplog
):
    """Regression #948: one invalid REVIEW_CATEGORY_THRESHOLDS entry
    silently discarded ALL valid thresholds (fail-open gate). Invalid
    entries are skipped with a warning; valid ones survive."""
    import logging

    from engine.config import _parse_category_thresholds

    monkeypatch.setenv(
        "REVIEW_CATEGORY_THRESHOLDS",
        '{"correctness": 0.8, "style": "strict", "security": 0.9, '
        '"perf": 2, "flag": true}',
    )
    with caplog.at_level(logging.WARNING, logger="engine.config"):
        result = _parse_category_thresholds()
    assert result == {"correctness": 0.8, "security": 0.9}
    assert "skipping invalid entry 'style'" in caplog.text
    # All-invalid mapping still disables thresholds entirely.
    monkeypatch.setenv("REVIEW_CATEGORY_THRESHOLDS", '{"style": "strict"}')
    assert _parse_category_thresholds() is None
    # Unset/empty still None; a clean mapping is untouched.
    monkeypatch.delenv("REVIEW_CATEGORY_THRESHOLDS", raising=False)
    assert _parse_category_thresholds() is None
    monkeypatch.setenv("REVIEW_CATEGORY_THRESHOLDS", '{"correctness": 0.8}')
    assert _parse_category_thresholds() == {"correctness": 0.8}


def test_settings_expert_categories_drops_blank_entries(tmp_path, monkeypatch):
    """#934: blank/whitespace-only expert_categories are dropped before
    the at-least-two check, so ('correctness', '') raises the documented
    ValueError instead of constructing a '' category."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    route = Settings.from_env().routes[0]
    base = dict(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.7,
        allow_nits=False,
        routes=(route,),
    )

    for cats in (("correctness", ""), ("correctness", "  ")):
        with pytest.raises(ValueError, match="at least two specialists"):
            Settings(**base, expert_categories=cats)
    # Control: a blank entry alongside two real categories is dropped.
    ok = Settings(**base, expert_categories=("correctness", " ", "security"))
    assert ok.expert_categories == ("correctness", "security")


def test_readme_prerequisites_list_all_required_permissions():
    """Regression #888: the Quick Start Prerequisites line omitted
    Commit statuses and Issues, which the detailed permission list
    below requires and the adapters call (create_status,
    create_issue_comment) — an operator following the first summary
    alone creates an under-permissioned app."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    prereq = next(
        line for line in text.splitlines() if line.startswith("- A GitHub App with **")
    )
    for permission in (
        "**Pull requests: Read & Write**",
        "**Contents: Read**",
        "**Commit statuses: Read & Write**",
        "**Issues: Read & Write**",
        "**Webhooks: Active**",
    ):
        assert permission in prereq, permission


def test_docker_local_model_docs_use_review_local_base_url(tmp_path, monkeypatch):
    """Regression #885: README + .env.example routed Docker operators
    to the host model via REVIEW_BASE_URL (the experiment hatch in
    engine/config.py), which never consults LOCAL_API_KEY — its key
    resolves from REVIEW_API_KEY / keyed routes / OPENROUTER_API_KEY,
    so the documented sequence sent a placeholder cloud key to the
    host model — while the correct knob, REVIEW_LOCAL_BASE_URL with
    LOCAL_API_KEY + REVIEW_MODEL=auto, was documented three lines
    later. The Step-6 Docker block also set only LOCAL_API_KEY, i.e.
    container-localhost, where no model listens."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = " ".join((root / "README.md").read_text().split())
    env_example = " ".join((root / ".env.example").read_text().split())
    # The correct Docker knob, with key + model pin alongside it.
    assert "REVIEW_LOCAL_BASE_URL=http://host.docker.internal:8080/v1" in readme
    assert "-e REVIEW_LOCAL_BASE_URL=http://host.docker.internal:8080/v1" in readme
    assert "-e REVIEW_MODEL=auto" in readme
    assert "with REVIEW_LOCAL_BASE_URL # (e.g. a sidecar" in env_example
    # The hatch must not be presented as the Docker local-model path.
    assert "REVIEW_BASE_URL=http://host.docker.internal:8080/v1" not in readme
    assert "host/sidecar model with REVIEW_BASE_URL" not in env_example

    # The documented knob actually works: LOCAL_API_KEY +
    # REVIEW_LOCAL_BASE_URL=host.docker.internal resolves to the
    # local route carrying the local key (not a cloud fallback key).
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_API_KEY", "your-local-key")
    monkeypatch.setenv("REVIEW_MODEL", "auto")
    monkeypatch.setenv("REVIEW_LOCAL_BASE_URL", "http://host.docker.internal:8080/v1")
    s = Settings.from_env()
    assert s.routes[0].provider == "local"
    assert s.base_url == "http://host.docker.internal:8080/v1"
    assert s.api_key == "your-local-key"


def test_from_env_strips_whitespace_only_and_padded_review_base_url(
    tmp_path, monkeypatch
):
    """Regression #878: REVIEW_BASE_URL whitespace-only became a
    literal "   " explicit route and a padded one kept its trailing
    space, because from_env read it with `or None` only. Both now
    strip at the read site: whitespace-only -> no explicit route
    (default chain), padded -> trimmed URL, and the padded keyed
    route still matches the explicit base URL."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")

    monkeypatch.setenv("REVIEW_BASE_URL", "   ")
    s = Settings.from_env()
    assert s.routes[0].provider == "openrouter"
    assert s.base_url == "https://openrouter.ai/api/v1"

    monkeypatch.setenv("REVIEW_BASE_URL", " https://openrouter.ai/api/v1 ")
    s = Settings.from_env()
    assert s.base_url == "https://openrouter.ai/api/v1"
    assert len(s.routes) == 1
    assert s.routes[0].provider == "explicit"
    assert s.routes[0].base_url == "https://openrouter.ai/api/v1"


def test_from_env_strips_padded_review_model_pin(tmp_path, monkeypatch):
    """Regression #878: a padded cloud REVIEW_MODEL pin was refused
    by exact-match lookup (`model in _models_of(s)` on the
    unstripped value) while the hatch path stripped and accepted
    the same padded model. Both read sites now strip, so a padded
    valid pin promotes its route exactly like the clean pin, and a
    whitespace-only REVIEW_MODEL falls back to the default chain
    instead of a literal " " route."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    monkeypatch.setenv("CROWLLM_API_KEY", "crow")

    clean = Settings.from_env(model="muse-ember-1-1:free")
    monkeypatch.setenv("REVIEW_MODEL", "  muse-ember-1-1:free  ")
    padded = Settings.from_env()
    assert [(r.provider, r.model) for r in padded.routes] == [
        (r.provider, r.model) for r in clean.routes
    ]
    assert padded.model == "muse-ember-1-1:free"

    monkeypatch.setenv("REVIEW_MODEL", "  ")
    s = Settings.from_env()
    assert s.routes[0].provider == "openrouter"
    assert s.model == "meta/muse-ember-1.1:free"


def test_settings_rejects_nonsensical_finite_bounds(tmp_path, monkeypatch):
    """Regression #1241: Settings accepted finite-but-nonsensical
    values — negative/zero timeouts, negative rates, confidence
    outside [0,1] — starting workers that instantly time out or
    drop every finding. Bounds: timeout_s > 0, rates/waits >= 0,
    min_confidence in [0,1]; category_thresholds values finite
    numbers in [0,1] (else passes_gate raises at review time)."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    route = Settings.from_env().routes[0]
    base = dict(
        base_url=route.base_url,
        api_key=route.api_key,
        model=route.model,
        min_confidence=0.7,
        allow_nits=False,
        routes=(route,),
    )
    for kwargs in (
        dict(timeout_s=-3600.0),
        dict(timeout_s=0.0),
        dict(batch_wait_s=-1.0),
        dict(max_blended_rate=-1.0),
        dict(min_confidence=2.0),
        dict(min_confidence=-1.0),
        dict(category_thresholds={"style": "high"}),
        dict(category_thresholds={"style": float("nan")}),
        dict(category_thresholds={"style": 1.5}),
        dict(category_thresholds={"style": True}),
        # Regression #1348: float(10**400) raises OverflowError, not
        # ValueError — the named refusal must still win.
        dict(category_thresholds={"style": 10**400}),
        dict(category_thresholds=["style"]),
    ):
        with pytest.raises(ValueError):
            Settings(**{**base, **kwargs})
    # Boundary-valid values accepted.
    ok = Settings(
        **{**base, "min_confidence": 0.0},
        timeout_s=0.001,
        batch_wait_s=0.0,
        max_blended_rate=0.0,
        category_thresholds={"style": 0.5, "correctness": 1},
    )
    assert ok.min_confidence == 0.0


# ── keyless Kilo route (#kilo-fallback) ───────────────────────────────


def test_kilo_route_is_keyless_and_after_crowllm(tmp_path, monkeypatch):
    """Kilo rides the chain with no key configured: after CrowLLM,
    before local, carrying an empty api_key."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CROWLLM_API_KEY", "crow")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    s = Settings.from_env()
    providers = [r.provider for r in s.routes]
    assert providers == ["openrouter", "crowllm", "kilo", "local"]
    kilo = s.routes[providers.index("kilo")]
    assert kilo.base_url == "https://ai-gateway.kilo.ai/api/v1"
    assert kilo.model == "muse-ember-1.1:free"
    assert kilo.api_key == ""


def test_kilo_only_chain_resolves_keyless(tmp_path, monkeypatch):
    """No provider keys at all: the keyless Kilo route is the whole chain."""
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    s = Settings.from_env()
    assert [(r.provider, r.model) for r in s.routes] == [
        ("kilo", "muse-ember-1.1:free")
    ]
    assert s.base_url == "https://ai-gateway.kilo.ai/api/v1"
    assert s.api_key == ""


def test_kilo_model_pin_selects_kilo_without_a_key(tmp_path, monkeypatch):
    """REVIEW_MODEL naming the Kilo-served model promotes Kilo primary
    without demanding any key env var."""
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    s = Settings.from_env(model="muse-ember-1.1:free")
    assert s.routes[0].provider == "kilo"
    assert s.api_key == ""


# ── operator base-URL validation (#1334) ─────────────────────────────


@pytest.mark.parametrize(
    "bad_url",
    [
        "notaurl",
        "ftp://x/v1",
        "http://",
        "https://",
        "//example.com/v1",
        "example.com/v1",
        "http://exa mple.com/v1",
        "ws://example.com/v1",
    ],
)
def test_review_base_url_garbage_is_refused_at_startup(tmp_path, monkeypatch, bad_url):
    """#1334: a scheme-less/wrong-scheme/hostless REVIEW_BASE_URL must
    refuse at Settings construction naming the variable, instead of
    building a live explicit route that fails per-RPC downstream."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", bad_url)
    monkeypatch.setenv("REVIEW_API_KEY", "k")
    with pytest.raises(ValueError, match=r"REVIEW_BASE_URL must be an http\(s\) URL"):
        Settings.from_env()


@pytest.mark.parametrize(
    "bad_url",
    ["not-a-url", "ftp://x/v1", "http://", "example.com:8080/v1"],
)
def test_review_local_base_url_garbage_is_refused_at_startup(
    tmp_path, monkeypatch, bad_url
):
    """#1334: the same for REVIEW_LOCAL_BASE_URL — the Docker/host-model
    knob previously accepted any non-empty string verbatim into the
    local route (empty/whitespace still takes the default)."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    monkeypatch.setenv("REVIEW_LOCAL_BASE_URL", bad_url)
    with pytest.raises(
        ValueError, match=r"REVIEW_LOCAL_BASE_URL must be an http\(s\) URL"
    ):
        Settings.from_env()


def test_operator_base_url_valid_forms_still_resolve(tmp_path, monkeypatch):
    """Guard: well-formed http(s) operator URLs (host.docker.internal,
    localhost with port, IPv6 loopback) keep resolving; whitespace-only
    REVIEW_LOCAL_BASE_URL still falls back to the default."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", "http://host.docker.internal:8080/v1")
    monkeypatch.setenv("REVIEW_API_KEY", "k")
    s = Settings.from_env(model="m")
    assert s.base_url == "http://host.docker.internal:8080/v1"

    monkeypatch.delenv("REVIEW_BASE_URL", raising=False)
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    monkeypatch.setenv("REVIEW_LOCAL_BASE_URL", "  ")
    monkeypatch.setenv("REVIEW_MODEL", "auto")
    s = Settings.from_env()
    assert s.routes[0].provider == "local"
    assert s.base_url == config.DEFAULT_LOCAL_BASE_URL


def test_category_thresholds_normalize_keys_before_the_gate(tmp_path, monkeypatch):
    from dataclasses import replace

    from engine.gate import passes_gate
    from engine.schema import Comment

    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(
        "REVIEW_CATEGORY_THRESHOLDS", '{" Correctness ": 0.9, "correctness": 0.6}'
    )
    settings = Settings.from_env()
    assert settings.category_thresholds == {"correctness": 0.9}
    comment = Comment(path="a.py", line=1, severity="major", category="correctness",
                      title="t", body="b", confidence=0.7)
    assert not passes_gate(comment, 0.3, False, settings.category_thresholds)
    direct = replace(settings, category_thresholds={" SECURITY ": 0.95})
    assert direct.category_thresholds == {"security": 0.95}
    
    
def test_timeout_rejects_values_too_large_for_the_sdk(tmp_path, monkeypatch):
    """Reject an unsendable request before a budget reservation is made."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_TIMEOUT_S", "1e20")
    with pytest.raises(ValueError, match="timeout_s"):
        Settings.from_env()
    monkeypatch.setenv("REVIEW_TIMEOUT_S", "86400")
    assert Settings.from_env().timeout_s == 86400
    monkeypatch.setenv("REVIEW_TIMEOUT_S", "86401")
    with pytest.raises(ValueError, match="timeout_s"):
        Settings.from_env()


def test_configure_logging_falls_back_to_stderr_on_broken_log_path(tmp_path):
    """#1746: mkdir/RotatingFileHandler OSError (parent is a file,
    target is a directory, logs/ is a regular file) used to kill
    worker/server intake at boot with a raw traceback. configure_
    logging now falls back to stderr-only and does not raise."""
    import logging

    from engine.config import configure_logging

    root = logging.getLogger()
    old_level, old_handlers = root.level, root.handlers[:]
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    try:
        blocker = tmp_path / "afile"
        blocker.write_text("x")
        configure_logging(log_to=blocker / "sub" / "worker.log")
        configure_logging(log_to=tmp_path)  # existing directory as file
        logs_file = tmp_path / "data"
        logs_file.mkdir()
        (logs_file / "logs").write_text("x")
        configure_logging(log_to=logs_file / "logs" / "worker.log")
        # stderr fallback installed INFO (the no-log_to behavior).
        assert logging.getLogger("delivery.worker").isEnabledFor(logging.INFO)
        assert root.handlers  # a handler exists to report through
    finally:
        for handler in root.handlers:
            try:
                handler.close()
            except Exception:
                pass
        root.handlers[:] = old_handlers
        root.setLevel(old_level)
