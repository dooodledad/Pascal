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
    (tmp_path / ".env").write_text(
        "=orphan\nFUZZ_A=one\n   =two\nFUZZ_B=three\n"
    )
    load_dotenv()
    assert os.environ["FUZZ_A"] == "one"
    assert os.environ["FUZZ_B"] == "three"
    assert "" not in os.environ


def test_load_dotenv_directory_path_is_noop(tmp_path, monkeypatch):
    """Regression #451: a directory passed by mistake no-ops like a
    missing file instead of raising IsADirectoryError on read."""
    monkeypatch.chdir(tmp_path)
    load_dotenv(tmp_path)  # must not raise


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
    monkeypatch.setenv("REVIEW_EXPERT_CATEGORIES", "security,performance,bogus,security")
    assert Settings.from_env().expert_categories == ("security", "performance")

    monkeypatch.setenv("REVIEW_EXPERT_CATEGORIES", "bogus-only")
    assert Settings.from_env().expert_categories == (
        "correctness", "security", "performance",
    )

    route = Settings.from_env().routes[0]
    base = dict(base_url=route.base_url, api_key=route.api_key, model=route.model,
                min_confidence=0.7, allow_nits=False, routes=(route,))
    with pytest.raises(ValueError):
        Settings(**base, expert_categories=("correctness",))
    deduped = Settings(**base, expert_categories=["security", "security", "performance"])
    assert deduped.expert_categories == ("security", "performance")


def test_settings_reject_unknown_pass_mode_and_prompt_version(tmp_path, monkeypatch):
    """Regression #73: typos must fail fast, not silently downgrade."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    route = Settings.from_env().routes[0]
    base = dict(base_url=route.base_url, api_key=route.api_key, model=route.model,
                min_confidence=0.7, allow_nits=False, routes=(route,))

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

    # The env boundary goes through the same validation.
    monkeypatch.setenv("REVIEW_PASS_MODE", "bogus-mode")
    with pytest.raises(ValueError, match="unknown pass_mode"):
        Settings.from_env()


@pytest.mark.parametrize(
    "var",
    ["REVIEW_MIN_CONFIDENCE", "REVIEW_TIMEOUT_S",
     "REVIEW_MAX_BLENDED_RATE", "REVIEW_BATCH_WAIT_S"],
)
def test_numeric_env_vars_name_the_variable_on_parse_error(
    tmp_path, monkeypatch, var
):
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
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    s = Settings.from_env()
    assert [(r.provider, r.model) for r in s.routes] == [
        # the OpenRouter route group — one chain position, mirror = first candidate
        ("openrouter", "meta/muse-ember-1.1:free"),
        # the NVIDIA route — single model
        ("nvidia", "z-ai/glm-5.3-flash"),
    ]
    assert s.routes[0].models == (
        "meta/muse-ember-1.1:free",
        "baidu/ernie-5.5-flash-preview:free",
    )
    # the unkeyed nous/experiential routes are skipped, not invented
    assert all(r.provider not in ("nous", "experiential") for r in s.routes)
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
    assert len(s.routes[0].models) == 2
    # Two keyed routes in the config: OpenRouter group + NVIDIA
    assert len(s.routes) == 2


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


def test_explicit_hatch_without_model_defaults_to_endpoint_routestable_model(tmp_path, monkeypatch):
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


def test_explicit_hatch_without_model_defaults_to_first_routestable_model_offtable(tmp_path, monkeypatch):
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
    monkeypatch.setattr(config, "ROUTES", [
        RouteSpec("openrouter", _OR,
                  ["openai/gpt-6.2-astra-pro", "openai/gpt-6.2-astra", "anthropic/claude-fable-5.2"],
                  "OPENROUTER_API_KEY", ("StreamLake", "Sail Research")),
    ])
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    s = Settings.from_env()
    assert len(s.routes) == 1
    # stripped, de-duplicated, order kept
    assert s.routes[0].models == ("openai/gpt-6.2-astra-pro", "openai/gpt-6.2-astra", "anthropic/claude-fable-5.2")
    assert s.routes[0].allowed_providers == ("StreamLake", "Sail Research")
    assert (s.model, s.base_url, s.api_key) == ("openai/gpt-6.2-astra-pro", _OR, "or")


def test_non_openrouter_list_expands_to_ordered_fallbacks(tmp_path, monkeypatch):
    """No pricing catalog to rank by → the list resolves to one single-model
    route per entry, in order."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ROUTES", [
        RouteSpec("nvidia", _NV,
                  ["moonshotai/kimi-k3", "z-ai/glm-5.3"], "NVIDIA_API_KEY"),
    ])
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    s = Settings.from_env()
    assert [r.model for r in s.routes] == ["moonshotai/kimi-k3", "z-ai/glm-5.3"]


def test_review_model_inside_group_selects_whole_route(tmp_path, monkeypatch):
    """REVIEW_MODEL promotes the route containing it to primary; the group
    stays whole (its members are the candidates it was defined to optimize
    over) and is not duplicated behind itself."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ROUTES", [
        RouteSpec("openrouter", _OR, ["m/one", "m/two"], "OPENROUTER_API_KEY"),
        RouteSpec("nvidia", _NV, "m/three", "NVIDIA_API_KEY"),
    ])
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    s = Settings.from_env(model="m/two")
    assert [r.models for r in s.routes] == [("m/one", "m/two"), ("m/three",)]


def test_review_model_outside_group_members_is_refused(tmp_path, monkeypatch):
    """The refusal set is the flattened model list — group members count."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ROUTES", [
        RouteSpec("openrouter", _OR, ["m/one", "m/two"], "OPENROUTER_API_KEY"),
    ])
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    with pytest.raises(ValueError, match="m/one.*m/two"):
        Settings.from_env(model="m/other")


def test_review_model_in_unkeyed_group_refuses_keyless(tmp_path, monkeypatch):
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ROUTES", [
        RouteSpec("openrouter", _OR, ["m/one", "m/two"], "OPENROUTER_API_KEY"),
    ])
    with pytest.raises(ValueError, match="refusing to run keyless"):
        Settings.from_env(model="m/two")


def test_empty_model_list_is_refused(tmp_path, monkeypatch):
    """A route that names no models is a config error, not a skip."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ROUTES", [
        RouteSpec("openrouter", _OR, [], "OPENROUTER_API_KEY"),
    ])
    with pytest.raises(ValueError, match="lists no models"):
        Settings.from_env()


# ── max blended rate / batch wait ─────────────────────────────────────

def test_max_blended_rate_default_env_and_arg(tmp_path, monkeypatch):
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    assert Settings.from_env().max_blended_rate == 0.3       # $0.30/Mtok default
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


def test_batch_wait_s_default_env_and_arg(tmp_path, monkeypatch):
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    assert Settings.from_env().batch_wait_s == 1800.0
    monkeypatch.setenv("REVIEW_BATCH_WAIT_S", "60")
    assert Settings.from_env().batch_wait_s == 60.0
    assert Settings.from_env(batch_wait_s=5).batch_wait_s == 5.0  # arg wins


@pytest.mark.parametrize("field", ["min_confidence", "timeout_s", "max_blended_rate", "batch_wait_s"])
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
    for good in (0.5, 1.0, 0.0):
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
        spec.key_env: set(_models_of(spec)) for spec in ROUTES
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
    assert len(s.routes) == 1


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
