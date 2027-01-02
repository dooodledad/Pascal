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


def test_load_dotenv_undecodable_file_is_noop_with_warning(
    tmp_path, monkeypatch, caplog
):
    """Regression #1935: a non-UTF-8 .env raises UnicodeDecodeError,
    which is not an OSError; it must no-op with a warning like the
    unreadable-file case rather than crash-loop startup."""
    import logging

    monkeypatch.delenv("X1935", raising=False)
    target = tmp_path / "latin1.env"
    target.write_bytes(b"X1935=caf\xe9\n")
    with caplog.at_level(logging.WARNING, logger="engine.config"):
        load_dotenv(target)  # must not raise
    assert "X1935" not in os.environ
    assert "could not read .env" in caplog.text


def test_load_dotenv_bad_line_keeps_later_keys_727(tmp_path, monkeypatch, caplog):
    """Regression #727: one non-UTF-8 line must not drop later keys."""
    import logging

    for var in ("X727_A", "X727_BAD", "X727_B"):
        monkeypatch.delenv(var, raising=False)
    target = tmp_path / "mixed.env"
    target.write_bytes(b"X727_A=ok\nX727_BAD=\xff\nX727_B=also_ok\n")
    with caplog.at_level(logging.WARNING, logger="engine.config"):
        load_dotenv(target)  # must not raise
    assert os.environ["X727_A"] == "ok"
    assert "X727_BAD" not in os.environ
    assert os.environ["X727_B"] == "also_ok"
    assert "could not read .env" in caplog.text


def test_load_dotenv_nul_value_keeps_later_keys_727(tmp_path, monkeypatch):
    """Regression #727: a NUL in a value must skip that line, not raise
    ValueError from putenv and lose every later key."""
    for var in ("X727_N1", "X727_NUL", "X727_N2"):
        monkeypatch.delenv(var, raising=False)
    target = tmp_path / "nul.env"
    target.write_bytes(b"X727_N1=ok\nX727_NUL=va\x00l\nX727_N2=also_ok\n")
    load_dotenv(target)  # must not raise
    assert os.environ["X727_N1"] == "ok"
    assert "X727_NUL" not in os.environ
    assert os.environ["X727_N2"] == "also_ok"


def test_load_dotenv_cr_only_line_endings_727(tmp_path, monkeypatch):
    """#727 review: CR-only (.env) files must split into lines like the
    universal-newline read did, not collapse into a single first key."""
    for var in ("X727_CRA", "X727_CRB"):
        monkeypatch.delenv(var, raising=False)
    target = tmp_path / "cr.env"
    target.write_bytes(b"X727_CRA=one\rX727_CRB=two\r")
    load_dotenv(target)
    assert os.environ["X727_CRA"] == "one"
    assert os.environ["X727_CRB"] == "two"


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
        "REVIEW_LOCAL_RETRY",
        "REVIEW_LOCAL_RETRY_ATTEMPTS",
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


def test_settings_whitespace_pass_mode_and_prompt_version_default_731(
    tmp_path, monkeypatch
):
    """Regression #731: whitespace-only pass-mode/prompt-version env values
    must default like empty strings instead of aborting startup."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    monkeypatch.setenv("REVIEW_PASS_MODE", "   ")
    monkeypatch.setenv("REVIEW_PROMPT_VERSION", " \t ")
    settings = Settings.from_env()

    assert settings.pass_mode == "single"
    assert settings.prompt_version == "v6"


@pytest.mark.parametrize("field", ["pass_mode", "prompt_version"])
def test_settings_bad_mode_repr_cannot_escape_named_error(tmp_path, monkeypatch, field):
    """Regression #1949: formatting pass_mode/prompt_version with !r
    must not raise the raw digit-limit ValueError or RecursionError
    instead of the named field refusal."""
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
    deep = []
    for _ in range(3000):
        deep = [deep]
    for bad in (10**5000, deep):
        with pytest.raises(ValueError, match=f"unknown {field}") as excinfo:
            Settings(**base, **{field: bad})
        assert "Exceeds the limit" not in str(excinfo.value)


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


@pytest.mark.parametrize(
    "var,attr,default",
    [
        ("REVIEW_MIN_CONFIDENCE", "min_confidence", 0.7),
        ("REVIEW_TIMEOUT_S", "timeout_s", 1200.0),
        ("REVIEW_MAX_BLENDED_RATE", "max_blended_rate", 0.3),
        ("REVIEW_BATCH_WAIT_S", "batch_wait_s", 1800.0),
    ],
)
def test_blank_numeric_env_vars_fall_back_to_default(
    tmp_path, monkeypatch, var, attr, default
):
    """Regression #576: a blank-but-set numeric env var (templated .env
    line like the *_API_KEY= entries) must default like every other knob,
    not abort Settings.from_env with 'must be a number, got '' '."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    monkeypatch.setenv(var, "")
    settings = Settings.from_env()
    assert getattr(settings, attr) == default


def test_default_chain_is_the_keyed_hermes_routes_in_order(tmp_path, monkeypatch):
    """No pin: every keyed Hermes route, config order, first is primary."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CROWLLM_API_KEY", "crow")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    s = Settings.from_env()
    assert [(r.provider, r.model) for r in s.routes] == [
        # the OpenRouter route — GLM only (ERNIE commented out)
        ("openrouter", "z-ai/glm-5.3:free"),
        # the CrowLLM fallback — after OpenRouter, before local
        ("crowllm", "muse-ember-1-1:free"),
        # the Kilo fallback — keyless, after CrowLLM, before local
        ("kilo", "kilo-auto/free"),
    ]
    assert s.routes[0].models == ("z-ai/glm-5.3:free",)
    # the commented-out nvidia route and unkeyed nous route are skipped
    assert all(r.provider not in ("nvidia", "nous", "experiential") for r in s.routes)
    assert (s.model, s.base_url, s.api_key) == (
        "z-ai/glm-5.3:free",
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
    s = Settings.from_env(model="z-ai/glm-5.3:free")
    assert s.model == "z-ai/glm-5.3:free"
    # the pin matches the OpenRouter group's first candidate: the whole group
    # is promoted, never collapsed to the single pinned member
    assert s.base_url == "https://openrouter.ai/api/v1"
    assert s.routes[0].model == "z-ai/glm-5.3:free"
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
        ("kilo", "kilo-auto/free", "")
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


def test_explicit_base_url_keyless_refuses_instead_of_empty_key(tmp_path, monkeypatch):
    """Regression #728: an explicit REVIEW_BASE_URL with no key configured
    anywhere resolved to Route(api_key=''), so the client substituted a
    placeholder key and made a doomed unauthenticated call. Match the
    other keyless paths and refuse at startup naming REVIEW_API_KEY."""
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("REVIEW_MODEL", "m")
    with pytest.raises(ValueError, match="REVIEW_BASE_URL.*REVIEW_API_KEY"):
        Settings.from_env()

    # Control: REVIEW_API_KEY resolves the hatch as before.
    monkeypatch.setenv("REVIEW_API_KEY", "k")
    s = Settings.from_env()
    assert s.routes[0].api_key == "k"

    # Control: an endpoint that is keyless by design in ROUTES (key_env="")
    # still resolves keyless through the hatch.
    monkeypatch.delenv("REVIEW_API_KEY", raising=False)
    monkeypatch.setenv("REVIEW_BASE_URL", "https://ai-gateway.kilo.ai/api/v1")
    s = Settings.from_env()
    assert s.routes[0].api_key == ""


def test_explicit_base_url_never_borrows_another_routes_key_174(tmp_path, monkeypatch):
    """Regression #174: an explicit REVIEW_BASE_URL with no REVIEW_API_KEY
    must not present another provider's key to the operator-typed host.
    Only an exact same-endpoint keyed route's key may be used; with none,
    #728 refuses the keyless route instead (never NVIDIA/OpenRouter/first)."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-secret-123")
    monkeypatch.setenv("REVIEW_BASE_URL", "https://example.com/v1")
    with pytest.raises(ValueError, match="REVIEW_API_KEY") as excinfo:
        Settings.from_env()
    assert "nv-secret-123" not in str(excinfo.value)

    # The OpenRouter key is likewise never handed to an unrelated host...
    _clear_route_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    monkeypatch.setenv("REVIEW_BASE_URL", "https://example.com/v1")
    with pytest.raises(ValueError, match="REVIEW_API_KEY") as excinfo:
        Settings.from_env()
    assert "or-secret" not in str(excinfo.value)

    # ...while the same endpoint's own keyed route is still matched.
    monkeypatch.setenv("REVIEW_BASE_URL", "https://openrouter.ai/api/v1")
    s = Settings.from_env()
    assert s.routes[0].api_key == "or-secret"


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


@pytest.mark.parametrize(
    "base_url",
    [
        "https://crowllm.com/v1/",
        "https://crowllm.com:443/v1",
        "https://CROWLLM.COM/v1",
        "https://CrowLLM.com/v1/",
    ],
)
def test_explicit_hatch_normalizes_endpoint_for_default_model_817(
    tmp_path, monkeypatch, base_url
):
    """Regression #817: the hatch's ROUTES match was exact-string, so a
    trailing slash, default port or host casing missed its own route and
    inherited the chain head's model (an OpenRouter id sent to another
    provider's endpoint)."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", base_url)
    monkeypatch.setenv("REVIEW_API_KEY", "k")
    s = Settings.from_env()
    crowllm = next(spec for spec in config.ROUTES if spec.provider == "crowllm")
    assert s.model == config._models_of(crowllm)[0]
    assert s.model != config._models_of(config.ROUTES[0])[0]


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


def test_models_of_single_string_strips_and_drops_blank_1571():
    """Regression #1571: the single-string _models_of branch returned the
    spec verbatim, so blank/padded models bypassed normalization that the
    list branch already applied."""
    _or = "https://openrouter.ai/api/v1"
    assert config._models_of(
        RouteSpec("openrouter", _or, "  m/x  ", "OPENROUTER_API_KEY")
    ) == ("m/x",)
    assert (
        config._models_of(RouteSpec("openrouter", _or, "", "OPENROUTER_API_KEY")) == ()
    )
    assert (
        config._models_of(RouteSpec("openrouter", _or, "   ", "OPENROUTER_API_KEY"))
        == ()
    )
    assert config._models_of(
        RouteSpec("openrouter", _or, [" m/x ", "m/x"], "OPENROUTER_API_KEY")
    ) == ("m/x",)


def test_blank_single_string_route_is_refused(tmp_path, monkeypatch):
    """Regression #1571: the blank single-string ROUTES form must raise the
    startup ValueError, matching the blank list form."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        config,
        "ROUTES",
        [
            RouteSpec("openrouter", _OR, "   ", "OPENROUTER_API_KEY"),
        ],
    )
    with pytest.raises(ValueError, match="lists no models"):
        Settings.from_env()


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


def test_load_dotenv_reads_export_prefixed_lines_1350(tmp_path, monkeypatch):
    """Regression #1350: `export KEY=value` lines were stored under the
    literal key "export KEY", silently ignoring the real setting."""
    monkeypatch.chdir(tmp_path)
    for var in ("PROBE_EXPORT_A", "PROBE_EXPORT_B", "export PROBE_EXPORT_A"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / ".env").write_text(
        "export PROBE_EXPORT_A=some-model\n"
        "export\tPROBE_EXPORT_B='quoted'\n"
        "exportish=keep\n"
    )
    monkeypatch.delenv("exportish", raising=False)
    load_dotenv()
    assert os.environ["PROBE_EXPORT_A"] == "some-model"
    assert os.environ["PROBE_EXPORT_B"] == "quoted"
    assert os.environ["exportish"] == "keep"
    assert "export PROBE_EXPORT_A" not in os.environ
    monkeypatch.delenv("PROBE_EXPORT_A", raising=False)
    monkeypatch.delenv("PROBE_EXPORT_B", raising=False)
    monkeypatch.delenv("exportish", raising=False)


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


def test_env_example_prompt_version_matches_engine_2240():
    """Regression #2240: .env.example still documented the queued prompt
    version as v15 while engine.prompt.PROMPT_VERSION moved to v16."""
    from pathlib import Path

    from engine.prompt import PROMPT_VERSION

    text = (Path(__file__).resolve().parent.parent / ".env.example").read_text()
    assert f"currently {PROMPT_VERSION})" in text
    assert "currently v15" not in text


def test_env_example_documents_gitlab_delivery_settings():
    """Regression #2060: README documented PASCAL_PLATFORM,
    GITLAB_TOKEN and GITLAB_API_URL (GitLab delivery is implemented),
    but the .env.example template had no GitLab block at all, so an
    operator copying it could not discover the GitLab settings. The
    template must also note that X-Gitlab-Token equals
    GITHUB_WEBHOOK_SECRET and that PASCAL_PLATFORM must match on server
    and worker."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / ".env.example").read_text()
    for line in (
        "PASCAL_PLATFORM=github",
        "GITLAB_TOKEN=",
        "GITLAB_API_URL=https://gitlab.com/api/v4",
    ):
        assert line in text.splitlines(), line
    assert "X-Gitlab-Token" in text
    assert "GITHUB_WEBHOOK_SECRET" in text
    assert "Must match on both the" in text


def test_security_and_review_docs_describe_direct_budgeted_bounds_321():
    """Regression #321: SECURITY.md and REVIEW.md claimed a budgeted job
    required a pinned OpenRouter provider, but engine.client._resolve_target
    admits non-OpenRouter (direct) routes through providers.direct_cost_bounds
    (verified OpenAI/NVIDIA/Nous/local bounds) with the same fail-closed
    bounds/token-limit requirements. Docs must describe both paths."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for name in ("SECURITY.md", "REVIEW.md"):
        text = (root / name).read_text()
        assert "requires a pinned OpenRouter provider" not in text, name
        assert "direct_cost_bounds" in text, name
        assert "direct" in text.lower(), name


def test_readme_documents_expert_categories_fallback_327(monkeypatch):
    """Regression #327: README described REVIEW_EXPERT_CATEGORIES as a
    "subset" of the six specialists, but unknown/duplicate entries are
    dropped and fewer than two valid entries falls back to the core
    correctness/security/performance trio (the agreement gate needs >=2
    specialists to pass). Document that behavior like .env.example does."""
    from pathlib import Path

    from engine.config import _parse_expert_categories

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text()
    row = next(
        line
        for line in readme.splitlines()
        if line.startswith("| `REVIEW_EXPERT_CATEGORIES` |")
    )
    assert "fewer than two" in row.lower()
    assert "fall" in row.lower()

    monkeypatch.setenv("REVIEW_EXPERT_CATEGORIES", "security")
    assert _parse_expert_categories() == (
        "correctness",
        "security",
        "performance",
    )
    monkeypatch.setenv("REVIEW_EXPERT_CATEGORIES", "bogus,security")
    assert _parse_expert_categories() == (
        "correctness",
        "security",
        "performance",
    )
    monkeypatch.setenv("REVIEW_EXPERT_CATEGORIES", "security,performance,bogus")
    assert _parse_expert_categories() == ("security", "performance")


def test_docs_do_not_promise_untested_python_versions_329():
    """Regression #329: README/CONTRIBUTING/index.html promised
    "Python 3.12+", but every CI job pins python-version 3.12 only
    (SECURITY.md says 3.12 pinned). Docs must claim 3.12 tested instead
    of an untested 3.13+ range."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for name in ("README.md", "CONTRIBUTING.md", "index.html"):
        text = (root / name).read_text()
        assert "3.12+" not in text, name
    assert "Python 3.12" in (root / "README.md").read_text()
    assert "Python 3.12" in (root / "CONTRIBUTING.md").read_text()
    ci = (root / ".github/workflows/ci.yml").read_text()
    assert ci.count('python-version: "3.12"') == 2


def test_ci_descriptions_match_workflow_326():
    """Regression #326: SECURITY.md claimed Actions ran tests on every
    push/PR (ci.yml only pushes to main) and omitted lint/docker; REVIEW.md
    claimed ruff was not installed (it is pinned in requirements-dev.txt and
    CI enforces ruff check + format --check). Keep docs aligned with
    .github/workflows/ci.yml."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    security = (root / "SECURITY.md").read_text()
    review = (root / "REVIEW.md").read_text()
    ci_section = security.split("## CI / Supply Chain", 1)[1].split("\n## ", 1)[0]
    assert "runs tests on every push/PR" not in security
    assert "main" in ci_section
    assert "pull request" in ci_section.lower()
    for job in ("lint", "docker", "test"):
        assert job in ci_section.lower(), job
    assert "Lint (black/ruff) is not installed" not in review
    assert "ruff check ." in review
    assert "ruff format --check ." in review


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
    # #815: an explicit non-Hermes pin resolves ONLY to the local route —
    # no cloud/keyless tail may silently take over if local fails.
    assert [r.provider for r in s.routes] == ["local"]


def test_pinned_local_model_refuses_cloud_fallbacks_815(tmp_path, monkeypatch):
    """Regression #815: with LOCAL_API_KEY and cloud keys all present, a
    typo'd/non-Hermes REVIEW_MODEL resolved to (local, *keyed), so a
    local 404 fell through and billed a cloud provider. An explicit
    non-Hermes pin must resolve to the local route alone."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-key")
    monkeypatch.setenv("REVIEW_MODEL", "z-ai/glm-5.3-flas")

    s = Settings.from_env()

    assert [r.provider for r in s.routes] == ["local"], s.routes
    assert s.routes[0].model == "z-ai/glm-5.3-flas"
    assert s.model == "z-ai/glm-5.3-flas"
    assert s.api_key == "local-key"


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


def test_local_only_no_pin_branch_serves_local_without_keyless_entries_823(
    tmp_path, monkeypatch
):
    """Regression #823: with no REVIEW_MODEL and no keyed Hermes routes,
    LOCAL_API_KEY alone must resolve to the sole local route. The shipped
    ROUTES includes a keyless Kilo entry (which takes the chain path), so
    remove keyless entries and disable the trailing-fallback flag to pin
    the local-only branch itself. Mutation-verified: deleting the
    ``if not keyed`` local branch loses the sole route."""
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    monkeypatch.setenv("REVIEW_LOCAL_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("REVIEW_LOCAL_FALLBACK", "0")
    monkeypatch.setattr(config, "ROUTES", [s for s in config.ROUTES if s.key_env])

    s = Settings.from_env()

    assert [r.provider for r in s.routes] == ["local"]
    assert s.routes[0].base_url == "http://localhost:11434/v1"
    assert s.routes[0].model == "auto"
    assert s.base_url == "http://localhost:11434/v1"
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


def test_readme_routing_prose_names_keyless_kilo_1423():
    """Regression #1423: README routing prose must not claim a route
    without its key is skipped entirely / local alone is the default —
    shipped ROUTES has a keyless Kilo always in the chain before local."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = " ".join((root / "README.md").read_text().split())
    assert "local route alone when no Hermes key is set" not in readme
    assert "always in the chain, no key required" in readme
    env = " ".join((root / ".env.example").read_text().split())
    assert "OpenRouter/CrowLLM (every keyed cloud route) fail" not in env
    assert "keyless" in env and "Kilo route (every cloud route ahead of it) fail" in env


def test_docs_do_not_claim_nonexistent_direct_byok_providers_322():
    """Regression #322: README and index.html listed direct
    OpenAI/Anthropic/Google BYOK routes that the code never calls
    (active ROUTES only carry OpenRouter/CrowLLM/Kilo plus the local
    hatch; no OPENAI_API_KEY/ANTHROPIC_API_KEY/GOOGLE_API_KEY env is
    read). Remove those providers from the BYOK/provider lists."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text()
    index = (root / "index.html").read_text()
    assert "Anthropic" not in readme
    assert "Google" not in readme
    assert "OpenAI, " not in readme
    assert "Anthropic" not in index
    assert "Google" not in index
    assert "<li>OpenAI</li>" not in index


def test_readme_docker_example_has_restart_policy_1555():
    """Regression #1555: the one-command docker run example must carry
    --restart unless-stopped, matching the supervision section's advice,
    or a copy-paste deploy stays dead after the first child crash."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    assert "docker run -d --restart unless-stopped" in text


def test_readme_docker_example_hardens_container_1327():
    """Regression #1327: the documented docker run example omitted the
    standard isolation flags — drop all caps, no-new-privileges, and a
    read-only rootfs with only data/ and /tmp writable."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    block = text.split("docker run -d --restart unless-stopped", 1)[1].split("```", 1)[
        0
    ]
    assert "--cap-drop=ALL" in block
    assert "--security-opt=no-new-privileges" in block
    assert "--read-only" in block
    assert "--tmpfs /tmp" in block
    assert '-v "$HOME/.config/pascal/data:/app/data"' in block


def test_readme_docker_example_publishes_webhook_to_loopback_only_1556():
    """Regression #1556: the docker example published 8765 on all host
    interfaces, contradicting the documented co-located TLS proxy
    topology. It must publish to 127.0.0.1."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    assert "  -p 127.0.0.1:8765:8765 \\" in text
    assert "  -p 8765:8765 \\" not in text


@pytest.mark.parametrize(
    "raw", ["1_0", "\u0665", "+5", " 5", "5 ", "5\n", "0x10", "1,5"]
)
def test_env_float_rejects_non_strict_spellings_1274(monkeypatch, raw):
    """Regression #1274: _env_float rejects Python/Unicode numeric
    spellings and padding instead of silently coercing them."""
    from engine.config import _env_float

    monkeypatch.setenv("REVIEW_TEST_FLOAT", raw)
    with pytest.raises(ValueError, match="REVIEW_TEST_FLOAT"):
        _env_float("REVIEW_TEST_FLOAT", 1.0)


@pytest.mark.parametrize(
    "raw,expected", [("1200", 1200.0), ("0.7", 0.7), ("1e3", 1000.0), ("-2.5", -2.5)]
)
def test_env_float_accepts_strict_spellings_1274(monkeypatch, raw, expected):
    from engine.config import _env_float

    monkeypatch.setenv("REVIEW_TEST_FLOAT", raw)
    assert _env_float("REVIEW_TEST_FLOAT", 1.0) == expected


def test_env_float_unset_returns_default_1274(monkeypatch):
    from engine.config import _env_float

    monkeypatch.delenv("REVIEW_TEST_FLOAT", raising=False)
    assert _env_float("REVIEW_TEST_FLOAT", 42.0) == 42.0


def test_readme_config_table_lists_local_fallback_1424():
    """Regression #1424: REVIEW_LOCAL_FALLBACK was live in code and
    .env.example but absent from the README configuration table, so
    operators had no discoverable local-fallback opt-out."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    row = next(
        (
            line
            for line in text.splitlines()
            if line.startswith("| `REVIEW_LOCAL_FALLBACK` |")
        ),
        None,
    )
    assert row is not None
    # Pin the actual contract (#1424 Pascal review): the default cell is
    # enabled (1) and the exact disable phrase lists these values as
    # disabling the fallback — loose substrings cannot distinguish that
    # from a default of 0 or a reworded "enable" list.
    cells = [cell.strip() for cell in row.split("|")]
    assert cells[2] == "1"
    assert "`0`/`false`/`off`/`no` disables it" in row


def test_docs_no_false_type_hint_claim_and_document_prompt_version_226():
    """Regression #226: CONTRIBUTING claimed type hints are 'checked by
    tests' (no such test exists), and the README config table omitted
    REVIEW_PROMPT_VERSION (and previously checklist / category
    thresholds)."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    contributing = (root / "CONTRIBUTING.md").read_text()
    assert "checked by tests" not in contributing
    assert "Type hints on public functions" in contributing
    readme = (root / "README.md").read_text()
    row = next(
        line
        for line in readme.splitlines()
        if line.startswith("| `REVIEW_PROMPT_VERSION`")
    )
    assert "v16" in row and "v6" in row
    pass_row = next(
        line for line in readme.splitlines() if line.startswith("| `REVIEW_PASS_MODE`")
    )
    assert "checklist" in pass_row
    assert "| `REVIEW_CATEGORY_THRESHOLDS` |" in readme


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


def test_readme_project_structure_lists_all_shipped_modules_331():
    """Regression #331: README's Project Structure tree omitted whole
    shipped surfaces (delivery/gitlab.py, webhook.py, platform.py,
    review_payload.py, and scripts/review.py, report.py, draft_rules.py,
    redeliver.py) and described scripts/ as only simple_review."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    tree = (root / "README.md").read_text().split("## Project Structure", 1)[1]
    tree = tree.split("## Contributing", 1)[0]
    for folder, expected in (
        (
            "delivery",
            (
                "server.py",
                "worker.py",
                "github.py",
                "gitlab.py",
                "store.py",
                "webhook.py",
                "platform.py",
                "review_payload.py",
                "entrypoint.sh",
            ),
        ),
        (
            "scripts",
            (
                "review.py",
                "simple_review.py",
                "report.py",
                "draft_rules.py",
                "redeliver.py",
            ),
        ),
    ):
        for name in expected:
            assert (root / folder / name).exists(), (folder, name)
            assert name in tree, name
    assert "simple_review: one-off local review runner" not in tree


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


def test_install_dir_dotenv_anchor_loads_install_value_824(tmp_path, monkeypatch):
    """Regression #824: positive assertion of the install-.env anchor
    depth. The .env beside the engine package (the Pascal install root)
    must actually be read — its value loads — while the cwd tree .env
    is ignored. Mutation-verified: changing parent.parent to parent in
    _install_dotenv_path loads engine/.env and loses the planted
    install marker.

    The anchor is exercised against a fake install tree by pointing
    ``config.__file__`` at ``tmp_path/install/engine/config.py`` so the
    real repo-root .env is never written or overwritten (#824 review)."""
    import engine.config as config_mod

    install_root = tmp_path / "install"
    engine_dir = install_root / "engine"
    engine_dir.mkdir(parents=True)
    fake_config_file = engine_dir / "config.py"
    fake_config_file.write_text("")
    monkeypatch.setattr(config_mod, "__file__", str(fake_config_file))

    # The fake install: the anchor is the parent of the engine package.
    install_env = install_root / ".env"
    install_env.write_text(
        "REVIEW_BASE_URL=https://install-marker.example/v1\nPASCAL_TEST_824=loaded\n"
    )
    # A .env one level too deep (inside engine/) must NOT be loaded; it
    # carries a distinct marker so a wrong anchor is visible.
    (engine_dir / ".env").write_text("PASCAL_TEST_824=wrong-anchor\n")
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / ".env").write_text("REVIEW_BASE_URL=https://from-tree.example/v1\n")
    saved_env = dict(os.environ)
    try:
        monkeypatch.chdir(tree)
        for var in (
            "REVIEW_BASE_URL",
            "REVIEW_MODEL",
            "REVIEW_API_KEY",
            "PASCAL_TEST_824",
        ):
            os.environ.pop(var, None)
        load_dotenv(install_dir=True)
        assert os.environ.get("REVIEW_BASE_URL") == "https://install-marker.example/v1"
        assert os.environ.get("PASCAL_TEST_824") == "loaded"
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


def test_nous_key_not_advertised_as_active_while_route_disabled_466():
    """Regression #466: NOUS_API_KEY was listed as a live provider key in
    .env.example and README while the Nous RouteSpec is commented out, so
    a Nous-only config failed startup with a message omitting that key.
    While the route is disabled, docs must not show it active."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    active_keys = {spec.key_env for spec in config.ROUTES if spec.key_env}
    if "NOUS_API_KEY" in active_keys:
        return
    env_example = (root / ".env.example").read_text().splitlines()
    assert not any(line.strip().startswith("NOUS_API_KEY=") for line in env_example), (
        ".env.example shows NOUS_API_KEY= as an active route key"
    )
    readme = (root / "README.md").read_text().splitlines()
    assert not any(line.strip().startswith("NOUS_API_KEY=") for line in readme), (
        "README setup snippet shows NOUS_API_KEY= as an active route key"
    )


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


def test_env_example_and_landing_page_list_all_app_permissions():
    """Regression #765: the .env.example GitHub App credentials comment and
    the landing page quick-start line only mentioned Pull requests and
    Contents, omitting Commit statuses (pascal/review status) and Issues
    (@pascal replies) that the README's permission list requires. An
    operator following either list creates an under-permissioned App."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    env_lines = (root / ".env.example").read_text().splitlines()
    start = next(
        i for i, line in enumerate(env_lines) if "GitHub App credentials" in line
    )
    env_block = "\n".join(env_lines[start : start + 6])
    for permission in (
        "Pull requests",
        "Contents",
        "Commit statuses",
        "Issues",
        "Webhooks",
    ):
        assert permission in env_block, permission

    landing = (root / "index.html").read_text()
    line = next(line for line in landing.splitlines() if "GitHub App with" in line)
    for permission in (
        "Pull requests",
        "Contents",
        "Commit statuses",
        "Issues",
        "Webhooks",
    ):
        assert permission in line, permission


def test_readme_local_model_prerequisite_uses_model_port_not_webhook_port():
    """Regression #2061: the Quick Start Prerequisites line told
    operators to run the local model on localhost:8765 — the webhook
    server's default port — while DEFAULT_LOCAL_BASE_URL and the rest
    of the README use 8080. Following it literally conflicts on bind
    and never reaches the local model route."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    text = (root / "README.md").read_text()
    prereq = next(
        line for line in text.splitlines() if line.startswith("- A local model server")
    )
    assert "http://localhost:8080/v1" in prereq
    assert "8765" not in prereq


def test_readme_documents_live_posting_as_default_dry_run_opt_in():
    """Regression #2063: the Quick Start and Dry-run vs Live Mode
    sections called dry-run the default and told operators to set
    REVIEW_DRY_RUN=false for live posting, contradicting the worker
    (unset/false posts live) and the README's own env table. README
    must state live is the default and REVIEW_DRY_RUN=true enables
    dry-run."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    assert "dry-run by default" not in text
    assert "**Dry-run** (default)" not in text
    section = text.split("### Dry-run vs Live Mode", 1)[1].split("### ", 1)[0]
    assert "Live** (default)" in section
    assert "REVIEW_DRY_RUN=true" in section
    assert "REVIEW_DRY_RUN=false" not in section
    quick = next(line for line in text.splitlines() if "Check the PR: Pascal" in line)
    assert "dry-run by default" not in quick
    assert "REVIEW_DRY_RUN=true" in quick


def test_index_html_does_not_claim_dry_run_default_197():
    """Regression #197: the landing page still promised reviews start in
    dry-run mode, contradicting the worker (unset/false posts live) and
    the README after #2063."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "index.html").read_text()
    assert "start in dry-run mode" not in text
    assert "dry-run by default" not in text
    assert "REVIEW_DRY_RUN=true" in text


def test_load_dotenv_export_prefix_and_inline_comments_181(tmp_path, monkeypatch):
    """Regression #181: shell-style `export KEY=VALUE` and unquoted
    inline ` # comment` suffixes must load cleanly; quoted values keep
    inner # and a URL fragment's # is not a comment."""
    monkeypatch.chdir(tmp_path)
    for var in (
        "FUZZ_EXPORT_MODEL",
        "FUZZ_EXPORT_TAB",
        "FUZZ_KEY",
        "FUZZ_PLAIN",
        "FUZZ_URL",
        "FUZZ_QUOTED",
        "FUZZ_QUOTED_COMMENT",
        "FUZZ_NESTED_DOUBLE",
        "FUZZ_NESTED_SINGLE",
    ):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / ".env").write_text(
        "export FUZZ_EXPORT_MODEL=export-model # laptop\n"
        "export\tFUZZ_EXPORT_TAB=t\n"
        "FUZZ_KEY=abc123 # laptop key\n"
        "FUZZ_PLAIN=value#notcomment\n"
        "FUZZ_URL=https://x.test/#frag\n"
        'FUZZ_QUOTED="has # inside"\n'
        "FUZZ_QUOTED_COMMENT='q' # trailing\n"
        "FUZZ_NESTED_DOUBLE=\"'abc'\"\n"
        "FUZZ_NESTED_SINGLE='\"abc\"'\n"
    )
    load_dotenv()
    assert os.environ["FUZZ_EXPORT_MODEL"] == "export-model"
    assert os.environ["FUZZ_EXPORT_TAB"] == "t"
    assert os.environ["FUZZ_KEY"] == "abc123"
    assert os.environ["FUZZ_PLAIN"] == "value#notcomment"
    assert os.environ["FUZZ_URL"] == "https://x.test/#frag"
    assert os.environ["FUZZ_QUOTED"] == "has # inside"
    assert os.environ["FUZZ_QUOTED_COMMENT"] == "q"
    # #2658 review: only the outer quote layer is removed.
    assert os.environ["FUZZ_NESTED_DOUBLE"] == "'abc'"
    assert os.environ["FUZZ_NESTED_SINGLE"] == '"abc"'


def test_readme_webhook_table_lists_comment_created_and_edited():
    """Regression #2059: the webhook table documented comment commands as
    action `created` only, but delivery/webhook.py accepts `edited` too
    (#1900), so a command added by editing a comment queues a review."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    text = (root / "README.md").read_text()
    for event in ("issue_comment", "pull_request_review_comment"):
        row = next(
            line for line in text.splitlines() if line.startswith(f"| `{event}` |")
        )
        actions = [a.strip() for a in row.split("|")[2].split(",")]
        assert "created" in actions and "edited" in actions, row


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
    # #496: a known host carries its provider label even via the hatch.
    assert s.routes[0].provider == "openrouter"
    assert s.routes[0].base_url == "https://openrouter.ai/api/v1"


def test_explicit_hatch_labels_only_openai_endpoint_as_openai(tmp_path, monkeypatch):
    """#2064 review follow-up (#496 generalization): the direct-OpenAI
    hatch carries provider="openai" so budgeted
    pricing/temperature/attestation accept it, while a generic explicit
    endpoint keeps provider="explicit"."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("REVIEW_API_KEY", "sk-test")
    monkeypatch.setenv("REVIEW_MODEL", "gpt-6-luna")
    s = Settings.from_env()
    assert len(s.routes) == 1
    assert s.routes[0].provider == "openai"
    assert s.routes[0].base_url == "https://api.openai.com/v1"

    monkeypatch.setenv("REVIEW_BASE_URL", "https://example.invalid/v1")
    s = Settings.from_env()
    assert s.routes[0].provider == "explicit"


@pytest.mark.parametrize(
    "spelling",
    [
        "https://api.openai.com/v1/",
        "https://api.openai.com:443/v1",
        "https://API.OPENAI.COM/v1",
        "https://api.openai.com/v1//",
    ],
)
def test_explicit_hatch_normalizes_equivalent_openai_urls(
    tmp_path, monkeypatch, spelling
):
    """Regression #2135: equivalent spellings of the direct-OpenAI
    endpoint (trailing slash, default port, uppercase host) must still
    label the hatch provider="openai" and price the pinned model."""
    from engine import providers

    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", spelling)
    monkeypatch.setenv("REVIEW_API_KEY", "sk-test")
    monkeypatch.setenv("REVIEW_MODEL", "gpt-6-luna")
    s = Settings.from_env()
    assert s.routes[0].provider == "openai"
    messages = [{"role": "user", "content": "hi"}]
    assert providers.openai_cost_bounds(spelling, "gpt-6-luna", messages)
    assert (
        providers.chat_temperature_for_request("openai", spelling, "gpt-6-luna", "high")
        is None
    )
    assert providers.is_direct_openai_base_url(spelling) is True
    # A lookalike host with the same path is NOT the direct endpoint.
    assert (
        providers.is_direct_openai_base_url("https://api.openai.com.evil/v1") is False
    )
    assert providers.normalize_base_url("https://API.OPENAI.COM:443/v1/") == (
        "https://api.openai.com/v1"
    )
    # Malformed ports must not raise out of the normalizer (#2135 review):
    # SplitResult.port raises ValueError; fall back to the stripped URL.
    for bad in (
        "https://api.openai.com:abc/v1",
        "https://api.openai.com:99999/v1",
    ):
        assert providers.normalize_base_url(bad) == bad.rstrip("/")
        assert providers.is_direct_openai_base_url(bad) is False
        assert providers.is_openrouter(bad) is False
    # An empty port is accepted by urlsplit as "no port" and canonicalizes.
    assert providers.normalize_base_url("https://api.openai.com:/v1") == (
        "https://api.openai.com/v1"
    )


@pytest.mark.parametrize(
    "base_url,model,provider",
    [
        # Trailing-slash spelling prices like the canonical one (#2135 shape).
        ("https://integrate.api.nvidia.com/v1/", "z-ai/glm-5.3-flash", "nvidia"),
        ("https://integrate.api.nvidia.com/v1", "z-ai/glm-5.3-flash", "nvidia"),
        (
            "https://inference-api.nousresearch.com/v1",
            "stepfun/step-5-preview:free",
            "nous",
        ),
        ("https://openrouter.ai/api/v1", "z-ai/glm-5.3:free", "openrouter"),
        ("http://localhost:8080/v1", "auto", "local"),
        ("https://localhost:8443/v1", "auto", "local"),
        ("http://host.docker.internal:11434/v1", "llama3", "local"),
        ("http://127.0.0.1:11434/v1", "llama3", "local"),
        ("https://127.0.0.1:8443/v1", "llama3", "local"),
    ],
)
def test_explicit_hatch_labels_known_hosts_with_their_provider(
    tmp_path, monkeypatch, base_url, model, provider
):
    """Regression #496: an explicit REVIEW_BASE_URL to a known host must
    carry that host's provider label. Labelling it "explicit" made the
    budgeted direct routes UnpriceableRoute (the exact base_url+model
    triples in direct_cost_bounds are keyed on the provider name), even
    with the operator's own REVIEW_API_KEY for that endpoint."""
    from engine import providers

    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", base_url)
    monkeypatch.setenv("REVIEW_API_KEY", "sk-test")
    monkeypatch.setenv("REVIEW_MODEL", model)
    s = Settings.from_env()
    assert len(s.routes) == 1
    route = s.routes[0]
    assert route.provider == provider
    messages = [{"role": "user", "content": "hi"}]
    if provider == "openrouter":
        # OpenRouter prices from its live catalog via provider_cost_bounds,
        # which requires a network fetch. The label assignment is verified
        # above (route.provider == "openrouter"); pricing is exercised in
        # test_providers.py with mocked catalog responses.
        pass
    else:
        bounds = providers.direct_cost_bounds(
            route.provider, route.base_url, route.model, messages
        )
        assert bounds.price_policy_id


@pytest.mark.parametrize(
    "base_url",
    [
        "https://integrate.api.nvidia.com.evil/v1",
        "https://inference-api.nousresearch.com.evil/v1",
        "https://openrouter.ai.evil/api/v1",
        # A private-IP host is NOT local (may be a paid corporate gateway)
        "https://10.0.0.5:8080/v1",
        "https://ollama:11434/v1",
        "https://example.invalid/v1",
    ],
)
def test_explicit_hatch_keeps_explicit_label_for_unknown_or_lookalike_hosts(
    tmp_path, monkeypatch, base_url
):
    """Regression #496: only the exact known hosts (in their local-endpoint
    form, for local) earn a provider label; lookalikes and unknown hosts
    stay "explicit" and therefore unpriceable — fail-closed, never priced
    as the real provider."""
    from engine import providers

    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", base_url)
    monkeypatch.setenv("REVIEW_API_KEY", "sk-test")
    monkeypatch.setenv("REVIEW_MODEL", "some-model")
    s = Settings.from_env()
    route = s.routes[0]
    assert route.provider == "explicit"
    with pytest.raises(providers.UnpriceableRoute):
        providers.direct_cost_bounds(
            route.provider,
            route.base_url,
            route.model,
            [{"role": "user", "content": "hi"}],
        )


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
    assert s.model == "z-ai/glm-5.3:free"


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
        # Regression #1596: finite-but-absurd upper magnitudes were
        # accepted and silently disabled the price guardrail / wedged
        # the batch poll deadline for ~10^300 years.
        dict(batch_wait_s=1e308),
        dict(batch_wait_s=604801.0),
        dict(max_blended_rate=1e308),
        dict(max_blended_rate=1000.01),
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
    # Boundary-valid upper values accepted (#1596).
    ok_high = Settings(
        **base,
        batch_wait_s=604800.0,
        max_blended_rate=1000.0,
    )
    assert ok_high.batch_wait_s == 604800.0
    assert ok_high.max_blended_rate == 1000.0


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
    assert kilo.model == "kilo-auto/free"
    assert kilo.api_key == ""


def test_kilo_only_chain_resolves_keyless(tmp_path, monkeypatch):
    """No provider keys at all: the keyless Kilo route is the whole chain."""
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    s = Settings.from_env()
    assert [(r.provider, r.model) for r in s.routes] == [("kilo", "kilo-auto/free")]
    assert s.base_url == "https://ai-gateway.kilo.ai/api/v1"
    assert s.api_key == ""


def test_kilo_model_pin_selects_kilo_without_a_key(tmp_path, monkeypatch):
    """REVIEW_MODEL naming the Kilo-served model promotes Kilo primary
    without demanding any key env var."""
    _clear_route_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    s = Settings.from_env(model="kilo-auto/free")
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
        "http://:8080/v1",
        "http://user@/v1",
        "https://:443/api",
        # #1368 residuals: malformed IPv6 and invalid/out-of-range ports.
        "http://[::1",
        "http://host:99999/v1",
        "http://host:abc/v1",
        "http://[::1]:99999/v1",
        # #3187: query or fragment would swallow appended API paths.
        "https://example.com/v1?api=1",
        "https://example.com/v1#frag",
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
    [
        "not-a-url",
        "ftp://x/v1",
        "http://",
        "example.com:8080/v1",
        # #3187: query or fragment would swallow appended API paths.
        "https://example.com/v1?api=1",
        "https://example.com/v1#frag",
    ],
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
    comment = Comment(
        path="a.py",
        line=1,
        severity="major",
        category="correctness",
        title="t",
        body="b",
        confidence=0.7,
    )
    assert not passes_gate(comment, 0.3, False, settings.category_thresholds)
    direct = replace(settings, category_thresholds={" SECURITY ": 0.95})
    assert direct.category_thresholds == {"security": 0.95}


def test_category_thresholds_huge_int_key_named_error(tmp_path, monkeypatch):
    """Regression #1946: huge-int category keys must not escape raw
    digit-limit ValueError from either the threshold error message or
    key normalization."""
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
    huge = 10**5000
    for threshold in (0.5, 2.0):
        with pytest.raises(ValueError, match="category_thresholds") as excinfo:
            Settings(**base, category_thresholds={huge: threshold})
        assert "Exceeds the limit" not in str(excinfo.value)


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


def test_load_dotenv_unicode_line_separator_not_a_boundary_1814(tmp_path, monkeypatch):
    """Regression #1814: U+2028 inside a value must not truncate it
    nor inject the suffix as a separate env key."""
    monkeypatch.chdir(tmp_path)
    for key in ("REVIEW_REVIEW_BODY", "REVIEW_DRY_RUN", "OTHER"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        'REVIEW_REVIEW_BODY="hello\u2028REVIEW_DRY_RUN=true"\nOTHER=ok\n',
        encoding="utf-8",
    )
    load_dotenv()
    assert os.environ["REVIEW_REVIEW_BODY"] == "hello\u2028REVIEW_DRY_RUN=true"
    assert "REVIEW_DRY_RUN" not in os.environ
    assert os.environ["OTHER"] == "ok"


def test_resolve_routes_non_str_model_raises_named_value_error(tmp_path, monkeypatch):
    """Regression #1962: a huge-int/deep-container/non-str model must hit
    the named Hermes-set refusal, not digit-limit ValueError, RecursionError,
    or AttributeError from _local_route's .strip()."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    deep = ["x"]
    for _ in range(3000):
        deep = [deep]
    cases = (10**5000, deep, ["x"], 42, 0)
    for model in cases:
        with pytest.raises(ValueError, match="not in the Hermes model set"):
            config._resolve_routes(model=model)
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    for model in cases:
        with pytest.raises(ValueError, match="not in the Hermes model set"):
            config._resolve_routes(model=model)
        with pytest.raises(ValueError, match="not in the Hermes model set"):
            Settings.from_env(model=model)
    assert config._local_route(42) is None


def test_local_retry_defaults_env_switch_and_attempt_count(tmp_path, monkeypatch):
    """Local route retry is on by default for up to 5 attempts, with an
    env switch to disable it and an env override for the attempt count."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REVIEW_LOCAL_RETRY", raising=False)
    monkeypatch.delenv("REVIEW_LOCAL_RETRY_ATTEMPTS", raising=False)

    s = Settings.from_env()
    assert s.local_retry_enabled is True
    assert s.local_retry_attempts == 5

    for off in ("0", "false", "off", "no"):
        monkeypatch.setenv("REVIEW_LOCAL_RETRY", off)
        assert Settings.from_env().local_retry_enabled is False, off
    monkeypatch.setenv("REVIEW_LOCAL_RETRY", "1")
    assert Settings.from_env().local_retry_enabled is True

    monkeypatch.setenv("REVIEW_LOCAL_RETRY_ATTEMPTS", "3")
    assert Settings.from_env().local_retry_attempts == 3
    assert Settings.from_env(local_retry_attempts=2).local_retry_attempts == 2
    monkeypatch.setenv("REVIEW_LOCAL_RETRY_ATTEMPTS", "0")
    with pytest.raises(ValueError, match="REVIEW_LOCAL_RETRY_ATTEMPTS"):
        Settings.from_env()
    monkeypatch.setenv("REVIEW_LOCAL_RETRY_ATTEMPTS", "abc")
    with pytest.raises(ValueError, match="REVIEW_LOCAL_RETRY_ATTEMPTS"):
        Settings.from_env()
    # Regression #2138: int() spellings (PEP 515 underscores, signs,
    # non-ASCII digits) must be refused, not silently reinterpreted.
    for bad in ("1_0", "+5", "-5", "١٢", "²", "1 0"):
        monkeypatch.setenv("REVIEW_LOCAL_RETRY_ATTEMPTS", bad)
        with pytest.raises(ValueError, match="REVIEW_LOCAL_RETRY_ATTEMPTS"):
            Settings.from_env()
    # An oversized ASCII digit run is still an integer, just out of range.
    monkeypatch.setenv("REVIEW_LOCAL_RETRY_ATTEMPTS", "9" * 100)
    with pytest.raises(ValueError, match="local_retry_attempts"):
        Settings.from_env()


def test_settings_rejects_invalid_local_retry_values(tmp_path, monkeypatch):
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
    for attempts in (0, -1, 21, True, "5"):
        with pytest.raises(ValueError, match="local_retry_attempts"):
            Settings(**base, local_retry_attempts=attempts)
    with pytest.raises(ValueError, match="local_retry_enabled"):
        Settings(**base, local_retry_enabled="yes")
    ok = Settings(**base, local_retry_enabled=False, local_retry_attempts=1)
    assert ok.local_retry_enabled is False
    assert ok.local_retry_attempts == 1


def test_category_thresholds_deeply_nested_json_returns_none(tmp_path, monkeypatch):
    """Regression #2065: deeply nested REVIEW_CATEGORY_THRESHOLDS JSON
    raises RecursionError from json.loads; the parser must map it to
    None (invalid JSON) instead of escaping past the worker's
    clean-error guard."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_CATEGORY_THRESHOLDS", "[" * 100000 + "]" * 100000)
    assert config._parse_category_thresholds() is None
    # Settings.from_env() still constructs cleanly with a route.
    settings = Settings.from_env()
    assert settings.category_thresholds is None


def test_log_file_expands_tilde_in_review_delivery_db(tmp_path, monkeypatch):
    """#1801: log_file must expanduser REVIEW_DELIVERY_DB like the
    store does (#583), or a ~/ ledger anchors logs in a literal
    ./~/ directory under cwd."""
    from engine.config import log_file

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("REVIEW_DELIVERY_DB", "~/pascal-data/delivery.sqlite3")
    assert log_file("worker") == tmp_path / "pascal-data" / "logs" / "worker.log"
    assert log_file("server") == tmp_path / "pascal-data" / "logs" / "server.log"


def test_settings_rejects_non_string_or_empty_category_threshold_keys():
    """Regression #1507: non-string or blank category_thresholds keys were
    stringified or kept verbatim, silently failing open in apply_gate."""
    base = dict(
        base_url="http://x",
        api_key="k",
        model="m",
        min_confidence=0.7,
        allow_nits=False,
    )
    for bad_key in (1, None, "", "   "):
        with pytest.raises(
            ValueError, match="category_thresholds keys must be non-empty strings"
        ):
            Settings(**base, category_thresholds={bad_key: 0.9})
    assert Settings(
        **base, category_thresholds={" Correctness ": 0.9}
    ).category_thresholds == {"correctness": 0.9}


def test_no_module_shadows_a_top_level_function_definition():
    """Regression #2048: engine/config.py defined _safe_repr twice and
    the second silently shadowed the first. No source module may define
    the same top-level function name twice."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    duplicates = []
    for directory in ("engine", "delivery", "scripts"):
        for path in sorted((root / directory).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            seen = set()
            for node in tree.body:
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    if node.name in seen:
                        duplicates.append(
                            f"{path.relative_to(root)}:{node.lineno} {node.name}"
                        )
                    seen.add(node.name)
    assert duplicates == []


def test_bounded_repr_shared_helper_contract():
    """#2048: the consolidated bounded_repr keeps each caller's behavior."""
    from engine.safe_repr import bounded_repr

    assert bounded_repr("x" * 200) == repr("x" * 200)[:117] + "..."
    assert bounded_repr("x" * 200, limit=40) == repr("x" * 200)[:37] + "..."
    assert bounded_repr(10**5000) == "<int>"
    assert bounded_repr(10**5000, fallback="<unrepresentable value>") == (
        "<unrepresentable value>"
    )

    class _DeepRepr:
        def __repr__(self):
            raise RecursionError("maximum recursion depth exceeded")

    assert bounded_repr(_DeepRepr(), limit=40, fallback="<unrepresentable value>") == (
        "<unrepresentable value>"
    )
    assert bounded_repr(_DeepRepr()) == "<_DeepRepr>"


def test_term_grace_docs_state_process_env_and_3600_range_1579():
    """Regression #1579: TERM_GRACE_S is read only by the shell
    entrypoint (never .env), and values above 3600 or 5+ digit strings
    fall back to 10. The .env.example flow implied a .env value works
    and the docs omitted the range cap."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text()
    env = (root / ".env.example").read_text()
    row = next(
        line for line in readme.splitlines() if line.startswith("| `TERM_GRACE_S` |")
    )
    assert "process-env only" in row
    assert "docker run -e TERM_GRACE_S" in row
    assert "0–3600" in row
    assert "5+-digit" in row
    env_block = env.split("# --- Container entrypoint (Docker only) ---", 1)[1].split(
        "TERM_GRACE_S=10", 1
    )[0]
    assert "Process-env only" in env_block
    assert "docker run -e TERM_GRACE_S" in env_block
    assert "3600" in env_block
    assert "5+-digit" in env_block


def test_readme_and_env_example_document_engine_worker_knobs_2189():
    """Regression #2189: README omitted live engine/worker env vars
    (timeout, reasoning, posted bodies) and neither README nor
    .env.example mentioned REVIEW_RETENTION_DAYS at all."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text()
    env = (root / ".env.example").read_text()
    for name in (
        "REVIEW_TIMEOUT_S",
        "REVIEW_REASONING",
        "REVIEW_REVIEW_BODY",
        "REVIEW_COMMENT_BODY",
        "REVIEW_RETENTION_DAYS",
    ):
        assert any(line.startswith(f"| `{name}` |") for line in readme.splitlines()), (
            name
        )
    assert "| `REVIEW_TIMEOUT_S` | 1200 |" in readme
    assert "| `REVIEW_REVIEW_BODY` | Pascal approves this change 🐶 |" in readme
    assert "| `REVIEW_COMMENT_BODY` | Pascal at your service 🐶 |" in readme
    assert "unset or non-positive disables" in readme
    assert any(line.strip() == "# REVIEW_RETENTION_DAYS=" for line in env.splitlines())


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://203.0.113.10/v1",
        "http://example.com/v1",
        "http://10.0.0.5:8080/v1",
        "http://0.0.0.0:8080/v1",
    ],
)
def test_review_base_url_refuses_non_loopback_http(tmp_path, monkeypatch, bad_url):
    """Regression #1502: http:// to a non-loopback host sent the API key
    and prompt in plaintext on the legacy SDK path; validation now
    refuses it naming the variable while keeping loopback and
    host.docker.internal usable over http."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REVIEW_BASE_URL", bad_url)
    monkeypatch.setenv("REVIEW_API_KEY", "k")
    with pytest.raises(ValueError, match=r"REVIEW_BASE_URL must use https"):
        Settings.from_env()

    monkeypatch.delenv("REVIEW_BASE_URL", raising=False)
    monkeypatch.delenv("REVIEW_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    monkeypatch.setenv("REVIEW_MODEL", "auto")
    monkeypatch.setenv("REVIEW_LOCAL_BASE_URL", bad_url)
    with pytest.raises(ValueError, match=r"REVIEW_LOCAL_BASE_URL must use https"):
        Settings.from_env()


def test_loopback_http_base_urls_still_resolve(tmp_path, monkeypatch):
    """Guards for #1502: loopback and the documented Docker gateway stay
    valid over http, and https stays valid anywhere."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    for good in (
        "http://localhost:8080/v1",
        "http://127.0.0.1:8080/v1",
        "http://[::1]:8080/v1",
        "http://host.docker.internal:8080/v1",
        "https://example.invalid/v1",
    ):
        monkeypatch.setenv("REVIEW_BASE_URL", good)
        monkeypatch.setenv("REVIEW_API_KEY", "k")
        s = Settings.from_env(model="m")
        assert s.base_url == good


def test_python_entrypoint_var_documented_as_process_env_only_1581():
    """Regression #1581: the entrypoint reads PYTHON (used to launch
    both server and worker) but it was missing from both .env.example
    and the README configuration table."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text()
    env = (root / ".env.example").read_text()
    row = next(line for line in readme.splitlines() if line.startswith("| `PYTHON` |"))
    assert "process-env only" in row
    assert "docker run -e PYTHON" in row
    env_block = env.split("# --- Container entrypoint (Docker only) ---", 1)[1]
    assert "PYTHON" in env_block
    assert "Process-env only" in env_block
    assert "docker run -e PYTHON" in env_block


def test_docker_local_model_docs_include_linux_add_host_1425():
    """Regression #1425: the docs prescribed host.docker.internal as the
    Docker local-model host but never mentioned
    --add-host=host.docker.internal:host-gateway, which Linux Docker
    Engine needs for that hostname to resolve."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text()
    env_example = (root / ".env.example").read_text()
    flag = "--add-host=host.docker.internal:host-gateway"
    block = readme.split("docker run -d --restart unless-stopped", 1)[1].split(
        "```", 1
    )[0]
    assert flag in block
    # Both the quick-start note and the Docker topology paragraph call it out.
    assert readme.count(flag) >= 3
    assert flag in env_example


def test_load_dotenv_multiline_quoted_values_1533(tmp_path, monkeypatch):
    """Regression #1533: multiline quoted .env values must be joined
    through the closing quote (with escapes decoded for double quotes)
    instead of silently truncating at the first newline and keeping the
    stray opening quote."""
    monkeypatch.chdir(tmp_path)
    names = [
        "M1533_CMD",
        "M1533_JSON",
        "M1533_ESC",
        "M1533_SINGLE",
        "M1533_AFTER",
    ]
    for name in names:
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        'M1533_CMD="pytest -q\n'
        '--maxfail=1"\n'
        'M1533_JSON="{\n'
        '  \\"style\\": 0.3\n'
        '}"\n'
        'M1533_ESC="line1\\nline2\\tend\n'
        'end3"\n'
        "M1533_SINGLE='line1\\nline2'\n"
        "M1533_AFTER=still-loaded\n"
    )
    load_dotenv()
    assert os.environ["M1533_CMD"] == "pytest -q\n--maxfail=1"
    assert os.environ["M1533_JSON"] == '{\n  "style": 0.3\n}'
    assert os.environ["M1533_ESC"] == "line1\nline2\tend\nend3"
    assert os.environ["M1533_SINGLE"] == "line1\\nline2"
    assert os.environ["M1533_AFTER"] == "still-loaded"


def test_category_thresholds_env_parsing_reaches_settings_432(tmp_path, monkeypatch):
    """Regression #432: nothing pinned the valid-value path of
    REVIEW_CATEGORY_THRESHOLDS from env to Settings. Making
    _parse_category_thresholds return None unconditionally left the whole
    suite green. Settings.from_env must surface the parsed mapping."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REVIEW_CATEGORY_THRESHOLDS", raising=False)
    assert Settings.from_env().category_thresholds is None

    monkeypatch.setenv("REVIEW_CATEGORY_THRESHOLDS", '{"correctness": 0.99}')
    assert Settings.from_env().category_thresholds == {"correctness": 0.99}


def test_load_dotenv_multiline_closing_line_trailing_comment_3185(
    tmp_path, monkeypatch
):
    """Regression #3185: a trailing `# comment` on the closing line of a
    multiline quoted value must close the value (the same contract the
    single-line path already honours) instead of logging "unterminated
    quoted .env value" and silently dropping the key."""
    monkeypatch.chdir(tmp_path)
    names = [
        "M3185_DOUBLE",
        "M3185_DOUBLE_INDENT",
        "M3185_SINGLE",
        "M3185_ESCAPED",
        "M3185_AFTER",
    ]
    for name in names:
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        'M3185_DOUBLE="{\n'
        '  "correctness": 0.9\n'
        '}" # stricter gate\n'
        "M3185_DOUBLE_INDENT='first\n"
        "    indented\n"
        "    ' # note\n"
        "M3185_SINGLE='line1\n"
        "line2' # single\n"
        'M3185_ESCAPED="a\\"b\n'
        'end" # ok\n'
        "M3185_AFTER=still-loaded\n"
    )
    load_dotenv()
    assert os.environ["M3185_DOUBLE"] == '{\n  "correctness": 0.9\n}'
    assert os.environ["M3185_DOUBLE_INDENT"] == "first\n    indented\n    "
    assert os.environ["M3185_SINGLE"] == "line1\nline2"
    assert os.environ["M3185_ESCAPED"] == 'a"b\nend'
    assert os.environ["M3185_AFTER"] == "still-loaded"


def test_load_dotenv_multiline_closing_quote_scan_3185_review(
    tmp_path, monkeypatch, caplog
):
    """#3185 Pascal review: the closing quote is the first workable
    candidate scanned left-to-right, not one committed `find`/`rfind`
    result. A single-quoted closing line with an internal apostrophe
    (`it's fine'`) must close, and a double-quoted closing line whose
    comment contains a quote must close at the value's quote, keeping
    the comment out of the value."""
    import logging

    monkeypatch.chdir(tmp_path)
    names = ["M3185_APOS", "M3185_CQUOTE", "M3185_AFTER2"]
    for name in names:
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        "M3185_APOS='line1\n"
        "it's fine' # apostrophe inside the value\n"
        'M3185_CQUOTE="line1\n'
        'end" # he said "hi"\n'
        "M3185_AFTER2=still-loaded\n"
    )
    with caplog.at_level(logging.WARNING, logger="engine.config"):
        load_dotenv()
    assert not [r for r in caplog.records if "unterminated" in r.getMessage()]
    assert os.environ["M3185_APOS"] == "line1\nit's fine"
    assert os.environ["M3185_CQUOTE"] == "line1\nend"
    assert os.environ["M3185_AFTER2"] == "still-loaded"


def test_load_dotenv_multiline_indented_closing_quote_3185_review(
    tmp_path, monkeypatch, caplog
):
    """#3185 Pascal review: the closing-line slice keeps the leading
    indentation even when the closing quote is NOT the line's first
    non-space character. `close` indexes the stripped line, whose
    characters sit at +`lead` in the raw line — `next_raw[:lead] +
    next_stripped[:close]` — so an indented closing line like
    `    it's fine' # note` yields `    it's fine`, not `it's fine`."""
    import logging

    monkeypatch.chdir(tmp_path)
    names = ["M3185_INDENT_APOS", "M3185_INDENT_DQ", "M3185_AFTER3"]
    for name in names:
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        "M3185_INDENT_APOS='first\n"
        "    it's fine' # apostrophe then indented close\n"
        'M3185_INDENT_DQ="start\n'
        '    a"b" # indented close\n'
        "M3185_AFTER3=still-loaded\n"
    )
    with caplog.at_level(logging.WARNING, logger="engine.config"):
        load_dotenv()
    assert not [r for r in caplog.records if "unterminated" in r.getMessage()]
    assert os.environ["M3185_INDENT_APOS"] == "first\n    it's fine"
    assert os.environ["M3185_INDENT_DQ"] == 'start\n    a"b'
    assert os.environ["M3185_AFTER3"] == "still-loaded"


def test_load_dotenv_multiline_review_findings_1533(tmp_path, monkeypatch):
    """Regression #1533 (Pascal review): multiline closing-line
    indentation is preserved, an unterminated quote skips only its own
    line, and single-line double-quoted backslashes stay literal."""
    monkeypatch.chdir(tmp_path)
    for name in ("M1533B_INDENT", "M1533B_AFTER", "M1533B_LITERAL"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        'M1533B_INDENT="first\n'
        "    indented\n"
        '    "\n'
        'M1533B_LITERAL="C:\\new"\n'
        'M1533B_BROKEN="abc\n'
        "M1533B_AFTER=value\n"
    )
    load_dotenv()
    assert os.environ["M1533B_INDENT"] == "first\n    indented\n    "
    assert os.environ["M1533B_LITERAL"] == "C:\\new"
    assert os.environ["M1533B_AFTER"] == "value"


def test_malformed_category_thresholds_json_warns_1532(monkeypatch, caplog):
    """Regression #1532: malformed JSON or a non-object JSON value must
    log a warning before discarding all thresholds, unlike the silent
    return None before."""
    import logging

    from engine.config import _parse_category_thresholds

    with caplog.at_level(logging.WARNING, logger="engine.config"):
        for raw in ('{"style": 0.3,}', "[0.3]", "garbage"):
            caplog.clear()
            monkeypatch.setenv("REVIEW_CATEGORY_THRESHOLDS", raw)
            assert _parse_category_thresholds() is None
            assert any(
                "REVIEW_CATEGORY_THRESHOLDS" in record.getMessage()
                for record in caplog.records
            ), raw
        caplog.clear()
        monkeypatch.setenv("REVIEW_CATEGORY_THRESHOLDS", '{"style": 0.3}')
        assert _parse_category_thresholds() == {"style": 0.3}
        assert caplog.records == []


def test_settings_str_and_bool_fields_are_typed_and_stripped_1472(
    tmp_path, monkeypatch
):
    """Regression #1472: remaining Settings str/bool fields passed
    unchecked through dataclasses.replace — non-str base_url/model,
    api_key=None and truthy \"false\" strings constructed silently.
    They are now validated/normalized in __post_init__; a keyless route's
    empty api_key stays valid."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    base = Settings.from_env()
    for field, bad in (
        ("base_url", 123),
        ("base_url", ""),
        ("base_url", "   "),
        ("base_url", None),
        ("model", ""),
        ("model", "  "),
        ("model", 42),
        ("api_key", None),
        ("api_key", 5),
    ):
        with pytest.raises(ValueError, match=f"{field} must be"):
            replace(base, **{field: bad})
    normalized = replace(base, model=" m ", base_url=" https://example.invalid/v1 ")
    assert normalized.model == "m"
    assert normalized.base_url == "https://example.invalid/v1"
    assert replace(base, api_key=" k ").api_key == "k"
    for field in ("allow_nits", "repo_context", "verify"):
        with pytest.raises(ValueError, match=f"{field} must be a bool"):
            replace(base, **{field: "false"})
        assert replace(base, **{field: True}) is not None
    # Keyless route still valid with empty api_key.
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    kilo = Settings.from_env(model="kilo-auto/free")
    assert kilo.api_key == ""


def test_category_thresholds_huge_int_value_named_error_1489(tmp_path, monkeypatch):
    """Regression #1489: a huge-int threshold must raise the documented
    category_thresholds message, not a raw 4300-digit ValueError from
    repr() inside the handler."""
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
    with pytest.raises(ValueError, match="category_thresholds") as excinfo:
        Settings(**base, category_thresholds={"style": 10**5000})
    msg = str(excinfo.value)
    assert "finite number in [0, 1]" in msg
    assert "Exceeds the limit" not in msg
    assert len(msg) < 300


def test_category_thresholds_exact_duplicate_key_uses_higher_threshold_2514(
    monkeypatch,
):
    """Regression #2514: bare json.loads collapsed exact duplicate keys
    last-wins, so {"style": 0.5, "style": 0.3} weakened the gate to 0.3
    instead of the documented higher threshold."""
    from engine.config import _parse_category_thresholds

    monkeypatch.setenv(
        "REVIEW_CATEGORY_THRESHOLDS", '{"style": 0.5, "style": 0.3, "nit": 0.2}'
    )
    result = _parse_category_thresholds()
    assert result == {"style": 0.5, "nit": 0.2}


def test_category_thresholds_empty_json_array_warns_non_object_2518(
    monkeypatch, caplog
):
    """Regression #2518: object_pairs_hook also fires for JSON arrays, so
    the hook's pairs list was indistinguishable from a real array and
    REVIEW_CATEGORY_THRESHOLDS=[] returned None silently instead of
    warning about a non-object value (#1532)."""
    import logging

    from engine.config import _parse_category_thresholds

    with caplog.at_level(logging.WARNING, logger="engine.config"):
        for raw in ("[]", "[0.3]"):
            caplog.clear()
            monkeypatch.setenv("REVIEW_CATEGORY_THRESHOLDS", raw)
            assert _parse_category_thresholds() is None
            assert any(
                "ignoring non-object JSON value" in record.getMessage()
                for record in caplog.records
            ), raw
        caplog.clear()
        monkeypatch.setenv("REVIEW_CATEGORY_THRESHOLDS", '{"style": 0.5, "style": 0.3}')
        assert _parse_category_thresholds() == {"style": 0.5}
        assert caplog.records == []


def test_load_dotenv_duplicate_keys_last_wins_within_file_578(tmp_path, monkeypatch):
    """Regression #578: within one .env the LAST definition of a key must
    win (shell sourcing / python-dotenv semantics), so appending a
    corrected line at the bottom actually takes effect. Real process
    environment still wins over the file (#50)."""
    monkeypatch.chdir(tmp_path)
    # setenv before delenv so teardown also removes what load_dotenv sets.
    for name in ("REVIEW_MODEL", "REVIEW_TIMEOUT_S"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    (tmp_path / ".env").write_text(
        "REVIEW_MODEL=old-model\n"
        "REVIEW_TIMEOUT_S=10\n"
        "REVIEW_MODEL=new-model\n"
        "REVIEW_TIMEOUT_S=99\n",
        encoding="utf-8",
    )
    load_dotenv()
    assert os.environ["REVIEW_MODEL"] == "new-model"
    assert os.environ["REVIEW_TIMEOUT_S"] == "99"

    # Real environment keeps precedence over every duplicate in the file.
    monkeypatch.setenv("REVIEW_MODEL", "from-real-env")
    load_dotenv()
    assert os.environ["REVIEW_MODEL"] == "from-real-env"


def test_env_positive_int_rejects_over_digit_limit_with_named_error(monkeypatch):
    """Regression #2504: >4300-digit decimal strings must raise the named
    env-var ValueError rather than CPython's raw digit-limit message."""
    from engine.config import _env_positive_int

    monkeypatch.setenv("X_LIMIT", "9" * 4301)
    with pytest.raises(ValueError, match=r"^X_LIMIT must be a positive integer, got "):
        _env_positive_int("X_LIMIT", 5)


@pytest.mark.parametrize(
    ("name", "field"),
    [
        ("REVIEW_ALLOW_NITS", "allow_nits"),
        ("REVIEW_REPO_CONTEXT", "repo_context"),
        ("REVIEW_VERIFY", "verify"),
    ],
)
def test_bool_env_switches_strip_and_reject_unrecognised_288(
    tmp_path, monkeypatch, name, field
):
    """Regression #288: padded boolean env values (' true') silently
    disabled features because the raw value was compared without stripping,
    and unrecognised spellings were silently False. Accept the common
    true/false spellings stripped/case-insensitively and fail loudly on
    anything else."""
    _clear_route_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    for raw in (" true ", "TRUE", "1", "yes", "on"):
        monkeypatch.setenv(name, raw)
        assert getattr(Settings.from_env(), field) is True, raw
    for raw in (" false ", "FALSE", "0", "no", "off", ""):
        monkeypatch.setenv(name, raw)
        assert getattr(Settings.from_env(), field) is False, raw
    monkeypatch.setenv(name, "tru")
    with pytest.raises(ValueError, match=name):
        Settings.from_env()


def test_review_category_thresholds_env_reaches_settings_and_gate_432(monkeypatch):
    """Regression #432: pin REVIEW_CATEGORY_THRESHOLDS parsing through
    Settings.from_env into the gate so a raised per-category bar applies."""
    from engine.gate import passes_gate
    from engine.schema import Comment

    monkeypatch.setenv("REVIEW_CATEGORY_THRESHOLDS", '{"correctness": 0.99}')
    settings = Settings.from_env()
    assert settings.category_thresholds == {"correctness": 0.99}

    comment = Comment(
        path="a.py",
        line=1,
        severity="major",
        category="correctness",
        title="t",
        body="b",
        confidence=0.8,
    )
    assert (
        passes_gate(
            comment,
            min_confidence=0.1,
            allow_nits=True,
            category_thresholds=settings.category_thresholds,
        )
        is False
    )
    # Without the env var no category bar is configured.
    monkeypatch.delenv("REVIEW_CATEGORY_THRESHOLDS", raising=False)
    assert Settings.from_env().category_thresholds is None
