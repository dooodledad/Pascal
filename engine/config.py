"""Runtime configuration for the review spike.

Loads a plain KEY=VALUE .env (no shell semantics) into os.environ without
overwriting real environment variables, then resolves settings. The API key
is never logged or printed.
"""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple


def _parse_category_thresholds() -> dict | None:
    """Parse REVIEW_CATEGORY_THRESHOLDS env var as JSON mapping category->threshold.
    
    Example: '{"style": 0.3, "formatting": 0.3, "correctness": 0.5, "security": 0.5}'
    Returns None if not set or empty.
    """
    raw = os.environ.get("REVIEW_CATEGORY_THRESHOLDS")
    if not raw or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return None
        # Validate all values are floats in [0, 1]
        for k, v in parsed.items():
            if not isinstance(v, (int, float)) or not (0 <= v <= 1):
                return None
        return {str(k): float(v) for k, v in parsed.items()}
    except (json.JSONDecodeError, ValueError):
        return None

_DEFAULT_EXPERT_CATEGORIES = ("correctness", "security", "performance")

# Single source of truth for valid pass modes: Settings validation
# (#73), store enqueue validation (#70), and the worker's claimed-mode
# resolution all share this set.
KNOWN_PASS_MODES = frozenset({"single", "per_file", "checklist", "experts"})

# Prompt versions reviewer dispatch actually implements (see
# reviewer._builder_parser): v6 is the default builder; every other
# known version has its own dispatch arm (#73/#106).
KNOWN_PROMPT_VERSIONS = frozenset(
    {"v6", "v7", "v8", "v9", "v10", "v11", "v12", "v14", "v15", "v16"}
)


def _env_float(name: str, default: float) -> float:
    """Float env var with the variable NAMED in the error (#93)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


def _parse_expert_categories() -> tuple[str, ...]:
    """REVIEW_EXPERT_CATEGORIES: comma list filtered to known specialists.

    Unknown/duplicate entries are dropped; fewer than two valid entries
    falls back to the core correctness/security/performance trio (the
    agreement gate needs at least two specialists to ever pass).
    """
    raw = os.environ.get("REVIEW_EXPERT_CATEGORIES", "")
    if not raw.strip():
        return _DEFAULT_EXPERT_CATEGORIES
    from .prompt import EXPERT_CATEGORIES  # local: config stays importable without it

    requested = [part.strip().lower() for part in raw.split(",")]
    known = tuple(dict.fromkeys(c for c in requested if c in EXPERT_CATEGORIES))
    return known if len(known) >= 2 else _DEFAULT_EXPERT_CATEGORIES


class RouteSpec(NamedTuple):
    """One ROUTES table entry: where to call, which model(s), which key.

    ``model`` is one id or a list forming a route group; for OpenRouter
    routes ``allowed_providers`` optionally restricts which upstream
    providers may serve the group (and the per-RPC pin) — empty = all.
    """

    provider: str
    base_url: str
    model: str | list[str]
    key_env: str
    allowed_providers: tuple[str, ...] = ()


# ── Model routing: the Hermes set, mirrored ─────────────────────────────
#
# This engine must never bill a provider the user did not point at, so the
# route chain is a copy of ~/.hermes/config.yaml — model.default followed by
# every fallback_providers entry, in the same order. Each route names the env
# var that carries its key (project .env or real env); a route whose key is
# absent is skipped, never fallback-invented. Extending the Hermes set means
# editing this table AND the config — deliberate, so a new provider is a
# reviewed decision rather than an accident of an OAuth session.
#
# A route may instead carry a LIST of models — and, for OpenRouter, a
# restricted set of upstream providers — as ONE chain position: per call the
# engine prices every candidate from the live endpoints catalog and sends the
# RPC to the cheapest (equal prices break on the faster endpoint; see
# engine/providers.py). Non-OpenRouter lists have no pricing catalog, so they
# resolve to ordered single-model fallbacks. REVIEW_MODEL matches any model
# inside a route and promotes that whole route to primary — the group stays
# whole, because its members are exactly the candidates the route was
# defined to optimize over.
ROUTES: list[RouteSpec] = [
    # RouteSpec(provider, base_url, model(s), key_env, allowed_providers=())
    # RouteSpec(
    #     "nous",
    #     "https://inference-api.nousresearch.com/v1",
    #     "stepfun/step-5-preview:free",
    #     "NOUS_API_KEY",
    # ),
    #  RouteSpec(
    #     "local",
    #     DEFAULT_LOCAL_BASE_URL,  # or set REVIEW_LOCAL_BASE_URL env var
    #     "auto",
    #     "LOCAL_API_KEY",
    # ),
    # RouteSpec(
    #     "nvidia",
    #     "https://integrate.api.nvidia.com/v1",
    #     "z-ai/glm-5.3-flash",
    #     "NVIDIA_API_KEY",
    # ),
    RouteSpec(
        "openrouter",
        "https://openrouter.ai/api/v1",
        [
            "meta/muse-ember-1.1:free",
            "baidu/ernie-5.5-flash-preview:free",
        ],
        "OPENROUTER_API_KEY",
        (),  # all OpenRouter providers eligible; blended-rate cap picks the cheapest
    ),
    RouteSpec(
        "nvidia",
        "https://integrate.api.nvidia.com/v1",
        "z-ai/glm-5.3-flash",
        "NVIDIA_API_KEY",
    ),
    # RouteSpec(
    #     "openrouter",
    #     "https://openrouter.ai/api/v1",
    #     "nvidia/nemotron-3-ultra-550b-a55b:free",
    #     "OPENROUTER_API_KEY",
    # ),
]

# Legacy single-route knobs (kept working: they pin the chain to one entry).
# REVIEW_BASE_URL/REVIEW_API_KEY target a specific route; REVIEW_MODEL selects
# by model id. An explicit route outside ROUTES is still honored — it is the
# documented escape hatch for a one-off experiment; with no model pinned it
# inherits the endpoint's ROUTES candidate (or the chain head's) (#746).
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
# Local model base URL. Override with REVIEW_LOCAL_BASE_URL env var.
# Defaults to Ollama's default port (11434) /v1 path, but many users run
# vLLM/llama.cpp on 8080. Can be set to any OpenAI-compatible endpoint.
DEFAULT_LOCAL_BASE_URL = "http://localhost:8080/v1"

# Cost guardrail: a route whose known cheapest blended rate exceeds this is
# refused instead of billed. Units are $ per million tokens (the display unit
# on OpenRouter's pricing pages), blended 50/50 prompt/completion; converted
# to the per-token unit the pricing code uses at the client boundary. Only
# knowable where a pricing catalog exists (OpenRouter): routes without one
# are never checked. Default $0.30/Mtok.
DEFAULT_MAX_BLENDED_RATE = 0.3


def _models_of(spec: RouteSpec) -> tuple[str, ...]:
    """The spec's model ids, stripped and de-duplicated, order kept."""
    if isinstance(spec.model, str):
        return (spec.model,)
    return tuple(dict.fromkeys(
        str(m).strip() for m in spec.model if str(m or "").strip()))


def _hatch_default_model(base_url: str) -> str:
    """Model for the explicit hatch when REVIEW_MODEL is not pinned (#746).

    Inherits the first candidate of the ROUTES entry serving this
    endpoint, else the chain head's first candidate (an off-table
    endpoint gets the configured default rather than an invented one;
    pin REVIEW_MODEL to override). The old hardcoded paid fallback
    ($0.73/Mtok) sat ~2.4x above the default $0.30/Mtok blended-rate
    cap, so the documented two-variable recipe died on its own
    guardrail at the first RPC with a message blaming the budget knob
    instead of the missing pin.
    """
    spec = next((s for s in ROUTES if s.base_url == base_url), None)
    models = _models_of(spec) if spec is not None else (
        _models_of(ROUTES[0]) if ROUTES else ())
    if not models:
        raise ValueError(
            "REVIEW_BASE_URL hatch with no pin-able model: set REVIEW_MODEL "
            "to the model id served at that endpoint"
        )
    return models[0]


@dataclass(frozen=True)
class Route:
    """One resolved route: endpoint, candidate model(s), and the key.

    ``models`` has exactly one entry except for an OpenRouter route group,
    which keeps its list and is priced per call (engine/providers.py).
    """

    provider: str
    base_url: str
    models: tuple[str, ...]
    api_key: str
    allowed_providers: tuple[str, ...] = ()

    @property
    def model(self) -> str:
        """Primary model id — a group's first configured candidate."""
        return self.models[0]


def _keyed_routes() -> list[Route]:
    """Every ROUTES entry whose key env var is set — the usable chain.

    Non-OpenRouter model lists resolve to one single-model Route each
    (ordered fallbacks — no catalog to rank them by); OpenRouter lists
    stay one group Route and are priced per call.
    """
    from . import providers  # local: config stays importable without it

    keyed = []
    for spec in ROUTES:
        models = _models_of(spec)
        if not models:
            raise ValueError(
                f"ROUTES entry {spec.provider}@{spec.base_url} lists no models")
        api_key = os.environ.get(spec.key_env, "").strip()
        if not api_key:
            continue
        if len(models) > 1 and providers.is_openrouter(spec.base_url):
            keyed.append(Route(provider=spec.provider, base_url=spec.base_url,
                               models=models, api_key=api_key,
                               allowed_providers=spec.allowed_providers))
        else:
            keyed.extend(Route(provider=spec.provider, base_url=spec.base_url,
                               models=(m,), api_key=api_key,
                               allowed_providers=spec.allowed_providers)
                         for m in models)
    return keyed


def _resolve_routes(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[Route, ...]:
    """Build the ordered fallback chain for a run.

    Priority: an explicit REVIEW_BASE_URL (with its key) pins a single route —
    the one-off-experiment hatch. Otherwise REVIEW_MODEL selects one entry from
    the Hermes chain (matching any model inside a route; a group stays whole);
    an id outside the set is refused so a typo can never silently open a new
    provider. Default: the whole keyed chain in Hermes order, first entry
    primary.

    Raises ValueError when no route in the set has a key — running keyless
    would bill nothing but also score nothing, and the old code's silent
    '' key turned that into a confusing auth error at call time instead.
    """
    keyed = _keyed_routes()

    if base_url:
        # Explicit single-route override; the key may come from REVIEW_API_KEY
        # or fall back to the per-route env var already resolved.
        key = (api_key or "").strip()
        if not key and keyed:
            match = next((r for r in keyed if r.base_url == base_url), None)
            key = match.api_key if match else keyed[0].api_key
        if not key:
            key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        resolved_model = (model or "").strip() or _hatch_default_model(base_url)
        return (Route(provider="explicit", base_url=base_url,
                      models=(resolved_model,), api_key=key),)

    if model:
        entry = next((s for s in ROUTES if model in _models_of(s)), None)
        if entry is None:
            all_models = [m for s in ROUTES for m in _models_of(s)]
            raise ValueError(
                f"REVIEW_MODEL={model!r} is not in the Hermes model set "
                f"({', '.join(all_models)}). Add it to ROUTES in "
                f"engine/config.py and to ~/.hermes/config.yaml first."
            )
        keyed_match = next((r for r in keyed if model in r.models), None)
        if keyed_match is None:
            raise ValueError(
                f"REVIEW_MODEL={model!r} is in the Hermes set but its key env var "
                f"({entry.key_env}) is not set in the project .env — refusing to run keyless."
            )
        rest = [r for r in keyed if r is not keyed_match]
        return (keyed_match, *rest)

    if not keyed:
        raise ValueError(
            "no route in the Hermes model set has a key — set one of "
            + ", ".join(sorted({s.key_env for s in ROUTES}))
            + " in the project .env"
        )
    return tuple(keyed)


def configure_logging() -> None:
    """Configure root logging once for a long-lived entrypoint (#386).

    Shared by the server and worker mains so the two processes cannot
    drift: without this the worker's INFO logs hit the WARNING default
    and are silently dropped. basicConfig is a no-op if the root
    logger already has handlers (e.g. under a test harness).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def load_dotenv(path: str | Path = ".env") -> None:
    """Load KEY=VALUE lines from .env into os.environ.

    Real environment variables always take precedence — including
    REVIEW_BASE_URL, the documented escape hatch deployments inject
    via the container/compose environment. A stale .env must never
    silently override it (#50). Code-level defaults are unaffected:
    unset keys simply fall through to them at resolution time.
    """
    p = Path(path)
    # is_file (not exists): a directory path passed by mistake no-ops
    # like a missing file instead of raising IsADirectoryError (#451).
    if not p.is_file():
        return
    # utf-8-sig strips a leading BOM (#345) that plain utf-8 leaves on
    # the first key, where .strip() cannot remove it (U+FEFF is not
    # whitespace): a BOM'd first line was silently stored under a
    # "\ufeffKEY" name nothing reads. No-BOM files decode identically.
    for raw in p.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            # Empty-key junk (`=orphan`): same class as the blank/
            # comment lines skipped above. setdefault("", ...) would
            # raise OSError from putenv and abort the rest of the
            # file (#451).
            continue
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    """Everything one review run needs. Explicit args override env/.env.

    ``routes`` is the ordered fallback chain (first entry = the model the run
    reports and caches under; for a group primary that is the group's first
    candidate — the actual answer may come from any member and is always
    cached under the model that produced it); ``base_url``/``api_key``/
    ``model`` mirror routes[0] so callers that only need the primary keep
    working.
    """

    base_url: str
    api_key: str
    model: str
    min_confidence: float
    allow_nits: bool
    reasoning: str | None = None  # low|medium|high; None = provider default
    timeout_s: float = 1200.0  # per-request LLM timeout; see client.py
    routes: tuple[Route, ...] = ()
    max_blended_rate: float = DEFAULT_MAX_BLENDED_RATE  # $/Mtok; see client.py
    # How long a :batch winner may hold the call while its batch runs
    # (minutes typically; OpenRouter's window is 24h). Expired → the
    # route falls through to the next standard route; the claim is kept
    # and the answer is filed by a later reconcile.
    batch_wait_s: float = 1800.0
    repo_context: bool = False
    verify: bool = False
    # Operator-configured check command for the verification pass (#25);
    # env-only by design (never repo config). None disables execution.
    verify_exec_cmd: str | None = None
    prompt_version: str = "v6"
    pass_mode: str = "single"  # "single" | "per_file" | "checklist" | "experts"
    expert_categories: tuple[str, ...] = _DEFAULT_EXPERT_CATEGORIES
    category_thresholds: dict | None = None
    max_comments: int | None = None  # per-repo cap from .pascal/review.toml; None = uncapped

    def __post_init__(self) -> None:
        for name in (
            "min_confidence",
            "timeout_s",
            "max_blended_rate",
            "batch_wait_s",
        ):
            value = getattr(self, name)
            # bool subclasses int: True≡1.0 / False≡0.0 would pass
            # the finiteness check and silently reprogram the
            # timeout/budget (#607) — reject explicitly, like
            # max_comments below.
            if isinstance(value, bool):
                raise ValueError(f"{name} must be finite")
            try:
                finite = math.isfinite(value)
            except (TypeError, OverflowError):
                finite = False
            if not finite:
                raise ValueError(f"{name} must be finite")
        if self.max_comments is not None and (
            isinstance(self.max_comments, bool)
            or not isinstance(self.max_comments, int)
            or self.max_comments <= 0
        ):
            raise ValueError("max_comments must be a positive integer or None")
        # Experts mode needs >= 2 distinct specialists for the agreement
        # gate to ever pass an attributed finding.
        deduped = tuple(dict.fromkeys(
            c.strip() for c in self.expert_categories
            if isinstance(c, str) and c.strip()
        )) if isinstance(self.expert_categories, (tuple, list)) else ()
        if len(deduped) < 2:
            raise ValueError("expert_categories must name at least two specialists")
        object.__setattr__(self, "expert_categories", deduped)
        if self.verify_exec_cmd is not None and (
            not isinstance(self.verify_exec_cmd, str)
            or not self.verify_exec_cmd.strip()
            or len(self.verify_exec_cmd) > 500
        ):
            raise ValueError(
                "verify_exec_cmd must be a non-empty string of at most 500 chars or None"
            )
        if not isinstance(self.pass_mode, str) or self.pass_mode not in KNOWN_PASS_MODES:
            raise ValueError(
                f"unknown pass_mode {self.pass_mode!r}: expected one of "
                f"{sorted(KNOWN_PASS_MODES)}"
            )
        if (
            not isinstance(self.prompt_version, str)
            or self.prompt_version not in KNOWN_PROMPT_VERSIONS
        ):
            raise ValueError(
                f"unknown prompt_version {self.prompt_version!r}: expected one of "
                f"{sorted(KNOWN_PROMPT_VERSIONS, key=lambda v: int(v[1:]))}"
            )

    @classmethod
    def from_env(
        cls,
        model: str | None = None,
        min_confidence: float | None = None,
        allow_nits: bool | None = None,
        reasoning: str | None = None,
        timeout_s: float | None = None,
        max_blended_rate: float | None = None,
        batch_wait_s: float | None = None,
    ) -> "Settings":
        load_dotenv()
        routes = _resolve_routes(
            model=model or os.environ.get("REVIEW_MODEL") or None,
            base_url=os.environ.get("REVIEW_BASE_URL") or None,
            api_key=os.environ.get("REVIEW_API_KEY") or None,
        )
        primary = routes[0]
        return cls(
            base_url=primary.base_url,
            api_key=primary.api_key,
            model=primary.model,
            min_confidence=(
                min_confidence
                if min_confidence is not None
                else _env_float("REVIEW_MIN_CONFIDENCE", 0.7)
            ),
            allow_nits=(
                allow_nits
                if allow_nits is not None
                else os.environ.get("REVIEW_ALLOW_NITS", "false").lower() == "true"
            ),
            reasoning=reasoning or os.environ.get("REVIEW_REASONING") or None,
            timeout_s=(
                timeout_s
                if timeout_s is not None
                else _env_float("REVIEW_TIMEOUT_S", 1200.0)
            ),
            routes=routes,
            max_blended_rate=(
                max_blended_rate
                if max_blended_rate is not None
                else _env_float(
                    "REVIEW_MAX_BLENDED_RATE", DEFAULT_MAX_BLENDED_RATE
                )
            ),
            batch_wait_s=(
                batch_wait_s
                if batch_wait_s is not None
                else _env_float("REVIEW_BATCH_WAIT_S", 1800.0)
            ),
            repo_context=os.environ.get("REVIEW_REPO_CONTEXT", "false").lower()
            == "true",
            verify=os.environ.get("REVIEW_VERIFY", "false").lower() == "true",
            verify_exec_cmd=(
                os.environ.get("REVIEW_VERIFY_EXEC_CMD", "").strip() or None
            ),
            prompt_version=os.environ.get("REVIEW_PROMPT_VERSION") or "v6",
            pass_mode=os.environ.get("REVIEW_PASS_MODE") or "single",
            expert_categories=_parse_expert_categories(),
            category_thresholds=_parse_category_thresholds(),
        )
