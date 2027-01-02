"""Runtime configuration for the review spike.

Loads a plain KEY=VALUE .env (no shell semantics) into os.environ without
overwriting real environment variables, then resolves settings. The API key
is never logged or printed.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import ipaddress
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

from .providers import normalize_base_url
from .safe_repr import bounded_repr

_STRICT_DECIMAL_RE = re.compile(
    r"^-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]-?[0-9]+)?\Z"
)
_STRICT_INT_RE = re.compile(r"^-?[0-9]+\Z")


def is_strict_decimal(raw: object) -> bool:
    """True when raw is a plain ASCII decimal spelling (#1278).

    Accepts an optional leading "-", ASCII digits with an optional
    decimal point, and an optional exponent (no "+" sign). Rejects
    underscores, surrounding whitespace, "+", and non-ASCII digits, so
    the enforced value matches what an operator reads in .env/query
    strings."""
    return isinstance(raw, str) and bool(_STRICT_DECIMAL_RE.match(raw))


def is_strict_int(raw: object) -> bool:
    """True when raw is a plain ASCII integer spelling (#1278)."""
    return isinstance(raw, str) and bool(_STRICT_INT_RE.match(raw))


class _ObjectPairs(list):
    """Marker list for ``json.loads(object_pairs_hook=...)`` pairs.

    A plain list would be indistinguishable from a real JSON array like
    ``[]`` or ``[0.3]``; wrapping the hook output lets the parser reject
    arrays as non-object values (and warn) as #1532 requires (#2518).
    """


def _parse_category_thresholds() -> dict | None:
    """Parse REVIEW_CATEGORY_THRESHOLDS env var as JSON mapping category->threshold.

    Example: '{"style": 0.3, "formatting": 0.3, "correctness": 0.5, "security": 0.5}'
    Returns None if not set or empty. Individual invalid entries are
    skipped with a warning (fail-closed per entry): one mistyped key
    must not silently discard every valid threshold (#948).
    """
    raw = os.environ.get("REVIEW_CATEGORY_THRESHOLDS")
    if not raw or not raw.strip():
        return None
    try:
        # #2514: object_pairs_hook keeps duplicate exact keys so they
        # follow the same higher-threshold rule .env.example documents
        # for case/whitespace variants, instead of json.loads' last-wins
        # silently lowering the gate.
        parsed = json.loads(raw, object_pairs_hook=_ObjectPairs)
        if not isinstance(parsed, _ObjectPairs):
            logging.getLogger(__name__).warning(
                "REVIEW_CATEGORY_THRESHOLDS: ignoring non-object JSON value "
                "(expected a mapping of category -> threshold)"
            )
            return None
        thresholds: dict[str, float] = {}
        for pair in parsed:
            if not isinstance(pair, tuple) or len(pair) != 2:
                logging.getLogger(__name__).warning(
                    "REVIEW_CATEGORY_THRESHOLDS: ignoring non-object JSON value "
                    "(expected a mapping of category -> threshold)"
                )
                return None
            k, v = pair
            # Skip (loudly) any entry that is not a real number in
            # [0, 1] — booleans (#370), strings, out-of-range numbers —
            # rather than discarding the whole mapping (#948).
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not (0 <= v <= 1)
            ):
                logging.getLogger(__name__).warning(
                    "REVIEW_CATEGORY_THRESHOLDS: skipping invalid entry %r=%r "
                    "(must be a number in [0, 1])",
                    k,
                    v,
                )
                continue
            key = str(k)
            value = float(v)
            thresholds[key] = (
                max(thresholds[key], value) if key in thresholds else value
            )
        return thresholds or None
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        # Deeply nested JSON raises RecursionError (a RuntimeError, not
        # a ValueError) out of json.loads; treat it like invalid JSON so
        # Settings.from_env() and the worker's clean-error guard behave
        # as documented (#2065). Warn rather than silently discarding
        # every configured threshold on a syntax typo (#1532).
        logging.getLogger(__name__).warning(
            "REVIEW_CATEGORY_THRESHOLDS: ignoring invalid JSON (%s)", exc
        )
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
    """Float env var with the variable NAMED in the error (#93).

    A blank-but-set value (``REVIEW_TIMEOUT_S=``) is treated as unset and
    falls back to the default (#576), matching every other knob
    (string knobs use ``or``, booleans/containers treat blank as unset).
    Non-blank garbage still raises the named ValueError.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    if not (
        is_strict_decimal(raw)
        # inf/nan stay accepted here: Settings.__post_init__ refuses
        # non-finite values with the field-named "must be finite" error.
        or raw.strip().lower()
        in (
            "inf",
            "+inf",
            "-inf",
            "infinity",
            "+infinity",
            "-infinity",
            "nan",
            "+nan",
            "-nan",
        )
    ):
        # #1274: strict ASCII decimal spelling only — float() accepts
        # underscores, "+", padding and non-ASCII digits.
        raise ValueError(f"{name} must be a number, got {raw!r}")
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
    # NOTE: the nous and nvidia entries below are disabled — their keys are
    # NOT active provider keys; do not advertise them as usable in docs
    # (.env.example / README) until the RouteSpec is re-enabled (#466).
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
            "z-ai/glm-5.3:free",
            # "baidu/ernie-5.5-flash-preview:free",
        ],
        "OPENROUTER_API_KEY",
        (),  # all OpenRouter providers eligible; blended-rate cap picks the cheapest
    ),
    RouteSpec(
        "crowllm",
        "https://crowllm.com/v1",
        "muse-ember-1-1:free",
        "CROWLLM_API_KEY",
    ),
    RouteSpec(
        "kilo",
        "https://ai-gateway.kilo.ai/api/v1",
        "kilo-auto/free",
        "",  # keyless endpoint — always in the chain, no key required
    ),
    # RouteSpec(
    #     "nvidia",
    #     "https://integrate.api.nvidia.com/v1",
    #     "z-ai/glm-5.3-flash",
    #     "NVIDIA_API_KEY",
    # ),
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
# Local model base URL. Override with REVIEW_LOCAL_BASE_URL env var.
# Defaults to localhost:8080/v1 (the vLLM/llama.cpp convention). Ollama's
# default port is 11434, so Ollama users should point REVIEW_LOCAL_BASE_URL
# at http://localhost:11434/v1 (or run `ollama serve --port 8080`). Can be
# set to any OpenAI-compatible endpoint.
# Local fallback route: an operator-hosted OpenAI-compatible endpoint
# (Ollama/vLLM/llama.cpp/a local gateway). When LOCAL_API_KEY is set, the
# local route is appended AFTER every cloud route in the chain, so a run
# falls back to it only when OpenRouter/CrowLLM/Kilo (and any other keyed route)
# fail — it never shadows a working cloud route. Override the endpoint
# with REVIEW_LOCAL_BASE_URL and the model with REVIEW_MODEL (default
# "auto", which such gateways commonly accept as "route me").
DEFAULT_LOCAL_BASE_URL = "http://localhost:8080/v1"
# Set REVIEW_LOCAL_FALLBACK=0|false|off|no to opt out; any other value
# (including unset) keeps the fallback on. Parsing is exact-match on the
# lowered/stripped value so typos fail toward the documented behavior.
_LOCAL_FALLBACK_DISABLED = frozenset({"0", "false", "off", "no"})
# Local route retry: exponential backoff, enabled by default, at most 5
# attempts. Set REVIEW_LOCAL_RETRY=0|false|off|no to disable retries (one
# attempt) and REVIEW_LOCAL_RETRY_ATTEMPTS to change the attempt count.
DEFAULT_LOCAL_RETRY_ATTEMPTS = 5
MAX_LOCAL_RETRY_ATTEMPTS = 20


def _env_switch(name: str, default: bool) -> bool:
    """Boolean env switch; 0/false/off/no disables, unset keeps default."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in _LOCAL_FALLBACK_DISABLED


_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _env_bool(name: str, default: bool) -> bool:
    """Strict boolean env var with the variable NAMED in the error (#288).

    Whitespace-padded values (' true') used to compare unequal and silently
    disable features, and typos/unrecognised spellings were silently False.
    Strip and accept the common true/false spellings; anything else raises
    a named ValueError so misconfiguration fails loudly at startup.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean (true/false), got {raw!r}")


def _env_positive_int(name: str, default: int) -> int:
    """Positive integer env var with the variable NAMED in the error."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    stripped = raw.strip()
    # Strict ASCII decimal only (#2138, #1252): int() would otherwise
    # accept ``1_0``/``+5``/non-ASCII digits and silently change the
    # configured count.
    if not (stripped.isascii() and stripped.isdecimal()):
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    try:
        value = int(stripped)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be a positive integer, got {bounded_repr(raw)}"
        ) from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _validate_base_url(value: str, env_name: str) -> str:
    """One named refusal for a non-empty operator base URL (#1334).

    ``value`` arrives stripped and is already known non-empty by the
    caller (the empty/whitespace local case takes the default). Require
    an ``http``/``https`` scheme and a netloc via ``urlsplit`` — the
    OpenAI client's endpoints are HTTP APIs, so anything else
    (scheme-less garbage, ``ftp://``, a bare host) would only fail
    per-RPC downstream instead of once at startup. Whitespace inside the
    value is refused too: ``urlsplit`` tolerates it in the netloc but
    the SDK does not.
    """
    # #1368: malformed IPv6 brackets make urlsplit itself raise a raw
    # "Invalid IPv6 URL" (unnamed), and an out-of-range/non-numeric port
    # was never read (parts.port) so it passed startup validation and
    # died per-RPC downstream. Both are named refusals here.
    try:
        parts = urlsplit(value)
        port = parts.port  # noqa: F841 — property raises on invalid port
    except ValueError as exc:
        raise ValueError(
            f"{env_name} must be an http(s) URL with a valid host and port, "
            f"got {value!r}"
        ) from exc
    # ``netloc`` alone is truthy for a host-less URL like ``http://:8080``,
    # so require ``hostname`` too (#2212).
    if (
        parts.scheme not in ("http", "https")
        or not parts.netloc
        or not parts.hostname
        or any(c.isspace() for c in value)
    ):
        raise ValueError(
            f"{env_name} must be an http(s) URL with a host, got {value!r}"
        )
    # #3187 / #1360: a query or fragment would swallow every appended
    # API path (e.g. .../v1?api=1chat/completions). GitLab twin rejects both.
    if parts.query or parts.fragment:
        raise ValueError(
            f"{env_name} must be an http(s) URL without query or fragment, "
            f"got {value!r}"
        )
    # #1502: plain http to a non-loopback host sends the API key and the
    # prompt in cleartext on the legacy SDK path. The budgeted path already
    # refuses such routes; refuse them here too, allowing loopback and the
    # documented Docker host gateway (host.docker.internal).
    if parts.scheme == "http" and not _is_loopback_host(parts.hostname):
        raise ValueError(
            f"{env_name} must use https for non-loopback hosts "
            f"(plain http leaks the API key and prompt), got {value!r}"
        )
    return value


def _is_loopback_host(hostname: str | None) -> bool:
    """True for localhost/loopback and the documented Docker host gateway."""
    if not hostname:
        return False
    host = hostname.lower()
    if host in ("localhost", "host.docker.internal"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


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
        stripped = spec.model.strip()
        return (stripped,) if stripped else ()
    return tuple(
        dict.fromkeys(str(m).strip() for m in spec.model if str(m or "").strip())
    )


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
    # #817: endpoint spellings are equivalent (trailing slash, default
    # port, host/scheme casing); compare canonicalized URLs so a variant
    # still inherits its own route's candidate instead of the chain head.
    target = normalize_base_url(base_url)
    spec = next((s for s in ROUTES if normalize_base_url(s.base_url) == target), None)
    models = (
        _models_of(spec)
        if spec is not None
        else (_models_of(ROUTES[0]) if ROUTES else ())
    )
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


def _local_fallback_enabled() -> bool:
    """Whether the local route may trail the cloud chain as a fallback.

    On unless REVIEW_LOCAL_FALLBACK explicitly disables it (0/false/
    off/no). Read at resolution time (not import) so env/.env changes
    in tests and long-lived processes are honored.
    """
    raw = os.environ.get("REVIEW_LOCAL_FALLBACK", "").strip().lower()
    return raw not in _LOCAL_FALLBACK_DISABLED


def _local_route(model: str | None = None) -> Route | None:
    """The documented local route, when LOCAL_API_KEY is set.

    The local endpoint is operator-hosted (Ollama/vLLM/llama.cpp on the
    reviewer's own machine or Docker host), so its model ids are not in
    the Hermes set and cannot be: LOCAL_API_KEY + REVIEW_LOCAL_BASE_URL
    (default DEFAULT_LOCAL_BASE_URL) name the endpoint, and REVIEW_MODEL
    names whatever model it serves ("auto" when unpinned). Without the
    key there is no local route — a keyless local pin is refused loudly
    rather than silently billed to a cloud provider.
    """
    if model is not None and not isinstance(model, str):
        return None
    api_key = os.environ.get("LOCAL_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.environ.get("REVIEW_LOCAL_BASE_URL", "").strip()
    if base_url:
        _validate_base_url(base_url, "REVIEW_LOCAL_BASE_URL")
    else:
        base_url = DEFAULT_LOCAL_BASE_URL
    return Route(
        provider="local",
        base_url=base_url,
        models=((model or "auto").strip() or "auto",),
        api_key=api_key,
    )


def _keyed_routes() -> list[Route]:
    """Every ROUTES entry usable without an operator key — the usable chain.

    A keyed entry appears only when its key env var is set; a keyless
    entry (``key_env=""``) always appears, carrying an empty key.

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
                f"ROUTES entry {spec.provider}@{spec.base_url} lists no models"
            )
        api_key = os.environ.get(spec.key_env, "").strip() if spec.key_env else ""
        if spec.key_env and not api_key:
            continue
        if len(models) > 1 and providers.is_openrouter(spec.base_url):
            keyed.append(
                Route(
                    provider=spec.provider,
                    base_url=spec.base_url,
                    models=models,
                    api_key=api_key,
                    allowed_providers=spec.allowed_providers,
                )
            )
        else:
            keyed.extend(
                Route(
                    provider=spec.provider,
                    base_url=spec.base_url,
                    models=(m,),
                    api_key=api_key,
                    allowed_providers=spec.allowed_providers,
                )
                for m in models
            )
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

    if model is not None and not isinstance(model, str):
        all_models = [m for s in ROUTES for m in _models_of(s)]
        raise ValueError(
            f"REVIEW_MODEL={bounded_repr(model)} is not in the Hermes model set "
            f"({', '.join(all_models)}). Add it to ROUTES in "
            f"engine/config.py and to ~/.hermes/config.yaml first."
        )

    if base_url:
        _validate_base_url(base_url, "REVIEW_BASE_URL")
        # Explicit single-route override. The key comes from REVIEW_API_KEY
        # or from a keyed route serving this exact endpoint; never from a
        # different route (#174) — presenting NVIDIA/OpenRouter/first-keyed
        # credentials to an operator-typed host leaks the key on a typo or
        # hostile URL.
        key = (api_key or "").strip()
        if not key:
            match = next((r for r in keyed if r.base_url == base_url), None)
            key = match.api_key if match else ""
        # #728: never return an explicit route with an empty key — the
        # client substitutes "missing-key" and sends a doomed
        # unauthenticated RPC, surfacing a provider 401 instead of a
        # named startup error. Every other path refuses keyless; keep an
        # endpoint that is keyless by design in ROUTES (key_env="")
        # usable through the hatch.
        keyless_by_design = any(
            spec.key_env == "" and spec.base_url == base_url for spec in ROUTES
        )
        if not key and not keyless_by_design:
            raise ValueError(
                "REVIEW_BASE_URL is set but no API key is configured for the "
                "explicit route — set REVIEW_API_KEY in the project .env "
                "(or the matching provider key)."
            )
        resolved_model = (model or "").strip() or _hatch_default_model(base_url)
        # #2064/#496: a hatch to a known host must carry that provider's
        # label — budgeted pricing (direct_cost_bounds), request
        # temperature, send/recovery identity and spend attestation all
        # dispatch on the provider name, so labelling a known host
        # "explicit" blocked every budgeted job on the hatch with
        # UnpriceableRoute before any send. Unknown hosts stay
        # "explicit" (fail-closed).
        from . import providers  # local: config stays importable without it

        provider = providers.provider_for_explicit_route(base_url)
        return (
            Route(
                provider=provider,
                base_url=base_url,
                models=(resolved_model,),
                api_key=key,
            ),
        )

    if model:
        entry = next((s for s in ROUTES if model in _models_of(s)), None)
        if entry is None:
            # Local escape: an operator-hosted endpoint names its own
            # models, which are deliberately outside the Hermes set.
            # LOCAL_API_KEY + REVIEW_MODEL=auto (or any local model id)
            # selects that route; without the key the pin still refuses.
            # #815: an explicit non-Hermes pin resolves to local ALONE —
            # appending cloud routes let a local 404 (e.g. a typo'd
            # model) silently fall through and bill a cloud provider.
            local = _local_route(model)
            if local is not None:
                return (local,)
            all_models = [m for s in ROUTES for m in _models_of(s)]
            raise ValueError(
                f"REVIEW_MODEL={bounded_repr(model)} is not in the Hermes model set "
                f"({', '.join(all_models)}). Add it to ROUTES in "
                f"engine/config.py and to ~/.hermes/config.yaml first."
            )
        keyed_match = next((r for r in keyed if model in r.models), None)
        if keyed_match is None:
            # A key_env="" entry is keyless by design (and keyed_match is
            # None only for a keyed entry) — name the env var to set.
            raise ValueError(
                f"REVIEW_MODEL={bounded_repr(model)} is in the Hermes set but its key env var "
                f"({entry.key_env}) is not set in the project .env — refusing to run keyless."
            )
        rest = [r for r in keyed if r is not keyed_match]
        pinned = [keyed_match, *rest]
        if _local_fallback_enabled():
            local = _local_route()
            if local is not None:
                pinned.append(local)
        return tuple(pinned)

    if not keyed:
        local = _local_route()
        if local is not None:
            return (local,)
        raise ValueError(
            "no route in the Hermes model set has a key — set one of "
            + ", ".join(
                sorted({s.key_env for s in ROUTES if s.key_env} | {"LOCAL_API_KEY"})
            )
            + " in the project .env"
        )
    # Local fallback (#local-fallback): with LOCAL_API_KEY configured, the
    # operator-hosted endpoint trails the whole cloud chain — reached only
    # when every keyed cloud route fails. It is never primary, never
    # promoted by REVIEW_MODEL selection above, and REVIEW_MODEL naming a
    # local model still resolves *to* it via the local escape. Opt out
    # with REVIEW_LOCAL_FALLBACK=0|false|off|no.
    chain = list(keyed)
    if _local_fallback_enabled():
        local = _local_route()
        if local is not None:
            chain.append(local)
    return tuple(chain)


def log_file(role: str) -> Path:
    """Where ``role`` ("worker"/"server") writes its log file.

    Anchored beside ``REVIEW_DELIVERY_DB`` — the ledger already names the
    deployment's data dir, so the logs need no second knob; ``data/`` is
    gitignored. Both processes log here because a review that blocks in
    the worker is only explicable next to the delivery the server took.
    """
    db = Path(
        os.environ.get("REVIEW_DELIVERY_DB", "data/delivery.sqlite3")
    ).expanduser()
    return db.parent / "logs" / f"{role}.log"


def configure_logging(log_to: Path | None = None) -> None:
    """Configure root logging once for a long-lived entrypoint (#386).

    Shared by the server and worker mains so the two processes cannot
    drift: without this the worker's INFO logs hit the WARNING default
    and are silently dropped. basicConfig is a no-op if the root
    logger already has handlers (e.g. under a test harness).

    ``log_to`` adds a rotating file handler alongside stderr. stdout
    alone lost the 10:33 blocked-review traceback when the process was
    started from a terminal that later closed; the file survives.
    """
    handlers = None
    if log_to is not None:
        try:
            log_to.parent.mkdir(parents=True, exist_ok=True)
            handlers = [
                logging.StreamHandler(),
                logging.handlers.RotatingFileHandler(
                    log_to, maxBytes=5 * 1024 * 1024, backupCount=3
                ),
            ]
        except OSError:
            # #1746: a broken log path (parent component is a file, the
            # target is a directory, logs/ exists as a regular file)
            # must never kill worker/server intake at boot. Fall back
            # to stderr-only — the no-log_to behavior — and let the
            # entry point proceed degraded.
            handlers = None
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=handlers,
    )


def _install_dotenv_path() -> Path:
    """The .env beside the engine package — the Pascal install dir.

    The local CLIs run with cwd = the tree under review, so their
    .env must anchor here, never to the cwd tree: a tracked,
    tree-supplied .env setting REVIEW_BASE_URL redirected the
    prompt (and attached the operator's real key) to a tree-chosen
    endpoint (#809).
    """
    return Path(__file__).resolve().parent.parent / ".env"


def _dotenv_unescape_double_quoted(value: str) -> str:
    """Decode the backslash escapes dotenv allows in double-quoted values."""
    escapes = {
        "n": "\n",
        "t": "\t",
        "r": "\r",
        "\\": "\\",
        '"': '"',
        "'": "'",
    }
    out: list[str] = []
    i = 0
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value) and value[i + 1] in escapes:
            out.append(escapes[value[i + 1]])
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _dotenv_closing_quote_index(text: str, quote: str) -> int | None:
    """Index of the closing `quote` in a stripped line, or None.

    The closing line of a multiline quoted value may carry a trailing
    `# comment` (mirroring the single-line path at #181), so locate the
    quote instead of requiring it to be the last character. Candidates
    are scanned left-to-right and the first workable one wins (Pascal
    review of #3185): committing to a single `find`/`rfind` result made
    `it's fine'` close on the apostrophe's tail (never closing) and
    made `end" # he said "hi"` swallow the whole comment into the
    value. A double-quote candidate only counts when the backslash run
    immediately before it has even length (parity rule of the old
    `_dotenv_ends_with_quote`); the text after it must be empty,
    whitespace or a `#` comment.
    """
    start = 0
    while True:
        close = text.find(quote, start)
        if close == -1:
            return None
        start = close + 1
        if quote == '"':
            i = close - 1
            backslashes = 0
            while i >= 0 and text[i] == "\\":
                backslashes += 1
                i -= 1
            if backslashes % 2:
                continue
        if close + 1 < len(text) and not text[close + 1 :].lstrip().startswith("#"):
            continue
        return close


def load_dotenv(path: str | Path = ".env", *, install_dir: bool = False) -> None:
    """Load KEY=VALUE lines from .env into os.environ.

    Real environment variables always take precedence — including
    REVIEW_BASE_URL, the documented escape hatch deployments inject
    via the container/compose environment. A stale .env must never
    silently override it (#50). Code-level defaults are unaffected:
    unset keys simply fall through to them at resolution time.

    install_dir=True reads the .env beside the engine package (the
    Pascal install) instead of the cwd-relative path — the local
    CLIs' anchor (#809); the production worker/server keep the
    cwd-relative default (their cwd is operator-controlled).
    """
    p = _install_dotenv_path() if install_dir else Path(path)
    # is_file (not exists): a directory path passed by mistake no-ops
    # like a missing file instead of raising IsADirectoryError (#451).
    if not p.is_file():
        return
    # An existing-but-unreadable .env (chmod 000, ACL-denied, EIO)
    # must not escape as a raw PermissionError/OSError: every caller
    # invokes load_dotenv unguarded at startup, so one unreadable
    # file would traceback every entrypoint (#1693). No-op with a
    # warning, matching the missing-file/directory posture above;
    # real vars still take precedence and unset keys fall through.
    try:
        raw_bytes = p.read_bytes()
    except OSError:
        # An existing-but-unreadable .env (chmod 000, ACL-denied, EIO)
        # must not escape as a raw PermissionError/OSError: every caller
        # invokes load_dotenv unguarded at startup, so one unreadable
        # file would traceback every entrypoint (#1693).
        logging.getLogger(__name__).warning(
            "could not read .env at %s; starting without it", p
        )
        return
    # Decode one line at a time (#727): a single non-UTF-8 byte must not
    # abort every key after it (or crash-loop startup like #1935). Lines
    # are split on bytes at "\n" (#1814: str.splitlines() also breaks on
    # \x0b/\x0c/\x85/\u2028/\u2029, truncating values and turning suffixes
    # into separate env keys). Translate CRLF and classic-Mac CR-only
    # endings to "\n" first, matching the universal-newline read this
    # replaced (#727 review). utf-8-sig strips a leading BOM (#345) from
    # the first line.
    normalized = raw_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    decoded_lines: list[tuple[int, str | None]] = []
    # Keys that came from the real process environment before this file
    # (or an earlier load) was read: those keep precedence (#50). For
    # every other key, the LAST definition inside the file wins (#578):
    # appending a corrected line at the bottom of .env is the natural
    # operator edit, and shell sourcing / python-dotenv both use
    # last-wins within one file. setdefault for every line silently kept
    # the stale first value for the whole process lifetime.
    inherited = set(os.environ)
    for lineno, raw_line in enumerate(normalized.split(b"\n"), start=1):
        try:
            decoded_lines.append(
                (lineno, raw_line.decode("utf-8-sig" if lineno == 1 else "utf-8"))
            )
        except UnicodeDecodeError:
            logging.getLogger(__name__).warning(
                "could not read .env line %d at %s; skipping it", lineno, p
            )
            decoded_lines.append((lineno, None))
    idx = 0
    while idx < len(decoded_lines):
        lineno, raw = decoded_lines[idx]
        idx += 1
        if raw is None:
            continue
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        # #1350: accept the common shell spelling `export KEY=value` —
        # the parser used to store it under the literal key
        # "export KEY", silently ignoring the operator's setting. Only
        # the `export` keyword followed by whitespace is stripped.
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        # #181: accept shell-style `export KEY=VALUE` lines.
        if key.startswith("export") and len(key) > 6 and key[6].isspace():
            key = key[6:].strip()
        if not key:
            # Empty-key junk (`=orphan`): same class as the blank/
            # comment lines skipped above. setdefault("", ...) would
            # raise OSError from putenv and abort the rest of the
            # file (#451).
            continue
        value = value.strip()
        # #181: strip an inline ` # comment` from unquoted values (the
        # comment marker must follow whitespace, so a URL fragment or
        # value like `a#b` is untouched). Quoted values keep their
        # content and may also carry a trailing comment.
        quoted = False
        if value[:1] in ('"', "'"):
            quote_char = value[0]
            close = value.find(quote_char, 1)
            if close != -1:
                rest = value[close + 1 :].strip()
                if rest == "" or rest.startswith("#"):
                    value = value[1:close]
                    quoted = True
        if not quoted:
            comment = re.search(r"\s+#", value)
            if comment is not None:
                value = value[: comment.start()].rstrip()
        # Strip only a matched pair of surrounding quotes (#984):
        # .strip('"').strip("'") independently ate trailing/leading
        # quotes of partially-quoted values like
        # REVIEW_VERIFY_EXEC_CMD="pytest -k 'slow'" -> unbalanced.
        # An opening quote with no closing quote on the same line starts
        # a multiline quoted value (#1533): keep consuming lines until the
        # matching close, joining with newlines instead of silently
        # truncating at the first newline and keeping the stray quote.
        if (
            not quoted
            and value[:1] in ('"', "'")
            and not (len(value) >= 2 and value[-1] == value[0])
        ):
            quote = value[0]
            extra: list[str] = []
            closed = False
            # Rewind point (#1533 Pascal review): an unterminated quoted
            # value must only skip its opening line, not swallow every
            # later KEY=VALUE line in the file.
            resume = idx
            while idx < len(decoded_lines):
                _, next_raw = decoded_lines[idx]
                idx += 1
                if next_raw is None:
                    continue
                next_stripped = next_raw.strip()
                close = _dotenv_closing_quote_index(next_stripped, quote)
                if close is not None:
                    # Keep leading indentation on the closing line; only
                    # the closing quote, trailing whitespace and a `#
                    # comment` after it go.
                    lead = len(next_raw) - len(next_raw.lstrip())
                    extra.append(next_raw[: lead + close])
                    closed = True
                    break
                extra.append(next_raw)
            if not closed:
                idx = resume
                logging.getLogger(__name__).warning(
                    "unterminated quoted .env value for %s at line %d; skipping it",
                    key,
                    lineno,
                )
                continue
            inner = "\n".join([value[1:]] + extra)
            value = _dotenv_unescape_double_quoted(inner) if quote == '"' else inner
        elif (
            not quoted
            and len(value) >= 2
            and value[0] == value[-1]
            and value[0] in "\"'"
        ):
            # #181: skip when the outer quotes were already removed above,
            # so KEY="'abc'" keeps its inner quotes.
            # Single-line values keep their historical semantics: no
            # backslash unescaping, so KEY="C:\\new" stays literal
            # (#1533 Pascal review). Unescaping is multiline-only.
            value = value[1:-1]
        if "\x00" in key or "\x00" in value:
            # os.environ cannot hold NUL (#727): skip the corrupt line
            # instead of letting putenv raise ValueError and lose every
            # later key.
            logging.getLogger(__name__).warning(
                "could not read .env line %d at %s; skipping it", lineno, p
            )
            continue
        if key in inherited:
            os.environ.setdefault(key, value)
        else:
            os.environ[key] = value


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
    reasoning: str | None = None  # low|medium|high|none; None = provider default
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
    max_comments: int | None = (
        None  # per-repo cap from .pascal/review.toml; None = uncapped
    )
    # Local route retry policy: exponential backoff with a configurable
    # switch and attempt count (default enabled, 5 attempts).
    local_retry_enabled: bool = True
    local_retry_attempts: int = DEFAULT_LOCAL_RETRY_ATTEMPTS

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
        # Finite is not sane (#1241): negative/zero timeouts and
        # rates silently reprogram deadlines/budget, and a
        # min_confidence outside [0, 1] can never pass the gate (or
        # disables it). Same refusal posture as the repo-config path,
        # which range-checks min_confidence to [0, 1].
        bounds = (
            ("min_confidence", 0.0, 1.0),
            ("timeout_s", 0.0, 86400.0, True),  # > 0, at most one day
            # #1596: a finite-but-absurd ceiling (1e308) silently
            # disables the price guardrail or wedges the batch poll
            # deadline for ~10^300 years; cap both at sane magnitudes.
            ("max_blended_rate", 0.0, 1000.0),  # $/Mtok, <= $1000/Mtok
            ("batch_wait_s", 0.0, 604800.0),  # at most seven days
        )
        for entry in bounds:
            name, low, high = entry[0], entry[1], entry[2]
            exclusive = len(entry) > 3
            value = getattr(self, name)
            if (value <= low if exclusive else value < low) or (
                high is not None and value > high
            ):
                msg = (
                    f"{name} must be in ({low}, {high}]"
                    if exclusive and high is not None
                    else f"{name} must be in ({low}, +inf)"
                    if exclusive
                    else f"{name} must be in [{low}, {high}]"
                    if high is not None
                    else f"{name} must be >= {low}"
                )
                raise ValueError(f"{name} must be finite and sane: {msg}")
        if self.category_thresholds is not None:
            if not isinstance(self.category_thresholds, dict):
                raise ValueError("category_thresholds must be a dict or None")
            normalized_thresholds: dict[str, float] = {}
            for cat, thresh in self.category_thresholds.items():
                if not isinstance(cat, str) or not cat.strip():
                    raise ValueError(
                        f"category_thresholds keys must be non-empty strings, "
                        f"got {bounded_repr(cat)}"
                    )
                # float(10**400) raises OverflowError, not ValueError
                # (#1348, #477/#608 shape) — guard the conversion the
                # same way the numeric-fields loop above does.
                try:
                    finite = (
                        isinstance(thresh, (int, float))
                        and not isinstance(thresh, bool)
                        and math.isfinite(float(thresh))
                    )
                except (TypeError, OverflowError):
                    finite = False
                if not finite or not 0.0 <= thresh <= 1.0:
                    raise ValueError(
                        f"category_thresholds[{bounded_repr(cat)}] must be a finite "
                        f"number in [0, 1], got "
                        f"{bounded_repr(thresh, limit=40, fallback='<unrepresentable value>')}"
                    )
                try:
                    key = str(cat).strip().lower()
                except (ValueError, RecursionError):
                    raise ValueError(
                        f"category_thresholds[{bounded_repr(cat)}] key cannot "
                        f"be normalized to text"
                    ) from None
                # If spellings collide, retain the stricter threshold.
                normalized_thresholds[key] = max(
                    normalized_thresholds.get(key, 0), thresh
                )
            object.__setattr__(self, "category_thresholds", normalized_thresholds)
        # #1472: direct construction / dataclasses.replace bypassed the
        # env path's defensive parsing, letting a non-str base_url/model/
        # api_key or truthy "false" bool field through silently. Validate
        # and strip the string identity fields; api_key may be empty for
        # a keyless route (Kilo) but must still be a str.
        for name in ("base_url", "model", "api_key"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a string")
            stripped = value.strip()
            if name != "api_key" and not stripped:
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, stripped)
        for name in ("allow_nits", "repo_context", "verify"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        if self.max_comments is not None and (
            isinstance(self.max_comments, bool)
            or not isinstance(self.max_comments, int)
            or self.max_comments <= 0
        ):
            raise ValueError("max_comments must be a positive integer or None")
        if not isinstance(self.local_retry_enabled, bool):
            raise ValueError("local_retry_enabled must be a bool")
        if (
            isinstance(self.local_retry_attempts, bool)
            or not isinstance(self.local_retry_attempts, int)
            or not 1 <= self.local_retry_attempts <= MAX_LOCAL_RETRY_ATTEMPTS
        ):
            raise ValueError(
                "local_retry_attempts must be an integer in "
                f"[1, {MAX_LOCAL_RETRY_ATTEMPTS}]"
            )
        # Experts mode needs >= 2 distinct specialists for the agreement
        # gate to ever pass an attributed finding. Normalize case/
        # whitespace and validate membership here (#1013): unknown or
        # mis-cased names stored verbatim would be intersected away
        # case-sensitively downstream, silently substituting the
        # default trio (different prompts, up to 3x billed passes).
        from .prompt import EXPERT_SYSTEMS  # local: config stays importable without it

        deduped = (
            tuple(
                dict.fromkeys(
                    c.strip().lower()
                    for c in self.expert_categories
                    if isinstance(c, str) and c.strip()
                )
            )
            if isinstance(self.expert_categories, (tuple, list))
            else ()
        )
        unknown = [c for c in deduped if c not in EXPERT_SYSTEMS]
        if unknown:
            raise ValueError(
                f"unknown expert_categories {unknown!r}: expected subset of "
                f"{sorted(EXPERT_SYSTEMS)}"
            )
        if len(deduped) < 2:
            raise ValueError("expert_categories must name at least two specialists")
        object.__setattr__(self, "expert_categories", deduped)
        if self.reasoning is not None:
            if not isinstance(self.reasoning, str) or not self.reasoning.strip():
                raise ValueError("reasoning must be a non-empty string or None")
            stripped = self.reasoning.strip()
            # #1597: enforce the documented vocabulary so garbage
            # (REVIEW_REASONING=banana) fails fast at startup instead
            # of being forwarded verbatim as the provider effort.
            # "none" stays valid: providers.py special-cases it as the
            # reasoning-disabled sentinel (pinned-route temperature).
            if stripped not in ("low", "medium", "high", "none"):
                raise ValueError(
                    "reasoning must be 'low', 'medium', 'high', or 'none' "
                    "(or None for the provider default)"
                )
            object.__setattr__(self, "reasoning", stripped)
        if self.verify_exec_cmd is not None and (
            not isinstance(self.verify_exec_cmd, str)
            or not self.verify_exec_cmd.strip()
            or len(self.verify_exec_cmd) > 500
        ):
            raise ValueError(
                "verify_exec_cmd must be a non-empty string of at most 500 chars or None"
            )
        if (
            not isinstance(self.pass_mode, str)
            or self.pass_mode not in KNOWN_PASS_MODES
        ):
            raise ValueError(
                f"unknown pass_mode {bounded_repr(self.pass_mode)}: expected one of "
                f"{sorted(KNOWN_PASS_MODES)}"
            )
        if (
            not isinstance(self.prompt_version, str)
            or self.prompt_version not in KNOWN_PROMPT_VERSIONS
        ):
            raise ValueError(
                f"unknown prompt_version {bounded_repr(self.prompt_version)}: expected one of "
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
        local_retry_enabled: bool | None = None,
        local_retry_attempts: int | None = None,
        dotenv_install_dir: bool = False,
        default_prompt_version: str = "v6",
    ) -> "Settings":
        load_dotenv(install_dir=dotenv_install_dir)
        if model is None or isinstance(model, str):
            requested_model = (
                (model or "").strip()
                or os.environ.get("REVIEW_MODEL", "").strip()
                or None
            )
        else:
            requested_model = model
        routes = _resolve_routes(
            model=requested_model,
            base_url=(os.environ.get("REVIEW_BASE_URL", "").strip() or None),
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
                else _env_bool("REVIEW_ALLOW_NITS", False)
            ),
            reasoning=(
                reasoning.strip()
                if isinstance(reasoning, str) and reasoning.strip()
                else reasoning
                if reasoning is not None
                else (os.environ.get("REVIEW_REASONING", "").strip() or None)
            ),
            timeout_s=(
                timeout_s
                if timeout_s is not None
                else _env_float("REVIEW_TIMEOUT_S", 1200.0)
            ),
            routes=routes,
            max_blended_rate=(
                max_blended_rate
                if max_blended_rate is not None
                else _env_float("REVIEW_MAX_BLENDED_RATE", DEFAULT_MAX_BLENDED_RATE)
            ),
            batch_wait_s=(
                batch_wait_s
                if batch_wait_s is not None
                else _env_float("REVIEW_BATCH_WAIT_S", 1800.0)
            ),
            repo_context=_env_bool("REVIEW_REPO_CONTEXT", False),
            verify=_env_bool("REVIEW_VERIFY", False),
            verify_exec_cmd=(
                os.environ.get("REVIEW_VERIFY_EXEC_CMD", "").strip() or None
            ),
            prompt_version=os.environ.get("REVIEW_PROMPT_VERSION", "").strip()
            or default_prompt_version,
            pass_mode=os.environ.get("REVIEW_PASS_MODE", "").strip() or "single",
            expert_categories=_parse_expert_categories(),
            category_thresholds=_parse_category_thresholds(),
            local_retry_enabled=(
                local_retry_enabled
                if local_retry_enabled is not None
                else _env_switch("REVIEW_LOCAL_RETRY", True)
            ),
            local_retry_attempts=(
                local_retry_attempts
                if local_retry_attempts is not None
                else _env_positive_int(
                    "REVIEW_LOCAL_RETRY_ATTEMPTS", DEFAULT_LOCAL_RETRY_ATTEMPTS
                )
            ),
        )
