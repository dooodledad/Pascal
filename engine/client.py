"""LLM call with an on-disk response cache and rate-limit retry.

The cache (engine/cache.py) keys answers by
sha1(model + prompt_version + reasoning + messages). Iterating on the
gate (min_confidence, allow_nits) or dedupe needs zero new API calls;
bumping PROMPT_VERSION or changing the model invalidates the cache
automatically. The key carries the model id, so a route that answered is
cached under its own model and a fallback answer is never filed under the
primary's id — for a route group, under the member that actually answered.

Fallback: settings.routes is the Hermes-conformant chain (engine.config.ROUTES
mirrors ~/.hermes/config.yaml). Routes are tried in order with the same retry
policy; only the route that answers is billed and cached. If every route is
exhausted the last error propagates — never silently re-served from a
different model's cache.

Provider selection: OpenRouter serves one model from many providers at
different prices, and its default routing does not pick the cheapest.
OpenRouter routes are therefore pinned to the cheapest provider from the
live catalog (engine/providers.py) via the request's ``provider`` field;
a pin that cannot be served fails the request and the route chain — not
an unpriced substitute provider — handles it. A route group (a route
listing several models and, optionally, restricted upstream providers)
selects its concrete model per call the same way: the cheapest eligible
endpoint across all candidates carries the RPC, with the answer cached
under that model.

The budgeted direct OpenAI path is limited to the exact `gpt-6-luna` RouteSpec.
It reserves against a conservative message-byte token bound and the pinned
published price schedule, then settles from response usage at full uncached
rates; unsupported endpoints/models fail closed.

Budgeted OpenRouter spend: the billed amount has two sources — the
completion response's own `usage.cost` (immediate, full precision) and
OpenRouter's generation record (independent, eventually consistent, the
same amount truncated to nine decimals). One helper owns the rule for
both, and the live call and the crash-recovery path share it. When the
two sources contradict each other the attestation is invalid and the
review is refused, but the spend still settles at the larger of the two
figures: a spend cap is a ceiling, so the ledger must never under-report
what was charged.

Batch: a ``:batch`` ref that wins the price ranking rides the
asynchronous Batch API (engine/batch.py) at ~50% per-token cost instead
of the synchronous endpoint, which 404s those refs. The transition is
per-call and price-driven — standard winner → sync RPC, batch winner →
submit/poll/file — with the same cap gate in front of both (an over-cap
batch is never submitted) and the same response cache behind both (a
retrieved batch answer is served at $0 by the member sweep ever after).
A batch still open when the wait budget expires falls through to the
next route like any other slow route; its claim is kept and the answer is
filed by reconcile() at the next chat() entry or ``python -m engine.batch``.

Cost cap: the blended rate of a priced candidate is checked against
Settings.max_blended_rate only when an RPC would actually be sent — after
the cache is consulted across EVERY group member (an already-paid answer
under any member bills $0 and dominates any priced RPC), because serving
a cached answer bills nothing and must never be discarded for today's
price. A known over-cap rate raises providers.OverBudgetError and the
route falls through; an unmeasurable price (catalog unreachable, no
eligible endpoint) degrades to an unpinned call — cost control is
best-effort where it cannot measure.

Retry: free-tier providers rate-limit aggressively and queue concurrent
requests by holding the connection open. The benchmark runs thousands of
calls, so transient failures (429/5xx/timeouts) are retried with
exponential backoff. Only successful responses are cached, so a retry
is never billed twice. Batch submissions are exempt from this retry
loop by design — a resubmit after an ambiguous failure is exactly the
duplicate the batch ledger exists to prevent (engine/batch.py).

A hard request timeout is mandatory, not defensive:
without it, a provider-side queue wedge blocks every worker thread in an
unbounded socket read — the run appears alive (0% CPU, no errors, no
output) while making zero progress, and only manual intervention breaks
it. The timeout lives on Settings (default 1200s, REVIEW_TIMEOUT_S
override) because it is a per-run property: medium-effort requests on
the largest real prompts were measured at 576.7s (14.2K-token prompt,
15.4K reasoning tokens), and higher effort levels take longer. A
timeout calibrated from a toy probe sits below real completion time and
converts every long request into timeout-retry churn.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import time
import uuid
from datetime import timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from email.utils import parsedate_to_datetime

from . import batch, cache, providers
from .budget import ReviewBudget, SpendAttemptUnsettled, SpendBreachError
from .config import Route, Settings
from .safe_repr import log_safe

logger = logging.getLogger(__name__)


def _safe_close(client, label: str) -> None:
    """Close a model client without letting a cleanup error replace the
    outcome (#422): closing cannot undo a settled or failed request."""
    try:
        client.close()
    except Exception as e:  # noqa: BLE001 — best-effort cleanup
        logger.warning("%s close failed (%s)", label, e)


MAX_ATTEMPTS = 6
# Hard cap on one SDK (httpx) completion response body (#1493). httpx
# transparently decompresses Content-Encoding: gzip, so a compressed
# response could expand far beyond its wire size before any JSON parse.
# Mirror the urllib surfaces' byte caps (16 MiB is generous for a
# completion with a 1500-char summary and findings) and enforce it on
# DECODED bytes.
MAX_SDK_RESPONSE_BYTES = 16 * 1024 * 1024


class _DeterministicRefusal(RuntimeError):
    """A refusal that resending the same request cannot fix (#995, #1542,
    #2417): the legacy retry loop re-raises it immediately and lets chat()
    fall through to the next route once instead of billing MAX_ATTEMPTS
    generations per route for an answer already known to be unusable.
    """


class _TruncatedCompletion(_DeterministicRefusal):
    """Deterministic finish_reason=length refusal (#995, #1542)."""


class _ResponseTooLarge(_DeterministicRefusal):
    """SDK response body exceeded the decoded-byte cap (#1493)."""


class _EmptyCompletion(_DeterministicRefusal):
    """Deterministic empty/whitespace completion refusal (#1539, #2417)."""


class _ResponseDecodeError(_DeterministicRefusal):
    """The provider sent a body that cannot be decoded (#1495).

    Resending the same request gets the same undecodable body, so it is
    deterministic and never retried.
    """


def _is_response_decode_error(exc: BaseException | None) -> bool:
    """Whether ``exc`` wraps an HTTP body decoding failure (#1495).

    The OpenAI SDK wraps httpx's DecodingError (lying Content-Encoding:
    gzip over an identity body) in APIConnectionError, which both the SDK
    and Pascal historically classified retryable (18 sends). Identify the
    decode error by class/module without importing httpx (the SDK may use
    httpx2 or classic httpx).
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        cls = type(current)
        if cls.__name__ in ("DecodingError", "ContentDecodingError"):
            top = cls.__module__.split(".", 1)[0]
            if top in ("httpx", "httpx2", "httpcore"):
                return True
        current = current.__cause__ or current.__context__
    return False


class _MalformedResponse(_DeterministicRefusal):
    """Deterministic provider response-decode failure (#1496).

    A 200 whose body is not JSON (or not valid UTF-8) surfaces from the
    SDK as JSONDecodeError/UnicodeDecodeError before Pascal ever sees
    `choices`. Resending the same request cannot fix provider garbage,
    so the legacy retry loop fails the route once with this typed error
    instead of sleeping through every attempt and leaking a raw decode
    exception.
    """


def _normalize_message_content(raw: object) -> str | None:
    """Normalize assistant message content to text (#279).

    Chat-completions APIs return a plain string, but content-parts lists
    like ``[{"type": "text", "text": "..."}]`` are valid too. Joining the
    text parts keeps ``chat() -> str`` on every path; returning a list
    broke the reviewer (``str.find``) and was never servable from the
    string-only response cache, re-billing the same answer forever.
    Non-text parts (image/tool parts) are skipped; anything else that is
    not a string or a list of well-formed parts returns None so the caller
    treats it as a provider error.
    """
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, list):
        return None
    texts: list[str] = []
    for part in raw:
        if isinstance(part, dict):
            part_type = part.get("type")
            text = part.get("text")
        else:
            part_type = getattr(part, "type", None)
            text = getattr(part, "text", None)
        if not isinstance(part_type, str):
            return None
        if part_type != "text":
            continue
        if not isinstance(text, str):
            return None
        texts.append(text)
    return "".join(texts)


def _route_attempts(route: Route, settings: Settings) -> int:
    """Attempt budget for one route: configurable for the local router.

    Cloud routes keep the benchmark-tuned ``MAX_ATTEMPTS``. The operator-
    hosted local route uses ``settings.local_retry_attempts`` (default 5)
    when ``settings.local_retry_enabled`` is on, else a single attempt.
    """
    if route.provider == "local":
        if not settings.local_retry_enabled:
            return 1
        return settings.local_retry_attempts
    return MAX_ATTEMPTS


# Gateway statuses that prove a request was refused before dispatch
# (nothing billed): release the reservation and fall through (#653).
# 402 is deliberately absent — a durable refusal that retains.
_PROVABLY_NOT_SENT_STATUSES = (400, 401, 403, 404, 429)

# Per-route client refusals that resending the same request cannot fix
# (#2099). A local route retries every other released failure, while a
# priced route only retries a 429 or an upstream 5xx.
_DETERMINISTIC_REFUSAL_STATUSES = (400, 401, 402, 403, 404)


def _is_server_error_status(status: int | None) -> bool:
    """True for an upstream 5xx response (a server error, likely unbilled)."""
    return (
        isinstance(status, int)
        and not isinstance(status, bool)
        and 500 <= status <= 599
    )


def _is_transient_legacy_error(exc: Exception) -> bool:
    """True for legacy provider errors resending the same request may fix (#176).

    Only timeouts, connection failures, 408, 429 and 5xx are transient. A
    permanent refusal (400/401/403/404/422, malformed request, local bug)
    must fail the route immediately instead of burning MAX_ATTEMPTS sends
    and backoff sleeps before falling through.
    """
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status in (408, 429) or _is_server_error_status(status)
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return any(
        "Timeout" in cls.__name__
        or "ConnectionError" in cls.__name__
        or cls.__name__ in ("ConnectError", "NetworkError")
        for cls in type(exc).__mro__
    )


# The cost basis of a spend settled without a verifiable usage report: the
# conservative reservation maximum for that exact request, which bounds the
# real charge from above. Used when a provider bills a response whose usage
# cannot be read, so the money is accounted for instead of stranding the
# reservation.
RESERVATION_MAXIMUM_COST_BASIS = "reservation_maximum_cost_basis"

# The cost basis of a spend settled from OpenRouter's generation record,
# which is the independent source for the billed amount.
GENERATION_RECORD_COST_BASIS = "openrouter:generation-record-actual-cost"

# The cost basis of a spend settled from the completion response's own cost
# report, used when the generation record is not yet visible.
RESPONSE_USAGE_COST_BASIS = "openrouter:response-usage-cost"

# The cost basis of a spend whose two cost sources contradicted each other.
# The amount is the larger of the two — a spend cap must never be
# under-reported — and the attestation is invalid, so the review is refused.
COST_SOURCES_DISAGREE_BASIS = "openrouter:cost-sources-disagree"


def _resolve_target(
    route: Route,
    messages: list[dict],
    budget: ReviewBudget | None = None,
) -> tuple[str, str | None, float | None]:
    """The (model, provider_slug, blended_rate) this route attempt targets.

    Group routes (several configured models) price every candidate from
    the live catalog and pick the cheapest; a group with no eligible
    endpoint degrades to its first model, unpinned only on the legacy
    path. Budgeted reviews filter batch refs and fail closed when no
    priced provider is available.
    """
    if budget is not None:
        if not providers.is_openrouter(route.base_url):
            bounds = providers.direct_cost_bounds(
                route.provider, route.base_url, route.model, messages
            )
            # #342: price the cap rate at the request's conservative
            # prompt bound so the high-context tier multipliers apply to
            # the blended-rate cap just like they do to maximum_charge.
            prompt_rate, completion_rate = bounds.rates_for_prompt_tokens(
                bounds.max_prompt_tokens
            )
            rate = float((prompt_rate + completion_rate) / 2)
            return route.model, route.provider, rate
        models = [m for m in route.models if not m.endswith(":batch")]
        if not models:
            raise providers.UnpriceableRoute(
                "batch-only route is unavailable under the per-review budget"
            )
        try:
            picked = providers.select_target(
                route.base_url,
                models,
                route.api_key or "",
                providers.estimate_prompt_tokens(messages),
                route.allowed_providers,
            )
        except Exception as e:  # noqa: BLE001 — budget mode fails closed on price uncertainty
            raise providers.UnpriceableRoute(
                f"unable to select a priced provider: {e}"
            ) from e
        if picked is None:
            raise providers.UnpriceableRoute("no eligible priced provider")
        return picked
    if len(route.models) == 1 or not providers.is_openrouter(route.base_url):
        return route.model, None, None
    try:
        picked = providers.select_target(
            route.base_url,
            route.models,
            route.api_key or "",
            providers.estimate_prompt_tokens(messages),
            route.allowed_providers,
        )
    except Exception as e:  # noqa: BLE001 — selection failure degrades, never aborts
        logger.warning(
            "route group on %s failed to rank (%s) — running %s unpinned",
            route.base_url,
            log_safe(e),
            route.model,
        )
        return route.model, None, None
    if picked is None:
        logger.warning(
            "route group on %s has no eligible endpoint — running %s unpinned",
            route.base_url,
            route.model,
        )
        return route.model, None, None
    model, slug, rate = picked
    logger.info(
        "route group on %s selected %s via %s ($%.2f/Mtok)",
        route.base_url,
        model,
        slug,
        rate * 1e6,
    )
    return model, slug, rate


def _pin_slug_lenient(route, model: str, messages: list[dict]) -> str:
    """Best-effort pin slug for a legacy cache sweep (#1400).

    Mirrors ``_pin_slug`` but resolves the cheapest slug WITHOUT the
    price cap, so an over-cap catalog flip does not erase the pin and
    strand a paid cached answer. Returns "" on any catalog/allowlist
    failure (the strict send path decides)."""
    if model.endswith(":free") or not providers.is_openrouter(route.base_url):
        return ""
    try:
        pin = providers.provider_pin(
            route.base_url,
            model,
            route.api_key or "",
            providers.estimate_prompt_tokens(messages),
            allowed_providers=route.allowed_providers,
            max_rate=None,
        )
    except Exception:  # noqa: BLE001 — sweep is cache-only; send gate refuses
        return ""
    only = (pin.get("provider") or {}).get("only") or []
    return only[0] if only else ""


def _pin_slug(
    route, model: str, settings: Settings, messages: list[dict], slug: str | None = None
) -> str:
    """Provider pin a legacy request to model would send (#981).

    Group winner: its priced slug. Single OpenRouter model: the
    cheapest-provider pin from the live catalog (TTL-cached, so the
    sweep + send share one resolution). ``:free`` and non-OpenRouter
    routes send no pin -> "". OverBudgetError propagates for the
    winner computation so a known over-cap price still refuses when
    no cached answer exists; non-winner members swallow it to "".
    """
    if model.endswith(":free"):
        return ""
    if slug is not None:
        return slug
    if not providers.is_openrouter(route.base_url):
        return ""
    pin = providers.provider_pin(
        route.base_url,
        model,
        route.api_key or "",
        providers.estimate_prompt_tokens(messages),
        allowed_providers=route.allowed_providers,
        max_rate=settings.max_blended_rate / 1_000_000,
    )
    if not pin:
        return ""
    only = (pin.get("provider") or {}).get("only") or []
    return only[0] if only else ""


# #718: bounded provider Retry-After hint (seconds) honored by both
# engine retry loops — long enough for a real rate-limit window,
# bounded so a corrupt header cannot wedge a review.
_MAX_RETRY_AFTER_S = 120.0


def _retry_after_seconds(error, *, now: float | None = None) -> float | None:
    """Parse a provider Retry-After/X-RateLimit-Reset hint (#718).

    Supports delta-seconds and HTTP-date Retry-After from either the
    exception's own headers or its response's headers (OpenAI SDK
    errors carry ``response.headers``). Returns seconds clamped to
    [0, _MAX_RETRY_AFTER_S], or None when absent/unparseable.
    """
    # Check BOTH the exception's own headers and its response's headers
    # (#718 review): an error object can expose a non-None but empty/partial
    # ``headers`` mapping while the hint lives on ``error.response.headers``.
    candidates = []
    own = getattr(error, "headers", None)
    if own is not None:
        candidates.append(own)
    response = getattr(error, "response", None)
    resp_headers = getattr(response, "headers", None)
    if resp_headers is not None and resp_headers is not own:
        candidates.append(resp_headers)
    if not candidates:
        return None

    def header(name: str):
        for headers in candidates:
            try:
                value = headers.get(name)
            except Exception:  # noqa: BLE001 — malformed header mapping
                continue
            if value is None:
                try:
                    value = headers.get(name.lower())
                except Exception:  # noqa: BLE001
                    continue
            if value is not None:
                return value
        return None

    current = time.time() if now is None else now
    retry_after = header("Retry-After")
    if retry_after is not None and str(retry_after).strip():
        delay = None
        try:
            parsed = float(str(retry_after).strip())
            if math.isfinite(parsed):
                delay = parsed
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(str(retry_after))
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                delay = retry_at.timestamp() - current
                if not math.isfinite(delay):
                    delay = None
            except (TypeError, ValueError, OverflowError):
                delay = None
        if delay is not None:
            return min(max(delay, 0.0), _MAX_RETRY_AFTER_S)

    reset = header("X-RateLimit-Reset")
    if reset is not None and str(reset).strip():
        try:
            delay = float(str(reset).strip()) - current
        except (TypeError, ValueError):
            delay = None
        if delay is not None and math.isfinite(delay):
            return min(max(delay, 0.0), _MAX_RETRY_AFTER_S)
    return None


def _route_cache_identity(route, model: str, reasoning: str | None) -> str:
    """Cache-key route component (#982).

    Two routes serving the same model+messages can send different
    request kwargs (temperature omitted vs 0, reasoning_effort kwarg
    vs extra_body reasoning, distinct local endpoints for "auto"), so
    their answers must not share a legacy cache entry. Identity is
    provider + base_url + the temperature that would be sent.
    """
    temperature = providers.chat_temperature_for_request(
        route.provider, route.base_url, model, reasoning
    )
    return f"{route.provider}|{route.base_url}|temp={temperature}"


def _call_route(
    route: Route,
    messages: list[dict],
    settings: Settings,
    model: str,
    slug: str | None,
    rate: float | None,
    prompt_version: str,
    routes: list[Route],
    budget: ReviewBudget | None = None,
    route_index: int = 0,
    pin_slug: str | None = None,
) -> str:
    """One route attempt; the legacy path retries, a budgeted send never does.

    ``pin_slug`` (#981): when not None (legacy path only), the pin
    resolved by chat() before its cache sweep — reused here instead
    of re-resolving, so sweep/write/send all agree on one pin. ""
    means deliberately unpinned."""

    from openai import (
        DefaultHttpxClient,
        OpenAI,
    )  # lazy: unit tests never need the SDK installed

    # Cap gate: after the cache check in chat(), so a cached answer is
    # never discarded for today's price. Known over-cap rate → refuse —
    # for batch targets this runs BEFORE any submission.
    providers.check_rate(rate, settings.max_blended_rate / 1_000_000)

    if model.endswith(":batch"):
        if budget is not None:
            raise providers.UnpriceableRoute(
                "batch inference is disabled until its billed usage can be settled"
            )
        # A ``:batch`` ref cannot ride the sync endpoint (404 — verified
        # live); it goes through the Batch API at ~50% per-token cost.
        # The provider pin was resolved by chat() before its cache sweep
        # (#981): a non-empty pin_slug pins that provider, "" is
        # deliberately unpinned, and a winner without either (e.g. a
        # group that degraded unpinned) submits unpinned — never
        # re-resolving a different pin here.
        only = [slug] if slug is not None else None
        if pin_slug is not None:
            only = [pin_slug] if pin_slug else None
        request_body: dict = {"messages": messages, "temperature": 0}
        if settings.reasoning:
            # OpenRouter unified reasoning param; unsupported models drop it.
            request_body["reasoning"] = {"effort": settings.reasoning}
        return batch.call(
            base_url=route.base_url,
            api_key=route.api_key or "",
            model=model,
            # #1540: the batch key is the logical request identity only
            # (model/prompt/messages/route), NOT the ephemeral provider
            # pin. A pin flip or catalog outage changes the resolved pin;
            # keying by it made the new call miss the open claim and
            # submit a second billed batch for the same request. The pin
            # still travels as provider_only/claim owner (#983), so a
            # flipped pin stands down via the cross-pin refusal rather
            # than resubmitting, and reconcile files under the same key.
            custom_id=cache.cache_key(
                model,
                prompt_version,
                settings.reasoning,
                messages,
                route=_route_cache_identity(route, model, settings.reasoning),
            ),
            request_body=request_body,
            provider_only=only,
            wait_s=settings.batch_wait_s,
        )

    if budget is not None:
        # Budgeted path: try each route in sequence, falling back on 404/429
        or_route = next(
            (r for r in routes if providers.is_openrouter(r.base_url)), None
        )
        if or_route is not None:
            try:
                batch.reconcile(or_route.base_url, or_route.api_key)
            except Exception as e:  # noqa: BLE001 — ledger housekeeping never blocks
                logger.warning("batch reconcile failed (%s) — continuing", log_safe(e))

        # chat() owns cross-route fallback iteration for budgeted calls
        # (#2264): this helper executes only the single route it was
        # given. Iterating the remaining chain here as well re-attempted
        # every fallback route once per outer chat() iteration
        # (R*(R+1)/2 sends when all routes fail provably-not-sent) and
        # misattributed the last route's failure to an earlier one.
        # UnpriceableRoute and provably-not-sent SpendAttemptUnsettled
        # propagate to chat(), which skips/falls through to the next
        # route and preserves not_sent_err precedence (#2098).
        route_model, route_slug, route_rate = _resolve_target(route, messages, budget)
        providers.check_rate(route_rate, settings.max_blended_rate / 1_000_000)
        # A zero cap is degenerate, not "give up without sending": clamp
        # to one attempt so the route still runs and its result (or
        # provably-not-sent failure) reaches chat()'s fallback (#2264).
        attempts = max(1, _route_attempts(route, settings))
        for retry in range(attempts):
            try:
                return _call_budgeted_route(
                    route,
                    messages,
                    settings,
                    route_model,
                    route_slug,
                    prompt_version,
                    budget,
                    route_index,
                )
            except SpendAttemptUnsettled as exc:
                # A proof is only ever carried when the reservation
                # was released — a definitive gateway refusal, an
                # upstream 5xx server error, or a $0-bound
                # reservation no send can bill (#2287) — so
                # proof-bearing + recoverable is provably-not-sent
                # whatever the status code.
                provably_not_sent = exc.recoverable and exc.not_sent_proof is not None
                # #2099: 404 (model_not_found), 400, 401, 402 and 403
                # are deterministic per-route refusals — resending the
                # same request cannot change the answer. A local route
                # retries every other released failure up to its
                # configurable cap (#2070/#2287); any provider retries
                # a 429 rate limit and an upstream 5xx server error
                # (most likely unbilled) up to the route cap.
                deterministic_not_sent = (
                    provably_not_sent
                    and exc.status_code in _DETERMINISTIC_REFUSAL_STATUSES
                )
                retryable = exc.free_resend or (
                    provably_not_sent
                    and not deterministic_not_sent
                    and (
                        route.provider == "local"
                        or exc.status_code == 429
                        or _is_server_error_status(exc.status_code)
                    )
                )
                if not retryable or retry == attempts - 1:
                    raise
                delay = min(2**retry, 30) + random.random()
                if exc.retry_after_s is not None:
                    delay = max(delay, min(exc.retry_after_s, _MAX_RETRY_AFTER_S))
                time.sleep(delay)
        raise RuntimeError("no route attempts")

    client = None
    try:
        # #483: match the budgeted path's deliberate refusal to follow
        # redirects — a redirecting endpoint would otherwise forward the
        # full prompt body to the redirect target.
        # #344: disable the SDK's own retries (default 2) so they do not
        # multiply the manual MAX_ATTEMPTS loop.
        http_client = _cap_sdk_response_size(DefaultHttpxClient(follow_redirects=False))
        client = OpenAI(
            base_url=route.base_url,
            api_key=route.api_key or "missing-key",
            max_retries=0,
            http_client=http_client,
        )
        is_direct_openai = (
            route.provider == "openai"
            and providers.is_direct_openai_base_url(route.base_url)
        )
        temperature = providers.chat_temperature_for_request(
            route.provider, route.base_url, model, settings.reasoning
        )
        kwargs = {"model": model, "messages": messages}
        if temperature is not None:
            kwargs["temperature"] = temperature
        kwargs.update(_keyless_request_options(route))
        extra_body: dict = {}
        if settings.reasoning:
            if is_direct_openai:
                kwargs["reasoning_effort"] = settings.reasoning
            else:
                # OpenRouter unified reasoning param; unsupported models ignore it.
                extra_body["reasoning"] = {"effort": settings.reasoning}
        if pin_slug is not None and not model.endswith(":free"):
            if pin_slug:
                extra_body["provider"] = {"only": [pin_slug], "allow_fallbacks": False}
        elif slug is not None and not model.endswith(":free"):
            # Group winner: pin the provider it was priced on. ``:free``
            # winners stay unpinned — already zero-rated, and a pin would
            # strand the request if that provider drops the model.
            extra_body["provider"] = {"only": [slug], "allow_fallbacks": False}
        elif providers.is_openrouter(route.base_url):
            # Pin the cheapest provider from the live catalog; None = run
            # unpinned (see providers.provider_pin failure policy).
            pin = providers.provider_pin(
                route.base_url,
                model,
                route.api_key or "",
                providers.estimate_prompt_tokens(messages),
                allowed_providers=route.allowed_providers,
                max_rate=settings.max_blended_rate / 1_000_000,
            )
            if pin is not None:
                extra_body.update(pin)
        if extra_body:
            kwargs["extra_body"] = extra_body

        last_err: Exception | None = None
        attempts = _route_attempts(route, settings)
        for attempt in range(attempts):
            try:
                resp = client.chat.completions.create(
                    **kwargs, timeout=settings.timeout_s
                )
                # #332: a malformed 200 (no choices, missing message, or
                # non-string content) is deterministic provider garbage —
                # refuse it once with a typed error instead of letting an
                # IndexError/AttributeError be retried MAX_ATTEMPTS times.
                choices = getattr(resp, "choices", None)
                if not isinstance(choices, (list, tuple)) or not choices:
                    raise _MalformedResponse(
                        "provider returned malformed completion: missing choices"
                    )
                choice = choices[0]
                message = getattr(choice, "message", None)
                try:
                    raw_content = message.content
                except AttributeError as e:
                    raise _MalformedResponse(
                        "provider returned malformed completion: missing message"
                    ) from e
                content = _normalize_message_content(raw_content)
                if content is None:
                    raise _MalformedResponse(
                        "provider returned non-text message content"
                    )
                # Legacy path never read finish_reason (#995): a
                # length-truncated partial must be retried/refused, never
                # returned or cached for 30 days like a clean review.
                finish = getattr(choice, "finish_reason", None)
                if finish == "length":
                    raise _TruncatedCompletion(
                        "completion truncated (finish_reason=length); "
                        "refusing partial legacy response"
                    )
                if finish == "content_filter":
                    # #1588: a safety refusal is not a review; refuse it
                    # deterministically so it is never returned or cached.
                    raise _TruncatedCompletion(
                        "completion refused (finish_reason=content_filter); "
                        "refusing legacy response"
                    )
                if not content.strip():
                    # #1539: an empty/whitespace completion is not a review;
                    # refuse it so it can never be cached as a valid answer.
                    # #2417: deterministic — never retried on this route.
                    raise _EmptyCompletion(
                        "completion is empty; refusing empty legacy response"
                    )
                return content
            except _DeterministicRefusal:
                # #1542/#2417: deterministic refusal — never retried here.
                raise
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                # #1496: deterministic provider garbage — one send, typed.
                raise _MalformedResponse(
                    f"provider returned malformed JSON: {e}"
                ) from e
            except Exception as e:  # noqa: BLE001 — transient provider errors, retried
                if _is_response_decode_error(e):
                    # #1495: the body is undecodable as delivered —
                    # retrying the same request cannot fix it.
                    raise _ResponseDecodeError(
                        f"provider response could not be decoded: {e}"
                    ) from e
                # #176: only retry transient failures (408/429/5xx/timeout/
                # connection); a permanent error fails this route at once.
                if not _is_transient_legacy_error(e):
                    raise
                last_err = e
                if attempt == attempts - 1:
                    raise
                delay = min(2**attempt, 30) + random.random()
                retry_after = _retry_after_seconds(e)
                if retry_after is not None:
                    delay = max(delay, retry_after)
                time.sleep(delay)
        raise (
            last_err
            if last_err
            else RuntimeError("retry loop exited without a response")
        )
    finally:
        if client is not None:
            _safe_close(client, "legacy model client")


def _record_token_count(value) -> int | None:
    """A generation-record token count as an int, or None (#1465).

    The record is parsed with parse_float=Decimal so cost math stays
    exact; a float-typed count (100.0) or any other non-int is not a
    trustworthy count and becomes None instead of poisoning the stored
    JSON spend details.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _spend_details(
    stats: dict,
    *,
    actual_cost: Decimal,
    generation_id: str,
    content: str,
    model: str,
    slug: str,
    max_prompt_tokens: int,
    max_completion_tokens: int,
    served_model_names: tuple[str, ...] = (),
    quantization: str,
    price_policy_id: str,
    cost_basis: str = GENERATION_RECORD_COST_BASIS,
) -> dict:
    actual_model = stats.get("model")
    if not isinstance(actual_model, str):
        actual_model = None
    actual_provider = stats.get("provider_name")
    if not isinstance(actual_provider, str):
        actual_provider = None
    # #1465: the generation record parses JSON floats as Decimal, so a
    # float-typed token count (100.0) was persisted raw and made
    # settle_attempt's JSON dump fail, wedging the reservation. Only a
    # real non-negative int is a token count; anything else degrades to
    # None (attestation_valid=False).
    prompt_tokens = _record_token_count(stats.get("tokens_prompt"))
    completion_tokens = _record_token_count(stats.get("tokens_completion"))
    # OpenRouter's generation record reports the served model's
    # canonical (dated) slug — or the tier variant that ran (a ``:free``
    # route reports ``<dated-snapshot>:free``) — not the requested
    # alias. The accepted names come from the catalog the route was
    # priced against, which names that exact served model, so the
    # record is matched against what the priced entry can serve.
    # #1373: a corrupt journalled requested_model/requested_provider
    # (list/None) used to crash {model}/slug.casefold()/sorted() during
    # recovery, stranding the reservation; such a journal now attests
    # invalid but still settles at the reported cost.
    safe_model = model if isinstance(model, str) else ""
    safe_slug = slug if isinstance(slug, str) else ""
    accepted_names = {safe_model} | {
        name for name in served_model_names if isinstance(name, str)
    }
    valid = (
        isinstance(model, str)
        and isinstance(slug, str)
        and actual_model in accepted_names
        and isinstance(actual_provider, str)
        and actual_provider.casefold() == safe_slug.casefold()
        and prompt_tokens is not None
        and prompt_tokens <= max_prompt_tokens
        and completion_tokens is not None
        and completion_tokens <= max_completion_tokens
    )
    return {
        "generation_id": generation_id,
        "response_content": content,
        "requested_model": safe_model,
        "requested_provider": safe_slug,
        "model": actual_model,
        "provider": actual_provider,
        "quantization": quantization,
        "price_policy_id": price_policy_id,
        "cost_basis": cost_basis,
        "served_model_names": sorted(accepted_names),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "max_prompt_tokens": max_prompt_tokens,
        "max_completion_tokens": max_completion_tokens,
        "actual_cost_usd": str(actual_cost),
        "attestation_valid": valid,
    }


# OpenRouter's generation record reports ``total_cost`` at nine decimal
# places — the billed amount truncated. The completion response reports
# the same amount at full precision. The two are therefore the same
# number at different resolutions, and the record's value must never
# exceed the response's.
_GENERATION_RECORD_COST_DECIMALS = Decimal("0.000000001")


def _costs_agree(inline_cost: Decimal, record_cost: Decimal) -> bool:
    """Whether a generation record's cost is the response's cost at 9dp.

    The record reports the billed amount truncated, so it can be lower
    than the response's figure but never higher. A record that reports
    more than the response did is a disagreement, not a truncation.
    """
    if not inline_cost.is_finite() or not record_cost.is_finite():
        return False
    if inline_cost < 0 or record_cost < 0:
        return False
    if record_cost > inline_cost:
        return False
    try:
        truncated = inline_cost.quantize(
            _GENERATION_RECORD_COST_DECIMALS, rounding=ROUND_DOWN
        )
    except InvalidOperation:
        # #719: a provider amount too large for the default 28-digit
        # context to quantize to the record's 9dp resolution is outside
        # the comparable range. It cannot be the record's truncated form
        # of the response's figure, so it is a disagreement — settling
        # at the conservative max cost with an invalid attestation
        # instead of crashing the post-journal attestation path and
        # wedging recovery forever.
        return False
    return truncated == record_cost


def _finite_cost(raw: object) -> Decimal | None:
    """Coerce a reported cost to a finite, non-negative Decimal.

    Anything else (bool, non-numeric, negative, NaN/inf) is not a
    settleable amount and yields None. Shared by the record and
    inline builders so both attest on the same cost validity
    (#860).
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str, Decimal)):
        return None
    try:
        amount = Decimal(str(raw))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not amount.is_finite() or amount < 0:
        return None
    return amount


def _record_cost(stats: dict | None) -> Decimal | None:
    """The record's billed amount, as a Decimal.

    The provider layer reports it as a Decimal, but the cost is compared
    and settled as one, so a numeric amount is coerced here rather than
    silently falling through to the response's own figure.
    """
    if stats is None:
        return None
    return _finite_cost(stats.get("total_cost"))


def _openrouter_spend_attestation(
    *,
    inline_facts: dict,
    stats: dict | None,
    generation_id: str,
    content: str,
    model: str,
    slug: str,
    max_prompt_tokens: int,
    max_completion_tokens: int,
    served_model_names: tuple[str, ...],
    quantization: str,
    price_policy_id: str,
) -> tuple[Decimal | None, dict]:
    """Build the OpenRouter spend attestation from the available sources.

    Two sources report the same billed amount: the completion response
    (immediate, full precision) and the generation record (eventually
    consistent, nine decimals). The record is the independent one, so it
    is preferred when it is visible and agrees; otherwise the response's
    own facts are used. Either way the attestation names which source it
    rests on.

    When both sources are visible and disagree, they contradict each
    other about a billed amount, so the attestation is invalid: the
    spend is settled at the larger of the two — a spend cap must never
    be under-reported — and the review is refused rather than attested
    from a contradicted number.
    """
    inline_cost = inline_facts.get("total_cost")
    record_cost = _record_cost(stats)

    if stats is not None and record_cost is not None:
        if isinstance(inline_cost, Decimal) and not _costs_agree(
            inline_cost, record_cost
        ):
            # The sources contradict each other. Settle at the larger
            # amount so the spend cap is never under-reported, and refuse
            # the attestation: a contradicted cost cannot attest a review.
            settled = max(inline_cost, record_cost)
            details = _spend_details(
                stats,
                actual_cost=settled,
                generation_id=generation_id,
                content=content,
                model=model,
                slug=slug,
                max_prompt_tokens=max_prompt_tokens,
                max_completion_tokens=max_completion_tokens,
                served_model_names=served_model_names,
                quantization=quantization,
                price_policy_id=price_policy_id,
            ) | {
                "cost_basis": COST_SOURCES_DISAGREE_BASIS,
                "attestation_valid": False,
            }
            return settled, details
        # The record is the independent source and it agrees with the
        # response, so the attestation rests on it.
        details = _spend_details(
            stats,
            actual_cost=record_cost,
            generation_id=generation_id,
            content=content,
            model=model,
            slug=slug,
            max_prompt_tokens=max_prompt_tokens,
            max_completion_tokens=max_completion_tokens,
            served_model_names=served_model_names,
            quantization=quantization,
            price_policy_id=price_policy_id,
        )
        return record_cost, details

    cost, details = _inline_spend_details(
        inline_facts,
        generation_id=generation_id,
        content=content,
        model=model,
        slug=slug,
        max_prompt_tokens=max_prompt_tokens,
        max_completion_tokens=max_completion_tokens,
        served_model_names=served_model_names,
        quantization=quantization,
        price_policy_id=price_policy_id,
    )
    return cost, details


def _inline_spend_details(
    facts: dict,
    *,
    generation_id: str,
    content: str,
    model: str,
    slug: str,
    max_prompt_tokens: int,
    max_completion_tokens: int,
    served_model_names: tuple[str, ...] = (),
    quantization: str,
    price_policy_id: str,
) -> tuple[Decimal | None, dict]:
    """Build the spend attestation from the completion response's own facts.

    Used when OpenRouter's generation record is not yet visible. The
    response carries the billed cost and the serving identity directly, so
    the attestation is complete without waiting on the record. The token
    counts the response reports are its own accounting, which the
    generation record reports as native tokens; both are accepted, and
    the attestation stays invalid if neither is within bounds.

    A missing cost yields ``None``: the spend cannot be settled from
    facts the provider did not report, so the caller must refuse the
    review and keep the reservation rather than guess an amount.
    """
    # Validate the cost exactly like the record path (#860): a
    # negative/garbage/NaN total_cost must not attest or settle.
    actual_cost = _finite_cost(facts.get("total_cost"))
    actual_provider = facts.get("provider_name")
    # Guard the fallback index (#860): a non-list served_models
    # degrades to "none reported" instead of KeyError/TypeError.
    _raw_served = facts.get("served_models")
    served_models = _raw_served if isinstance(_raw_served, list) else []
    selected_model = facts.get("selected_model")
    prompt_tokens = facts.get("inline_prompt_tokens")
    completion_tokens = facts.get("inline_completion_tokens")
    # The served model is the one OpenRouter reports it ran: the endpoint it
    # marked as selected, else the first endpoint it reports.
    actual_model = selected_model or (served_models[0] if served_models else None)
    # #1373: same guard as _spend_details — a non-str requested model or
    # provider (or unhashable actual model) must invalidate the
    # attestation, never crash recovery and strand the reservation.
    safe_model = model if isinstance(model, str) else ""
    safe_slug = slug if isinstance(slug, str) else ""
    accepted_names = {safe_model} | {
        name for name in served_model_names if isinstance(name, str)
    }
    valid = (
        actual_cost is not None
        and isinstance(model, str)
        and isinstance(slug, str)
        and isinstance(actual_model, str)
        and actual_model in accepted_names
        and isinstance(actual_provider, str)
        and actual_provider.casefold() == safe_slug.casefold()
        and isinstance(prompt_tokens, int)
        and not isinstance(prompt_tokens, bool)
        and prompt_tokens >= 0
        and prompt_tokens <= max_prompt_tokens
        and isinstance(completion_tokens, int)
        and not isinstance(completion_tokens, bool)
        and completion_tokens >= 0
        and completion_tokens <= max_completion_tokens
    )
    details = {
        "generation_id": generation_id,
        "response_content": content,
        "requested_model": safe_model,
        "requested_provider": safe_slug,
        "model": actual_model,
        "provider": actual_provider,
        "quantization": quantization,
        "price_policy_id": price_policy_id,
        "cost_basis": RESPONSE_USAGE_COST_BASIS,
        "served_model_names": sorted(accepted_names),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "max_prompt_tokens": max_prompt_tokens,
        "max_completion_tokens": max_completion_tokens,
        "actual_cost_usd": str(actual_cost) if actual_cost is not None else None,
        "attestation_valid": valid,
    }
    return actual_cost, details


def _keyless_request_options(route: Route) -> dict:
    """Per-request SDK options that drop Authorization on a keyless route.

    The SDK refuses to construct without a key, so both send paths hand it
    a placeholder. A keyless endpoint (Kilo) answers that placeholder with
    401 instead of serving the request, so it must never reach the wire.
    """
    if route.api_key:
        return {}
    from openai import Omit

    return {"extra_headers": {"Authorization": Omit()}}


def _cap_sdk_response_size(http_client, cap: int | None = None):
    """Cap decoded response bytes on an httpx-style sync client (#1493).

    Wraps ``send`` so the body is decoded under a byte ceiling (gzip
    expansion is bounded). Non-streaming sends are returned buffered;
    ``stream=True`` sends keep the caller's streaming contract and enforce
    the same ceiling lazily as the caller consumes the stream instead of
    silently buffering the whole body. Clients without a ``send`` method
    (test stubs) pass through unchanged.
    """
    if cap is None:
        cap = MAX_SDK_RESPONSE_BYTES
    original_send = getattr(http_client, "send", None)
    if not callable(original_send):
        return http_client
    try:
        import httpx2
    except ImportError:  # pragma: no cover - openai always ships httpx2
        return http_client

    class _CappedByteStream(httpx2.SyncByteStream):
        def __init__(self, response):
            self._response = response
            self._total = 0

        def __iter__(self):
            try:
                for chunk in self._response.iter_bytes():
                    self._total += len(chunk)
                    if self._total > cap:
                        raise _ResponseTooLarge(
                            f"SDK API response exceeds {cap} byte cap"
                        )
                    yield chunk
            except BaseException:
                self._response.close()
                raise

        def close(self):
            self._response.close()

    # The bytes yielded by iter_bytes() are already decoded; strip
    # encoding/framing headers so the new Response does not try to decode
    # them a second time.
    skip_headers = {
        "content-encoding",
        "content-length",
        "transfer-encoding",
    }

    def _cleaned_headers(response):
        return [
            (name, value)
            for name, value in response.headers.multi_items()
            if name.lower() not in skip_headers
        ]

    def bounded_send(request, *, stream=False, **kwargs):
        response = original_send(request, stream=True, **kwargs)
        try:
            if stream:
                return httpx2.Response(
                    status_code=response.status_code,
                    headers=_cleaned_headers(response),
                    stream=_CappedByteStream(response),
                    request=request,
                    extensions=response.extensions,
                    history=list(response.history),
                )
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > cap:
                    raise _ResponseTooLarge(f"SDK API response exceeds {cap} byte cap")
                chunks.append(chunk)
        except BaseException:
            response.close()
            raise
        response.close()
        return httpx2.Response(
            status_code=response.status_code,
            headers=_cleaned_headers(response),
            content=b"".join(chunks),
            request=request,
            extensions=response.extensions,
            history=list(response.history),
        )

    try:
        http_client.send = bounded_send
    except (AttributeError, TypeError):  # pragma: no cover - slotted client
        pass
    return http_client


def _usage_token_count(usage: object, key: str) -> int | None:
    value = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _safe_provider_error_context(error: Exception) -> str:
    """Expose bounded provider error identifiers without messages or payloads."""
    parts = [type(error).__name__]
    status = getattr(error, "status_code", None)
    if (
        isinstance(status, int)
        and not isinstance(status, bool)
        and 100 <= status <= 599
    ):
        parts.append(f"status={status}")
    for name in ("type", "code", "param"):
        value = getattr(error, name, None)
        if (
            isinstance(value, str)
            and 0 < len(value) <= 80
            and all(
                char.isascii() and (char.isalnum() or char in "._-") for char in value
            )
        ):
            parts.append(f"{name}={value}")
    return " ".join(parts)


def _budget_request_fingerprint(
    model: str,
    prompt_version: str,
    reasoning: str | None,
    messages: list[dict],
    provider: str,
    max_completion_tokens: int,
    limit_parameter: str,
    temperature: int | None,
    pass_mode: str = "single",
) -> str:
    try:
        request = {
            "cache_key": cache.cache_key(model, prompt_version, reasoning, messages),
            "provider": provider,
            "max_completion_tokens": max_completion_tokens,
            "limit_parameter": limit_parameter,
            "temperature": temperature,
            "pass_mode": pass_mode,
        }
    except cache.UnkeyableMessages as exc:
        raise providers.UnpriceableRoute(
            f"request is not fingerprintable: {exc}"
        ) from exc
    try:
        encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    except (TypeError, ValueError, RecursionError) as exc:
        # Fail closed (#1243): the fingerprint is the write-ahead
        # identity — never fabricate one for unserializable input.
        raise providers.UnpriceableRoute(
            f"request is not fingerprintable: {exc}"
        ) from exc
    return hashlib.sha256(encoded).hexdigest()


def _call_budgeted_route(
    route: Route,
    messages: list[dict],
    settings: Settings,
    model: str,
    slug: str | None,
    prompt_version: str,
    budget: ReviewBudget,
    route_index: int,
) -> str:
    """One capped single-route send with retries/redirects disabled."""
    is_openrouter = providers.is_openrouter(route.base_url)
    if slug is None:
        raise providers.UnpriceableRoute("budgeted model request must pin a provider")
    if is_openrouter:
        bounds = providers.provider_cost_bounds(
            route.base_url,
            model,
            slug,
            route.api_key or "",
            route.allowed_providers,
            messages=messages,
        )
    else:
        bounds = providers.direct_cost_bounds(
            route.provider, route.base_url, model, messages
        )
    # #1651: MAX_BLENDED_RATE was checked once per route before the
    # retry loop. Each retry re-derives bounds from a fresh catalog
    # snapshot (the TTL can lapse during a long attempt/backoff), so
    # recheck the cap on the bounds this attempt will actually reserve
    # and send at — before any reservation or RPC. The metric is the
    # same worst-row blend selection used (#452): the blend of the
    # per-field maxima is >= and rejects asymmetric-pricing routes that
    # selection already approved, even on the first attempt.
    providers.check_rate(
        bounds.blended_rate_for_cap(),
        settings.max_blended_rate / 1_000_000,
    )
    maximum_charge = bounds.maximum_charge(budget.max_completion_tokens)
    temperature = providers.chat_temperature_for_request(
        route.provider, route.base_url, model, settings.reasoning
    )
    attempt_id = uuid.uuid4().hex
    request_fingerprint = _budget_request_fingerprint(
        model,
        prompt_version,
        settings.reasoning,
        messages,
        slug,
        budget.max_completion_tokens,
        bounds.completion_limit_parameter,
        temperature,
        budget.pass_mode,
    )

    from openai import DefaultHttpxClient, OpenAI

    http_client = _cap_sdk_response_size(DefaultHttpxClient(follow_redirects=False))
    client = OpenAI(
        base_url=route.base_url,
        api_key=route.api_key or "missing-key",
        max_retries=0,
        default_headers={"X-OpenRouter-Metadata": "enabled"} if is_openrouter else None,
        http_client=http_client,
    )
    try:
        if not budget.reserve(
            attempt_id,
            maximum_charge,
            request_fingerprint=request_fingerprint,
        ):
            cached = budget.request_response(request_fingerprint)
            if cached is None:
                raise SpendAttemptUnsettled(
                    "matching request was already recorded without a reusable response",
                    recoverable=False,
                )
            # #422: closing cannot undo a settled response; a close failure
            # on this $0 cached answer must not discard it.
            _safe_close(client, "budgeted model client")
            return cached
    except Exception:
        # #422: guard the close so it cannot mask the original reserve error.
        _safe_close(client, "budgeted model client")
        raise

    kwargs = {
        "model": model,
        "messages": messages,
        bounds.completion_limit_parameter: budget.max_completion_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if is_openrouter:
        extra_body: dict = {
            "provider": {
                "only": [slug],
                "allow_fallbacks": False,
                "max_price": bounds.max_price_per_mtok,
            },
        }
        if settings.reasoning:
            extra_body["reasoning"] = {"effort": settings.reasoning}
        kwargs["extra_body"] = extra_body
    elif settings.reasoning:
        kwargs["reasoning_effort"] = settings.reasoning

    try:
        response = client.chat.completions.create(
            **kwargs, **_keyless_request_options(route), timeout=settings.timeout_s
        )
        try:
            choice = response.choices[0]
            raw_content = choice.message.content
        except (IndexError, KeyError, TypeError, AttributeError) as exc:
            # #278: a malformed 200 shape used to escape before
            # record_response and fall into the generic "may be billed"
            # handler, retaining a reservation with no recoverable response
            # identity. The request was billed, so settle at the reservation
            # bound with an invalid attestation. The amount settled is
            # maximum_charge, what this attempt reserved; cost_basis only
            # names how that amount was arrived at.
            unsettled_details = {
                "requested_model": model,
                "requested_provider": slug,
                "route_index": route_index,
                "base_url": route.base_url,
                "request_fingerprint": request_fingerprint,
                "error": _safe_provider_error_context(exc),
                "cost_basis": RESERVATION_MAXIMUM_COST_BASIS,
                "actual_cost_usd": str(maximum_charge),
                "attestation_valid": False,
                "usage_error": "malformed provider response shape",
            }
            budget.settle(attempt_id, maximum_charge, details=unsettled_details)
            raise SpendAttemptUnsettled(
                "provider response has a malformed shape; spend settled at the "
                "reservation bound and the review is refused",
                recoverable=False,
            ) from None
        content = _normalize_message_content(raw_content)
        if content is None:
            # #279: a non-text message shape is a provider error. The
            # request may have been billed, so settle at the reservation
            # bound with an invalid attestation rather than retaining an
            # unsettleable reservation.
            unsettled_details = {
                "requested_model": model,
                "requested_provider": slug,
                "route_index": route_index,
                "base_url": route.base_url,
                "request_fingerprint": request_fingerprint,
                "error": "non-text message content",
                "cost_basis": RESERVATION_MAXIMUM_COST_BASIS,
                "actual_cost_usd": str(maximum_charge),
                "attestation_valid": False,
                "usage_error": "provider returned non-text message content",
            }
            budget.settle(attempt_id, maximum_charge, details=unsettled_details)
            raise SpendAttemptUnsettled(
                "provider response has non-text message content; spend settled "
                "at the reservation bound and the review is refused",
                recoverable=False,
            )
        # A completion cut off at the token cap is not a review: its JSON is
        # missing or half-written, and silently parsing it as "no findings"
        # corrupts the cohort. The refusal is raised after settlement below,
        # since the tokens were genuinely billed.
        finish_reason = getattr(choice, "finish_reason", None)
        truncated = finish_reason == "length"
        refused = finish_reason == "content_filter"
        # #1539/#1588: an empty/whitespace completion and a content_filter
        # safety refusal are unusable exactly like a truncated one — journal
        # them under the same flag so crash recovery also refuses to
        # resurrect them and attestation stays invalid.
        unusable = truncated or refused or not content.strip()
        generation_id = getattr(response, "id", None)
        generation_id_usable = isinstance(generation_id, str) and bool(generation_id)
        # #1591: do not raise before journalling — that retained the
        # reservation forever because recovery had no identity to
        # reconcile. Treat it like the missing-cost branch below:
        # record, settle at the reservation bound, and refuse.
        # Read the cost and serving identity the response carries before
        # journalling, so the journal alone is enough to settle this spend
        # offline if the process dies before the generation record is read.
        inline_facts = (
            providers.openrouter_inline_spend_facts(response, route.base_url)
            if is_openrouter
            else {}
        )
        response_identity = {
            "generation_id": generation_id if generation_id_usable else None,
            "requested_model": model,
            "requested_provider": slug,
            "response_content": content,
            "route_index": route_index,
            "base_url": route.base_url,
            "request_fingerprint": request_fingerprint,
            "temperature": temperature,
            "max_prompt_tokens": bounds.max_prompt_tokens,
            "max_completion_tokens": budget.max_completion_tokens,
            "completion_limit_parameter": bounds.completion_limit_parameter,
            # The attestation identity is journalled with the response, not
            # re-derived after the fact: crash recovery must rebuild the
            # same attestation offline, and the served-model names come
            # from the catalog this request was priced against.
            "quantization": bounds.quantization,
            "price_policy_id": bounds.price_policy_id,
            "served_model_names": list(bounds.served_model_names),
            # Journalled so crash recovery applies the same refusal (#994/#1539).
            "truncated": unusable,
        }
        if not generation_id_usable:
            unsettled_details = response_identity | {
                "cost_basis": RESERVATION_MAXIMUM_COST_BASIS,
                "actual_cost_usd": str(maximum_charge),
                "attestation_valid": False,
                "generation_id_error": "missing or invalid generation id",
            }
            budget.record_response(attempt_id, unsettled_details)
            budget.settle(attempt_id, maximum_charge, details=unsettled_details)
            raise SpendAttemptUnsettled(
                "provider response has no usable generation id; spend settled "
                "at the reservation bound and the review is refused",
                recoverable=False,
            )
        if is_openrouter:
            response_identity["inline_spend_facts"] = {
                "total_cost": (
                    str(inline_facts["total_cost"])
                    if "total_cost" in inline_facts
                    else None
                ),
                "provider_name": inline_facts.get("provider_name"),
                "served_models": list(inline_facts.get("served_models") or []),
                "selected_model": inline_facts.get("selected_model"),
                "inline_prompt_tokens": inline_facts.get("inline_prompt_tokens"),
                "inline_completion_tokens": inline_facts.get(
                    "inline_completion_tokens"
                ),
            }
            budget.record_response(attempt_id, response_identity)
            # The completion response already carries the billed cost and
            # the serving identity. The generation record is eventually
            # consistent on a scale no bounded wait covers (45-60 minutes
            # for a review-sized request), so it is read as an independent
            # cross-check when it is visible, and the response's own facts
            # are used when it is not.
            inline = inline_facts
            stats = None
            try:
                # Read the record once. Waiting for it is pointless here: it
                # can take 45-60 minutes to appear, and the response already
                # carries the cost and the serving identity. When the record
                # is already visible it is the independent cross-check.
                stats = providers.get_generation_stats(
                    route.base_url, route.api_key or "", generation_id, wait_s=0
                )
            except Exception as exc:  # noqa: BLE001 — the record is a cross-check
                logger.info(
                    "generation record not yet visible for %s (%s); using the "
                    "completion response's own cost and identity",
                    generation_id,
                    log_safe(type(exc).__name__),
                )
            actual_cost, details = _openrouter_spend_attestation(
                inline_facts=inline,
                stats=stats,
                generation_id=generation_id,
                content=content,
                model=model,
                slug=slug,
                max_prompt_tokens=bounds.max_prompt_tokens,
                max_completion_tokens=budget.max_completion_tokens,
                served_model_names=bounds.served_model_names,
                quantization=bounds.quantization,
                price_policy_id=bounds.price_policy_id,
            )
        else:
            usage = getattr(response, "usage", None)
            prompt_tokens = _usage_token_count(usage, "prompt_tokens")
            completion_tokens = _usage_token_count(usage, "completion_tokens")
            if (
                prompt_tokens is None
                or completion_tokens is None
                or prompt_tokens > bounds.max_prompt_tokens
                or completion_tokens > budget.max_completion_tokens
            ):
                # The request WAS billed, but its usage cannot be priced:
                # the reservation is the conservative upper bound for this
                # request, so the spend is settled at that bound rather
                # than left reserved forever. The serving attestation stays
                # invalid — an unverifiable usage cannot attest a review —
                # so the response is still refused, but the money is
                # accounted for instead of stranding the job.
                unsettled_details = response_identity | {
                    "model": getattr(response, "model", None),
                    "provider": slug,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cost_basis": RESERVATION_MAXIMUM_COST_BASIS,
                    "actual_cost_usd": str(maximum_charge),
                    "attestation_valid": False,
                    "usage_error": "missing or out-of-bound OpenAI token usage",
                }
                budget.record_response(attempt_id, unsettled_details)
                budget.settle(attempt_id, maximum_charge, details=unsettled_details)
                raise SpendAttemptUnsettled(
                    "OpenAI response has no safely settleable usage; spend settled "
                    "at the reservation bound and the review is refused",
                    recoverable=False,
                )
            actual_cost = bounds.upper_charge(prompt_tokens, completion_tokens)
            actual_model = getattr(response, "model", None)
            # Validity includes not-truncated at the journal stage (#1033):
            # a crash between this record_response and the settle-fold
            # below must not leave a journal recovery reads as valid.
            # The operator-hosted local route requests the placeholder
            # "auto" and the endpoint itself chooses (and reports) the
            # concrete served model — LibrePool, Ollama, and vLLM never
            # echo "auto" back — so for that route any non-empty reported
            # model attests, recorded verbatim below (#1903, live
            # #1894/#1895). The local price bound is $0 regardless of
            # model, so equality would buy no money protection. Priced
            # direct routes keep strict equality with the priced request.
            served_matches = actual_model == model or (
                route.provider == "local"
                and isinstance(actual_model, str)
                and bool(actual_model.strip())
            )
            valid = (
                served_matches
                and completion_tokens <= budget.max_completion_tokens
                and not unusable
            )
            details = response_identity | {
                "model": actual_model,
                "provider": slug,
                "quantization": bounds.quantization,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "actual_cost_usd": str(actual_cost),
                "cost_basis": "conservative_uncached_usage_upper_bound",
                "price_policy_id": bounds.price_policy_id,
                "attestation_valid": valid,
            }
            budget.record_response(attempt_id, details)
        if actual_cost is None:
            # The provider billed the request but reported no usable cost,
            # and no independent record is available yet. The reservation
            # is the conservative upper bound for this request, so the spend
            # is settled at that bound rather than left reserved forever.
            # The serving attestation stays invalid — an unverifiable cost
            # cannot attest a review — so the response is still refused,
            # but the money is accounted for instead of stranding the job.
            unsettled_details = dict(details) | {
                "cost_basis": RESERVATION_MAXIMUM_COST_BASIS,
                "actual_cost_usd": str(maximum_charge),
                "attestation_valid": False,
            }
            budget.settle(attempt_id, maximum_charge, details=unsettled_details)
            raise SpendAttemptUnsettled(
                "provider response has no reportable cost; spend settled at the "
                "reservation bound and the review is refused",
                recoverable=False,
            )
        if unusable:
            # Fold truncation/emptiness into attestation before settle
            # (#994/#1539): a settled unusable answer must never be
            # resurrected by cached_response/recovery as a valid review.
            details = dict(details)
            details["attestation_valid"] = False
            if maximum_charge == 0:
                # Nothing was billed, so this answer need not stand for the
                # job: superseded rows are skipped by recovery and attestation,
                # allow a resend, and let the sweep revive an aged block.
                details["resurrection_superseded"] = True
        budget.settle(attempt_id, actual_cost, details=details)
        if unusable:
            if truncated:
                reason = (
                    f"completion truncated at max_completion_tokens="
                    f"{budget.max_completion_tokens}"
                )
            elif refused:
                reason = "completion refused (finish_reason=content_filter)"
            else:
                reason = "completion is empty"
            raise SpendAttemptUnsettled(
                f"{reason}; spend settled, review refused",
                recoverable=False,
                free_resend=maximum_charge == 0,
            )
        if not details["attestation_valid"]:
            if details.get("cost_basis") == COST_SOURCES_DISAGREE_BASIS:
                reason = "the response and the generation record report different costs"
            else:
                reason = "served model/provider/usage differs from the priced request"
            raise SpendAttemptUnsettled(reason, recoverable=False)
        return content
    except (SpendAttemptUnsettled, SpendBreachError):
        # A committed breach (#655) is terminal and accounted for —
        # it must never be rewritten as a retryable unsettled attempt
        # claiming the reservation is retained.
        raise
    except Exception as e:  # noqa: BLE001 — preserve the reservation on any uncertain send
        status = getattr(e, "status_code", None)
        if (
            isinstance(status, bool)
            or not isinstance(status, int)
            or not 100 <= status <= 599
        ):
            status = None
        # A definitive gateway refusal (400/401/403/404/429) proves
        # the request was refused before dispatch — nothing was
        # billed. Release the reservation immediately so it never
        # strands the job, and carry the proof on the exception for
        # the caller's records (#653: 400/401/403 used to keep a
        # `reserved` attempt no retry could ever settle or release).
        # A 402 (payment required) deliberately retains: it is a
        # durable refusal, not a transient retry signal.
        #
        # A $0-bound reservation (maximum_charge == 0: the local route
        # or a free endpoint) releases on ANY send failure (#2287):
        # settlement can only ever account $0, so retaining the
        # reservation buys no money protection — yet it strands the
        # job `blocked` (the worker cannot prove the reserved attempt
        # unbilled) and stops the route chain falling through, all
        # for a transient 5xx/transport failure on a free endpoint.
        #
        # An upstream 5xx server error on any provider also releases:
        # the server failed before billing in the common case, and the
        # caller retries it up to the route's attempt cap. A priced
        # 402 (payment required) and ambiguous transport errors keep
        # the retain-and-age behaviour above.
        server_error = _is_server_error_status(status)
        release = (
            status in _PROVABLY_NOT_SENT_STATUSES or server_error or maximum_charge == 0
        )
        not_sent_proof = None
        release_failed = False
        if release:
            not_sent_proof = _safe_provider_error_context(e)
            reasons = []
            if server_error and status not in _PROVABLY_NOT_SENT_STATUSES:
                reasons.append("server-error")
            if maximum_charge == 0 and status not in _PROVABLY_NOT_SENT_STATUSES:
                reasons.append("zero-bound")
            if reasons:
                not_sent_proof = f"{not_sent_proof} {' '.join(reasons)}"
            try:
                budget.release(attempt_id, proof=not_sent_proof)
            except Exception:  # noqa: BLE001 — release is best-effort here
                logger.warning(
                    "release of provably-not-sent attempt %s failed", attempt_id
                )
                # The release FAILED, so the attempt is still reserved:
                # carrying the proof would make the route chain treat the
                # send as provably-not-sent while the worker's
                # SpendAttemptUnsettled loop still sees a reserved attempt
                # with no journalled response and forces recoverable=False
                # (#2287 review) — the blocked head this fix removes.
                # A proof may only ever mean "the reservation is released".
                not_sent_proof = None
                release_failed = True
            # #425: a failed release leaves the attempt reserved, so the
            # error must not be recoverable — the route chain would
            # burn every later route against that reservation.
            recoverable = not release_failed
        else:
            recoverable = status != 402
        outcome = (
            "reservation released"
            if not_sent_proof is not None
            else "reservation retained"
        )
        raise SpendAttemptUnsettled(
            f"budgeted request {attempt_id} may be billed; "
            f"{_safe_provider_error_context(e)}; {outcome}",
            recoverable=recoverable,
            status_code=status,
            not_sent_proof=not_sent_proof,
            retry_after_s=_retry_after_seconds(e),
        ) from None
    finally:
        try:
            client.close()
        except Exception as e:  # noqa: BLE001 — closing cannot undo a settled response
            logger.warning("budgeted model client close failed (%s)", log_safe(e))


def _journalled_inline_spend_facts(identity: dict) -> dict:
    """Rebuild the inline spend facts from the journalled response identity.

    The facts were journalled with the response so that crash recovery can
    settle the spend offline, without the generation record. A journal
    written before this field existed yields no facts, and the caller
    fails to settle rather than guessing an amount.
    """
    raw = identity.get("inline_spend_facts")
    if not isinstance(raw, dict):
        return {}
    facts: dict = {}

    cost = raw.get("total_cost")
    if isinstance(cost, str) and cost.strip():
        try:
            amount = Decimal(cost)
        except (InvalidOperation, TypeError, ValueError):
            amount = None
        if amount is not None and amount.is_finite() and amount >= 0:
            facts["total_cost"] = amount

    provider = raw.get("provider_name")
    if isinstance(provider, str) and provider.strip():
        facts["provider_name"] = provider.strip()

    served_models = raw.get("served_models")
    if isinstance(served_models, list):
        # Strip entries (#863): legacy journals stored raw names;
        # rebuilt facts must equal the normalized live facts.
        models = [
            entry.strip()
            for entry in served_models
            if isinstance(entry, str) and entry.strip()
        ]
        if models:
            facts["served_models"] = models

    selected_model = raw.get("selected_model")
    if isinstance(selected_model, str) and selected_model.strip():
        facts["selected_model"] = selected_model.strip()

    prompt_tokens = raw.get("inline_prompt_tokens")
    if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
        facts["inline_prompt_tokens"] = prompt_tokens
    completion_tokens = raw.get("inline_completion_tokens")
    if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool):
        facts["inline_completion_tokens"] = completion_tokens
    return facts


def _journalled_served_model_names(
    identity: dict,
    base_url: str,
    api_key: str,
    requested_model: str,
) -> tuple[str, ...]:
    """The accepted served-model names for a journalled OpenRouter response.

    A response journalled by the current code carries the names the
    catalog named for the route it was priced against, so recovery is
    offline. A journal written before that field existed carries no
    names, and only then is the legacy slug lookup consulted.
    """
    names = identity.get("served_model_names")
    if isinstance(names, list) and all(isinstance(n, str) for n in names):
        return tuple(names)
    # #1373: a corrupt non-str requested_model must not crash the legacy
    # slug lookup during recovery.
    if not isinstance(requested_model, str):
        requested_model = ""
    slug = providers.canonical_model_slug(base_url, requested_model, api_key)
    if not slug:
        return ()
    names_out = [slug]
    # #1006: for a variant request (`:free`) the live canonical_slug
    # drops the suffix the served model carries, so accept both the
    # suffixed and unsuffixed forms (and vice versa if the canonical
    # already carries the requested variant suffix).
    if ":" in requested_model:
        variant = requested_model.rsplit(":", 1)[1]
        if variant:
            suffix = f":{variant}"
            alt = slug.removesuffix(suffix) if slug.endswith(suffix) else slug + suffix
            if alt != slug:
                names_out.append(alt)
    return tuple(names_out)


def _recover_budgeted_response(
    budget: ReviewBudget,
    routes: tuple[Route, ...],
    messages: list[dict],
    prompt_version: str,
    reasoning: str | None,
) -> str | None:
    """Settle a response whose generation id was journaled before a crash."""
    for attempt in budget.ledger.spend_attempts(budget.job_id):
        # #1373: a corrupt ledger row (non-dict attempt/details) used to
        # escape as raw TypeError/AttributeError/KeyError from chat();
        # fail closed as a typed refusal like the missing-identity branch.
        # Never skip such a row: it may be a reservation whose request was
        # sent, and skipping it would pay for the same review again.
        if not isinstance(attempt, dict):
            raise SpendAttemptUnsettled(
                "prior spend attempt has no recoverable response identity; "
                "reservation retained",
                recoverable=False,
            )
        if attempt.get("state") != "reserved":
            continue
        identity = attempt.get("details")
        if not isinstance(identity, dict) or not isinstance(
            attempt.get("attempt_id"), str
        ):
            raise SpendAttemptUnsettled(
                "prior request has no recoverable response identity; "
                "reservation retained",
                recoverable=False,
            )
        generation_id = identity.get("generation_id")
        content = identity.get("response_content")
        route_index = identity.get("route_index")
        if (
            not isinstance(generation_id, str)
            or not isinstance(content, str)
            or isinstance(route_index, bool)
            or not isinstance(route_index, int)
            or not 0 <= route_index < len(routes)
        ):
            raise SpendAttemptUnsettled(
                "prior request has no recoverable response identity; reservation retained",
                recoverable=False,
            )
        route = routes[route_index]
        if route.base_url != identity.get("base_url"):
            raise SpendAttemptUnsettled(
                "prior request route no longer matches; reservation retained",
                recoverable=False,
            )
        if providers.is_openrouter(route.base_url):
            try:
                stats = None
                # The journalled response carries its own cost and serving
                # identity, so the record is a cross-check, not a
                # prerequisite: read it once, and wait for it only when the
                # journal has no inline facts to fall back on (a journal
                # written before they were journalled).
                journalled_facts = _journalled_inline_spend_facts(identity)
                if not isinstance(journalled_facts, dict):
                    # Defensive: a non-dict/None helper result must behave
                    # like no inline facts (truthiness check before the
                    # #1589 change tolerated it).
                    journalled_facts = {}
                try:
                    stats = providers.get_generation_stats(
                        route.base_url,
                        route.api_key,
                        generation_id,
                        wait_s=0 if "total_cost" in journalled_facts else 62.0,
                    )
                except Exception as exc:  # noqa: BLE001 — a cross-check, not a source
                    logger.info(
                        "generation record not yet visible for %s (%s); settling "
                        "from the journalled response facts",
                        generation_id,
                        log_safe(type(exc).__name__),
                    )
                price_policy_id, quantization = (
                    providers.openrouter_attestation_identity()
                )
                # The accepted served-model names were journalled with the
                # response, so recovery rebuilds the same attestation with no
                # live catalog lookup. A journal written before that field
                # existed falls back to the legacy slug resolution.
                #
                # The completion bound is the journalled one too (#686): the
                # live request was sent and billed under the cap recorded in
                # the journal. Re-bounding it with the current budget cap
                # settles a paid response with a false attestation whenever
                # REVIEW_MAX_COMPLETION_TOKENS changed during the crash
                # window, and overwrites the journalled cap in the settle
                # details, so restoring the cap never heals it. A missing or
                # corrupt journalled cap reads as -1 (attestation invalid,
                # mirroring the max_prompt_tokens fallback) rather than
                # promoting a stale cap.
                journalled_max_completion_tokens = identity.get("max_completion_tokens")
                if isinstance(journalled_max_completion_tokens, bool) or not isinstance(
                    journalled_max_completion_tokens, int
                ):
                    journalled_max_completion_tokens = -1
                recovered_cost, details = _openrouter_spend_attestation(
                    inline_facts=journalled_facts,
                    stats=stats,
                    generation_id=generation_id,
                    content=content,
                    model=identity.get("requested_model", ""),
                    slug=identity.get("requested_provider", ""),
                    max_prompt_tokens=identity.get("max_prompt_tokens", -1),
                    max_completion_tokens=journalled_max_completion_tokens,
                    served_model_names=_journalled_served_model_names(
                        identity,
                        route.base_url,
                        route.api_key,
                        identity.get("requested_model", ""),
                    ),
                    quantization=quantization,
                    price_policy_id=price_policy_id,
                )
                if recovered_cost is None:
                    # Facts without a cost cannot settle; the generation
                    # record still never appeared. Mirror the direct-OpenAI
                    # recovery (#1035): settle at the reservation maximum,
                    # which bounds the real charge from above, and refuse
                    # the attestation so the review is not served. A journal
                    # without a usable reservation still fails closed (#1589).
                    try:
                        reserved_cost = Decimal(str(attempt["reserved_usd"]))
                    except Exception:
                        reserved_cost = None
                    if (
                        reserved_cost is None
                        or not reserved_cost.is_finite()
                        or reserved_cost < 0
                    ):
                        raise ValueError(
                            "no reportable cost in the journalled response"
                        )
                    recovered_cost = reserved_cost
                    details = dict(details)
                    details["actual_cost_usd"] = str(reserved_cost)
                    details["cost_basis"] = RESERVATION_MAXIMUM_COST_BASIS
                    details["attestation_valid"] = False
                if identity.get("truncated") is True:
                    details = dict(details)
                    details["attestation_valid"] = False
                budget.settle(attempt["attempt_id"], recovered_cost, details=details)
            except (SpendAttemptUnsettled, SpendBreachError):
                raise
            except Exception:  # noqa: BLE001 — never release or resend unresolved spend
                raise SpendAttemptUnsettled(
                    "prior response cost could not be reconciled; reservation retained"
                ) from None
        elif (
            not providers.is_openrouter(route.base_url)
            and identity.get("requested_provider") == route.provider
        ):
            try:
                requested_model = identity.get("requested_model")
                if not isinstance(requested_model, str):
                    raise ValueError("saved direct response model is missing")
                temperature = providers.chat_temperature_for_request(
                    route.provider, route.base_url, requested_model, reasoning
                )
                bounds = providers.direct_cost_bounds(
                    route.provider, route.base_url, requested_model, messages
                )
                prompt_tokens = _usage_token_count(identity, "prompt_tokens")
                completion_tokens = _usage_token_count(identity, "completion_tokens")
                expected_fingerprint = _budget_request_fingerprint(
                    requested_model,
                    prompt_version,
                    reasoning,
                    messages,
                    route.provider,
                    budget.max_completion_tokens,
                    bounds.completion_limit_parameter,
                    temperature,
                    budget.pass_mode,
                )
                # Token counts are required ONLY for usage pricing. The
                # reservation-maximum branch below was journalled precisely
                # because usage was missing/unverifiable, so requiring both
                # counts here strands that journal forever (#1035): the
                # attempt stays reserved and no later recovery can settle
                # it. The max-basis branch instead bounds the recorded
                # charge against the durable reservation.
                usage_basis = (
                    identity.get("cost_basis")
                    == "conservative_uncached_usage_upper_bound"
                )
                if (
                    requested_model not in route.models
                    or identity.get("temperature") != temperature
                    or (
                        usage_basis
                        and (prompt_tokens is None or completion_tokens is None)
                    )
                    or identity.get("request_fingerprint") != expected_fingerprint
                    or identity.get("max_prompt_tokens") != bounds.max_prompt_tokens
                    or identity.get("max_completion_tokens")
                    != budget.max_completion_tokens
                    or identity.get("completion_limit_parameter")
                    != bounds.completion_limit_parameter
                    or identity.get("price_policy_id") != bounds.price_policy_id
                    or identity.get("provider") != route.provider
                    or identity.get("quantization") != bounds.quantization
                    or identity.get("cost_basis")
                    not in {
                        "conservative_uncached_usage_upper_bound",
                        RESERVATION_MAXIMUM_COST_BASIS,
                    }
                    or not isinstance(identity.get("attestation_valid"), bool)
                ):
                    raise ValueError(
                        "saved direct response identity does not match the request"
                    )
                # #1373: finite-only allowed a negative journalled charge
                # through to a negative settle; _finite_cost rejects it
                # (finite and >= 0) before any settle is recorded.
                saved_cost = _finite_cost(identity.get("actual_cost_usd"))
                if saved_cost is None:
                    raise ValueError("saved direct usage cost is unavailable")
                if (
                    identity.get("cost_basis")
                    == "conservative_uncached_usage_upper_bound"
                ):
                    actual_cost = bounds.upper_charge(prompt_tokens, completion_tokens)
                    if saved_cost != actual_cost:
                        raise ValueError(
                            "saved direct usage cost does not match its price bound"
                        )
                else:
                    # The usage was never verifiable, so the spend was
                    # settled at the reservation maximum, which bounds the
                    # real charge from above. Verify the journalled charge
                    # against the durable reservation before settling at
                    # it: a charge above the amount actually reserved
                    # cannot be honored (#1035).
                    try:
                        reserved_cost = Decimal(str(attempt["reserved_usd"]))
                    except Exception:
                        reserved_cost = None
                    if (
                        reserved_cost is None
                        or not reserved_cost.is_finite()
                        or saved_cost > reserved_cost
                    ):
                        raise ValueError(
                            "saved direct maximum charge exceeds its reservation"
                        )
                    actual_cost = saved_cost
                details = identity
                # Re-derive the served model exactly like the live
                # path (actual_model == model, #859): the live path
                # folds a mismatch into attestation validity (spend
                # settles, content refused), so recovery does the
                # same — a foreign/absent journalled model invalidates
                # the attestation instead of stranding the spend by
                # blocking the settle.
                served_model = identity.get("model")
                served_matches = served_model == requested_model or (
                    route.provider == "local"
                    and isinstance(served_model, str)
                    and bool(served_model.strip())
                )
                if not served_matches:
                    details = dict(details)
                    details["attestation_valid"] = False
                # Mirror the OpenRouter branch (#1033): a journalled
                # length-truncated response is settled at its usage
                # charge but its attestation is invalidated, so the
                # post-settle refusal below fires instead of returning
                # partial content. (New journals already carry
                # attestation_valid=False; this covers journals written
                # before the journal-stage fix.)
                if identity.get("truncated") is True:
                    details = dict(details)
                    details["attestation_valid"] = False
                budget.settle(attempt["attempt_id"], actual_cost, details=details)
            except (SpendAttemptUnsettled, SpendBreachError):
                raise
            except Exception:  # noqa: BLE001 — never release or resend unresolved spend
                raise SpendAttemptUnsettled(
                    "prior direct response cost could not be reconciled; reservation retained",
                    recoverable=False,
                ) from None
        else:
            raise SpendAttemptUnsettled(
                "prior request route no longer matches; reservation retained",
                recoverable=False,
            )
        if not details["attestation_valid"]:
            if details.get("cost_basis") == COST_SOURCES_DISAGREE_BASIS:
                reason = (
                    "the journalled response and the generation record report "
                    "different costs"
                )
            else:
                reason = "recovered response lacks a valid serving attestation"
            raise SpendAttemptUnsettled(reason, recoverable=False)
    # Fail closed on an open reservation/breach or an unattested newest
    # settlement, then reuse a settled answer only when it belongs to
    # THIS request (#2265). A job budget covers several distinct
    # request fingerprints (verify pass after review; per-file/experts
    # batches), so a settled answer for a different request must be
    # skipped — not raised as a refusal — letting the caller reserve a
    # fresh attempt for its own request.
    if budget.cached_response() is None:
        return None
    for attempt in reversed(budget.ledger.spend_attempts(budget.job_id)):
        if not isinstance(attempt, dict):
            continue
        if attempt.get("state") != "settled":
            continue
        details = attempt.get("details")
        # #1905: a resurrection-superseded settlement (#1838/#1904) is
        # accounted-but-unusable — cached_response already skipped it
        # when it returned the older valid content above; skip it here
        # too instead of failing reuse on its superseded fingerprint.
        if isinstance(details, dict) and details.get("resurrection_superseded") is True:
            continue
        if not isinstance(details, dict):
            continue
        # #687: an invalid/unattested settlement can never be reused;
        # skip it before route matching so its (possibly stale) route or
        # fingerprint cannot block reuse of an older valid matching answer.
        content = details.get("response_content")
        if details.get("attestation_valid") is not True or not isinstance(content, str):
            continue
        requested_model = details.get("requested_model")
        if not isinstance(requested_model, str):
            requested_model = None
        requested_provider = details.get("requested_provider")
        if not isinstance(requested_provider, str):
            requested_provider = None
        base_url = details.get("base_url")
        matching_route = next(
            (
                route
                for route in routes
                if route.base_url == base_url
                and requested_model in route.models
                and (
                    (
                        route.provider == "openai"
                        and providers.is_direct_openai_base_url(route.base_url)
                        and isinstance(requested_provider, str)
                        and requested_provider.casefold() == "openai"
                    )
                    or (
                        providers.is_openrouter(route.base_url)
                        and not route.allowed_providers
                    )
                    or (
                        bool(route.allowed_providers)
                        and isinstance(requested_provider, str)
                        and any(
                            requested_provider.casefold() == provider.casefold()
                            for provider in route.allowed_providers
                        )
                    )
                    # #2263: a direct non-OpenRouter route (local — or
                    # any operator-configured provider) journals its
                    # route.provider as requested_provider; the old
                    # disjuncts only covered openai-direct and
                    # OpenRouter pins, so local stayed matched at
                    # matching_route=None and every retry of a settled
                    # local response failed unrecoverably.
                    or (
                        not providers.is_openrouter(route.base_url)
                        and isinstance(requested_provider, str)
                        and requested_provider.casefold() == route.provider.casefold()
                    )
                )
            ),
            None,
        )
        if matching_route is None:
            raise SpendAttemptUnsettled(
                "settled response no longer matches the configured route",
                recoverable=False,
            )
        temperature = providers.chat_temperature_for_request(
            matching_route.provider,
            matching_route.base_url,
            requested_model or "",
            reasoning,
        )
        expected = _budget_request_fingerprint(
            requested_model or "",
            prompt_version,
            reasoning,
            messages,
            requested_provider or "",
            budget.max_completion_tokens,
            details.get("completion_limit_parameter", ""),
            temperature,
            budget.pass_mode,
        )
        if (
            details.get("temperature") != temperature
            or details.get("request_fingerprint") != expected
        ):
            # This settled answer belongs to a different request in the
            # same job budget: keep scanning for one that matches the
            # current request, and if none does return None so chat()
            # reserves and sends a fresh attempt (#2265).
            continue
        return content
    return None


def chat(
    messages: list[dict],
    settings: Settings,
    prompt_version: str,
    *,
    budget: ReviewBudget | None = None,
) -> str:
    """Return the assistant message content, cached to data/cache/.

    Legacy calls try routes in order, serve the ordinary response cache,
    and reconcile batch answers. Budgeted delivery calls recover only a
    durable result whose fingerprint and attestation match; they bypass
    the ordinary cache and batch path. A budgeted fallback is allowed
    only before a send is reserved; a possibly-sent request stops the
    chain until its spend is reconciled.
    """
    routes = settings.routes or (
        Route(
            provider="legacy",
            base_url=settings.base_url,
            models=(settings.model,),
            api_key=settings.api_key,
        ),
    )
    if budget is not None:
        cached = _recover_budgeted_response(
            budget, routes, messages, prompt_version, settings.reasoning
        )
        if cached is not None:
            return cached
    or_route = next((r for r in routes if providers.is_openrouter(r.base_url)), None)
    if or_route is not None and budget is None:
        try:
            batch.reconcile(or_route.base_url, or_route.api_key)
        except Exception as e:  # noqa: BLE001 — ledger housekeeping never blocks
            logger.warning("batch reconcile failed (%s) — continuing", log_safe(e))
    last_err: Exception | None = None
    # #2098: the chain's transient failure (a route that proved NOT
    # SENT — nothing billed) outranks a later route's deterministic
    # refusal. Raises UnpriceableRoute only when no route in the chain
    # was merely rate-limited, so the worker retries a clearing 429
    # instead of blocking the job forever.
    not_sent_err: SpendAttemptUnsettled | None = None
    for route_index, route in enumerate(routes):
        resolved_pin: str | None = None
        if budget is None:
            # Resolve the winner (and hence its pin) BEFORE the sweep
            # (#981): the read key includes the pin, so a flipped
            # cheapest provider/allowlist misses and re-sends under
            # the new pin instead of serving the old provider's
            # answer. Resolution failure degrades to unpinned keys,
            # and the loop below re-resolves for the send, raising
            # for real when the catalog is actually needed.
            probe_model, probe_slug = None, None
            try:
                probe_model, probe_slug, _probe_rate = _resolve_target(
                    route, messages, None
                )
            except Exception as e:  # noqa: BLE001 — degrade, send path decides
                logger.debug("pre-sweep target resolution failed (%s)", log_safe(e))
            # Sweep every member: the winner under its resolved pin,
            # other members under their own would-be pin (unpinned ""
            # when the catalog cannot price them). A flipped pin thus
            # misses its own entry while a non-winner's cached answer
            # still serves the price-flip reuse path.
            for member in route.models:
                if member == probe_model:
                    # Winner pin propagates OverBudgetError: a known
                    # over-cap winner must refuse even on the sweep
                    # path (no cache interaction yet — matches the
                    # send-path gate). Only when a cached winner entry
                    # exists does service proceed, and that check is
                    # the read below; to keep leg-b ("cached beats
                    # over-cap winner") a refusal here must not fire
                    # before the cached check. So resolve leniently,
                    # then re-raise in the send path if uncached.
                    try:
                        member_pin = _pin_slug(
                            route, member, settings, messages, probe_slug
                        )
                    except Exception:  # noqa: BLE001 — defer to send gate
                        # #1400: an over-cap price flip on a single-model
                        # route (probe_slug=None) raised inside the sweep
                        # and erased the pin to "", missing a cached
                        # answer filed under the priced slug. The cap
                        # gates the RPC, not the cache: learn the slug
                        # ignoring max_rate so the cached entry still
                        # serves; the strict send path re-raises if
                        # uncached.
                        member_pin = _pin_slug_lenient(route, member, messages)
                    resolved_pin = member_pin
                else:
                    try:
                        member_pin = _pin_slug(route, member, settings, messages, None)
                    except Exception:  # noqa: BLE001 — catalog: unpinned
                        member_pin = ""
                # Batch keys are pin-independent (#1540): sweep the
                # logical key so a filed batch answer is found after a
                # pin flip (and before any over-cap send gate).
                cache_pin = "" if member.endswith(":batch") else member_pin
                try:
                    cache_key = cache.cache_key(
                        member,
                        prompt_version,
                        settings.reasoning,
                        messages,
                        route=_route_cache_identity(route, member, settings.reasoning),
                        pin=cache_pin,
                    )
                    hit = cache.read(cache_key)
                    if (
                        hit is not None
                        and member.endswith(":batch")
                        and not batch.cached_owner_allows(
                            cache_key,
                            route.base_url,
                            [member_pin] if member_pin else None,
                        )
                    ):
                        # The pin-independent batch key can hold an answer
                        # another provider produced; never serve it across
                        # pins (#1540 Pascal review) — fall through so the
                        # send path raises the #983 cross-pin refusal.
                        hit = None
                except cache.UnkeyableMessages:
                    # Hostile messages (#1243): unkeyable input is a
                    # cache miss, never a chat()-killing crash — the
                    # send path's own guards refuse the route instead.
                    hit = None
                if hit is not None:
                    return hit
        try:
            model, slug, rate = _resolve_target(route, messages, budget)
            sweep_pin = resolved_pin
            if budget is None:
                # Strict re-resolution for the send (pin passed to
                # _call_route): OverBudgetError from a known over-cap
                # winner refuses here, after the sweep had its chance
                # to serve a cached answer (#981 leg-b). TTL-cached
                # catalog makes this a dict hit, not a re-fetch.
                sweep_pin = _pin_slug(route, model, settings, messages, slug)
            content = _call_route(
                route,
                messages,
                settings,
                model,
                slug,
                rate,
                prompt_version,
                list(routes),
                budget,
                route_index,
                pin_slug=sweep_pin if budget is None else None,
            )
        except SpendAttemptUnsettled as exc:
            # A provably-not-sent refusal releases the reservation;
            # fall back to the next route in the chain instead of halting.
            # A proof is carried only when the reservation was released
            # (definitive refusal, an upstream 5xx, or a $0-bound release
            # at any status, #2287), so it counts even outside the status
            # set. This status-agnostic gate is also the single fall-back
            # owner for budgeted calls now (#2264): proof-bearing 5xx,
            # 402 and local-provider failures still fall through to the
            # next route instead of aborting the review.
            if exc.recoverable and exc.not_sent_proof is not None:
                logger.warning(
                    "route %s@%s provably-not-sent %s (%s) — trying next route",
                    route.model,
                    route.provider,
                    log_safe(exc.status_code),
                    log_safe(exc.not_sent_proof),
                )
                last_err = exc
                not_sent_err = exc
                continue
            raise
        except SpendBreachError:
            # #668: a committed breach is terminal and accounted for — it
            # must not fall through to the next route (which would only be
            # reclassified/refused from the breached ledger state).
            raise
        except Exception as e:  # noqa: BLE001 — try the next route in the chain
            last_err = e
            logger.warning(
                "route %s@%s failed (%s) — trying next route",
                route.model,
                route.provider,
                log_safe(e),
            )
            continue
        if budget is None:
            # Only the legacy path writes the ordinary response cache
            # (#164): a budgeted _call_route may have fallen back
            # through routes internally and answered with a later
            # route's model, while `model` here is the FIRST route's
            # resolved target — filing that content under this key
            # poisoned the cache (a later legacy call for model-a
            # would serve model-b's answer at $0). Budgeted recovery
            # is durable via the budget ledger's attested response
            # (_recover_budgeted_response), which never touches this
            # cache; unkeyable messages simply never cache (#1243).
            # #1371: the send used sweep_pin as the pin (including the
            # deliberately-unpinned ""). Re-resolving after the billed
            # RPC both risked raising OverBudgetError on an expired
            # catalog (discarding the paid answer) and filed the answer
            # under a pin that was never sent. Reuse the send pin.
            write_pin = (
                sweep_pin
                if sweep_pin is not None
                else _pin_slug(route, model, settings, messages, slug)
            )
            if model.endswith(":batch"):
                # Consistent with the sweep and the batch ledger (#1540):
                # batch answers live at the pin-independent logical key;
                # `batch.cached_owner_allows` enforces the producing pin
                # on every read instead of keying by the ephemeral pin.
                write_pin = ""
            try:
                cache.write(
                    cache.cache_key(
                        model,
                        prompt_version,
                        settings.reasoning,
                        messages,
                        route=_route_cache_identity(route, model, settings.reasoning),
                        pin=write_pin,
                    ),
                    content,
                )
            except cache.UnkeyableMessages:
                pass
        return content
    # Only prefer the chain's provably-not-sent refusal over a later
    # deterministic refusal (UnpriceableRoute), never over a genuine
    # non-transient failure from a later route (review finding on
    # #2100): masking an auth/config error with route 0's clearing 429
    # hides the real failure from the worker and logs.
    if not_sent_err is not None and (
        last_err is None or isinstance(last_err, providers.UnpriceableRoute)
    ):
        raise not_sent_err
    raise last_err if last_err else RuntimeError("no routes configured")
