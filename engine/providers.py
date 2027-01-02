"""Cheapest-provider routing for OpenRouter routes.

OpenRouter serves one model from many providers at different prices, and
its default routing picks its own preferred provider — not the cheapest.
A ``:floor`` model slug pins the cheapest *quantization* on the default
provider; it does not select a provider, which is why the benchmark kept
billing the default route. The supported mechanism is the top-level
``provider`` body field: ``{"only": [slug], "allow_fallbacks": false}``.

The catalog is ``GET {base_url}/models/{model}/endpoints`` — every
provider serving the model with its own per-token pricing. It keys on
the FULL model ref: variant suffixes own their endpoint lists
(``:free``, ``:floor`` and ``:batch`` each serve a different — for
:batch, half-price — provider set; verified live), and a variant with
an empty catalog simply does not rank rather than inheriting the base
id's prices (the incident where a free variant priced at the paid
base's $1.08/Mtok). The pin picks
the cheapest by blended rate: equal weight on prompt and completion
price. Equal weights match the measured workload: the largest real
prompts were 14.2K tokens in / 15.4K out (reasoning is billed as
completion on OpenRouter), i.e. ~1:1, and for the benchmark model the
winner is cheapest on both dimensions, so the ranking is insensitive to
the exact split.

Eligibility, before price is compared:

- ``status`` must be 0. A disrupted provider plus ``allow_fallbacks:
  false`` strands the request — the cheapest live endpoint for the
  benchmark model is currently ``-2``, so this filter is load-bearing,
  not defensive.
- Stated capacity (``min(max_prompt_tokens, context_length)``) must fit
  the estimated prompt at a 90% budget margin. Providers genuinely
  serve the same model at different context sizes; a pin on a provider
  too small for the prompt fails outright when fallbacks are disabled.
  Endpoints that state no capacity stay eligible — the filter acts only
  on data the payload provides.
- Pricing must be finite. ``float("NaN")`` parses, and NaN comparisons
  are always false, so a NaN-priced candidate would silently win the
  ``min``; an oversized integer rate overflows ``float()``.

Route groups rank one level up on the same rules: a route may list
several models (and optionally restrict the upstream providers), and the
blended rate of each candidate's cheapest eligible endpoint decides
which model+provider pair carries the RPC. Equal rates — several free
models, for instance — break on the endpoint's reported latency (lower
wins), then throughput (higher wins): the ``latency_last_30m`` /
``throughput_last_30m`` p50 stats (a flat ``latency``/``throughput``
number is honored too); endpoints that do not report the metadata rank
last, and a full tie keeps the configured candidate order. Because the
cheapest candidate is picked first, a cap (MAX_BLENDED_RATE)
only needs to be checked against that minimum: if even the cheapest is
above the cap, every candidate is, and the route refuses (OverBudgetError)
rather than silently overbilling.

``allow_fallbacks: false`` is deliberate: a silent provider substitution
would bill a provider nobody chose (the incident-2 failure mode).
Reliability comes from the route chain in client.chat — a pin that
cannot be served fails the request and the next route runs.

Failure policy: a catalog fetch that fails (offline, 401, 404, unknown
model) — and a catalog with no eligible endpoint — degrades to an
unpinned call with a warning. Cost control is best-effort — a failed
review costs more than a pricier provider. The cap is the exception in
one direction only: when the catalog is readable and the price is known
to exceed the cap, the route refuses; an unmeasurable price never blocks
a call.

Caching: the catalog is fetched at most once per (base_url, model) per
TTL window (default 1h). Empty results are cached too — a model that is
not on OpenRouter 404s on every call otherwise, and a transient catalog
failure costs at most one hour of unpinned routing before self-healing.
Eligibility is re-evaluated per request against the cached catalog, so a
prompt-size change re-selects without a re-fetch. A group's per-model
fetches run in a bounded parallel burst, so a cold cache against a dead
API costs one timeout window, not one per candidate.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import math
import re
import threading
import time
import urllib.error
import zlib
import urllib.request
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, Overflow, ROUND_CEILING
from typing import NamedTuple
from urllib.parse import quote, urlencode, urlsplit

from .safe_repr import log_safe

logger = logging.getLogger(__name__)

# Equal-weight blend — see module docstring for why.
_PROMPT_WEIGHT = 0.5
_COMPLETION_WEIGHT = 0.5

# Usable fraction of a stated capacity. The prompt-size estimate is a
# chars-per-token heuristic and undercounts some tokenizers, so the
# budget is applied below the stated ceiling.
CAPACITY_MARGIN = 0.9

# Conservative chars-per-token for capacity estimation: code is denser
# than English prose (~4 chars/token), and overestimating the prompt
# only moves the pin to a roomier provider.
_CHARS_PER_TOKEN = 3

# Catalog freshness window, seconds. Prices change on outages and
# contract changes, not on a clock; an hour bounds staleness cheaply.
CATALOG_TTL_S = 3600.0

# In-memory catalog caches are bounded and lock-guarded (#56): the
# lock covers only dict check/insert (never the network fetch),
# and overflow clears the cache rather than growing forever.
# Catalog fetches are single-flighted per key (#606): concurrent
# cold misses for the same (base_url, model) share ONE fetch — a
# leader fetches outside the lock while followers wait on its
# Event, then re-read the cache. Distinct keys still fetch in
# parallel, so the _catalogs cold burst stays a burst.
_CATALOG_CACHE_LOCK = threading.Lock()
_ENDPOINT_FLIGHTS: dict[tuple[str, str, str], threading.Event] = {}
_MAX_CATALOG_CACHE_ENTRIES = 64
_MAX_SLUG_CACHE_ENTRIES = 256


def _bounded_cache_get(cache: dict, key):
    with _CATALOG_CACHE_LOCK:
        return cache.get(key)


def _fetch_endpoints_cached(base_url: str, model: str, api_key: str) -> list[dict]:
    """Endpoints for (base_url, model, api_key), TTL-cached and single-flighted.

    On a cold/stale entry exactly one caller (the leader) fetches;
    concurrent callers for the same key wait on the leader's Event
    and then re-read the cache instead of issuing duplicate fetches
    (#606). The lock never covers the fetch itself, and distinct
    keys fetch in parallel. `fetch_endpoints` never raises (failures
    degrade to []), so the leader always completes; if it somehow
    did not populate the cache, a follower loops and becomes the
    next leader rather than returning nothing.
    """
    # The api_key is part of the key (#1652): a 401 degrades to [] and
    # that [] is cached for the full TTL, so keying on (base_url, model)
    # alone let a failed credential poison a second route carrying the
    # same base+model with a good key inside one chat() call — the good
    # key was never issued a fetch and the budgeted chain failed closed.
    key = (base_url, model, api_key)
    while True:
        cached = _bounded_cache_get(_catalog_cache, key)
        now = time.monotonic()
        if cached is not None and now - cached[0] < CATALOG_TTL_S:
            return cached[1]
        # Registration through cleanup in ONE try/finally (#614
        # review): an async exception (KeyboardInterrupt/SystemExit)
        # in the gap between registering and entering the fetch
        # would otherwise strand a never-set Event and wedge this
        # (base_url, model) key for the process's lifetime. The
        # finally is identity-guarded so a follower's exit never
        # tears down the leader's entry.
        my_flight = threading.Event()
        try:
            with _CATALOG_CACHE_LOCK:
                # Double-check under the lock (#1038): the read above is
                # a stale snapshot — a fetch that completed between that
                # read and this registration must be honored here, or the
                # delayed caller becomes a second leader and overwrites
                # the fresh entry (possibly with []). Read the dict
                # directly: _bounded_cache_get acquires this same
                # non-reentrant lock.
                current = _catalog_cache.get(key)
                if (
                    current is not None
                    and time.monotonic() - current[0] < CATALOG_TTL_S
                ):
                    return current[1]
                flight = _ENDPOINT_FLIGHTS.setdefault(key, my_flight)
            if flight is not my_flight:
                flight.wait()
                # #444: only non-empty catalogs are cached, so a follower
                # waking to no fresh entry shares the leader's empty
                # result instead of refetching in a serial cascade. The
                # leader fills the cache before it releases the flight, so
                # a non-empty result is always visible here.
                fresh = _bounded_cache_get(_catalog_cache, key)
                if fresh is not None and time.monotonic() - fresh[0] < CATALOG_TTL_S:
                    return fresh[1]
                return []
            endpoints = fetch_endpoints(base_url, model, api_key)
            if endpoints:
                # #444: a transient failure degrades to [] — never pin an
                # empty catalog in the TTL cache; a later call refetches.
                _bounded_cache_put(
                    _catalog_cache,
                    key,
                    (time.monotonic(), endpoints),
                    _MAX_CATALOG_CACHE_ENTRIES,
                )
            return endpoints
        finally:
            with _CATALOG_CACHE_LOCK:
                if _ENDPOINT_FLIGHTS.get(key) is my_flight:
                    del _ENDPOINT_FLIGHTS[key]
            my_flight.set()


def _bounded_cache_put(cache: dict, key, value, max_entries: int) -> None:
    with _CATALOG_CACHE_LOCK:
        if key in cache:
            # #1421: dict assignment to an existing key keeps its old
            # insertion position, so a just-refreshed entry still looked
            # "oldest" and got evicted while stale ones survived. Move it
            # to the end (most-recently-refreshed) on update.
            del cache[key]
        elif len(cache) >= max_entries:
            # Evict ONE oldest entry (#1047): clearing the whole cache on
            # the 65th distinct key discarded every warm entry and forced
            # a refetch per key on the next pass. Updates to existing keys
            # never evict. A non-positive bound keeps the old clear-all
            # fail-safe (no entry may be retained).
            if max_entries > 0:
                del cache[next(iter(cache))]
            else:
                cache.clear()
        cache[key] = value


# Canonical-slug resolution: OpenRouter serves the dated snapshot
# under a stable alias (z-ai/glm-5.3-flash -> ...-20260826) and
# reports the canonical slug in generation records. Successes are
# cached for the catalog TTL; failures (None) are cached for a short
# negative window so a downed /model endpoint is not retried (30s
# timeout + WARNING) on every crash-recovery entry, without pinning
# the failure for the whole positive TTL (#2054).
_canonical_slug_cache: dict[tuple[str, str, str], tuple[float, str | None]] = {}
_NEGATIVE_SLUG_TTL_S = 45.0
# Single-flight per (base_url, model, api_key), same pattern as
# _ENDPOINT_FLIGHTS (#606/#1652): concurrent cold-miss callers share one
# /model fetch instead of stampeding (#2054/#642). The credential is
# part of the key too: a 401/403 or timeout caches None for the
# negative window, so a failed credential must not poison a second
# route carrying the same base+model with a good key (#2202).
_SLUG_FLIGHTS: dict[tuple[str, str, str], threading.Event] = {}


def _validated_model_path(model: str) -> str | None:
    """Safe path form of a model id for catalog URLs (#365).

    Model ids are ``author/name[:variant]``, so slashes are structural and
    preserved. Traversal segments (``..``/``.``/empty), whitespace, control
    chars, query/fragment delimiters and backslashes are refused outright;
    remaining characters are percent-encoded per segment so reserved
    characters cannot escape the segment.
    """
    if not isinstance(model, str) or not model:
        return None
    for ch in model:
        code = ord(ch)
        if ch.isspace() or code < 0x20 or code == 0x7F:
            return None
    if "?" in model or "#" in model or "\\" in model:
        return None
    segments = model.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        return None
    return "/".join(quote(seg, safe=":") for seg in segments)


def canonical_model_slug(base_url: str, model: str, api_key: str) -> str | None:
    """The model's canonical (dated) slug, or None if unresolvable.

    Only the legacy crash-recovery path for journals written before the
    served-model names were journalled uses this; a live send reads its
    accepted names from the catalog it already priced against.
    """
    if not is_openrouter(base_url):
        return None
    if not isinstance(model, str) or not model.strip():
        return None
    model_path = _validated_model_path(model)
    if model_path is None:
        return None
    # The api_key is part of the key (#2202, mirroring #1652's catalog
    # cache): a failed lookup caches None for the negative window, so a
    # bad/rotated credential must not poison a good key for the same
    # base+model.
    key = (base_url, model, api_key)
    while True:
        cached = _bounded_cache_get(_canonical_slug_cache, key)
        if cached is not None:
            ttl = _NEGATIVE_SLUG_TTL_S if cached[1] is None else CATALOG_TTL_S
            if time.monotonic() - cached[0] < ttl:
                return cached[1]
        my_flight = threading.Event()
        try:
            with _CATALOG_CACHE_LOCK:
                # Double-check under the lock: a fetch that completed
                # between the read above and this registration must be
                # honored, or this caller becomes a duplicate leader.
                current = _canonical_slug_cache.get(key)
                if current is not None:
                    ttl = _NEGATIVE_SLUG_TTL_S if current[1] is None else CATALOG_TTL_S
                    if time.monotonic() - current[0] < ttl:
                        return current[1]
                flight = _SLUG_FLIGHTS.setdefault(key, my_flight)
            if flight is not my_flight:
                flight.wait()
                continue
            slug: str | None = None
            try:
                request = urllib.request.Request(
                    f"{base_url.rstrip('/')}/model/{model_path}",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Accept": "application/json",
                    },
                )
                with open_no_redirect(request, timeout=_FETCH_TIMEOUT_S) as response:
                    payload = json.loads(
                        read_bounded(response, timeout_s=_FETCH_TIMEOUT_S)
                    )
                data = payload.get("data") if isinstance(payload, dict) else None
                canonical = (
                    data.get("canonical_slug") if isinstance(data, dict) else None
                )
                if isinstance(canonical, str) and canonical.strip():
                    # Strip so a padded slug still matches clean
                    # generation-record model names (#863).
                    slug = canonical.strip()
            except Exception as e:  # noqa: BLE001 — resolution is best-effort
                # #789: close an HTTPError response body before dropping it.
                if isinstance(e, urllib.error.HTTPError):
                    e.close()
                logger.warning(
                    "canonical slug lookup failed for %s (%s)", model, log_safe(e)
                )
            # Cache both outcomes: success for the full TTL, failure for
            # the short negative window (#2054). Every leader path reaches
            # here, so followers waiting on the Event always re-read a
            # populated entry rather than looping forever.
            _bounded_cache_put(
                _canonical_slug_cache,
                key,
                (time.monotonic(), slug),
                _MAX_SLUG_CACHE_ENTRIES,
            )
            return slug
        finally:
            with _CATALOG_CACHE_LOCK:
                if _SLUG_FLIGHTS.get(key) is my_flight:
                    del _SLUG_FLIGHTS[key]
            my_flight.set()


_FETCH_TIMEOUT_S = 30.0

# Hard cap on one provider GET body (#146, follow-up to #144's
# delivery bound). The 30s timeout bounds time, not bytes: a fast
# local/proxied/misconfigured endpoint (or a compromised base_url,
# which is operator-configurable) can stream arbitrarily many bytes
# in well under 30s, and every fetch here json.loads() the whole
# body in the review path. 4 MiB is generous for catalog/generation
# JSON (endpoint lists are a few hundred KiB at most) and finite
# everywhere. Overflow is raised as ValueError so each caller's
# existing except path degrades the way it already does for a
# failed fetch: canonical slug -> None, catalog -> [] (unpinned),
# generation record -> propagates (cost cross-check unavailable).
MAX_FETCH_BYTES = 4 * 1024 * 1024


def _validate_deadline(value, name: str) -> float:
    """Fail fast on a timeout that cannot bound anything (#862).

    NaN voids every ``>=``/``>`` comparison downstream (the
    deadline never fires — reads/polls run unbounded past the
    promised hard bound), inf does the same, and a negative
    value is a nonsense deadline. Non-numeric values (str,
    bool, None where a number is required) raise TypeError
    instead of a raw comparison error mid-loop."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number of seconds")
    try:
        result = float(value)
    except OverflowError as exc:
        # #1356: a huge int cannot convert to float; the documented
        # contract is ValueError, not a raw OverflowError.
        raise ValueError(f"{name} must be finite and non-negative") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


class ContentEncodingError(ValueError):
    """The response body could not be decoded per its Content-Encoding (#1495).

    A ValueError so existing oversize/malformed-body degrade paths still
    catch it, but named so callers can tell a deterministic encoding
    failure from a transient transport blip.
    """


def decode_content_encoding(
    raw: bytes, content_encoding: str | None, *, cap: int, label: str = "provider"
) -> bytes:
    """Decode ``raw`` according to its Content-Encoding header (#1495).

    urllib does not decode compressed transfer payloads and our request
    headers advertise ``Accept-Encoding: identity``, yet servers (and
    proxies) still send gzip: callers then parsed compressed bytes as
    UTF-8 and died with raw UnicodeDecodeError. Decode gzip/x-gzip
    explicitly with a decompressed-size cap (gzip-bomb bounded), accept
    ``identity``, and reject any other encoding with a typed
    ContentEncodingError instead of silently accepting or crashing raw.
    """
    encodings = [
        part.strip().lower()
        for part in (content_encoding or "").split(",")
        if part.strip()
    ]
    encodings = [enc for enc in encodings if enc != "identity"]
    out = raw
    for enc in reversed(encodings):
        if enc not in ("gzip", "x-gzip"):
            raise ContentEncodingError(f"unsupported Content-Encoding: {enc}")
        if not out:
            out = b""
            continue
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            decoded = decoder.decompress(out, cap + 1)
        except zlib.error as exc:
            raise ContentEncodingError(f"invalid gzip body: {exc}") from exc
        if len(decoded) > cap:
            raise ValueError(
                f"{label} response exceeds {cap} byte cap after {enc} decode"
            )
        if not decoder.eof:
            raise ContentEncodingError(f"truncated {enc} body")
        if decoder.unused_data:
            # A second gzip member (or junk): refuse it rather than return
            # only the first part of the body.
            raise ContentEncodingError(f"trailing data after {enc} body")
        out = decoded
    return out


def read_bounded(
    response, *, cap: int = MAX_FETCH_BYTES, timeout_s: float | None = None
) -> bytes:
    """Read at most `cap`+1 bytes; raise ValueError on overflow (#146).

    Same contract as delivery.github._read_bounded, kept local:
    engine must not import delivery (the engine is the shared core
    the delivery layer builds on). Chunked loop rather than a single
    read(cap+1): real HTTPResponse.read(n) may short-read, and the
    loop also bounds retained bytes on chunked streams.

    `timeout_s` is a TOTAL monotonic deadline for the whole body
    (#547): the socket timeout is only a per-recv inactivity bound,
    so a slow-drip body (1 byte per <30s) would otherwise hold the
    fetch — and the catalog pool / generation wait budget /
    worker review — indefinitely. Past the deadline raises
    TimeoutError so each caller's existing degrade path fires.
    """
    if timeout_s is not None:
        timeout_s = _validate_deadline(timeout_s, "timeout_s")
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    chunks: list[bytes] = []
    total = 0
    while True:
        try:
            chunk = response.read(65536)
        except http.client.IncompleteRead as exc:
            # #1494: a chunked body missing only its terminating zero-
            # length chunk makes http.client raise IncompleteRead with
            # the fully decoded payload in .partial. Discarding it lost
            # complete JSON (and wedged an ambiguous-fate batch claim).
            # Keep the received bytes under the same cap/deadline.
            # #2674: a Content-Length body cut short ALSO raises
            # IncompleteRead, but .partial is then only a prefix of a
            # truncated body; accepting it silently returned corrupted
            # data to callers that do not json.loads the bytes. Only
            # chunked responses are recoverable; re-raise otherwise.
            if not getattr(response, "chunked", False):
                raise
            chunk = exc.partial or b""
            if not chunk:
                break
            total += len(chunk)
            if total > cap:
                raise ValueError(f"provider response exceeds {cap} byte cap")
            chunks.append(chunk)
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"provider response exceeded {timeout_s}s total read deadline"
                )
            break
        if not chunk:
            break
        total += len(chunk)
        if total > cap:
            raise ValueError(f"provider response exceeds {cap} byte cap")
        chunks.append(chunk)
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(
                f"provider response exceeded {timeout_s}s total read deadline"
            )
    headers = getattr(response, "headers", None)
    encoding = headers.get("Content-Encoding") if headers is not None else None
    return decode_content_encoding(
        b"".join(chunks), encoding, cap=cap, label="provider"
    )


# Upper bound on the parallel endpoints burst for a route group's cold
# cache — one dead API costs one timeout window, not one per candidate.
_MAX_PARALLEL_FETCHES = 8

# (base_url, model, api_key) -> (fetched_at, endpoints payload)
_catalog_cache: dict[tuple[str, str, str], tuple[float, list[dict]]] = {}


class OverBudgetError(Exception):
    """A known blended rate exceeds the configured max — the route refuses."""


class UnpriceableRoute(Exception):
    """A route lacks a complete conservative price/capacity bound."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevent credential-bearing OpenRouter requests from following redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_no_redirect(request, *, timeout: float):
    """Open a credential-bearing provider request without following redirects."""
    opener = urllib.request.build_opener(_NoRedirectHandler())
    return opener.open(request, timeout=timeout)


@dataclass(frozen=True)
class ProviderCostBounds:
    prompt_rate: Decimal
    completion_rate: Decimal
    max_prompt_tokens: int
    # The attestation identity of the priced route. Both are required:
    # a settled spend must be attributable to a price policy and a
    # serving-quantization label, and a bound that could omit them
    # would let an incomplete attestation be built by accident.
    price_policy_id: str
    quantization: str
    completion_limit_parameter: str = "max_completion_tokens"
    # The served-model names this route may report, as the live catalog
    # names them. Empty for a direct route, where the served model must
    # equal the requested model exactly.
    served_model_names: tuple[str, ...] = ()
    high_context_threshold: int | None = None
    high_context_prompt_multiplier: Decimal = Decimal("1")
    high_context_completion_multiplier: Decimal = Decimal("1")
    # The prompt size the pre-send reservation prices. For a direct route
    # this is the serialized prompt bound, and ``max_prompt_tokens`` is the
    # same value. For an OpenRouter route the two differ on purpose:
    # ``max_prompt_tokens`` is the maximum stated capacity across the
    # eligible endpoints (the attestation bound a generation record is
    # validated against), while the reservation prices the actual prompt
    # bound — pricing 1M tokens of stated capacity would refuse every
    # modestly-capped review before sending (#768). ``None`` prices the
    # reservation at ``max_prompt_tokens``.
    reserve_prompt_tokens: int | None = None
    # The worst-row equal-weight blended rate among the priced catalog
    # rows behind these bounds (#452). Selection gates the cap on the
    # slug's dearest row; per-attempt rechecks (#1651) must use the same
    # metric, not the blend of the per-field maxima (which is >= and
    # differs when the max prompt and max completion rates come from
    # different rows). None for direct routes / hand-built bounds with
    # no catalog rows: callers fall back to the blend of field rates.
    worst_row_blended_rate: Decimal | None = None

    def __post_init__(self) -> None:
        # #1262: reject negative/NaN/bool rates and token bounds at
        # construction so the money path never returns a negative/NaN
        # charge or raises raw TypeError/InvalidOperation mid-pricing.
        for name in ("prompt_rate", "completion_rate"):
            value = getattr(self, name)
            if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
                raise ValueError(f"{name} must be a finite non-negative Decimal")
        for name in (
            "high_context_prompt_multiplier",
            "high_context_completion_multiplier",
        ):
            value = getattr(self, name)
            if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
                raise ValueError(f"{name} must be a finite non-negative Decimal")
        if (
            isinstance(self.max_prompt_tokens, bool)
            or not isinstance(self.max_prompt_tokens, int)
            or self.max_prompt_tokens <= 0
        ):
            raise ValueError("max_prompt_tokens must be a positive integer")
        if self.high_context_threshold is not None and (
            isinstance(self.high_context_threshold, bool)
            or not isinstance(self.high_context_threshold, int)
            or self.high_context_threshold < 0
        ):
            raise ValueError("high_context_threshold must be a non-negative integer")
        if self.reserve_prompt_tokens is not None and (
            isinstance(self.reserve_prompt_tokens, bool)
            or not isinstance(self.reserve_prompt_tokens, int)
            or self.reserve_prompt_tokens < 0
            or self.reserve_prompt_tokens > self.max_prompt_tokens
        ):
            raise ValueError("reserve_prompt_tokens must be within max_prompt_tokens")
        if self.worst_row_blended_rate is not None and (
            not isinstance(self.worst_row_blended_rate, Decimal)
            or not self.worst_row_blended_rate.is_finite()
            or self.worst_row_blended_rate < 0
        ):
            raise ValueError(
                "worst_row_blended_rate must be a finite non-negative Decimal"
            )

    def blended_rate_for_cap(self) -> float:
        """The equal-weight blended rate compared to MAX_BLENDED_RATE.

        The worst-row blend when the bounds know their catalog rows
        (#1651): selection approved the route by that metric (#452), so
        a per-attempt recheck must not reject it on the first attempt
        with no catalog change just because the maximum prompt and
        completion rates came from different rows. Bounds without row
        data (direct routes) fall back to the blend of their rates.
        """
        rate = self.worst_row_blended_rate
        if rate is None:
            rate = (self.prompt_rate + self.completion_rate) / 2
        return float(rate)

    def rates_for_prompt_tokens(self, prompt_tokens: int) -> tuple[Decimal, Decimal]:
        if (
            self.high_context_threshold is not None
            and prompt_tokens > self.high_context_threshold
        ):
            return (
                self.prompt_rate * self.high_context_prompt_multiplier,
                self.completion_rate * self.high_context_completion_multiplier,
            )
        return self.prompt_rate, self.completion_rate

    def _conservative_rates(self, prompt_tokens: int) -> tuple[Decimal, Decimal]:
        scale = Decimal("1000000")
        quantum = Decimal("0.000001")
        prompt_rate, completion_rate = self.rates_for_prompt_tokens(prompt_tokens)
        try:
            prompt = (prompt_rate * scale).quantize(quantum, rounding=ROUND_CEILING)
            completion = (completion_rate * scale).quantize(
                quantum, rounding=ROUND_CEILING
            )
        except (InvalidOperation, Overflow) as exc:
            # #169: a finite non-negative rate can still be too large for
            # the default 28-digit context to scale and quantize to
            # per-million quanta (1e30 needs 42 digits; 1e999999 overflows
            # the multiplication). That is an unpriceable bound, not a
            # raw decimal crash mid-pricing.
            raise UnpriceableRoute("priced rate is too large to quantize") from exc
        return prompt / scale, completion / scale

    @property
    def max_price_per_mtok(self) -> dict[str, float]:
        scale = Decimal("1000000")
        prompt_rate, completion_rate = self._conservative_rates(self.max_prompt_tokens)
        return {
            "prompt": float(prompt_rate * scale),
            "completion": float(completion_rate * scale),
        }

    def maximum_charge(self, max_completion_tokens: int) -> Decimal:
        if (
            isinstance(max_completion_tokens, bool)
            or not isinstance(max_completion_tokens, int)
            or max_completion_tokens <= 0
        ):
            raise ValueError("max_completion_tokens must be a positive integer")
        reserve_tokens = (
            self.max_prompt_tokens
            if self.reserve_prompt_tokens is None
            else self.reserve_prompt_tokens
        )
        prompt_rate, completion_rate = self._conservative_rates(reserve_tokens)
        return prompt_rate * reserve_tokens + completion_rate * max_completion_tokens

    def upper_charge(self, prompt_tokens: int, completion_tokens: int) -> Decimal:
        if (
            isinstance(prompt_tokens, bool)
            or not isinstance(prompt_tokens, int)
            or prompt_tokens < 0
            or prompt_tokens > self.max_prompt_tokens
            or isinstance(completion_tokens, bool)
            or not isinstance(completion_tokens, int)
            or completion_tokens < 0
        ):
            raise ValueError("usage tokens are outside the priced route bounds")
        prompt_rate, completion_rate = self._conservative_rates(prompt_tokens)
        return prompt_rate * prompt_tokens + completion_rate * completion_tokens


class ModelOffer(NamedTuple):
    """One candidate model's cheapest eligible endpoint, for ranking.

    ``throughput`` (tokens/s) and ``latency`` (ms) are the endpoint's
    reported p50 stats and are ``None`` when the upstream does not
    publish them — not all providers do. ``order`` is the model's
    position in the configured list, the final deterministic tie-break.
    """

    model: str
    provider: str
    rate: float
    throughput: float | None
    latency: float | None
    order: int


def normalize_base_url(base_url: str) -> str:
    """Canonical spelling of an http(s) base URL for equality checks (#2135).

    Lowercases scheme and host, drops a default port (80/443) and trailing
    slashes, and preserves the path so ``https://api.openai.com/v1/``,
    ``https://api.openai.com:443/v1`` and ``https://API.OPENAI.COM/v1`` all
    compare equal to ``https://api.openai.com/v1``. Unparseable values are
    returned stripped but otherwise unchanged.
    """
    if not isinstance(base_url, str):
        return ""
    stripped = base_url.strip()
    try:
        parsed = urlsplit(stripped)
    except ValueError:
        return stripped
    scheme = parsed.scheme.lower()
    hostname = parsed.hostname
    if not scheme or not hostname:
        return stripped.rstrip("/")
    try:
        port = parsed.port
    except ValueError:
        # Malformed port (`:abc`, `:99999`) — SplitResult.port raises
        # ValueError; fall back to the stripped string per the docstring.
        return stripped.rstrip("/")
    default_port = {"http": 80, "https": 443}.get(scheme)
    netloc = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None and port != default_port:
        netloc = f"{netloc}:{port}"
    if parsed.username is not None:
        userinfo = parsed.username
        if parsed.password is not None:
            userinfo = f"{userinfo}:{parsed.password}"
        netloc = f"{userinfo}@{netloc}"
    path = parsed.path.rstrip("/")
    query = f"?{parsed.query}" if parsed.query else ""
    fragment = f"#{parsed.fragment}" if parsed.fragment else ""
    return f"{scheme}://{netloc}{path}{query}{fragment}"


DIRECT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DIRECT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DIRECT_NOUS_BASE_URL = "https://inference-api.nousresearch.com/v1"


def is_direct_openai_base_url(base_url: str) -> bool:
    """Whether ``base_url`` is the direct OpenAI API endpoint (#2064/#2135)."""
    return normalize_base_url(base_url) == DIRECT_OPENAI_BASE_URL


def is_direct_nvidia_base_url(base_url: str) -> bool:
    """Whether ``base_url`` is the direct NVIDIA NIM endpoint (#496)."""
    return normalize_base_url(base_url) == DIRECT_NVIDIA_BASE_URL


def is_direct_nous_base_url(base_url: str) -> bool:
    """Whether ``base_url`` is the direct Nous portal endpoint (#496)."""
    return normalize_base_url(base_url) == DIRECT_NOUS_BASE_URL


def is_openrouter(base_url: str) -> bool:
    """Whether a route endpoint speaks the OpenRouter API."""
    if not isinstance(base_url, str):
        return False
    try:
        parsed = urlsplit(base_url)
        return (
            parsed.scheme.lower() == "https"
            and parsed.hostname is not None
            and parsed.hostname.lower() == "openrouter.ai"
            and parsed.port in (None, 443)
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
        )
    except ValueError:
        return False


def _endpoint_model_path(model: str) -> str | None:
    """Safe path form of a model id for the endpoints catalog URL (#333).

    Model ids are ``author/name[:variant]``, so slashes are structural and
    preserved. Traversal segments (``..``/``.``/empty), whitespace, control
    chars, query/fragment delimiters and backslashes are refused outright;
    every remaining segment is percent-encoded so reserved characters can
    never escape the segment.
    """
    if not isinstance(model, str) or not model:
        return None
    for ch in model:
        code = ord(ch)
        if ch.isspace() or code < 0x20 or code == 0x7F:
            return None
    if "?" in model or "#" in model or "\\" in model:
        return None
    segments = model.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        return None
    try:
        return "/".join(quote(seg, safe=":") for seg in segments)
    except UnicodeEncodeError:
        return None  # a lone surrogate has no UTF-8 form to encode


def fetch_endpoints(base_url: str, model: str, api_key: str) -> list[dict]:
    """Every OpenRouter provider serving ``model``, or [] if unknown.

    ``model`` is used verbatim as the catalog key: variants own their
    endpoint lists (``:free``, ``:floor``, ``:batch``), so stripping a
    suffix would read the base id's catalog and misprice the variant.

    ANY failure — network, parse, or an unexpected payload shape (valid
    JSON that is not an object, a ``data`` field that is not a dict) —
    degrades to [] with a warning, enforcing the documented policy ("a
    catalog fetch that fails degrades to an unpinned call") at the one
    place every caller goes through. The catalog is best-effort
    metadata; it must never abort a run. Only OverBudgetError — a KNOWN
    price refusing the route — is raised anywhere in this module, and it
    never originates here.
    """
    # #1357: the never-abort contract includes malformed arguments;
    # a non-str base_url used to raise AttributeError at rstrip before
    # the try block instead of degrading to unpinned.
    if not isinstance(base_url, str):
        return []
    model_path = _endpoint_model_path(model)
    if model_path is None:
        logger.warning(
            "provider catalog fetch refused for invalid model id %r — routing unpinned",
            model,
        )
        return []
    url = f"{base_url.rstrip('/')}/models/{model_path}/endpoints"
    try:
        req = urllib.request.Request(
            url, headers={"Authorization": f"Bearer {api_key}"}
        )
        with open_no_redirect(req, timeout=_FETCH_TIMEOUT_S) as resp:
            data = json.loads(read_bounded(resp, timeout_s=_FETCH_TIMEOUT_S))
        endpoints = data.get("data", {}).get("endpoints", [])
        return endpoints if isinstance(endpoints, list) else []
    except Exception as e:  # noqa: BLE001 — any fetch failure degrades to unpinned
        # #789: close an HTTPError response body before dropping it.
        if isinstance(e, urllib.error.HTTPError):
            e.close()
        logger.warning(
            "provider catalog fetch failed for %s (%s) — routing unpinned",
            url,
            log_safe(e),
        )
        return []


def _discount_factor(pricing: dict) -> float | None:
    """(1 - discount) multiplier for a live endpoint, #1005.

    Absent discount = 1.0. A present discount must be finite and in
    [0, 1) — a negative discount (markup) or >=1 would under-reserve,
    so those pricing dicts are unusable (None). Booleans rejected.
    """
    if "discount" not in pricing or pricing.get("discount") is None:
        return 1.0
    raw = pricing["discount"]
    if isinstance(raw, bool):
        return None
    try:
        d = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(d) or d < 0 or d >= 1:
        return None
    return 1.0 - d


def blended_rate(pricing: dict) -> float | None:
    """Equal-weight prompt/completion blend per token, or None if unusable.

    Non-finite component prices and a non-finite blend are rejected:
    NaN compares false against everything, so a NaN-priced candidate
    would silently win the min().
    """
    try:
        raw_prompt = pricing["prompt"]
        raw_completion = pricing["completion"]
        # #177: JSON booleans are ints; float(True) == 1.0 would mint a
        # fake $1/Mtok price. Negative prices would flow through check_rate
        # and win cheapest selection. Both are unusable pricing.
        if isinstance(raw_prompt, bool) or isinstance(raw_completion, bool):
            return None
        p = float(raw_prompt)
        c = float(raw_completion)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(p) and math.isfinite(c)) or p < 0 or c < 0:
        return None
    factor = _discount_factor(pricing)
    if factor is None:
        return None
    blend = _PROMPT_WEIGHT * p * factor + _COMPLETION_WEIGHT * c * factor
    return blend if math.isfinite(blend) else None


def _meta_float(value) -> float | None:
    """Coerce endpoint latency/throughput metadata to a usable float.

    Non-finite or negative values are nonsense for a rate/time and are
    treated as absent, so garbage can never win a tie-break it should
    not even enter. Booleans are rejected explicitly (#691/#241):
    float(True/False) would turn catalog JSON booleans into 1.0/0.0,
    and 0.0 is the optimum for both latency and throughput tie-breaks.
    """
    if isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) and v >= 0 else None


def _endpoint_latency(endpoint: dict) -> float | None:
    """Median latency (ms) over the last 30m window, or None.

    The live payload reports ``latency_last_30m`` percentiles; a flat
    ``latency`` number is honored as a fallback shape. Metadata absence
    is normal — not every upstream publishes it.

    #498: the live p50 is the documented primary evidence, so it wins
    when present; the flat field is only a fallback shape. A stale or
    placeholder flat number must not outrank a measured median.
    """
    stats = endpoint.get("latency_last_30m")
    if isinstance(stats, dict):
        p50 = _meta_float(stats.get("p50"))
        if p50 is not None:
            return p50
    return _meta_float(endpoint.get("latency"))


def _endpoint_throughput(endpoint: dict) -> float | None:
    """Median throughput (tokens/s) over the last 30m window, or None.

    #498: same evidence order as ``_endpoint_latency`` — the live p50
    wins, the flat field is only a fallback.
    """
    stats = endpoint.get("throughput_last_30m")
    if isinstance(stats, dict):
        p50 = _meta_float(stats.get("p50"))
        if p50 is not None:
            return p50
    return _meta_float(endpoint.get("throughput"))


def check_rate(rate: float | None, max_rate: float | None) -> None:
    """Refuse a known blended rate above the cap (per-token units).

    ``None`` on either side means "no price known" or "no cap set" —
    an unmeasurable price never blocks a call (see failure policy).

    A non-finite side refuses (#861): NaN compares false against
    everything, so a NaN rate would ride the RPC past the cap and
    a NaN cap would silently disable the gate. Non-finite data
    never wins a comparison — it is refused here, at the choke
    point, rather than filtered at compare time.
    """
    if rate is None or max_rate is None:
        return
    try:
        rate_finite = math.isfinite(rate)
    except OverflowError:
        # #1574: a huge int overflows float(); it exceeds any finite cap.
        rate_finite = False
    if not rate_finite:
        raise OverBudgetError(
            f"cheapest blended rate {rate!r} is not finite — refusing"
        )
    try:
        cap_finite = math.isfinite(max_rate)
    except OverflowError:
        # #1574 review: a huge int cap is effectively +inf, matching a
        # non-finite float cap — both refuse (#861 fail-closed policy),
        # so a misconfigured cap can never silently disable the gate.
        cap_finite = False
    if not cap_finite:
        raise OverBudgetError(
            f"MAX_BLENDED_RATE cap {max_rate!r} is not finite — refusing"
        )
    if rate > max_rate:
        raise OverBudgetError(
            f"cheapest blended rate ${rate * 1e6:.2f}/Mtok exceeds "
            f"MAX_BLENDED_RATE ${max_rate * 1e6:.2f}/Mtok"
        )


def _endpoint_status_healthy(endpoint: dict) -> bool:
    """Only the catalog's explicit integer status 0 denotes a healthy endpoint."""
    status = endpoint.get("status")
    return type(status) is int and status == 0


def _provider_slug(endpoint: dict) -> str | None:
    """The provider slug for a ``provider.only`` pin.

    The catalog's dedicated field is ``provider_name`` (``StreamLake``,
    ``Sail Research``); ``name`` is ``<provider> | <model variant>`` and
    is the fallback when the field is absent.
    """
    slug = endpoint.get("provider_name")
    if isinstance(slug, str) and slug.strip():
        return slug.strip()
    name = endpoint.get("name")
    if isinstance(name, str) and name.strip():
        # A blank prefix (`" | m/x"`, whitespace before the delimiter)
        # is no provider at all, not an empty-string slug (#454).
        return name.split(" | ", 1)[0].strip() or None
    return None


def _served_model_name(endpoint: dict) -> str | None:
    """The served model id the catalog names for this endpoint.

    The catalog's endpoint ``name`` is ``<provider> | <served model>``,
    where the served model is the dated snapshot (or the tier variant)
    that actually ran — ``z-ai/glm-5.3-flash-20260826`` for the plain
    route, ``minimax/minimax-m3.1-flash-20261019:free`` for the free
    route. That is the exact string the generation record reports, so
    the catalog is the authoritative source of the accepted names and
    no post-billing lookup is needed.
    """
    name = endpoint.get("name")
    if not isinstance(name, str) or " | " not in name:
        return None
    served = name.split(" | ", 1)[1].strip()
    return served or None


def _usable_capacity(endpoint: dict) -> int | None:
    """The endpoint's stated prompt capacity, or None when unstated.

    ``min(max_prompt_tokens, context_length)`` — the stricter of the two.
    Only positive real ints count (a bool is an int in Python, and zero
    is a sentinel, not a capacity); a malformed field is treated as
    unstated so the filter acts only on data the payload actually
    provides.
    """
    values = []
    for field in ("max_prompt_tokens", "context_length"):
        v = endpoint.get(field)
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            continue
        values.append(v)
    return min(values) if values else None


def _capacity_fits(endpoint: dict, est_prompt_tokens: int) -> bool:
    """Whether the stated capacity fits the estimated prompt.

    Unstated capacity stays eligible (best-effort, consistent with the
    rest of the module); the margin guards the crude estimate.
    """
    capacity = _usable_capacity(endpoint)
    if capacity is None:
        return True
    # Compare in integer space (#240): capacity * CAPACITY_MARGIN
    # converted a huge JSON integer capacity (10**400) to float and
    # raised OverflowError. CAPACITY_MARGIN is 9/10, so
    # capacity * 9 >= est_prompt_tokens * 10 is exact and never overflows.
    return capacity * 9 >= est_prompt_tokens * 10


def estimate_prompt_tokens(messages: list[dict]) -> int:
    """Conservative prompt-size estimate for capacity matching.

    UTF-8 bytes / 3 — code is denser than English prose (~4 bytes/token),
    so a smaller divisor overestimates. Overestimating only moves the pin
    to a roomier provider; it never strands a request on a too-small one.
    """
    if not isinstance(messages, list):
        raise UnpriceableRoute("estimate_prompt_tokens requires a list of messages")
    chars = 0
    for m in messages:
        if not isinstance(m, dict):
            raise UnpriceableRoute("estimate_prompt_tokens requires chat messages")
        content = m.get("content") or ""
        if isinstance(content, str):
            # #1572: count UTF-8 bytes, not codepoints, so non-ASCII
            # prompts (CJK/emoji) are not badly undercounted against
            # provider capacity; ASCII lengths are unchanged.
            chars += len(content.encode("utf-8", "surrogatepass"))
            continue
        try:
            # #2401 (#1572 residual): count UTF-8 bytes here too — the
            # default ensure_ascii dump escapes CJK to \uXXXX bytes and
            # a structured-parts prompt was over-counted ~2x against
            # provider capacity.
            chars += len(
                json.dumps(content, ensure_ascii=False).encode("utf-8", "surrogatepass")
            )
        except (TypeError, ValueError, RecursionError) as exc:
            # #1286: a set or bytes is not JSON, and deeply nested content
            # hits the recursion limit. Refuse with the type the callers
            # already handle (#1044, #1243) instead of a raw TypeError.
            raise UnpriceableRoute(
                "message content is not safely serializable"
            ) from exc
    return chars // _CHARS_PER_TOKEN


def _check_provider_sequence(value, name: str) -> None:
    """Reject str/bytes, mappings, and non-iterables where a sequence of
    provider slugs is annotated (#865, #2497): iterating a string yields
    its characters, iterating a dict yields its keys, and a truthy
    non-iterable crashes raw inside comprehensions. Real iterables
    (list/tuple/set/generator) and None pass through untouched."""
    if value is None:
        return
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence of provider slugs, not a string")
    if isinstance(value, Mapping) or not isinstance(value, Iterable):
        raise TypeError(
            f"{name} must be a sequence of provider slugs, got {type(value).__name__}"
        )


def _endpoint_candidates(
    endpoints, est_prompt_tokens: int | None = None, allowed_providers=()
) -> list[tuple[float, float | None, float | None, str]]:
    """Eligible endpoints as ``(rate, latency, throughput, slug)`` tuples,
    in catalog order.

    Eligibility = has a slug, an explicit integer ``status`` 0, a finite
    blended rate, membership in ``allowed_providers`` when non-empty
    (matched case-insensitively — the catalog's provider names are
    display-cased), and stated capacity that fits the estimated prompt.
    The price cap is checked separately against the selected minimum:
    the cheapest candidate decides it for the whole set.

    Rows are grouped by slug and priced at the slug's WORST (maximum)
    blended rate: a ``provider.only`` pin selects the upstream, not
    the row/quantization (see ``provider_cost_bounds``), so the cap
    and the selection rate must reflect the dearest quantization the
    pin may serve, not the cheapest row that happens to carry the
    slug (#452). Latency/throughput for tie-breaking come from the
    best row at that worst rate (fastest wins — ``_speed_key``).
    """
    _check_provider_sequence(allowed_providers, "allowed_providers")
    raw_allowed = list(allowed_providers) if allowed_providers is not None else []
    approved = None
    if raw_allowed:
        approved = {str(p).strip().lower() for p in raw_allowed if str(p or "").strip()}
        if not approved:
            # #290: a non-empty allowlist naming only blanks restricts to
            # no provider at all — fail closed instead of becoming None
            # (unrestricted) and selecting any upstream.
            return []
    candidates = []
    fitting_slugs: set[str] = set()
    # #1401: the legacy path must agree with provider_cost_bounds on the
    # serveable set of a pin — a slug with ANY healthy unpriced/invalid
    # row is unpriceable as a whole (the cap must not pass on the priced
    # row while the pin may serve the unpriced one).
    unpriceable_lower: set[str] = set()
    for e in endpoints or []:
        if not isinstance(e, dict):
            continue
        slug = _provider_slug(e)
        if not slug or not _endpoint_status_healthy(e):
            continue
        if approved is not None and slug.lower() not in approved:
            continue
        rate = blended_rate(e.get("pricing") or {})
        if rate is None:
            unpriceable_lower.add(slug.lower())
            continue
        candidates.append((rate, _endpoint_latency(e), _endpoint_throughput(e), slug))
        if est_prompt_tokens is None or _capacity_fits(e, est_prompt_tokens):
            fitting_slugs.add(slug.casefold())
    if unpriceable_lower:
        candidates = [c for c in candidates if c[3].lower() not in unpriceable_lower]
    if est_prompt_tokens is not None:
        # #1570: worst-rate pricing must see every priced healthy row of
        # the slug, then drop only slugs with no capacity-fitting row —
        # early filtering let a cheap too-small row price the slug while
        # its pin could still serve the dearest row. Slugs compare
        # case-insensitively (#1541), matching provider_cost_bounds.
        candidates = [c for c in candidates if c[3].casefold() in fitting_slugs]
    return _worst_rate_per_slug(candidates)


def _worst_rate_per_slug(candidates):
    """Collapse eligible rows to one candidate per slug, priced at the
    slug's maximum blended rate (#452).

    The returned tuple keeps catalog order of each slug's first row;
    latency/throughput are the best (fastest, then highest-throughput)
    among the rows attaining that worst rate, so ``_speed_key``
    tie-breaking stays meaningful.
    """
    by_slug: dict[str, tuple[float, float | None, float | None, str]] = {}
    for rate, latency, throughput, slug in candidates:
        # #1541: group provider identities case-insensitively (every
        # other identity match — allowlist, provider_cost_bounds,
        # attestation — folds case). The emitted slug keeps the worst
        # row's original casing.
        key = slug.casefold()
        current = by_slug.get(key)
        if current is None:
            by_slug[key] = (rate, latency, throughput, slug)
            continue
        if rate > current[0]:
            by_slug[key] = (rate, latency, throughput, slug)
        elif rate == current[0] and _speed_key(rate, latency, throughput) < _speed_key(
            current[0], current[1], current[2]
        ):
            by_slug[key] = (rate, latency, throughput, slug)
    return list(by_slug.values())


def _speed_key(
    rate: float, latency: float | None, throughput: float | None
) -> tuple[float, float, float]:
    """Cheapest first; equal prices break on the faster endpoint.

    Lower latency wins, then higher throughput; unreported metadata
    ranks last (evidence beats the unknown).
    """
    return (
        rate,
        latency if latency is not None else math.inf,
        -throughput if throughput is not None else math.inf,
    )


def cheapest_provider_slug(
    endpoints,
    est_prompt_tokens: int | None = None,
    allowed_providers=(),
    max_rate: float | None = None,
) -> str | None:
    """The cheapest eligible provider slug, or None if none is eligible.

    Eligible = has a slug and an explicit integer ``status`` 0 (a disrupted
    provider plus
    ``allow_fallbacks: false`` strands the request), a finite blended
    rate, an allowed upstream when the allowlist is non-empty, and
    stated capacity that fits the estimated prompt. Price ties break on
    latency then throughput (see ``_speed_key``). Raises OverBudgetError
    when the winner's rate is above ``max_rate`` — candidates are priced
    per slug at the worst serveable row (#452), so the cap gates the
    dearest quantization the pin may serve, not the cheapest row.
    """
    candidates = _endpoint_candidates(endpoints, est_prompt_tokens, allowed_providers)
    if not candidates:
        return None
    best_rate, latency, throughput, slug = min(
        candidates, key=lambda c: _speed_key(*c[:3])
    )
    check_rate(best_rate, max_rate)
    return slug


def _catalogs(base_url: str, models: list[str], api_key: str) -> dict[str, list[dict]]:
    """Endpoints per model, one fetch per cold (base_url, model, api_key).

    Shares ``_catalog_cache`` with the single-model pin path; only
    non-empty results are cached (#444), so a transient failure is
    not pinned for the whole TTL.
    """
    now = time.monotonic()
    catalogs, cold = {}, []
    for m in models:
        cached = _bounded_cache_get(_catalog_cache, (base_url, m, api_key))
        if cached is not None and now - cached[0] < CATALOG_TTL_S:
            catalogs[m] = cached[1]
        else:
            cold.append(m)
    if cold:
        with ThreadPoolExecutor(
            max_workers=min(_MAX_PARALLEL_FETCHES, len(cold))
        ) as ex:
            fetched = list(
                ex.map(
                    lambda m: (m, _fetch_endpoints_cached(base_url, m, api_key)), cold
                )
            )
        for m, endpoints in fetched:
            catalogs[m] = endpoints
    return catalogs


def select_target(
    base_url: str,
    models,
    api_key: str,
    est_prompt_tokens: int | None = None,
    allowed_providers=(),
) -> tuple[str, str, float] | None:
    """The cheapest ``(model, provider_slug, rate)`` across a route group.

    Each candidate model's endpoints are fetched (TTL-cached, bounded
    parallel) and filtered to the eligible set; each model contributes
    its cheapest eligible endpoint, and the group winner is the cheapest
    of those. Price ties break on latency, then throughput, then the
    model's configured order — see ``ModelOffer``. ``None`` when no
    candidate has an eligible endpoint (callers fall back to the group's
    first model, unpinned). The price cap is deliberately NOT applied
    here: selection runs before the response cache is consulted, and a
    cached answer must never be discarded because today's price is high
    — the cap gates the actual RPC (``check_rate``) in client._call_route.
    """
    # #1355: a bare-string models argument used to iterate char-by-char
    # (one catalog fetch per character, then a silent unpinned fallback);
    # None crashed raw instead of returning the documented None.
    if models is None:
        return None
    _check_provider_sequence(models, "models")
    refs = list(dict.fromkeys(str(m).strip() for m in models if str(m or "").strip()))
    if not refs:
        return None
    # #2492: materialize the allowlist once. A generator/iterator is
    # consumed by the first model's _endpoint_candidates call, so later
    # models saw an empty iterator and silently dropped the allowlist
    # (fail-open to disallowed providers).
    _check_provider_sequence(allowed_providers, "allowed_providers")
    if allowed_providers:
        allowed_providers = tuple(allowed_providers)
    catalogs = _catalogs(base_url, refs, api_key)
    offers = []
    for order, model in enumerate(refs):
        candidates = _endpoint_candidates(
            catalogs.get(model), est_prompt_tokens, allowed_providers
        )
        if not candidates:
            continue
        rate, latency, throughput, slug = min(
            candidates, key=lambda c: _speed_key(*c[:3])
        )
        offers.append(ModelOffer(model, slug, rate, throughput, latency, order))
    if not offers:
        return None
    best = min(
        offers, key=lambda o: (*_speed_key(o.rate, o.latency, o.throughput), o.order)
    )
    return best.model, best.provider, best.rate


def _has_unpriceable_healthy_endpoint(endpoints, allowed_providers=()) -> bool:
    """Whether any healthy allowlisted endpoint has missing/invalid pricing
    (#1401)."""
    _check_provider_sequence(allowed_providers, "allowed_providers")
    approved = {
        str(p).strip().lower() for p in allowed_providers if str(p or "").strip()
    }
    for e in endpoints or []:
        if not isinstance(e, dict) or not _endpoint_status_healthy(e):
            continue
        slug = _provider_slug(e)
        if not slug:
            continue
        if approved and slug.lower() not in approved:
            continue
        if blended_rate(e.get("pricing") or {}) is None:
            return True
    return False


def provider_pin(
    base_url: str,
    model: str,
    api_key: str,
    est_prompt_tokens: int | None = None,
    allowed_providers=(),
    max_rate: float | None = None,
) -> dict | None:
    """The ``provider`` body fragment pinning the cheapest provider, or None.

    Cached per (base_url, model) for CATALOG_TTL_S; eligibility is
    re-evaluated per call against the cached catalog, so a prompt-size
    change re-selects without a re-fetch. Returns None — never a pin —
    for ``:free`` models (already zero-rated; no provider choice to
    make) and whenever the catalog is unavailable or has no eligible
    endpoint; callers then run unpinned. Raises OverBudgetError when the
    cheapest eligible provider is priced above ``max_rate`` — a known
    over-cap price refuses the route instead of silently overbilling.
    """
    if model.endswith(":free"):
        return None
    # #3167: materialize the allowlist once (mirrors select_target, #2492).
    # A generator/iterator is exhausted by the first consumer
    # (cheapest_provider_slug), so the later allowlist rebuild and the
    # unpriceable probe saw an empty iterable and silently fail-open to
    # unpinned selection of a disallowed provider.
    _check_provider_sequence(allowed_providers, "allowed_providers")
    allowed_providers = tuple(allowed_providers) if allowed_providers else ()
    endpoints = _fetch_endpoints_cached(base_url, model, api_key)
    slug = cheapest_provider_slug(
        endpoints, est_prompt_tokens, allowed_providers, max_rate
    )
    if not slug:
        # #1401: a healthy row that cannot be priced makes the catalog
        # unpriceable (mirrors provider_cost_bounds); refuse instead of
        # returning None ("run unpinned") on an unknown price. That holds
        # when no row is priced too: "unpinned" would hide the same risk.
        if _has_unpriceable_healthy_endpoint(endpoints, allowed_providers):
            raise UnpriceableRoute(
                "catalog has a healthy provider endpoint with no valid pricing"
            )
        # #1399: an explicit non-empty allowlist binds the legacy pin.
        # A readable catalog (endpoints present) whose providers are all
        # disallowed must refuse rather than return None — None means
        # "run unpinned", and OpenRouter would then pick an unchosen,
        # possibly disallowed provider. Blank-only allowlists, an
        # unavailable/empty catalog, and a slug-less catalog keep the
        # historical unpinned degradation.
        approved = (
            {str(p).strip().lower() for p in allowed_providers if str(p or "").strip()}
            if allowed_providers
            else set()
        )
        if approved and endpoints:
            raise UnpriceableRoute(
                "catalog has no eligible provider matching the route allowlist"
            )
        return None
    return {"provider": {"only": [slug], "allow_fallbacks": False}}


OPENROUTER_PRICE_POLICY_ID = "openrouter:live-provider-catalog"
# A provider pin selects the upstream, not a quantization, and OpenRouter's
# generation record does not report which quantization served a request.
# Attest a stable "not-reported" label rather than a claim that the serving
# quantization was independently verified.
OPENROUTER_QUANTIZATION = "not-reported"


def openrouter_attestation_identity() -> tuple[str, str]:
    """The (price_policy_id, quantization) attestation for an OpenRouter route.

    The single owner of both values: the live bound and the offline crash
    -recovery path read them here, so a settled row and a recovered row can
    never disagree about the route's attestation identity. Both values are
    route-invariant, so recovery needs no live catalog fetch.
    """
    return OPENROUTER_PRICE_POLICY_ID, OPENROUTER_QUANTIZATION


def provider_cost_bounds(
    base_url: str,
    model: str,
    provider_slug: str,
    api_key: str,
    allowed_providers=(),
    messages: list[dict] | None = None,
) -> ProviderCostBounds:
    """Conservative price/token bounds for everything a provider pin may serve.

    A provider can expose multiple quantizations with different prices. Since
    ``provider.only`` pins the upstream but not a quantization, the bound uses
    the maximum input and output rates and maximum stated prompt capacity among
    every healthy endpoint for that exact model/provider. Any eligible endpoint
    with missing prices or capacity makes the route unpriceable under a hard cap.
    When ``messages`` is given, the reservation prices their serialized
    prompt bound instead of the stated capacity (#768).
    """
    if not is_openrouter(base_url):
        raise UnpriceableRoute("route has no supported pricing catalog")
    if not isinstance(provider_slug, str) or not provider_slug.strip():
        raise UnpriceableRoute("route is not pinned to one provider")
    _check_provider_sequence(allowed_providers, "allowed_providers")
    raw_allowed = list(allowed_providers) if allowed_providers is not None else []
    approved = {str(p).strip().lower() for p in raw_allowed if str(p or "").strip()}
    if raw_allowed and not approved:
        # #290: blank-only allowlist names no provider — fail closed.
        raise UnpriceableRoute("route allowlist names no providers")
    if approved and provider_slug.lower() not in approved:
        raise UnpriceableRoute("selected provider violates the route allowlist")

    endpoints = _fetch_endpoints_cached(base_url, model, api_key)

    possible = []
    served_names: set[str] = set()
    for endpoint in endpoints:
        if not isinstance(endpoint, dict) or not _endpoint_status_healthy(endpoint):
            continue
        slug = _provider_slug(endpoint)
        if slug is None or slug.lower() != provider_slug.lower():
            continue
        served = _served_model_name(endpoint)
        if served is not None:
            served_names.add(served)
        pricing = endpoint.get("pricing")
        if not isinstance(pricing, dict):
            raise UnpriceableRoute("eligible provider endpoint has no pricing object")
        try:
            prompt = Decimal(str(pricing["prompt"]))
            completion = Decimal(str(pricing["completion"]))
        except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
            raise UnpriceableRoute(
                "eligible provider endpoint has incomplete pricing"
            ) from exc
        if (
            not prompt.is_finite()
            or not completion.is_finite()
            or prompt < 0
            or completion < 0
        ):
            raise UnpriceableRoute("eligible provider endpoint has invalid pricing")
        # Apply live pricing.discount (#1005); out-of-range refuses
        # rather than under-reserving on a markup.
        _disc = pricing.get("discount")
        if _disc is not None:
            if isinstance(_disc, bool):
                raise UnpriceableRoute("eligible provider endpoint has invalid pricing")
            try:
                _dv = Decimal(str(_disc))
            except (InvalidOperation, ValueError, TypeError) as exc:
                raise UnpriceableRoute(
                    "eligible provider endpoint has invalid pricing"
                ) from exc
            if not _dv.is_finite() or _dv < 0 or _dv >= 1:
                raise UnpriceableRoute("eligible provider endpoint has invalid pricing")
            prompt = prompt * (Decimal(1) - _dv)
            completion = completion * (Decimal(1) - _dv)
        capacity = _usable_capacity(endpoint)
        if capacity is None:
            raise UnpriceableRoute(
                "eligible provider endpoint has no sound prompt-token bound"
            )
        supported = endpoint.get("supported_parameters")
        if not isinstance(supported, list) or any(
            not isinstance(param, str) for param in supported
        ):
            raise UnpriceableRoute(
                "eligible provider endpoint has no supported-parameter list"
            )
        limits = set(supported) & {"max_completion_tokens", "max_tokens"}
        if not limits:
            raise UnpriceableRoute(
                "eligible provider endpoint lacks a completion limit parameter"
            )
        possible.append((prompt, completion, capacity, limits))
    if not possible:
        raise UnpriceableRoute("no eligible endpoint for the selected provider")
    common_limits = set.intersection(*(item[3] for item in possible))
    if "max_completion_tokens" in common_limits:
        limit_parameter = "max_completion_tokens"
    elif "max_tokens" in common_limits:
        limit_parameter = "max_tokens"
    else:
        raise UnpriceableRoute(
            "eligible provider variants have no common completion limit parameter"
        )
    price_policy_id, quantization = openrouter_attestation_identity()
    max_prompt_tokens = max(item[2] for item in possible)
    # The reservation prices the actual prompt, not the stated capacity:
    # capacity is the attestation bound a settled generation record is
    # validated against, but reserving a 1M-token capacity would refuse
    # every modestly capped review before sending (#768). The serialized
    # bound is a conservative over-estimate of the real prompt tokens, so
    # settling from the generation record still breaches (and refuses)
    # if the actual charge somehow exceeds what was reserved.
    reserve_prompt_tokens = None
    if messages is not None:
        reserve_prompt_tokens = min(
            _serialized_prompt_bound(messages, "OpenRouter"), max_prompt_tokens
        )
    return ProviderCostBounds(
        prompt_rate=max(item[0] for item in possible),
        completion_rate=max(item[1] for item in possible),
        max_prompt_tokens=max_prompt_tokens,
        reserve_prompt_tokens=reserve_prompt_tokens,
        completion_limit_parameter=limit_parameter,
        price_policy_id=price_policy_id,
        # A provider pin selects the upstream, not a quantization, and the
        # generation record does not report which quantization served the
        # request. Attest a stable label — never a claim that the serving
        # quantization was independently verified.
        quantization=quantization,
        # The catalog names the served model for this exact route, so the
        # accepted names need no post-billing lookup: a generation record
        # reporting the dated snapshot, the tier variant, or the requested
        # alias is all attested by the same priced catalog entry.
        served_model_names=tuple(sorted(served_names)),
        # Selection prices the pinned slug at its worst row (#452), so
        # the cap recheck must compare that same worst-row blend.
        worst_row_blended_rate=max((item[0] + item[1]) / 2 for item in possible),
    )


def _serialized_prompt_bound(messages: list[dict], route_label: str) -> int:
    if not isinstance(messages, list) or not messages:
        raise UnpriceableRoute(
            f"{route_label} pricing requires non-empty chat messages"
        )
    try:
        # #2479: serialize as raw UTF-8 (like _prompt_json_dumps), not
        # ensure_ascii=True: escaping every CJK/emoji character (\uXXXX,
        # 6-12 ASCII bytes each) over-reserved 6x and refused ordinary
        # CJK prompts as over the context. Lone surrogates cannot encode
        # as UTF-8, so they are replaced with U+FFFD (3 bytes, matching
        # _prompt_json_dumps) rather than blowing up the bound.
        text = json.dumps(
            messages,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        try:
            encoded = text.encode("utf-8")
        except UnicodeEncodeError:
            text = "".join(
                "\ufffd" if 0xD800 <= ord(char) <= 0xDFFF else char for char in text
            )
            encoded = text.encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        # RecursionError (#1044): deeply nested messages make json.dumps
        # recurse past the limit; that is a RuntimeError, not caught by
        # (TypeError, ValueError), and escaped as a raw crash from every
        # pricing caller instead of the UnpriceableRoute refusal.
        raise UnpriceableRoute(
            f"{route_label} messages are not safely serializable"
        ) from exc
    return len(encoded) + 128 * len(messages) + 4096


def openai_cost_bounds(
    base_url: str, model: str, messages: list[dict]
) -> ProviderCostBounds:
    """Bound direct GPT-6 Luna input by serialized bytes and price published rates."""
    if not is_direct_openai_base_url(base_url) or model != "gpt-6-luna":
        raise UnpriceableRoute("no verified direct-OpenAI price bound for this route")
    prompt_bound = _serialized_prompt_bound(messages, "direct-OpenAI")
    if prompt_bound > 1_050_000:
        raise UnpriceableRoute("conservative prompt bound exceeds GPT-6 Luna context")
    scale = Decimal("1000000")
    return ProviderCostBounds(
        prompt_rate=Decimal("0.10") / scale,
        completion_rate=Decimal("0.50") / scale,
        max_prompt_tokens=prompt_bound,
        completion_limit_parameter="max_completion_tokens",
        price_policy_id="openai:gpt-6-luna:standard-2026-10-19",
        quantization="not-reported",
        high_context_threshold=272_000,
        high_context_prompt_multiplier=Decimal("2"),
        high_context_completion_multiplier=Decimal("1.5"),
    )


def _is_local_endpoint(base_url: str) -> bool:
    """True for HTTP or HTTPS to a loopback address or hostname
    (localhost, 127.0.0.1, ::1, host.docker.internal).

    Parses the URL instead of comparing string prefixes: a crafted
    ``http://localhost:8080@evil.example/v1`` has host ``evil.example``
    and is rejected (the old prefix check let it through, #178).

    Private IPs (10.x, 172.16-31.x, 192.168.x) are NOT treated as local:
    they may be paid corporate gateways and must not silently receive the
    $0 bound (#496 follow-up).
    """
    if not isinstance(base_url, str):
        return False
    try:
        parts = urlsplit(base_url)
        host = parts.hostname or ""
    except ValueError:
        return False
    # Accept both http and https for loopback hostnames
    if parts.scheme not in ("http", "https"):
        return False
    if parts.username is not None or parts.password is not None or not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # Hostnames: accept localhost and host.docker.internal only.
        # Other dot-less service names (e.g. "ollama") are NOT accepted
        # because they may resolve to private IPs on the operator's
        # network; only literal loopback hostnames are genuinely free.
        return host in ("localhost", "host.docker.internal")
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        # ::ffff:8.8.8.8 reaches 8.8.8.8, so judge the IPv4 address.
        address = address.ipv4_mapped
    # Only loopback addresses are local. Private IPs are NOT local.
    return address.is_loopback


def provider_for_explicit_route(base_url: str) -> str:
    """Provider label for an operator-named REVIEW_BASE_URL route (#496).

    Known hosts carry the provider name the downstream pricing,
    temperature and attestation checks dispatch on; anything else stays
    "explicit" (and therefore unpriceable — fail-closed).
    """
    if is_direct_openai_base_url(base_url):
        return "openai"
    if is_direct_nvidia_base_url(base_url):
        return "nvidia"
    if is_direct_nous_base_url(base_url):
        return "nous"
    if is_openrouter(base_url):
        return "openrouter"
    if _is_local_endpoint(base_url):
        return "local"
    return "explicit"


def direct_cost_bounds(
    provider: str, base_url: str, model: str, messages: list[dict]
) -> ProviderCostBounds:
    """Return a verified per-request bound for an exact direct route."""
    if provider == "openai":
        return openai_cost_bounds(base_url, model, messages)

    prompt_bound = _serialized_prompt_bound(messages, f"{provider} direct-route")
    if (
        provider == "nvidia"
        and is_direct_nvidia_base_url(base_url)
        and model
        in {
            "stepfun-ai/step-5-preview",
            "z-ai/glm-5.3",
            "z-ai/glm-5.3-flash",
            "deepseek-ai/deepseek-v4.1-flash",
        }
    ):
        return ProviderCostBounds(
            prompt_rate=Decimal("0"),
            completion_rate=Decimal("0"),
            max_prompt_tokens=prompt_bound,
            completion_limit_parameter="max_tokens",
            price_policy_id="nvidia-nim-free-endpoint-prototyping-2026-10-19",
            # NIM does not report serving quantization; the serving-identity
            # check requires a stable non-empty label, same as direct OpenAI.
            quantization="not-reported",
        )
    if (
        provider == "nous"
        and is_direct_nous_base_url(base_url)
        and model == "stepfun/step-5-preview:free"
    ):
        scale = Decimal("1000000")
        return ProviderCostBounds(
            prompt_rate=Decimal("1.00") / scale,
            completion_rate=Decimal("2.70") / scale,
            max_prompt_tokens=prompt_bound,
            completion_limit_parameter="max_tokens",
            price_policy_id="nous-portal-step-5-preview-uncached-2026-10-19",
            # The Nous portal does not report the serving quantization; the
            # serving-identity check requires a stable non-empty label,
            # same as direct OpenAI and NIM.
            quantization="not-reported",
        )
    if provider == "local" and _is_local_endpoint(base_url):
        return ProviderCostBounds(
            prompt_rate=Decimal("0"),
            completion_rate=Decimal("0"),
            max_prompt_tokens=prompt_bound,
            completion_limit_parameter="max_tokens",
            price_policy_id="local-free-local-model",
            quantization="not-reported",
        )
    if (
        provider == "nvidia"
        and is_direct_nvidia_base_url(base_url)
        and model == "moonshotai/kimi-k3"
    ):
        raise UnpriceableRoute(
            "NVIDIA Kimi K3 free endpoint is deprecated; no partner-route price bound is configured"
        )
    raise UnpriceableRoute(
        "no verified price bound for this direct provider/model route"
    )


def chat_temperature_for_request(
    provider: str, base_url: str, model: str, reasoning: str | None
) -> int | None:
    """Return the supported Chat Completions temperature for a pinned route."""
    if (
        provider.casefold() == "openai"
        and is_direct_openai_base_url(base_url)
        and model == "gpt-6-luna"
        and reasoning != "none"
    ):
        # GPT-6 Luna rejects temperature when reasoning is enabled (including
        # the default effort); omit it and let the model use its documented default.
        return None
    return 0


def openrouter_inline_spend_facts(response: object, base_url: str) -> dict:
    """Read the cost and serving identity OpenRouter returns with the completion.

    OpenRouter's ``/generation`` record is eventually consistent: for a
    review-sized request it can stay unavailable for 45-60 minutes, long past
    any bounded wait. The chat-completion response itself already carries the
    authoritative facts the spend attestation needs:

    - ``usage.cost`` — the billed USD amount, at the provider's full
      precision; the generation record reports the same amount truncated
      to nine decimal places;
    - ``provider`` — the upstream that served the request;
    - ``openrouter_metadata.endpoints.available[].model`` — the served
      model's canonical (dated) slug, which the generation record also
      reports.

    This is the immediate source of truth; the generation record remains the
    independent cross-check and the crash-recovery source. A missing or
    malformed field yields no facts, and the caller falls back to the record.
    """
    if not is_openrouter(base_url):
        return {}
    facts: dict = {}

    usage = getattr(response, "usage", None)

    def _usage_field(name: str):
        # #283: usage may be an object or a plain dict; read both.
        if isinstance(usage, dict):
            return usage.get(name)
        return getattr(usage, name, None) if usage is not None else None

    raw_cost = _usage_field("cost")
    if not isinstance(raw_cost, bool) and isinstance(
        raw_cost, (int, float, str, Decimal)
    ):
        try:
            amount = Decimal(str(raw_cost))
        except (InvalidOperation, TypeError, ValueError):
            amount = None
        if amount is not None and amount.is_finite() and amount >= 0:
            facts["total_cost"] = amount

    provider = getattr(response, "provider", None)
    if isinstance(provider, str) and provider.strip():
        facts["provider_name"] = provider.strip()

    metadata = getattr(response, "openrouter_metadata", None)
    if isinstance(metadata, dict):
        endpoints = metadata.get("endpoints")
        if isinstance(endpoints, dict):
            available = endpoints.get("available")
            if isinstance(available, list):
                entries = [entry for entry in available if isinstance(entry, dict)]
                # Normalize at extraction (#863): strip each name so
                # live, journalled, and rebuilt facts are
                # byte-identical (the journal rebuild strips too).
                models = [
                    entry["model"].strip()
                    for entry in entries
                    if isinstance(entry.get("model"), str) and entry["model"].strip()
                ]
                if models:
                    facts["served_models"] = models
                # OpenRouter marks the endpoint it actually routed to. Prefer
                # that one over the head of the list, which can name another
                # upstream that was merely available.
                selected = next(
                    (
                        entry["model"].strip()
                        for entry in entries
                        if entry.get("selected") is True
                        and isinstance(entry.get("model"), str)
                        and entry["model"].strip()
                    ),
                    None,
                )
                if selected is not None:
                    facts["selected_model"] = selected

    prompt_tokens = _usage_field("prompt_tokens")
    completion_tokens = _usage_field("completion_tokens")
    if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
        facts["inline_prompt_tokens"] = prompt_tokens
    if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool):
        facts["inline_completion_tokens"] = completion_tokens
    return facts


def get_generation_stats(
    base_url: str, api_key: str, generation_id: str, *, wait_s: float = 62.0
) -> dict:
    """Read OpenRouter's authoritative USD cost/route record for one completion.

    The generation cost record is eventually consistent: for a review-sized
    request it can stay unavailable for 45-60 minutes after the completion
    returns. A 404 is therefore the normal response while the record is
    still being written, so ``wait_s`` bounds the total time spent waiting
    for it: ``wait_s=0`` reads the record exactly once. Any failure other
    than a 404 propagates.

    The caller does not depend on this record for the cost or the serving
    identity — the completion response already carries both (see
    ``openrouter_inline_spend_facts``) — so a record that is not yet visible
    does not fail the request. This record remains the independent
    cross-check and the crash-recovery source. When both sources are
    visible they must agree: the record reports the same billed amount
    truncated to nine decimals, and the caller owns that comparison.
    """
    if not is_openrouter(base_url):
        raise ValueError("generation statistics require an OpenRouter route")
    if not isinstance(generation_id, str) or not re.fullmatch(
        r"gen-[0-9A-Za-z-]+", generation_id
    ):
        raise ValueError("invalid OpenRouter generation id")
    wait_s = _validate_deadline(wait_s, "wait_s")
    query = urlencode({"id": generation_id})
    waited = 0.0
    last_404: urllib.error.HTTPError | None = None
    for delay in (0.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        if delay:
            if waited + delay > wait_s:
                raise (
                    last_404
                    if last_404 is not None
                    else ValueError("OpenRouter generation record is unavailable")
                )
            time.sleep(delay)
            waited += delay
        attempt_started = time.monotonic()
        try:
            request = urllib.request.Request(
                f"{base_url.rstrip('/')}/generation?{query}",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Accept": "application/json",
                },
            )
            with open_no_redirect(request, timeout=_FETCH_TIMEOUT_S) as response:
                payload = json.loads(
                    read_bounded(response, timeout_s=_FETCH_TIMEOUT_S),
                    parse_float=Decimal,
                )
        except urllib.error.HTTPError as exc:
            # #789: close every error response body; code/headers stay
            # valid on the closed HTTPError for the caller.
            exc.close()
            if exc.code != 404:
                raise
            # Charge the request's own duration against wait_s (#222):
            # a slow endpoint must not stretch the wait several-fold.
            waited += max(0.0, time.monotonic() - attempt_started)
            last_404 = exc
            continue
        break
    else:  # pragma: no cover — the loop always breaks or raises
        if last_404 is not None:
            raise last_404
        raise ValueError("OpenRouter generation record is unavailable")
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict) or data.get("id") != generation_id:
        raise ValueError("OpenRouter generation response does not match the request")
    cost = data.get("total_cost")
    if isinstance(cost, bool):
        raise ValueError("OpenRouter generation cost is invalid")
    try:
        cost = cost if isinstance(cost, Decimal) else Decimal(str(cost))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("OpenRouter generation cost is unavailable") from exc
    if not cost.is_finite() or cost < 0:
        raise ValueError("OpenRouter generation cost is invalid")
    return data | {"total_cost": cost}
