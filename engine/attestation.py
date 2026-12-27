"""Read and judge provider spend data (moved from engine.client).

Pure parsing: nothing here sends a request or touches the ledger.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_DOWN

from . import providers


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


def _usage_token_count(usage: object, key: str) -> int | None:
    value = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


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
