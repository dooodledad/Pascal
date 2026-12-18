"""One bounded-repr helper for diagnostic/refusal messages (#2048).

A huge int exceeds CPython's int_max_str_digits, a deep container raises
RecursionError, and a rambling value should not bloat an error message:
fall back to a safe placeholder and cap the rendered text. Previously
this helper was copy-pasted six times across five modules (and defined
twice — shadowed — in engine/config.py); this module is the single owner.
"""

from __future__ import annotations


def bounded_repr(
    value: object, *, limit: int = 120, fallback: str | None = None
) -> str:
    """repr() capped at ``limit`` chars; never raises.

    On a repr() failure returns ``fallback`` when given, otherwise the
    type name in angle brackets. Truncated text ends in ``...``.
    """
    try:
        text = repr(value)
    except Exception:  # noqa: BLE001 — diagnostic repr must never raise
        if fallback is None:
            return f"<{type(value).__name__}>"
        return fallback
    if limit <= 0:
        # #2244: a negative slice bound (`text[: limit - 3]`) counted from
        # the END of the string, so a limit below 3 EXPANDED the output
        # past the cap (and past len(text)). Nothing fits: return empty.
        return ""
    if len(text) > limit:
        if limit < 3:
            # No room for the "..." marker plus content; keep the cap.
            return text[:limit]
        return text[: limit - 3] + "..."
    return text
