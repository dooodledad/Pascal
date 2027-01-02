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


def log_safe(value: object) -> str:
    """Render ``value`` for a log line with control characters replaced.

    Untrusted header values, file names and provider error text can carry
    CR/LF, ESC/ANSI, NUL or C1 control characters; interpolating them
    with %s lets a remote caller forge log lines or inject terminal
    escapes. Replace every control character except TAB with ``?``
    (#486). JSON model output and provider errors can also decode to
    unpaired UTF-16 surrogates (e.g. ``\\ud800``), which cannot be
    encoded as UTF-8: a strict handler raises UnicodeEncodeError and
    drops the line (#3163), so replace those with ``?`` too.
    Non-strings are stringified like %s would do.
    """
    try:
        text = value if isinstance(value, str) else str(value)
    except Exception:  # noqa: BLE001 — log rendering must never raise
        # #3154: e.g. a huge int (or an exception whose args contain one)
        # exceeds int_max_str_digits and str() raises ValueError. Fall back
        # to bounded_repr's never-raise type-name placeholder.
        text = bounded_repr(value)
    return "".join(
        "?"
        if (ord(ch) < 0x20 and ch != "\t")
        or ord(ch) == 0x7F
        or 0x80 <= ord(ch) <= 0x9F
        or 0xD800 <= ord(ch) <= 0xDFFF
        else ch
        for ch in text
    )
