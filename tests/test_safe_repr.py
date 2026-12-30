"""Tests for engine/safe_repr.py — the shared bounded-repr helper (#2048)."""

from engine.safe_repr import bounded_repr


def test_bounded_repr_respects_tiny_limits():
    """Regression #2244: a limit below 3 made `text[: limit - 3]` slice
    from the END of the string, so the output grew past the cap (and past
    len(text)). The cap must hold for every limit."""
    text = repr("hello world")
    for limit in (2, 1, 0, -1):
        result = bounded_repr("hello world", limit=limit)
        assert len(result) <= max(0, limit), (limit, result)
    assert bounded_repr("hello world", limit=2) == text[:2]
    assert bounded_repr("hello world", limit=0) == ""
    assert bounded_repr("hello world", limit=-1) == ""


def test_bounded_repr_keeps_the_marker_when_it_fits():
    """The truncation marker stays for a limit that can hold it."""
    assert bounded_repr("x" * 200, limit=40) == repr("x" * 200)[:37] + "..."
    assert bounded_repr("x" * 200, limit=3) == "..."
    assert bounded_repr("x" * 200) == repr("x" * 200)[:117] + "..."


def test_bounded_repr_never_raises_for_unrepresentable_values():
    class _DeepRepr:
        def __repr__(self):
            raise RecursionError("deep")

    assert bounded_repr(_DeepRepr()) == "<_DeepRepr>"
    assert bounded_repr(_DeepRepr(), limit=0) == "<_DeepRepr>"


def test_log_safe_replaces_control_characters_486():
    """Regression #486: log_safe replaces CR/LF/ESC/NUL/C1 control chars
    (preserving TAB and printable text) so untrusted values cannot forge
    log lines or inject terminal escapes."""
    from engine.safe_repr import log_safe

    assert log_safe("ok\tkeep") == "ok\tkeep"
    assert log_safe("a\r\nb\x1b[31mRED\x1b[0m\x00\x7f\x9b") == "a??b?[31mRED?[0m???"
    assert log_safe(42) == "42"
    assert log_safe(None) == "None"


def test_log_safe_replaces_lone_surrogates_3163():
    """Regression #3163: log_safe left U+D800-U+DFFF lone surrogates
    intact, so a model title/provider error containing JSON "\\ud800"
    reached the strict-UTF-8 RotatingFileHandler and emit raised
    UnicodeEncodeError, dropping the log line and spamming stderr."""
    from engine.safe_repr import log_safe

    assert log_safe("title \ud800 crash") == "title ? crash"
    assert log_safe("\udfffend\ud800") == "?end?"
    assert log_safe("\ufffdok") == "\ufffdok"  # U+FFFD itself is fine


def test_log_safe_never_raises_for_huge_ints_and_exceptions_3154():
    """Regression #3154: a huge int (or an exception carrying one) makes
    str() raise ValueError; log_safe must fall back instead of escaping
    a log-and-continue handler."""
    from engine.safe_repr import log_safe

    huge = 10**5000
    assert log_safe(huge) == "<int>"
    assert log_safe(ValueError(huge)) == "<ValueError>"

    class _BadStr:
        def __str__(self):
            raise RuntimeError("boom")

        def __repr__(self):
            raise RuntimeError("boom")

    assert log_safe(_BadStr()) == "<_BadStr>"
