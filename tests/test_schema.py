"""TDD for engine.schema: construction and ordering."""

from engine.schema import Comment


def _c(**kw):
    base = dict(
        path="a.py",
        line=10,
        severity="minor",
        category="correctness",
        title="t",
        body="b",
        confidence=0.8,
    )
    base.update(kw)
    return Comment(**base)


def test_sort_key_orders_by_severity_then_confidence():
    blocker = _c(severity="blocker", confidence=0.71, path="z.py", line=1)
    minor_hi = _c(severity="minor", confidence=0.95, path="a.py", line=1)
    minor_lo = _c(severity="minor", confidence=0.80, path="a.py", line=1)
    ordered = sorted([minor_lo, blocker, minor_hi], key=lambda c: c.sort_key())
    assert ordered == [blocker, minor_hi, minor_lo]


def test_unknown_severity_sorts_last():
    weird = _c(severity="whatever", confidence=1.0)
    minor = _c(severity="minor", confidence=0.5)
    assert sorted([weird, minor], key=lambda c: c.sort_key()) == [minor, weird]
