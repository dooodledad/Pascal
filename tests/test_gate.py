"""TDD for engine.gate: the precision rules."""
from engine.gate import apply_gate, filter_added_line_comments, passes_gate
from engine.schema import Comment


def _c(**kw):
    base = dict(path="a.py", line=10, severity="minor", category="correctness",
                title="t", body="b", confidence=0.8)
    base.update(kw)
    return Comment(**base)


def test_confidence_floor_drops_unsure_findings():
    unsure = _c(confidence=0.65)
    assert passes_gate(unsure, min_confidence=0.7, allow_nits=False) is False
    assert passes_gate(unsure, min_confidence=0.6, allow_nits=False) is True


def test_nits_dropped_unless_allowed_and_confident():
    nit = _c(severity="nit", confidence=0.95)
    assert passes_gate(nit, min_confidence=0.7, allow_nits=False) is False
    assert passes_gate(nit, min_confidence=0.7, allow_nits=True) is True
    unsure_nit = _c(severity="nit", confidence=0.75)
    assert passes_gate(unsure_nit, min_confidence=0.7, allow_nits=True) is False


def test_style_category_needs_high_confidence_even_when_not_nit():
    style = _c(category="style", confidence=0.8)
    assert passes_gate(style, min_confidence=0.7, allow_nits=False) is False
    style_hi = _c(category="style", confidence=0.95)
    assert passes_gate(style_hi, min_confidence=0.7, allow_nits=False) is True


def test_dedupe_keeps_most_confident_on_same_line():
    a = _c(line=100, confidence=0.9, title="first")
    b = _c(line=102, confidence=0.8, title="second")   # within ±3
    c = _c(line=100, confidence=0.7, title="first")    # same title
    out = apply_gate([a, b, c], min_confidence=0.7, allow_nits=False)
    assert out == [a]


def test_apply_gate_filters_then_dedupes():
    keep = _c(severity="blocker", confidence=0.95, line=1, title="real bug")
    drop = _c(confidence=0.5, line=2, title="noise")
    out = apply_gate([keep, drop], min_confidence=0.7, allow_nits=False)
    assert out == [keep]


def test_added_line_filter_is_shared_and_rejects_unanchored_comments():
    files = [{"path": "src/a.py", "patch": "@@ -1,2 +1,3 @@\n context\n+added\n old"}]
    added = _c(path="src/a.py", line=2, title="on added line")
    context = _c(path="src/a.py", line=1, title="on context line")
    other = _c(path="src/missing.py", line=2, title="unknown path")
    traversal = _c(path="../escape.py", line=2, title="invalid path")

    kept, rejected = filter_added_line_comments(
        [added, context, other, traversal], files
    )

    assert kept == [added]
    assert [item["reason"] for item in rejected] == [
        "line_not_added",
        "file_not_changed",
        "invalid_path",
    ]


def test_added_line_can_contain_leading_plus_characters():
    comment = _c(path="src/a.py", line=1, title="valid plus-prefixed line")
    files = [{"path": "src/a.py", "patch": "@@ -0,0 +1 @@\n+++ actual code"}]

    kept, rejected = filter_added_line_comments([comment], files)

    assert kept == [comment]
    assert rejected == []


def test_expert_agreement_keeps_only_multi_expert_findings():
    """Two experts on the same line/title survive; a lone expert does not."""
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="same bug", expert_origin="correctness")
    b = _c(line=11, title="same bug", expert_origin="security")   # within ±3, same title
    lone = _c(line=50, title="only one saw this", expert_origin="testing")

    out = filter_expert_agreement([a, b, lone], min_experts=2)

    assert {c.expert_origin for c in out} == {"correctness"}
    assert lone not in out


def test_expert_agreement_within_window_across_line_buckets():
    """Lines 5 and 7 are within ±3 even though they fall in different //3 buckets."""
    from engine.gate import filter_expert_agreement

    a = _c(line=5, title="same bug", expert_origin="correctness")
    b = _c(line=7, title="same bug", expert_origin="security")

    out = filter_expert_agreement([a, b], min_experts=2)

    assert out == [a]  # both survived the gate; dedupe keeps one


def test_expert_agreement_same_location_different_titles():
    from engine.gate import filter_expert_agreement

    a = _c(line=5, title="bug one", expert_origin="correctness")
    b = _c(line=7, title="bug two", expert_origin="security")

    out = filter_expert_agreement([a, b], min_experts=2)

    assert out == [a]


def test_expert_agreement_identical_title_at_distant_lines():
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="identical title", expert_origin="correctness")
    b = _c(line=200, title="Identical Title", expert_origin="security")

    out = filter_expert_agreement([a, b], min_experts=2)

    assert out == [a]


def test_expert_agreement_requires_distinct_experts():
    """A single expert duplicated must not satisfy min_experts=2."""
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="dup", expert_origin="correctness")
    b = _c(line=10, title="dup", expert_origin="correctness")

    assert filter_expert_agreement([a, b], min_experts=2) == []


def test_expert_agreement_distant_lines_different_titles_disagree():
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="one", expert_origin="correctness")
    b = _c(line=50, title="two", expert_origin="security")

    assert filter_expert_agreement([a, b], min_experts=2) == []


def test_expert_agreement_identical_title_in_different_files_disagrees():
    """Title agreement requires the same file, like location agreement."""
    from engine.gate import filter_expert_agreement

    a = _c(path="a.py", line=10, title="same bug", expert_origin="correctness")
    b = _c(path="b.py", line=10, title="same bug", expert_origin="security")

    assert filter_expert_agreement([a, b], min_experts=2) == []


def test_expert_agreement_chain_does_not_carry_a_finding_over_threshold():
    """A agrees only with B (same expert) and B with C: A is dropped, B/C kept
    (then deduped to B). Agreement is direct, not transitive via components."""
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="x", expert_origin="correctness")
    b = _c(line=500, title="x", expert_origin="correctness")  # title-agrees with a
    c = _c(line=501, title="y", expert_origin="security")     # location-agrees with b

    out = filter_expert_agreement([a, b, c], min_experts=2)

    assert a not in out
    assert out == [b]
def test_apply_gate_max_comments_keeps_blockers_first():
    """The repo cap sheds noise before blockers: severity, then confidence."""
    import pytest

    minor = _c(severity="minor", confidence=0.99, line=1, title="loud minor")
    blocker = _c(severity="blocker", confidence=0.7, line=100, title="quiet blocker")
    major = _c(severity="major", confidence=0.8, line=200, title="major one")

    out = apply_gate([minor, blocker, major], min_confidence=0.7,
                     allow_nits=False, max_comments=2)

    assert out == [blocker, major]
    with pytest.raises(ValueError):
        apply_gate([minor], min_confidence=0.7, allow_nits=False, max_comments=0)
    with pytest.raises(ValueError):
        apply_gate([minor], min_confidence=0.7, allow_nits=False, max_comments=True)


def test_expert_agreement_min_experts_one_is_identity():
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="bug", expert_origin="correctness")
    assert filter_expert_agreement([a], min_experts=1) == [a]


def test_expert_agreement_passes_unattributed_comments_through():
    """Comments with no expert_origin (single-review path) are unaffected."""
    from engine.gate import filter_expert_agreement

    plain = _c(line=10, title="plain")
    assert filter_expert_agreement([plain], min_experts=2) == [plain]
