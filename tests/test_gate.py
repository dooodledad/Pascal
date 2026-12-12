"""TDD for engine.gate: the precision rules."""
from engine.gate import apply_gate, changed_right_lines, filter_added_line_comments, passes_gate
from engine.schema import Comment


def _c(**kw):
    base = dict(path="a.py", line=10, severity="minor", category="correctness",
                title="t", body="b", confidence=0.8)
    base.update(kw)
    return Comment(**base)


def test_changed_right_lines_reads_combined_hunks():
    """#449: combined @@ hunks use two-char prefixes, one per parent,
    each comparing the result against that parent. The reviewed
    base is parent 1, so a new-side addition is '+' in the FIRST
    column (`++` or `+ `); ` +` is content already in parent 1 and
    does not count. The new-side range is the last + triple."""
    patch = (
        "@@@ -1,2 -1,2 +1,5 @@@\n"
        "  ctx\n"          # line 1: context (both parents) -> right 1
        "++added\n"        # new vs both parents -> right line 2
        "+ from_p2\n"      # new vs parent 1 (from parent 2) -> right line 3
        " +already_p1\n"    # already in parent 1 -> right line 4, not added
        "- removed\n"      # parent-1-only line: absent from result, no number
        "++after\n"        # -> right line 5 (NOT 6: `- ` must not advance)
        "\\ No newline at end of file\n"
    )
    assert changed_right_lines(patch) == {2, 3, 5}
    # ` +` is present verbatim in parent 1/HEAD — never an addition.
    patch2 = "@@@ -1,1 -1,1 +1,1 @@@\n +only_p2\n"
    assert changed_right_lines(patch2) == set()
    # `+ ` is genuinely new relative to parent 1 — it counts (#449 review).
    patch3 = "@@@ -1,1 -1,1 +1,1 @@@\n+ only_p1\n"
    assert changed_right_lines(patch3) == {1}


def test_changed_right_lines_rejects_three_parent_combined_hunks():
    """#449 review: the body accounting reads exactly two prefix
    columns, so headers with !=2 parent ranges must fail closed
    (hunk skipped) rather than mis-number later additions — a
    3-parent line whose only '-' is in column 3 has blank columns
    1-2 and would wrongly advance the counter."""
    patch = (
        "@@@ -1,1 -1,1 -1,1 +1,1 @@@\n"
        "  -gone_from_p3\n"  # absent from result: consumes no number
        "+++added\n"          # would be mis-numbered as line 2 if read
    )
    assert changed_right_lines(patch) == set()
    patch4 = (
        "@@@@ -1,1 -1,1 -1,1 +1,1 @@@@\n"
        "+++added\n"
    )
    assert changed_right_lines(patch4) == set()


def test_combined_hunk_tolerates_trailing_stripped_short_lines():
    """#480: trailing-whitespace stripping turns blank context `"  "`
    into `""` and `"+ "` into `"+"` inside combined hunks; short
    prefixes are padded so accounting matches canonical patches."""
    # "" == "  " context: advances, no addition.
    assert changed_right_lines(
        "@@@ -1,2 -1,2 +1,3 @@@\n\n++added\n"
    ) == {2}
    # "+" == "+ " (parent-2-only addition): adds and advances.
    assert changed_right_lines(
        "@@@ -1,1 -1,1 +1,2 @@@\n+\n++next\n"
    ) == {1, 2}
    # "-" == "- " (parent-1-only removal): no add, no advance.
    assert changed_right_lines(
        "@@@ -1,2 -1,2 +1,2 @@@\n-\n++next\n"
    ) == {1}
    # Single space == "  " with second column stripped.
    assert changed_right_lines(
        "@@@ -1,2 -1,2 +1,3 @@@\n \n++added\n"
    ) == {2}


def test_plain_hunk_blank_line_without_space_advances():
    """#227: a bare "" inside a plain hunk is a blank context line
    whose leading space was stripped in transit — it advances."""
    patch = "@@ -1,3 +1,4 @@\n ctx\n\n+added\n"
    assert changed_right_lines(patch) == {3}
    patch_spaced = "@@ -1,3 +1,4 @@\n ctx\n \n+added\n"
    assert changed_right_lines(patch_spaced) == {3}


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


def test_dedupe_keeps_most_confident_when_emitted_last_on_same_line():
    """#750: the confidence sort must pin even when the most-confident
    duplicate is emitted last — without it, first-in-iteration wins."""
    lo = _c(line=100, confidence=0.7, title="first")
    hi = _c(line=102, confidence=0.9, title="second")   # within ±3
    out = apply_gate([lo, hi], min_confidence=0.7, allow_nits=False)
    assert out == [hi]


def test_dedupe_keeps_most_confident_when_emitted_last_on_same_title():
    """#750: identical-title duplicates also resolve to the most
    confident regardless of emission order (clash branch 2)."""
    lo = _c(line=100, confidence=0.7, title="Same Bug")
    hi = _c(line=200, confidence=0.9, title="same bug")   # distant line
    out = apply_gate([lo, hi], min_confidence=0.7, allow_nits=False)
    assert out == [hi]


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
