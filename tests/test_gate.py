"""TDD for engine.gate: the precision rules."""

import pytest

from engine.gate import (
    apply_gate,
    changed_right_lines,
    dedupe,
    filter_added_line_comments,
    filter_expert_agreement,
    passes_gate,
)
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


def test_changed_right_lines_reads_combined_hunks():
    """#449: combined @@ hunks use two-char prefixes, one per parent,
    each comparing the result against that parent. The reviewed
    base is parent 1, so a new-side addition is '+' in the FIRST
    column (`++` or `+ `); ` +` is content already in parent 1 and
    does not count. The new-side range is the last + triple."""
    patch = (
        "@@@ -1,2 -1,2 +1,5 @@@\n"
        "  ctx\n"  # line 1: context (both parents) -> right 1
        "++added\n"  # new vs both parents -> right line 2
        "+ from_p2\n"  # new vs parent 1 (from parent 2) -> right line 3
        " +already_p1\n"  # already in parent 1 -> right line 4, not added
        "- removed\n"  # parent-1-only line: absent from result, no number
        "++after\n"  # -> right line 5 (NOT 6: `- ` must not advance)
        "\\ No newline at end of file\n"
    )
    assert changed_right_lines(patch) == {2, 3, 5}
    # ` +` is present verbatim in parent 1/HEAD — never an addition.
    patch2 = "@@@ -1,1 -1,1 +1,1 @@@\n +only_p2\n"
    assert changed_right_lines(patch2) == set()
    # `+ ` is genuinely new relative to parent 1 — it counts (#449 review).
    patch3 = "@@@ -1,1 -1,1 +1,1 @@@\n+ only_p1\n"
    assert changed_right_lines(patch3) == {1}


def test_changed_right_lines_does_not_split_unicode_line_boundaries_1584():
    """Regression #1584: splitlines() tore a deleted line containing
    U+2028/VT/FF/NEL/U+2029/FS into a fake added '+evil' line, shifting
    every later line number and letting a context-line finding pass."""
    for sep in ("\u2028", "\u2029", "\x0b", "\x0c", "\x85", "\x1c"):
        patch = f"@@ -1,3 +1,3 @@\n ctx1\n-old{sep}+evil\n+real\n ctx2\n"
        assert changed_right_lines(patch) == {2}, repr(sep)
        kept, rejected = filter_added_line_comments(
            [_c(path="src/a.py", line=3)], [{"path": "src/a.py", "patch": patch}]
        )
        assert kept == [] and rejected[0]["reason"] == "line_not_added", repr(sep)


def test_changed_right_lines_rejects_three_parent_combined_hunks():
    """#449 review: the body accounting reads exactly two prefix
    columns, so headers with !=2 parent ranges must fail closed
    (hunk skipped) rather than mis-number later additions — a
    3-parent line whose only '-' is in column 3 has blank columns
    1-2 and would wrongly advance the counter."""
    patch = (
        "@@@ -1,1 -1,1 -1,1 +1,1 @@@\n"
        "  -gone_from_p3\n"  # absent from result: consumes no number
        "+++added\n"  # would be mis-numbered as line 2 if read
    )
    assert changed_right_lines(patch) == set()
    patch4 = "@@@@ -1,1 -1,1 -1,1 +1,1 @@@@\n+++added\n"
    assert changed_right_lines(patch4) == set()


def test_combined_hunk_tolerates_trailing_stripped_short_lines():
    """#480: trailing-whitespace stripping turns blank context `"  "`
    into `""` and `"+ "` into `"+"` inside combined hunks; short
    prefixes are padded so accounting matches canonical patches."""
    # "" == "  " context: advances, no addition.
    assert changed_right_lines("@@@ -1,2 -1,2 +1,3 @@@\n\n++added\n") == {2}
    # "+" == "+ " (parent-2-only addition): adds and advances.
    assert changed_right_lines("@@@ -1,1 -1,1 +1,2 @@@\n+\n++next\n") == {1, 2}
    # "-" == "- " (parent-1-only removal): no add, no advance.
    assert changed_right_lines("@@@ -1,2 -1,2 +1,2 @@@\n-\n++next\n") == {1}
    # Single space == "  " with second column stripped.
    assert changed_right_lines("@@@ -1,2 -1,2 +1,3 @@@\n \n++added\n") == {2}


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


def test_formatting_category_needs_high_confidence_1365():
    """Regression #1365: prompt v12/v14 emit `formatting`, but only
    `style` was in NIT_CATEGORIES, so formatting findings at the base
    threshold leaked through nit suppression."""
    low = _c(category="formatting", confidence=0.75)
    assert passes_gate(low, min_confidence=0.7, allow_nits=False) is False
    assert passes_gate(low, min_confidence=0.7, allow_nits=True) is False
    high = _c(category="formatting", confidence=0.95)
    assert passes_gate(high, min_confidence=0.7, allow_nits=False) is True
    assert passes_gate(high, min_confidence=0.7, allow_nits=True) is True


def test_style_category_needs_high_confidence_even_when_not_nit():
    style = _c(category="style", confidence=0.8)
    assert passes_gate(style, min_confidence=0.7, allow_nits=False) is False
    style_hi = _c(category="style", confidence=0.95)
    assert passes_gate(style_hi, min_confidence=0.7, allow_nits=False) is True


def test_dedupe_keeps_most_confident_on_same_line():
    a = _c(line=100, confidence=0.9, title="first")
    b = _c(line=102, confidence=0.8, title="second")  # within ±3
    c = _c(line=100, confidence=0.7, title="first")  # same title
    out = apply_gate([a, b, c], min_confidence=0.7, allow_nits=False)
    assert out == [a]


def test_dedupe_keeps_most_confident_when_emitted_last_on_same_line():
    """#750: the confidence sort must pin even when the most-confident
    duplicate is emitted last — without it, first-in-iteration wins."""
    lo = _c(line=100, confidence=0.7, title="first")
    hi = _c(line=102, confidence=0.9, title="second")  # within ±3
    out = apply_gate([lo, hi], min_confidence=0.7, allow_nits=False)
    assert out == [hi]


def test_dedupe_keeps_most_confident_when_emitted_last_on_same_title():
    """#750: identical-title duplicates also resolve to the most
    confident regardless of emission order (clash branch 2)."""
    lo = _c(line=100, confidence=0.7, title="Same Bug")
    hi = _c(line=200, confidence=0.9, title="same bug")  # distant line
    out = apply_gate([lo, hi], min_confidence=0.7, allow_nits=False)
    assert out == [hi]


def test_apply_gate_filters_then_dedupes():
    keep = _c(severity="blocker", confidence=0.95, line=1, title="real bug")
    drop = _c(confidence=0.5, line=2, title="noise")
    out = apply_gate([keep, drop], min_confidence=0.7, allow_nits=False)
    assert out == [keep]


def test_added_line_filter_computes_only_commented_paths_775(monkeypatch):
    """Regression #775: changed_right_lines ran for every file in the
    diff on every gate pass regardless of which paths comments target.
    A comment on one file of a 50-file diff must parse only that
    file's patch (duplicate entries for the path still union)."""
    from engine import gate as gate_mod

    calls: list[str] = []
    real = gate_mod.changed_right_lines

    def counting(patch):
        calls.append(patch)
        return real(patch)

    monkeypatch.setattr(gate_mod, "changed_right_lines", counting)
    files = [
        {"path": f"f{i}.py", "patch": f"@@ -1 +1,2 @@\n+x{i}\n+y{i}"} for i in range(50)
    ]
    kept, rejected = filter_added_line_comments(
        [_c(path="f7.py", line=1, title="anchored")], files
    )
    assert [c.path for c in kept] == ["f7.py"]
    assert rejected == []
    assert calls == [files[7]["patch"]]
    # Duplicate entries for a targeted path still union their hunks.
    dup_files = [
        {"path": "a.py", "patch": "@@ -1 +1 @@\n+first"},
        {"path": "a.py", "patch": "@@ -5 +5 @@\n+second"},
        {"path": "b.py", "patch": "@@ -1 +1 @@\n+other"},
    ]
    calls.clear()
    kept, rejected = filter_added_line_comments(
        [_c(path="a.py", line=5, title="second entry")], dup_files
    )
    assert [c.line for c in kept] == [5]
    assert calls == [dup_files[0]["patch"], dup_files[1]["patch"]]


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


def test_added_line_filter_rejects_absolute_paths():
    """#927: an absolute comment path is invalid_path even when the
    PR changed a file at that exact absolute path."""
    patch = "@@ -0,0 +1 @@\n+x\n"
    files = [{"filename": "/etc/a.py", "patch": patch}]
    comment = _c(path="/etc/a.py", line=1, title="absolute path")

    kept, rejected = filter_added_line_comments([comment], files)

    assert kept == []
    assert rejected == [{"title": "absolute path", "reason": "invalid_path"}]
    # Control: the same relative path is kept.
    kept, rejected = filter_added_line_comments(
        [_c(path="a.py", line=1)], [{"filename": "a.py", "patch": patch}]
    )
    assert [c.path for c in kept] == ["a.py"] and rejected == []


def test_added_line_can_contain_leading_plus_characters():
    comment = _c(path="src/a.py", line=1, title="valid plus-prefixed line")
    files = [{"path": "src/a.py", "patch": "@@ -0,0 +1 @@\n+++ actual code"}]

    kept, rejected = filter_added_line_comments([comment], files)

    assert kept == [comment]
    assert rejected == []


def test_added_line_filter_skips_non_comment_entries():
    """#1891: malformed non-Comment entries are dropped like the other
    gate stages' is_well_formed guard instead of raising AttributeError."""
    files = [{"filename": "a.py", "patch": "@@ -1 +1 @@\n+x\n"}]
    good = _c(path="a.py", line=1, title="ok")

    kept, rejected = filter_added_line_comments(
        [None, "str", {"path": "a.py"}, 7, good], files
    )

    assert kept == [good]
    assert rejected == []


def test_added_line_filter_resolves_whitespace_paths_and_padded_fallback():
    """Regression #1907: exact changed-file keys with leading/trailing
    whitespace are accepted; padded model paths still resolve through
    the stripped fallback and are normalized to the file key."""
    patch = "@@ -0,0 +1 @@\n+x\n"
    trail = _c(path="space.py ", line=1, title="trailing")
    lead = _c(path=" lead.py", line=1, title="leading")
    files = [
        {"filename": "space.py ", "patch": patch},
        {"filename": " lead.py", "patch": patch},
    ]
    kept, rejected = filter_added_line_comments([trail, lead], files)
    assert [c.path for c in kept] == ["space.py ", " lead.py"]
    assert rejected == []

    padded = _c(path=" space.py", line=1, title="padded")
    kept, rejected = filter_added_line_comments(
        [padded], [{"filename": "space.py", "patch": patch}]
    )
    assert [c.path for c in kept] == ["space.py"]
    assert rejected == []


def test_expert_agreement_keeps_only_multi_expert_findings():
    """Two experts on the same line/title survive; a lone expert does not."""
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="same bug", expert_origin="correctness")
    b = _c(line=11, title="same bug", expert_origin="security")  # within ±3, same title
    lone = _c(line=50, title="only one saw this", expert_origin="testing")

    out = filter_expert_agreement([a, b, lone], min_experts=2)

    assert {c.expert_origin for c in out} == {"correctness", "security"}
    assert lone not in out


def test_expert_agreement_within_window_across_line_buckets():
    """Lines 5 and 7 are within ±3 even though they fall in different //3 buckets."""
    from engine.gate import filter_expert_agreement

    a = _c(line=5, title="same bug", expert_origin="correctness")
    b = _c(line=7, title="same bug", expert_origin="security")

    out = filter_expert_agreement([a, b], min_experts=2)

    assert out == [a, b]  # both survived; the caller's gate dedupes


def test_expert_agreement_same_location_different_titles():
    from engine.gate import filter_expert_agreement

    a = _c(line=5, title="bug one", expert_origin="correctness")
    b = _c(line=7, title="bug two", expert_origin="security")

    out = filter_expert_agreement([a, b], min_experts=2)

    assert out == [a, b]


def test_expert_agreement_identical_title_at_distant_lines():
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="identical title", expert_origin="correctness")
    b = _c(line=200, title="Identical Title", expert_origin="security")

    out = filter_expert_agreement([a, b], min_experts=2)

    assert out == [a, b]


def test_expert_agreement_requires_distinct_experts():
    """A single expert duplicated must not satisfy min_experts=2."""
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="dup", expert_origin="correctness")
    b = _c(line=10, title="dup", expert_origin="correctness")

    assert filter_expert_agreement([a, b], min_experts=2) == []


def test_expert_agreement_treats_non_string_expert_origin_as_unattributed():
    """#1890: unhashable or mixed-type expert_origin must not raise
    TypeError from hashing/sorting; it is treated as unattributed."""
    for bad in (["x"], {"a": 1}, 1, 2.5, True):
        a = _c(line=10, title="same", expert_origin=bad)
        b = _c(line=10, title="same", expert_origin=bad)
        out = filter_expert_agreement([a, b], min_experts=2)
        assert len(out) == 2  # unattributed fallback keeps both; gate dedupes
    # Mixed-type same-path sort: int 1 is unattributed, str expert is lone.
    mixed = _c(line=1, title="t1", expert_origin=1)
    lone = _c(line=2, title="t2", expert_origin="sec")
    assert filter_expert_agreement([mixed, lone], min_experts=2) == [mixed]
    # Control: two distinct str experts still agree and survive.
    good_a = _c(line=10, title="bug", expert_origin="correctness")
    good_b = _c(line=11, title="bug", expert_origin="security")
    assert {c.expert_origin for c in filter_expert_agreement([good_a, good_b], 2)} == {
        "correctness",
        "security",
    }


def test_expert_agreement_empty_titles_do_not_agree_801():
    """Regression #801: two findings with empty/whitespace-only titles on
    distant lines from different experts must not "agree" via an empty
    normalized title. Mutation-verified: letting the empty title into the
    by-title index (dropping the ``if t`` guards) forge-agrees them."""
    a = _c(line=10, title="", expert_origin="correctness")
    b = _c(line=200, title="   ", expert_origin="security")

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
    (the caller's gate then dedupes). Agreement is direct, not transitive via
    components."""
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="x", expert_origin="correctness")
    b = _c(line=500, title="x", expert_origin="correctness")  # title-agrees with a
    c = _c(line=501, title="y", expert_origin="security")  # location-agrees with b

    out = filter_expert_agreement([a, b, c], min_experts=2)

    assert a not in out
    assert out == [b, c]


def test_apply_gate_max_comments_keeps_blockers_first():
    """The repo cap sheds noise before blockers: severity, then confidence."""
    import pytest

    minor = _c(severity="minor", confidence=0.99, line=1, title="loud minor")
    blocker = _c(severity="blocker", confidence=0.7, line=100, title="quiet blocker")
    major = _c(severity="major", confidence=0.8, line=200, title="major one")

    out = apply_gate(
        [minor, blocker, major], min_confidence=0.7, allow_nits=False, max_comments=2
    )

    assert out == [blocker, major]
    with pytest.raises(ValueError):
        apply_gate([minor], min_confidence=0.7, allow_nits=False, max_comments=0)
    with pytest.raises(ValueError):
        apply_gate([minor], min_confidence=0.7, allow_nits=False, max_comments=True)


def test_expert_agreement_min_experts_one_is_identity():
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="bug", expert_origin="correctness")
    assert filter_expert_agreement([a], min_experts=1) == [a]


def test_moved_anchor_reports_only_edits_near_the_line():
    from engine.gate import moved_anchor

    for patch, line, moved in [
        ("@@ -1 +1,4 @@\n a\n+x\n+y\n+z", 40, None),
        ("@@ -40,3 +43,3 @@\n a\n-old\n+new\n b", 41, 44),
        ("@@ -40,3 +40,2 @@\n a\n-gone\n b", 41, 41),
        ("@@ -10,2 +10,3 @@\n a\n+guard\n b", 12, 13),
        ("@@ -10,2 +10,3 @@\n a\n+guard\n b", 14, None),
        ("@@ -1 +1,4 @@\n a\n+x\n+y\n+z\n@@ -40 +43 @@\n-o\n+n", 40, 43),
        ("", 1, None),
        (None, 1, None),
    ]:
        assert moved_anchor(patch, line) == moved, (patch, line)


def test_moved_anchor_does_not_split_unicode_line_boundaries_3144():
    """Regression #3144: moved_anchor iterated patch.splitlines(), which
    also breaks on U+2028/U+2029/VT/FF/NEL/FS/GS/RS that sit *inside* a
    diff line. Each stray fragment was counted as a context line, advancing
    both counters, so a far edit drifted into the touched radius and the
    anchor moved (letting _addressed_findings mark an untouched finding as
    addressed). _lf_lines (#1584) is the LF-only fix its sibling
    changed_right_lines already got."""
    from engine.gate import moved_anchor

    for sep in ("\u2028", "\u2029", "\x0b", "\x0c", "\x85", "\x1c", "\x1d", "\x1e"):
        # Far edit: the +/- lines sit at old 40..42, outside radius 2 of
        # line 50, so nothing near 50 was touched -> None. splitlines()
        # advanced the old counter 7 extra (one per embedded separator) and
        # returned a non-None anchor instead.
        far = f"@@ -40,3 +42,3 @@\n ctx{sep * 7}\n+added\n tail\n"
        assert moved_anchor(far, 50) is None, repr(sep)
        # Near edit: a removed line exactly at 49 anchors at new 51,
        # unchanged by embedded separators (the fix must not over-correct).
        near = f"@@ -49,3 +51,3 @@\n ctx{sep * 7}\n-old\n+new\n tail\n"
        assert moved_anchor(near, 49) == 51, repr(sep)


def test_expert_agreement_rejects_unvalidated_min_experts():
    """#1724: str/None crashed raw TypeError; float/NaN/inf/bool
    silently mis-gated (dropping every attributed finding or acting
    as 1). Every unvalidated threshold now raises the named
    ValueError, mirroring apply_gate's max_comments contract."""
    from engine.gate import filter_expert_agreement

    a = _c(line=10, title="bug", expert_origin="correctness")
    for bad in ("2", None, 2.5, 0.5, True, False, float("nan"), float("inf"), 0, -1):
        with pytest.raises(ValueError, match="min_experts must be a positive integer"):
            filter_expert_agreement([a], min_experts=bad)
    # Valid thresholds are unaffected.
    assert filter_expert_agreement([a], min_experts=1) == [a]
    assert filter_expert_agreement([a], min_experts=2) == []


def test_expert_agreement_passes_unattributed_comments_through():
    """Comments with no expert_origin (single-review path) are unaffected."""
    from engine.gate import filter_expert_agreement

    plain = _c(line=10, title="plain")
    assert filter_expert_agreement([plain], min_experts=2) == [plain]


def test_non_string_filename_does_not_shadow_valid_path():
    """Regression #1040 (gate twin of #867): a truthy non-string
    `filename` must not shadow a valid string `path` — the old
    `file.get("filename") or file.get("path")` selected the int,
    failed the isinstance guard, and rejected every comment on the
    file as file_not_changed."""
    comment = _c(path="a.py", line=1, title="survives")
    patch = "@@ -0,0 +1 @@\n+x\n"

    kept, rejected = filter_added_line_comments(
        [comment], [{"filename": 123, "path": "a.py", "patch": patch}]
    )
    assert kept == [comment]
    assert rejected == []

    # String filename still wins; empty filename still falls through.
    kept, _ = filter_added_line_comments(
        [comment], [{"filename": "a.py", "patch": patch}]
    )
    assert kept == [comment]
    kept, _ = filter_added_line_comments(
        [comment], [{"filename": "", "path": "a.py", "patch": patch}]
    )
    assert kept == [comment]
    # No usable string path at all -> still rejected, not a crash.
    kept, rejected = filter_added_line_comments(
        [comment], [{"filename": 123, "path": 456, "patch": patch}]
    )
    assert kept == []
    assert rejected and rejected[0]["reason"] == "file_not_changed"


def test_rules_for_files_non_string_filename_falls_back_to_path():
    """Twin site (#867): rules_for_files uses the same guard, so a
    path-scoped rule still applies when `filename` is a non-string."""
    from engine.rules import Rule, rules_for_files

    rule = Rule(source="r.md", text="be careful", paths=("a.py",))
    files = [{"filename": 123, "path": "a.py"}]
    assert rules_for_files([rule], files) == [rule]


def test_apply_gate_rejects_non_int_max_comments():
    """#936: a non-int max_comments is a ValueError, not a raw TypeError
    from slicing later in the cap."""
    import pytest

    for bad in ("3", 2.5):
        with pytest.raises(ValueError, match="positive integer or None"):
            apply_gate([], min_confidence=0.5, allow_nits=False, max_comments=bad)
    # Valid controls still work.
    assert apply_gate([], min_confidence=0.5, allow_nits=False, max_comments=1) == []
    assert apply_gate([], min_confidence=0.5, allow_nits=False) == []


def test_added_line_filter_rejects_non_int_lines_without_raising():
    """Regression #877: the gate's set-membership test let bool/
    float lines through (`True == 1`, `1.0 == 1`) to sink the
    entire POST at the adapter, and raised TypeError on
    unhashable lines. Only a non-bool int is an added-line
    candidate; everything else is rejected as line_not_added,
    never raised. (Mutation-verified: dropping either conjunct
    fails this test.)"""
    patch = "@@ -1 +1,2 @@\n+one\n+two"
    files = [{"filename": "a.py", "patch": patch}]

    kept, rejected = filter_added_line_comments(
        [
            _c(path="a.py", line=True, title="bool-line"),
            _c(path="a.py", line=1.0, title="float-line"),
            _c(path="a.py", line=[1], title="list-line"),
            _c(path="a.py", line=1, title="good-int"),
        ],
        files,
    )

    assert [c.title for c in kept] == ["good-int"]
    assert [r["title"] for r in rejected] == [
        "bool-line",
        "float-line",
        "list-line",
    ]
    assert all(r["reason"] == "line_not_added" for r in rejected)


def test_dedupe_identical_titles_across_files_both_survive():
    """Regression #154: the identical-title clause must require the
    same path (mirroring filter_expert_agreement.agrees). "Add tests"
    on a.py:10 (0.9) and b.py:20 (0.85) are distinct findings; the old
    cross-file title clause silently dropped the b.py one."""
    from engine.gate import dedupe

    a = _c(path="a.py", line=10, confidence=0.9, title="Add tests")
    b = _c(path="b.py", line=20, confidence=0.85, title="Add tests")
    out = dedupe([a, b])
    assert {c.path for c in out} == {"a.py", "b.py"}
    # Control: identical title in the SAME file at a distant line
    # still collapses to the most confident (#750 intended behavior).
    a2 = _c(path="a.py", line=200, confidence=0.8, title="add tests")
    assert dedupe([a, a2]) == [a]


def test_missing_title_findings_do_not_collapse_or_forge_agreement():
    """Regression #866: title-less findings (title="") on distant
    lines of the same file must neither collapse in dedupe via
    the identical-title clause ("" == "") nor forge expert
    agreement. Genuine identical real titles at distant lines
    still agree (control, intended behavior)."""
    from engine.gate import dedupe, filter_expert_agreement

    # Dedupe: two title-less distant findings both survive.
    a = _c(line=10, title="", confidence=0.9)
    b = _c(line=200, title="", confidence=0.8)
    assert len(dedupe([a, b])) == 2
    # Expert agreement: title-less findings from two experts at
    # distant lines do NOT agree (no quorum forged).
    c = _c(line=10, title="", expert_origin="correctness")
    d = _c(line=200, title="", expert_origin="security")
    assert filter_expert_agreement([c, d], min_experts=2) == []
    # Control: a genuine shared real title at distant lines agrees.
    e = _c(line=10, title="same bug", expert_origin="correctness")
    f = _c(line=200, title="Same Bug", expert_origin="security")
    assert filter_expert_agreement([e, f], min_experts=2) == [e, f]


def test_changed_right_lines_respects_hunk_new_side_count_448():
    """Regression #448: trust only added lines inside the hunk's declared
    new-side range; overrunning lines are not authorized, count 0 means
    none, line 0 is malformed, and omitted count defaults to 1."""
    assert changed_right_lines("@@ -1,1 +10,1 @@\n+one\n+two\n+three\n") == {10}
    assert changed_right_lines("@@ -1,1 +10,0 @@\n+one\n") == set()
    assert changed_right_lines("@@ -1,1 +0,1 @@\n+one\n") == set()
    assert changed_right_lines("@@ -1,1 +1 @@\n+one\n+two\n") == {1}
    # Context and additions consume the new-side count; deletions do not.
    assert changed_right_lines("@@ -1,1 +5,1 @@\n-old\n+new\n+extra\n") == {5}
    assert changed_right_lines("@@ -1,2 +5,2 @@\n-old\n ctx\n+new\n+extra\n") == {6}


def test_category_thresholds_lower_effective_floor_uniformly_338():
    """Regression #338: passes_gate applied the global min_confidence
    floor and the 0.9 style/formatting hardcode BEFORE the per-category
    threshold, so explicit thresholds could only raise the bar — the
    documented example {"style": 0.3, "correctness": 0.5} changed
    nothing for confidences below the defaults. An explicit threshold is
    now the single effective floor for that category; categories without
    one keep the current defaults (0.9 for style/formatting and nit
    severity, else min_confidence)."""
    from engine.gate import passes_gate

    # Lowered style threshold beats the 0.9 style hardcode.
    style = _c(category="style", confidence=0.5)
    assert passes_gate(style, 0.3, True, {"style": 0.3}) is True
    assert passes_gate(style, 0.3, True, None) is False

    # Lowered formatting threshold likewise.
    formatting = _c(category="formatting", confidence=0.45)
    assert passes_gate(formatting, 0.3, True, {"formatting": 0.4}) is True
    assert passes_gate(formatting, 0.3, True, None) is False

    # Lowered correctness threshold beats the global min_confidence floor.
    correctness = _c(category="correctness", confidence=0.6)
    assert passes_gate(correctness, 0.7, True, {"correctness": 0.5}) is True
    assert passes_gate(correctness, 0.7, True, None) is False

    # Other categories still use the global floor; the explicit bar
    # still rejects below it.
    security = _c(category="security", confidence=0.6)
    assert passes_gate(security, 0.7, True, {"correctness": 0.5}) is False
    assert passes_gate(correctness, 0.7, True, {"correctness": 0.65}) is False

    # Nit suppression (allow_nits) stays independent of thresholds.
    nit_style = _c(severity="nit", category="style", confidence=0.5)
    assert passes_gate(nit_style, 0.3, False, {"style": 0.3}) is False
    assert passes_gate(nit_style, 0.3, True, {"style": 0.3}) is True


def test_changed_right_lines_combined_respects_new_side_count_448():
    assert changed_right_lines("@@@ -1,1 -1,1 +10,1 @@@\n++one\n++two\n") == {10}
    assert changed_right_lines("@@@ -1,1 -1,1 +10,0 @@@\n++one\n") == set()
    assert changed_right_lines("@@@ -1,1 -1,1 +0,1 @@@\n++one\n") == set()


def test_changed_right_lines_huge_hunk_start_fails_closed():
    """Regression #1239: a >4300-digit hunk start raised ValueError
    from int() on the added-line gate's critical path. An
    over-long start is an unparseable header: skip the hunk,
    authorize nothing, never raise (plain and combined arms)."""
    assert changed_right_lines("@@ -1,1 +" + "9" * 5000 + " @@\n+x\n") == set()
    assert changed_right_lines("@@@ -1,1 -1,1 +" + "9" * 5000 + " @@@\n++x\n") == set()
    # Control: a normal header still parses.
    assert changed_right_lines("@@ -1,1 +1 @@\n+x\n") == {1}


def test_expert_agreement_does_not_suppress_passing_version_407():
    """Regression #407: an agreed finding must not vanish because the
    highest-confidence agreeing version is the one the gate rejects
    (per-category threshold or nit suppression)."""
    from engine.gate import filter_expert_agreement

    correctness = _c(
        line=12,
        severity="minor",
        category="correctness",
        confidence=0.90,
        title="same bug",
        expert_origin="correctness",
    )
    security = _c(
        line=12,
        severity="minor",
        category="security",
        confidence=0.99,
        title="same bug",
        expert_origin="security",
    )
    agreed = filter_expert_agreement([correctness, security], min_experts=2)
    assert agreed == [correctness, security]
    gated = apply_gate(
        agreed,
        min_confidence=0.7,
        allow_nits=False,
        category_thresholds={"security": 1.0},
    )
    assert gated == [correctness]

    nit_version = _c(
        line=12,
        severity="nit",
        category="security",
        confidence=0.99,
        title="same bug",
        expert_origin="security",
    )
    agreed = filter_expert_agreement([correctness, nit_version], min_experts=2)
    gated = apply_gate(agreed, min_confidence=0.7, allow_nits=False)
    assert gated == [correctness]


def test_dedupe_keeps_a_blocker_near_a_more_confident_minor():
    """#1229: the nearer, more confident finding must not hide the blocker."""
    minor = Comment(
        "db.py", 10, "minor", "maintainability", "Unclear variable name", "b", 0.95
    )
    blocker = Comment(
        "db.py",
        12,
        "blocker",
        "security",
        "SQL injection from request parameter",
        "b",
        0.9,
    )

    assert dedupe([minor, blocker]) == [blocker]
    assert apply_gate([minor, blocker], 0.7, False) == [blocker]


def test_duplicate_file_entries_union_added_lines():
    """Regression #157: duplicate file entries for one path assigned
    (not unioned) into added_by_path, so only the last entry's hunks
    survived and a finding on line 1 (first entry) was rejected
    line_not_added. Added-line sets union across duplicate entries."""
    from engine.gate import filter_added_line_comments

    files = [
        {"path": "a.py", "patch": "@@ -0,0 +1,1 @@\n+one"},
        {"path": "a.py", "patch": "@@ -9,0 +10,1 @@\n+ten"},
    ]
    c1 = _c(path="a.py", line=1, title="first")
    c10 = _c(path="a.py", line=10, title="tenth")
    c5 = _c(path="a.py", line=5, title="never added")
    valid, rejected = filter_added_line_comments([c1, c10, c5], files)
    assert valid == [c1, c10]
    assert rejected == [{"title": "never added", "reason": "line_not_added"}]


def test_dedupe_and_agreement_match_naive_reference_on_random_inputs():
    """Regression #160 (equivalence): bucketed dedupe /
    filter_expert_agreement must match the naive O(n^2) reference
    clause-for-clause on seeded random inputs (line-window ±3 and
    identical-title clauses, same-file title agreement)."""
    import random

    from engine.gate import dedupe, filter_expert_agreement

    def naive_dedupe(comments):
        kept = []
        for c in sorted(comments, key=lambda c: c.sort_key()):
            c_title = c.title.strip().lower()
            clash = any(
                o.path == c.path and abs(o.line - c.line) <= 3 for o in kept
            ) or (
                bool(c_title)
                and any(
                    o.path == c.path and o.title.strip().lower() == c_title
                    for o in kept
                )
            )
            if not clash:
                kept.append(c)
        return kept

    rng = random.Random(160)
    titles = ["", "Add tests", "fix bug", "Same", "x"]
    for trial in range(6):
        cs = [
            _c(
                path=f"f{rng.randint(1, 3)}.py",
                line=rng.randint(1, 40),
                title=rng.choice(titles),
                confidence=rng.choice([0.7, 0.8, 0.9, 0.95]),
                expert_origin=rng.choice(["", "correctness", "security"]),
            )
            for _ in range(60)
        ]
        assert dedupe(cs) == naive_dedupe(cs), f"dedupe mismatch trial {trial}"
        # Expert agreement: bucketed result must equal naive quorum.
        attr = [c for c in cs if c.expert_origin]

        def agrees(a, b):
            if a.path != b.path:
                return False
            if abs(a.line - b.line) <= 3:
                return True
            ta = a.title.strip().lower()
            return bool(ta) and ta == b.title.strip().lower()

        naive = [
            c for c in attr if len({o.expert_origin for o in attr if agrees(c, o)}) >= 2
        ]
        naive += [c for c in cs if not c.expert_origin]
        assert filter_expert_agreement(cs, min_experts=2) == naive


def test_dedupe_large_input_completes_quickly():
    """#160 arm: 5000 distinct findings dedupe fast (the quadratic
    scan took ~1.9s); a generous bound keeps CI non-flaky while
    still failing the old algorithm class on slow runners."""
    import time

    from engine.gate import dedupe

    cs = [
        _c(path=f"f{i % 50}.py", line=10 + i * 7, title=f"t{i}", confidence=0.8)
        for i in range(5000)
    ]
    t0 = time.perf_counter()
    out = dedupe(cs)
    assert time.perf_counter() - t0 < 1.0
    assert len(out) == 5000


def test_nit_gate_applies_per_category_threshold():
    """Regression #156: the nit early-return bypassed
    category_thresholds — nit/correctness/0.95 with threshold
    {correctness: 0.99} passed. The stricter category bar must
    apply to nits too, without lowering the fixed 0.9 nit floor."""
    from engine.gate import passes_gate

    nit = _c(severity="nit", category="correctness", confidence=0.95)
    assert passes_gate(nit, 0.7, True, {"correctness": 0.99}) is False
    # Control: threshold satisfied -> nit passes as before.
    assert passes_gate(nit, 0.7, True, {"correctness": 0.9}) is True
    assert passes_gate(nit, 0.7, True, None) is True
    # #338: an explicit category threshold is the effective floor for that
    # category, so a LOWER threshold now admits a sub-0.9 nit when nits
    # are allowed; without an explicit threshold the 0.9 nit floor holds.
    weak_nit = _c(severity="nit", category="correctness", confidence=0.85)
    assert passes_gate(weak_nit, 0.7, True, {"correctness": 0.5}) is True
    assert passes_gate(weak_nit, 0.7, True, None) is False
    # allow_nits=False still blocks regardless of thresholds.
    assert passes_gate(nit, 0.7, False, {"correctness": 0.9}) is False


# ── #1294: a malformed Comment is dropped, never raised out of the gate ──


def _comment(**fields):
    base = dict(
        path="a.py",
        line=4,
        severity="minor",
        category="bug",
        title="a title",
        body="b",
        confidence=0.9,
    )
    base.update(fields)
    return Comment(**base)


@pytest.mark.parametrize(
    "bad",
    [
        {"confidence": "x"},
        {"confidence": float("nan")},
        {"confidence": True},
        {"line": None},
        {"line": "1"},
        {"title": 123},
        {"path": 5},
        {"category": []},
        {"category": {}},
    ],
)
def test_dedupe_drops_a_comment_with_a_malformed_field(bad):
    good = _comment()
    assert dedupe([_comment(**bad), good]) == [good]


@pytest.mark.parametrize("bad", [[], {}])
def test_passes_gate_rejects_an_unhashable_category(bad):
    junk = _comment(category=bad)
    assert passes_gate(junk, 0.5, True, {"style": 0.5}) is False
    assert apply_gate([junk], 0.5, True, {"style": 0.5}) == []


def test_passes_gate_validates_min_confidence_and_category_thresholds():
    """Regression #1927: unvalidated thresholds crashed raw TypeError/
    AttributeError or failed open on NaN; both now raise the named
    ValueError at the gate boundary while valid inputs are unchanged."""
    good = _comment(confidence=0.99)
    for bad in ("0.7", None, float("nan"), float("inf"), True, [], 10**400):
        with pytest.raises(ValueError, match="min_confidence"):
            passes_gate(good, bad, True)
    for bad in (
        ["bug"],
        {"bug": "high"},
        {"bug": float("nan")},
        {"bug": float("inf")},
        {"bug": None},
        {"bug": True},
    ):
        with pytest.raises(ValueError, match="category_thresholds"):
            passes_gate(good, 0.7, True, bad)
    with pytest.raises(ValueError, match="min_confidence"):
        apply_gate([good], float("nan"), True)
    with pytest.raises(ValueError, match="category_thresholds"):
        apply_gate([good], 0.7, True, {"bug": "high"})
    # Valid inputs retain their existing semantics.
    assert passes_gate(good, 0.7, True) is True
    assert passes_gate(good, 0.7, True, {"bug": 0.5}) is True
    assert passes_gate(good, 0.7, True, {"bug": 0.99}) is True
    assert passes_gate(good, 0.7, True, {"bug": 1.0}) is False


def test_apply_gate_validates_thresholds_even_with_empty_comments():
    """Regression #2259: apply_gate([], ...) silently returned []
    for NaN min_confidence / invalid category_thresholds although the
    same call with one comment raised ValueError."""
    for bad in (float("nan"), float("inf"), "0.7", None, True, 10**400):
        with pytest.raises(ValueError, match="min_confidence"):
            apply_gate([], bad, True)
    for bad in ("invalid", ["bug"], {"bug": "high"}, {"bug": float("nan")}):
        with pytest.raises(ValueError, match="category_thresholds"):
            apply_gate([], 0.7, True, bad)
    assert apply_gate([], 0.7, True, {"bug": 0.5}) == []


def test_apply_gate_validates_thresholds_once_and_does_not_resort(monkeypatch):
    """Regression #2259: apply_gate re-validated every threshold value
    per comment and re-sorted dedupe()'s already-sorted output."""
    import engine.gate as gate_mod

    comments = [_comment(line=i, confidence=0.8, title=f"t{i}") for i in range(20)]
    real_finite = gate_mod.is_finite_number
    finite_calls = []

    def counting_finite(value):
        finite_calls.append(value)
        return real_finite(value)

    monkeypatch.setattr(gate_mod, "is_finite_number", counting_finite)
    sort_calls = []
    real_sort_key = Comment.sort_key

    def counting_sort_key(self):
        sort_calls.append(self)
        return real_sort_key(self)

    monkeypatch.setattr(Comment, "sort_key", counting_sort_key)
    out = apply_gate(comments, 0.5, True, {"style": 0.4, "bug": 0.3}, max_comments=5)
    assert len(out) == 5
    # Each threshold value is validated exactly once up front — not
    # per comment (is_well_formed's per-comment confidence check is a
    # different call and does not carry these sentinel values).
    assert finite_calls.count(0.5) == 1
    assert finite_calls.count(0.4) == 1
    assert finite_calls.count(0.3) == 1
    # dedupe sorts each comment once; the cap must not re-sort.
    assert len(sort_calls) == len(comments)


def test_filter_expert_agreement_drops_malformed_comments():
    assert filter_expert_agreement([_comment(line=None, expert_origin="x")]) == []


def test_filter_expert_agreement_drops_malformed_comments_at_one_expert():
    """min_experts=1 is a pass-through for well-formed comments only."""
    assert (
        filter_expert_agreement([_comment(line=None, expert_origin="x")], min_experts=1)
        == []
    )


@pytest.mark.parametrize(
    "bad", [{"confidence": "x"}, {"line": None}, {"title": 123}, {"category": []}]
)
def test_sort_key_never_raises_on_a_malformed_field(bad):
    key = _comment(**bad).sort_key()
    # #1440: the key grew deterministic tiebreak fields beyond the
    # documented 4-tuple prefix; the point here is purely no-raise.
    assert isinstance(key, tuple) and len(key) >= 4


def test_apply_gate_survives_a_malformed_comment():
    good = _comment()
    assert apply_gate([_comment(confidence="x"), good], 0.5, True) == [good]


# --- a confidence too large for a float (#1294 follow-up) -------------------


def test_added_line_filter_normalizes_equivalent_path_spellings_403():
    """Regression #403: comments naming a changed file with equivalent
    POSIX spellings ('./src/a.py', 'src//a.py', 'src/./a.py') were
    rejected file_not_changed because lookup used the raw string while
    only the absolute/'..' guards used PurePosixPath. Resolved paths are
    normalized onto the changed file's key; unsafe spellings stay
    invalid_path and unchanged files still fail lookup."""
    patch = "@@ -0,0 +10 @@\n+x\n"
    files = [{"filename": "src/a.py", "patch": patch}]
    comments = [
        _c(path="./src/a.py", line=10, title="dot prefix"),
        _c(path="src//a.py", line=10, title="double slash"),
        _c(path="src/./a.py", line=10, title="dot segment"),
    ]
    kept, rejected = filter_added_line_comments(comments, files)
    assert [c.title for c in kept] == ["dot prefix", "double slash", "dot segment"]
    assert [c.path for c in kept] == ["src/a.py"] * 3
    assert rejected == []

    # Unsafe / unchanged spellings stay rejected.
    bad = [
        _c(path="/src/a.py", line=10, title="abs"),
        _c(path="./../a.py", line=10, title="escape"),
        _c(path="./src/b.py", line=10, title="unchanged"),
    ]
    kept, rejected = filter_added_line_comments(bad, files)
    assert kept == []
    assert [(r["title"], r["reason"]) for r in rejected] == [
        ("abs", "invalid_path"),
        ("escape", "invalid_path"),
        ("unchanged", "file_not_changed"),
    ]

    # A changed-file key that itself is spelled redundantly still matches
    # exact and normalized spellings (keys normalized alongside lookup).
    files_odd = [{"filename": "./src/a.py", "patch": patch}]
    kept, rejected = filter_added_line_comments(
        [_c(path="src/a.py", line=10, title="reverse")], files_odd
    )
    assert [c.path for c in kept] == ["./src/a.py"] and rejected == []


def test_a_huge_int_confidence_is_dropped_not_raised():
    """math.isfinite raises OverflowError on 10**400, so the guard converts first."""
    junk = Comment("db.py", 10, "minor", "security", "sql injection", "body", 10**400)
    assert passes_gate(junk, 0.5, False) is False
    assert dedupe([junk]) == []
    assert apply_gate([junk], 0.5, False) == []
    assert junk.sort_key()[1] == 0.0


def test_reviewer_dedupe_drops_a_malformed_comment_before_comparing():
    """The unguarded `c.confidence > existing.confidence` raised TypeError here."""
    from engine.reviewer import _dedupe_comments

    good = Comment("db.py", 10, "major", "security", "sql injection", "b", 0.9)
    bad = Comment("db.py", 10, "major", "security", "sql injection", "b", "0.95")
    huge = Comment("db.py", 12, "major", "security", "x", "b", 10**400)
    assert _dedupe_comments([bad, good, huge]) == [good]


def test_dedupe_collapses_titles_differing_only_in_internal_whitespace():
    """Regression #2111: gate title identity must collapse internal
    whitespace like worker._normalized_title and store.finding_clusters,
    otherwise duplicates on distant lines post twice."""
    from engine.schema import Comment

    a = Comment(
        path="src/a.py",
        line=10,
        severity="minor",
        category="correctness",
        title="Missing null check",
        body="x",
        confidence=0.8,
    )
    b = Comment(
        path="src/a.py",
        line=40,
        severity="minor",
        category="correctness",
        title="Missing  null\tcheck\n",
        body="y",
        confidence=0.8,
    )
    out = apply_gate([a, b], 0.7, False)
    assert len(out) == 1


def test_passes_gate_raised_category_threshold_rejects_432():
    """Regression #432: passes_gate's category_thresholds parameter had no
    direct coverage. A raised per-category bar must reject a finding that
    clears the global floor (independent of #338's lowered-threshold
    semantics)."""
    finding = _c(category="correctness", confidence=0.8)
    assert passes_gate(finding, 0.7, False) is True
    assert (
        passes_gate(finding, 0.7, False, category_thresholds={"correctness": 0.99})
        is False
    )


def test_expert_agreement_matches_titles_differing_in_internal_whitespace():
    """Regression #2111: filter_expert_agreement's by_title and lookup
    must normalize titles the same way as the rest of the pipeline."""
    from engine.schema import Comment
    from engine.gate import filter_expert_agreement

    a = Comment(
        path="src/a.py",
        line=10,
        severity="major",
        category="correctness",
        title="Missing null check",
        body="x",
        confidence=0.8,
        expert_origin="e1",
    )
    b = Comment(
        path="src/a.py",
        line=50,
        severity="major",
        category="correctness",
        title="Missing  null\ncheck",
        body="y",
        confidence=0.8,
        expert_origin="e2",
    )
    out = filter_expert_agreement([a, b], min_experts=2)
    assert len(out) == 2


def test_path_skipped_uses_combined_matcher_774(monkeypatch):
    """Regression #774: path_skipped fanned out one fnmatch per glob per
    file (100 globs x 3000 files = 300k calls per review). It must
    compile one combined matcher per glob set and never call
    fnmatch.fnmatch per file."""
    from engine import gate as gate_mod
    from engine.gate import path_skipped

    calls = []
    real = gate_mod.fnmatch.fnmatch

    def counting(name, pat):
        calls.append(pat)
        return real(name, pat)

    monkeypatch.setattr(gate_mod.fnmatch, "fnmatch", counting)
    globs = tuple(f"gen{i}/**" for i in range(100))
    files = [{"filename": f"src/f{i}.py"} for i in range(300)]
    assert not [f for f in files if path_skipped(f, globs)]
    assert calls == []


def test_path_skipped_combined_matcher_matches_fnmatch_semantics_774():
    """#774: the combined Skip matcher regex must keep fnmatch.fnmatch's
    semantics for every glob form (star, globstar, classes, ?)."""
    import fnmatch as fnmatch_mod

    from engine.gate import path_skipped

    def segment_aligned_zero_variants(glob):
        """Independent oracle for zero-directory ``**/`` expansions."""
        variants = {glob}
        frontier = [glob]
        while frontier:
            current = frontier.pop()
            for pos in range(len(current) - 2):
                if current.startswith("**/", pos) and (
                    pos == 0 or current[pos - 1] == "/"
                ):
                    collapsed = current[:pos] + current[pos + 3 :]
                    if collapsed not in variants:
                        variants.add(collapsed)
                        frontier.append(collapsed)
        return variants

    globs = (
        "*.lock",
        "generated/**",
        "src/**/test_*.py",
        "[ab].txt",
        "docs/*.md",
        "?",
        "a**/b",
    )
    paths = [
        "x.lock",
        "a/b.lock",
        "generated/a.py",
        "generated/sub/a.py",
        "src/test_1.py",
        "src/x/test_a.py",
        "src/x/y/test_b.py",
        "a.txt",
        "c.txt",
        "docs/a.md",
        "docs/sub/a.md",
        "q",
        "README.md",
        "ab",
        "ax/b",
    ]
    for path in paths:
        # #651: `**/` also matches zero directories, but only at a
        # segment boundary (start or after `/`). `a**/b` still requires
        # the `/b` segment and must not match root-level `ab` (#3152).
        # Keep this oracle independent from gate/rules expansion logic so a
        # regression in segment-aligned handling cannot make both sides agree.
        expected = any(
            fnmatch_mod.fnmatch(path, variant)
            for g in globs
            for variant in segment_aligned_zero_variants(g)
        )
        assert path_skipped({"filename": path}, globs) is expected, path


def test_path_skipped_rejects_bare_string_globs():
    """Regression #2334: a bare str/bytes globs must not iterate per character."""
    from engine.gate import path_skipped

    for bad in ("*.txt", "", b"*.py", bytearray(b"*.py")):
        with pytest.raises(TypeError):
            path_skipped({"filename": "readme.md"}, bad)

    assert path_skipped({"filename": "readme.md"}, ("*.txt",)) is False
    assert path_skipped({"filename": "a.py"}, ("*.py",)) is True


def test_path_skipped_globstar_matches_root_level_files():
    """Regression #651: fnmatch requires a `/` for `**/`, so the
    conventional globstar skip pattern matched nested files but not
    root-level ones ("a.py" escaped "**/*.py"). The zero-directory
    variant must match files at the repo root too."""
    from engine.gate import path_skipped

    assert path_skipped({"filename": "a.py"}, ("**/*.py",)) is True
    assert path_skipped({"filename": "docs/a.py"}, ("**/*.py",)) is True
    assert path_skipped({"filename": "a.md"}, ("**/*.py",)) is False
    assert path_skipped({"filename": "root.test.py"}, ("**/*.test.py",)) is True
    assert path_skipped({"filename": "generated/x.py"}, ("**/generated/**",)) is True
    assert path_skipped({"filename": "docs/readme.md"}, ("*.md",)) is True


def test_path_skipped_non_segment_globstar_is_not_collapsed_3152():
    """Regression #3152: zero-directory collapse applies only to whole
    `**/` segments. `a**/b` requires the `/b` segment, so root-level `ab`
    must not be skipped while `ax/b` still matches."""
    from engine.gate import path_skipped

    assert path_skipped({"filename": "ab"}, ("a**/b",)) is False
    assert path_skipped({"filename": "ax/b"}, ("a**/b",)) is True
    assert path_skipped({"filename": "a/b"}, ("a**/b",)) is True
    assert path_skipped({"filename": "ab"}, ("a**/b", "**/c")) is False


def test_path_skipped_globstar_multi_segment_zero_variants_3181():
    """Regression #3181: a skip glob with several whole-segment `**/`
    parts means "zero or more directories" at EACH of them, so it must
    match when ANY subset collapses — not only all (the naive
    g.replace("**/", "")) or none (the original fnmatch). Rules already
    do this via _globstar_zero_variants (#341); skip_paths must too."""
    from engine.gate import path_skipped

    assert path_skipped({"filename": "src/x/foo/bar"}, ("src/**/foo/**/bar",)) is True
    assert path_skipped({"filename": "src/foo/x/bar"}, ("src/**/foo/**/bar",)) is True
    assert path_skipped({"filename": "src/foo/bar"}, ("src/**/foo/**/bar",)) is True
    assert (
        path_skipped({"filename": "src/x/y/foo/z/w/bar"}, ("src/**/foo/**/bar",))
        is True
    )
    assert path_skipped({"filename": "src/other/bar"}, ("src/**/foo/**/bar",)) is False
    assert path_skipped({"filename": "src/foo/other"}, ("src/**/foo/**/bar",)) is False


def test_path_skipped_globstar_non_segment_not_collapsed_3181():
    """#3181 review: only whole-segment `**/` means "zero or more
    directories" (same as _globstar_zero_variants / Rule._matcher).
    A non-segment `**/` like `a**/b` stays literal for fnmatch, so the
    old gate-wide g.replace("**/", "") must no longer collapse it into
    `ab`. Intentional behaviour change, pinned here."""
    from engine.gate import path_skipped

    assert path_skipped({"filename": "ab"}, ("a**/b",)) is False
    # `**` still spans directories under fnmatch's own semantics.
    assert path_skipped({"filename": "a/x/b"}, ("a**/b",)) is True


def test_path_skipped_rejects_non_iterable_dict_and_non_str_elements():
    """Regression #2503: non-iterable, mapping, or non-str globs elements
    must raise a named TypeError rather than raw iteration/fnmatch errors."""
    from engine.gate import path_skipped

    for bad in (123, 0, {"**/*.py": 1}, [None], ["*.py", 123]):
        with pytest.raises(TypeError, match="globs must"):
            path_skipped({"filename": "a.py"}, bad)

    assert path_skipped({"filename": "a.py"}, None) is False
    assert path_skipped({"filename": "a.py"}, []) is False


def test_hunk_headers_reject_unicode_decimal_digits_1524():
    """Regression #1524: Python \\d matches Arabic-Indic digits and int()
    parses them, authorizing lines a git patch never named. Hunk headers
    must accept ASCII digits only."""
    assert changed_right_lines("@@ -١ +٢ @@\n+added") == set()
    assert changed_right_lines("@@@ -١,1 -١,1 +٢,1 @@@\n++added") == set()
    assert changed_right_lines("@@ -1 +2 @@\n+added") == {2}
    assert changed_right_lines("@@@ -1,1 -1,1 +2,1 @@@\n++added") == {2}


def test_expert_agreement_min_experts_one_dedupes_duplicates_1441():
    """Regression #1441: min_experts<=1 returned duplicates, unlike the
    qualify-then-dedupe >=2 branch. The early path must dedupe too."""
    p = _c(
        path="a.py", line=10, title="dup", expert_origin="correctness", confidence=0.8
    )
    q = _c(path="a.py", line=10, title="dup", expert_origin="security", confidence=0.9)
    assert filter_expert_agreement([p, q], min_experts=1) == dedupe([p, q])
    assert len(filter_expert_agreement([p, q], min_experts=1)) == 1


def test_passes_gate_enforces_per_category_threshold_1428():
    """Regression #1428: deleting the per-category threshold block kept
    the suite green. The category bar applies even when the global
    min_confidence floor is cleared, and only to its own category."""
    c = _c(category="correctness", confidence=0.5)
    assert (
        passes_gate(
            c,
            min_confidence=0.1,
            allow_nits=True,
            category_thresholds={"correctness": 0.99},
        )
        is False
    )
    # Exactly at the bar passes (comparison is strict `<`).
    assert (
        passes_gate(
            _c(category="correctness", confidence=0.99),
            min_confidence=0.1,
            allow_nits=True,
            category_thresholds={"correctness": 0.99},
        )
        is True
    )
    # A threshold for another category leaves this comment alone.
    assert (
        passes_gate(
            c,
            min_confidence=0.1,
            allow_nits=True,
            category_thresholds={"style": 0.99},
        )
        is True
    )
    # Empty dict falls back to the global floor only.
    assert (
        passes_gate(c, min_confidence=0.1, allow_nits=True, category_thresholds={})
        is True
    )


def test_dedupe_exact_tie_resolved_deterministically_1440():
    """Regression #1440: sort_key stopped at (severity, confidence, path,
    line), so distinct comments with equal keys let input order decide
    the dedupe survivor. Tiebreaks must make the result order-independent."""
    a = _c(
        path="a.py",
        line=32,
        severity="blocker",
        category="testing",
        title="Bug X",
        body="body-A",
        confidence=1.0,
    )
    b = _c(
        path="a.py",
        line=32,
        severity="blocker",
        category="correctness",
        title="",
        body="body-B",
        confidence=1.0,
    )
    assert a.sort_key() != b.sort_key()
    assert dedupe([a, b]) == dedupe([b, a])
    assert len(dedupe([a, b])) == 1


def test_changed_right_lines_full_diff_headers_not_counted_1416():
    """Regression #1416: feeding a full multi-file diff counted the next
    file's `+++` header as an added line 0 after a +0,0 deletion hunk,
    and let numbering carry across file boundaries. Headers outside a
    hunk must never produce additions."""
    diff = (
        "diff --git a/gone.py b/gone.py\n"
        "deleted file mode 100644\n"
        "--- a/gone.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-x = 1\n"
        "-y = 2\n"
        "diff --git a/new.py b/new.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/new.py\n"
        "@@ -0,0 +1 @@\n"
        "+z = 3\n"
    )
    assert changed_right_lines(diff) == {1}
    # A deletion-only file followed by a header pair with no diff line.
    assert (
        changed_right_lines("@@ -1 +0,0 @@\n-a\n+++ b/other.py\n--- a/other.py\n")
        == set()
    )


def test_strict_global_floor_still_applies_to_style_and_nits_338():
    """A min_confidence above the fixed 0.9 bar must not be loosened by it."""
    from engine.gate import passes_gate

    assert passes_gate(_c(category="style", confidence=0.92), 0.95, True) is False
    assert passes_gate(_c(severity="nit", confidence=0.92), 0.95, True) is False
    assert passes_gate(_c(category="style", confidence=0.96), 0.95, True) is True
