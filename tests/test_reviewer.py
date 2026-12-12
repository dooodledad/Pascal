"""TDD for engine.reviewer: parse robustness, clamping, gate integration."""
import json

import pytest

from engine import reviewer
from engine.config import Settings


def _settings(**kw):
    base = dict(base_url="u", api_key="k", model="m", min_confidence=0.7, allow_nits=False)
    base.update(kw)
    return Settings(**base)


def _pr():
    return {
        "number": 39,
        "title": "t",
        "body": "",
        "files": [{"path": "a.py", "patch": "@@ -9 +10 @@\n+x"}],
    }


def test_parse_findings_handles_prose_and_bad_json():
    assert reviewer.parse_findings("no json here") == []
    assert reviewer.parse_findings('```json\n[{"path": "a.py", "line": 1, "confidence": 0.9}]\n```') == [
        {"path": "a.py", "line": 1, "confidence": 0.9}
    ]


def test_to_comment_clamps_and_defaults():
    c = reviewer.to_comment({"path": "a.py", "line": "-5", "confidence": "9",
                             "severity": "CRITICAL", "title": " T ", "body": " b "})
    assert c is not None
    assert (c.line, c.confidence, c.severity, c.title, c.body) == (0, 1.0, "minor", "T", "b")
    assert reviewer.to_comment({"line": 3, "confidence": 0.9}) is None  # no path


@pytest.mark.parametrize(
    "confidence", [True, False, float("inf"), float("-inf"), float("nan")]
)
def test_to_comment_rejects_boolean_and_non_finite_confidence(confidence):
    assert (
        reviewer.to_comment({"path": "a.py", "line": 10, "confidence": confidence})
        is None
    )


@pytest.mark.parametrize("line", [True, False, 1.9])
def test_to_comment_rejects_boolean_and_fractional_line_numbers(line):
    assert (
        reviewer.to_comment({"path": "a.py", "line": line, "confidence": 0.9}) is None
    )


def test_review_pr_applies_gate_and_sorts(monkeypatch):
    payload = ('[{"path": "a.py", "line": 10, "severity": "blocker",'
               ' "category": "data-loss", "title": "real", "body": "b", "confidence": 0.95},'
               ' {"path": "a.py", "line": 11, "severity": "nit", "title": "noise",'
               ' "body": "b", "confidence": 0.99}]')
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: payload)
    out = reviewer.review_pr(_pr(), _settings())
    assert len(out) == 1
    assert out[0].title == "real"


def test_review_pr_applies_max_comments_and_threads_rules(monkeypatch):
    import json

    payload = ('[{"path": "a.py", "line": 10, "severity": "minor",'
               ' "category": "correctness", "title": "minor", "body": "b", "confidence": 0.99},'
               ' {"path": "a.py", "line": 100, "severity": "blocker",'
               ' "category": "correctness", "title": "blocker", "body": "b", "confidence": 0.8}]')
    seen = {}

    def fake_chat(messages, settings, prompt_version, **kwargs):
        seen["messages"] = messages
        return payload

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    pr["files"] = [{"path": "a.py", "patch": "@@ -9 +10 @@\n+x\n@@ -99 +100 @@\n+y"}]
    pr["rules"] = [{"source": "AGENTS.md", "text": "Always add tests."}]

    out = reviewer.review_pr(pr, _settings(max_comments=1))

    assert [c.title for c in out] == ["blocker"]
    user = json.loads(seen["messages"][1]["content"].split("\n", 1)[1])
    assert user["review_rules"] == [{"source": "AGENTS.md", "text": "Always add tests."}]


def _expert_pr():
    pr = _pr()
    pr["files"] = [{"path": "a.py", "patch": "@@ -9 +10 @@\n+x\n@@ -19 +20 @@\n+y\n@@ -29 +30 @@\n+z"}]
    return pr


def _finding(line, title, confidence=0.9, severity="major"):
    import json as _json

    return _json.dumps([{
        "path": "a.py", "line": line, "severity": severity,
        "category": "correctness", "title": title, "body": "b",
        "confidence": confidence,
    }])


def _findings(*specs):
    import json as _json

    merged = []
    for line, title, confidence in specs:
        merged.extend(_json.loads(_finding(line, title, confidence)))
    return _json.dumps(merged)


def test_review_pr_experts_mode_unions_and_requires_agreement(monkeypatch):
    def fake_chat(messages, settings, prompt_version, **kwargs):
        system = messages[0]["content"]
        if "specializing in CORRECTNESS" in system:
            return _findings((10, "same bug", 0.9), (20, "only correctness", 0.95))
        if "specializing in SECURITY" in system:
            return _finding(10, "same bug", 0.8)
        return _finding(30, "only performance", 0.99)

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    out = reviewer.review_pr(
        _expert_pr(), _settings(pass_mode="experts", min_confidence=0.7)
    )
    # Only the agreed finding survives (performance's lone and
    # correctness-only findings are dropped by the agreement gate),
    # deduped to the most confident expert's version.
    assert [(c.title, c.expert_origin) for c in out] == [("same bug", "correctness")]


def test_review_pr_experts_budget_is_split_once(monkeypatch):
    seen = {}

    class FakeBudget:
        def for_batch(self, n):
            seen["for_batch"] = n
            return "batch-budget"

    budgets = []

    def fake_chat(messages, settings, prompt_version, **kwargs):
        budgets.append(kwargs.get("budget"))
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    out = reviewer.review_pr(
        _expert_pr(), _settings(pass_mode="experts"), budget=FakeBudget()
    )
    assert out == []
    assert seen["for_batch"] == 3  # core trio by default
    assert budgets == ["batch-budget"] * 3


def test_review_pr_experts_one_failure_does_not_sink_review(monkeypatch):
    def fake_chat(messages, settings, prompt_version, **kwargs):
        system = messages[0]["content"]
        if "specializing in PERFORMANCE" in system:
            raise RuntimeError("route down")
        if "specializing in CORRECTNESS" in system:
            return _finding(10, "same bug", 0.9)
        return _finding(10, "same bug", 0.85)

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    out = reviewer.review_pr(_expert_pr(), _settings(pass_mode="experts"))
    assert [c.title for c in out] == ["same bug"]


def test_review_pr_experts_partial_failure_on_clean_diff_completes(monkeypatch):
    def fake_chat(messages, settings, prompt_version, **kwargs):
        if "specializing in SECURITY" in messages[0]["content"]:
            raise RuntimeError("route down")
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    # Remaining passes ran and found nothing: a clean review, not a raise.
    assert reviewer.review_pr(_expert_pr(), _settings(pass_mode="experts")) == []


def test_review_pr_experts_below_quorum_success_propagates_failure(monkeypatch):
    def fake_chat(messages, settings, prompt_version, **kwargs):
        if "specializing in CORRECTNESS" in messages[0]["content"]:
            return _finding(10, "lone finding", 0.9)
        raise RuntimeError("route down")

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    # Only one pass succeeded — below the 2-expert quorum — so the lone
    # finding must not be silently dropped into a false-clean [].
    with __import__("pytest").raises(RuntimeError, match="route down"):
        reviewer.review_pr(_expert_pr(), _settings(pass_mode="experts"))


def test_review_pr_experts_all_failures_propagate(monkeypatch):
    from delivery.store import BudgetExceeded

    def fake_chat(messages, settings, prompt_version, **kwargs):
        raise RuntimeError("all routes down")

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    with __import__("pytest").raises(RuntimeError, match="all routes down"):
        reviewer.review_pr(_expert_pr(), _settings(pass_mode="experts"))

    def budget_chat(messages, settings, prompt_version, **kwargs):
        raise BudgetExceeded("cap")

    monkeypatch.setattr(reviewer, "chat", budget_chat)
    with __import__("pytest").raises(BudgetExceeded):
        reviewer.review_pr(_expert_pr(), _settings(pass_mode="experts"))


def test_review_pr_experts_degenerate_categories_raise_clear_error(monkeypatch):
    import pytest

    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: _finding(10, "x", 0.9))
    for categories in (["correctness"], []):
        monkeypatch.setattr(
            reviewer, "_expert_categories", lambda settings, c=categories: list(c)
        )
        with pytest.raises(RuntimeError, match="at least 2 specialist passes"):
            reviewer.review_pr_experts(_expert_pr(), _settings(pass_mode="experts"))


def test_every_versioned_builder_is_reachable_via_dispatch():
    """Regression #106: a builder added to prompt.py without a dispatch
    arm would silently fall through to the v6 builder."""
    from engine import prompt as prompt_mod
    from engine.config import KNOWN_PROMPT_VERSIONS

    reachable = {
        reviewer._builder_parser(version)[0] for version in KNOWN_PROMPT_VERSIONS
    }
    versioned = {
        getattr(prompt_mod, name)
        for name in dir(prompt_mod)
        if name.startswith("build_messages_") and name != "build_messages_expert"
    }
    assert versioned <= reachable
    assert reviewer._builder_parser("v12")[0] is prompt_mod.build_messages_v12


def test_prompt_version_v11_constant_matches_dispatch(monkeypatch):
    """Regression #52: the constant must equal the dispatch key it names."""
    from engine.prompt import PROMPT_VERSION_V11, SYSTEM_V11

    assert PROMPT_VERSION_V11 == "v11"
    seen = {}

    def fake_chat(messages, settings, prompt_version, **kwargs):
        seen["system"] = messages[0]["content"]
        seen["version"] = prompt_version
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    reviewer.review_pr(_pr(), _settings(prompt_version=PROMPT_VERSION_V11))
    assert seen == {"system": SYSTEM_V11, "version": "v11"}


@pytest.mark.parametrize(
    "version,system_name",
    [
        ("v6", "SYSTEM"),
        ("v7", "SYSTEM_V7"),
        ("v8", "SYSTEM_V8"),
        ("v9", "SYSTEM_V9"),
        ("v10", "SYSTEM_V10"),
        ("v11", "SYSTEM_V11"),
        ("v12", "SYSTEM_V12"),
        ("v14", "SYSTEM_V14"),
        ("v15", "SYSTEM_V15"),
    ],
)
@pytest.mark.parametrize("pass_mode", ["single", "per_file"])
def test_prompt_version_dispatch_matches_pass_mode(
    monkeypatch, version, system_name, pass_mode
):
    """Regression #54: per-file must dispatch like single-pass."""
    from engine import prompt as prompt_mod

    seen = {}

    def fake_chat(messages, settings, prompt_version, **kwargs):
        seen["system"] = messages[0]["content"]
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    reviewer.review_pr(
        _pr(), _settings(prompt_version=version, pass_mode=pass_mode)
    )
    assert seen["system"] == getattr(prompt_mod, system_name)


def test_per_file_v15_envelope_threads_summary(monkeypatch):
    def fake_chat(messages, settings, prompt_version, **kwargs):
        return '{"summary": "Batch summary.", "findings": []}'

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    reviewer.review_pr(pr, _settings(prompt_version="v15", pass_mode="per_file"))
    assert pr["summary"] == "Batch summary."


def test_verify_failure_warns_flags_and_returns_unverified(monkeypatch, caplog):
    """Regression #69: verify failure is logged + flagged, not silent."""
    import logging

    payload = (
        '[{"path": "a.py", "line": 10, "severity": "major",'
        ' "category": "correctness", "title": "Bug", "body": "b",'
        ' "confidence": 0.9}]'
    )
    responses = iter([payload, "not json at all"])
    monkeypatch.setattr(
        reviewer, "chat", lambda *a, **k: next(responses)
    )
    pr = _pr()
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        out = reviewer.review_pr(
            pr, _settings(verify=True), budget=object()
        )
    assert [c.title for c in out] == ["Bug"]  # unverified findings returned
    assert pr["verify_failed"] is True
    assert "verification failed (unparseable verify output)" in caplog.text


def test_checklist_pass_mode_dispatches_checklist_prompt(monkeypatch):
    """Regression #72: pass_mode=checklist must run the checklist prompt."""
    from engine.prompt import PROMPT_VERSION_CHECKLIST, SYSTEM_V10

    seen = {}

    def fake_chat(messages, settings, prompt_version, **kwargs):
        seen["system"] = messages[0]["content"]
        seen["version"] = prompt_version
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    # Default version (v6): checklist mode alone must select the prompt.
    reviewer.review_pr(_pr(), _settings(pass_mode="checklist"))
    assert seen == {"system": SYSTEM_V10, "version": PROMPT_VERSION_CHECKLIST}
    # Mode wins over a conflicting version knob, coherently (v10).
    reviewer.review_pr(
        _pr(), _settings(pass_mode="checklist", prompt_version="v15")
    )
    assert seen == {"system": SYSTEM_V10, "version": PROMPT_VERSION_CHECKLIST}


def test_verification_includes_executed_check_evidence(monkeypatch):
    """#25: operator check command runs in an ephemeral workspace and its
    output reaches the verify prompt as evidence (never auto-approving)."""
    import sys as _sys

    seen = {}
    finding = (
        '[{"path": "a.py", "line": 10, "severity": "major",'
        ' "category": "correctness", "title": "Bug", "body": "b",'
        ' "confidence": 0.9}]'
    )
    responses = iter([
        finding,
        '[{"index": 0, "verdict": "confirmed", "evidence": "saw it"}]',
    ])

    def fake_chat(messages, settings, prompt_version, **kwargs):
        seen["user"] = messages[1]["content"]
        return next(responses)

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    pr["files"] = [{
        "path": "a.py", "patch": "@@ -9 +10 @@\n+x",
        "context": "x = sum(range(10))\n",
    }]
    command = f"{_sys.executable} -c \"print(sum(range(10)))\""
    out = reviewer.review_pr(
        pr,
        _settings(verify=True, verify_exec_cmd=command),
        budget=object(),
    )
    assert [c.title for c in out] == ["Bug"]
    assert "Executed check evidence" in seen["user"]
    assert "45" in seen["user"]


def test_review_pr_passes_optional_budget_to_client(monkeypatch):
    seen = {}
    budget = object()

    def fake_chat(messages, settings, prompt_version, **kwargs):
        seen.update(kwargs)
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    assert reviewer.review_pr(_pr(), _settings(), budget=budget) == []
    assert seen["budget"] is budget


def test_parse_review_v15_object_envelope():
    text = '{"summary": "Adds refund flow.", "findings": [{"path": "a.py", "line": 1, "confidence": 0.9}]}'
    summary, raw, extras = reviewer.parse_review_v15(text, _pr())
    assert summary == "Adds refund flow."
    assert raw == [{"path": "a.py", "line": 1, "confidence": 0.9}]
    assert extras == {}


def test_parse_review_v15_falls_back_to_array_on_bare_array():
    text = '[{"path": "a.py", "line": 1, "confidence": 0.9}]'
    summary, raw, extras = reviewer.parse_review_v15(text, _pr())
    assert summary == ""
    assert raw == [{"path": "a.py", "line": 1, "confidence": 0.9}]
    assert extras == {}


def test_parse_review_v15_walkthrough_extras_validated():
    text = (
        '{"summary": "s", "effort": 3, "merge_risk": "HIGH", "findings": []}'
    )
    _summary, _raw, extras = reviewer.parse_review_v15(text, _pr())
    assert extras == {"effort": 3, "merge_risk": "high"}
    bad = '{"summary": "s", "effort": 9, "merge_risk": "scary", "findings": []}'
    _summary, _raw, extras = reviewer.parse_review_v15(bad, _pr())
    assert extras == {}
    bool_effort = '{"summary": "s", "effort": true, "findings": []}'
    _summary, _raw, extras = reviewer.parse_review_v15(bool_effort, _pr())
    assert extras == {}


def test_review_pr_v15_threads_summary_and_findings(monkeypatch):
    payload = (
        '{"summary": "Adds refund flow.", "findings": [{"path": "a.py", "line": 10, '
        '"severity": "major", "category": "correctness", "title": "Bug", "body": "b", '
        '"confidence": 0.9}]}'
    )
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: payload)
    pr = _pr()
    out = reviewer.review_pr(pr, _settings(prompt_version="v15"))
    assert pr["summary"] == "Adds refund flow."
    assert len(out) == 1 and out[0].title == "Bug"


def test_to_comment_keeps_suggestion_and_drops_injection():
    c = reviewer.to_comment(
        {"path": "a.py", "line": 10, "confidence": 0.9, "suggestion": "return None"}
    )
    assert c is not None and c.suggestion == "return None"
    fenced = reviewer.to_comment(
        {"path": "a.py", "line": 10, "confidence": 0.9, "suggestion": "```\nrm -rf /"}
    )
    assert fenced is not None and fenced.suggestion == ""
    huge = reviewer.to_comment(
        {"path": "a.py", "line": 10, "confidence": 0.9, "suggestion": "x" * 501}
    )
    assert huge is not None and huge.suggestion == ""


def test_to_comment_strips_whitespace_from_path():
    """Regression #580: path was the one string field not stripped —
    a whitespace-padded path could never match the gate's filename
    keys and the finding was silently dropped as file_not_changed;
    a whitespace-only path passed the emptiness check."""
    from engine.reviewer import to_comment

    base = {
        "line": 1, "severity": "major", "category": "correctness",
        "title": "t", "body": "b", "confidence": 0.9,
    }
    comment = to_comment({**base, "path": " a.py "})
    assert comment is not None and comment.path == "a.py"
    assert to_comment({**base, "path": "   "}) is None


def test_parse_review_v16_intent_proof_validated():
    """Regression #659: structured intent/proof extras validated
    like effort/merge_risk — strings kept (stripped), non-strings
    and bools dropped, legacy summary still returned."""
    text = (
        '{"summary": "Legacy.", "intent": " Fix the retry. ", '
        '"proof": "- e2e test `tests/x.py`", "findings": []}'
    )
    summary, raw, extras = reviewer.parse_review_v15(text, _pr())
    assert summary == "Legacy."
    assert extras == {
        "intent": "Fix the retry.",
        "proof": "- e2e test `tests/x.py`",
    }
    bad = (
        '{"summary": "s", "intent": 42, "proof": true, '
        '"intent_text": "x", "findings": []}'
    )
    _s, _r, extras = reviewer.parse_review_v15(bad, _pr())
    assert extras == {}
    blank = '{"summary": "s", "intent": "   ", "proof": "", "findings": []}'
    _s, _r, extras = reviewer.parse_review_v15(blank, _pr())
    assert extras == {}


def _two_findings(monkeypatch, verdicts_json):
    """Two findings through review_pr with a scripted verify pass."""
    # Distinct lines: same path+line findings dedupe before verify.
    payload = json.dumps([
        {"path": "a.py", "line": 10, "severity": "major",
         "category": "correctness", "title": "KeepMe", "body": "b",
         "confidence": 0.9},
        {"path": "a.py", "line": 20, "severity": "major",
         "category": "correctness", "title": "RefutedOne", "body": "b",
         "confidence": 0.8},
    ])
    responses = iter([payload, verdicts_json])
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: next(responses))
    pr = _pr()
    # Lines 10 and 20 (both added, >3 apart so neither the
    # added-line filter nor gate dedupe drops one).
    pr["files"] = [{"path": "a.py", "patch": "@@ -9,12 +10,12 @@\n+x\n+y\n+z\n+a\n+b\n+c\n+d\n+e\n+f\n+g\n+h\n+i"}]
    out = reviewer.review_pr(pr, _settings(verify=True), budget=object())
    return pr, [c.title for c in out]


def test_verify_malformed_item_does_not_discard_refutation(monkeypatch, caplog):
    """Regression #656: one malformed verdict (capitalized
    "Confirmed") must not fail the whole pass. The explicit
    refutation for finding 1 is honored; the malformed item's
    finding fails open (kept, flagged)."""
    import logging
    verdicts = json.dumps([
        {"index": 0, "verdict": "Confirmed", "evidence": "yes"},
        {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
    ])
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]  # refuted dropped despite sibling defect
    # "Confirmed" case-folds to a usable verdict, so nothing is
    # malformed and no fail-open flag is set.
    assert not pr.get("verify_failed")


def test_verify_tolerant_parsing_keeps_valid_verdicts(monkeypatch):
    """Regression #656: digit-string indices coerce and verdict
    case-folds; a fully usable (if sloppy) verdict set applies
    cleanly with no fail-open flag."""
    verdicts = json.dumps([
        {"index": "0", "verdict": "CONFIRMED", "evidence": "yes"},
        {"index": 1, "verdict": "Refuted", "evidence": "guard exists"},
    ])
    pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]
    assert not pr.get("verify_failed")


def test_verify_missing_verdict_fails_open_only_that_finding(monkeypatch, caplog):
    """Regression #656: an index with no verdict is kept unverified
    (fail-open per item) while a sibling refutation still applies."""
    import logging
    verdicts = json.dumps([
        {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
    ])
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]
    assert pr.get("verify_failed") is True
    assert "no usable verdict" in caplog.text


def test_verify_truly_malformed_item_skipped_not_fatal(monkeypatch, caplog):
    """Regression #656: a genuinely unusable verdict (evidence not
    a string) is skipped per-item: its finding fails open flagged,
    while the sibling refutation still applies."""
    import logging
    verdicts = json.dumps([
        {"index": 0, "verdict": "confirmed", "evidence": 42},
        {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
    ])
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]
    assert pr.get("verify_failed") is True
    assert "malformed" in caplog.text


def test_verify_weird_digit_string_indices_skipped(monkeypatch, caplog):
    """Reviewer finding on #656: indices like "--1" or "²" must be
    counted malformed and skipped, never reach int() and crash
    the verify pass."""
    import logging
    verdicts = json.dumps([
        {"index": "--0", "verdict": "confirmed", "evidence": "yes"},
        {"index": "²", "verdict": "confirmed", "evidence": "yes"},
        {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
    ])
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]  # uncovered -> kept; refuted dropped
    assert pr.get("verify_failed") is True
    assert "malformed" in caplog.text


def _deep_json_crashes(monkeypatch):
    """Make parsing of the deep-nesting payload crash deterministically.

    json.loads recursion limits vary by interpreter (CI's 3.12 parses
    2000-deep nesting without RecursionError), so inject the crash at
    the parser boundary: any text starting with the deep payload
    raises RecursionError, everything else parses for real."""
    real_parse = reviewer.parse_findings_v8
    deep = "[" * 2000 + "]" * 2000

    def crashing_parse(text, pr):
        if text == deep:
            raise RecursionError("maximum recursion depth exceeded")
        return real_parse(text, pr)

    monkeypatch.setattr(reviewer, "parse_findings_v8", crashing_parse)
    return deep


def test_review_pr_experts_parse_crash_counts_as_failed_pass(monkeypatch):
    """Regression #654: a parse-time crash (deeply nested JSON →
    RecursionError) from one expert must count as that pass failing
    under the quorum rule — not propagate and kill the review
    before the remaining specialists run."""
    deep = _deep_json_crashes(monkeypatch)

    def fake_chat(messages, settings, prompt_version, **kwargs):
        system = messages[0]["content"]
        if "specializing in CORRECTNESS" in system:
            return deep
        if "specializing in SECURITY" in system:
            return _finding(10, "same bug", 0.9)
        return _finding(10, "same bug", 0.85)

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    out = reviewer.review_pr(_expert_pr(), _settings(pass_mode="experts"))
    assert [c.title for c in out] == ["same bug"]
    assert [(c.title, c.expert_origin) for c in out] == [("same bug", "security")]


def test_review_pr_experts_parse_crashes_below_quorum_propagate(monkeypatch):
    """Regression #654: 1 success + 1 route-down + 1 parse crash is
    below the 2-quorum, so the first failure propagates instead of
    a false-clean empty review. The parse crash is decisive: if it
    were swallowed as a successful empty pass, quorum would be met
    and this would return [] instead of raising."""
    deep = _deep_json_crashes(monkeypatch)

    def fake_chat(messages, settings, prompt_version, **kwargs):
        system = messages[0]["content"]
        if "specializing in CORRECTNESS" in system:
            return _finding(10, "lone finding", 0.9)
        if "specializing in SECURITY" in system:
            raise RuntimeError("route down")
        return deep

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    with __import__("pytest").raises(RuntimeError, match="route down"):
        reviewer.review_pr(_expert_pr(), _settings(pass_mode="experts"))
