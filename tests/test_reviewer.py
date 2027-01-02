"""TDD for engine.reviewer: parse robustness, clamping, gate integration."""

import dataclasses
import json

import pytest

from engine import reviewer
from engine.config import Settings
from engine.schema import Comment


def _settings(**kw):
    base = dict(
        base_url="u", api_key="k", model="m", min_confidence=0.7, allow_nits=False
    )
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
    assert reviewer.parse_findings(
        '```json\n[{"path": "a.py", "line": 1, "confidence": 0.9}]\n```'
    ) == [{"path": "a.py", "line": 1, "confidence": 0.9}]


def test_to_comment_clamps_and_defaults():
    c = reviewer.to_comment(
        {
            "path": "a.py",
            "line": "-5",
            "confidence": "0.9",
            "severity": "CRITICAL",
            "title": " T ",
            "body": " b ",
        }
    )
    assert c is not None
    assert (c.line, c.confidence, c.severity, c.title, c.body) == (
        0,
        0.9,
        "minor",
        "T",
        "b",
    )
    assert reviewer.to_comment({"line": 3, "confidence": 0.9}) is None  # no path


@pytest.mark.parametrize("raw", [[], {}, ""])
def test_to_comment_rejects_falsy_malformed_line_and_confidence_639(raw):
    """Regression #639: `raw or 0` / `raw or 0.0` coerced falsy malformed
    shapes ([], {}, "") into line 0 / confidence 0.0, unlike their
    non-empty siblings which are dropped."""
    assert reviewer.to_comment({"path": "a.py", "line": raw, "confidence": 0.9}) is None
    assert reviewer.to_comment({"path": "a.py", "line": 5, "confidence": raw}) is None
    # Absent fields still take the documented defaults.
    c = reviewer.to_comment({"path": "a.py", "title": "t", "body": "b"})
    assert c is not None
    assert (c.line, c.confidence) == (0, 0.0)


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


@pytest.mark.parametrize(
    "line, expected",
    [("2.0", 2), ("1e1", 10), (" 2.0 ", 2), ("2", 2), ("-5", 0)],
)
def test_to_comment_accepts_integral_float_string_lines(line, expected):
    """Regression #1604: integral float-string line numbers ("2.0",
    "1e1") were rejected by int(), dropping a sole real finding to a
    false-clean, while the verify parser accepted them (#998)."""
    c = reviewer.to_comment(
        {"path": "a.py", "line": line, "confidence": 0.9, "title": "t", "body": "b"}
    )
    assert c is not None and c.line == expected


@pytest.mark.parametrize("line", ["2.5", "١", "abc", " ", "inf", "nan"])
def test_to_comment_rejects_nonintegral_or_nonascii_line_strings(line):
    """#1604 boundary: non-integral, Unicode-digit, and junk line
    strings still return None."""
    assert (
        reviewer.to_comment({"path": "a.py", "line": line, "confidence": 0.9}) is None
    )


@pytest.mark.parametrize("confidence", ["1_0", "١", " 0.9 ", "+0.9", "0.9_0", "٠.٥"])
def test_to_comment_rejects_non_strict_confidence_string_spellings(confidence):
    """Regression #1269: confidence strings with underscores, a leading
    plus, whitespace padding or non-ASCII digits are malformed (None)
    instead of being coerced by float() to manufactured certainty."""
    assert (
        reviewer.to_comment(
            {
                "path": "a.py",
                "line": 10,
                "confidence": confidence,
                "title": "t",
                "body": "b",
            }
        )
        is None
    )


@pytest.mark.parametrize(
    "confidence, expected", [("0.9", 0.9), ("9e-1", 0.9), (1, 1.0)]
)
def test_to_comment_accepts_strict_numeric_confidence_spellings(confidence, expected):
    c = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 10,
            "confidence": confidence,
            "title": "t",
            "body": "b",
        }
    )
    assert c is not None and c.confidence == expected


def test_review_pr_applies_gate_and_sorts(monkeypatch):
    payload = (
        '[{"path": "a.py", "line": 10, "severity": "blocker",'
        ' "category": "data-loss", "title": "real", "body": "b", "confidence": 0.95},'
        ' {"path": "a.py", "line": 11, "severity": "nit", "title": "noise",'
        ' "body": "b", "confidence": 0.99}]'
    )
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: payload)
    out = reviewer.review_pr(_pr(), _settings())
    assert len(out) == 1
    assert out[0].title == "real"


def test_review_pr_applies_max_comments_and_threads_rules(monkeypatch):
    import json

    payload = (
        '[{"path": "a.py", "line": 10, "severity": "minor",'
        ' "category": "correctness", "title": "minor", "body": "b", "confidence": 0.99},'
        ' {"path": "a.py", "line": 100, "severity": "blocker",'
        ' "category": "correctness", "title": "blocker", "body": "b", "confidence": 0.8}]'
    )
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
    assert user["review_rules"] == [
        {"source": "AGENTS.md", "text": "Always add tests."}
    ]


def _expert_pr():
    pr = _pr()
    pr["files"] = [
        {
            "path": "a.py",
            "patch": "@@ -9 +10 @@\n+x\n@@ -19 +20 @@\n+y\n@@ -29 +30 @@\n+z",
        }
    ]
    return pr


def _finding(line, title, confidence=0.9, severity="major"):
    import json as _json

    return _json.dumps(
        [
            {
                "path": "a.py",
                "line": line,
                "severity": severity,
                "category": "correctness",
                "title": title,
                "body": "b",
                "confidence": confidence,
            }
        ]
    )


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


def test_review_pr_experts_builds_shared_payload_once_525(monkeypatch):
    """Regression #525: review_pr_experts rebuilt and json.dumped the
    byte-identical user payload once per specialist pass."""
    from engine import prompt as prompt_mod

    calls = {"dumps": 0}
    orig_dumps = prompt_mod._prompt_json_dumps

    def counting_dumps(*args, **kwargs):
        calls["dumps"] += 1
        return orig_dumps(*args, **kwargs)

    monkeypatch.setattr(prompt_mod, "_prompt_json_dumps", counting_dumps)
    seen = []

    def fake_chat(messages, settings, prompt_version, **kwargs):
        seen.append(messages)
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    reviewer.review_pr_experts(_expert_pr(), _settings(pass_mode="experts"))
    assert len(seen) == 3
    assert calls["dumps"] == 1
    assert len({messages[1]["content"] for messages in seen}) == 1


@pytest.mark.parametrize("update_diff", [None, [{"path": "a.py", "patch": "+y"}]])
def test_build_expert_messages_matches_build_messages_expert_bytes_525(update_diff):
    """#525 regression: the shared-payload shortcut must stay byte-identical
    to the per-category builder for every specialist, with and without the
    follow-up update_diff (prompt bytes are part of the cache key)."""
    from engine import prompt as prompt_mod

    pr = _expert_pr()
    categories = ["correctness", "security", "performance"]
    shared = prompt_mod.build_expert_messages(
        pr["title"], pr["body"], pr["files"], categories, update_diff=update_diff
    )
    assert list(shared) == categories
    for category in categories:
        assert shared[category] == prompt_mod.build_messages_expert(
            pr["title"], pr["body"], pr["files"], category, update_diff=update_diff
        )
    # Follow-up rounds must scope every system prompt, not just omit the diff.
    scoped = shared["correctness"][0]["content"]
    assert ("update_diff" in scoped) is bool(update_diff)


def test_review_pr_experts_verify_budget_split_includes_verify_share(monkeypatch):
    """Regression #1917: review_pr_experts handed the root budget to the
    verify pass while each specialist got a 1/N share, so the per-RPC
    caps summed to 2x the review budget. With verify on, the budget must
    split into N+1 equal shares: one per specialist plus one for verify."""
    from decimal import Decimal

    class FakeBudget:
        def __init__(self, cap, label="root"):
            self.cap = Decimal(str(cap))
            self.label = label

        def for_batch(self, n):
            return FakeBudget(self.cap / n, f"{self.label}/1:{n}")

    seen = []

    def fake_chat(messages, settings, prompt_version, **kwargs):
        b = kwargs.get("budget")
        seen.append((prompt_version, float(b.cap) if b else None))
        if prompt_version.startswith("verify"):
            return "[]"
        return (
            '[{"path": "a.py", "line": 10, "severity": "major", '
            '"category": "correctness", "title": "Bug", "body": "b", '
            '"confidence": 0.95}]'
        )

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    settings = _settings(pass_mode="experts", verify=True, prompt_version="v16")
    out = reviewer.review_pr_experts(
        _expert_pr(), settings, budget=FakeBudget(Decimal("3"))
    )
    assert isinstance(out, list)
    # 3 specialists + 1 verify pass, each with a 1/4 share of 3 = 0.75;
    # the per-RPC caps sum to the review budget (3), never 2x (6).
    assert len(seen) == 4
    assert all(abs(cap - 0.75) < 1e-9 for _, cap in seen), seen
    assert abs(sum(cap for _, cap in seen) - 3.0) < 1e-9


def test_review_pr_experts_without_verify_still_splits_by_categories(monkeypatch):
    """Control for #1917: with verify off, experts mode keeps dividing
    the budget by the specialist count alone."""
    seen = []

    class FakeBudget:
        def for_batch(self, n):
            seen.append(n)
            return "batch-budget"

    budgets = []

    def fake_chat(messages, settings, prompt_version, **kwargs):
        budgets.append(kwargs.get("budget"))
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    reviewer.review_pr_experts(
        _expert_pr(), _settings(pass_mode="experts", verify=False), budget=FakeBudget()
    )
    assert seen == [3]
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


def test_review_pr_experts_garbage_output_is_a_failed_pass_406(monkeypatch):
    """Regression #406: an expert pass returning unparseable prose was
    counted as a successful pass, letting a below-quorum review return a
    false-clean []. Garbage must count as that pass failing, so quorum
    logic propagates the failure (reproduction: 2 categories, one valid
    finding + one 'not json at all')."""
    import pytest

    def fake_chat(messages, settings, prompt_version, **kwargs):
        system = messages[0]["content"]
        if "specializing in CORRECTNESS" in system:
            return _finding(10, "lone finding", 0.9)
        return "not json at all"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    settings = _settings(
        pass_mode="experts", expert_categories=("correctness", "security")
    )
    with pytest.raises(ValueError, match="unparseable"):
        reviewer.review_pr_experts(_expert_pr(), settings)


def test_review_pr_experts_garbage_above_quorum_does_not_sink_review_406(monkeypatch):
    """#406 control: when two other experts meet the agreement quorum, a
    third expert's garbage output is just its pass failing and the
    agreed finding still posts."""

    def fake_chat(messages, settings, prompt_version, **kwargs):
        system = messages[0]["content"]
        if "specializing in CORRECTNESS" in system:
            return _finding(10, "same bug", 0.9)
        if "specializing in SECURITY" in system:
            return _finding(10, "same bug", 0.85)
        return "not json at all"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    out = reviewer.review_pr_experts(
        _expert_pr(),
        _settings(
            pass_mode="experts",
            expert_categories=("correctness", "security", "performance"),
        ),
    )
    assert [(c.title, c.expert_origin) for c in out] == [("same bug", "correctness")]


def test_review_pr_experts_parseable_empty_and_envelope_count_as_success_406(
    monkeypatch,
):
    """#406 boundary: parseable '[]' and a valid v15 envelope with an
    empty findings list are clean passes (quorum met), unlike garbage."""

    def fake_chat(messages, settings, prompt_version, **kwargs):
        system = messages[0]["content"]
        if "specializing in CORRECTNESS" in system:
            return "[]"
        return '{"summary": "clean", "findings": []}'

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    settings = _settings(
        pass_mode="experts", expert_categories=("correctness", "security")
    )
    assert reviewer.review_pr_experts(_expert_pr(), settings) == []


def test_review_pr_experts_scalar_bracket_prose_is_a_failed_pass_406(monkeypatch):
    """Regression #406 review: bracketed scalars in prose ("upstream
    timeout [500]", "lines [10, 20]") parsed as a JSON list and counted
    as a clean findings pass — the exact false-clean this PR fixes.
    Only finding-shaped lists (dict items) and envelopes carrying a
    findings list may count as a parsed pass."""

    def fake_chat(messages, settings, prompt_version, **kwargs):
        system = messages[0]["content"]
        if "specializing in CORRECTNESS" in system:
            return "upstream timeout [500]"
        return '{"summary": "clean"}'

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    settings = _settings(
        pass_mode="experts", expert_categories=("correctness", "security")
    )
    assert reviewer._has_parseable_expert_output("issues at lines [10, 20]") is False
    assert reviewer._has_parseable_expert_output('{"summary": "clean"}') is False
    assert reviewer._has_parseable_expert_output("[]") is True
    with __import__("pytest").raises(ValueError, match="unparseable"):
        reviewer.review_pr_experts(_expert_pr(), settings)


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


def test_verify_re_raises_spend_breach_668(monkeypatch):
    """Regression #668: _apply_verification caught every Exception from
    the verify chat, including the terminal SpendBreachError committed
    by settlement, and treated it as an ordinary verify failure — the
    breach never reached the worker's blocked mapping."""
    from engine.budget import SpendBreachError

    calls = {"n": 0}

    def fake_chat(messages, settings, prompt_version, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _finding(10, "bug", 0.9)
        raise SpendBreachError("settlement committed a breach")

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    with pytest.raises(SpendBreachError):
        reviewer.review_pr(pr, _settings(verify=True), budget=object())
    assert calls["n"] == 2
    assert not pr.get("verify_failed")


@pytest.mark.parametrize("fail_on", [1, 3])
def test_experts_re_raises_spend_breach_668(monkeypatch, fail_on):
    """Regression #668: review_pr_experts only re-raised
    SpendAttemptUnsettled around specialist passes; SpendBreachError
    was swallowed as a failed pass (leaking findings when the last pass
    breached, or returning unverified results below quorum)."""
    from engine.budget import SpendBreachError

    calls = {"n": 0}

    def fake_chat(messages, settings, prompt_version, **kwargs):
        calls["n"] += 1
        if calls["n"] == fail_on:
            raise SpendBreachError("settlement committed a breach")
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    with pytest.raises(SpendBreachError):
        reviewer.review_pr_experts(
            _expert_pr(), _settings(pass_mode="experts", verify=False)
        )
    # Passes run at the same time (#1309): those already sent finish.
    assert fail_on <= calls["n"] <= 3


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
    # #1455: PROMPT_VERSION_V11/V16 were test-only constants; dispatch uses
    # the literals, so those two removed constants must not reappear (other
    # versioned constants are fine — only the dead test-only names matter).
    assert not [
        name
        for name in ("PROMPT_VERSION_V11", "PROMPT_VERSION_V16")
        if hasattr(prompt_mod, name)
    ]
    assert reviewer._builder_parser("v12")[0] is prompt_mod.build_messages_v12


def test_prompt_version_v11_constant_matches_dispatch(monkeypatch):
    """Regression #52: the v11 dispatch key selects the v11 system prompt."""
    from engine.prompt import SYSTEM_V11

    seen = {}

    def fake_chat(messages, settings, prompt_version, **kwargs):
        seen["system"] = messages[0]["content"]
        seen["version"] = prompt_version
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    reviewer.review_pr(_pr(), _settings(prompt_version="v11"))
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
    reviewer.review_pr(_pr(), _settings(prompt_version=version, pass_mode=pass_mode))
    assert seen["system"] == getattr(prompt_mod, system_name)


def test_per_file_v15_envelope_threads_summary(monkeypatch):
    def fake_chat(messages, settings, prompt_version, **kwargs):
        return '{"summary": "Batch summary.", "findings": []}'

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    reviewer.review_pr(pr, _settings(prompt_version="v15", pass_mode="per_file"))
    assert pr["summary"] == "Batch summary."


@pytest.mark.parametrize("version", ["v15", "v16"])
def test_per_file_forwards_update_diff_scoped_to_batch_830(monkeypatch, version):
    """Regression #830: per_file mode dropped update_diff entirely, so the
    follow-up scope and intent instruction never reached v15/v16 batches.
    Each batch must receive only the update_diff entries for its own files."""
    seen = []

    def fake_chat(messages, settings, prompt_version, **kwargs):
        payload = json.loads(messages[1]["content"].split("\n", 1)[1])
        seen.append((payload.get("update_diff"), messages[0]["content"]))
        return '{"summary": "s", "findings": []}'

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = {
        "number": 39,
        "title": "t",
        "body": "",
        "files": [
            {"path": "a.py", "patch": "@@ -1 +1 @@\n+a"},
            {"path": "b.py", "patch": "@@ -1 +1 @@\n+b"},
            {"path": "c.py", "patch": "@@ -1 +1 @@\n+c"},
        ],
        "update_diff": [
            {"filename": "a.py", "patch": "@@ -1 +1 @@\n+a"},
            {"filename": "c.py", "patch": "@@ -1 +1 @@\n+c"},
        ],
    }
    reviewer.review_pr(pr, _settings(prompt_version=version, pass_mode="per_file"))
    assert len(seen) == 2
    assert [f["path"] for f in seen[0][0]] == ["a.py"]
    assert [f["path"] for f in seen[1][0]] == ["c.py"]
    assert "follow-up" in seen[0][1].lower()
    assert "follow-up" in seen[1][1].lower()

    # A batch with no changed files carries no update_diff (and no
    # follow-up instruction); the matching batch still gets its own.
    seen.clear()
    pr["update_diff"] = [{"filename": "c.py", "patch": "@@ -1 +1 @@\n+c"}]
    reviewer.review_pr(pr, _settings(prompt_version=version, pass_mode="per_file"))
    assert len(seen) == 2
    assert seen[0][0] is None
    assert "follow-up" not in seen[0][1].lower()
    assert [f["path"] for f in seen[1][0]] == ["c.py"]


def test_verify_failure_warns_flags_and_returns_unverified(monkeypatch, caplog):
    """Regression #69: verify failure is logged + flagged, not silent."""
    import logging

    payload = (
        '[{"path": "a.py", "line": 10, "severity": "major",'
        ' "category": "correctness", "title": "Bug", "body": "b",'
        ' "confidence": 0.9}]'
    )
    responses = iter([payload, "not json at all"])
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: next(responses))
    pr = _pr()
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        out = reviewer.review_pr(pr, _settings(verify=True), budget=object())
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
    reviewer.review_pr(_pr(), _settings(pass_mode="checklist", prompt_version="v15"))
    assert seen == {"system": SYSTEM_V10, "version": PROMPT_VERSION_CHECKLIST}


def test_checklist_and_experts_receive_update_diff_in_prompt(monkeypatch):
    """#1611: follow-up scope reaches the model in checklist and experts
    pass modes instead of being dropped at the builder boundary."""
    import json as _json

    seen = []

    def fake_chat(messages, settings, prompt_version, **kwargs):
        payload = _json.loads(messages[1]["content"].split("\n", 1)[1])
        seen.append(payload.get("update_diff"))
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _expert_pr()
    pr["update_diff"] = [{"filename": "a.py", "patch": "@@ -9 +10 @@\n+only-in-update"}]
    reviewer.review_pr(pr, _settings(pass_mode="checklist"))
    assert seen[0] and seen[0][0]["patch"] == "@@ -9 +10 @@\n+only-in-update"
    seen.clear()
    reviewer.review_pr(pr, _settings(pass_mode="experts"))
    assert len(seen) == 3
    assert all(ud and ud[0]["patch"] == "@@ -9 +10 @@\n+only-in-update" for ud in seen)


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
    responses = iter(
        [
            finding,
            '[{"index": 0, "verdict": "confirmed", "evidence": "saw it"}]',
        ]
    )

    def fake_chat(messages, settings, prompt_version, **kwargs):
        seen["user"] = messages[1]["content"]
        return next(responses)

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    pr["files"] = [
        {
            "path": "a.py",
            "patch": "@@ -9 +10 @@\n+x",
            "context": "x = sum(range(10))\n",
        }
    ]
    command = f'{_sys.executable} -c "print(sum(range(10)))"'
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


@pytest.mark.parametrize(
    "payload",
    [
        "I cannot review this at all {{{ not json",
        '{"findings": "oops"}',
        '{"summary": "no findings key"}',
        "not json at all",
        "[not valid json]",
    ],
)
@pytest.mark.parametrize("prompt_version", ["v8", "v15"])
def test_review_pr_raises_on_unparseable_output_844(
    monkeypatch, payload, prompt_version
):
    """Regression #844: garbage / wrong-shape model output parsed as a
    clean [] in single mode and the worker posted APPROVE. It must raise
    UnparseableReviewError so the worker blocks instead of approving."""
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: payload)
    with pytest.raises(reviewer.UnparseableReviewError):
        reviewer.review_pr(_pr(), _settings(prompt_version=prompt_version))


@pytest.mark.parametrize(
    "payload",
    ["[]", '{"summary": "looks good", "findings": []}'],
)
def test_review_pr_accepts_parseable_empty_output_844(monkeypatch, payload):
    """#844 control: genuinely empty parseable output stays clean."""
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: payload)
    assert reviewer.review_pr(_pr(), _settings(prompt_version="v15")) == []


def test_per_file_raises_on_unparseable_batch_844(monkeypatch):
    """#844 covers per-file batches too: a garbage batch must not be
    silently unioned into an empty clean review."""
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: "garbage output")
    with pytest.raises(reviewer.UnparseableReviewError):
        reviewer.review_pr(_pr(), _settings(prompt_version="v15", pass_mode="per_file"))


def test_parse_review_v15_object_envelope():
    text = '{"summary": "Adds refund flow.", "findings": [{"path": "a.py", "line": 1, "confidence": 0.9}]}'
    summary, raw, extras = reviewer.parse_review_v15(text, _pr())
    assert summary == "Adds refund flow."
    assert raw == [{"path": "a.py", "line": 1, "confidence": 0.9}]
    assert extras == {}


def test_parse_review_v15_update_summary_validated():
    """Regression #1781: the follow-up prose summary is carried as a
    validated string extra, and non-string/blank values are dropped."""
    text = '{"summary": "s", "update_summary": " Guarded retries. ", "findings": []}'
    _summary, _raw, extras = reviewer.parse_review_v15(text, _pr())
    assert extras == {"update_summary": "Guarded retries."}
    bad = '{"summary": "s", "update_summary": 42, "findings": []}'
    _s, _r, extras = reviewer.parse_review_v15(bad, _pr())
    assert extras == {}
    blank = '{"summary": "s", "update_summary": "   ", "findings": []}'
    _s, _r, extras = reviewer.parse_review_v15(blank, _pr())
    assert extras == {}


def test_parse_review_v15_falls_back_to_array_on_bare_array():
    text = '[{"path": "a.py", "line": 1, "confidence": 0.9}]'
    summary, raw, extras = reviewer.parse_review_v15(text, _pr())
    assert summary == ""
    assert raw == [{"path": "a.py", "line": 1, "confidence": 0.9}]
    assert extras == {}


def test_parse_review_v15_walkthrough_extras_validated():
    text = '{"summary": "s", "effort": 3, "merge_risk": "HIGH", "findings": []}'
    _summary, _raw, extras = reviewer.parse_review_v15(text, _pr())
    assert extras == {"effort": 3, "merge_risk": "high"}
    bad = '{"summary": "s", "effort": 9, "merge_risk": "scary", "findings": []}'
    _summary, _raw, extras = reviewer.parse_review_v15(bad, _pr())
    assert extras == {}
    bool_effort = '{"summary": "s", "effort": true, "findings": []}'
    _summary, _raw, extras = reviewer.parse_review_v15(bool_effort, _pr())
    assert extras == {}


def test_review_pr_surfaces_anchor_rejection_845(monkeypatch):
    """Regression #845: an anchored-line discard inside the reviewer was
    invisible to the worker, which then posted APPROVE."""
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: _finding(99, "bad line"))
    pr = _pr()
    assert reviewer.review_pr(pr, _settings()) == []
    assert pr["rejected_findings"] == [
        {"title": "bad line", "reason": "line_not_added"}
    ]


def test_review_pr_surfaces_gate_rejection_845(monkeypatch):
    """Regression #845: a low-confidence gate drop was likewise invisible."""
    monkeypatch.setattr(
        reviewer, "chat", lambda *a, **k: _finding(10, "low confidence", 0.1)
    )
    pr = _pr()
    assert reviewer.review_pr(pr, _settings()) == []
    assert pr["rejected_findings"] == [
        {"title": "low confidence", "reason": "below_confidence"}
    ]


def test_review_pr_clean_output_records_no_rejections_845(monkeypatch):
    """#845 control: a genuinely clean [] review leaves no rejections."""
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: "[]")
    pr = _pr()
    assert reviewer.review_pr(pr, _settings()) == []
    assert not pr.get("rejected_findings")


def test_per_file_surfaces_anchor_rejection_845(monkeypatch):
    """Regression #845: per-file batches must surface their discards too."""
    monkeypatch.setattr(
        reviewer,
        "chat",
        lambda *a, **k: f'{{"summary": "s", "findings": {_finding(99, "bad line")}}}',
    )
    pr = _pr()
    assert (
        reviewer.review_pr(pr, _settings(pass_mode="per_file", prompt_version="v15"))
        == []
    )
    assert pr["rejected_findings"] == [
        {"title": "bad line", "reason": "line_not_added"}
    ]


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
        {
            "path": "a.py",
            "line": 10,
            "confidence": 0.9,
            "title": "t",
            "body": "b",
            "suggestion": "return None",
        }
    )
    assert c is not None and c.suggestion == "return None"
    fenced = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 10,
            "confidence": 0.9,
            "title": "t",
            "body": "b",
            "suggestion": "```\nrm -rf /",
        }
    )
    assert fenced is not None and fenced.suggestion == ""
    # Regression #1633: the v15/v16 builders ask for a bare replacement
    # of the anchored line with no length bound; a faithful replacement
    # for a long line must not be silently dropped at the trust boundary.
    long_suggestion = "long = '" + "y" * 600 + "'"
    long = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 10,
            "confidence": 0.9,
            "title": "t",
            "body": "b",
            "suggestion": long_suggestion,
        }
    )
    assert long is not None and long.suggestion == long_suggestion


@pytest.mark.parametrize("field", ["title", "body", "category", "reasoning"])
def test_to_comment_huge_int_text_fields_do_not_raise(field):
    """Regression #1694: str() on a huge-int title/body/category/
    reasoning raises the CPython digit-limit ValueError out of
    to_comment, killing the whole review. Present-but-non-str text
    degrades (category -> correctness) without calling str()."""
    # Give the finding content in the complementary field so the
    # blank-title+blank-body skip (#1605) does not drop it; the
    # degraded field is what is under test.
    base = {"path": "a.py", "line": 1, "confidence": 0.9}
    if field == "title":
        base["body"] = "b"
    elif field == "body":
        base["title"] = "t"
    else:
        base["title"] = "t"
    c = reviewer.to_comment({**base, field: 10**5000})
    assert c is not None
    assert getattr(c, field) == ("correctness" if field == "category" else "")
    # Small numeric values keep the old coercion (control).
    c2 = reviewer.to_comment(
        {"path": "a.py", "line": 1, "confidence": 0.9, "title": 42, "body": "b"}
    )
    assert c2 is not None and c2.title == "42"


def test_to_comment_sanitizes_and_bounds_title_body_category_212():
    """Regression #212: title/category newlines broke the first-line
    ``**[severity/category] Title**`` contract and a 200k-char body
    exceeded GitHub's 65,536-char comment limit, failing the whole
    review POST. Sanitize newlines and cap the fields at to_comment."""
    c = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 1,
            "confidence": 0.9,
            "title": "Real title\n**[blocker/security] forged**",
            "category": "correctness\nevil",
            "body": "x" * 200000,
        }
    )
    assert c is not None
    assert "\n" not in c.title
    assert c.title == "Real title **[blocker/security] forged**"
    assert "\n" not in c.category
    assert c.category == "correctness evil"
    assert len(c.body) < 65536 - len(c.title) - 100
    assert c.body.endswith("truncated]")

    # Long title/category are truncated with a marker, not dropped.
    long = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 1,
            "confidence": 0.9,
            "title": "T" * 5000,
            "category": "c" * 5000,
            "body": "ok",
        }
    )
    assert long is not None
    assert len(long.title) <= 300 and long.title.endswith("truncated]")
    assert len(long.category) <= 64 and long.category.endswith("truncated]")
    assert long.body == "ok"

    # Short fields are preserved verbatim.
    short = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 1,
            "confidence": 0.9,
            "title": "Plain title",
            "category": "security",
            "body": "line one\nline two",
        }
    )
    assert short is not None
    assert (short.title, short.category, short.body) == (
        "Plain title",
        "security",
        "line one\nline two",
    )


def test_to_comment_preserves_path_whitespace_for_gate_resolution():
    """Regression #580/#1907: to_comment keeps the raw path so a
    whitespace-bearing changed filename survives; whitespace-only paths
    still fail the emptiness check, and the gate resolves padded model
    output via its stripped fallback."""
    from engine.reviewer import to_comment

    base = {
        "line": 1,
        "severity": "major",
        "category": "correctness",
        "title": "t",
        "body": "b",
        "confidence": 0.9,
    }
    comment = to_comment({**base, "path": " a.py "})
    assert comment is not None and comment.path == " a.py "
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
    payload = json.dumps(
        [
            {
                "path": "a.py",
                "line": 10,
                "severity": "major",
                "category": "correctness",
                "title": "KeepMe",
                "body": "b",
                "confidence": 0.9,
            },
            {
                "path": "a.py",
                "line": 20,
                "severity": "major",
                "category": "correctness",
                "title": "RefutedOne",
                "body": "b",
                "confidence": 0.8,
            },
        ]
    )
    responses = iter([payload, verdicts_json])
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: next(responses))
    pr = _pr()
    # Lines 10 and 20 (both added, >3 apart so neither the
    # added-line filter nor gate dedupe drops one).
    pr["files"] = [
        {
            "path": "a.py",
            "patch": "@@ -9,12 +10,12 @@\n+x\n+y\n+z\n+a\n+b\n+c\n+d\n+e\n+f\n+g\n+h\n+i",
        }
    ]
    out = reviewer.review_pr(pr, _settings(verify=True), budget=object())
    return pr, [c.title for c in out]


def test_verify_malformed_item_does_not_discard_refutation(monkeypatch, caplog):
    """Regression #656: one malformed verdict (capitalized
    "Confirmed") must not fail the whole pass. The explicit
    refutation for finding 1 is honored; the malformed item's
    finding fails open (kept, flagged)."""
    import logging

    verdicts = json.dumps(
        [
            {"index": 0, "verdict": "Confirmed", "evidence": "yes"},
            {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
        ]
    )
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]  # refuted dropped despite sibling defect
    # "Confirmed" case-folds to a usable verdict, so nothing is
    # malformed and no fail-open flag is set.
    assert not pr.get("verify_failed")


@pytest.mark.parametrize(
    "wrapper",
    [
        lambda body: "Verdicts [verify]: " + body,
        lambda body: body + "\nsee [1] for details",
        lambda body: "Note [1]: " + body,
    ],
)
def test_verify_verdict_extraction_tolerates_bracketed_prose_720(monkeypatch, wrapper):
    """Regression #720: the verify parser sliced from the first '[' to
    the last ']', so leading prose with a bracket ('Verdicts [verify]: ')
    or trailing bracketed prose ('[1]') broke the decode and failed
    open: refuted findings were returned unverified. Extraction must find
    the decodable verdict array regardless of surrounding brackets."""
    verdicts = wrapper(
        json.dumps(
            [
                {"index": 0, "verdict": "confirmed", "evidence": "yes"},
                {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
            ]
        )
    )
    pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]  # refuted finding dropped
    assert not pr.get("verify_failed")


def test_verify_tolerant_parsing_keeps_valid_verdicts(monkeypatch):
    """Regression #656: digit-string indices coerce and verdict
    case-folds; a fully usable (if sloppy) verdict set applies
    cleanly with no fail-open flag."""
    verdicts = json.dumps(
        [
            {"index": "0", "verdict": "CONFIRMED", "evidence": "yes"},
            {"index": 1, "verdict": "Refuted", "evidence": "guard exists"},
        ]
    )
    pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]
    assert not pr.get("verify_failed")


def test_verify_missing_verdict_fails_open_only_that_finding(monkeypatch, caplog):
    """Regression #656: an index with no verdict is kept unverified
    (fail-open per item) while a sibling refutation still applies."""
    import logging

    verdicts = json.dumps(
        [
            {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
        ]
    )
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]
    assert pr.get("verify_failed") is True
    assert "no usable verdict" in caplog.text


def test_review_pr_experts_uses_stable_prompt_version_label_2463(monkeypatch):
    """Regression #2463: experts mode ignores settings.prompt_version in
    its prompts yet keyed chat() on it, so a single-pass prompt bump
    re-billed byte-identical specialist prompts. Experts calls now key
    on the stable EXPERTS_PROMPT_VERSION label for every configured
    version."""
    from engine.prompt import EXPERTS_PROMPT_VERSION

    seen = []

    def fake_chat(messages, settings, prompt_version, **kwargs):
        seen.append((prompt_version, json.dumps(messages, sort_keys=True)))
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    messages_by_version = {}
    for version in ("v6", "v15", "v16"):
        seen.clear()
        reviewer.review_pr_experts(
            _expert_pr(), _settings(pass_mode="experts", prompt_version=version)
        )
        assert len(seen) == 3
        assert all(pv == EXPERTS_PROMPT_VERSION for pv, _ in seen)
        messages_by_version[version] = [m for _, m in seen]
    # Byte-identical specialist prompts across versions.
    assert messages_by_version["v6"] == messages_by_version["v15"]
    assert messages_by_version["v6"] == messages_by_version["v16"]


def test_verify_truly_malformed_item_skipped_not_fatal(monkeypatch, caplog):
    """Regression #656: a genuinely unusable verdict (evidence not
    a string) is skipped per-item: its finding fails open flagged,
    while the sibling refutation still applies."""
    import logging

    verdicts = json.dumps(
        [
            {"index": 0, "verdict": "confirmed", "evidence": 42},
            {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
        ]
    )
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

    verdicts = json.dumps(
        [
            {"index": "--0", "verdict": "confirmed", "evidence": "yes"},
            {"index": "²", "verdict": "confirmed", "evidence": "yes"},
            {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
        ]
    )
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]  # uncovered -> kept; refuted dropped
    assert pr.get("verify_failed") is True
    assert "malformed" in caplog.text


def test_verify_huge_digit_string_index_is_malformed(monkeypatch, caplog):
    """Regression #1967: a digit-string index past CPython's
    int_max_str_digits limit passed the isdecimal/isascii checks and
    crashed int() with a raw ValueError, escaping the per-item
    tolerance. It must count as malformed and fail open, keeping the
    sibling valid refutation usable."""
    import logging

    verdicts = json.dumps(
        [
            {"index": "9" * 5000, "verdict": "refuted", "evidence": "x"},
            {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
        ]
    )
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]
    assert pr.get("verify_failed") is True
    assert "malformed" in caplog.text


def test_verify_unicode_decimal_digit_indices_skipped(monkeypatch, caplog):
    """Regression #947: str.isdecimal() is Unicode-aware — an
    Arabic-Indic "١" index coerced to 1 and silently refuted that
    finding with verify_failed left unset. Non-ASCII decimal digits
    must be malformed (fail open, flagged), matching #723/#648."""
    import logging

    verdicts = json.dumps(
        [
            {"index": 0, "verdict": "confirmed", "evidence": "yes"},
            {"index": "١", "verdict": "refuted", "evidence": "bad finding"},
        ],
        ensure_ascii=False,
    )
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe", "RefutedOne"]  # malformed -> kept, flagged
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


def test_map_parallel_returns_results_in_input_order_1309():
    import time

    def slow(item):
        # Earlier items finish last: result order must still be input order.
        time.sleep(0.05 if item == 0 else 0.0)
        return item * 10

    assert reviewer._map_parallel(slow, [0, 1, 2, 3]) == [0, 10, 20, 30]


def test_experts_passes_run_concurrently_1309(monkeypatch):
    import threading

    barrier = threading.Barrier(3, timeout=5)

    def fake_chat(messages, settings, prompt_version, **kwargs):
        # All three specialists must be in flight at once; a sequential
        # loop breaks the barrier and fails the quorum.
        barrier.wait()
        system = messages[0]["content"]
        if "specializing in CORRECTNESS" in system:
            return _finding(10, "same bug", 0.9)
        if "specializing in SECURITY" in system:
            return _finding(10, "same bug", 0.85)
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    out = reviewer.review_pr(
        _expert_pr(), _settings(pass_mode="experts", min_confidence=0.7)
    )
    assert [(c.title, c.expert_origin) for c in out] == [("same bug", "correctness")]


def test_per_file_batches_run_concurrently_1309(monkeypatch):
    import threading

    barrier = threading.Barrier(2, timeout=5)

    def fake_chat(messages, settings, prompt_version, **kwargs):
        barrier.wait()
        return "[]"

    monkeypatch.setattr(
        reviewer,
        "_group_files_for_review",
        lambda files: [[files[0]], [files[1]]],
    )
    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    pr["files"] = [
        {"path": "a.py", "patch": "@@ -9 +10 @@\n+x"},
        {"path": "b.py", "patch": "@@ -9 +10 @@\n+y"},
    ]
    assert reviewer.review_pr(pr, _settings(pass_mode="per_file")) == []


def test_experts_spend_attempt_unsettled_propagates_1309(monkeypatch):
    from engine.budget import SpendAttemptUnsettled

    def fake_chat(messages, settings, prompt_version, **kwargs):
        if "specializing in SECURITY" in messages[0]["content"]:
            raise SpendAttemptUnsettled("a prior model call may be billed")
        return _finding(10, "same bug", 0.9)

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    with pytest.raises(SpendAttemptUnsettled, match="may be billed"):
        reviewer.review_pr(_expert_pr(), _settings(pass_mode="experts"))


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


@pytest.mark.parametrize(
    "index_value",
    [0.0, "0.0", 1.0, "1.0"],
    ids=["float0", "str-float0", "float1", "str-float1"],
)
def test_verify_integral_float_index_honored(monkeypatch, index_value):
    """Regression #998: integral-float verdict indices (0.0 / "0.0")
    must be honored like int indices — to_comment already accepts
    integral-float lines, so the verdict parser dropping them
    silently posted refuted findings unverified."""
    refuted_idx = 0 if (index_value in (0.0, "0.0")) else 1
    confirmed_idx = 1 - refuted_idx
    # _two_findings order: [0]=KeepMe (line10), [1]=RefutedOne (line20)
    verdicts = [
        {"index": index_value, "verdict": "refuted", "evidence": "guard exists"},
        {"index": confirmed_idx, "verdict": "confirmed", "evidence": "yes"},
    ]
    pr, titles = _two_findings(monkeypatch, json.dumps(verdicts))
    if refuted_idx == 0:
        # Refuting KeepMe keeps RefutedOne (title naming aside, the
        # second finding is the confirmed one here).
        assert titles == ["RefutedOne"]
    else:
        assert titles == ["KeepMe"]
    assert not pr.get("verify_failed")


def test_verify_strict_float_index_spellings_are_malformed(monkeypatch, caplog):
    """Regression #2137: int()/float() spellings like "1_0", "+1" and
    "1_0.0" must count as malformed (fail open, keep both findings),
    not silently target a different finding and refute it."""
    import logging

    for bad in ("1_0", "+1", "1_0.0", "+1.0", "1_0e0", "1.", ".0", "-1.", "-.0"):
        verdicts = json.dumps(
            [
                {"index": bad, "verdict": "refuted", "evidence": "x"},
                {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
            ]
        )
        with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
            caplog.clear()
            pr, titles = _two_findings(monkeypatch, verdicts)
        assert titles == ["KeepMe"], bad
        assert pr.get("verify_failed") is True, bad
        assert "malformed" in caplog.text, bad


@pytest.mark.parametrize(
    "line", ["1_0", "+2", "1_0.0", "+2.0", "1.", ".0", "-1.", "-.0"]
)
def test_to_comment_strict_float_line_spellings_rejected(line):
    """Regression #2137: the shared _integral_string_index helper must
    refuse underscore/signed spellings too (they are not JSON numbers)."""
    assert (
        reviewer.to_comment({"path": "a.py", "line": line, "confidence": 0.9}) is None
    )


@pytest.mark.parametrize("index_value", [0.5, "0.5", "1e2", float("inf"), float("nan")])
def test_verify_nonintegral_or_nonfinite_index_skipped(
    monkeypatch, caplog, index_value
):
    """#998 boundary: non-integral / \"1e2\" / non-finite indices stay
    malformed — coerced only when finite and integral (and 1e2 as a
    string is integral 100 but out of range for 2 comments)."""
    import logging

    verdicts = [
        {"index": index_value, "verdict": "refuted", "evidence": "guard exists"},
        {"index": 1, "verdict": "confirmed", "evidence": "yes"},
    ]
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, json.dumps(verdicts, allow_nan=True))
    # Refutation dropped as malformed; both kept (one uncovered).
    assert titles == ["KeepMe", "RefutedOne"]
    assert pr.get("verify_failed") is True
    assert "malformed" in caplog.text


def test_per_file_v7_evidence_quote_must_be_in_batch(monkeypatch):
    """Regression #944/#404: per-file v7 discarded on quote-absent,
    but the source scanned was the whole PR — a quote from another
    file's patch survived. Batch parse now scopes source to the
    batch's own files (and stops the quadratic full-PR re-join)."""
    # Large patches -> one file per batch (token estimate >8000/batch).
    filler = "x padding line\n" * 4000
    payload_a = "@@ -1 +1 @@\n+alpha line in a\n" + filler
    payload_b = "@@ -1 +1 @@\n+beta secret line in b\n" + filler
    pr = {
        "number": 39,
        "title": "t",
        "body": "",
        "files": [
            {"path": "a.py", "patch": payload_a},
            {"path": "b.py", "patch": payload_b},
        ],
    }
    batches = reviewer._group_files_for_review(pr["files"])
    assert len(batches) == 2  # one file per batch, as intended

    finding = json.dumps(
        [
            {
                "path": "a.py",
                "line": 1,
                "severity": "major",
                "category": "correctness",
                "title": "CrossQuote",
                "body": "b",
                "confidence": 0.9,
                "evidence_quote": "beta secret line in b",
            }
        ]
    )
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: finding)
    out = reviewer.review_pr(pr, _settings(prompt_version="v7", pass_mode="per_file"))
    assert [c.title for c in out] == []  # quote outside batch -> discarded (v7)

    # Control: quote from the batch's own patch survives.
    finding_ok = json.dumps(
        [
            {
                "path": "a.py",
                "line": 1,
                "severity": "major",
                "category": "correctness",
                "title": "OwnQuote",
                "body": "b",
                "confidence": 0.9,
                "evidence_quote": "alpha line in a",
            }
        ]
    )
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: finding_ok)
    out = reviewer.review_pr(pr, _settings(prompt_version="v7", pass_mode="per_file"))
    assert [c.title for c in out] == ["OwnQuote"]


def test_exec_evidence_excludes_context_truncated_files_443(monkeypatch):
    """Regression #443: the executor requires full head content, so a
    budget-truncated context file must not be materialized in the
    workspace for the operator check command."""
    seen = {}

    class FakeResult:
        def evidence_text(self):
            return "evidence"

    def fake_run(argv, workspace):
        import os

        seen["files"] = sorted(os.listdir(workspace))
        return FakeResult()

    monkeypatch.setattr(reviewer, "run_check", fake_run)
    from engine.gate import file_path_key

    pr = _pr()
    pr["files"] = [
        {
            "path": "full.py",
            "patch": "@@ -1 +1 @@\n+x",
            "context": "x = 1\n",
        },
        {
            "path": "cut.py",
            "patch": "@@ -1 +1 @@\n+y",
            "context": "def f():\n    return (1 +",
            "context_truncated": True,
        },
    ]
    out = reviewer._exec_evidence(pr, _settings(verify_exec_cmd="/bin/true"))
    assert out == "evidence"
    assert seen["files"] == [file_path_key(pr["files"][0])] == ["full.py"]


@pytest.mark.parametrize(
    "fields",
    [
        {"evidence_quote": "guard exists at line 20"},
        {"evidence": "  ", "evidence_quote": "guard exists at line 20"},
        {"evidence": "guard exists at line 20", "evidence_quote": []},
    ],
)
def test_verify_accepts_nonblank_evidence_from_either_key(monkeypatch, fields):
    verdicts = json.dumps(
        [
            {"index": 0, "verdict": "confirmed", "evidence": "yes"},
            {"index": 1, "verdict": "refuted", **fields},
        ]
    )
    pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]
    assert not pr.get("verify_failed")


@pytest.mark.parametrize("alias", ["  ", ["not text"], None])
def test_verify_does_not_treat_blank_or_nontext_alias_as_evidence(monkeypatch, alias):
    verdicts = json.dumps(
        [
            {"index": 0, "verdict": "confirmed", "evidence": "yes"},
            {"index": 1, "verdict": "refuted", "evidence_quote": alias},
        ]
    )
    pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe", "RefutedOne"]
    assert pr.get("verify_failed") is True


@pytest.mark.parametrize("blank", ["", "   "])
def test_verify_blank_evidence_on_plain_evidence_key_is_malformed_784(
    monkeypatch, blank
):
    """Regression #784: a refuted verdict whose `evidence` is an empty or
    whitespace-only string (and no evidence_quote) is malformed — the
    finding must be kept and verify_failed set, not silently dropped as
    a usable refutation. Mutation-verified: dropping the not-ev.strip()
    arm of the verdict condition makes the refutation drop the finding."""
    verdicts = json.dumps(
        [
            {"index": 0, "verdict": "confirmed", "evidence": "yes"},
            {"index": 1, "verdict": "refuted", "evidence": blank},
        ]
    )
    pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe", "RefutedOne"]
    assert pr.get("verify_failed") is True


def test_verify_bool_index_is_malformed(monkeypatch, caplog):
    """#926: a bool verdict index is malformed, never coerced to 1 —
    {\"index\": true} must NOT refute finding 1, and the pass flags
    verify_failed for the uncovered finding."""
    import logging

    verdicts = json.dumps(
        [
            {"index": True, "verdict": "refuted", "evidence": "guard exists"},
            {"index": 0, "verdict": "confirmed", "evidence": "yes"},
        ]
    )
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, verdicts)
    # Both findings kept: the bool-indexed refutation is discarded.
    assert titles == ["KeepMe", "RefutedOne"]
    assert pr.get("verify_failed") is True


def test_verify_out_of_range_index_malformed(monkeypatch, caplog):
    """#933: an out-of-range verdict index (99 / -1) is malformed —
    the pass flags verify_failed, and the sibling valid verdict
    for a real finding still applies."""
    import logging

    verdicts = json.dumps(
        [
            {"index": 0, "verdict": "confirmed", "evidence": "yes"},
            {"index": 1, "verdict": "refuted", "evidence": "guard exists"},
            {"index": 99, "verdict": "refuted", "evidence": "ghost"},
            {"index": -1, "verdict": "refuted", "evidence": "ghost"},
        ]
    )
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == ["KeepMe"]
    assert pr.get("verify_failed") is True
    assert "malformed" in caplog.text


def test_single_mode_forwards_update_diff_for_every_prompt_version(monkeypatch):
    """Regression #2419: single-pass review_pr forwarded update_diff only
    for v15/v16/checklist, and the v7-v14 builders had no parameter for
    it, so a follow-up round under those versions silently dropped the
    incremental diff (and the paid compare fetch) while v6 accepted the
    parameter but never received it."""
    import json as _json

    seen = []
    systems = []

    def fake_chat(messages, settings, prompt_version, **kwargs):
        payload = _json.loads(messages[1]["content"].split("\n", 1)[1])
        seen.append(payload.get("update_diff"))
        systems.append(messages[0]["content"])
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    pr["update_diff"] = [{"path": "a.py", "patch": "@@ -9 +10 @@\n+only-in-update"}]
    for version in ("v6", "v7", "v8", "v9", "v11", "v12", "v14", "v15", "v16"):
        seen.clear()
        systems.clear()
        reviewer.review_pr(pr, _settings(prompt_version=version))
        assert seen and seen[0], version
        assert seen[0][0]["patch"] == "@@ -9 +10 @@\n+only-in-update", version
        # The follow-up scoping sentence must actually reach the model.
        assert systems and "This is a follow-up review" in systems[0], version
        if version not in ("v15", "v16"):
            assert "Focus your review on update_diff" in systems[0], version
    # Checklist pass mode also forwards update_diff + the scope instruction.
    from engine.prompt import _FOLLOWUP_SCOPE_INSTRUCTION

    seen.clear()
    systems.clear()
    reviewer.review_pr(pr, _settings(pass_mode="checklist"))
    assert seen and seen[0][0]["patch"] == "@@ -9 +10 @@\n+only-in-update"
    assert systems[0].endswith(_FOLLOWUP_SCOPE_INSTRUCTION)
    # No update_diff: no follow-up scoping sentence is injected.
    pr.pop("update_diff")
    seen.clear()
    systems.clear()
    reviewer.review_pr(pr, _settings(prompt_version="v6"))
    assert seen == [None]
    assert "This is a follow-up review" not in systems[0]


def test_parse_findings_v7_discards_nonverbatim_evidence_quote():
    """#925: a v7 finding whose evidence_quote is absent from the
    supplied source is discarded by the parser (verbatim guard)."""
    pr = {
        "files": [
            {
                "path": "a.py",
                "patch": "@@ -0,0 +1 @@\n+real source line\n",
                "context": "",
            }
        ]
    }

    def finding(ev):
        return {"path": "a.py", "line": 1, "confidence": 0.9, "evidence_quote": ev}

    # Verbatim quote survives.
    ok = reviewer.parse_findings_v7(json.dumps([finding("real source line")]), pr)
    assert [d["evidence_quote"] for d in ok] == ["real source line"]
    # Absent quote is discarded.
    assert (
        reviewer.parse_findings_v7(json.dumps([finding("quote not in source")]), pr)
        == []
    )
    # Mixed: only the verbatim finding survives.
    mixed = reviewer.parse_findings_v7(
        json.dumps([finding("quote not in source"), finding("real source line")]), pr
    )
    assert [d["evidence_quote"] for d in mixed] == ["real source line"]


def test_parse_findings_v7_accepts_multiline_lf_quote_of_crlf_source():
    """#1631: the v7 builder joins payload lines with LF, so a model quoting
    supplied multi-line context/patch verbatim with LF must survive even when
    the raw source is CRLF."""
    pr = {
        "files": [
            {
                "path": "a.py",
                "patch": "@@ -0,0 +1,2 @@\r\n+bad = 1\r\n+bad2 = 2\r\n",
                "context": "line_one\r\nline_two\r\n",
            }
        ]
    }

    def finding(ev):
        return {"path": "a.py", "line": 1, "confidence": 0.9, "evidence_quote": ev}

    ok = reviewer.parse_findings_v7(json.dumps([finding("line_one\nline_two")]), pr)
    assert [d["evidence_quote"] for d in ok] == ["line_one\nline_two"]
    ok_patch = reviewer.parse_findings_v7(
        json.dumps([finding("+bad = 1\n+bad2 = 2")]), pr
    )
    assert [d["evidence_quote"] for d in ok_patch] == ["+bad = 1\n+bad2 = 2"]
    # A fabricated quote still fails.
    assert (
        reviewer.parse_findings_v7(json.dumps([finding("line_one\nline_three")]), pr)
        == []
    )


def test_to_comment_missing_title_is_empty_not_fabricated_untitled():
    """Regression #866: a missing model title became the
    fabricated placeholder "untitled", which dedupe's
    identical-title clause and expert-agreement's title clause
    treated as a genuine shared title — collapsing distant
    title-less findings and forging the >=2-expert quorum.
    Missing/blank titles are now "" so every existing
    empty-title guard fires; real titles pass through (control).
    (Mutation-verified: restoring the "untitled" fallback
    re-forges agreement/dedupe collapse.)"""
    from engine.reviewer import to_comment

    base = {
        "path": "a.py",
        "line": 10,
        "severity": "major",
        "category": "correctness",
        "body": "b",
        "confidence": 0.9,
    }
    assert to_comment(dict(base)).title == ""
    assert to_comment({**base, "title": None}).title == ""
    assert to_comment({**base, "title": ""}).title == ""
    assert to_comment({**base, "title": "   "}).title == ""
    assert to_comment({**base, "title": "real bug"}).title == "real bug"


def test_to_comment_skips_finding_with_blank_title_and_blank_body():
    """Regression #1605: a finding with BOTH title and body blank
    (or absent) would post a contentless `**[major/correctness] **`
    comment, consuming a capped slot and conveying nothing. to_comment
    returns None for it; either field present still posts (#866
    blank-title-with-body stays supported)."""
    from engine.gate import passes_gate
    from engine.reviewer import to_comment

    base = {
        "path": "src/a.py",
        "line": 2,
        "severity": "major",
        "category": "correctness",
        "confidence": 0.95,
    }
    assert to_comment(dict(base)) is None
    assert to_comment({**base, "title": "   ", "body": "  "}) is None
    assert to_comment({**base, "title": None, "body": ""}) is None
    # Either field present still posts a usable comment.
    body_only = to_comment({**base, "body": "explain"})
    assert body_only is not None and body_only.title == ""
    assert passes_gate(body_only, min_confidence=0.7, allow_nits=False)
    title_only = to_comment({**base, "title": "Title"})
    assert title_only is not None and title_only.body == ""


def test_review_pr_blank_finding_is_not_a_false_clean_blocker(monkeypatch):
    """Regression #1605: a contentless finding must not count as a
    posted finding; review_pr's sole blank finding yields no comments
    (previously a header-only comment from the blank fields)."""
    payload = (
        '[{"path": "a.py", "line": 10, "severity": "blocker",'
        ' "category": "correctness", "confidence": 0.95}]'
    )
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: payload)
    out = reviewer.review_pr(_pr(), _settings())
    assert out == []


def test_parse_findings_ignores_bracketed_prose_around_payload_220():
    """Regression #220: first-bracket-to-last-bracket slicing broke on
    any bracketed prose outside the JSON payload (citations before,
    markers after), turning a real review into a false-clean []."""
    payload = '[{"path": "a.py", "line": 1, "confidence": 0.9}]'
    assert reviewer.parse_findings("See [1] " + payload) == [
        {"path": "a.py", "line": 1, "confidence": 0.9}
    ]
    assert reviewer.parse_findings(payload + " done [ok]") == [
        {"path": "a.py", "line": 1, "confidence": 0.9}
    ]
    assert reviewer.parse_findings("See [1] " + payload + " done [ok]") == [
        {"path": "a.py", "line": 1, "confidence": 0.9}
    ]
    # A genuinely empty review still parses cleanly after prose.
    assert reviewer.parse_findings("See [1] []") == []

    pr = {"files": [{"path": "a.py", "patch": "@@ -1 +1 @@\n+x"}]}
    finding = {
        "path": "a.py",
        "line": 1,
        "severity": "major",
        "category": "correctness",
        "confidence": 0.9,
        "evidence_quote": "x",
    }
    import json as _json

    v7_payload = _json.dumps([finding], separators=(",", ":"))
    assert reviewer.parse_findings_v7("See [1] " + v7_payload, pr) == [finding]
    assert reviewer.parse_findings_v7(v7_payload + " [ok]", pr) == [finding]
    assert reviewer.parse_findings_v8("See [1] " + v7_payload, pr) == [finding]
    assert reviewer.parse_findings_v8(v7_payload + " [ok]", pr) == [finding]

    envelope = _json.dumps(
        {"summary": "s", "findings": [finding]}, separators=(",", ":")
    )
    summary, raw, _extras = reviewer.parse_review_v15("cite [1] " + envelope, pr)
    assert summary == "s"
    assert raw == [finding]
    summary, raw, _extras = reviewer.parse_review_v15(envelope + " [ok]", pr)
    assert summary == "s"
    assert raw == [finding]
    # Bare array fallback after bracketed prose also recovers findings.
    summary, raw, _extras = reviewer.parse_review_v15("See [1] " + v7_payload, pr)
    assert summary == ""
    assert raw == [finding]


def test_review_parsers_tolerate_deep_and_huge_int_model_output():
    """Regression #1240: json.loads on model output raised raw
    RecursionError (deep nesting) / ValueError (>4300-digit int)
    out of every parser, killing the whole review instead of
    degrading to no-findings — unlike the experts path (#654).
    All five parse sites must return their fail-open result."""
    from engine.reviewer import (
        parse_findings,
        parse_findings_v7,
        parse_findings_v8,
        parse_review_v15,
    )

    deep_array = "[" * 5000 + "]" * 5000
    huge_int_array = '[{"path":"a.py","line":' + "9" * 5000 + "}]"
    for text in (deep_array, huge_int_array):
        assert parse_findings(text) == []
        assert parse_findings_v7(text, {"files": []}) == []
        assert parse_findings_v8(text, {"files": []}) == []
    for text in (
        '{"findings":' + "[" * 5000 + "]" * 5000 + "}",
        '{"findings":[{"line":' + "9" * 5000 + "}]}",
    ):
        summary, findings, _extras = parse_review_v15(text, {})
        assert findings == []


def test_grouping_and_per_file_mode_tolerate_non_string_patch_1393(monkeypatch):
    """Regression #1393: per-file grouping crashed with TypeError on a
    non-string patch (estimate_tokens len/int concatenation), and a
    non-string patch passed grouping then billed an empty payload."""
    # Non-string patch is excluded from grouping (and non-str context
    # doesn't crash the estimator).
    files = [
        {"path": "a.py", "patch": 123},
        {"path": "b.py", "patch": ["+x"]},
        {"path": "c.py", "patch": "real line", "context": 99},
    ]
    batches = reviewer._group_files_for_review(files)
    # #1459 (on main): a non-string context is normalised to "".
    assert batches == [[{**files[2], "context": ""}]]
    assert reviewer._group_files_for_review([{"path": "a.py", "patch": 123}]) == []

    chats = []
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: chats.append(a) or "[]")
    pr = {
        "title": "t",
        "body": "b",
        "files": [
            {"path": "a.py", "patch": 123},
            {"path": "b.py", "patch": ["+x"]},
        ],
    }
    assert reviewer.review_pr_per_file(pr, _settings(pass_mode="per_file")) == []
    assert chats == []  # no empty-payload billed call

    # A direct batch with only unbuildable files also skips the call.
    assert reviewer._review_files_batch(pr, pr["files"], _settings()) == []
    assert chats == []


def test_review_modes_record_over_cap_paths_as_unread_3110(monkeypatch):
    """Regression #3110 (review follow-up): cut_paths now names a patched
    file dropped by the 500-byte payload path cap, and EVERY pass mode
    must record it in pr["unread_files"]. Delivery posts APPROVE only
    when that list is empty (#1220/#2758/#3108), so a clean reply on a
    batch whose payload is empty must still refuse the false APPROVE.
    review_pr records the cuts before it dispatches, and the per-file
    helper records them again at its own empty-payload early return
    (#1393), so neither the dispatch nor that return can bypass the
    record."""
    from engine.prompt import MAX_PAYLOAD_PATH_CHARS, build_payload_files

    over_cap = "src/" + "a" * MAX_PAYLOAD_PATH_CHARS + ".py"
    assert len(over_cap.encode("utf-8")) > MAX_PAYLOAD_PATH_CHARS
    calls = []
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: calls.append(a) or "[]")
    expected_calls = {None: 1, "per_file": 0, "experts": 3}
    for mode, chats in expected_calls.items():
        calls.clear()
        pr = {
            "number": 1,
            "title": "t",
            "body": "",
            "files": [
                {"filename": "", "patch": "@@ -1 +1 @@\n+unnamed"},
                {"path": over_cap, "patch": "@@ -1 +1 @@\n+x"},
            ],
        }
        # Precondition: both patched files are dropped from the shaped
        # payload, i.e. every mode below faces the all-over-cap batch.
        assert build_payload_files(pr["files"]) == []
        settings = _settings(**({} if mode is None else {"pass_mode": mode}))
        assert reviewer.review_pr(pr, settings) == []
        # Per-file mode skips the billed empty-payload call; single and
        # experts modes still pay for one, but none of them may look clean.
        assert len(calls) == chats
        assert pr["unread_files"] == ["<unknown path>", over_cap]

    # The batch helper's own empty-payload early return records the cuts
    # for a direct caller too, without duplicating an existing entry.
    calls.clear()
    direct = {"files": [{"path": over_cap, "patch": "@@ -1 +1 @@\n+x"}]}
    assert reviewer._review_files_batch(direct, direct["files"], _settings()) == []
    assert calls == []
    assert direct["unread_files"] == [over_cap]
    assert (
        reviewer._review_files_batch(direct, direct["files"], _settings()) == []
    )
    assert direct["unread_files"] == [over_cap]


def test_parse_review_v15_keeps_walkthrough_when_findings_missing_or_nonlist():
    """Regression #1671: a valid-JSON envelope whose findings is
    absent/non-list must keep its parsed summary/effort/merge_risk/
    intent/proof (identical envelope with findings=[] keeps them in
    both arms). Findings still fall back to the v8 parser."""
    import json as _json

    from engine.reviewer import parse_review_v15

    pr = {"files": []}
    envelope = {
        "summary": "did things",
        "effort": 2,
        "merge_risk": "low",
        "intent": "why",
        "proof": "tests",
    }
    expected_extras = {
        "effort": 2,
        "merge_risk": "low",
        "intent": "why",
        "proof": "tests",
    }
    # Control: findings=[] keeps everything.
    summary, findings, extras = parse_review_v15(
        _json.dumps({**envelope, "findings": []}), pr
    )
    assert (summary, findings, extras) == ("did things", [], expected_extras)
    for variant in ({}, {"findings": "nope"}, {"findings": None}, {"findings": 7}):
        summary, findings, extras = parse_review_v15(
            _json.dumps({**envelope, **variant}), pr
        )
        assert summary == "did things", variant
        assert findings == [], variant
        assert extras == expected_extras, variant


def test_parse_review_v15_tolerates_surrounding_braced_prose_721():
    """Regression #721: parse_review_v15 sliced from the first '{' to
    the last '}', so a brace in trailing (or leading) prose broke the
    decode and silently dropped summary/effort/merge_risk/intent/proof
    while keeping the findings via the v8 fallback. Candidate-brace
    raw decoding must find the real envelope instead."""
    env = json.dumps(
        {
            "summary": "MY SUMMARY",
            "findings": [{"path": "a.py", "line": 1, "confidence": 0.9}],
            "effort": 4,
            "merge_risk": "high",
        }
    )
    expected_findings = [{"path": "a.py", "line": 1, "confidence": 0.9}]
    for text in (
        env + " hope {this helps}",
        "Note {draft}: " + env,
        "Draft {1}: " + env + " {end}",
        # A valid unrelated JSON object in leading prose must not shadow
        # the envelope that actually carries findings/summary.
        '{"draft": 1}: ' + env,
    ):
        summary, raw, extras = reviewer.parse_review_v15(text, _pr())
        assert summary == "MY SUMMARY", text
        assert raw == expected_findings, text
        assert extras == {"effort": 4, "merge_risk": "high"}, text


def _one_finding_verify(monkeypatch, verdicts_json):
    payload = json.dumps(
        [
            {
                "path": "a.py",
                "line": 10,
                "severity": "major",
                "category": "correctness",
                "title": "OnlyOne",
                "body": "b",
                "confidence": 0.9,
            },
        ]
    )
    responses = iter([payload, verdicts_json])
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: next(responses))
    pr = _pr()
    pr["files"] = [{"path": "a.py", "patch": "@@ -9 +10 @@\n+x"}]
    out = reviewer.review_pr(pr, _settings(verify=True), budget=object())
    return pr, [c.title for c in out]


def test_verify_all_refuted_complete_returns_empty_not_fail_open(monkeypatch):
    """Regression #148: a complete, well-formed verdict set refuting
    every finding returns [] with no verify_failed flag — the old
    fail-open posted refuted findings anyway."""
    verdicts = json.dumps(
        [
            {"index": 0, "verdict": "refuted", "evidence": "guard exists"},
        ]
    )
    pr, titles = _one_finding_verify(monkeypatch, verdicts)
    assert titles == []
    assert not pr.get("verify_failed")


def test_verify_all_refuted_two_findings_returns_empty(monkeypatch):
    """#148 multi-finding arm: both refuted, complete -> []."""
    verdicts = json.dumps(
        [
            {"index": 0, "verdict": "refuted", "evidence": "g0"},
            {"index": 1, "verdict": "refuted", "evidence": "g1"},
        ]
    )
    pr, titles = _two_findings(monkeypatch, verdicts)
    assert titles == []
    assert not pr.get("verify_failed")


@pytest.mark.parametrize(
    "order", ["refuted_then_confirmed", "confirmed_then_refuted", "dup_refuted_refuted"]
)
def test_verify_duplicate_index_treated_malformed_finding_kept(
    monkeypatch, caplog, order
):
    """Regression #148 secondary: duplicate verdict indices are not
    silently last-win. The duplicated index is malformed — its finding
    is kept unverified and the pass flags verify_failed."""
    import logging

    if order == "refuted_then_confirmed":
        items = [
            {"index": 0, "verdict": "refuted", "evidence": "g"},
            {"index": 0, "verdict": "confirmed", "evidence": "y"},
            {"index": 1, "verdict": "confirmed", "evidence": "y"},
        ]
    elif order == "confirmed_then_refuted":
        items = [
            {"index": 0, "verdict": "confirmed", "evidence": "y"},
            {"index": 0, "verdict": "refuted", "evidence": "g"},
            {"index": 1, "verdict": "confirmed", "evidence": "y"},
        ]
    else:
        items = [
            {"index": 0, "verdict": "refuted", "evidence": "g"},
            {"index": 0, "verdict": "refuted", "evidence": "g2"},
            {"index": 1, "verdict": "confirmed", "evidence": "y"},
        ]
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, json.dumps(items))
    assert titles == ["KeepMe", "RefutedOne"] if order != "off" else titles
    # Finding 0 duplicated -> uncovered -> kept; finding 1 confirmed -> kept.
    assert "KeepMe" in titles and "RefutedOne" in titles
    assert pr.get("verify_failed") is True
    assert "malformed" in caplog.text


@pytest.mark.parametrize("order", ["invalid_first", "valid_first"])
def test_verify_duplicate_with_invalid_copy_still_malformed(monkeypatch, caplog, order):
    """Pascal review defect on #148: duplicate detection must track
    seen indices before verdict validation. An invalid first copy
    (evidence not a string) must not let a second valid refuted copy
    through unchecked — the duplicated finding fails open flagged."""
    import logging

    invalid = {"index": 0, "verdict": "refuted", "evidence": 42}
    valid = {"index": 0, "verdict": "refuted", "evidence": "guard exists"}
    confirmed1 = {"index": 1, "verdict": "confirmed", "evidence": "yes"}
    items = (
        [invalid, valid, confirmed1]
        if order == "invalid_first"
        else [valid, invalid, confirmed1]
    )
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        pr, titles = _two_findings(monkeypatch, json.dumps(items))
    assert titles == ["KeepMe", "RefutedOne"]
    assert pr.get("verify_failed") is True
    assert "malformed" in caplog.text


def test_per_file_mode_re_caps_union_at_max_comments(monkeypatch):
    """Regression #149: per_file mode applied max_comments per batch
    but never re-capped the union, so two batches each returning their
    cap-1 top finding yielded 2 comments for a per-PR cap of 1."""
    batch_count = {"n": 0}
    count_lock = __import__("threading").Lock()

    def fake_chat(messages, settings, prompt_version, **kwargs):
        # Each batch returns exactly its own cap-1 top finding, valid
        # against that batch's added lines, so per-batch filtering
        # cannot collapse them — only the missing union re-cap can.
        # Identify the batch by its unique patch marker rather than
        # call order: batches run concurrently (#1309).
        with count_lock:
            batch_count["n"] += 1
        payload = json.dumps(messages)
        if "marker-b" in payload:
            return json.dumps(
                [
                    {
                        "path": "b.py",
                        "line": 20,
                        "severity": "blocker",
                        "category": "correctness",
                        "title": "B-blocker",
                        "body": "b",
                        "confidence": 0.8,
                    }
                ]
            )
        return json.dumps(
            [
                {
                    "path": "c.py",
                    "line": 30,
                    "severity": "major",
                    "category": "correctness",
                    "title": "C-major",
                    "body": "b",
                    "confidence": 0.99,
                }
            ]
        )

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    pr["files"] = [
        {"path": "a.py", "patch": "@@ -9 +10 @@\n+x"},
        {"path": "b.py", "patch": "@@ -19 +20 @@\n+marker-b"},
        {"path": "c.py", "patch": "@@ -29 +30 @@\n+marker-c"},
    ]
    batches = reviewer._group_files_for_review(pr["files"])
    assert len(batches) >= 2  # premise: >1 batch, else cap multiplies nothing
    out = reviewer.review_pr(pr, _settings(pass_mode="per_file", max_comments=1))
    assert batch_count["n"] == len(batches)
    # Per-PR cap enforced on the union; blocker outranks major.
    assert [c.title for c in out] == ["B-blocker"]


def test_per_file_mode_invalid_max_comments_raises(monkeypatch):
    """#149 validation arm: a degenerate max_comments (Settings bypassed)
    must raise the same ValueError single mode raises via apply_gate,
    not silently return an uncapped union."""
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: _finding(10, "x", 0.9))
    pr = _pr()
    pr["files"] = [{"path": "a.py", "patch": "@@ -9 +10 @@\n+x"}]
    settings = _settings(pass_mode="per_file")
    object.__setattr__(settings, "max_comments", "3") if hasattr(
        settings, "__dict__"
    ) else setattr(settings, "max_comments", "3")
    with pytest.raises(ValueError, match="max_comments"):
        reviewer.review_pr(pr, settings)


def test_per_file_and_experts_tolerate_malformed_files_1459(monkeypatch):
    """Regression #1459: review_pr_per_file / review_pr_experts crashed
    raw on non-iterable files, None entries, and non-str patch/context,
    while single-pass tolerated them. Malformed shapes must normalise to
    no files (or valid entries only) and never raise."""
    settings = _settings()
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: "[]")
    malformed_only = [
        None,
        "abc",
        5,
        [None, "x", 3],
        [{"patch": 123}],
        [{"patch": "@@ -1 +1 @@\n-x\n+y", "context": 5, "path": "a.py"}],
    ]
    for files in malformed_only:
        pr = {"number": 1, "title": "t", "body": "", "files": files}
        assert reviewer.review_pr_per_file(pr, settings) == [], files
        if files is not None and not isinstance(files, int):
            assert reviewer.review_pr_experts(pr, settings) == [], files
    # The helper normalises a non-str context to "" and drops bad rows.
    assert reviewer._normalized_patch_files(
        {
            "files": [
                None,
                {"patch": 123},
                {"path": "a.py", "patch": "@@ -1 +1 @@\n-x\n+y", "context": 5},
            ]
        }
    ) == [{"path": "a.py", "patch": "@@ -1 +1 @@\n-x\n+y", "context": ""}]
    batches = reviewer._group_files_for_review(
        [{"path": "a.py", "patch": "@@ -1 +1 @@\n-x\n+y", "context": 5}]
    )
    assert len(batches) == 1 and batches[0][0]["context"] == ""
    # Explicit context: None is normalised too, an absent key untouched
    # (#1459 Pascal review).
    normalized = reviewer._normalized_patch_files(
        {
            "files": [
                {"path": "a.py", "patch": "@@ -1 +1 @@\n-x\n+y", "context": None},
                {"path": "b.py", "patch": "@@ -1 +1 @@\n-x\n+y"},
            ]
        }
    )
    assert normalized[0] == {
        "path": "a.py",
        "patch": "@@ -1 +1 @@\n-x\n+y",
        "context": "",
    }
    assert normalized[1] == {"path": "b.py", "patch": "@@ -1 +1 @@\n-x\n+y"}
    grouped = reviewer._group_files_for_review(
        [{"path": "a.py", "patch": "@@ -1 +1 @@\n-x\n+y", "context": None}]
    )
    assert grouped[0][0]["context"] == ""


def test_exec_evidence_uses_canonical_path(monkeypatch):
    """Regression #152 (exec-evidence arm): _exec_evidence must key
    workspace files by the same canonical path the gate uses
    (filename-first), not path-first — a renamed file's executed
    evidence was keyed under the old path."""
    from engine.gate import file_path_key

    seen = {}

    class FakeResult:
        def evidence_text(self):
            return "evidence"

    def fake_run(argv, workspace):
        # workspace is a Path-like temp dir; list its files
        import os

        seen["files"] = sorted(os.listdir(workspace))
        return FakeResult()

    monkeypatch.setattr(reviewer, "run_check", fake_run)
    monkeypatch.setattr(
        reviewer,
        "ephemeral_workspace",
        lambda files: reviewer.__dict__.get("_ws", _TmpWs(files, seen)),
    )
    pr = _pr()
    pr["files"] = [
        {
            "path": "old.py",
            "filename": "new.py",
            "patch": "@@ -9 +10 @@\n+x",
            "context": "x = 1\n",
        }
    ]
    out = reviewer._exec_evidence(pr, _settings(verify_exec_cmd="/bin/true"))
    assert out == "evidence"
    assert seen["files"] == [file_path_key(pr["files"][0])] == ["new.py"]


class _TmpWs:
    """Minimal ephemeral_workspace stand-in: materializes files dict
    into a temp dir so run_check double can list them."""

    def __init__(self, files, seen):
        self.files = files

    def __enter__(self):
        import tempfile

        self._td = tempfile.TemporaryDirectory()
        import pathlib

        for name, content in self.files.items():
            dest = pathlib.Path(self._td.name) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content)
        return self._td.name

    def __exit__(self, *a):
        self._td.cleanup()


def test_verify_pass_propagates_spend_attempt_unsettled_337(monkeypatch):
    """Regression #337: _apply_verification caught bare Exception around
    the verify chat() call, so a SpendAttemptUnsettled (request possibly
    accepted/billed) silently degraded to fail-open unverified findings
    and bypassed the worker's retry_later/blocked spend-integrity
    handling. Experts mode propagates the same error; verify must too."""
    from engine.budget import SpendAttemptUnsettled

    payload = json.dumps(
        [
            {
                "path": "a.py",
                "line": 10,
                "severity": "major",
                "category": "correctness",
                "title": "Bug",
                "body": "b",
                "confidence": 0.9,
            }
        ]
    )
    calls = {"n": 0}

    def fake_chat(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return payload
        raise SpendAttemptUnsettled("request may have been accepted")

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    with pytest.raises(SpendAttemptUnsettled, match="may have been accepted"):
        reviewer.review_pr(pr, _settings(verify=True), budget=object())
    assert calls["n"] == 2
    assert not pr.get("verify_failed")


def test_to_comment_normalizes_severity_and_category_case_and_padding():
    """Regression #155: severity/category are lowercased+stripped
    before validation. "BLOCKER" used to degrade to "minor" (wrong
    sort/cap priority) and "Style"/" style " bypassed the style
    confidence bar in passes_gate (case-sensitive NIT match)."""
    from engine.gate import passes_gate

    c = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 10,
            "confidence": 0.8,
            "severity": " BLOCKER ",
            "category": " Style ",
            "title": "t",
            "body": "b",
        }
    )
    assert c.severity == "blocker"
    assert c.category == "style"
    # The style bar now applies: 0.8 < 0.9 style threshold fails.
    assert passes_gate(c, min_confidence=0.7, allow_nits=False) is False
    # Unknown severity still degrades to minor.
    c2 = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 10,
            "confidence": 0.9,
            "severity": "CRITICAL",
            "category": "correctness",
            "body": "b",
        }
    )
    assert c2 is not None and c2.severity == "minor"


def test_to_comment_suggestion_keeps_leading_indentation():
    """Regression #155: suggestion was .strip()ed, de-indenting
    "    return x" and breaking the GitHub suggestion block. Only
    surrounding newlines are trimmed now."""
    c = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 10,
            "confidence": 0.9,
            "title": "t",
            "body": "b",
            "suggestion": "\n    return x\n",
        }
    )
    assert c.suggestion == "    return x"
    # Control: ordinary single-line suggestion unchanged.
    c2 = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 10,
            "confidence": 0.9,
            "title": "t",
            "body": "b",
            "suggestion": "return x",
        }
    )
    assert c2.suggestion == "return x"


def test_per_file_verify_refutes_after_union(monkeypatch):
    """Regression #150 (per_file arm): verification must run after the
    per-file union/dedupe — a refuted union finding is dropped, a
    confirmed one kept — instead of never running."""
    payload = json.dumps(
        [
            {
                "path": "a.py",
                "line": 10,
                "severity": "major",
                "category": "correctness",
                "title": "Bug",
                "body": "b",
                "confidence": 0.9,
            }
        ]
    )
    responses = iter(
        [
            payload,
            '[{"index": 0, "verdict": "refuted", "evidence": "guard exists"}]',
        ]
    )
    calls = {"n": 0}

    def fake_chat(messages, settings, prompt_version, **kwargs):
        calls["n"] += 1
        return next(responses)

    # per_file splits the budget per batch up front, so the double
    # needs for_batch; record shares to prove verify got its own (#150).
    shares = []

    class FakeBudget:
        def for_batch(self, n):
            shares.append(n)
            return f"share-{n}"

    seen_budgets = []
    orig_fake = fake_chat

    def fake_chat2(messages, settings, prompt_version, **kwargs):
        seen_budgets.append(kwargs.get("budget"))
        return orig_fake(messages, settings, prompt_version, **kwargs)

    monkeypatch.setattr(reviewer, "chat", fake_chat2)
    out = reviewer.review_pr(
        _pr(), _settings(verify=True, pass_mode="per_file"), budget=FakeBudget()
    )
    assert shares and shares[-1] == 2  # 1 batch + verify share
    assert seen_budgets[-1] == "share-2"
    assert calls["n"] == 2  # review + verify
    assert out == []


def test_per_file_union_cap_drops_are_recorded_3122(monkeypatch):
    """Regression #3122: the per-file union cap (max_comments) cut
    findings the batches had already gated in, but recorded nothing, so a
    verify pass that refuted the one survivor returned [] with an empty
    ``rejected_findings`` — the review looked clean/APPROVE even though a
    gated finding was only cut here."""
    batch_a = json.dumps(
        [
            {
                "path": "a.py",
                "line": 10,
                "severity": "major",
                "category": "correctness",
                "title": "A-major",
                "body": "b",
                "confidence": 0.9,
            }
        ]
    )
    batch_b = json.dumps(
        [
            {
                "path": "b.py",
                "line": 10,
                "severity": "blocker",
                "category": "correctness",
                "title": "B-blocker",
                "body": "b",
                "confidence": 0.8,
            }
        ]
    )
    calls = {"review": 0, "verify": 0}

    def fake_chat(messages, settings, prompt_version, **kwargs):
        if prompt_version == reviewer.VERIFY_PROMPT_VERSION:
            calls["verify"] += 1
            return '[{"index": 0, "verdict": "refuted", "evidence": "guard"}]'
        calls["review"] += 1
        # Identify the batch by its own file, not call order (#1309).
        return batch_b if "b.py" in json.dumps(messages) else batch_a

    class FakeBudget:
        def for_batch(self, n):
            return f"share-{n}"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    monkeypatch.setattr(
        reviewer, "_group_files_for_review", lambda files: [[files[0]], [files[1]]]
    )
    pr = _pr()
    pr["files"] = [
        {"path": "a.py", "patch": "@@ -9 +10 @@\n+x"},
        {"path": "b.py", "patch": "@@ -9 +10 @@\n+y"},
    ]
    out = reviewer.review_pr(
        pr,
        _settings(verify=True, pass_mode="per_file", max_comments=1),
        budget=FakeBudget(),
    )
    # Premise: two batches, the union cap kept only the blocker, and
    # verify refuted it — so the review returns no comments.
    assert calls == {"review": 2, "verify": 1}
    assert out == []
    # The cut survivor must still mark this review as not clean.
    assert pr["rejected_findings"] == [
        {"title": "A-major", "reason": "over_max_comments"}
    ]


def test_per_file_verify_splits_budget_equally_with_batches(monkeypatch):
    """Regression #1825: with verification on, the batches and the verify
    pass must split the review budget into the same batches+1 shares, so
    the per-RPC caps sum to the budget instead of over-allocating it."""
    payload = json.dumps(
        [
            {
                "path": "a.py",
                "line": 10,
                "severity": "major",
                "category": "correctness",
                "title": "Bug",
                "body": "b",
                "confidence": 0.9,
            }
        ]
    )
    verdicts = '[{"index": 0, "verdict": "confirmed", "evidence": "real"}]'

    def _fresh_chat():
        responses = iter([payload, payload, verdicts])

        def fake_chat(messages, settings, prompt_version, **kwargs):
            return next(responses)

        return fake_chat

    monkeypatch.setattr(
        reviewer, "_group_files_for_review", lambda files: [[files[0]], [files[1]]]
    )
    pr = _pr()
    pr["files"] = [
        {"path": "a.py", "patch": "@@ -9 +10 @@\n+x"},
        {"path": "b.py", "patch": "@@ -9 +10 @@\n+y"},
    ]
    shares = []

    class FakeBudget:
        def for_batch(self, n):
            shares.append(n)
            return f"share-{n}"

    monkeypatch.setattr(reviewer, "chat", _fresh_chat())
    reviewer.review_pr(
        pr, _settings(verify=True, pass_mode="per_file"), budget=FakeBudget()
    )
    # 2 batches + the verify pass, all on the same 3-way split.
    assert shares == [3, 3]

    # Verify off: the batches split the whole budget; the verify share is
    # computed but unused, and matches the batch split.
    shares.clear()
    monkeypatch.setattr(reviewer, "chat", _fresh_chat())
    reviewer.review_pr(
        pr, _settings(verify=False, pass_mode="per_file"), budget=FakeBudget()
    )
    assert shares[0] == 2


def test_per_file_v15_walkthrough_aggregates_all_batches_340(monkeypatch):
    """Regression #340: _parse_versioned wrote summary/effort/merge_risk
    onto the shared pr dict with first-wins semantics, so in per-file
    mode batch 1's envelope permanently won and the worker posted a
    subset summary/effort/risk as the whole-PR walkthrough. Batch extras
    must now be parsed against a scratch copy and aggregated across all
    batches (summaries joined, effort maxed, merge_risk highest)."""
    responses = iter(
        [
            json.dumps(
                {
                    "summary": "Only explains batch 1 files.",
                    "effort": 1,
                    "merge_risk": "low",
                    "findings": [],
                }
            ),
            json.dumps(
                {
                    "summary": "Batch 2 adds the parser.",
                    "effort": 3,
                    "merge_risk": "high",
                    "findings": [],
                }
            ),
        ]
    )
    calls = {"n": 0}

    def fake_chat(*a, **k):
        calls["n"] += 1
        return next(responses)

    monkeypatch.setattr(
        reviewer, "_group_files_for_review", lambda files: [[files[0]], [files[1]]]
    )
    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    pr["files"] = [
        {"path": "a.py", "patch": "@@ -9 +10 @@\n+x"},
        {"path": "b.py", "patch": "@@ -9 +10 @@\n+y"},
    ]
    reviewer.review_pr(pr, _settings(prompt_version="v15", pass_mode="per_file"))
    assert calls["n"] == 2
    assert "Only explains batch 1 files." in pr["summary"]
    assert "Batch 2 adds the parser." in pr["summary"]
    assert pr["effort"] == 3
    assert pr["merge_risk"] == "high"


@pytest.mark.parametrize("confidence", [5, "9", 1.01, -0.01, "-1", 10])
def test_to_comment_rejects_out_of_range_confidence_509(confidence):
    """Regression #509: confidence > 1 was clamped UP to 1.0 (a 0-10
    scale value 5 passed every nit/style gate as manufactured
    certainty). Anything outside [0, 1] is rejected like non-finite
    values."""
    assert (
        reviewer.to_comment(
            {
                "path": "a.py",
                "line": 1,
                "severity": "nit",
                "category": "style",
                "title": "t",
                "body": "b",
                "confidence": confidence,
                "suggestion": "x",
            }
        )
        is None
    )


def test_to_comment_drops_contentless_finding_with_whitespace_suggestion_2629():
    """Regression #2629: a blank title/body finding whose only content
    is a whitespace-only suggestion must be dropped, not kept alive to
    post a bare header after the emitter drops the suggestion."""
    c = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 1,
            "severity": "blocker",
            "category": "correctness",
            "title": "",
            "body": "",
            "confidence": 0.99,
            "suggestion": "   ",
        }
    )
    assert c is None


def test_to_comment_keeps_indented_nonblank_suggestion_2629():
    """Whitespace-only normalization must not strip meaningful leading
    indentation from a real replacement."""
    c = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 1,
            "severity": "major",
            "title": "T",
            "body": "B",
            "confidence": 0.9,
            "suggestion": "    return x",
        }
    )
    assert c is not None
    assert c.suggestion == "    return x"


@pytest.mark.parametrize("pass_mode", ["single", "per_file", "experts"])
def test_verify_skipped_without_budget_sets_flag_and_logs(
    monkeypatch, caplog, pass_mode
):
    """Regression #150 (no-budget arm): verify=True with budget=None must
    flag + log that verification never ran, in every mode that can
    produce findings — 'verified clean' must be distinguishable from
    'verification never ran'."""
    import logging

    payload = json.dumps(
        [
            {
                "path": "a.py",
                "line": 10,
                "severity": "major",
                "category": "correctness",
                "title": "Bug",
                "body": "b",
                "confidence": 0.9,
            }
        ]
    )
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: payload)
    pr = _pr()
    pr["files"] = [{"path": "a.py", "patch": "@@ -9 +10 @@\n+x"}]
    if pass_mode == "experts":
        kw = dict(pass_mode="experts")
    elif pass_mode == "per_file":
        kw = dict(pass_mode="per_file")
    else:
        kw = {}
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        out = reviewer.review_pr(pr, _settings(verify=True, **kw), budget=None)
    assert [c.title for c in out] == ["Bug"]
    assert pr.get("verify_skipped") is True
    assert "verification skipped" in caplog.text and "no budget" in caplog.text


@pytest.mark.parametrize("pass_mode", ["single", "per_file"])
def test_verify_not_requested_no_flag_no_log(monkeypatch, caplog, pass_mode):
    """Control for #150: verify=False (default) sets no flag and logs
    nothing about verification, with or without a budget."""
    import logging

    payload = json.dumps(
        [
            {
                "path": "a.py",
                "line": 10,
                "severity": "major",
                "category": "correctness",
                "title": "Bug",
                "body": "b",
                "confidence": 0.9,
            }
        ]
    )
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: payload)
    pr = _pr()
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        out = reviewer.review_pr(pr, _settings(pass_mode=pass_mode), budget=None)
    assert [c.title for c in out] == ["Bug"]
    assert not pr.get("verify_skipped")
    assert "verification skipped" not in caplog.text


def test_maybe_verify_empty_comments_never_flagged_skipped(caplog):
    """Regression for Pascal review on PR#1754: with verify=True,
    budget=None and NO comments, _maybe_verify must be a no-op —
    no verify_skipped flag, no 'returning unverified findings'
    warning (a clean result is not 'unverified findings')."""
    import logging

    pr = _pr()
    pr["files"] = [{"path": "a.py", "patch": "@@ -1 +1 @@\n+x"}]
    with caplog.at_level(logging.WARNING, logger=reviewer.logger.name):
        out = reviewer._maybe_verify([], pr, _settings(verify=True), None)
    assert out == []
    assert "verify_skipped" not in pr
    assert not any("unverified" in r.message for r in caplog.records)


def test_group_files_byte_estimate_and_overhead_reserve():
    """Regression #161: token estimate uses UTF-8 byte length and
    every batch reserves PROMPT_OVERHEAD_TOKENS. 8000 CJK chars
    (24000 bytes -> 6000 tokens) must not batch with a second such
    file under an 8000-token budget (content budget 6000), whereas
    the old char//4 estimate (2000) grouped them. ASCII grouping is
    unchanged apart from the reserve."""
    from engine.reviewer import (
        PROMPT_OVERHEAD_TOKENS,
        _estimate_tokens,
        _group_files_for_review,
    )

    assert _estimate_tokens("漢" * 8000) == 6000
    assert _estimate_tokens("a" * 8000) == 2000  # ASCII unchanged
    files = [{"path": f"f{i}.py", "patch": "漢" * 8000} for i in range(5)]
    batches = _group_files_for_review(
        files, max_files_per_call=5, max_tokens_per_call=8000
    )
    assert [len(b) for b in batches] == [1, 1, 1, 1, 1]
    # Reserve: two 13000-char ASCII files (3250 tokens each) exceed
    # the 6000 content budget together (6500) -> separate batches,
    # though under the old unreserved 8000 budget they grouped.
    files = [{"path": f"g{i}.py", "patch": "a" * 13000} for i in range(2)]
    batches = _group_files_for_review(
        files, max_files_per_call=5, max_tokens_per_call=8000
    )
    assert [len(b) for b in batches] == [1, 1]
    # Control: small ASCII files still group.
    files = [{"path": f"s{i}.py", "patch": "a" * 100} for i in range(3)]
    batches = _group_files_for_review(
        files, max_files_per_call=5, max_tokens_per_call=8000
    )
    assert [len(b) for b in batches] == [3]
    assert PROMPT_OVERHEAD_TOKENS > 0


def test_parse_findings_v8_mismatched_quote_debug_logged_not_joined(caplog):
    """Regression #159: v8 accepted mismatched-quote findings but
    the promised warning was a dead ``pass`` — nothing logged, and
    the joined source_text was built only for the discarded check.
    Mismatch now logs at debug; matching quotes stay silent; the
    finding is accepted either way (v8 permissive contract)."""
    import logging

    pr = {"files": [{"patch": "@@ -1 +1 @@\n+actual line", "context": "ctx"}]}
    with caplog.at_level(logging.DEBUG, logger=reviewer.logger.name):
        out = reviewer.parse_findings_v8(
            '[{"evidence_quote": "not in source"}, {"evidence_quote": "actual line"}]',
            pr,
        )
    assert len(out) == 2  # both accepted (permissive), pinned
    debug = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(debug) == 1  # only the mismatched quote


def test_parse_findings_v8_skips_source_join_when_debug_disabled(monkeypatch):
    """Regression #2261: under the default INFO level (or when no
    finding carries an evidence_quote) parse_findings_v8 must not
    concatenate or scan every patch/context purely for the debug log."""
    touched = []

    class TrackingFile(dict):
        def get(self, key, default=None):
            touched.append(key)
            return super().get(key, default)

    # DEBUG disabled: files are never read for the diagnostic.
    monkeypatch.setattr(reviewer.logger, "isEnabledFor", lambda level: False)
    pr = {"files": [TrackingFile(patch="actual line", context="ctx")]}
    out = reviewer.parse_findings_v8(
        '[{"evidence_quote": "missing"}, {"path": "a.py"}]', pr
    )
    assert out == [{"evidence_quote": "missing"}, {"path": "a.py"}]
    assert touched == []

    # DEBUG enabled but no finding carries a quote: still lazy.
    monkeypatch.setattr(reviewer.logger, "isEnabledFor", lambda level: True)
    out = reviewer.parse_findings_v8('[{"path": "a.py"}]', pr)
    assert out == [{"path": "a.py"}]
    assert touched == []


def test_parse_findings_v8_no_files_no_join_crash(caplog):
    """#159 arm: v8 with absent/empty files accepts findings and
    logs nothing (no source to quote-check against). The finding
    carries an evidence_quote so the no-source path actually runs
    the quote guard (Pascal, PR #1765): without it the test would
    pass even if the `source_text is not None` guard were removed
    and the code crashed on `ev not in None`."""
    import logging

    finding = '[{"path": "a.py", "line": 1, "evidence_quote": "some code"}]'
    with caplog.at_level(logging.DEBUG, logger=reviewer.logger.name):
        out = reviewer.parse_findings_v8(finding, {"files": []})
    assert out == [{"path": "a.py", "line": 1, "evidence_quote": "some code"}]
    assert [r for r in caplog.records if r.levelno == logging.DEBUG] == []


@pytest.mark.parametrize("parser_name", ["parse_findings_v7", "parse_findings_v8"])
@pytest.mark.parametrize(
    "bad_entry",
    [
        {"filename": "a.py", "patch": 123},
        {"filename": "a.py", "context": ["x"]},
    ],
)
def test_parse_findings_ignores_non_string_patch_and_context(parser_name, bad_entry):
    """Regression #1916: non-string patch/context entries must be
    skipped when building source blobs, not crash the join after the
    billed call."""
    parser = getattr(reviewer, parser_name)
    finding = {
        "path": "a.py",
        "line": 1,
        "severity": "major",
        "category": "correctness",
        "title": "t",
        "body": "b",
        "confidence": 0.9,
        "evidence_quote": "real line",
    }
    text = json.dumps([finding])
    pr = {
        "files": [
            bad_entry,
            {"filename": "b.py", "patch": "real line"},
        ]
    }
    assert parser(text, pr) == [finding]


def test_estimate_tokens_lone_surrogate_never_raises_1799():
    """Regression #1799: a lone surrogate in patch/context must not
    crash per-file grouping with UnicodeEncodeError."""
    from engine.reviewer import _estimate_tokens, _group_files_for_review

    bad = "+x = '\ud800'"
    assert _estimate_tokens(bad) >= 0
    files = [{"filename": "a.py", "patch": bad}]
    assert _group_files_for_review(files) == [files]


def test_verify_prompt_build_failure_fails_open_1312(monkeypatch, caplog):
    """Regression #1312: a failure while building the verify prompt
    (TypeError/RecursionError from json.dumps) sat outside the fail-open
    try and crashed the whole review. It must flag verify_failed and
    return the unverified findings without calling chat."""

    def chat_must_not_run(*a, **k):
        raise AssertionError("chat must not be called when prompt build fails")

    monkeypatch.setattr(reviewer, "chat", chat_must_not_run)
    comment = Comment(
        path="a.py",
        line=1,
        severity="major",
        category="correctness",
        title="t",
        body="b",
        confidence=0.9,
    )
    deep: dict = {}
    cur = deep
    for _ in range(3000):
        cur["n"] = {}
        cur = cur["n"]
    # The builder on main already normalises hostile Comment fields, so real
    # inputs must reach the verifier without crashing the review...
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: "not a verdict list")
    for body in ({1, 2}, deep):
        bad = dataclasses.replace(comment, body=body)
        pr = {"title": "t", "files": []}
        assert reviewer._apply_verification(
            [bad], pr, _settings(verify=True), object()
        ) == [bad]
    assert "verify prompt build failed" not in caplog.text

    # ...and any error the builder does raise still fails open.
    monkeypatch.setattr(reviewer, "chat", chat_must_not_run)
    for error in (TypeError("unserializable"), RecursionError("too deep")):

        def boom(*a, _error=error, **k):
            raise _error

        monkeypatch.setattr(reviewer, "build_verify_messages", boom)
        pr = {"title": "t", "files": []}
        out = reviewer._apply_verification(
            [comment], pr, _settings(verify=True), object()
        )
        assert out == [comment]
        assert pr["verify_failed"] is True
    assert "verify prompt build failed" in caplog.text


def test_files_none_tolerated_everywhere(monkeypatch):
    """Regression #163: a JSONL record with "files": null crashed
    review entry points (pr.get("files", []) returns None when the
    key is present) and _group_files_for_review(None). All modes
    return [] without calling chat; parsers accept files=None."""
    chats = []
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: chats.append(a) or "[]")
    pr = {"title": "t", "body": "b", "files": None}
    for mode in ("single", "experts", "per_file"):
        out = reviewer.review_pr(pr, _settings(pass_mode=mode, verify=True))
        assert out == [], mode
    # experts/per_file short-circuit on empty files without a model
    # call; single mode reviews an empty payload (files=[] parity).
    assert len(chats) <= 1
    assert reviewer._group_files_for_review(None) == []
    assert reviewer.parse_findings_v8('[{"x": 1}]', {"files": None}) == [{"x": 1}]
    assert (
        reviewer.parse_findings_v7(
            '[{"path": "a.py", "line": 1, "evidence_quote": "x"}]', {"files": None}
        )
        == []
    )


def test_files_junk_entries_skipped_everywhere_163():
    """Regression #163 (Pascal #1769): non-dict entries in files are
    skipped, never crash — v7 context access and v8 blob loops."""
    junk = [None, "junk", 42, {"patch": "x = 1", "context": "y = 2"}]
    assert reviewer.parse_findings_v7(
        '[{"evidence_quote": "x = 1"}]', {"files": junk}
    ) == [{"evidence_quote": "x = 1"}]
    assert reviewer.parse_findings_v8('[{"x": 1}]', {"files": junk}) == [{"x": 1}]
    assert reviewer._group_files_for_review(junk) == [[junk[-1]]]


def test_malformed_file_entries_never_crash_prompt_or_grouping_722():
    """Regression #722: non-dict entries, non-string patch/context values
    and a missing path must not crash payload building, per-file grouping
    or the prompt builders (one bad entry shouldn't sink every pass)."""
    from engine.prompt import build_payload_files, build_messages_expert
    from engine.prompt import EXPERT_SYSTEMS
    from engine.reviewer import _group_files_for_review

    assert build_payload_files(["junk"]) == []
    assert _group_files_for_review(["junk"]) == []
    assert _group_files_for_review([{"patch": 123}]) == []
    assert _group_files_for_review([None, "junk", {"patch": 123}]) == []
    # Non-string context is ignored for sizing and dropped from the payload.
    mixed = [{"filename": "a.py", "patch": "x = 1", "context": 123}]
    assert _group_files_for_review(mixed) == [[{**mixed[0], "context": ""}]]
    assert build_payload_files(mixed)[0]["path"] == "a.py"
    assert "source_context" not in build_payload_files(mixed)[0]
    # Missing path/filename is dropped rather than emitting path: None.
    assert build_payload_files([{"patch": "@@ -1 +1 @@\n+x"}]) == []
    # Experts-mode prompt assembly tolerates all of the above shapes.
    category = next(iter(EXPERT_SYSTEMS))
    for files in (["junk"], [{"patch": 123}], mixed, [{"patch": "@@ -1 +1 @@\n+x"}]):
        messages = build_messages_expert("t", "b", files, category)
        assert messages


def test_review_files_batch_tolerates_files_none_163(monkeypatch):
    """Pascal #1769: _review_files_batch must tolerate files=None
    like every other entry site (files or [])."""
    captured = []

    def fake_chat(*a, **k):
        captured.append(a)
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    out = reviewer._review_files_batch(
        {"title": "t", "body": "b", "files": None}, None, _settings(), budget=None
    )
    assert out == []


def test_group_files_docstring_threshold_1817():
    """Regression #1817: docstring must name the real threshold —
    tokens over patch+context > max_tokens_per_call - PROMPT_OVERHEAD_TOKENS."""
    doc = reviewer._group_files_for_review.__doc__ or ""
    assert "patch > max_tokens_per_call" not in doc
    assert "max_tokens_per_call - PROMPT_OVERHEAD_TOKENS" in " ".join(doc.split())
    assert "patch + context" in " ".join(doc.split())


def _four_file_pr():
    pr = _pr()
    pr["files"] = [
        {"path": "a.py", "patch": "@@ -9 +10 @@\n+x"},
        {"path": "b.py", "patch": "@@ -19 +20 @@\n+y"},
        {"path": "c.py", "patch": "@@ -29 +30 @@\n+z"},
        {"path": "d.py", "patch": "@@ -39 +40 @@\n+w"},
    ]
    return pr


def test_per_file_one_batch_failure_keeps_earlier_findings_1311(monkeypatch, caplog):
    """Regression #1311: one batch's provider failure propagated and
    discarded findings from batches that had already succeeded. The
    surviving findings must be returned and the failed batch logged."""
    calls = {"n": 0}

    def fake_chat(messages, settings, prompt_version, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return json.dumps(
                [
                    {
                        "path": "b.py",
                        "line": 20,
                        "severity": "major",
                        "category": "correctness",
                        "title": "B-found",
                        "body": "b",
                        "confidence": 0.9,
                    }
                ]
            )
        raise RuntimeError("provider down")

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _four_file_pr()
    assert len(reviewer._group_files_for_review(pr["files"])) == 2
    out = reviewer.review_pr(pr, _settings(pass_mode="per_file"))
    assert calls["n"] == 2
    assert [c.title for c in out] == ["B-found"]
    assert "per-file batch failed" in caplog.text
    assert "RuntimeError" in caplog.text


def test_per_file_failed_batch_files_are_unread_3109(monkeypatch):
    """A failed batch was never reviewed and must block a clean approval.

    Batches run on a bounded pool (#1309), so pick the failing batch by
    its content rather than by call order: whichever thread runs first,
    the batch holding c.py/d.py is the one that fails."""
    calls = {"n": 0}

    def fake_chat(messages, *a, **k):
        calls["n"] += 1
        text = "\n".join(str(m.get("content", "")) for m in messages)
        if "c.py" in text or "d.py" in text:
            raise RuntimeError("provider down")
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _four_file_pr()
    assert reviewer.review_pr(pr, _settings(pass_mode="per_file")) == []
    assert calls["n"] == 2
    assert pr["unread_files"] == ["c.py", "d.py"]


def test_per_file_all_batches_failed_propagates_first_failure_1311(monkeypatch):
    """All batches failing must propagate the first failure — never a
    false-clean empty review."""
    calls = {"n": 0}

    def fake_chat(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("first down")
        raise ValueError("second down")

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    with pytest.raises(RuntimeError, match="first down"):
        reviewer.review_pr(_four_file_pr(), _settings(pass_mode="per_file"))
    assert calls["n"] == 2


def test_per_file_spend_unsettled_propagates_immediately_1311(monkeypatch):
    """Spend-integrity failures must not be swallowed by batch isolation
    nor allow later batches to spend."""
    calls = {"n": 0}

    def fake_chat(*a, **k):
        calls["n"] += 1
        raise reviewer.SpendAttemptUnsettled("uncertain spend")

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    with pytest.raises(reviewer.SpendAttemptUnsettled, match="uncertain spend"):
        reviewer.review_pr(_four_file_pr(), _settings(pass_mode="per_file"))
    assert calls["n"] == 1


def test_parse_versioned_v15_fallback_scopes_v8_to_batch(monkeypatch):
    """Regression #1805: a v15/v16 batch parse whose findings shape is
    unusable runs the v8 fallback over the batch's own files, never the
    whole PR source (#944 residual)."""
    seen = []
    original = reviewer.parse_findings_v8

    def tracking(text, pr):
        seen.append(len(pr.get("files") or []))
        return original(text, pr)

    monkeypatch.setattr(reviewer, "parse_findings_v8", tracking)
    pr = {
        "title": "t",
        "files": [
            {"path": f"f{i}.py", "patch": "@@ -1 +1 @@\n+x\n"} for i in range(10)
        ],
    }
    reviewer._parse_versioned("v15", "[]", pr, files_override=pr["files"][:1])
    assert seen == [1]


def test_to_comment_finding_field_aliases_filename_and_file_path():
    """#1607: model finding dicts using filename/file_path instead of path
    must not be dropped to a false-clean; a non-string path must not shadow
    a valid filename."""
    c = reviewer.to_comment(
        {
            "filename": "src/a.py",
            "line": 2,
            "severity": "major",
            "confidence": 0.9,
            "title": "t",
            "body": "b",
        }
    )
    assert c is not None and c.path == "src/a.py" and c.line == 2
    c2 = reviewer.to_comment(
        {
            "file_path": "src/b.py",
            "line": 3,
            "confidence": 0.9,
            "title": "t",
            "body": "b",
        }
    )
    assert c2 is not None and c2.path == "src/b.py"
    # Non-string path must not shadow a valid filename.
    c3 = reviewer.to_comment(
        {
            "path": 123,
            "filename": "src/c.py",
            "line": 4,
            "confidence": 0.9,
            "title": "t",
            "body": "b",
        }
    )
    assert c3 is not None and c3.path == "src/c.py"
    # Whitespace-only path falls through to a valid filename.
    c4 = reviewer.to_comment(
        {
            "path": "   ",
            "filename": "src/d.py",
            "line": 4,
            "confidence": 0.9,
            "title": "t",
            "body": "b",
        }
    )
    assert c4 is not None and c4.path == "src/d.py"


def test_to_comment_finding_field_alias_line_number():
    """#1607: line_number is used only when `line` is absent; a present
    `line` wins (including 0)."""
    c = reviewer.to_comment(
        {
            "path": "src/a.py",
            "line_number": 7,
            "confidence": 0.9,
            "title": "t",
            "body": "b",
        }
    )
    assert c is not None and c.line == 7
    c2 = reviewer.to_comment(
        {
            "path": "src/a.py",
            "line": 0,
            "line_number": 7,
            "confidence": 0.9,
            "title": "t",
            "body": "b",
        }
    )
    assert c2 is not None and c2.line == 0


def test_to_comment_keeps_suggestion_only_and_drops_reasoning_only_findings():
    """#1605 review + #2180: keep a suggestion-only finding, but a
    reasoning-only finding posts only the bare header because the emitter
    never renders reasoning, so drop it at the producer."""
    c = reviewer.to_comment(
        {"path": "a.py", "line": 10, "confidence": 0.9, "suggestion": "return None"}
    )
    assert c is not None and c.suggestion == "return None"
    c2 = reviewer.to_comment(
        {"path": "a.py", "line": 10, "confidence": 0.9, "reasoning": "why"}
    )
    assert c2 is None
    # Truly contentless still drops.
    assert (
        reviewer.to_comment(
            {"path": "a.py", "line": 10, "confidence": 0.9, "title": " ", "body": " "}
        )
        is None
    )


def test_dedupe_comments_is_severity_first_not_confidence_only():
    """#1606: per-file mode unions batches through _dedupe_comments; a
    confident minor must not silently replace a same-line blocker."""
    from engine.schema import Comment
    from engine.reviewer import _dedupe_comments

    minor = Comment("src/a.py", 5, "minor", "style", "minor wording", "b", 0.99)
    blocker = Comment("src/a.py", 5, "blocker", "correctness", "real bug", "b", 0.80)
    for pair in ([minor, blocker], [blocker, minor]):
        kept = _dedupe_comments(pair)
        assert kept == [blocker], kept
        assert kept[0].severity == "blocker"


def test_dedupe_comments_tie_on_severity_keeps_more_confident():
    """Same severity still prefers higher confidence; tie keeps the first."""
    from engine.schema import Comment
    from engine.reviewer import _dedupe_comments

    low = Comment("src/a.py", 5, "major", "correctness", "t", "b", 0.60)
    high = Comment("src/a.py", 5, "major", "correctness", "t", "b", 0.90)
    assert _dedupe_comments([low, high]) == [high]
    assert _dedupe_comments([high, low]) == [high]


def test_dedupe_comments_collapses_cross_batch_near_duplicates_724():
    """Regression #724: per-file mode union deduped only by exact
    (path, line), so ±3-line near-duplicates and same-file identical-title
    findings from different batches survived where gate.dedupe collapses
    them. Identical titles in DIFFERENT files stay distinct (#154)."""
    from engine.schema import Comment
    from engine.reviewer import _dedupe_comments

    near = [
        Comment("src/a.py", 10, "major", "correctness", "null check", "b", 0.9),
        Comment("src/a.py", 12, "minor", "correctness", "off by one", "b", 0.8),
    ]
    assert [c.line for c in _dedupe_comments(near)] == [10]
    same_title = [
        Comment("src/a.py", 10, "major", "correctness", "Null  check", "b", 0.9),
        Comment("src/a.py", 50, "major", "correctness", "null check", "b", 0.8),
    ]
    assert [c.line for c in _dedupe_comments(same_title)] == [10]
    across_files = [
        Comment("src/a.py", 10, "major", "correctness", "Add tests", "b", 0.9),
        Comment("src/b.py", 20, "major", "correctness", "Add tests", "b", 0.8),
    ]
    assert sorted(c.path for c in _dedupe_comments(across_files)) == [
        "src/a.py",
        "src/b.py",
    ]


@pytest.mark.parametrize(
    "effort, kept", [(0, False), (1, True), (2, True), (5, True), (6, False)]
)
def test_parse_review_v15_effort_boundaries_435(effort, kept):
    """Regression #435: v15 effort boundaries 1 and 5 must be kept;
    0 and 6 are dropped."""
    text = json.dumps({"summary": "s", "effort": effort, "findings": []})
    _summary, _raw, extras = reviewer.parse_review_v15(text, _pr())
    assert ("effort" in extras) is kept
    if kept:
        assert extras["effort"] == effort


def test_duplicate_json_keys_are_first_wins():
    """#1608: duplicate keys in model output must not silently erase the
    first (real) value — last-wins turned a blocker-bearing v15 envelope
    into findings=[] (false-clean APPROVE)."""
    text = (
        '{"summary": "ok", '
        '"findings": [{"path": "a.py", "line": 1, "confidence": 0.99}], '
        '"findings": []}'
    )
    summary, raw, _extras = reviewer.parse_review_v15(text, _pr())
    assert summary == "ok"
    assert raw == [{"path": "a.py", "line": 1, "confidence": 0.99}]

    dup_finding = (
        '[{"path": "a.py", "line": 2, "line": 999, '
        '"severity": "blocker", "severity": "nit", "confidence": 0.6}]'
    )
    assert reviewer.parse_findings(dup_finding) == [
        {
            "path": "a.py",
            "line": 2,
            "severity": "blocker",
            "confidence": 0.6,
        }
    ]
    assert reviewer.parse_findings_v8(dup_finding, _pr()) == [
        {
            "path": "a.py",
            "line": 2,
            "severity": "blocker",
            "confidence": 0.6,
        }
    ]
    assert reviewer.parse_findings_v7(dup_finding, _pr()) == []


def test_parse_findings_v7_rejects_quote_spanning_blob_seam_1506():
    """Regression #1506: evidence_quote was checked against the joined
    source text, so a fabricated quote stitching two blobs passed."""
    import json

    def finding(ev):
        return [{"path": "a.py", "line": 1, "confidence": 0.9, "evidence_quote": ev}]

    pr = {
        "files": [
            {"patch": "@@ lineA-tail", "context": "lineB-head"},
            {"patch": "patchC", "context": "ctxD"},
        ]
    }
    seam = reviewer.parse_findings_v7(json.dumps(finding("lineB-head\npatchC")), pr)
    assert seam == []
    real = reviewer.parse_findings_v7(json.dumps(finding("lineA-tail")), pr)
    assert [d["evidence_quote"] for d in real] == ["lineA-tail"]


def test_expert_categories_dedupes_duplicate_specialists_1538(monkeypatch):
    """Regression #1538: duplicate specialists passed the <2 fallback and
    pass-counted quorum, billed duplicate identical passes, then the
    distinct-expert agreement gate dropped everything into a false-clean
    []. Dedupe collapses them and takes the distinct-specialist trio."""
    settings = _settings(pass_mode="experts", min_confidence=0.7)
    object.__setattr__(settings, "expert_categories", ("correctness", "correctness"))
    assert reviewer._expert_categories(settings) == [
        "correctness",
        "security",
        "performance",
    ]
    systems = []

    def fake_chat(messages, settings, prompt_version, **kwargs):
        system = messages[0]["content"]
        systems.append(system)
        if "specializing in CORRECTNESS" in system:
            return _finding(10, "same bug", 0.9)
        if "specializing in SECURITY" in system:
            return _finding(10, "same bug", 0.8)
        return "[]"

    monkeypatch.setattr(reviewer, "chat", fake_chat)
    out = reviewer.review_pr(_expert_pr(), settings)
    assert [(c.title, c.expert_origin) for c in out] == [("same bug", "correctness")]
    assert len(systems) == 3
    assert sum("specializing in CORRECTNESS" in s for s in systems) == 1


def test_parsers_skip_non_dict_entries_429():
    """Regression #429: junk entries in the model's findings array must
    be skipped by parse_findings, parse_findings_v8 and the v15 envelope,
    not crash with AttributeError on dict.get."""
    good = {"path": "a.py", "line": 1, "confidence": 0.9}
    text = '[{"path": "a.py", "line": 1, "confidence": 0.9}, "junk", 42, null, []]'
    assert reviewer.parse_findings(text) == [good]
    assert reviewer.parse_findings_v8(text, _pr()) == [good]
    summary, raw, extras = reviewer.parse_review_v15(
        '{"summary": "s", "findings": ' + text + "}", _pr()
    )
    assert summary == "s"
    assert raw == [good]
    assert extras == {}
    # The v15 fallback path (non-list findings) uses parse_findings_v8.
    summary, raw, _ = reviewer.parse_review_v15(
        '{"summary": "s", "findings": "bad"}', _pr()
    )
    assert summary == "s" and raw == []


def test_per_file_batch_failure_is_isolated_339(monkeypatch, caplog):
    """Regression #339: review_pr_per_file had no per-batch isolation —
    one failing batch propagated and discarded findings from batches that
    had already succeeded. Mirror experts mode: re-raise
    SpendAttemptUnsettled immediately, log+collect other batch failures,
    raise the first failure only when every batch failed, else return the
    deduped union of the successful batches."""
    import logging

    from engine.budget import SpendAttemptUnsettled

    payload = json.dumps(
        [
            {
                "path": "a.py",
                "line": 10,
                "severity": "major",
                "category": "correctness",
                "title": "BugFromBatch1",
                "body": "b",
                "confidence": 0.9,
            }
        ]
    )
    calls = {"n": 0}

    def fake_chat(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return payload
        raise RuntimeError("provider 400 on batch2")

    monkeypatch.setattr(
        reviewer, "_group_files_for_review", lambda files: [[files[0]], [files[1]]]
    )
    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    pr["files"] = [
        {"path": "a.py", "patch": "@@ -9 +10 @@\n+x"},
        {"path": "b.py", "patch": "@@ -9 +10 @@\n+y"},
    ]
    with caplog.at_level(logging.WARNING, logger="engine.reviewer"):
        out = reviewer.review_pr(pr, _settings(pass_mode="per_file"))
    assert [c.title for c in out] == ["BugFromBatch1"]
    assert "batch" in caplog.text and "failed" in caplog.text

    # Every batch failing still surfaces the first failure.
    def always_fail(*a, **k):
        raise RuntimeError("provider 400 on every batch")

    monkeypatch.setattr(reviewer, "chat", always_fail)
    with pytest.raises(RuntimeError, match="provider 400 on every batch"):
        reviewer.review_pr(pr, _settings(pass_mode="per_file"))

    # Spend-integrity failures propagate immediately even when another
    # batch succeeded.
    calls["n"] = 0

    def unsettled_second(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return payload
        raise SpendAttemptUnsettled("request may have been accepted")

    monkeypatch.setattr(reviewer, "chat", unsettled_second)
    with pytest.raises(SpendAttemptUnsettled, match="may have been accepted"):
        reviewer.review_pr(pr, _settings(pass_mode="per_file"))


@pytest.mark.parametrize("fail_on", [1, 2])
def test_per_file_re_raises_spend_breach_3120(monkeypatch, fail_on):
    """Regression #3120: per-file run_batch only re-raised SpendAttemptUnsettled.
    A terminal SpendBreachError from one batch's settlement fell into the generic
    except arm and was merely collected in failures; so a review with one breaching
    batch plus one successful batch returned the successful findings instead of
    propagating the breach. Mirror the experts fix (#668): both spend-integrity
    failures propagate immediately."""
    from engine.budget import SpendBreachError

    payload = json.dumps(
        [
            {
                "path": "a.py",
                "line": 10,
                "severity": "major",
                "category": "correctness",
                "title": "BugFromBatch1",
                "body": "b",
                "confidence": 0.9,
            }
        ]
    )
    calls = {"n": 0}

    def fake_chat(messages, settings, prompt_version, **kwargs):
        calls["n"] += 1
        if calls["n"] == fail_on:
            raise SpendBreachError("settlement committed a breach")
        return payload

    monkeypatch.setattr(
        reviewer, "_group_files_for_review", lambda files: [[files[0]], [files[1]]]
    )
    monkeypatch.setattr(reviewer, "chat", fake_chat)
    pr = _pr()
    pr["files"] = [
        {"path": "a.py", "patch": "@@ -9 +10 @@\n+x"},
        {"path": "b.py", "patch": "@@ -9 +10 @@\n+y"},
    ]
    with pytest.raises(SpendBreachError):
        reviewer.review_pr(pr, _settings(pass_mode="per_file", verify=False))
    # Batches run at the same time (#1309): those already sent finish.
    assert fail_on <= calls["n"] <= 2


@pytest.mark.parametrize(
    "suggestion",
    ["x=1\nrm -rf important", "x=1\ry=2", "x=1\r\ny=2", "a\nb\nc"],
)
def test_to_comment_drops_multiline_suggestions_298(suggestion):
    """Regression #298: suggestions are a single-added-line replacement
    contract, but only length and ``` were rejected — internal newlines
    passed through, then the local --fix applier silently skipped them and
    GitHub rendered broken multi-line blocks. Drop them at the boundary."""
    c = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 1,
            "confidence": 0.9,
            "title": "t",
            "body": "b",
            "suggestion": suggestion,
        }
    )
    assert c is not None and c.suggestion == ""
    # Control: a single-line suggestion (including leading indentation
    # and surrounding newlines) is still kept.
    ok = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 1,
            "confidence": 0.9,
            "suggestion": "\n    return x\n",
        }
    )
    assert ok is not None and ok.suggestion == "    return x"


def test_to_comment_drops_blank_finding_with_whitespace_suggestion_2629():
    """Regression #2629: a whitespace-only suggestion must not keep a
    blank title/body finding alive to post a bare header."""
    dropped = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 1,
            "severity": "blocker",
            "category": "correctness",
            "title": "",
            "body": "",
            "confidence": 0.99,
            "suggestion": "   \t  ",
        }
    )
    assert dropped is None

    # Non-blank indented suggestion preserves its leading indentation.
    kept = reviewer.to_comment(
        {
            "path": "a.py",
            "line": 1,
            "severity": "major",
            "category": "correctness",
            "title": "Fix indent",
            "body": "",
            "confidence": 0.9,
            "suggestion": "\n    return x\n",
        }
    )
    assert kept is not None
    assert kept.suggestion == "    return x"


def test_findings_cut_by_max_comments_are_recorded_845(monkeypatch):
    """Verification may drop every kept finding; the cut ones must still
    show that this review was not clean."""
    kept, cut = _finding(1, "kept"), _finding(9, "cut", confidence=0.8)
    text = f"[{kept[1:-1]}, {cut[1:-1]}]"
    monkeypatch.setattr(reviewer, "chat", lambda *a, **k: text)
    pr = _pr()
    pr["files"] = [{"filename": "a.py", "patch": "@@ -0,0 +1,9 @@\n" + "+x\n" * 9}]
    pr["files"][0]["patch"] = pr["files"][0]["patch"].rstrip("\n")
    monkeypatch.setattr(reviewer, "_maybe_verify", lambda comments, *a: comments)
    found = reviewer.review_pr(pr, _settings(max_comments=1, prompt_version="v6"))
    assert len(found) == 1
    assert [r["reason"] for r in pr["rejected_findings"]] == ["over_max_comments"]


def test_map_parallel_failure_cancels_passes_that_have_not_started_1309():
    import threading

    started = []
    failed = threading.Event()

    def run(item):
        started.append(item)
        if item == 0:
            failed.set()
            raise RuntimeError("unsettled")
        # Keep the other workers busy until well after the failure.
        assert failed.wait(timeout=5)
        threading.Event().wait(0.2)

    with pytest.raises(RuntimeError, match="unsettled"):
        reviewer._map_parallel(run, range(50))
    # The four first passes, plus at most the one that took over the failed
    # worker before the rest were cancelled.
    assert len(started) <= reviewer._MAX_PARALLEL_PASSES + 1
