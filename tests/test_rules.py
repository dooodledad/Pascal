"""TDD for engine.rules: .pascal/review.toml + .pascal/rules/*.md (issue #14)."""
import pytest

from engine.config import Settings
from engine.rules import (
    MAX_RULES_TOTAL_CHARS,
    RepoConfig,
    effective_settings,
    fetch_repo_rules,
    parse_repo_config,
    parse_rule_file,
    rules_for_files,
)

BASE_SHA = "b" * 40


def _settings(**kw):
    base = dict(base_url="u", api_key="k", model="m", min_confidence=0.7, allow_nits=False)
    base.update(kw)
    return Settings(**base)


def test_parse_repo_config_reads_all_fields():
    config = parse_repo_config(
        """
        min_confidence = 0.85
        allow_nits = true
        skip_paths = ["generated/**", "*.lock"]
        skip_labels = ["skip-review"]
        always_review_labels = ["must-review"]
        max_comments = 5
        unknown_future_key = "ignored"
        """
    )
    assert config == RepoConfig(
        min_confidence=0.85,
        allow_nits=True,
        skip_paths=("generated/**", "*.lock"),
        skip_labels=("skip-review",),
        always_review_labels=("must-review",),
        max_comments=5,
    )


def test_parse_repo_config_context_files_normalized_and_filtered():
    config = parse_repo_config(
        """
        context_files = ["@file:openapi.yaml", "docs/api.md", "../escape.yaml", "/abs.yaml", "openapi.yaml"]
        """
    )
    assert config.context_files == ("openapi.yaml", "docs/api.md")


def test_fetch_repo_rules_fetches_contracts_capped(tmp_path):
    from engine.rules import MAX_CONTRACT_CHARS, fetch_repo_rules

    github = FakeRulesGitHub(files={
        ".pascal/review.toml": 'context_files = ["@file:openapi.yaml", "big.yaml", "missing.yaml"]\n',
        "openapi.yaml": "openapi: 3.0\n",
        "big.yaml": "x" * (MAX_CONTRACT_CHARS + 100),
    })
    _config, _rules, contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    assert contracts[0] == {"source": "openapi.yaml", "text": "openapi: 3.0\n"}
    assert len(contracts[1]["text"]) == MAX_CONTRACT_CHARS - len("openapi: 3.0\n")
    assert sum(len(c["text"]) for c in contracts) <= MAX_CONTRACT_CHARS
    assert all(ref == BASE_SHA for ref in github.refs)


def test_parse_repo_config_linked_repos_validated():
    config = parse_repo_config(
        """
        linked_repos = ["owner/sibling", "bad repo", "noslash", "../escape", "owner/sibling"]
        """
    )
    assert config.linked_repos == ("owner/sibling",)
    # Invalid entries must not evict valid ones from the cap.
    config = parse_repo_config(
        """
        linked_repos = ["bad repo", "noslash", "../escape", "owner/a", "owner/b", "owner/c", "owner/d"]
        """
    )
    assert config.linked_repos == ("owner/a", "owner/b", "owner/c")


def test_parse_repo_config_defaults_on_missing_or_invalid_toml():
    assert parse_repo_config(None) == RepoConfig()
    assert parse_repo_config("") == RepoConfig()
    assert parse_repo_config("min_confidence = [unterminated") == RepoConfig()


def test_parse_repo_config_ignores_invalid_fields_keeps_valid_siblings():
    config = parse_repo_config(
        """
        min_confidence = 1.5
        allow_nits = "yes"
        max_comments = 0
        skip_labels = ["ok", "", 3]
        """
    )
    assert config.min_confidence is None
    assert config.allow_nits is None
    assert config.max_comments is None
    assert config.skip_labels == ("ok",)


def test_parse_repo_config_huge_int_min_confidence_falls_back():
    """Regression #450: a TOML int too large for float() must fall
    back to the default, not raise OverflowError out of the
    validator — and valid siblings must still apply."""
    huge = "min_confidence = 1" + "0" * 309 + "\nallow_nits = true\n"
    config = parse_repo_config(huge)
    assert config.min_confidence is None
    assert config.allow_nits is True
    # Controls: a huge negative int and an infinite float behave the same.
    negative = "min_confidence = -1" + "0" * 309 + "\nallow_nits = true\n"
    config = parse_repo_config(negative)
    assert config.min_confidence is None and config.allow_nits is True
    assert parse_repo_config("min_confidence = inf\n").min_confidence is None


@pytest.mark.parametrize("value", ["true", "0", "-1", "1.5", '"3"'])
def test_parse_repo_config_rejects_non_positive_or_non_int_max_comments(value):
    assert parse_repo_config(f"max_comments = {value}").max_comments is None


def test_effective_settings_overrides_only_set_fields():
    settings = _settings(min_confidence=0.7, allow_nits=False)
    effective = effective_settings(
        settings, RepoConfig(min_confidence=0.9, max_comments=3)
    )
    assert effective.min_confidence == 0.9
    assert effective.max_comments == 3
    assert effective.allow_nits is False  # unchanged: not set in repo config
    assert effective_settings(settings, RepoConfig()) is settings


def test_settings_rejects_invalid_max_comments():
    with pytest.raises(ValueError):
        _settings(max_comments=0)
    with pytest.raises(ValueError):
        _settings(max_comments=True)


def test_parse_rule_file_without_frontmatter_is_all_body():
    rule = parse_rule_file("AGENTS.md", "# Project\nAlways run tests.\n")
    assert rule.text == "# Project\nAlways run tests."
    assert rule.paths == ()
    assert rule.severity is None


def test_parse_rule_file_reads_inline_paths_and_severity():
    rule = parse_rule_file(
        ".pascal/rules/db.md",
        '---\npaths: ["src/db/**", "*.sql"]\nseverity: major\n---\nNever raw SQL.\n',
    )
    assert rule.paths == ("src/db/**", "*.sql")
    assert rule.severity == "major"
    assert rule.text == "Never raw SQL."


def test_parse_rule_file_reads_block_list_paths():
    rule = parse_rule_file(
        ".pascal/rules/x.md",
        "---\npaths:\n  - src/api/**\n  - src/web/**\nseverity: blocker\n---\nAuth first.\n",
    )
    assert rule.paths == ("src/api/**", "src/web/**")
    assert rule.severity == "blocker"


def test_parse_rule_file_drops_invalid_severity_and_unterminated_frontmatter():
    bad = parse_rule_file("r.md", "---\nseverity: CRITICAL\n---\nBody.\n")
    assert bad.severity is None
    unterminated = parse_rule_file("r.md", "---\nseverity: major\nBody without end.\n")
    assert unterminated.severity is None
    assert "Body without end." in unterminated.text


def test_rules_for_files_filters_by_globs_and_keeps_pathless_rules():
    from engine.rules import Rule

    rules = [
        Rule(source="a.md", text="py only", paths=("*.py",)),
        Rule(source="b.md", text="db only", paths=("src/db/**",)),
        Rule(source="c.md", text="always"),
    ]
    files = [{"filename": "src/db/q.sql"}, {"path": "main.py"}]
    assert [r.source for r in rules_for_files(rules, files)] == ["a.md", "b.md", "c.md"]
    assert [r.source for r in rules_for_files(rules, [{"filename": "README.md"}])] == ["c.md"]


class FakeRulesGitHub:
    def __init__(self, files, listing=None, fail_paths=()):
        self.files = files
        self.listing = listing or []
        self.fail_paths = set(fail_paths)
        self.refs = []

    def get_file_contents(self, repo, path, ref, installation_id):
        self.refs.append(ref)
        if path in self.fail_paths:
            raise RuntimeError("boom")
        return self.files.get(path)

    def list_directory(self, repo, path, ref, installation_id):
        self.refs.append(ref)
        assert path == ".pascal/rules"
        return self.listing


def test_fetch_repo_rules_reads_config_rules_and_auto_detected_files():
    github = FakeRulesGitHub(
        files={
            ".pascal/review.toml": "max_comments = 7\n",
            ".pascal/rules/b.md": "---\npaths: [*.py]\n---\nSecond rule.\n",
            ".pascal/rules/a.md": "First rule.\n",
            ".pascal/rules/notes.txt": "not markdown, never listed as .md",
            "AGENTS.md": "Agent guidance.\n",
            "CLAUDE.md": None,
            ".cursorrules": "Cursor guidance.\n",
        },
        listing=["b.md", "a.md", "notes.txt", "subdir"],
    )
    config, rules, _contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    assert config.max_comments == 7
    assert [(r.source, r.text) for r in rules] == [
        (".pascal/rules/a.md", "First rule."),
        (".pascal/rules/b.md", "Second rule."),
        ("AGENTS.md", "Agent guidance."),
        (".cursorrules", "Cursor guidance."),
    ]
    assert all(ref == BASE_SHA for ref in github.refs)


@pytest.mark.parametrize("mode", ["none", "raising", "generator"])
def test_fetch_repo_rules_survives_misbehaving_list_directory(mode):
    """#355: a None/raising listing must yield defaults, not escape —
    the docstring promises repo config never blocks a review."""
    class Misbehaving(FakeRulesGitHub):
        def list_directory(self, repo, path, ref, installation_id):
            if mode == "none":
                return None
            if mode == "raising":
                raise RuntimeError("boom")
            def gen():
                yield "a.md"
                raise RuntimeError("boom mid-iteration")
            return gen()

    github = Misbehaving(files={"AGENTS.md": "Agent guidance.\n"})
    config, rules, contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    assert config == RepoConfig()
    assert contracts == []
    # Auto-detected files still load; only the rules-dir listing degrades.
    assert [(r.source, r.text) for r in rules] == [("AGENTS.md", "Agent guidance.")]


def test_fetch_repo_rules_is_best_effort_and_ref_gated():
    github = FakeRulesGitHub(files={}, fail_paths={".pascal/review.toml", "AGENTS.md"})
    config, rules, _contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    assert config == RepoConfig()
    assert rules == []

    recording = FakeRulesGitHub(files={".pascal/review.toml": "min_confidence = 0.1\n"})
    config, rules, _contracts = fetch_repo_rules(recording, "owner/repo", "not-a-sha", 3)
    assert config == RepoConfig() and rules == []
    assert recording.refs == []  # invalid ref: no fetch attempted at all


def test_fetch_repo_rules_caps_total_rule_text():
    big = "x" * (MAX_RULES_TOTAL_CHARS + 5000)
    github = FakeRulesGitHub(
        files={".pascal/rules/big.md": big, "AGENTS.md": "after"},
        listing=["big.md"],
    )
    _, rules, _contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    assert sum(len(r.text) for r in rules) <= MAX_RULES_TOTAL_CHARS


def test_parse_rule_file_capitalized_keys_scope_identically():
    """Regression #579: frontmatter keys dispatched by exact lowercase
    match, so Paths:/Severity: were ignored as unknown keys and the
    rule silently applied to every file with no severity."""
    rule = parse_rule_file(
        "r.md", "---\nPaths: [src/*.py]\nSeverity: Major\n---\nBody\n"
    )
    assert rule.paths == ("src/*.py",)
    assert rule.severity == "major"
    assert rule.applies_to("README.md") is False
    assert rule.applies_to("src/a.py") is True

    block = parse_rule_file(
        "r.md", "---\nPATHS:\n- src/*.py\n- lib/*.py\n---\nBody\n"
    )
    assert block.paths == ("src/*.py", "lib/*.py")


def test_parse_repo_config_caps_skip_paths_at_limit():
    """#749: _MAX_PATH_GLOBS caps skip_paths; over-limit entries are
    truncated to the first 100 (the cap was deletable with a green
    suite — no test pinned it)."""
    entries = ", ".join(f'"p{i}/**"' for i in range(150))
    config = parse_repo_config(f"skip_paths = [{entries}]\n")
    assert len(config.skip_paths) == 100
    assert config.skip_paths[0] == "p0/**"
    assert config.skip_paths[-1] == "p99/**"


def test_parse_repo_config_caps_labels_at_limit():
    """#749: _MAX_LABELS caps skip_labels and always_review_labels."""
    entries = ", ".join(f'"label-{i}"' for i in range(150))
    config = parse_repo_config(
        f"skip_labels = [{entries}]\nalways_review_labels = [{entries}]\n"
    )
    assert len(config.skip_labels) == 100
    assert config.skip_labels[-1] == "label-99"
    assert len(config.always_review_labels) == 100
    assert config.always_review_labels[-1] == "label-99"


def test_parse_rule_file_caps_frontmatter_paths_at_limit():
    """#749: rule frontmatter paths are capped at _MAX_PATH_GLOBS too."""
    entries = ", ".join(f'"g{i}/**"' for i in range(150))
    rule = parse_rule_file("r.md", f"---\npaths: [{entries}]\n---\nBody\n")
    assert len(rule.paths) == 100
    assert rule.paths[-1] == "g99/**"


def test_rule_applies_to_matches_fnmatch_semantics():
    """#749: applies_to must keep fnmatch's exact matching semantics
    (the fan-out fix switches to a combined regex). Corpus covers
    star/question/classes/negation/globstar-literal/newline/literal
    brackets and multi-glob alternation."""
    import fnmatch

    from engine.rules import Rule

    cases = [
        (("*.py",), "a.py", True),
        (("*.py",), "a/b.py", True),          # fnmatch `*` crosses `/`
        (("*.py",), "a.pyc", False),
        (("src/*.py",), "src/a.py", True),
        (("src/*.py",), "src/sub/a.py", True),
        (("src/?.py",), "src/a.py", True),
        (("src/?.py",), "src/ab.py", False),
        (("[a-c].txt",), "b.txt", True),
        (("[a-c].txt",), "d.txt", False),
        (("[!a-c].txt",), "d.txt", True),
        (("[!a-c].txt",), "a.txt", False),
        (("a[.]py",), "a.py", True),
        (("literal.py",), "literal.py", True),
        (("literal.py",), "literal0.py", False),
        (("**/*.py",), "a/b/c.py", True),
        (("**/*.py",), "c.py", False),        # fnmatch: `**/` needs a `/`
        (("*.py", "*.sql"), "q.sql", True),
        (("*.py", "*.sql"), "q.txt", False),
        (("",), "", True),
        (("",), "x", False),
        (("*.py",), "a\nb.py", True),        # newline in name: DOTALL
        ((r"a\?b",), r"a\xb", True),          # fnmatch: backslash literal
        ((r"a\?b",), "a?b", False),
    ]
    for globs, path, expected in cases:
        rule = Rule(source="r.md", text="t", paths=globs)
        assert rule.applies_to(path) is expected, (globs, path)
        # Corpus itself must agree with fnmatch, or the pin is wrong.
        assert any(fnmatch.fnmatch(path, g) for g in globs) is expected, (globs, path)
    # #749 review: fnmatch.fnmatch normcases (OS-dependent casing);
    # applies_to must track it on every OS, not just POSIX.
    rule = Rule(source="r.md", text="t", paths=("*.PY",))
    assert rule.applies_to("a.py") is fnmatch.fnmatch("a.py", "*.PY")
    assert rule.applies_to("A.PY") is fnmatch.fnmatch("A.PY", "*.PY")


def test_rule_equality_hash_repr_ignore_matcher():
    """#749 review: the compiled _matcher is a derived cache, not
    identity — two Rules with equal fields must compare/hash equal
    and repr must not embed the regex."""
    from engine.rules import Rule

    a = Rule(source="r.md", text="t", paths=("*.py",))
    b = Rule(source="r.md", text="t", paths=("*.py",))
    assert a == b
    assert hash(a) == hash(b)
    assert "_matcher" not in repr(a)
    assert "match" not in repr(a) or "(?s" not in repr(a)
