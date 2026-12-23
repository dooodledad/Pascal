"""TDD for engine.rules: .pascal/review.toml + .pascal/rules/*.md (issue #14)."""

import json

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
    base = dict(
        base_url="u", api_key="k", model="m", min_confidence=0.7, allow_nits=False
    )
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


def test_parse_repo_config_context_files_drops_empty_segments():
    """Regression #938: _clean_context_files' `part not in ("", ".",
    "..")` guard — deleting the "" conjunct admits `docs//api.md`
    (empty segment from `//`), suite green (mutation-verified).
    The existing pin covers `../` and leading `/` only. Trailing
    slash and `@file:`-prefixed empty segments drop the same way;
    a valid sibling survives untouched."""
    config = parse_repo_config(
        """
        context_files = ["docs//api.md", "ok.yaml", "docs/", "@file:a//b.yaml"]
        """
    )
    assert config.context_files == ("ok.yaml",)


def test_fetch_repo_rules_fetches_contracts_capped(tmp_path):
    from engine.rules import MAX_CONTRACT_CHARS, fetch_repo_rules

    github = FakeRulesGitHub(
        files={
            ".pascal/review.toml": 'context_files = ["@file:openapi.yaml", "big.yaml", "missing.yaml"]\n',
            "openapi.yaml": "openapi: 3.0\n",
            "big.yaml": "x" * (MAX_CONTRACT_CHARS + 100),
        }
    )
    _config, _rules, contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    assert contracts[0] == {"source": "openapi.yaml", "text": "openapi: 3.0\n"}
    assert len(contracts[1]["text"]) == MAX_CONTRACT_CHARS - len("openapi: 3.0\n")
    assert sum(len(c["text"]) for c in contracts) <= MAX_CONTRACT_CHARS
    assert all(ref == BASE_SHA for ref in github.refs)


def test_contract_context_preserves_truncation_from_base_file_fetch():
    from engine.prompt import _utf8_prefix, build_messages_v16
    from engine.rules import MAX_CONTRACT_CHARS

    github = FakeRulesGitHub(
        files={
            ".pascal/review.toml": 'context_files = ["docs/contract.md"]',
            "docs/contract.md": "内容" * MAX_CONTRACT_CHARS,
        }
    )
    _, _, contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    # #2094: the contract budget is UTF-8 bytes — CJK text costs 6 bytes
    # per "内容" pair, so 8000 bytes keeps 1333 pairs, not 4000.
    expected = _utf8_prefix("内容" * MAX_CONTRACT_CHARS, MAX_CONTRACT_CHARS)
    assert contracts == [
        {"source": "docs/contract.md", "text": expected, "truncated": True}
    ]
    user_message = build_messages_v16("t", "", [], contracts=contracts)[1]["content"]
    payload = json.loads(user_message.split("\n", 1)[1])
    assert payload["contract_context"] == [
        {
            "source": "docs/contract.md",
            "text": expected,
            "truncated": True,
        }
    ]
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


def test_parse_repo_config_linked_repos_dedups_case_insensitively():
    """Repo identity is case-insensitive (#1675): a case variant is the
    same project, so it must not spend one of the three cap slots nor a
    second cross-repo search."""
    config = parse_repo_config(
        """
        linked_repos = ["o/r", "O/R", "a/b", "c/d"]
        """
    )
    assert config.linked_repos == ("o/r", "a/b", "c/d")
    # The first spelling wins, whichever case it uses.
    config = parse_repo_config(
        """
        linked_repos = ["O/R", "o/r"]
        """
    )
    assert config.linked_repos == ("O/R",)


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


def test_parse_repo_config_rejects_bool_min_confidence():
    """#928: TOML booleans are not numbers here — `true` must fall
    back to the default (None), never become a 1.0 gate floor."""
    assert parse_repo_config("min_confidence = true\n").min_confidence is None
    assert parse_repo_config("min_confidence = false\n").min_confidence is None
    # A valid sibling still applies alongside the rejected bool.
    config = parse_repo_config("min_confidence = true\nallow_nits = true\n")
    assert config.min_confidence is None and config.allow_nits is True
    # Control: a real number is accepted.
    assert parse_repo_config("min_confidence = 0.5\n").min_confidence == 0.5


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


def test_parse_rule_file_decodes_json_escapes_in_paths():
    """Regression #1940: double-quoted paths are JSON strings, so the
    escapes draft_rules emits via json.dumps must decode rather than
    stay as literal backslash sequences that match nothing."""
    rule = parse_rule_file(
        "r.md",
        '---\npaths: ["a\\"b.py", "a\\\\b.py", "tab\\t.py"]\n---\nrule',
    )
    assert rule.paths == ('a"b.py', "a\\b.py", "tab\t.py")
    block = parse_rule_file(
        "r.md",
        '---\npaths:\n  - "a\\"b.py"\n  - "a\\\\b.py"\n---\nrule',
    )
    assert block.paths == ('a"b.py', "a\\b.py")
    scalar = parse_rule_file("r.md", '---\npaths: "a\\"b.py"\n---\nrule')
    assert scalar.paths == ('a"b.py',)
    # Malformed JSON escapes fall back to the raw inner text.
    malformed = parse_rule_file("r.md", '---\npaths: ["a\\q.py"]\n---\nrule')
    assert malformed.paths == ("a\\q.py",)


def test_parse_rule_file_reads_block_list_paths():
    rule = parse_rule_file(
        ".pascal/rules/x.md",
        "---\npaths:\n  - src/api/**\n  - src/web/**\nseverity: blocker\n---\nAuth first.\n",
    )
    assert rule.paths == ("src/api/**", "src/web/**")
    assert rule.severity == "blocker"


def test_parse_rule_file_strips_comments_and_supports_multiline_flow_lists_230():
    """Regression #230: trailing YAML comments broke inline lists and
    severity scalars, and a flow list spanning lines emitted "[" as a
    path glob (silently unscoping the rule)."""
    rule = parse_rule_file(
        "r.md",
        "---\npaths: [a.py] # only a\nseverity: major # urgent\n---\nBody.\n",
    )
    assert rule.paths == ("a.py",)
    assert rule.severity == "major"

    multiline = parse_rule_file(
        "r.md",
        '---\npaths: [ # start\n  a.py,\n  "b # c.py",\n  d#e.py\n] # end\n'
        "severity: minor # note\n---\nBody.\n",
    )
    assert multiline.paths == ("a.py", "b # c.py", "d#e.py")
    assert multiline.severity == "minor"

    # Unterminated flow list is rejected, not turned into a "[" glob.
    unterminated = parse_rule_file(
        "r.md", "---\npaths: [\n  a.py,\n  b.py\n---\nBody.\n"
    )
    assert unterminated.paths == ()

    # Block-list items also drop trailing comments.
    block = parse_rule_file(
        "r.md", "---\npaths:\n  - a.py # comment\n  - b.py\n---\nBody.\n"
    )
    assert block.paths == ("a.py", "b.py")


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
    assert [r.source for r in rules_for_files(rules, [{"filename": "README.md"}])] == [
        "c.md"
    ]


def _rules_for_files_reference(rules, files):
    """The pre-#943 implementation, verbatim — path matching goes
    through fnmatch directly, independent of the shared matcher/
    pre-filter, so a mutation there moves only the implementation
    under test, not this oracle."""
    import fnmatch

    paths = [
        f.get("filename") or f.get("path")
        for f in files
        if isinstance(f.get("filename") or f.get("path"), str)
    ]
    return [
        r
        for r in rules
        if not r.paths or any(fnmatch.fnmatch(p, g) for p in paths for g in r.paths)
    ]


@pytest.mark.parametrize(
    "rule_paths,file_dicts",
    [
        # Prefix-bucketed and suffix-bucketed rules, mixed.
        (
            [("src/db/**",), ("*.py",), ("*.sql",), ()],
            [{"filename": "src/db/q.sql"}, {"path": "main.py"}],
        ),
        # No file matches any scoped rule.
        (
            [("nomatch-a/*.py", "nomatch-b/*.py"), ("*.zz",), ()],
            [{"filename": f"src/m{i}/f{i}.py"} for i in range(5)],
        ),
        # The matching glob is NOT the first: a pre-filter derived
        # from any single glob (instead of the common run) drops it.
        (
            [("a/x.py", "b/y.py"), ("c/z.py", "d/w.py")],
            [{"filename": "b/y.py"}, {"filename": "d/w.py"}],
        ),
        # Unbucketed rules (glob can match at any position): `*`,
        # and a mid-glob literal with stars on both sides.
        (
            [("*",), ("*mid*",), ("*.py",)],
            [{"filename": "xmidy.txt"}, {"filename": "a.py"}],
        ),
        # Mixed-scope globs inside one rule (#1470 perf fix): the
        # suffix-scoped and prefix-scoped globs must still select
        # files either one matches, while non-matching files skip.
        (
            [("*.ext", "dir/**"), ("*.md", "src/**")],
            [
                {"filename": "dir/deep/a.c"},
                {"filename": "notes.ext"},
                {"filename": "src/x.py"},
                {"filename": "README.md"},
                {"filename": "other.txt"},
            ],
        ),
        # Character-class globs end the literal runs.
        (
            [("[a-c].txt",), ("src/[0-9].py",), ("x[]a].zz",)],
            [{"filename": "b.txt"}, {"filename": "src/5.py"}, {"filename": "x]a].zz"}],
        ),
        # Unterminated `[` is a literal (fnmatch.translate), so the
        # run continues past it.
        (
            [("[abc",), ("pre[post*.py",)],
            [{"filename": "[abc"}, {"filename": "pre[post!.py"}],
        ),
        # Empty glob and empty filename: extraction drops `""` via
        # the `or` fallthrough exactly as before (#943 equivalence).
        (
            [("",), ("*.py",)],
            [{"filename": ""}, {"filename": "", "path": "a.py"}],
        ),
        # No files at all: only pathless rules survive.
        ([("*.py",), ()], []),
        # Duplicate paths and non-string filename fallthrough.
        (
            [("*.py",), ("src/**",)],
            [
                {"filename": "a.py"},
                {"filename": "a.py"},
                {"filename": None, "path": "src/x.py"},
                {"filename": 42},
            ],
        ),
    ],
)
def test_rules_for_files_matches_reference_implementation(rule_paths, file_dicts):
    """#943: the bucketed/inverted scan must select exactly the
    rules the old rules-outer comprehension selected, in order."""
    from engine.rules import Rule

    rules = [
        Rule(source=f"r{i}.md", text="t", paths=paths)
        for i, paths in enumerate(rule_paths)
    ]
    assert [r.source for r in rules_for_files(rules, file_dicts)] == [
        r.source for r in _rules_for_files_reference(rules, file_dicts)
    ]


def test_rules_for_files_no_match_at_documented_caps():
    """#943: at the documented caps (50 rules + 3 auto files, 100
    globs each, 3000-file bound) a no-match directory-scoped rule
    set must select nothing — the inverted scan with the literal
    pre-filter answers without the full rules-x-files regex scan."""
    from engine.rules import Rule

    rules = [
        Rule(
            source=f"r{i}.md",
            text="t",
            paths=tuple(f"nomatch-dir-{i}-{j}/*.py" for j in range(100)),
        )
        for i in range(53)
    ]
    files = [{"filename": f"src/mod-{k}/file_{k}.py"} for k in range(3000)]
    assert rules_for_files(rules, files) == []


def test_rules_for_files_mixed_scope_globs_bucket_per_glob_1470():
    """Regression #1470: a rule mixing `*.ext` and `dir/**` globs had no
    common literal prefix/suffix, so the old rule-level bucketing left
    it unbucketed and ran the full multi-alternative regex per
    (rule x file). Per-glob bucketing must select exactly the files the
    globs match and stay fast at the documented caps."""
    import fnmatch
    import time

    from engine.rules import Rule

    mixed = Rule(
        source="mixed.md",
        text="t",
        paths=("*.ext", "dir/**"),
    )
    files = [
        {"filename": "notes.ext"},
        {"filename": "dir/a/b.py"},
        {"filename": "dir\x5cwindows.txt"},
        {"filename": "README.md"},
    ]
    expected = [
        f["filename"]
        for f in files
        if any(fnmatch.fnmatch(f["filename"], g) for g in mixed.paths)
    ]
    got = [f["filename"] for f in files if rules_for_files([mixed], [f])]
    assert got == expected == ["notes.ext", "dir/a/b.py"]

    # Audit fixture shape: 53 rules x 100 globs (50 `*.extNNN` + 50
    # `dirN/**`), 3000 distinct long files, no matches. Pre-fix this
    # ran the 100-glob alternation regex per (rule x file) (~0.5s
    # here); per-glob buckets reject cheaply (~0.006s). The bound is
    # generous for slow CI but far below the old cost.
    rules = [
        Rule(
            source=f"r{i}.md",
            text="t",
            paths=tuple(
                [f"*.ext{j:03d}" for j in range(50)] + [f"dir{i}/**" for _ in range(50)]
            ),
        )
        for i in range(53)
    ]
    many_files = [
        {"filename": "src/" + "a" * 40 + f"/file{k}" + "b" * 40} for k in range(3000)
    ]
    started = time.perf_counter()
    assert rules_for_files(rules, many_files) == []
    elapsed = time.perf_counter() - started
    assert elapsed < 0.2, f"mixed-scope bucketing regressed: {elapsed:.3f}s"


class FakeRulesGitHub:
    def __init__(self, files, listing=None, fail_paths=()):
        self.files = files
        self.listing = listing or []
        self.fail_paths = set(fail_paths)
        self.refs = []
        self.paths = []

    def get_file_contents(self, repo, path, ref, installation_id):
        self.refs.append(ref)
        self.paths.append(path)
        if path in self.fail_paths:
            raise RuntimeError("boom")
        return self.files.get(path)

    def list_directory(self, repo, path, ref, installation_id):
        self.refs.append(ref)
        assert path == ".pascal/rules"
        return self.listing


def test_duplicate_paths_frontmatter_key_last_wins_consistently_508():
    """Regression #508: a repeated paths: key merged in block form but
    overwrote in inline form. Both syntaxes must agree: the last key
    replaces the earlier scope."""
    from engine.rules import parse_rule_file

    cases = [
        ("---\npaths:\n  - a.py\npaths:\n  - b.py\n---\nbody", ("b.py",)),
        ("---\npaths: [a.py]\npaths:\n  - b.py\n---\nbody", ("b.py",)),
        ("---\npaths: [a.py]\npaths: [b.py]\n---\nbody", ("b.py",)),
        ("---\npaths:\n  - a.py\npaths: [b.py]\n---\nbody", ("b.py",)),
    ]
    for text, expected in cases:
        assert parse_rule_file("r.md", text).paths == expected, text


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
    config, rules, _contracts = fetch_repo_rules(
        recording, "owner/repo", "not-a-sha", 3
    )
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


def test_fetch_repo_rules_marks_truncated_rule_text():
    """#1808: a rule file cut by the fetch-side total budget carries
    truncated=True through Rule and as_payload(); complete rules do not."""
    from engine.rules import Rule

    big = "x" * (MAX_RULES_TOTAL_CHARS + 5000)
    github = FakeRulesGitHub(files={".pascal/rules/big.md": big}, listing=["big.md"])
    _, rules, _contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    assert len(rules) == 1
    assert rules[0].truncated is True
    assert rules[0].as_payload()["truncated"] is True

    small = FakeRulesGitHub(
        files={".pascal/rules/small.md": "Always test."}, listing=["small.md"]
    )
    _, small_rules, _contracts = fetch_repo_rules(small, "owner/repo", BASE_SHA, 3)
    assert small_rules[0].truncated is False
    assert "truncated" not in small_rules[0].as_payload()

    marked = parse_rule_file("r.md", "Body", truncated=True)
    assert marked.as_payload()["truncated"] is True
    with pytest.raises(TypeError, match=r"Rule\.truncated must be bool"):
        Rule(source="s", text="t", truncated="yes")


def test_fetch_repo_rules_parses_frontmatter_before_budget_slice_408():
    """Regression #408: a budget slice that cuts before the closing ---
    must not turn a scoped rule global or leak frontmatter into the body."""
    a = "x" * 7900
    b_front = (
        '---\npaths: ["src/*.py", "lib/**/*.py", "tests/test_*.py", '
        '"src/nested/deep/**/*.py"]\nseverity: blocker\n---\nBody.\n'
    )
    github = FakeRulesGitHub(
        files={
            ".pascal/rules/a.md": a,
            ".pascal/rules/b.md": b_front,
        },
        listing=["a.md", "b.md"],
    )
    _, rules, _contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    b_rules = [r for r in rules if r.source.endswith("/b.md")]
    if b_rules:
        rule = b_rules[0]
        assert rule.paths == (
            "src/*.py",
            "lib/**/*.py",
            "tests/test_*.py",
            "src/nested/deep/**/*.py",
        )
        assert rule.severity == "blocker"
        assert not rule.text.startswith("---")
        assert rules_for_files([rule], [{"path": "other.py"}]) == []
    assert all("---" not in r.text for r in rules)


def test_fetch_repo_rules_truncates_body_after_parsing_frontmatter_408():
    """Frontmatter that fits the remaining budget is parsed and kept;
    only the body is truncated to the remaining room."""
    a = "x" * 7700
    body = "B" * 2000
    b = f"---\npaths: [src/*.py]\nseverity: major\n---\n{body}\n"
    github = FakeRulesGitHub(
        files={".pascal/rules/a.md": a, ".pascal/rules/b.md": b},
        listing=["a.md", "b.md"],
    )
    _, rules, _contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    b_rules = [r for r in rules if r.source.endswith("/b.md")]
    assert len(b_rules) == 1
    rule = b_rules[0]
    assert rule.paths == ("src/*.py",)
    assert rule.severity == "major"
    assert rule.text == body[: len(rule.text)]
    assert 0 < len(rule.text) < len(body)
    assert rule.truncated is True
    assert rules_for_files([rule], [{"path": "other.py"}]) == []


def test_fetch_repo_rules_charges_serialized_frontmatter_to_budget_408():
    """Regression #408: machine-readable frontmatter (paths) counts
    against the total rules budget, so tiny bodies cannot smuggle
    unbounded path lists into the prompt."""
    import json

    from engine.prompt import _utf8_len

    globs = ",".join(f'"src/module{i:02d}/xxxxxxxxxxxxxxxx/**/*.py"' for i in range(80))
    rule_text = f"---\npaths: [{globs}]\nseverity: blocker\n---\nBody\n"
    github = FakeRulesGitHub(
        files={
            ".pascal/rules/a.md": rule_text,
            ".pascal/rules/b.md": rule_text,
            ".pascal/rules/c.md": rule_text,
        },
        listing=["a.md", "b.md", "c.md"],
    )
    _, rules, _contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    assert 0 < len(rules) < 3
    charged = sum(
        _utf8_len(
            json.dumps(
                {k: v for k, v in r.as_payload().items() if k != "text"},
                ensure_ascii=False,
            )
        )
        + _utf8_len(r.text)
        for r in rules
    )
    assert charged <= MAX_RULES_TOTAL_CHARS
    assert all(r.paths for r in rules)


def test_rules_for_untouched_folders_do_not_use_up_the_rule_budget():
    """Regression #1228: a long rule scoped to a folder the PR does not
    touch must not consume the shared rule budget before matching rules
    are considered."""
    repo_files = {
        ".pascal/rules/a-frontend.md": "---\npaths: [frontend/**]\n---\n"
        + "Use design tokens. " * 500,
        ".pascal/rules/b-backend.md": "---\npaths: [backend/**]\n"
        "severity: blocker\n---\nEvery SQL query must use parameters.",
    }

    class Repo:
        def get_file_contents(self, repo, path, ref, installation_id):
            return repo_files.get(path)

        def list_directory(self, repo, path, ref, installation_id):
            return ["a-frontend.md", "b-backend.md"]

    _, rules, _ = fetch_repo_rules(
        Repo(), "owner/repo", "a" * 40, 1, files=[{"filename": "backend/db.py"}]
    )
    assert [r.text for r in rules] == ["Every SQL query must use parameters."]
    # Without files the path-scoped rules are still fetched (unchanged
    # behavior: the first long rule consumes the shared budget).
    _, all_rules, _ = fetch_repo_rules(Repo(), "owner/repo", "a" * 40, 1)
    assert all_rules[0].source.endswith("a-frontend.md")


def test_parse_rule_file_capitalized_keys_scope_identically():
    """Regression #579: frontmatter keys dispatched by exact lowercase
    match, so Paths:/Severity: were ignored as unknown keys and the
    rule silently applied to every file with no severity."""
    rule = parse_rule_file(
        "r.md", "---\nPaths: [src/*.py]\nSeverity: Major\n---\nBody\n"
    )
    assert rule.paths == ("src/*.py",)
    assert rule.severity == "major"
    assert rules_for_files([rule], [{"path": "README.md"}]) == []
    assert rules_for_files([rule], [{"path": "src/a.py"}]) == [rule]

    block = parse_rule_file("r.md", "---\nPATHS:\n- src/*.py\n- lib/*.py\n---\nBody\n")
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


def test_parse_rule_file_frontmatter_delimiter_trailing_comment_447():
    """Regression #447: YAML document markers with a trailing comment must
    still delimit frontmatter so path scoping holds and frontmatter never
    leaks into the rule body."""
    opened = parse_rule_file(
        "r.md",
        '--- # rules\npaths: ["src/**"]\nseverity: major\n---\nBody.\n',
    )
    assert opened.paths == ("src/**",)
    assert opened.severity == "major"
    assert opened.text == "Body."
    # The delimiter is recognized as a marker: the scoped rule applies to
    # src/ files and not to unrelated paths (no test-only wrapper API).
    assert [
        r.source for r in rules_for_files([opened], [{"filename": "src/a.py"}])
    ] == ["r.md"]
    assert rules_for_files([opened], [{"filename": "other.py"}]) == []

    closed = parse_rule_file(
        "r.md",
        '---\npaths: ["src/**"]\nseverity: major\n--- # end\nBody.\n',
    )
    assert closed.paths == ("src/**",)
    assert closed.severity == "major"
    assert closed.text == "Body."
    assert rules_for_files([closed], [{"filename": "other.py"}]) == []

    # A non-delimiter line starting with dashes is not a marker.
    plain = parse_rule_file("r.md", "----\nBody.\n")
    assert plain.paths == ()
    assert plain.text == "----\nBody."


def test_parse_repo_config_strips_leading_bom_299():
    """Regression #299: tomllib rejects a leading U+FEFF, so a BOM-saved
    review.toml was discarded entirely (min_confidence/max_comments/
    skip_paths silently not applied). Strip the BOM before parsing."""
    bom = "\ufeff"
    cfg = parse_repo_config(bom + "min_confidence = 0.9\nmax_comments = 4\n")
    assert cfg.min_confidence == 0.9
    assert cfg.max_comments == 4
    cfg2 = parse_repo_config(bom + 'skip_paths = ["docs/**"]\n')
    assert cfg2.skip_paths == ("docs/**",)
    # Without a BOM behavior is unchanged.
    assert parse_repo_config("min_confidence = 0.9\n").min_confidence == 0.9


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


def test_parse_repo_config_duplicates_do_not_evict_trailing_entries():
    """#1007: _clean_str_list truncated to the cap without deduping,
    so 100 copies of one entry silently evicted distinct valid
    trailing entries (a `skip-review` label / `secret.py` skip path
    never took effect). Duplicates are dropped, preserving first
    occurrence, before the cap — mirroring `_clean_linked_repos`."""
    dups = ", ".join(['"dup"'] * 100)
    config = parse_repo_config(
        f'skip_labels = [{dups}, "skip-review"]\n'
        f'skip_paths = [{", ".join(['"x/**"'] * 100)}, "secret.py"]\n'
        f'always_review_labels = [{dups}, "must-review"]\n'
    )
    assert config.skip_labels == ("dup", "skip-review")
    assert config.skip_paths == ("x/**", "secret.py")
    assert config.always_review_labels == ("dup", "must-review")
    # Whitespace variants of the same entry dedupe too (stripped first),
    # and distinct-entry truncation is unchanged (#749).
    config = parse_repo_config('skip_labels = [" a ", "a", "b", " a "]\n')
    assert config.skip_labels == ("a", "b")


def test_parse_rule_file_caps_frontmatter_paths_at_limit():
    """#749: rule frontmatter paths are capped at _MAX_PATH_GLOBS too."""
    entries = ", ".join(f'"g{i}/**"' for i in range(150))
    rule = parse_rule_file("r.md", f"---\npaths: [{entries}]\n---\nBody\n")
    assert len(rule.paths) == 100
    assert rule.paths[-1] == "g99/**"


def test_rule_matching_matches_fnmatch_semantics():
    """#749: rule matching must keep fnmatch's exact matching semantics
    (the fan-out fix switches to a combined regex). Corpus covers
    star/question/classes/negation/globstar-literal/newline/literal
    brackets and multi-glob alternation."""
    import fnmatch

    from engine.rules import Rule

    cases = [
        (("*.py",), "a.py", True),
        (("*.py",), "a/b.py", True),  # fnmatch `*` crosses `/`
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
        # #341: a `**/` segment means zero or more directories (like
        # gitignore/globset), so `**/*.py` also matches root-level `c.py`
        # even though bare fnmatch requires the slash. Pinned separately
        # in test_rule_globstar_matches_zero_directories_341.
        (("**/*.py",), "c.py", True),
        (("*.py", "*.sql"), "q.sql", True),
        (("*.py", "*.sql"), "q.txt", False),
        (("",), "", True),
        (("",), "x", False),
        (("*.py",), "a\nb.py", True),  # newline in name: DOTALL
        ((r"a\?b",), r"a\xb", True),  # fnmatch: backslash literal
        ((r"a\?b",), "a?b", False),
    ]

    import os as _os

    def matches(rule, path):
        return rule._matches_normcased(_os.path.normcase(path))

    for globs, path, expected in cases:
        rule = Rule(source="r.md", text="t", paths=globs)
        assert matches(rule, path) is expected, (globs, path)
        # Corpus itself must agree with fnmatch (except the #341
        # zero-directory `**/` extension, which fnmatch lacks), or the
        # pin is wrong.
        if not any("**/" in g for g in globs):
            assert any(fnmatch.fnmatch(path, g) for g in globs) is expected, (
                globs,
                path,
            )
    # #749 review: fnmatch.fnmatch normcases (OS-dependent casing);
    # rule matching must track it on every OS, not just POSIX.
    rule = Rule(source="r.md", text="t", paths=("*.PY",))
    assert matches(rule, "a.py") is fnmatch.fnmatch("a.py", "*.PY")
    assert matches(rule, "A.PY") is fnmatch.fnmatch("A.PY", "*.PY")


def test_rule_globstar_matches_zero_directories_341():
    """Regression #341: fnmatch treats `**/` as needing a slash, so a
    rule scoped `**/*.py` (the natural way to write it in gitignore/
    globset dialects) was silently dropped by rules_for_files for
    root-level files. A whole-segment `**/` must now match zero or more
    directories: leading, middle, repeated, and combined with other
    globs, while the fnmatch fallback and literal pre-filter keep
    working."""
    import os

    from engine.rules import Rule, rules_for_files

    def matches(paths, path):
        rule = Rule(source="r.md", text="t", paths=paths)
        return rule._matches_normcased(os.path.normcase(path))

    assert matches(("**/*.py",), "main.py") is True
    assert matches(("**/*.py",), "src/main.py") is True
    assert matches(("**/*.py",), "a/b/c.py") is True
    assert matches(("**/*.py",), "main.rb") is False
    assert matches(("src/**/*.py",), "src/main.py") is True
    assert matches(("src/**/*.py",), "src/a/b/main.py") is True
    assert matches(("src/**/*.py",), "other/main.py") is False
    assert matches(("a/**/**/b.py",), "a/b.py") is True
    assert matches(("a/**/**/b.py",), "a/x/y/b.py") is True
    assert matches(("*.sql", "**/*.py"), "main.py") is True
    assert matches(("**/src/*.py",), "src/main.py") is True
    assert matches(("**/src/*.py",), "lib/src/main.py") is True
    assert matches(("**/src/*.py",), "lib/main.py") is False

    rules = [
        Rule(source="py.md", text="t", paths=("**/*.py",)),
        Rule(source="db.md", text="t", paths=("src/db/**",)),
    ]
    assert [r.source for r in rules_for_files(rules, [{"path": "main.py"}])] == [
        "py.md"
    ]
    assert [r.source for r in rules_for_files(rules, [{"path": "src/db/q.sql"}])] == [
        "db.md"
    ]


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


def test_parse_rule_file_preserves_non_newline_separators_in_body():
    """Regression #1041: splitlines()/join rewrote VT/FF/NEL/U+2028/
    U+2029 inside frontmatter-bearing rule bodies to "\\n". The parser
    now splits on "\\n" only, so the body reaches the prompt byte-identical."""
    repro = parse_rule_file(
        "s.md", '---\npaths: ["a.py"]\n---\nline one\x0cline two\u2028line three'
    )
    assert "\x0c" in repro.text
    assert "\u2028" in repro.text
    assert repro.text == "line one\x0cline two\u2028line three"

    mixed = parse_rule_file(
        "s.md", '---\npaths: ["a.py"]\n---\nA\u2028B\u2029C\x0bD\x85E'
    )
    assert mixed.text == "A\u2028B\u2029C\x0bD\x85E"

    # Pure-\n bodies and the no-frontmatter path are unchanged.
    plain = parse_rule_file("s.md", '---\npaths: ["a.py"]\n---\nA\nB')
    assert plain.text == "A\nB"
    plain_no_fm = parse_rule_file("t.md", "no-frontmatter a\x0cb")
    assert plain_no_fm.text == "no-frontmatter a\x0cb"


def test_rules_for_files_tolerates_malformed_file_containers():
    """Regression #867: rules_for_files crashed on non-dict/None
    entries and files=None, and a truthy non-string filename
    shadowed a valid path. file_path_key already guards entries
    and per-field fallback; the container itself must also
    degrade (non-list/tuple -> no files), so malformed input
    yields only the pathless rules instead of raising out of
    the review path. (Mutation-verified: dropping the container
    guard re-raises TypeError on files=None/123.)"""
    from engine.rules import Rule

    rules = [
        Rule(source="a.md", text="py only", paths=("*.py",)),
        Rule(source="c.md", text="always"),
    ]
    # Non-iterable containers degrade to "no files".
    for bad_files in (None, 123, True, 1.5, object()):
        assert [r.source for r in rules_for_files(rules, bad_files)] == ["c.md"], (
            bad_files
        )
    # Non-dict entries are skipped, valid siblings still apply.
    assert [
        r.source
        for r in rules_for_files(rules, [None, 123, "x.py", {"filename": "m.py"}])
    ] == ["a.md", "c.md"]
    # A truthy non-string filename must not shadow a valid path.
    assert [
        r.source for r in rules_for_files(rules, [{"filename": 123, "path": "main.py"}])
    ] == ["a.md", "c.md"]
    # Controls: empty filename falls back; valid file matches.
    assert [
        r.source for r in rules_for_files(rules, [{"filename": "", "path": "main.py"}])
    ] == ["a.md", "c.md"]
    assert rules_for_files(rules, [{"filename": "x.txt"}])[0].source == "c.md"


def test_empty_path_is_not_a_path():
    """Regression #1690: file_path_key returned "" for an empty path,
    so a catch-all rule matched a pathless file and path_skipped
    counted it skipped. Only a non-empty string path is usable."""
    from engine.gate import file_path_key, path_skipped
    from engine.rules import Rule

    assert file_path_key({"path": ""}) is None
    assert file_path_key({"filename": "", "path": ""}) is None
    assert file_path_key({"filename": "", "path": "main.py"}) == "main.py"
    assert file_path_key({"filename": 123, "path": "main.py"}) == "main.py"
    assert path_skipped({"filename": "", "path": ""}, ("*",)) is False
    assert (
        rules_for_files([Rule("s", "t", paths=("*",))], [{"filename": "", "path": ""}])
        == []
    )
    # Control: a real path still matches the catch-all.
    assert rules_for_files([Rule("s", "t", paths=("*",))], [{"filename": "a.py"}]) != []


def test_rule_validation_refuses_unscoped_and_poisoned_fields():
    """Regression #1328: Rule is the boundary type every consumer
    trusts. A bare-string paths must refuse loudly instead of
    iterating per-character into one glob per char (silently
    unscoped rule); non-string source/text/globs and an off-set
    severity must refuse at construction, not flow into payloads."""
    import pytest as _pytest

    from engine.rules import Rule as _Rule

    with _pytest.raises(TypeError):
        _Rule(source="s", text="t", paths="*.py")  # bare string
    with _pytest.raises(TypeError):
        _Rule(source="s", text="t", paths=123)  # non-iterable
    with _pytest.raises(TypeError):
        _Rule(source="s", text="t", paths=(123,))  # non-string glob
    with _pytest.raises(TypeError):
        _Rule(source=123, text="t")
    with _pytest.raises(TypeError):
        _Rule(source="s", text=None)
    with _pytest.raises(ValueError):
        _Rule(source="s", text="t", severity="bogus\ninjected")
    with _pytest.raises(ValueError):
        _Rule(source="s", text="t", severity=123)
    # Valid constructions untouched: tuple paths + in-set severity.
    ok = _Rule(source="s", text="t", paths=("*.py",), severity="major")
    assert [r.source for r in rules_for_files([ok], [{"path": "x.py"}])] == ["s"]
    assert rules_for_files([ok], [{"path": "x.rs"}]) == []
    assert "severity" not in _Rule(source="s", text="t").as_payload()
    assert _Rule(source="s", text="t", severity="nit").as_payload()["severity"] == "nit"


def test_rule_severity_invalid_shapes_raise_named_value_error():
    """Regression #1963: non-str / huge-int / deep-list severities must
    hit the named Rule.severity ValueError, not an unhashable TypeError
    from set membership or a digit-limit/RecursionError from !r."""
    from engine.rules import Rule

    deep = ["major"]
    for _ in range(3000):
        deep = [deep]
    for severity in (10**5000, ["major"], deep, 3, {"major"}):
        with pytest.raises(ValueError, match=r"Rule\.severity must be one of"):
            Rule(source="s", text="t", severity=severity)


def test_context_files_invalid_entries_do_not_evict_valid_tail():
    """Regression #158: _clean_context_files capped (5) BEFORE
    filtering invalid paths — five ../ entries evicted the valid
    trailing good.yaml, yielding (). Filter-then-cap, mirroring
    _clean_linked_repos: invalid entries never spend cap slots."""
    toml = 'context_files = ["../a", "../b", "../c", "../d", "../e", "good.yaml", "later.yaml"]\n'
    assert parse_repo_config(toml).context_files == ("good.yaml", "later.yaml")
    # Duplicates likewise spend no slots (dedupe before the cap).
    toml2 = (
        'context_files = ["dup.yaml", "dup.yaml", "dup.yaml", '
        '"dup.yaml", "dup.yaml", "dup.yaml", "tail.yaml"]\n'
    )
    assert parse_repo_config(toml2).context_files == ("dup.yaml", "tail.yaml")


class _HttpError(Exception):
    def __init__(self, code):
        self.code = code


class _RaisingGitHub:
    def __init__(self, exc):
        self.exc = exc

    def get_file_contents(self, repo, path, ref, installation_id):
        raise self.exc

    def list_directory(self, repo, path, ref, installation_id):
        raise self.exc


def test_config_fetch_failures_classified_at_warning_1674(caplog):
    """Regression #1674: non-404 fetch failures (401/500/auth) must
    WARNING at production level (visible at INFO), not debug-swallow
    indistinguishable from 'no config'; 404 stays debug; defaults
    unchanged; only status/type logged, never the body."""
    import logging

    from engine.rules import fetch_repo_config

    with caplog.at_level(logging.DEBUG, logger="engine.rules"):
        # 404 -> debug only
        caplog.clear()
        assert (
            fetch_repo_config(_RaisingGitHub(_HttpError(404)), "o/r", BASE_SHA, 3)
            == RepoConfig()
        )
        assert any(
            r.levelno == logging.DEBUG and "skipped (404)" in r.getMessage()
            for r in caplog.records
        )
        assert not any(r.levelno == logging.WARNING for r in caplog.records)
        assert "fetch failed" not in caplog.text
        # 401/500 -> warning with code
        for code in (401, 500):
            caplog.clear()
            assert (
                fetch_repo_config(_RaisingGitHub(_HttpError(code)), "o/r", BASE_SHA, 3)
                == RepoConfig()
            )
            assert any(
                r.levelno == logging.WARNING and f"HTTP {code}" in r.getMessage()
                for r in caplog.records
            )
        # Non-HTTP exception -> warning with type only
        caplog.clear()
        assert (
            fetch_repo_config(
                _RaisingGitHub(RuntimeError("secret-token-body")), "o/r", BASE_SHA, 3
            )
            == RepoConfig()
        )
        assert any(
            r.levelno == logging.WARNING and "RuntimeError" in r.getMessage()
            for r in caplog.records
        )
        assert "secret-token-body" not in caplog.text
        # Invalid ref -> debug log (previously silent), defaults
        caplog.clear()
        assert (
            fetch_repo_config(_RaisingGitHub(RuntimeError("x")), "o/r", "main", 3)
            == RepoConfig()
        )
        assert any(
            r.levelno == logging.DEBUG and "invalid ref" in r.getMessage()
            for r in caplog.records
        )


def test_malformed_toml_warns_1674(caplog):
    """Regression #1674: malformed review.toml warns (was debug-only,
    invisible at production INFO) and still yields defaults."""
    import logging

    with caplog.at_level(logging.DEBUG, logger="engine.rules"):
        assert parse_repo_config("min_confidence = [unterminated") == RepoConfig()
        assert any(
            r.levelno == logging.WARNING and "not valid TOML" in r.getMessage()
            for r in caplog.records
        )


def test_rules_fetch_failures_warn_1674(caplog):
    """Regression #1674: rules listing + per-file failures classify
    the same way (404 debug, 401 warning), defaults unchanged."""
    import logging

    with caplog.at_level(logging.DEBUG, logger="engine.rules"):
        caplog.clear()
        config, rules, contracts = fetch_repo_rules(
            _RaisingGitHub(_HttpError(401)), "o/r", BASE_SHA, 3
        )
        assert (config, rules, contracts) == (RepoConfig(), [], [])
        assert any(
            r.levelno == logging.WARNING and "HTTP 401" in r.getMessage()
            for r in caplog.records
        )
        caplog.clear()
        config, rules, contracts = fetch_repo_rules(
            _RaisingGitHub(_HttpError(404)), "o/r", BASE_SHA, 3
        )
        assert (config, rules, contracts) == (RepoConfig(), [], [])
        assert any(
            r.levelno == logging.DEBUG and "skipped (404)" in r.getMessage()
            for r in caplog.records
        )
        assert not any(r.levelno == logging.WARNING for r in caplog.records)
        assert "fetch failed" not in caplog.text


def test_parse_rule_file_block_list_skips_blank_and_comment_lines():
    """Regression #228: blank/comment lines inside a paths: block list
    must not terminate it (empty paths would scope the rule repo-wide)."""
    rule = parse_rule_file(
        "r.md",
        "---\npaths:\n\n  - a.py\n  - b.py\n  # pick files\n  - c.py\n"
        "severity: major\n---\nBody\n",
    )
    assert rule.paths == ("a.py", "b.py", "c.py")
    assert rule.severity == "major"
    assert rule.text == "Body"


def test_parse_rule_file_ignores_leading_bom():
    """Regression #229: a UTF-8 BOM before the opening --- must not
    defeat frontmatter detection (paths/severity lost, raw fm as body)."""
    rule = parse_rule_file(
        "s.md", "\ufeff---\npaths: [a.py]\nseverity: major\n---\nBody"
    )
    assert rule.paths == ("a.py",)
    assert rule.severity == "major"
    assert rule.text == "Body"


def test_parse_repo_config_rejects_oversized_dotted_key_toml_fast():
    """Regression #1518: stdlib tomllib is quadratic on thousands of
    dotted keys; oversized review.toml must fall back to defaults
    before calling tomllib.loads."""
    import time

    from engine.rules import MAX_REPO_CONFIG_CHARS

    dotted = ".".join(["a"] * 14000) + " = 1"
    assert len(dotted) > MAX_REPO_CONFIG_CHARS
    t0 = time.monotonic()
    cfg = parse_repo_config(dotted)
    elapsed = time.monotonic() - t0
    assert cfg == RepoConfig()
    assert elapsed < 0.1


def test_fetch_repo_rules_budgets_rule_text_in_utf8_bytes_2094():
    """Regression #2094: fetch-side rule and auto-file budgets count
    UTF-8 bytes; CJK rule text is capped at 8000 bytes, not 8000 chars."""
    from engine.prompt import _utf8_len

    github = FakeRulesGitHub(
        files={
            ".pascal/rules/cjk.md": "中" * 5000,
            "AGENTS.md": "中" * 5000,
        }
    )
    _config, rules, _contracts = fetch_repo_rules(github, "owner/repo", BASE_SHA, 3)
    assert rules
    assert sum(_utf8_len(r.text) for r in rules) <= MAX_RULES_TOTAL_CHARS
    assert all(r.truncated for r in rules)
    assert all(r.text.encode("utf-8").decode("utf-8") == r.text for r in rules)


def test_parse_repo_config_deeply_nested_toml_yields_defaults():
    """Regression #2246: a syntactically valid but deeply nested
    review.toml raised a raw RecursionError out of tomllib.loads (a
    RuntimeError, not a TOMLDecodeError) and dead-lettered every review
    of the repo; the best-effort contract must yield defaults."""
    from engine.rules import RepoConfig, fetch_repo_config, parse_repo_config

    nested_array = "x = " + "[" * 5000 + "]" * 5000
    nested_table = "x = " + "{a=" * 2000 + "1" + "}" * 2000
    for text in (nested_array, nested_table):
        assert parse_repo_config(text) == RepoConfig()

    class FakeGitHub:
        def get_file_contents(self, repo, path, ref, installation_id):
            return nested_array

    assert fetch_repo_config(FakeGitHub(), "o/r", "a" * 40, 1) == RepoConfig()


def test_parse_repo_config_huge_int_toml_raises_valueerror_yields_defaults_292():
    """Regression #292: a >4300-digit TOML integer makes tomllib raise a
    plain ValueError (Python's int-string limit), not TOMLDecodeError, and
    it escaped parse_repo_config — a bad review.toml broke every review.
    Every parse failure must fall back to defaults, never raise."""
    from engine.rules import RepoConfig, fetch_repo_config, parse_repo_config

    huge = "min_confidence = " + "9" * 5000
    nested = "x = " + "[" * 2000 + "]" * 2000
    for text in (huge, nested):
        assert parse_repo_config(text) == RepoConfig()

    class FakeGitHub:
        def get_file_contents(self, repo, path, ref, installation_id):
            return huge

    assert fetch_repo_config(FakeGitHub(), "o/r", "a" * 40, 1) == RepoConfig()


def test_parse_repo_config_preserves_glob_and_context_edge_spaces_1531():
    """Regression #1531: skip_paths/context_files are path globs, not
    labels — edge spaces significant in filenames must survive parsing,
    while all-whitespace junk is still dropped and labels still strip."""
    toml = (
        'skip_paths = ["foo.py ", " bar.py", "   ", "ok.py"]\n'
        'skip_labels = [" generated ", "bug"]\n'
        'context_files = [" docs/api.md", "docs/other.md ", "@file:openapi.yaml"]\n'
    )
    config = parse_repo_config(toml)
    assert config.skip_paths == ("foo.py ", " bar.py", "ok.py")
    assert config.skip_labels == ("generated", "bug")
    assert config.context_files == (
        " docs/api.md",
        "docs/other.md ",
        "openapi.yaml",
    )


def test_parse_rule_file_quoted_padded_severity_2490():
    """Regression #2490: quotes were stripped after the only whitespace
    trim, so severity: " major " became ' major ' and fell back to None."""
    from engine.rules import parse_rule_file

    for severity, expected in (
        ('"major"', "major"),
        ('" major "', "major"),
        ("' minor '", "minor"),
        ("  blocker  ", "blocker"),
        ('"nonsense"', None),
    ):
        rule = parse_rule_file("s", f"---\nseverity: {severity}\n---\nbody\n")
        assert rule.severity == expected, severity


def test_rule_has_no_test_only_applies_to_wrapper_1453():
    """Regression #1453: Rule.applies_to was a test-only wrapper around
    _matches_normcased; production matches through rules_for_files."""
    from engine.rules import Rule as _Rule

    assert not hasattr(_Rule, "applies_to")


def test_parse_rule_file_inline_paths_respect_quotes_with_commas_367():
    """Regression #367: the inline paths list split on every comma, so a
    quoted glob containing a comma (a legal POSIX filename character, and
    what draft_rules' json.dumps emits) was shredded into two globs that
    scoped the wrong files. Split only on commas outside quotes, with
    JSON backslash escapes and single-quote/doubled-quote handling."""
    rule = parse_rule_file("r.md", '---\npaths: ["a,b.py", c.py]\n---\nbody')
    assert rule.paths == ("a,b.py", "c.py")

    rule = parse_rule_file(
        "r.md",
        "---\npaths: [" + json.dumps("dir/a,b.py") + "]\nseverity: major\n---\nbody",
    )
    assert rule.paths == ("dir/a,b.py",)
    assert rule.severity == "major"

    assert parse_rule_file("r.md", "---\npaths: ['x,y.py', z.py]\n---\nbody").paths == (
        "x,y.py",
        "z.py",
    )

    # Escaped quote inside a quoted comma item stays inside the item.
    tricky = 'a",b.py'
    rule = parse_rule_file(
        "r.md",
        "---\npaths: [" + json.dumps(tricky) + ', "q.py"]\n---\nbody',
    )
    assert rule.paths == (tricky, "q.py")

    # A doubled single quote (YAML escape) does not close the item.
    assert parse_rule_file(
        "r.md", "---\npaths: ['it''s,x.py', ok.py]\n---\nbody"
    ).paths == ("it''s,x.py", "ok.py")

    # Unterminated quote does not crash or drop the tail.
    rule = parse_rule_file("r.md", '---\npaths: ["a,b.py]\n---\nbody')
    assert rule.paths == ("a,b.py",)


def test_fetch_repo_rules_stops_fetching_after_budget_exhausted_295():
    """Regression #295: add(source, fetch(path)) evaluated fetch() before
    add checked the budget, so once the 8000-char rule budget was spent
    every remaining rule/auto file was still downloaded and discarded.
    The budget must be checked before fetching (like contracts)."""
    from engine.rules import AUTO_RULE_FILES, RULES_DIR

    big = "x" * (MAX_RULES_TOTAL_CHARS + 5000)
    github = FakeRulesGitHub(
        files={
            f"{RULES_DIR}/a.md": big,
            f"{RULES_DIR}/b.md": "second rule",
            f"{RULES_DIR}/c.md": "third rule",
            "AGENTS.md": "agent rule",
            "CLAUDE.md": "claude rule",
            ".cursorrules": "cursor rule",
        },
        listing=["a.md", "b.md", "c.md"],
    )
    _config, rules, _contracts = fetch_repo_rules(
        github, "owner/repo", BASE_SHA, 3, config=RepoConfig()
    )
    assert [r.source for r in rules] == [f"{RULES_DIR}/a.md"]
    assert github.paths == [f"{RULES_DIR}/a.md"]
    assert not any(auto in github.paths for auto in AUTO_RULE_FILES)


def test_bracket_heavy_rule_glob_parses_in_linear_time_1364():
    """Regression #1364: a bracket-heavy paths glob stalled
    parse_rule_file super-quadratically (the suffix scan called
    _class_start for every trailing "]"). A 1000-char glob now parses
    in well under the old >8s."""
    import time

    from engine.rules import _glob_literal_runs, parse_rule_file

    for depth in (100, 250, 500):
        glob = "[" * depth + "]" * depth
        # Semantics preserved: the leading `[` opens a complete class
        # (scanning to the first `]`), so the prefix stops there, while
        # the last `]]` are literals (no `[` can close at the very end).
        prefix, suffix = _glob_literal_runs(glob)
        assert prefix == ""  # starts with a class
        assert suffix == "]" * (depth - 2)
    started = time.perf_counter()
    rule_text = "---\npaths: [" + "[" * 1000 + "]" * 1000 + "]\n---\nbody\n"
    rule = parse_rule_file("s", rule_text)
    elapsed = time.perf_counter() - started
    assert rule.paths
    assert elapsed < 1.0


def test_globstar_variants_are_bounded_341():
    """Each `**/` doubles the variants, so a pathological glob must be capped."""
    from engine.rules import _MAX_GLOBSTAR_SEGMENTS, _globstar_zero_variants

    assert set(_globstar_zero_variants("**/" * 40 + "*.py")) == {"**/*.py", "*.py"}
    # Only the `**/` goes; the directories around it are still required.
    assert set(_globstar_zero_variants("a/**/b/**/c.py")) == {
        "a/**/b/**/c.py",
        "a/b/**/c.py",
        "a/**/b/c.py",
        "a/b/c.py",
    }
    many = "".join(f"**/d{i}/" for i in range(40)) + "*.py"
    assert len(_globstar_zero_variants(many)) == 2
    ok = "".join(f"**/d{i}/" for i in range(_MAX_GLOBSTAR_SEGMENTS)) + "*.py"
    assert len(_globstar_zero_variants(ok)) == 2**_MAX_GLOBSTAR_SEGMENTS
