"""TDD for engine.linked_issues: Closes/Fixes/Refs #N context (issue #19)."""

import json
import time

import pytest

from engine.linked_issues import (
    MAX_ISSUE_BODY_CHARS,
    MAX_LINKED_TOTAL_CHARS,
    fetch_linked_issues,
    parse_linked_issue_numbers,
)


def test_parse_linked_issue_numbers_keywords_and_lists():
    assert parse_linked_issue_numbers("Closes #123") == [123]
    assert parse_linked_issue_numbers("Fixes #1, #2 and #3") == [1, 2, 3]
    assert parse_linked_issue_numbers("Refs #42") == [42]
    assert parse_linked_issue_numbers("references #7") == [7]
    assert parse_linked_issue_numbers("RESOLVES #9") == [9]
    # GitHub's singular/past-tense closing keywords link too.
    assert parse_linked_issue_numbers("fix #5") == [5]
    assert parse_linked_issue_numbers("Fixed #6, closed #7, resolve #8") == [6, 7, 8]
    assert parse_linked_issue_numbers("Closes #1 and fixes #1 again") == [1]


def test_parse_linked_issue_numbers_colon_and_amp_semicolon_separators_297():
    """Regression #297: the tail regex allowed only [ \t], #N, ',' and
    'and', so 'Closes: #12', 'Closes #12 & #13', 'Closes #12; #13' and
    singular 'Reference #12' silently dropped linked issues."""
    assert parse_linked_issue_numbers("Closes: #12") == [12]
    assert parse_linked_issue_numbers("Closes: #12, #13") == [12, 13]
    assert parse_linked_issue_numbers("Closes:#12") == [12]
    assert parse_linked_issue_numbers("Closes #12 & #13") == [12, 13]
    assert parse_linked_issue_numbers("Closes #12; #13") == [12, 13]
    assert parse_linked_issue_numbers("Fixes #1, #2, and #3") == [1, 2, 3]
    assert parse_linked_issue_numbers("Reference #12") == [12]
    assert parse_linked_issue_numbers("Referenced #14, referenced #15") == [14, 15]
    assert parse_linked_issue_numbers("Ref #16") == [16]
    # Control: separators still stay on the keyword's line.
    assert parse_linked_issue_numbers("Closes #12 &\n#13") == [12]
    assert parse_linked_issue_numbers("Closes #12 android #13") == [12]


def test_linked_issues_require_ascii_digits():
    assert parse_linked_issue_numbers("Closes #١٢٣") == []
    assert parse_linked_issue_numbers("Fixes #१२३") == []
    assert parse_linked_issue_numbers("Refs #１２３") == []
    # Discard the whole mixed token, not just its non-ASCII suffix.
    assert parse_linked_issue_numbers("Fixes #1, #12٣ and #4") == [1, 4]


def test_parse_linked_issue_numbers_oxford_comma_231():
    """Regression #231: the list separator accepted `,` or `and` but not
    `, and`, so references after an Oxford-comma conjunction were
    silently dropped."""
    assert parse_linked_issue_numbers("Closes #1, and #2") == [1, 2]
    assert parse_linked_issue_numbers("Fixes #1, #2, and #3") == [1, 2, 3]
    assert parse_linked_issue_numbers("Closes #1, #2 and #3") == [1, 2, 3]
    assert parse_linked_issue_numbers("Closes #1 and #2") == [1, 2]
    assert parse_linked_issue_numbers("Closes #1, and #2, and #3") == [1, 2, 3]


def test_parse_linked_issue_numbers_ignores_bare_mentions():
    assert parse_linked_issue_numbers("See #99 for background") == []
    assert parse_linked_issue_numbers("no numbers here") == []
    assert parse_linked_issue_numbers("") == []
    assert parse_linked_issue_numbers(None) == []


def test_parse_linked_issue_numbers_list_stays_on_keyword_line():
    # Bare mentions on later lines are not continuations of the list.
    assert parse_linked_issue_numbers("Closes #12\n\n#34 is a duplicate") == [12]
    assert parse_linked_issue_numbers("Closes #12 #34") == [12, 34]


def test_parse_linked_issue_numbers_caps_at_fetch_limit():
    text = " ".join(f"Closes #{i}" for i in range(1, 20))
    assert parse_linked_issue_numbers(text) == [1, 2, 3, 4, 5]


def test_parse_linked_issue_numbers_skips_zero_issue_number():
    # Regression #941: the number>0 guard — #0 is not a real issue;
    # deleting the guard returns [0] for "Closes #0".
    assert parse_linked_issue_numbers("Closes #0") == []
    assert parse_linked_issue_numbers("Closes #0 and #2") == [2]
    assert parse_linked_issue_numbers("Fixes #1, #0") == [1]


class FakeIssueGitHub:
    def __init__(self, issues):
        self.issues = issues
        self.calls = []

    def get_issue(self, repo, number, installation_id):
        self.calls.append((repo, number, installation_id))
        issue = self.issues[number]
        if isinstance(issue, Exception):
            raise issue
        return issue


def test_fetch_linked_issues_returns_capped_title_body_state():
    github = FakeIssueGitHub(
        {
            42: {
                "number": 42,
                "title": "Crash on save",
                "body": "Stack trace...",
                "state": "open",
            },
            7: {"number": 7, "title": "Docs", "body": None},
        }
    )
    fetched = fetch_linked_issues(github, "owner/repo", [42, 7], 3)
    assert fetched == [
        {
            "number": 42,
            "title": "Crash on save",
            "body": "Stack trace...",
            "state": "open",
        },
        {"number": 7, "title": "Docs", "body": ""},
    ]
    assert github.calls == [("owner/repo", 42, 3), ("owner/repo", 7, 3)]


def test_fetch_linked_issues_degrades_per_issue():
    github = FakeIssueGitHub(
        {
            1: RuntimeError("404 Not Found"),
            2: {"number": 999, "title": "mismatched"},  # wrong number: skipped
            3: {"number": 3, "title": "Kept", "body": "Body"},
        }
    )
    fetched = fetch_linked_issues(github, "owner/repo", [1, 2, 3], 3)
    assert fetched == [{"number": 3, "title": "Kept", "body": "Body"}]


def test_fetch_linked_issues_enforces_total_budget():
    github = FakeIssueGitHub(
        {
            i: {"number": i, "title": f"t{i}", "body": "x" * MAX_ISSUE_BODY_CHARS}
            for i in (1, 2, 3)
        }
    )
    fetched = fetch_linked_issues(github, "owner/repo", [1, 2, 3], 3)
    assert sum(len(f["body"]) for f in fetched) <= MAX_LINKED_TOTAL_CHARS
    assert [f["number"] for f in fetched] == [1, 2]


def test_fetch_linked_issues_without_client_method_or_numbers():
    assert fetch_linked_issues(object(), "o/r", [1], 3) == []
    assert fetch_linked_issues(FakeIssueGitHub({}), "o/r", [], 3) == []


def test_fetch_linked_issues_runs_concurrently():
    """Regression #584: fetches were sequential (5 x latency on the
    critical path). With slow fakes the peak in-flight count must
    exceed 1 — structural proof, no wall-clock timing."""
    import threading
    import time

    class SlowGitHub:
        def __init__(self):
            self._lock = threading.Lock()
            self._in_flight = 0
            self.peak = 0

        def get_issue(self, repo, number, installation_id):
            with self._lock:
                self._in_flight += 1
                self.peak = max(self.peak, self._in_flight)
            try:
                time.sleep(0.2)
                return {"number": number, "title": f"t{number}", "body": "b"}
            finally:
                with self._lock:
                    self._in_flight -= 1

    github = SlowGitHub()
    fetched = fetch_linked_issues(github, "o/r", [1, 2, 3, 4, 5], 3)
    assert [f["number"] for f in fetched] == [1, 2, 3, 4, 5]
    assert github.peak >= 2, f"fetches ran sequentially (peak={github.peak})"


def test_fetch_linked_issues_deadline_returns_partial_results(monkeypatch):
    """Regression #584: one hung issue (client timeout 10s each, no
    overall deadline) blocked the rest for up to ~50s. Under a short
    deadline the fast issues return and the hung one degrades away."""
    import time

    import engine.linked_issues as linked_mod

    monkeypatch.setattr(linked_mod, "_FETCH_DEADLINE_S", 0.3)

    class HungGitHub:
        def get_issue(self, repo, number, installation_id):
            if number == 2:
                # Self-terminating hang: a broken implementation that
                # waits fails slowly (2s) instead of hanging forever.
                time.sleep(2.0)
            return {"number": number, "title": f"t{number}", "body": "b"}

    started = time.time()
    fetched = fetch_linked_issues(HungGitHub(), "o/r", [1, 2, 3], 3)
    elapsed = time.time() - started
    assert [f["number"] for f in fetched] == [1, 3]
    assert elapsed < 1.5, f"hung issue blocked the fetch for {elapsed:.2f}s"


def test_fetch_linked_issues_validates_and_dedupes_numbers():
    """#1251: bools/floats/duplicates must not reach get_issue or
    triple-charge the total budget."""
    calls = []

    class Gh:
        def get_issue(self, repo, number, installation_id):
            calls.append(number)
            return {"number": number, "title": "t", "body": "b"}

    out = fetch_linked_issues(Gh(), "o/r", [True, 1.0, 2, 2, 0, -3, "3", 3], 1)
    assert [e["number"] for e in out] == [2, 3]
    assert sorted(calls) == [2, 3]


def test_fetch_linked_issues_rejects_bytes_containers():
    """#1722: bytes/bytearray iterate as ints (b"123" -> 49, 50, 51),
    so treating one as issue numbers silently fetched unrelated
    issues. It must degrade to no context with zero get_issue calls,
    like the str case."""

    class Gh:
        def __init__(self):
            self.calls = []

        def get_issue(self, repo, number, installation_id):
            self.calls.append(number)
            return {"number": number, "title": "t", "body": "b"}

    for container in (b"123", bytearray(b"12")):
        gh = Gh()
        assert fetch_linked_issues(gh, "o/r", container, 1) == []
        assert gh.calls == []

    # List/tuple/set inputs are unaffected.
    gh = Gh()
    out = fetch_linked_issues(gh, "o/r", (1, 2), 1)
    assert [e["number"] for e in out] == [1, 2]


def test_fetch_linked_issues_rejects_bool_float_response_numbers():
    """#1721: True == 1 and 1.0 == 1, so a loose != check accepts a
    bool/float response number as the requested issue; only a real
    int equal to the requested number passes."""
    github = FakeIssueGitHub(
        {
            1: {"number": True, "title": "bool", "body": "b"},
            2: {"number": 2.0, "title": "float", "body": "b"},
            3: {"number": "3", "title": "str", "body": "b"},
            4: {"number": 4, "title": "int", "body": "b"},
        }
    )
    fetched = fetch_linked_issues(github, "o/r", [1, 2, 3, 4], 1)
    assert fetched == [{"number": 4, "title": "int", "body": "b"}]


def test_parse_linked_issue_numbers_huge_ref_never_raises():
    """Regression #1238: a >4300-digit reference raised ValueError
    from int() (Python's int-string limit), escaping the worker's
    best-effort '_linked_issues' context and blocking the job.
    Over-long runs are skipped; a normal reference still parses."""
    from engine.linked_issues import parse_linked_issue_numbers

    assert parse_linked_issue_numbers("Closes #" + "9" * 5000) == []
    assert parse_linked_issue_numbers("Closes #12") == [12]
    assert parse_linked_issue_numbers("Closes #12, fixes #" + "9" * 5000) == [12]


def test_parse_linked_issue_numbers_ignores_code_spans_fences_and_indented_blocks():
    """Regression #1039: `Closes #N` documented inside a code span, a
    fenced block, or a blank-line-preceded indented block is not a real
    closing reference — it must not trigger phantom fetches or crowd
    real references out of the cap."""
    # Issue repros.
    assert parse_linked_issue_numbers("Use e.g. `Closes #123` in your PR body") == []
    assert parse_linked_issue_numbers("```text\nCloses #42\n```") == []
    assert (
        parse_linked_issue_numbers(
            "Commit message template:\n\n    Closes #ISSUE_NUMBER\n\nand `Fixes #7` inline."
        )
        == []
    )
    # Probe matrix.
    assert (
        parse_linked_issue_numbers(
            "Example commit message:\n\n    Fixes #42 and closes #43\n"
        )
        == []
    )
    assert (
        parse_linked_issue_numbers(
            "Badges section README excerpt:\n```\nCloses #99\n```"
        )
        == []
    )
    # Regression contract: plain prose (and a prose ref beside a code
    # span) still parses, exactly once for a shared number.
    assert parse_linked_issue_numbers("Closes #5") == [5]
    assert parse_linked_issue_numbers("fixes #1, resolves #2") == [1, 2]
    assert parse_linked_issue_numbers("Closes #5 and `Fixes #7` inline") == [5]
    assert parse_linked_issue_numbers("Closes #5 [`Fixes #5`]") == [5]
    # Pathological input degrades gracefully, never raises.
    # #2291: a mid-line run is not a fence and, unmatched, is literal
    # prose (not a span that blanks the rest of its paragraph), so the
    # next line's `Fixes #9` is still a real reference.
    assert parse_linked_issue_numbers("Closes #3 and ```\nFixes #9") == [3, 9]
    assert parse_linked_issue_numbers("Closes #3 ` stray Fixes #9") == [3, 9]
    # Review regressions (#1039): double-backtick and multiline spans,
    # indented blocks with internal blank lines / at start-of-text,
    # and 1-3-space prose that is NOT an indented code block.
    assert parse_linked_issue_numbers("``Closes #123`` double") == []
    assert (
        parse_linked_issue_numbers("`Closes #123\nstill code Fixes #124` after") == []
    )
    assert (
        parse_linked_issue_numbers("Example:\n\n    Closes #42\n\n    Fixes #43\n")
        == []
    )
    assert parse_linked_issue_numbers("    Closes #42\n\n    Fixes #43\n") == []
    assert parse_linked_issue_numbers("Summary:\n\n  Closes #123") == [123]
    assert parse_linked_issue_numbers("Intro:\n\n  - Closes #5") == [5]

    # Review regressions round 2 (#1039): variable-length/tilde fences,
    # spans not crossing paragraph boundaries, CRLF/space blank lines.
    assert parse_linked_issue_numbers("````\n```\nCloses #42\n```\n````") == []
    assert parse_linked_issue_numbers("~~~\nCloses #42\n~~~") == []
    assert parse_linked_issue_numbers("`stray\n\nCloses #5 and `Fixes #7`") == [5]
    assert parse_linked_issue_numbers("Example:\r\n\r\n    Closes #42") == []
    assert parse_linked_issue_numbers("Example:\n   \n    Closes #42") == []
    assert parse_linked_issue_numbers("```\nCloses #42\n````\nCloses #5") == [5]
    assert parse_linked_issue_numbers("```\r\nCloses #42\r\n```\r\nCloses #5") == [5]
    assert parse_linked_issue_numbers("```Closes #1``` Closes #2") == [2]
    assert parse_linked_issue_numbers(
        "```code```\nCloses #5\n```\nCloses #42\n```\nCloses #6"
    ) == [5, 6]
    assert parse_linked_issue_numbers("Summary:\n\n  `x` Closes #5") == [5]
    assert parse_linked_issue_numbers("Text ``` stray\n\nCloses #5") == [5]
    assert parse_linked_issue_numbers("    ~~~\n\nCloses #5") == [5]
    assert parse_linked_issue_numbers("    ~~~\nCloses #5") == [5]
    assert (
        parse_linked_issue_numbers("~~~\nCloses #42\n~~~ Closes #43\nCloses #5") == []
    )
    assert parse_linked_issue_numbers("~~~Closes #42~~~\nCloses #5") == []
    # Review regression #2139: a closing fence must use the opener's own
    # fence char and nothing but spaces/tabs after the run, so mixed-char
    # lines like ```` ```~ ```` are content and do not close the block.
    assert parse_linked_issue_numbers("```\nCloses #1\n```~\nCloses #2\n") == []
    assert parse_linked_issue_numbers("```\nCloses #1\n```~ \nCloses #2\n") == []
    assert parse_linked_issue_numbers("~~~\nCloses #1\n~~~`\nCloses #2\n") == []
    # A same-char longer run still closes, and genuine closers after a
    # mixed-char line are still recognised once the block really ends.
    assert parse_linked_issue_numbers(
        "```\nCloses #1\n```~\nCloses #2\n```\nCloses #3"
    ) == [3]


def test_parse_linked_issue_numbers_tab_indented_run_is_not_a_fence_2293():
    """Regression #2293: a tab is 4-column indentation (CommonMark
    §2.2), so a tab-prefixed run is an indented code line, not a fence
    opener — accepting it blanked a real `Closes #1` between it and the
    next run and left `Closes #2` (inside the unterminated fence) as
    prose."""
    assert parse_linked_issue_numbers("\t```\nCloses #1\n```\nCloses #2") == [1]
    # A space-indented run IS still a fence opener (<=3 spaces).
    assert parse_linked_issue_numbers(" ```\nCloses #1\n ```\nCloses #2") == [2]
    # A tab-indented run is not a CLOSER either: it is indented code
    # INSIDE the open fence, so the fence runs to EOF and swallows both.
    assert parse_linked_issue_numbers("```\nCloses #1\n\t```\nCloses #2") == []


def test_parse_linked_issue_numbers_require_same_length_maximal_span_2292():
    """Regression #2292: a code span closes only on a MAXIMAL backtick run
    of the opener's own length (CommonMark §6.1). `Closes #99` followed by
    a longer `` run is literal prose, so #99 is a real reference."""
    assert parse_linked_issue_numbers("Closes #1 `Closes #99`` Closes #2") == [1, 99, 2]
    # A proper same-length span is still code.
    assert parse_linked_issue_numbers("Closes #1 ``Closes #99`` Closes #2") == [1, 2]
    assert parse_linked_issue_numbers("Closes #1 `Closes #99` Closes #2") == [1, 2]


def test_parse_linked_issue_numbers_inline_span_honours_backslash_escapes_2323():
    """Regression #2323: backslash-escaped backticks are literal prose
    outside a code span, not openers. Escapes are counted by parity: a
    doubled backslash leaves the span real. Inside a code span escapes
    do not apply (CommonMark §2.4/§6.1), so its next matching run closes
    it and the text after that backtick is prose again."""
    from engine.linked_issues import parse_linked_issue_numbers

    assert parse_linked_issue_numbers("\\`Closes #42\\`\n\nFixes #43") == [42, 43]
    assert parse_linked_issue_numbers("\\`Closes #42`\n\nFixes #43") == [42, 43]
    assert parse_linked_issue_numbers("\\`Closes #42 and Fixes #43\\`") == [42, 43]
    assert parse_linked_issue_numbers("`code \\` Closes #42` Fixes #43") == [42, 43]
    # Control: the doubled backslash is a literal backslash, so the
    # span is real and #42 inside it stays code.
    assert parse_linked_issue_numbers("\\\\`Closes #42` Fixes #43") == [43]


def test_parse_linked_issue_numbers_container_prefixed_fences_2321():
    """Regression #2321: a fenced block inside a list item or blockquote
    is still a fence. Its content must not leak (phantom issue fetch),
    and its closing fence line must not be misread as an unterminated
    opener that blanks every real reference after it."""
    from engine.linked_issues import parse_linked_issue_numbers

    assert parse_linked_issue_numbers("- ```\n  Closes #42\n  ```\n\nFixes #43") == [43]
    assert parse_linked_issue_numbers("* ```\n  Closes #42\n  ```\n\nFixes #43") == [43]
    assert parse_linked_issue_numbers("1. ```\n   Closes #42\n   ```\n\nFixes #43") == [
        43
    ]
    assert parse_linked_issue_numbers("- ~~~\n  Closes #42\n  ~~~\n\nFixes #43") == [43]
    assert parse_linked_issue_numbers("- ```\nCloses #42\n```\n\nFixes #43") == [43]
    assert parse_linked_issue_numbers("- ```\n  Closes #42\n  ```\n- Fixes #43") == [43]
    assert parse_linked_issue_numbers("> ```\n> Closes #42\n\n> ```\n\nFixes #43") == [
        43
    ]
    # Backtick fences with a backtick in the info string are not valid
    # openers (CommonMark §4.5) and must never blank following references.
    assert parse_linked_issue_numbers("``` ```\n\nCloses #42") == [42]
    assert parse_linked_issue_numbers("```a`b\n\nFixes #43") == [43]
    # Up to three spaces of indentation before an unterminated opener
    # still count (the container-stripping must not lose that allowance).
    for indent in ("", " ", "  ", "   "):
        assert parse_linked_issue_numbers(f"{indent}```\nCloses #42") == []


def test_parse_linked_issue_numbers_accepts_unicode_horizontal_whitespace_1417():
    """Regression #1417: keyword references separated by Unicode
    horizontal whitespace (NBSP/em-space from web/Word paste) were
    missed and list items lost; newlines still must not continue a list."""
    assert parse_linked_issue_numbers("Closes\u00a0#5") == [5]
    assert parse_linked_issue_numbers("Closes\u2003#5") == [5]
    assert parse_linked_issue_numbers("Closes #1,\u00a0#2") == [1, 2]
    assert parse_linked_issue_numbers("Fixes #1\u00a0and\u00a0#2") == [1, 2]
    # Same-line only: a next-line reference is not swept in.
    assert parse_linked_issue_numbers("Closes #1\n#2") == [1]
    # Every Unicode line boundary splitlines() recognizes is excluded
    # from the horizontal class, not just \r/\n (#1417 Pascal review).
    for sep in ("\u2028", "\u2029", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85"):
        assert parse_linked_issue_numbers(f"Closes #1{sep}#2") == [1], repr(sep)
        assert parse_linked_issue_numbers(f"Closes{sep}#7") == [], repr(sep)


def test_parse_linked_issue_numbers_singular_ref_reference_446():
    """Regression #446: singular ref/reference keywords link like plurals."""
    from engine.linked_issues import parse_linked_issue_numbers

    assert parse_linked_issue_numbers("ref #7") == [7]
    assert parse_linked_issue_numbers("reference #8") == [8]
    assert parse_linked_issue_numbers("refs #9") == [9]
    assert parse_linked_issue_numbers("references #10") == [10]
    assert parse_linked_issue_numbers("Ref #11 and References #12") == [11, 12]


def test_fetch_linked_issues_whole_list_serialization_fits_budget_641():
    """Regression #641: the fetcher charged each entry's serialized size
    but not the JSON list envelope ("[]" plus one "," per separator), so
    the serialized payload returned to the prompt could exceed the
    documented total by a few bytes. The whole json.dumps(list) must fit."""
    import json

    from engine.linked_issues import _utf8_len

    class GitHub:
        def get_issue(self, repo, number, installation_id):
            return {
                "number": number,
                "title": "T" * 100,
                "body": "B" * 4000,
                "state": "open",
            }

    fetched = fetch_linked_issues(GitHub(), "owner/repo", [1, 2, 3, 4, 5], 3)
    assert len(fetched) >= 1
    assert _utf8_len(json.dumps(fetched, ensure_ascii=False)) <= MAX_LINKED_TOTAL_CHARS
    # A budget too small for the brackets yields nothing, never a 2-byte
    # overrun.
    assert fetch_linked_issues(GitHub(), "owner/repo", [1], 3, total_chars=2) == []


def test_parse_linked_issue_refs_carries_cross_repo_qualifier_366():
    """Regression #366: GitHub closing keywords accept qualified
    owner/repo#N references, but the parser required a bare #N and
    silently ignored them. parse_linked_issue_refs preserves the
    qualifier (None = the PR's own repo) so the fetcher can target the
    right repo instead of substituting the PR's same-numbered issue."""
    from engine.linked_issues import parse_linked_issue_refs

    assert parse_linked_issue_refs("Closes other-org/other-repo#7") == [
        ("other-org/other-repo", 7)
    ]
    assert parse_linked_issue_refs("Fixes my-org/my-repo#7, closes #8") == [
        ("my-org/my-repo", 7),
        (None, 8),
    ]
    assert parse_linked_issue_refs("Closes #8") == [(None, 8)]
    # Same number in two different repos are distinct references.
    assert parse_linked_issue_refs("Closes #7 and other/repo#7") == [
        (None, 7),
        ("other/repo", 7),
    ]
    # Qualified references no longer vanish from parse_linked_issue_numbers.
    assert parse_linked_issue_numbers("Closes other-org/other-repo#7") == [7]
    assert parse_linked_issue_numbers("Fixes my-org/my-repo#7, closes #8") == [7, 8]
    # Bare mentions without a keyword are still ignored.
    assert parse_linked_issue_refs("See other-org/other-repo#7") == []
    # Non-ASCII / oversized digit runs are still rejected.
    assert parse_linked_issue_refs("Closes o/r#12٣") == []
    assert parse_linked_issue_refs("Closes o/r#" + "9" * 5000) == []
    # Cap still applies across qualified and bare refs.
    many = "Closes " + ", ".join(f"o/r{i}#{i + 1}" for i in range(6))
    refs = parse_linked_issue_refs(many)
    assert len(refs) == 5
    assert refs[0] == ("o/r0", 1)
    assert parse_linked_issue_numbers(many) == [1, 2, 3, 4, 5]


def test_fetch_linked_issues_qualified_ref_uses_its_repo_366():
    """Regression #366: a qualified (repo, number) ref must fetch from
    that repo (and report it alongside the issue), never from the PR's
    repo; plain ints keep fetching from the default repo. Malformed
    repo qualifiers are skipped, and the same number in different repos
    is kept distinct."""
    calls = []

    class Gh:
        def get_issue(self, repo, number, installation_id):
            calls.append((repo, number, installation_id))
            return {"number": number, "title": f"t@{repo}", "body": "b"}

    out = fetch_linked_issues(
        Gh(),
        "owner/repo",
        [("other-org/other-repo", 7), (None, 8), 8, ("other-org/other-repo", 7)],
        3,
    )
    assert calls == [
        ("other-org/other-repo", 7, 3),
        ("owner/repo", 8, 3),
    ]
    assert out == [
        {
            "number": 7,
            "title": "t@other-org/other-repo",
            "body": "b",
            "repo": "other-org/other-repo",
        },
        {"number": 8, "title": "t@owner/repo", "body": "b"},
    ]

    calls.clear()
    bad = fetch_linked_issues(
        Gh(),
        "owner/repo",
        [("../escape", 9), ("a/b/c", 9), (42, 9), ("other/repo", True)],
        1,
    )
    assert bad == [] and calls == []


def test_parse_linked_issue_numbers_tilde_fence_needs_at_least_opener_run_2290():
    """Regression #2290: a closing fence is at least as long as its
    opener for tildes too (CommonMark §4.5), so a 4-tilde line inside a
    5-tilde fence is content — backing the closer off closed it early and
    leaked `Closes #43` from inside the block."""
    assert parse_linked_issue_numbers("~~~~~\nCloses #42\n~~~~\nCloses #43\n") == []
    # A run at least as long as the opener closes normally.
    assert parse_linked_issue_numbers("~~~~~\nCloses #42\n~~~~~\nCloses #43\n") == [43]


def test_parse_linked_issue_numbers_midline_run_is_literal_prose_2291():
    """Regression #2291: a mid-line run that is not a fence opener is
    literal prose — tildes never form an inline span, and an unmatched
    backtick run is literal too — so a real `Closes #N` after it in the
    same paragraph is still a closing reference."""
    assert parse_linked_issue_numbers("See ~~~ approx, Closes #42") == [42]
    assert parse_linked_issue_numbers("Use ``` fences here, Closes #42") == [42]
    # An indented-block / bad-info-string run stays literal as well.
    assert parse_linked_issue_numbers("Text ~~~x\n\nCloses #5") == [5]
    # A genuine unterminated fence still swallows its tail.
    assert parse_linked_issue_numbers("```\nCloses #42") == []


def test_parse_linked_issue_numbers_tab_stop_indented_code_2322():
    """Regression #2322: 1-3 spaces then a tab reach column 4 (tab
    stops, CommonMark §2.2), so those lines are indented code too — the
    regex matched only 4 spaces or a column-0 tab and leaked their refs."""
    for indent in (" ", "  ", "   "):
        assert parse_linked_issue_numbers(
            f"Example:\n\n{indent}\tCloses #42\n\nFixes #43"
        ) == [43], indent
    assert parse_linked_issue_numbers(
        "Example:\n\n    first code\n  \tCloses #42\n\nFixes #43"
    ) == [43]
    # Controls: a column-0 tab and 4 spaces still blank; a 1-3-space
    # pure-space prose continuation is NOT indented code.
    assert parse_linked_issue_numbers("Example:\n\n\tCloses #42\n\nFixes #43") == [43]
    assert parse_linked_issue_numbers("Example:\n\n    Closes #42\n\nFixes #43") == [43]
    assert parse_linked_issue_numbers("Example:\n\n   Closes #42\n\nFixes #43") == [
        42,
        43,
    ]


def test_parse_linked_issue_numbers_linear_on_pathological_fence_runs():
    """Regression #1792/#1824: the fence passes must stay linear.

    A single line of 65k tildes (GitHub's PR-body cap) and 50k of
    repeated ``` openers used to cost ~2s and ~5s of worker CPU per
    review in `_FENCED_BLOCK_RE` backtracking and per-run scans to
    end-of-text. Both shapes now take one pass; the bound is loose
    enough for a slow CI runner and still fails on the quadratic code.
    """
    budget = 1.5
    started = time.monotonic()
    assert parse_linked_issue_numbers("~" * 65000 + "\nCloses #1\n") == []
    assert time.monotonic() - started < budget

    started = time.monotonic()
    assert parse_linked_issue_numbers("```a\n" * 10000) == []
    assert time.monotonic() - started < budget


def test_parse_linked_issue_numbers_linear_on_unterminated_html_comments_3058():
    """Regression #3058: HTML-comment stripping must stay linear.

    An unterminated ``<!--`` run at GitHub's 64KB PR-body cap used to
    cost ~4.1s in ``_HTML_COMMENT_RE`` backtracking (every opener
    rescanned to EOF). The linear ``str.find`` scan handles it in one
    pass; the bound is loose enough for a slow CI runner and still
    fails on the quadratic code.
    """
    budget = 1.5
    started = time.monotonic()
    assert parse_linked_issue_numbers("<!--" * 16384 + "\nCloses #123") == [123]
    assert time.monotonic() - started < budget

    started = time.monotonic()
    assert parse_linked_issue_numbers("<!--x" * 12000 + "\nCloses #7") == [7]
    assert time.monotonic() - started < budget


def test_parse_linked_issue_numbers_closed_html_comments_still_blanked_3058():
    """The linear scanner keeps the #1418 closed-comment behaviour."""
    assert parse_linked_issue_numbers("<!-- Closes #5 -->") == []
    assert parse_linked_issue_numbers("<!-- a -->\nCloses #4\n<!-- Closes #6 -->") == [
        4
    ]
    assert parse_linked_issue_numbers("<!-- unterminated\nCloses #8") == [8]


def test_parse_linked_issue_numbers_large_closed_fence_body_keeps_real_refs():
    """The linear fence scan still separates closed fences from prose in
    a large body: references inside thousands of closed blocks are
    ignored while the prose reference beside them survives."""
    blocks = "```text\nCloses #99\n```\n"
    body = blocks * 2000 + "Closes #7\n" + blocks * 500
    assert parse_linked_issue_numbers(body) == [7]


def test_fetch_linked_issues_budgets_body_in_utf8_bytes_2094():
    """Regression #2094: the total linked-issue budget is UTF-8 bytes,
    so CJK bodies ship 8000 bytes total, not 24000."""
    from engine.linked_issues import _utf8_len

    class GitHub:
        def get_issue(self, repo, number, installation_id):
            return {"number": number, "title": "t", "body": "中" * 4000}

    fetched = fetch_linked_issues(GitHub(), "owner/repo", [1, 2, 3], 3)
    assert fetched
    assert sum(_utf8_len(f["body"]) for f in fetched) <= MAX_LINKED_TOTAL_CHARS
    assert all(f["body"].encode("utf-8").decode("utf-8") == f["body"] for f in fetched)
    assert _utf8_len(fetched[0]["body"]) <= MAX_ISSUE_BODY_CHARS


def test_fetch_linked_issues_charges_title_and_overhead_to_budget_2094():
    """Regression #2094 review: linked-issue titles and JSON overhead
    count against the total byte budget, so a huge title cannot ship
    arbitrary bytes beside the budgeted body."""
    import json

    from engine.linked_issues import _utf8_len

    class GitHub:
        def get_issue(self, repo, number, installation_id):
            return {"number": number, "title": "题" * 5000, "body": "中" * 5000}

    fetched = fetch_linked_issues(GitHub(), "owner/repo", [1, 2, 3], 3)
    assert fetched
    total = sum(_utf8_len(json.dumps(entry, ensure_ascii=False)) for entry in fetched)
    assert total <= MAX_LINKED_TOTAL_CHARS
    for entry in fetched:
        assert _utf8_len(entry["title"]) <= MAX_LINKED_TOTAL_CHARS
        assert _utf8_len(entry["body"]) <= MAX_ISSUE_BODY_CHARS


def test_fetch_linked_issues_title_only_fits_tiny_budget_2094():
    """A title larger than the whole budget is truncated or skipped,
    never emitted whole."""
    import json

    from engine.linked_issues import _utf8_len

    class GitHub:
        def get_issue(self, repo, number, installation_id):
            return {"number": number, "title": "A" * 500, "body": "b"}

    fetched = fetch_linked_issues(GitHub(), "owner/repo", [1], 3, total_chars=120)
    assert len(fetched) == 1
    assert len(fetched[0]["title"]) < 120
    assert _utf8_len(json.dumps(fetched[0], ensure_ascii=False)) <= 120
    assert fetch_linked_issues(GitHub(), "owner/repo", [1], 3, total_chars=10) == []


def test_fetch_linked_issues_charges_oversized_state_2094():
    """Regression #2094 review: an oversized state string is capped and
    charged against the total byte budget too."""
    import json

    from engine.linked_issues import _utf8_len

    class GitHub:
        def get_issue(self, repo, number, installation_id):
            return {
                "number": number,
                "title": "t",
                "body": "b",
                "state": "开" * 5000,
            }

    fetched = fetch_linked_issues(GitHub(), "owner/repo", [1, 2], 3)
    assert fetched
    total = sum(_utf8_len(json.dumps(entry, ensure_ascii=False)) for entry in fetched)
    assert total <= MAX_LINKED_TOTAL_CHARS
    for entry in fetched:
        assert (
            _utf8_len(json.dumps(entry, ensure_ascii=False)) <= MAX_LINKED_TOTAL_CHARS
        )


def test_fetch_linked_issues_multibyte_shrink_terminates_2094():
    """Regression #2094 review: shrinking a multi-byte title/body against
    the byte budget must terminate for every budget residue, including
    excesses smaller than a code point."""
    from engine.linked_issues import _utf8_len

    class GitHub:
        def get_issue(self, repo, number, installation_id):
            return {
                "number": number,
                "title": "中" * 100,
                "body": "文" * 1000,
                "state": "开",
            }

    for total_chars in range(60, 140):
        fetched = fetch_linked_issues(
            GitHub(), "owner/repo", [1], 3, total_chars=total_chars
        )
        if total_chars >= 80:
            assert fetched and fetched[0]["title"]
        for entry in fetched:
            assert _utf8_len(json.dumps(entry, ensure_ascii=False)) <= total_chars


def test_fetch_linked_issues_deadline_threads_are_daemon(monkeypatch):
    """Regression #1436: deadline-expired fetches stranded non-daemon
    ThreadPoolExecutor workers that accumulated per call and blocked
    interpreter exit. Workers must be daemon threads."""
    import threading
    import time

    import engine.linked_issues as linked_mod

    monkeypatch.setattr(linked_mod, "_FETCH_DEADLINE_S", 0.2)
    release = threading.Event()
    entered = threading.Event()

    class HungGitHub:
        def get_issue(self, repo, number, installation_id):
            entered.set()
            release.wait(2.0)
            return {"number": number, "title": "t", "body": "b"}

    started = time.time()
    try:
        fetched = fetch_linked_issues(HungGitHub(), "o/r", [1, 2, 3], 3)
        elapsed = time.time() - started
        assert fetched == []
        assert elapsed < 1.0
        workers = [
            t for t in threading.enumerate() if t.name.startswith("linked-issue-")
        ]
        assert workers, "expected an in-flight fetch after the deadline"
        assert all(t.daemon for t in workers), "fetch workers must be daemon"
    finally:
        release.set()


def test_fetch_linked_issues_caps_concurrent_workers_and_late_results(monkeypatch):
    """Regression #2683: raising max_issues must not spawn one thread per
    number — at most MAX_LINKED_ISSUES fetches run concurrently — and a
    worker that finishes after the caller returned must not mutate the
    returned snapshot."""
    import threading

    import engine.linked_issues as linked_mod

    class SlowGitHub:
        def __init__(self):
            self.active = 0
            self.peak = 0
            self.guard = threading.Lock()

        def get_issue(self, repo, number, installation_id):
            with self.guard:
                self.active += 1
                self.peak = max(self.peak, self.active)
            threading.Event().wait(0.05)
            with self.guard:
                self.active -= 1
            return {"number": number, "title": "t", "body": "b"}

    gh = SlowGitHub()
    fetched = fetch_linked_issues(gh, "o/r", list(range(1, 13)), 3, max_issues=12)
    assert [i["number"] for i in fetched] == list(range(1, 13))
    assert gh.peak <= linked_mod.MAX_LINKED_ISSUES


def test_parse_linked_issue_numbers_ignores_html_comments_1418():
    """Regression #1418: Closes #N inside an HTML comment (PR-template
    boilerplate, non-rendered) was parsed, fetched, and injected into
    the prompt ahead of real references."""
    assert parse_linked_issue_numbers("<!-- Closes #5 -->") == []
    assert parse_linked_issue_numbers(
        "<!-- template: Closes #123 -->\nReal fix. Closes #9"
    ) == [9]
    assert parse_linked_issue_numbers("<!--\nFixes #44\n-->Closes #3") == [3]


def test_fetch_linked_issues_rejects_bad_budget_params_1370():
    """Regression #1370: budget params were unvalidated — floats/strings
    raised TypeError and negative max_issues silently mis-sliced."""
    calls = []

    class Gh:
        def get_issue(self, repo, number, installation_id):
            calls.append(number)
            return {"number": number, "title": "t", "body": "b"}

    for name in ("max_issues", "per_issue_chars", "total_chars"):
        for bad in (-1, 2.5, "2", True, None):
            with pytest.raises(ValueError, match=name):
                fetch_linked_issues(Gh(), "o/r", [1, 2], 3, **{name: bad})
    assert calls == []
    # Zero is valid and degrades to no results.
    assert fetch_linked_issues(Gh(), "o/r", [1, 2], 3, max_issues=0) == []
    assert fetch_linked_issues(Gh(), "o/r", [1, 2], 3, total_chars=0) == []


def test_fetch_linked_issues_non_iterable_numbers_container_1439():
    """Regression #1439: a non-iterable numbers container (int/None/
    object/str/bytes) degrades to [] instead of raising raw TypeError."""

    class FakeGitHub:
        def get_issue(self, repo, number, installation_id):
            raise AssertionError("must not fetch for a non-container")

    github = FakeGitHub()
    for bad in (123, None, object(), "12", b"12"):
        assert fetch_linked_issues(github, "o/r", bad, 1) == []


def test_fetch_linked_issues_accepts_general_iterables_1439():
    """Regression #1439 (Pascal review): the guard must not narrow the
    accepted container set to four concrete types; generators, ranges,
    dict_keys and custom sequences still fetch."""

    class GitHub:
        def get_issue(self, repo, number, installation_id):
            return {"number": number, "title": "t", "body": "b", "state": "open"}

    github = GitHub()
    for container in (range(1, 3), {1: "a", 2: "b"}.keys(), iter([1, 2])):
        fetched = fetch_linked_issues(github, "o/r", container, 1)
        assert [entry["number"] for entry in fetched] == [1, 2]

    class Seq:
        def __iter__(self):
            return iter([1, 2])

    fetched = fetch_linked_issues(github, "o/r", Seq(), 1)
    assert [entry["number"] for entry in fetched] == [1, 2]


def test_parse_linked_issue_numbers_ignores_comment_openers_inside_code_3059():
    """Regression #3059: an unmatched `<!--` inside a fenced/indented code
    block or inline code span must not pair with a later `-->` and swallow
    real closing keywords in prose between them."""
    fenced = (
        "How we write docs:\n\n"
        "```\n<!--\n```\n\n"
        "Closes #42\n\n"
        "Some note: use --> to close a comment.\n"
    )
    assert parse_linked_issue_numbers(fenced) == [42]

    indented = (
        "Example of a comment start:\n\n"
        "    <!--\n\n"
        "Closes #42 and later a close marker --> appears in the doc."
    )
    assert parse_linked_issue_numbers(indented) == [42]

    inline = "Start with `<!--`, then Closes #42, end with `-->`."
    assert parse_linked_issue_numbers(inline) == [42]
