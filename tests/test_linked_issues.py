"""TDD for engine.linked_issues: Closes/Fixes/Refs #N context (issue #19)."""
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
    github = FakeIssueGitHub({
        42: {"number": 42, "title": "Crash on save", "body": "Stack trace...",
             "state": "open"},
        7: {"number": 7, "title": "Docs", "body": None},
    })
    fetched = fetch_linked_issues(github, "owner/repo", [42, 7], 3)
    assert fetched == [
        {"number": 42, "title": "Crash on save", "body": "Stack trace...", "state": "open"},
        {"number": 7, "title": "Docs", "body": ""},
    ]
    assert github.calls == [("owner/repo", 42, 3), ("owner/repo", 7, 3)]


def test_fetch_linked_issues_degrades_per_issue():
    github = FakeIssueGitHub({
        1: RuntimeError("404 Not Found"),
        2: {"number": 999, "title": "mismatched"},  # wrong number: skipped
        3: {"number": 3, "title": "Kept", "body": "Body"},
    })
    fetched = fetch_linked_issues(github, "owner/repo", [1, 2, 3], 3)
    assert fetched == [{"number": 3, "title": "Kept", "body": "Body"}]


def test_fetch_linked_issues_enforces_total_budget():
    github = FakeIssueGitHub({
        i: {"number": i, "title": f"t{i}", "body": "x" * MAX_ISSUE_BODY_CHARS}
        for i in (1, 2, 3)
    })
    fetched = fetch_linked_issues(github, "owner/repo", [1, 2, 3], 3)
    assert sum(len(f["body"]) for f in fetched) <= MAX_LINKED_TOTAL_CHARS
    assert [f["number"] for f in fetched] == [1, 2]


def test_fetch_linked_issues_without_client_method_or_numbers():
    assert fetch_linked_issues(object(), "o/r", [1], 3) == []
    assert fetch_linked_issues(FakeIssueGitHub({}), "o/r", [], 3) == []
