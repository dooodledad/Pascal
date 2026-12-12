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


def test_linked_issues_require_ascii_digits():
    assert parse_linked_issue_numbers("Closes #١٢٣") == []
    assert parse_linked_issue_numbers("Fixes #१२३") == []
    assert parse_linked_issue_numbers("Refs #１２３") == []
    # Discard the whole mixed token, not just its non-ASCII suffix.
    assert parse_linked_issue_numbers("Fixes #1, #12٣ and #4") == [1, 4]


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
