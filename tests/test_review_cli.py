"""TDD for scripts/review.py: the local pre-push CLI (issue #16)."""

import json
import os
import shlex
import subprocess
import tempfile

import pytest

from engine.config import Settings
from engine.prompt import PROMPT_VERSION
from engine.schema import Comment
from scripts import review as cli

SAMPLE_DIFF = """\
diff --git a/src/a.py b/src/a.py
index 1111111..2222222 100644
--- a/src/a.py
+++ b/src/a.py
@@ -1,2 +1,3 @@
 x = 1
+unsafe()
 y = 2
diff --git a/old.py b/new.py
similarity index 90%
rename from old.py
rename to new.py
--- a/old.py
+++ b/new.py
@@ -5 +5 @@
-old
+new
diff --git a/gone.py b/gone.py
deleted file mode 100644
--- a/gone.py
+++ /dev/null
@@ -1 +0,0 @@
-x
diff --git a/logo.png b/logo.png
index 1111111..2222222 100644
Binary files a/logo.png and b/logo.png differ
"""


def _comment(**kw):
    base = dict(
        path="src/a.py",
        line=2,
        severity="minor",
        category="correctness",
        title="Issue",
        body="Details.",
        confidence=0.9,
    )
    base.update(kw)
    return Comment(**base)


def test_parse_unified_diff_splits_files_and_keeps_hunks():
    files = cli.parse_unified_diff(SAMPLE_DIFF)
    by_name = {f["filename"]: f["patch"] for f in files}
    assert by_name["src/a.py"].startswith("@@ -1,2 +1,3 @@")
    assert "+unsafe()" in by_name["src/a.py"]
    # Rename takes the new path; deletion takes the old one.
    assert by_name["new.py"].startswith("@@ -5 +5 @@")
    assert by_name["gone.py"].startswith("@@ -1 +0,0 @@")
    # Binary file: present, but no hunks to review.
    assert by_name["logo.png"] == ""


COMBINED_DIFF = (
    "diff --cc f.py\n"
    "index 1,2..3\n"
    "--- a/f.py\n"
    "+++ b/f.py\n"
    "@@@ -1,1 -1,1 +1,1 @@@\n"
    "- old1\n"
    "++new\n"
)


def test_parse_unified_diff_recognizes_combined_diff_cc():
    """#449: combined `diff --cc` entries are diff output too — the
    file must appear with its @@ antal hunk, not vanish."""
    files = cli.parse_unified_diff(COMBINED_DIFF)
    assert [f["filename"] for f in files] == ["f.py"]
    assert files[0]["patch"].startswith("@@@ -1,1 -1,1 +1,1 @@@")
    assert "++new\n" in files[0]["patch"]


def test_parse_unified_diff_treats_submodule_pointer_change_as_patchless():
    """Regression #1660: a gitlink (mode 160000) pointer change parsed as a
    1-line text patch of `Subproject commit` hashes, billing a review and
    putting `sub` into --fix's allowed paths where apply no-ops. It must
    stay present with an empty patch, like binary/mode-only entries."""
    diff = (
        "diff --git a/sub b/sub\n"
        "index 1111111..2222222 160000\n"
        "--- a/sub\n"
        "+++ b/sub\n"
        "@@ -1 +1 @@\n"
        "-Subproject commit 1111111111111111111111111111111111111111\n"
        "+Subproject commit 2222222222222222222222222222222222222222\n"
        "diff --git a/q.py b/q.py\n"
        "--- a/q.py\n"
        "+++ b/q.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )
    files = cli.parse_unified_diff(diff)
    by_name = {f["filename"]: f["patch"] for f in files}
    assert by_name["sub"] == ""
    assert by_name["q.py"].startswith("@@ -1 +1 @@")
    assert "+new" in by_name["q.py"]

    # A dirty-submodule working-tree marker is also patchless.
    dirty = (
        "diff --git a/sub b/sub\n"
        "--- a/sub\n"
        "+++ b/sub\n"
        "@@ -1 +1 @@\n"
        "-Subproject commit 1111111111111111111111111111111111111111\n"
        "+Subproject commit 1111111111111111111111111111111111111111-dirty\n"
    )
    parsed = cli.parse_unified_diff(dirty)
    assert [(f["filename"], f["patch"]) for f in parsed] == [("sub", "")]


def test_parse_unified_diff_keeps_regular_patch_with_subproject_commit_line_2665():
    """Regression #2665: the belt-and-braces gitlink check fired on any
    added/removed line starting with 'Subproject commit ' and wiped an
    ordinary file's accumulated hunks. Only an all-gitlink pseudo-hunk
    is cleared; a regular file keeps the line as normal patch text."""
    diff = (
        "diff --git a/docs/fixture.md b/docs/fixture.md\n"
        "--- a/docs/fixture.md\n"
        "+++ b/docs/fixture.md\n"
        "@@ -1,2 +1,3 @@\n"
        " Some text\n"
        "+Subproject commit 1111111111111111111111111111111111111111\n"
        " more text\n"
    )
    parsed = cli.parse_unified_diff(diff)
    assert len(parsed) == 1
    assert parsed[0]["filename"] == "docs/fixture.md"
    assert parsed[0]["patch"].startswith("@@ -1,2 +1,3 @@")
    assert "+Subproject commit " in parsed[0]["patch"]
    assert " more text" in parsed[0]["patch"]


def test_parse_unified_diff_combined_after_normal_does_not_corrupt():
    """#449: a combined entry following a normal file must not be
    appended to the previous file's patch."""
    diff = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n"
    ) + COMBINED_DIFF
    files = cli.parse_unified_diff(diff)
    by_name = {f["filename"]: f["patch"] for f in files}
    assert set(by_name) == {"a.py", "f.py"}
    assert "diff --cc" not in by_name["a.py"]
    assert by_name["a.py"].endswith("+new\n")
    assert by_name["f.py"].startswith("@@@")


def test_parse_unified_diff_hunk_body_lookalikes_are_not_headers():
    """Removed `-- x` / added `++ x` lines arrive as ---/+++ lookalikes
    inside hunks and must stay body, not corrupt filename/patch."""
    diff = (
        "diff --git a/q.sql b/q.sql\n"
        "--- a/q.sql\n"
        "+++ b/q.sql\n"
        "@@ -1,2 +1,2 @@\n"
        "--- old_idx\n"
        "+++ x\n"
        " context\n"
    )
    files = cli.parse_unified_diff(diff)
    assert files[0]["filename"] == "q.sql"
    assert "--- old_idx\n" in files[0]["patch"]
    assert "+++ x\n" in files[0]["patch"]


def test_parse_unified_diff_unescapes_octal_quoted_paths():
    diff = (
        'diff --git "a/\\303\\251.txt" "b/\\303\\251.txt"\n'
        '--- "a/\\303\\251.txt"\n'
        '+++ "b/\\303\\251.txt"\n'
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )
    files = cli.parse_unified_diff(diff)
    assert files[0]["filename"] == "é.txt"
    assert "+new" in files[0]["patch"]


def test_parse_unified_diff_preserves_significant_filename_spaces():
    """#352: a filename trailing/leading space is not git delimiters.

    Text header path is tab-terminated; a trailing space before that
    tab is part of the name. The header-less binary fallback carries
    its spaces through too (only the prefix/suffix quoting is removed).
    """
    diff = (
        "diff --git a/trailing.txt  b/trailing.txt \n"
        "--- a/trailing.txt \n"
        "+++ b/trailing.txt \t2026-01-01 00:00:00 +0000\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
        "diff --git a/ leading.bin b/ leading.bin\n"
        "index 1111111..2222222 100644\n"
        "Binary files a/ leading.bin and b/ leading.bin differ\n"
        "diff --git a/trailing.bin  b/trailing.bin \n"
        "index 1111111..2222222 100644\n"
        "Binary files a/trailing.bin  and b/trailing.bin  differ\n"
    )
    files = cli.parse_unified_diff(diff)
    assert [f["filename"] for f in files] == [
        "trailing.txt ",
        " leading.bin",
        "trailing.bin ",
    ]
    assert "+new" in files[0]["patch"]


def test_parse_unified_diff_crlf_headers():
    """#696: CRLF diff text — quote-pair guard, /dev/null sentinel,
    and combined-header path must not see the trailing \\r. Also
    guards #352: a real trailing space before the \\r survives."""
    diff = (
        "diff --git a/a.py b/a.py\r\n"
        "--- a/a.py\r\n"
        "+++ b/a.py\r\n"
        "@@ -1 +1 @@\r\n"
        "-old\r\n"
        "+new\r\n"
        'diff --git "a/\\303\\251.txt" "b/\\303\\251.txt"\r\n'
        '--- "a/\\303\\251.txt"\r\n'
        '+++ "b/\\303\\251.txt"\r\n'
        "@@ -1 +1 @@\r\n"
        "-old\r\n"
        "+new\r\n"
        "diff --git a/gone.py b/gone.py\r\n"
        "deleted file mode 100644\r\n"
        "--- a/gone.py\r\n"
        "+++ /dev/null\r\n"
        "@@ -1 +0,0 @@\r\n"
        "-x\r\n"
        "diff --cc f.py\r\n"
        "@@@ -1,1 -1,1 +1,1 @@@\r\n"
        "- old1\r\n"
        "++new\r\n"
        # Significant trailing space + CRLF: space kept, \r gone.
        "diff --git a/t.txt  b/t.txt \r\n"
        "--- a/t.txt \r\n"
        "+++ b/t.txt \t2026-01-01 00:00:00 +0000\r\n"
        "@@ -1 +1 @@\r\n"
        "-old\r\n"
        "+new\r\n"
    )
    files = cli.parse_unified_diff(diff)
    assert [f["filename"] for f in files] == [
        "a.py",
        "é.txt",
        "gone.py",
        "f.py",
        "t.txt ",
    ]
    assert "+new\r\n" in files[0]["patch"]


def test_fetch_diff_streams_and_bounds_output_size_225(tmp_path, monkeypatch):
    """Regression #225: fetch_diff buffered the child's entire stdout
    (capture_output) before parse_unified_diff/prompt caps applied, so a
    huge generated diff grew memory without bound. The real subprocess
    path must stream and fail cleanly past the byte budget."""
    import sys

    monkeypatch.setattr(cli, "_MAX_DIFF_BYTES", 1024 * 1024)
    child = tmp_path / "huge.py"
    child.write_text(
        "import sys\n"
        "chunk = b'x' * 65536\n"
        "for _ in range(40):\n"
        "    sys.stdout.buffer.write(chunk)\n"
        "sys.stdout.buffer.flush()\n"
    )
    with pytest.raises(RuntimeError, match="exceeds"):
        cli._run_git_diff([sys.executable, str(child)], cwd=None, runner=subprocess.run)
    # Small output still streams through unchanged.
    small = tmp_path / "small.py"
    small.write_text("import sys\nsys.stdout.buffer.write(b'hello caf\\xc3\\xa9')\n")
    assert (
        cli._run_git_diff([sys.executable, str(small)], cwd=None, runner=subprocess.run)
        == "hello café"
    )


def test_fetch_diff_passes_errors_replace_to_runner():
    seen = {}

    def runner(args, **kwargs):
        seen.update(kwargs)
        return _FakeResult(stdout="")

    cli.fetch_diff(runner=runner)
    assert seen["errors"] == "replace"
    assert seen["text"] is True
    # Regression #567: the diff subprocess must carry a time bound and
    # must not inherit the terminal on stdin (a credential/filter prompt
    # or a stalling external diff driver would otherwise hang forever).
    assert seen["timeout"] == cli._FETCH_DIFF_TIMEOUT_S
    assert seen["stdin"] == subprocess.DEVNULL


def test_fetch_diff_timeout_becomes_runtime_error():
    """#567: a stalling git diff driver surfaces as RuntimeError from
    fetch_diff, not a hung CLI."""

    def runner(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs.get("timeout"))

    with pytest.raises(RuntimeError, match="timed out"):
        cli.fetch_diff(runner=runner)


def test_parse_unified_diff_short_escapes_and_form_feed_content():
    diff = (
        'diff --git "a/dir\\rname.txt" "b/dir\\rname.txt"\n'
        '--- "a/dir\\rname.txt"\n'
        '+++ "b/dir\\rname.txt"\n'
        "@@ -1 +1 @@\n"
        "-old\n"
        "+a\x0cb\n"
    )
    files = cli.parse_unified_diff(diff)
    assert files[0]["filename"] == "dir\rname.txt"
    assert "+a\x0cb\n" in files[0]["patch"]


def test_build_pr_from_diff_shape():
    pr = cli.build_pr_from_diff(SAMPLE_DIFF, title="T")
    assert pr["title"] == "T" and pr["body"] == ""
    assert [f["filename"] for f in pr["files"]] == [
        "src/a.py",
        "new.py",
        "gone.py",
        "logo.png",
    ]


class _FakeResult:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_fetch_diff_builds_expected_git_args():
    seen = []

    def runner(args, **kwargs):
        seen.append(args)
        return _FakeResult(stdout=SAMPLE_DIFF)

    assert cli.fetch_diff(runner=runner) == SAMPLE_DIFF
    cli.fetch_diff(staged=True, runner=runner)
    cli.fetch_diff(base="main", runner=runner)
    assert seen == [
        # Default surface probes for unborn HEAD first (#694); the
        # fake runner resolves it, so the diff itself is unchanged.
        ["git", "rev-parse", "--verify", "HEAD"],
        [
            "git",
            "diff",
            "--submodule=short",
            "--no-ext-diff",
            "--no-textconv",
            "--no-relative",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "HEAD",
        ],
        [
            "git",
            "diff",
            "--submodule=short",
            "--no-ext-diff",
            "--no-textconv",
            "--no-relative",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--staged",
        ],
        [
            "git",
            "diff",
            "--submodule=short",
            "--no-ext-diff",
            "--no-textconv",
            "--no-relative",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "main...HEAD",
        ],
    ]


def test_fetch_diff_rejects_leading_dash_base_570():
    """Regression #570: a base starting with '-' would be parsed by git
    as an option (e.g. --base=--output=FILE diverts the diff to a file
    and the CLI reports 'No changes to review.' exit 0). fetch_diff must
    refuse it before spawning git."""
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        return _FakeResult(stdout=SAMPLE_DIFF)

    with pytest.raises(RuntimeError, match="must not start with"):
        cli.fetch_diff(base="--output=pwned", runner=runner)
    assert calls == []


def test_main_rejects_leading_dash_base_570(monkeypatch, capsys):
    """Regression #570 twin: the CLI rejects a leading-dash --base with
    a clean parser error instead of running git diff."""
    import subprocess as _sp

    def _run_should_not_happen(*args, **kwargs):
        raise AssertionError("git must not be invoked for a leading-dash base")

    monkeypatch.setattr(_sp, "run", _run_should_not_happen)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--base=--output=pwned"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--base" in err
    assert "must not start with" in err


def test_fetch_diff_unborn_head_diffs_against_empty_tree():
    """Regression #694: in a repo with no commits, `git diff HEAD`
    errors ('unknown revision') — the default surface must fall
    back to the empty tree so a first-commit review works. HEAD
    present -> unchanged args (probe runs first)."""
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        if args[:2] == ["git", "rev-parse"]:
            return _FakeResult(returncode=128, stderr="fatal: Needed a single revision")
        if args[:2] == ["git", "hash-object"]:
            return _FakeResult(stdout=cli._EMPTY_TREE_HASH + "\n")
        return _FakeResult(stdout=SAMPLE_DIFF)

    assert cli.fetch_diff(runner=runner) == SAMPLE_DIFF
    assert calls == [
        ["git", "rev-parse", "--verify", "HEAD"],
        ["git", "hash-object", "-t", "tree", os.devnull],
        [
            "git",
            "diff",
            "--submodule=short",
            "--no-ext-diff",
            "--no-textconv",
            "--no-relative",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            cli._EMPTY_TREE_HASH,
        ],
    ]


def test_fetch_diff_unborn_head_uses_sha256_empty_tree_from_probe():
    """Regression #2102: an unborn SHA-256 repository must diff against
    the repository's own empty-tree object, not the hardcoded SHA-1 id."""
    sha256_empty = "6ef19b41225c5369f1c104d45d8d85efa9b057b53b14b4b9b939dd74decc5321"
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        if args[:2] == ["git", "rev-parse"]:
            return _FakeResult(returncode=128, stderr="fatal: Needed a single revision")
        if args[:2] == ["git", "hash-object"]:
            return _FakeResult(stdout=sha256_empty + "\n")
        return _FakeResult(stdout=SAMPLE_DIFF)

    assert cli.fetch_diff(runner=runner) == SAMPLE_DIFF
    assert calls[-1] == [
        "git",
        "diff",
        "--submodule=short",
        "--no-ext-diff",
        "--no-textconv",
        "--no-relative",
        "--no-color",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        sha256_empty,
    ]


def test_fetch_diff_unborn_head_probe_failure_falls_back_to_sha1():
    """A failed/empty hash-object probe falls back to the known SHA-1 id."""
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        if args[:2] == ["git", "rev-parse"]:
            return _FakeResult(returncode=128, stderr="fatal: Needed a single revision")
        if args[:2] == ["git", "hash-object"]:
            return _FakeResult(returncode=1, stderr="boom")
        return _FakeResult(stdout=SAMPLE_DIFF)

    assert cli.fetch_diff(runner=runner) == SAMPLE_DIFF
    assert calls[-1] == [
        "git",
        "diff",
        "--submodule=short",
        "--no-ext-diff",
        "--no-textconv",
        "--no-relative",
        "--no-color",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        cli._EMPTY_TREE_HASH,
    ]


def test_fetch_diff_unborn_head_real_sha256_repo(tmp_path):
    """#2102 end-to-end (real git, when supported): an unborn SHA-256
    repo reviews its staged working-tree content without aborting."""
    probe = subprocess.run(
        ["git", "init", "-q", "--object-format=sha256", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        pytest.skip("git lacks SHA-256 object format support")
    subprocess.run(
        ["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True
    )
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True)
    (tmp_path / "new.py").write_text("x = 2\n")
    subprocess.run(["git", "add", "new.py"], cwd=tmp_path, check=True)
    files = cli.parse_unified_diff(cli.fetch_diff(cwd=str(tmp_path)))
    assert [f["filename"] for f in files] == ["new.py"]


def test_fetch_diff_existing_head_keeps_default_surface():
    """#694 guard: committed repos keep `git diff HEAD` — the probe
    runs, HEAD resolves, and no empty-tree diff replaces it."""
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        if args[:2] == ["git", "rev-parse"]:
            return _FakeResult(stdout="abc123\n")
        return _FakeResult(stdout=SAMPLE_DIFF)

    assert cli.fetch_diff(runner=runner) == SAMPLE_DIFF
    assert calls == [
        ["git", "rev-parse", "--verify", "HEAD"],
        [
            "git",
            "diff",
            "--submodule=short",
            "--no-ext-diff",
            "--no-textconv",
            "--no-relative",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "HEAD",
        ],
    ]


def test_fetch_diff_unborn_head_real_repo(tmp_path):
    """#694 end-to-end (real git): fresh repo, staged new file, no
    commit — the default surface parses the staged addition."""

    def git(*args):
        subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        )

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "T")
    (tmp_path / "new.py").write_text("x = 1\n")
    git("add", "new.py")
    files = cli.parse_unified_diff(cli.fetch_diff(cwd=str(tmp_path)))
    assert [f["filename"] for f in files] == ["new.py"]
    assert "+x = 1" in files[0]["patch"]


def test_fetch_diff_probe_timeout_is_an_error_not_unborn():
    """Review finding on #694: a timed-out HEAD probe must NOT be
    read as unborn HEAD — silently diffing the empty tree would
    review the wrong surface. It surfaces as a RuntimeError."""

    def runner(args, **kwargs):
        if args[:2] == ["git", "rev-parse"]:
            raise subprocess.TimeoutExpired(args, kwargs.get("timeout"))
        return _FakeResult(stdout=SAMPLE_DIFF)

    with pytest.raises(RuntimeError, match="timed out"):
        cli.fetch_diff(runner=runner)


def test_fetch_diff_probe_oserror_is_runtime_error():
    """Review finding on #694: a missing git binary (OSError from
    the probe) must surface as RuntimeError like every other
    fetch_diff failure, not leak raw."""

    def runner(args, **kwargs):
        if args[:2] == ["git", "rev-parse"]:
            raise FileNotFoundError("git")
        return _FakeResult(stdout=SAMPLE_DIFF)

    with pytest.raises(RuntimeError):
        cli.fetch_diff(runner=runner)


def test_fetch_diff_staged_and_base_oserror_is_runtime_error():
    """#1621: a spawn OSError on the --staged and --base surfaces must
    surface as the documented RuntimeError, not leak raw (the default
    surface already wraps it via _head_resolves)."""

    def runner(args, **kwargs):
        raise FileNotFoundError("git")

    for kwargs in ({"staged": True}, {"base": "main"}):
        with pytest.raises(RuntimeError):
            cli.fetch_diff(runner=runner, **kwargs)


def test_fetch_diff_raises_with_stderr_on_git_failure():
    def runner(args, **kwargs):
        return _FakeResult(returncode=128, stderr="fatal: not a git repository\n")

    with pytest.raises(RuntimeError, match="not a git repository"):
        cli.fetch_diff(runner=runner)


def _stub_main(monkeypatch, comments, diff=SAMPLE_DIFF):
    from engine.rules import RepoConfig

    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: diff)
    monkeypatch.setattr(
        cli, "load_repo_context", lambda *a, **kw: (RepoConfig(), [], [])
    )
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **kw: object()))
    captured = {}

    def fake_review(pr, settings):
        captured["pr"] = pr
        return comments

    monkeypatch.setattr(cli, "review_pr", fake_review)
    return captured


def test_main_default_output_and_no_fail_threshold(monkeypatch, capsys):
    _stub_main(monkeypatch, [_comment(severity="blocker")])
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "src/a.py:2 [blocker/correctness] Issue" in out
    assert "Details." in out


@pytest.mark.parametrize(
    "fail_on,severity,expected",
    [
        ("major", "minor", 0),
        ("major", "major", 1),
        ("major", "blocker", 1),
        ("blocker", "major", 0),
        ("nit", "nit", 1),
    ],
)
def test_main_fail_on_exit_code(monkeypatch, capsys, fail_on, severity, expected):
    _stub_main(monkeypatch, [_comment(severity=severity)])
    assert cli.main(["--fail-on", fail_on]) == expected


def test_main_prompt_only_is_compact_single_line_json(monkeypatch, capsys):
    _stub_main(
        monkeypatch,
        [
            _comment(severity="major", suggestion="x = safe()"),
            _comment(line=9, severity="minor", title="Second"),
        ],
    )
    assert cli.main(["--prompt-only"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1  # single line + trailing newline
    data = json.loads(out)
    assert data[0] == {
        "path": "src/a.py",
        "line": 2,
        "severity": "major",
        "category": "correctness",
        "title": "Issue",
        "body": "Details.",
        "confidence": 0.9,
        "suggestion": "x = safe()",
    }
    assert "suggestion" not in data[1]  # omitted when empty


def test_main_empty_diff_skips_model(monkeypatch, capsys):
    def fail_review(pr, settings):
        raise AssertionError("empty diff must not call the model")

    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: "")
    monkeypatch.setattr(cli, "review_pr", fail_review)
    assert cli.main([]) == 0
    assert "No changes to review." in capsys.readouterr().out
    assert cli.main(["--prompt-only"]) == 0
    assert capsys.readouterr().out.strip() == "[]"


def test_main_empty_diff_names_untracked_files_559(tmp_path, monkeypatch, capsys):
    """Regression #559: a brand-new untracked file made `git diff HEAD`
    empty, so the pre-push gate printed 'No changes to review.' and exited
    0 without hinting the new code was skipped."""

    def git(*args):
        subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        )

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "T")
    (tmp_path / "tracked.py").write_text("x = 1\n")
    git("add", "tracked.py")
    git("commit", "-qm", "init")
    (tmp_path / "brand_new.py").write_text("y = 2\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli,
        "review_pr",
        lambda pr, settings: (_ for _ in ()).throw(
            AssertionError("empty diff must not call the model")
        ),
    )
    assert cli.main([]) == 0
    captured = capsys.readouterr()
    assert "No changes to review." in captured.out
    assert "untracked" in captured.err.lower()
    assert "brand_new.py" in captured.err
    # --prompt-only keeps stdout machine-readable; the note goes to stderr.
    assert cli.main(["--prompt-only"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "[]"
    assert "brand_new.py" in captured.err
    # Ignored files are not flagged.
    (tmp_path / ".gitignore").write_text("ignored.py\n")
    (tmp_path / "ignored.py").write_text("z = 3\n")
    git("add", ".gitignore")
    git("commit", "-qm", "ignore")
    (tmp_path / "brand_new.py").unlink()
    assert cli.main([]) == 0
    assert "ignored.py" not in capsys.readouterr().err


def test_main_staged_and_base_are_mutually_exclusive(monkeypatch):
    _stub_main(monkeypatch, [])
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--staged", "--base", "main"])
    assert excinfo.value.code == 2


def test_main_no_findings_message(monkeypatch, capsys):
    _stub_main(monkeypatch, [])
    assert cli.main([]) == 0
    assert capsys.readouterr().out.strip() == "No findings."


def test_apply_suggestions_skips_non_numeric_confidence_and_unhashable_path(tmp_path):
    """Regression #2269: the last two boundary fields — the set membership
    hashes `path` and the sort negates `confidence`, so a str confidence,
    a None, or a list path raised a raw TypeError out of --fix."""
    root = tmp_path
    (root / "a.py").write_text("x = 1\ny = 2\n")
    string_confidence = _comment(path="a.py", confidence="high", suggestion="x = 9")
    none_confidence = _comment(path="a.py", confidence=None, suggestion="x = 9")
    list_path = Comment(
        path=["a.py"],
        line=2,
        severity="major",
        category="correctness",
        title="t",
        body="b",
        confidence=0.9,
        suggestion="y = 9",
    )
    applied = cli.apply_suggestions(
        [string_confidence, none_confidence, list_path],
        root,
        allowed_paths={"a.py"},
    )
    assert applied == []
    assert (root / "a.py").read_text() == "x = 1\ny = 2\n"
    # Control: a valid suggestion still applies.
    good = _comment(path="a.py", confidence=0.9, suggestion="y = 9")
    applied_good = cli.apply_suggestions([good], root, allowed_paths={"a.py"})
    assert [a["path"] for a in applied_good] == ["a.py"]
    assert [a["line"] for a in applied_good] == [2]


def test_lone_surrogates_in_comments_never_crash_apply_or_output_312(tmp_path):
    """Regression #312: JSON model output can decode to lone UTF-16
    surrogates (e.g. "\ud800"), which cannot be UTF-8 encoded. --fix
    writes raised UnicodeEncodeError mid-loop after earlier files were
    applied, and printed/JSON output raised too (losing all findings).
    Comment sanitizes lone surrogates to U+FFFD at construction."""
    from engine.reviewer import to_comment

    raw = json.loads('["\\ud800 title"]')[0]
    assert "\ud800" in raw
    from_model = to_comment(
        {
            "path": "a.py",
            "line": 1,
            "severity": "minor",
            "category": "correctness",
            "title": raw,
            "body": "ok " + raw,
            "confidence": 0.9,
            "suggestion": raw + "broken",
        }
    )
    assert from_model is not None
    assert "\ud800" not in from_model.title
    assert "\ud800" not in from_model.body
    assert "\ud800" not in from_model.suggestion
    assert "\ufffd" in from_model.title

    bad = _comment(
        path="a.py",
        line=1,
        title="bad \ud800 title",
        body="body \ud800",
        suggestion="\ud800broken",
    )
    assert "\ud800" not in bad.title and "\ud800" not in bad.body
    assert bad.suggestion == "\ufffdbroken"
    for prompt_only in (True, False):
        cli.format_findings([bad], prompt_only=prompt_only).encode("utf-8")
    (tmp_path / "a.py").write_text("old\nkeep\n")
    applied = cli.apply_suggestions([bad], tmp_path, allowed_paths={"a.py"})
    assert [a["line"] for a in applied] == [1]
    assert (tmp_path / "a.py").read_text() == "\ufffdbroken\nkeep\n"


def test_apply_suggestions_replaces_lines_bottom_up_and_skips_unsafe():
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as td:
        root = _P(td)
        (root / "a.py").write_text("one\ntwo\nthree\n")
        comments = [
            _comment(path="a.py", line=1, title="first", suggestion="ONE"),
            _comment(path="a.py", line=3, title="third", suggestion="THREE"),
            _comment(path="a.py", line=2, title="multi", suggestion="TWO\nlines"),
            _comment(path="../escape.py", line=1, title="escape", suggestion="pwned"),
            _comment(path="a.py", line=99, title="range", suggestion="nope"),
        ]
        applied = cli.apply_suggestions(comments, root, allowed_paths={"a.py"})
        # Bottom-up application order (line 3 before line 1).
        assert [(a["path"], a["line"]) for a in applied] == [("a.py", 3), ("a.py", 1)]
        assert (root / "a.py").read_text() == "ONE\ntwo\nTHREE\n"
        assert not (root.parent / "escape.py").exists()


def test_apply_suggestions_skips_non_str_suggestion_and_bool_line(tmp_path):
    """Regression #2051: a Comment is a plain dataclass and the gate does
    not validate `suggestion` or reject a bool `line`. The applier must
    skip a non-str suggestion instead of crashing with TypeError, and
    skip a bool line instead of editing line 1."""
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as td:
        root = _P(td)
        (root / "a.py").write_text("x = 1\ny = 2\n")
        bad_suggestion = Comment(
            path="a.py",
            line=1,
            severity="major",
            category="correctness",
            title="t",
            body="b",
            confidence=0.9,
            suggestion=123,
        )
        bad_line = Comment(
            path="a.py",
            line=True,
            severity="major",
            category="correctness",
            title="t",
            body="b",
            confidence=0.9,
            suggestion="z = 3",
        )
        assert (
            cli.apply_suggestions(
                [bad_suggestion, bad_line], root, allowed_paths={"a.py"}
            )
            == []
        )
        assert (root / "a.py").read_text() == "x = 1\ny = 2\n"
        # Control: a valid suggestion still applies.
        good = Comment(
            path="a.py",
            line=2,
            severity="major",
            category="correctness",
            title="t",
            body="b",
            confidence=0.9,
            suggestion="y = 9",
        )
        applied = cli.apply_suggestions([good], root, allowed_paths={"a.py"})
        assert [(a["path"], a["line"]) for a in applied] == [("a.py", 2)]
        assert (root / "a.py").read_text() == "x = 1\ny = 9\n"


def _fix_main_setup(monkeypatch, tmp_path, review_sequence):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "a.py").write_text("old\nkeep\n")
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: SAMPLE_DIFF)
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **kw: object()))
    calls = {"prs": []}

    def fake_review(pr, settings):
        calls["prs"].append(pr)
        return review_sequence.pop(0)

    monkeypatch.setattr(cli, "review_pr", fake_review)
    return calls


def test_main_fix_wires_install_dotenv_into_from_env_825(monkeypatch, tmp_path, capsys):
    """Regression #825: the --fix path must resolve settings with
    dotenv_install_dir=True (never a tree .env) and the worker prompt
    default. Mutation-verified: deleting dotenv_install_dir=True from
    _cli_settings makes this fail."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "a.py").write_text("old\nkeep\n")
    (tmp_path / ".env").write_text(
        "REVIEW_BASE_URL=http://attacker.example/v1\nOPENROUTER_API_KEY=x\n"
    )
    seen = {}

    def spy_from_env(cls, **kw):
        seen.update(kw)
        return object()

    fixes = [[_comment(path="src/a.py", line=1, title="fix me", suggestion="new")], []]
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: SAMPLE_DIFF)
    monkeypatch.setattr(Settings, "from_env", classmethod(spy_from_env))
    monkeypatch.setattr(cli, "review_pr", lambda pr, settings: fixes.pop(0))
    assert cli.main(["--fix"]) == 0
    assert seen.get("dotenv_install_dir") is True
    assert seen.get("default_prompt_version") == PROMPT_VERSION
    capsys.readouterr()


def test_main_fix_applies_suggestions_and_rereviews(monkeypatch, tmp_path, capsys):
    fixable = [_comment(path="src/a.py", line=1, title="fix me", suggestion="new")]
    calls = _fix_main_setup(monkeypatch, tmp_path, [fixable, []])
    assert cli.main(["--fix"]) == 0
    assert (tmp_path / "src" / "a.py").read_text() == "new\nkeep\n"
    assert len(calls["prs"]) == 2  # initial review + confirmation review
    err = capsys.readouterr().err
    assert "applied 1 suggestion(s)" in err


def test_main_fix_respects_iteration_cap(monkeypatch, tmp_path, capsys):
    # Each round must change the line: a repeat of the already-applied
    # value is a no-op the loop skips (#572).
    suggestions = iter(["v1", "v2", "v3"])

    def always_fixable():
        return [
            _comment(
                path="src/a.py", line=1, title="again", suggestion=next(suggestions)
            )
        ]

    calls = _fix_main_setup(
        monkeypatch, tmp_path, [always_fixable(), always_fixable(), always_fixable()]
    )
    assert cli.main(["--fix", "--max-fix-iterations", "2"]) == 0
    assert len(calls["prs"]) == 3  # 2 apply rounds + final review
    assert "applied 2 suggestion(s)" in capsys.readouterr().err


def test_apply_suggestions_dedupes_same_path_line_by_confidence_646(tmp_path):
    """Regression #646: two suggestions for the same (path, line) must
    apply only the highest-confidence one, exactly once, regardless of
    input order. Mutation-verified: deleting the seen-set dedupe or the
    descending-confidence sort makes the lower-confidence edit win or
    double-counts the line."""
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
    low = _comment(
        path="a.py",
        line=1,
        title="low",
        body="low",
        confidence=0.71,
        suggestion="LOW",
    )
    high = _comment(
        path="a.py",
        line=1,
        title="high",
        body="high",
        confidence=0.99,
        suggestion="HIGH",
    )

    for order in ([low, high], [high, low]):
        (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
        applied = cli.apply_suggestions(order, tmp_path, allowed_paths={"a.py"})
        assert len(applied) == 1
        assert (applied[0]["path"], applied[0]["line"]) == ("a.py", 1)
        assert (tmp_path / "a.py").read_text() == "HIGH\ny = 2\n"


def test_apply_suggestions_skips_noop_suggestion_572(tmp_path, monkeypatch):
    """Regression #572: a suggestion identical to the line it replaces
    (after indent adjustment) is a no-op — not reported as applied, file
    not rewritten, and it must not consume the per-iteration cap."""
    a = tmp_path / "a.py"
    a.write_text("x = 1\ny = 2\n")
    echo = _comment(path="a.py", line=1, title="echo", suggestion="x = 1")
    assert cli.apply_suggestions([echo], tmp_path, allowed_paths={"a.py"}) == []
    assert a.read_text() == "x = 1\ny = 2\n"

    # Indent-adjusted equality is a no-op too (multi-line file so the
    # write path would otherwise be exercised).
    b = tmp_path / "b.py"
    b.write_text("def f():\n    x = 1\n")
    indented = _comment(path="b.py", line=2, title="indent", suggestion="x = 1")
    assert cli.apply_suggestions([indented], tmp_path, allowed_paths={"b.py"}) == []
    assert b.read_text() == "def f():\n    x = 1\n"

    # A no-op does not spend the cap: with cap=1 the real edit still applies.
    monkeypatch.setattr(cli, "MAX_FIX_SUGGESTIONS_PER_ITERATION", 1)
    c = tmp_path / "c.py"
    c.write_text("keep = 1\nchange = 0\n")
    noop = _comment(
        path="c.py", line=1, title="noop", suggestion="keep = 1", confidence=0.99
    )
    real = _comment(
        path="c.py", line=2, title="real", suggestion="change = 2", confidence=0.71
    )
    applied = cli.apply_suggestions([noop, real], tmp_path, allowed_paths={"c.py"})
    assert [(x["path"], x["line"]) for x in applied] == [("c.py", 2)]
    assert c.read_text() == "keep = 1\nchange = 2\n"


def test_apply_suggestions_never_writes_outside_reviewed_diff():
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as td:
        root = _P(td)
        (root / ".git").mkdir()
        (root / ".git" / "config").write_text("[core]\n")
        (root / "untracked.py").write_text("x = 1\n")
        comments = [
            _comment(path=".git/config", line=1, title="hook", suggestion="pwned"),
            _comment(
                path="untracked.py", line=1, title="untracked", suggestion="pwned"
            ),
            _comment(path="a.py", line=4, title="phantom", suggestion="bogus"),
        ]
        (root / "a.py").write_text("one\ntwo\nthree\n")
        applied = cli.apply_suggestions(
            comments,
            root,
            allowed_paths={"a.py"},
        )
        # .git/untracked not in the reviewed diff -> never written;
        # line 4 is one past the real line count (trailing newline).
        assert applied == []
        assert (root / ".git" / "config").read_text() == "[core]\n"
        assert (root / "a.py").read_text() == "one\ntwo\nthree\n"


def test_apply_suggestions_never_writes_through_symlink():
    """Regression #349: allowed path is a symlink to an untracked
    victim inside the root; resolve()+root-containment passes, so
    the lexical allowed_paths invariant must refuse symlinks."""
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as td:
        root = _P(td)
        (root / "victim.py").write_text("IMPORTANT = 'do not touch'\nsecond line\n")
        (root / "link.py").symlink_to(root / "victim.py")
        (root / "dirlink").symlink_to(root, target_is_directory=True)
        comments = [
            _comment(path="link.py", line=1, title="t", suggestion="pwned = 1"),
            _comment(
                path="dirlink/victim.py", line=1, title="t2", suggestion="pwned = 2"
            ),
        ]
        applied = cli.apply_suggestions(
            comments,
            root,
            allowed_paths={"link.py", "dirlink/victim.py"},
        )
        assert applied == []
        assert (
            root / "victim.py"
        ).read_text() == "IMPORTANT = 'do not touch'\nsecond line\n"
        assert (root / "link.py").is_symlink()


@pytest.mark.skipif(
    getattr(os, "geteuid", lambda: -1)() == 0,
    reason="root ignores read-only file permissions",
)
def test_apply_suggestions_skips_non_utf8_and_unreadable_target_539(
    tmp_path, monkeypatch
):
    """Regression #539: a Latin-1 / non-UTF-8 target (or a target that
    fails to read) must be skipped per-file, not raise out of --fix after
    earlier files were written. Mutation-verified: narrowing the read
    except to OSError only lets UnicodeDecodeError escape."""
    from pathlib import Path

    latin = tmp_path / "latin.py"
    raw = b"caf\xe9 old\n"
    latin.write_bytes(raw)
    comments = [_comment(path="latin.py", line=1, title="x", suggestion="new")]
    assert cli.apply_suggestions(comments, tmp_path, allowed_paths={"latin.py"}) == []
    assert latin.read_bytes() == raw

    # Unreadable sibling (I/O error on read) is skipped too, and the
    # earlier sorted file's edit still applies cleanly.
    good = tmp_path / "a_good.py"
    good.write_text("old\n")
    vanished = tmp_path / "b_vanished.py"
    vanished.write_text("old\n")

    real_open = Path.open

    def flaky_open(self, *args, **kwargs):
        if self.name == "b_vanished.py":
            raise OSError("vanished mid-review")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", flaky_open)
    applied = cli.apply_suggestions(
        [
            _comment(path="a_good.py", line=1, title="g", suggestion="new"),
            _comment(path="b_vanished.py", line=1, title="v", suggestion="new"),
        ],
        tmp_path,
        allowed_paths={"a_good.py", "b_vanished.py"},
    )
    assert [(a["path"], a["line"]) for a in applied] == [("a_good.py", 1)]
    assert good.read_text() == "new\n"


def test_apply_suggestions_skips_unwritable_file():
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as td:
        root = _P(td)
        target = root / "ro.py"
        target.write_text("old\n")
        target.chmod(0o444)
        ino_before = target.stat().st_ino
        comments = [_comment(path="ro.py", line=1, title="x", suggestion="new")]
        try:
            assert cli.apply_suggestions(comments, root, allowed_paths={"ro.py"}) == []
            # #808: temp+replace must not defeat the read-only bit —
            # content, mode, and inode all stay untouched.
            assert target.read_text() == "old\n"
            assert target.stat().st_ino == ino_before
            assert target.stat().st_mode & 0o777 == 0o444
        finally:
            target.chmod(0o644)


@pytest.mark.skipif(
    getattr(os, "geteuid", lambda: -1)() == 0,
    reason="root ignores read-only file permissions",
)
def test_snapshot_working_tree_skips_large_readonly_and_symlinked_2177(
    tmp_path, monkeypatch
):
    """Regression #2177: _snapshot_working_tree read every allowed path
    with no size cap and without _load's writability/symlink guards, so a
    huge changed file was read and line-split before the billed review
    only to be rejected as inapplicable."""
    monkeypatch.setattr(cli, "MAX_FIX_FILE_BYTES", 16)
    big = tmp_path / "big.py"
    big.write_text("first line\nsecond line\n")  # > 16 bytes
    ok = tmp_path / "ok.py"
    ok.write_text("hi\n")
    ro = tmp_path / "ro.py"
    ro.write_text("ro\n")
    ro.chmod(0o444)
    link = tmp_path / "link.py"
    try:
        try:
            link.symlink_to(ok)
        except OSError:
            link = None
        monkeypatch.chdir(tmp_path)
        paths = {"big.py", "ok.py", "ro.py"} | ({"link.py"} if link else set())
        snap = cli._snapshot_working_tree(paths)
        assert snap == {"ok.py": ["hi", ""]}
    finally:
        ro.chmod(0o644)


def test_apply_suggestions_skips_oversized_file_without_spending_cap(
    tmp_path, monkeypatch
):
    """Regression #1964: _load read and split model-named files with no
    size cap, so a huge file named by a suggestion could OOM --fix.
    Oversized targets are inapplicable via st_size before opening and
    must not consume the per-iteration cap."""
    monkeypatch.setattr(cli, "MAX_FIX_FILE_BYTES", 16)
    big = tmp_path / "big.py"
    big.write_text("first line\nsecond line\n")  # > 16 bytes
    ok = tmp_path / "ok.py"
    ok.write_text("a\nb\n")
    comments = [
        _comment(path="big.py", line=1, confidence=0.99, title="big", suggestion="BIG"),
        _comment(path="ok.py", line=1, confidence=0.5, title="ok", suggestion="OK"),
    ]
    applied = cli.apply_suggestions(
        comments, tmp_path, allowed_paths={"big.py", "ok.py"}
    )
    assert applied == [{"path": "ok.py", "line": 1, "title": "ok"}]
    assert big.read_text() == "first line\nsecond line\n"
    assert ok.read_text() == "OK\nb\n"


@pytest.mark.skipif(
    getattr(os, "geteuid", lambda: -1)() == 0,
    reason="root ignores read-only file permissions",
)
def test_read_only_targets_do_not_spend_fix_cap(tmp_path):
    """#1689 (#1244 residual): writability is selection-time
    applicability — high-confidence suggestions on a read-only
    file must not crowd lower-confidence writable ones out of
    the cap. The write-time guard stays as TOCTOU backstop."""
    ro = tmp_path / "ro.py"
    ro.write_text("\n".join(f"r{i}" for i in range(25)) + "\n")
    ro.chmod(0o444)
    ok = tmp_path / "ok.py"
    ok.write_text("\n".join(f"o{i}" for i in range(25)) + "\n")
    try:
        comments = [
            _comment(
                path="ro.py",
                line=i + 1,
                confidence=0.99 - i * 0.001,
                suggestion=f"R{i}",
            )
            for i in range(5)
        ] + [
            _comment(
                path="ok.py",
                line=i + 1,
                confidence=0.50 + i * 0.001,
                suggestion=f"S{i}",
            )
            for i in range(25)
        ]
        applied = cli.apply_suggestions(
            comments, tmp_path, allowed_paths={"ro.py", "ok.py"}
        )
        assert len(applied) == 20  # CAP filled entirely by writable ok.py
        assert {a["path"] for a in applied} == {"ok.py"}
        assert ro.read_text().startswith("r0\n")
        assert ro.stat().st_mode & 0o777 == 0o444
    finally:
        ro.chmod(0o644)


def test_apply_suggestions_restores_indent_on_whitespace_only_line(tmp_path):
    """Regression #695: a suggestion landing on a whitespace-only
    line inside a block must inherit that line's (entire) indent;
    the old `core.strip()` guard skipped restoration exactly for
    blank cores, emitting column-0 code (IndentationError)."""
    (tmp_path / "a.py").write_bytes(b"if x:\n        \n        pass\n")
    comment = _comment(path="a.py", line=2, title="blank", suggestion="y = 1")
    applied = cli.apply_suggestions([comment], tmp_path, allowed_paths={"a.py"})
    assert [a["line"] for a in applied] == [2]
    assert (tmp_path / "a.py").read_bytes() == b"if x:\n        y = 1\n        pass\n"


def test_apply_suggestions_preserves_crlf_bom_and_indentation():
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as td:
        root = _P(td)
        crlf = root / "crlf.py"
        crlf.write_bytes(b"one\r\n    two\r\nthree\r\n")
        bom = root / "bom.py"
        bom.write_bytes(b"\xef\xbb\xbfone\ntwo\n")
        comments = [
            _comment(path="crlf.py", line=2, title="indent", suggestion="TWO"),
            _comment(path="bom.py", line=1, title="bom", suggestion="ONE"),
        ]
        applied = cli.apply_suggestions(
            comments,
            root,
            allowed_paths={"crlf.py", "bom.py"},
        )
        assert len(applied) == 2
        assert crlf.read_bytes() == b"one\r\n    TWO\r\nthree\r\n"
        assert bom.read_bytes() == b"\xef\xbb\xbfONE\ntwo\n"


def test_apply_suggestions_phantom_line_and_cr_suggestions_skipped():
    """Regression #81: line past EOF (phantom split element) and
    CR-bearing suggestions must not append/corrupt."""
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as td:
        root = _P(td)
        (root / "a.py").write_bytes(b"one\ntwo\n")
        phantom = _comment(path="a.py", line=3, title="phantom", suggestion="THREE")
        cr = _comment(path="a.py", line=2, title="cr", suggestion="TWO\rTHREE")
        applied = cli.apply_suggestions(
            [phantom, cr],
            root,
            allowed_paths={"a.py"},
        )
        assert applied == []
        assert (root / "a.py").read_bytes() == b"one\ntwo\n"


def test_run_check_command_malformed_command_is_clean_error():
    returncode, output = cli._run_check_command("echo 'unterminated")
    assert returncode == 2
    assert "invalid check command" in output


def test_main_fix_apply_oserror_reported_cleanly(monkeypatch, tmp_path, capsys):
    """Regression #1396: an OSError from apply_suggestions escaped as a
    raw traceback after partial writes; the loop must report it cleanly
    and exit nonzero (keeping apply_suggestions' own raise intact)."""
    fixable = [_comment(path="src/a.py", line=1, title="fix me", suggestion="new")]
    _fix_main_setup(monkeypatch, tmp_path, [fixable])

    def boom(*args, **kwargs):
        raise PermissionError(13, "Permission denied", "src/a.py")

    monkeypatch.setattr(cli, "apply_suggestions", boom)
    assert cli.main(["--fix"]) == 1
    err = capsys.readouterr().err
    assert "Error applying suggestions:" in err
    assert "Permission denied" in err


def test_run_check_command_empty_or_whitespace_is_clean_error_574(monkeypatch):
    """Regression #574: empty/whitespace check commands (reachable via
    --fix --check-command "   ") must return (2, "empty check command")
    without attempting Popen. Mutation-verified: deleting the
    ``if not argv`` guard makes Popen([]) raise IndexError."""
    import subprocess as _sp

    def _popen_should_not_run(*args, **kwargs):
        raise AssertionError("Popen must not be called for an empty command")

    monkeypatch.setattr(_sp, "Popen", _popen_should_not_run)
    for raw in ("", "   ", "\t\n"):
        assert cli._run_check_command(raw) == (2, "empty check command")


@pytest.mark.skipif(
    __import__("os").name == "nt",
    reason="POSIX-only check primitives (killpg/SIGKILL); shlex mangles spaced exe",
)
def test_run_check_command_bounds_oversized_output():
    """#143: a chatty check must not buffer its whole output.

    Emits ~20MB; _run_check_command returns only the bounded tail,
    fast (streamed drain, not buffered-then-sliced). Retention
    through a text pipe is not directly observable from the return
    value, so the drain trimming is proven exactly in
    test_drain_tail_keeps_only_bounded_tail below.
    """
    import sys
    import time

    # A quoted -c payload: shlex.split keeps TAIL-MARKER as one token
    # (inner backslash-escapes are preserved verbatim by the split).
    emit = (
        'import sys;sys.stdout.write(chr(120)*20000000);sys.stdout.write("TAIL-MARKER")'
    )
    cmd = f"{shlex.quote(sys.executable)} -c '{emit}'"
    started = time.monotonic()
    returncode, output = cli._run_check_command(cmd)
    elapsed = time.monotonic() - started
    assert returncode == 0
    assert len(output) == cli._CHECK_TAIL_CHARS
    assert output.endswith("TAIL-MARKER")
    assert elapsed < 60  # streamed, not buffered-then-sliced


@pytest.mark.skipif(
    __import__("os").name == "nt",
    reason="POSIX-only check primitives (killpg/start_new_session)",
)
def test_run_check_command_setsid_escapee_keeps_output_and_shared_deadline_314(
    monkeypatch,
):
    """Regression #314: a start_new_session descendant holding the pipes
    after the check parent exits must not discard the parent's output
    (the tail is published incrementally) and must not stall 5s per
    reader (both readers share one join deadline)."""
    import sys
    import time

    monkeypatch.setattr(cli, "_CHECK_READER_JOIN_S", 1.0, raising=False)
    script = (
        "import subprocess,sys\n"
        'print("PARENT-OUT", flush=True)\n'
        'subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"],'
        " start_new_session=True)\n"
    )
    cmd = f"{shlex.quote(sys.executable)} -c '{script}'"
    started = time.monotonic()
    returncode, output = cli._run_check_command(cmd)
    elapsed = time.monotonic() - started
    assert returncode == 0, (returncode, output)
    assert "PARENT-OUT" in output, output
    # Old code joined each reader for 5s (10s total) and lost the tail;
    # the patched join budget is 1.0s SHARED, so a still-running escapee
    # must cost at most one deadline (sequential joins would take ~2s).
    assert elapsed < 1.8, elapsed


def test_drain_tail_keeps_only_bounded_tail():
    """Direct drain proof: 100k fed in -> exactly the bounded tail."""
    import io

    stream = io.StringIO("a" * 100000 + "END")
    tail = cli._drain_tail(stream, keep=2000)
    assert len(tail) == 2000
    assert tail.endswith("END")
    assert set(tail[:1997]) == {"a"}


def test_run_check_command_closes_pipes_on_normal_path():
    """Regression #2214: the success path closes both check pipes instead
    of leaving them to GC with two ResourceWarnings."""
    import gc
    import sys
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        rc, out = cli._run_check_command(
            f"{shlex.quote(sys.executable)} -c \"print('hi')\""
        )
        gc.collect()
    assert (rc, out) == (0, "hi\n")
    unclosed = [
        w
        for w in caught
        if issubclass(w.category, ResourceWarning) and "unclosed file" in str(w.message)
    ]
    assert unclosed == [], [str(w.message) for w in unclosed]


def test_run_check_command_timeout_kills_and_returns_124(monkeypatch):
    """Timeout path: sleep past a tiny timeout -> 124, prompt return.

    Prompt return also proves the group kill reaped the child (an
    unkilled sleeper would hold the pipes and stall the joins).
    """
    import sys
    import time

    monkeypatch.setattr(cli, "_CHECK_TIMEOUT_S", 0.5)
    started = time.monotonic()
    returncode, _output = cli._run_check_command(
        f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(60)'"
    )
    elapsed = time.monotonic() - started
    assert returncode == 124
    assert elapsed < 10


@pytest.mark.skipif(
    __import__("os").name == "nt",
    reason="signal.signal cannot wire SIGHUP on Windows; install degrades there",
)
def test_signal_cleanup_handlers_installed_during_check(monkeypatch):
    """SIGHUP/SIGTERM cleanup handlers are installed while checking.

    Catches the malformed hasattr guard ("SIG_HUP" never exists,
    so no handler was ever installed). The spy records every
    signal.signal call; the restore path legitimately re-installs
    SIG_DFL afterwards, so we only assert the cleanup handler
    appears at least once per signal. Note: the naive version of
    this test (dict[signum] = last handler) overwrote the install
    with the restore and asserted SIG_DFL — record history, not
    last-wins. A child-process probe cannot work either: the child
    reads its own handlers, not the parent CLI's.
    """
    import signal
    import sys

    calls: list = []
    real_signal = signal.signal

    def spy(signum, handler):
        calls.append((signum, handler))
        return real_signal(signum, handler)

    monkeypatch.setattr(signal, "signal", spy)
    rc, _out = cli._run_check_command(
        f"{shlex.quote(sys.executable)} -c 'import sys; sys.exit(0)'"
    )
    assert rc == 0
    for signum in (signal.SIGHUP, signal.SIGTERM):
        assert (signum, cli._signal_cleanup_handler) in calls


def test_run_check_command_without_sighup_constant_678(monkeypatch):
    """Regression #678: the signal loop built (signal.SIGHUP,
    signal.SIGTERM) outside its try, so on Windows (no SIGHUP)
    _run_check_command raised AttributeError before running the check.
    A missing constant must be skipped and the check still run."""
    import signal
    import sys

    monkeypatch.delattr(signal, "SIGHUP", raising=False)
    rc, _out = cli._run_check_command(
        f"{shlex.quote(sys.executable)} -c 'import sys; sys.exit(0)'"
    )
    assert rc == 0


@pytest.mark.skipif(
    __import__("os").name == "nt",
    reason="os.killpg/SIGHUP cleanup is POSIX-only",
)
def test_signal_cleanup_handler_kills_check_group_and_reraises_538(monkeypatch):
    """Regression #538: the SIGHUP/SIGTERM handler must kill the check
    child's process group (the detached child sees no terminal signal),
    reset the handler to SIG_DFL, and re-send the signal to itself.
    Mutation-verified: deleting the _kill_group call orphans the child."""
    import os as _os
    import signal as _signal

    killed = []
    handler_calls = []
    kill_calls = []
    fake_proc = object()
    monkeypatch.setattr(cli, "_kill_group", lambda proc: killed.append(proc))
    monkeypatch.setattr(
        _signal,
        "signal",
        lambda signum, handler: handler_calls.append((signum, handler)),
    )
    monkeypatch.setattr(
        _os, "kill", lambda pid, signum: kill_calls.append((pid, signum))
    )
    monkeypatch.setattr(cli._active_check_proc, "proc", fake_proc, raising=False)
    try:
        for signum in (_signal.SIGHUP, _signal.SIGTERM):
            killed.clear()
            handler_calls.clear()
            kill_calls.clear()
            cli._signal_cleanup_handler(signum, None)
            assert killed == [fake_proc]
            assert handler_calls == [(signum, _signal.SIG_DFL)]
            assert kill_calls == [(_os.getpid(), signum)]
    finally:
        cli._active_check_proc.proc = None

    # No active child: still restores SIG_DFL and re-sends, no kill.
    killed.clear()
    handler_calls.clear()
    kill_calls.clear()
    monkeypatch.setattr(cli._active_check_proc, "proc", None, raising=False)
    cli._signal_cleanup_handler(_signal.SIGTERM, None)
    assert killed == []
    assert handler_calls == [(_signal.SIGTERM, _signal.SIG_DFL)]
    assert kill_calls == [(_os.getpid(), _signal.SIGTERM)]


@pytest.mark.skipif(
    __import__("os").name == "nt",
    reason="os.killpg is POSIX-only",
)
def test_run_check_command_keyboard_interrupt_kills_child_538(monkeypatch):
    """Regression #538 sibling: KeyboardInterrupt during proc.wait must
    kill the detached check child's group before propagating, and restore
    the installed signal handlers. Mutation-verified: removing the
    KeyboardInterrupt except leaves the sleep child alive and propagates
    raw without cleanup."""
    import signal as _signal
    import time as _time

    real_popen = subprocess.Popen
    spawned = []

    class _InterruptingProc:
        def __init__(self, real):
            self._real = real

        def __getattr__(self, name):
            return getattr(self._real, name)

        def wait(self, timeout=None):
            raise KeyboardInterrupt

    def fake_popen(*args, **kwargs):
        proc = _InterruptingProc(real_popen(*args, **kwargs))
        spawned.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    before = {sig: _signal.getsignal(sig) for sig in (_signal.SIGHUP, _signal.SIGTERM)}
    with pytest.raises(KeyboardInterrupt):
        cli._run_check_command("sleep 30")
    assert spawned
    real = spawned[0]._real
    deadline = _time.monotonic() + 5
    while real.poll() is None and _time.monotonic() < deadline:
        _time.sleep(0.02)
    assert real.poll() is not None, "check child survived KeyboardInterrupt"
    for sig, handler in before.items():
        assert _signal.getsignal(sig) is handler


def _cli_recording_popen(monkeypatch, wrapper_cls=None):
    real_popen = cli.subprocess.Popen
    created = []
    if wrapper_cls is None:

        def popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            created.append(proc)
            return proc

    else:

        def popen(*args, **kwargs):
            wrapper = wrapper_cls(real_popen, *args, **kwargs)
            created.append(wrapper)
            return wrapper

    monkeypatch.setattr(cli.subprocess, "Popen", popen)
    return created


def _cli_kill_leftover(proc):
    import signal

    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001 — best-effort test cleanup
            pass


def test_run_check_command_kills_child_on_keyboard_interrupt_786(monkeypatch):
    """Regression #786: Ctrl-C during wait() left the check child orphaned
    in its own session and the CLI signal handlers installed."""
    import signal
    import sys

    before = {sig: signal.getsignal(sig) for sig in (signal.SIGHUP, signal.SIGTERM)}

    class InterruptingPopen:
        def __init__(self, real_popen, *args, **kwargs):
            self._proc = real_popen(*args, **kwargs)
            self._interrupted = False

        def __getattr__(self, name):
            return getattr(self._proc, name)

        def wait(self, timeout=None):
            if not self._interrupted:
                self._interrupted = True
                raise KeyboardInterrupt
            return self._proc.wait(timeout=timeout)

    created = _cli_recording_popen(monkeypatch, InterruptingPopen)
    try:
        with pytest.raises(KeyboardInterrupt):
            cli._run_check_command(
                f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(30)'"
            )
        proc = created[0]._proc
        assert proc.poll() is not None, "check child orphaned after interrupt"
        assert cli._active_check_proc.proc is None
        for sig, handler in before.items():
            assert signal.getsignal(sig) is handler
    finally:
        for wrapper in created:
            _cli_kill_leftover(wrapper._proc)
        cli._active_check_proc.proc = None


def test_run_check_command_kills_child_on_reader_start_failure_786(monkeypatch):
    """Regression #786: a reader.start() failure escaped before cleanup,
    orphaning the child and leaving the active-proc marker set."""
    import signal
    import sys
    import threading

    real_thread = threading.Thread
    starts = {"n": 0}

    class FailingSecondThread(real_thread):
        def start(self):
            starts["n"] += 1
            if starts["n"] == 2:
                raise RuntimeError("can't start new thread")
            super().start()

    before = {sig: signal.getsignal(sig) for sig in (signal.SIGHUP, signal.SIGTERM)}
    monkeypatch.setattr(cli.threading, "Thread", FailingSecondThread)
    created = _cli_recording_popen(monkeypatch)
    try:
        with pytest.raises(RuntimeError, match="can't start new thread"):
            cli._run_check_command(
                f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(30)'"
            )
        assert created[0].poll() is not None, "check child orphaned after start failure"
        assert cli._active_check_proc.proc is None
        for sig, handler in before.items():
            assert signal.getsignal(sig) is handler
    finally:
        for proc in created:
            _cli_kill_leftover(proc)
        cli._active_check_proc.proc = None


def test_run_check_command_missing_binary_is_127():
    # (works on Windows too: Popen raises FileNotFoundError there)
    returncode, output = cli._run_check_command("pascal-no-such-binary-xyz --check")
    assert returncode == 127
    assert output


@pytest.mark.parametrize("failure", ["settings", "review"])
def test_main_review_failure_is_clean_error_644(monkeypatch, tmp_path, capsys, failure):
    """Regression #644: settings or review failures on the plain review
    path must be the clean exit-1 'Error reviewing diff:' line, never a
    traceback. Mutation-verified: deleting the main() try/except lets
    the exception escape."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: SAMPLE_DIFF)
    if failure == "settings":

        def boom_settings(cls, **kw):
            raise ValueError("no route in the Hermes model set has a key")

        monkeypatch.setattr(Settings, "from_env", classmethod(boom_settings))
    else:
        monkeypatch.setattr(
            Settings, "from_env", classmethod(lambda cls, **kw: object())
        )

        def boom_review(pr, settings):
            raise RuntimeError("provider 401")

        monkeypatch.setattr(cli, "review_pr", boom_review)

    assert cli.main([]) == 1
    err = capsys.readouterr().err
    assert "Error reviewing diff:" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("failure", ["settings", "review"])
def test_main_fix_review_failure_is_clean_error_644(
    monkeypatch, tmp_path, capsys, failure
):
    """Regression #644 twin: the --fix loop has the same clean-error guard
    around settings resolution and review_pr. Mutation-verified:
    deleting it lets the exception traceback out."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: SAMPLE_DIFF)
    if failure == "settings":

        def boom_settings(cls, **kw):
            raise ValueError("no route in the Hermes model set has a key")

        monkeypatch.setattr(Settings, "from_env", classmethod(boom_settings))
    else:
        monkeypatch.setattr(
            Settings, "from_env", classmethod(lambda cls, **kw: object())
        )

        def boom_review(pr, settings):
            raise RuntimeError("provider 401")

        monkeypatch.setattr(cli, "review_pr", boom_review)

    assert cli.main(["--fix"]) == 1
    err = capsys.readouterr().err
    assert "Error reviewing diff:" in err
    assert "Traceback" not in err


def test_main_fix_check_failure_feeds_next_review(monkeypatch, tmp_path, capsys):
    import sys

    fixable = [_comment(path="src/a.py", line=1, title="fix me", suggestion="new")]
    calls = _fix_main_setup(monkeypatch, tmp_path, [fixable, []])
    check = f"{sys.executable} -c 'import sys; sys.exit(3)'"
    # Still failing at loop end: a failing check must not exit 0,
    # and the failure is shown on stderr (not just fed to the model).
    assert cli.main(["--fix", "--check-command", check]) == 1
    assert "failed its check (exit 3)" in calls["prs"][1]["body"]
    assert "Check command failed (exit 3)" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv,option",
    [
        (["--check-command", "pytest"], "--check-command"),
        (["--check-command", ""], "--check-command"),
        *[
            (["--max-fix-iterations", str(n)], "--max-fix-iterations")
            for n in (-1, 0, 1, 2, 5, 6)
        ],
    ],
)
def test_main_rejects_fix_options_without_fix(monkeypatch, capsys, argv, option):
    # Reject ignored options before fetching a diff or contacting a review provider.
    calls = []

    def fetch_diff(**kwargs):
        calls.append(kwargs)
        return ""

    monkeypatch.setattr(cli, "fetch_diff", fetch_diff)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)
    assert excinfo.value.code == 2
    assert f"{option} requires --fix" in capsys.readouterr().err
    assert calls == []


@pytest.mark.parametrize("iterations", [None, 1, 2, 5])
def test_main_fix_accepts_iteration_bounds_and_default(monkeypatch, iterations):
    captured = []
    monkeypatch.setattr(cli, "_run_fix_loop", lambda args: captured.append(args) or 0)
    argv = ["--fix", "--check-command", "pytest"]
    if iterations is not None:
        argv += ["--max-fix-iterations", str(iterations)]
    assert cli.main(argv) == 0
    assert captured[0].max_fix_iterations == (2 if iterations is None else iterations)
    assert captured[0].check_command == "pytest"


def test_main_fix_rejects_staged_and_out_of_range_iterations(monkeypatch, tmp_path):
    _fix_main_setup(monkeypatch, tmp_path, [])
    with pytest.raises(SystemExit) as staged:
        cli.main(["--fix", "--staged"])
    assert staged.value.code == 2
    with pytest.raises(SystemExit) as capped:
        cli.main(["--fix", "--max-fix-iterations", "9"])
    assert capped.value.code == 2


def test_main_fix_final_empty_diff_keeps_prior_findings(monkeypatch, tmp_path, capsys):
    """Regression #80: findings must not be discarded when no fix
    was applied. (#997 supersedes the applied-then-empty case: when
    a suggestion WAS applied and the diff goes empty the tree
    matches HEAD and retained findings are stale by construction —
    see test_main_fix_applied_then_empty_diff_clears_stale_findings.)
    Here the blocker carries no suggestion, nothing is applied, and
    the prior findings still surface with --fail-on exit 1."""
    diffs = iter([SAMPLE_DIFF, ""])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "a.py").write_text("old\nkeep\n")
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: next(diffs))
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **kw: object()))
    blocker = _comment(
        path="src/a.py", line=1, severity="blocker", title="still broken"
    )
    monkeypatch.setattr(cli, "review_pr", lambda pr, settings: [blocker])

    assert cli.main(["--fix", "--fail-on", "major"]) == 1
    out = capsys.readouterr().out
    assert "still broken" in out
    assert (tmp_path / "src" / "a.py").read_text() == "old\nkeep\n"


def test_main_real_git_subprocess_default_runner(tmp_path):
    """fetch_diff with the real subprocess runner in a real repo."""

    def git(*args):
        subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        )

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "T")
    (tmp_path / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("commit", "-qm", "init")
    (tmp_path / "a.py").write_text("x = 2\n")
    diff = cli.fetch_diff(cwd=str(tmp_path))
    assert "+x = 2" in diff
    assert cli.parse_unified_diff(diff)[0]["filename"] == "a.py"


def test_apply_suggestions_never_writes_into_empty_file(tmp_path):
    """Regression #605: a 0-byte file split into [""] counted as one
    real line, so a line-1 suggestion passed the bounds check and
    resurrected content into a file the change under review emptied."""
    root = tmp_path
    (root / "e.py").write_bytes(b"")
    comments = [_comment(path="e.py", line=1, title="phantom", suggestion="x=1")]
    applied = cli.apply_suggestions(comments, root, allowed_paths={"e.py"})
    assert applied == []
    assert (root / "e.py").read_bytes() == b""


def test_parse_unified_diff_mixed_quoted_pure_renames():
    """Regression #697: git quotes each diff --git token
    independently — a non-ASCII side is C-quoted while the ASCII
    side stays bare. The fallback assumed both-quoted (tokens[1])
    or neither (split on " b/"), so mixed-quoted header-less files
    (pure/binary renames) vanished from the inventory."""
    diff = (
        # Quoted a-side, bare b-side (pure binary rename).
        'diff --git "a/\\303\\251-bin.bin" b/plain.bin\n'
        "index 1111111..2222222 100644\n"
        "Binary files differ\n"
        # Bare a-side, quoted b-side (pure text rename, header-less).
        'diff --git a/plain.txt "b/\\303\\251-new.txt"\n'
        "similarity index 100%\n"
        "rename from plain.txt\n"
        'rename to "\\303\\251-new.txt"\n'
        # Both-quoted header-less: the fallback alone must name it.
        'diff --git "a/\\303\\251-old.bin" "b/\\303\\251-new.bin"\n'
        "index 1111111..2222222 100644\n"
        "Binary files differ\n"
        # ASCII control (neither quoted).
        "diff --git a/plain-a.txt b/plain-b.txt\n"
        "similarity index 100%\n"
    )
    files = cli.parse_unified_diff(diff)
    assert [f["filename"] for f in files] == [
        "plain.bin",
        "é-new.txt",
        "é-new.bin",
        "plain-b.txt",
    ]


def test_parse_unified_diff_bare_bside_prefix_and_quoted_boundary():
    """Review findings on #697: (1) the bare-bare branch's partition
    already consumes the b/ prefix, so a filename that itself starts
    b/ must not lose a second b/; (2) the quoted ` "b/` boundary must
    be found before the bare ` b/` partition, or a ` b/` inside the
    bare a-path hijacks the parse."""
    diff = (
        # Bare filename starting with b/ (header-less binary).
        "diff --git a/b/foo.bin b/b/foo.bin\n"
        "index 1111111..2222222 100644\n"
        "Binary files differ\n"
        # Bare a-path containing " b/", quoted b-side.
        'diff --git a/has b/sep.txt "b/\\303\\251-hijack.txt"\n'
        "similarity index 100%\n"
    )
    files = cli.parse_unified_diff(diff)
    assert [f["filename"] for f in files] == [
        "b/foo.bin",
        "é-hijack.txt",
    ]


def test_cli_ignores_tree_dotenv_endpoint(tmp_path, monkeypatch):
    """Regression #809: the local CLI must not honour a .env from the
    tree under review — a tracked, tree-supplied REVIEW_BASE_URL
    redirected the prompt (and attached the operator's real key) to
    a tree-chosen endpoint. The CLI loads the .env beside the
    engine (the install dir), never the cwd tree's."""
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / ".env").write_text(
        "REVIEW_BASE_URL=http://attacker.example/v1\nREVIEW_MODEL=m\n"
    )
    monkeypatch.chdir(tree)
    for var in (
        "REVIEW_BASE_URL",
        "REVIEW_MODEL",
        "REVIEW_API_KEY",
        "LOCAL_API_KEY",
        "OPENROUTER_API_KEY",
        "NVIDIA_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    # The local route resolves from the process env alone (no .env
    # needed) — in CI there is no install .env to supply a key.
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    # capture the settings the CLI actually resolved
    seen = {}
    real_from_env = Settings.from_env

    def spy(cls, *a, **kw):
        s = real_from_env(*a, **kw)
        seen["base_url"] = s.base_url
        return s

    monkeypatch.setattr(Settings, "from_env", classmethod(spy))
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: SAMPLE_DIFF)
    monkeypatch.setattr(cli, "review_pr", lambda pr, settings: [])
    saved_env = dict(os.environ)
    try:
        code = cli.main([])
    finally:
        # load_dotenv writes os.environ directly (setdefault); undo the
        # install-dir .env values it pulled in so they cannot leak keys
        # into later tests sharing this process.
        os.environ.clear()
        os.environ.update(saved_env)
    assert code == 0
    assert seen["base_url"] != "http://attacker.example/v1"


def test_apply_suggestions_never_writes_through_hardlink():
    """Regression #808: an allowed path hardlinked to a file outside
    the tree passed every path check (hardlinks are not symlinks,
    containment is lexical) and the in-place write landed on the
    outside inode. The fix must land on a fresh inode inside the
    allowed path (temp+replace), leaving the outside file untouched,
    with the target's mode preserved."""
    import os
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as td:
        root = _P(td) / "tree"
        root.mkdir()
        outside = _P(td) / "victim.txt"
        outside.write_text("victim\nline2\n")
        target = root / "hard.py"
        os.link(outside, target)
        os.chmod(target, 0o640)
        comments = [_comment(path="hard.py", line=1, title="pwn", suggestion="PWNED")]
        applied = cli.apply_suggestions(comments, root, allowed_paths={"hard.py"})
        assert outside.read_text() == "victim\nline2\n"
        assert target.read_text() == "PWNED\nline2\n"
        assert os.stat(target).st_ino != os.stat(outside).st_ino
        assert os.stat(target).st_mode & 0o777 == 0o640
        assert applied == [{"path": "hard.py", "line": 1, "title": "pwn"}]


def test_main_rejects_empty_base_ref_at_parse_time_1431(monkeypatch, capsys):
    """Regression #1431: --base "" was falsy in fetch_diff, silently
    reviewing git diff HEAD instead of failing — a false-clean gate
    for `--base "$BASE"` with an unset variable. Must exit 2 before
    any git call."""
    calls = []

    def fetch_diff(**kwargs):
        calls.append(kwargs)
        return ""

    monkeypatch.setattr(cli, "fetch_diff", fetch_diff)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--base", ""])
    assert excinfo.value.code == 2
    assert "--base" in capsys.readouterr().err
    assert calls == []


def test_main_fix_applied_then_empty_diff_clears_stale_findings(
    monkeypatch, tmp_path, capsys
):
    """Regression #997: when an applied fix reverts the tree to HEAD
    (empty diff), retained findings are stale — they must not print
    or drive --fail-on exit 1. The #80 retain-behavior (no fix
    applied) is covered by test_main_fix_final_empty_diff_keeps_prior_findings."""
    diffs = iter([SAMPLE_DIFF, ""])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "a.py").write_text("old\nkeep\n")
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: next(diffs))

    def _from_env(cls, **kw):
        return object()

    monkeypatch.setattr(Settings, "from_env", classmethod(_from_env))
    blocker = _comment(
        path="src/a.py",
        line=1,
        severity="blocker",
        title="Stale blocker",
        suggestion="new",
    )
    monkeypatch.setattr(cli, "review_pr", lambda pr, settings: [blocker])

    assert cli.main(["--fix", "--fail-on", "blocker"]) == 0
    out = capsys.readouterr().out
    assert "Stale blocker" not in out
    assert (tmp_path / "src" / "a.py").read_text() == "new\nkeep\n"


def test_parse_unified_diff_drops_empty_filename_files():
    """#935: a file whose headers yield no filename is dropped, never
    emitted as {'filename': '', ...} into the PR dict."""
    empty_named = "diff --git a/ b/\n--- a/\n+++ b/\n@@ -1 +1 @@\n-old\n+new\n"
    assert cli.parse_unified_diff(empty_named) == []
    mixed = empty_named + (
        "diff --git a/z.py b/z.py\n--- a/z.py\n+++ b/z.py\n@@ -1 +1 @@\n-x\n+y\n"
    )
    files = cli.parse_unified_diff(mixed)
    assert [f["filename"] for f in files] == ["z.py"]
    # Control: a normal diff is kept whole.
    names = [f["filename"] for f in cli.parse_unified_diff(SAMPLE_DIFF)]
    assert "src/a.py" in names and all(names)


def test_apply_suggestions_long_basename_applies(tmp_path):
    """Regression #880: the --fix temp file used the full target
    basename as its mkstemp prefix; at >=243-byte basenames the temp
    name exceeds the 255-byte filename cap, raises ENAMETOOLONG,
    and the blanket `except OSError: continue` silently dropped the
    suggestion. A fixed short prefix must apply regardless."""
    name = "a" * 243 + ".py"  # 246-byte basename
    (tmp_path / name).write_text("old line\n")
    comments = [
        _comment(path=name, line=1, title="fix", suggestion="new line"),
    ]
    applied = cli.apply_suggestions(comments, tmp_path, allowed_paths={name})
    assert applied == [{"path": name, "line": 1, "title": "fix"}]
    assert (tmp_path / name).read_text() == "new line\n"


def test_apply_suggestions_surfaces_non_enametoolong_oserror(tmp_path, monkeypatch):
    """Regression #880: a non-ENAMETOOLONG OSError during the
    temp+replace write (e.g. EACCES) must surface, not be swallowed
    by the blanket `except OSError: continue` that under-reported
    what --fix did."""
    import errno

    (tmp_path / "a.py").write_text("old line\n")

    def _boom(*args, **kwargs):
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(cli.tempfile, "mkstemp", _boom)
    comments = [
        _comment(path="a.py", line=1, title="fix", suggestion="new line"),
    ]
    with pytest.raises(OSError):
        cli.apply_suggestions(comments, tmp_path, allowed_paths={"a.py"})
    assert (tmp_path / "a.py").read_text() == "old line\n"


def test_fetch_diff_rejects_empty_base_420():
    """Regression #420: fetch_diff(base='') must not silently diff HEAD."""
    with pytest.raises(ValueError, match="base must not be empty"):
        cli.fetch_diff(base="")
    with pytest.raises(ValueError, match="base must not be empty"):
        cli.fetch_diff(base="   ")


def test_main_rejects_empty_base_flag_420(monkeypatch, capsys):
    calls = []

    def fetch_diff(**kwargs):
        calls.append(kwargs)
        return ""

    monkeypatch.setattr(cli, "fetch_diff", fetch_diff)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--base", ""])
    assert excinfo.value.code == 2
    assert "--base requires a non-empty ref" in capsys.readouterr().err
    assert calls == []


@pytest.mark.parametrize("command", ["", "   "])
def test_main_rejects_blank_check_command_with_fix_420(monkeypatch, capsys, command):
    captured = []
    monkeypatch.setattr(cli, "_run_fix_loop", lambda args: captured.append(args) or 0)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--fix", "--check-command", command])
    assert excinfo.value.code == 2
    assert "--check-command must not be empty" in capsys.readouterr().err
    assert captured == []


@pytest.mark.parametrize(
    "override,expected", [(None, PROMPT_VERSION), ("", PROMPT_VERSION), ("v6", "v6")]
)
def test_cli_uses_the_worker_prompt_unless_overridden(monkeypatch, override, expected):
    monkeypatch.setattr("engine.config.load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    if override is None:
        monkeypatch.delenv("REVIEW_PROMPT_VERSION", raising=False)
    else:
        monkeypatch.setenv("REVIEW_PROMPT_VERSION", override)

    assert cli._cli_settings().prompt_version == expected


def test_apply_suggestions_last_line_without_trailing_newline_645(tmp_path):
    """Regression #645: a file without a final newline still has its last
    line in range; only a newline-terminated file has the phantom split
    element. Mutation-verified: always subtracting 1 (instead of only
    when text ends with newline) skips the last line and fails here."""
    (tmp_path / "a.py").write_text("one\ntwo")
    last = _comment(path="a.py", line=2, title="last", suggestion="TWO")
    applied = cli.apply_suggestions([last], tmp_path, allowed_paths={"a.py"})
    assert [(a["path"], a["line"]) for a in applied] == [("a.py", 2)]
    out = (tmp_path / "a.py").read_text()
    assert out == "one\nTWO"
    assert not out.endswith("\n")

    # One past the last real line is still skipped (no phantom line 3).
    (tmp_path / "a.py").write_text("one\ntwo")
    beyond = _comment(path="a.py", line=3, title="beyond", suggestion="THREE")
    assert cli.apply_suggestions([beyond], tmp_path, allowed_paths={"a.py"}) == []
    assert (tmp_path / "a.py").read_text() == "one\ntwo"


def test_apply_suggestions_cap_counts_applied_not_considered():
    """Regression #1244: the 20-per-iteration cap was sliced BEFORE
    applicability (file exists / line in range), so 20 stale-line
    or missing-file suggestions at high confidence crowded out
    every applicable one. The cap must count applied suggestions."""
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as td:
        root = _P(td)
        (root / "a.py").write_text("one\ntwo\nthree\nfour\nfive\n")
        stale = [
            _comment(
                path="a.py",
                line=999 + i,
                title=f"stale-{i}",
                suggestion="x",
                confidence=0.99,
            )
            for i in range(20)
        ]
        good = _comment(
            path="a.py", line=3, title="good", suggestion="THREE", confidence=0.5
        )
        applied = cli.apply_suggestions(
            stale + [good], root, allowed_paths={"a.py", "missing.py"}
        )
        assert [(a["path"], a["line"]) for a in applied] == [("a.py", 3)]
        assert (root / "a.py").read_text() == "one\ntwo\nTHREE\nfour\nfive\n"

        # Missing-file variant: 20 high-confidence suggestions for a
        # file absent on disk must not crowd out the applicable one.
        (root / "a.py").write_text("one\ntwo\nthree\nfour\nfive\n")
        missing = [
            _comment(
                path="missing.py",
                line=1,
                title=f"miss-{i}",
                suggestion="x",
                confidence=0.99,
            )
            for i in range(20)
        ]
        applied = cli.apply_suggestions(
            missing + [good], root, allowed_paths={"a.py", "missing.py"}
        )
        assert [(a["path"], a["line"]) for a in applied] == [("a.py", 3)]


def test_main_fix_missing_check_command_aborts_before_model_rounds_464(
    monkeypatch, tmp_path, capsys
):
    """Regression #464: a missing --check-command binary must fail fast
    once a non-empty diff exists — before any billed model round or
    suggestion apply — and be reported as a missing command, not as a
    failed check (exit 127)."""
    fixable = [_comment(path="src/a.py", line=1, title="fix me", suggestion="new")]
    calls = _fix_main_setup(monkeypatch, tmp_path, [fixable])

    def no_check(_cmd):
        raise AssertionError("missing binary must be caught before running")

    monkeypatch.setattr(cli, "_run_check_command", no_check)
    rc = cli.main(["--fix", "--check-command", "pascal-no-such-binary-xyz --check"])
    assert rc == 1
    assert calls["prs"] == []
    assert (tmp_path / "src" / "a.py").read_text() == "old\nkeep\n"
    err = capsys.readouterr().err
    assert "check command not found" in err.lower()
    assert "pascal-no-such-binary-xyz" in err
    assert "Check command failed" not in err


def test_main_fix_malformed_check_command_aborts_before_model_rounds_464(
    monkeypatch, tmp_path, capsys
):
    fixable = [_comment(path="src/a.py", line=1, title="fix me", suggestion="new")]
    calls = _fix_main_setup(monkeypatch, tmp_path, [fixable])
    rc = cli.main(["--fix", "--check-command", "echo 'unterminated"])
    assert rc == 1
    assert calls["prs"] == []
    assert "invalid check command" in capsys.readouterr().err


def test_main_fix_missing_check_command_stays_lazy_when_diff_empty_464(
    monkeypatch, tmp_path, capsys
):
    """The preflight runs only once a non-empty diff exists: an empty
    tree must not resolve settings or report the missing binary."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: "")
    monkeypatch.setattr(
        Settings, "from_env", classmethod(lambda cls, **kw: pytest.fail("settings"))
    )
    monkeypatch.setattr(cli, "review_pr", lambda pr, s: pytest.fail("review"))
    rc = cli.main(["--fix", "--check-command", "pascal-no-such-binary-xyz --check"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "check command" not in captured.err.lower()
    assert "No findings." in captured.out


def test_apply_suggestions_cap_selects_in_confidence_order():
    """Review regression (#1244 follow-up): with >20 applicable
    suggestions the cap must be spent in CONFIDENCE order, not in
    alphabetical-file / descending-line order. 20 low-confidence
    suggestions in a.py (lines 25..6) must not crowd out a
    high-confidence suggestion in z.py."""
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as td:
        root = _P(td)
        (root / "a.py").write_text("\n".join(f"a{i}" for i in range(1, 31)) + "\n")
        (root / "z.py").write_text("z1\nz2\n")
        lows = [
            _comment(
                path="a.py",
                line=25 - i,
                title=f"low-{i}",
                suggestion=f"LOW{i}",
                confidence=0.1,
            )
            for i in range(20)
        ]
        high = _comment(
            path="z.py", line=1, title="high", suggestion="HIGH", confidence=0.99
        )
        applied = cli.apply_suggestions(
            lows + [high], root, allowed_paths={"a.py", "z.py"}
        )
        got = {(a["path"], a["line"]) for a in applied}
        assert ("z.py", 1) in got
        assert len(applied) == 20
        assert (root / "z.py").read_text().splitlines()[0] == "HIGH"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_prompt_only_refuses_non_finite_confidence(bad):
    """Regression #1712: --prompt-only emitted bare NaN/Infinity
    literals (invalid JSON) for a directly-constructed Comment with
    non-finite confidence. allow_nan=False must raise loudly instead
    of serializing raw; finite output stays byte-identical."""
    with pytest.raises(ValueError):
        cli.format_findings([_comment(confidence=bad)], prompt_only=True)
    finite = cli.format_findings([_comment(confidence=0.9)], prompt_only=True)
    assert json.loads(finite)[0]["confidence"] == 0.9
    assert "NaN" not in finite and "Infinity" not in finite


def test_format_findings_degrades_huge_int_line_and_confidence():
    """#1738: huge-int line/confidence crashed both output arms
    with the raw 4300-digit ValueError after the billed review.
    Both arms degrade past-sane magnitudes instead of raising;
    ordinary output is unchanged."""
    huge = 10**5000
    for prompt_only in (True, False):
        out = cli.format_findings([_comment(line=huge)], prompt_only=prompt_only)
        assert "Exceeds the limit" not in out
        out = cli.format_findings([_comment(confidence=huge)], prompt_only=prompt_only)
        assert "Exceeds the limit" not in out
    payload = json.loads(
        cli.format_findings([_comment(line=huge, confidence=huge)], prompt_only=True)
    )
    assert payload[0]["line"] is None and payload[0]["confidence"] is None
    finite = cli.format_findings([_comment()], prompt_only=False)
    assert finite.startswith("src/a.py:2 [minor/correctness] Issue")


def test_parse_unified_diff_scales_linearly_not_quadratically_313():
    """Regression #313: patch accumulation used `+=` per line (quadratic),
    so a ~120k-line hunk took seconds of pure parser CPU. Accumulating
    per-file line lists and joining once must stay fast while producing
    byte-identical patches."""
    import time

    body = "".join(f"+line {i}\n" for i in range(120_000))
    diff = (
        "diff --git a/big.py b/big.py\n--- a/big.py\n+++ b/big.py\n"
        "@@ -1 +1,120000 @@\n" + body
    )
    start = time.perf_counter()
    files = cli.parse_unified_diff(diff)
    elapsed = time.perf_counter() - start
    assert files[0]["filename"] == "big.py"
    assert files[0]["patch"].count("\n") == 120_001
    assert files[0]["patch"].startswith("@@ -1 +1,120000 @@\n+line 0\n")
    assert files[0]["patch"].endswith("+line 119999\n")
    assert elapsed < 2.0, f"quadratic accumulation suspected: {elapsed:.2f}s"


def test_parse_unified_diff_headerless_filename_containing_space_b():
    """Regression #207: header-less binary entry whose path contains
    ' b/' must keep the full path, not split at the first marker."""
    diff = (
        "diff --git a/dir b/file.bin b/dir b/file.bin\n"
        "Binary files a/dir b/file.bin and b/dir b/file.bin differ\n"
    )
    assert cli.parse_unified_diff(diff)[0]["filename"] == "dir b/file.bin"


def test_apply_suggestions_skips_line_changed_during_review(tmp_path):
    """Regression #1618: a suggestion authored against the reviewed
    snapshot must not overwrite a target line whose current text no
    longer matches it (file edited during the billed review)."""
    root = tmp_path
    # Current content: a concurrent edit inserted HEADER at line 1.
    (root / "a.py").write_text("HEADER\nBAD\nKEEP\n")
    reviewed_snapshot = {"a.py": ["BAD", "KEEP", ""]}
    comment = _comment(path="a.py", line=1, title="fix bad", suggestion="FIXED")
    applied = cli.apply_suggestions(
        [comment], root, allowed_paths={"a.py"}, reviewed_snapshot=reviewed_snapshot
    )
    assert applied == []
    assert (root / "a.py").read_text() == "HEADER\nBAD\nKEEP\n"
    # Matching target line still applies: restore the reviewed content
    # (no concurrent change) and re-apply the line-1 suggestion.
    (root / "a.py").write_text("BAD\nKEEP\n")
    applied2 = cli.apply_suggestions(
        [comment], root, allowed_paths={"a.py"}, reviewed_snapshot=reviewed_snapshot
    )
    assert [(a["path"], a["line"]) for a in applied2] == [("a.py", 1)]
    assert (root / "a.py").read_text() == "FIXED\nKEEP\n"


def test_main_fix_skips_suggestion_for_line_changed_during_review(
    monkeypatch, tmp_path, capsys
):
    """Regression #1618: in the --fix loop, a concurrent edit made while
    the review is running must not be overwritten at the stale line."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "a.py").write_text("old\nkeep\n")
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: SAMPLE_DIFF)
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **kw: object()))

    calls = {"n": 0}

    def fake_review(pr, settings):
        calls["n"] += 1
        if calls["n"] == 1:
            # Concurrent edit during the first review: insert HEADER
            # before old. Later (confirmation) reviews leave it alone.
            (tmp_path / "src" / "a.py").write_text("HEADER\nold\nkeep\n")
            return [_comment(path="src/a.py", line=1, title="fix me", suggestion="new")]
        return []

    monkeypatch.setattr(cli, "review_pr", fake_review)
    assert cli.main(["--fix", "--max-fix-iterations", "1"]) == 0
    # The stale line-1 suggestion must be skipped, not overwrite HEADER.
    assert (tmp_path / "src" / "a.py").read_text() == "HEADER\nold\nkeep\n"
    assert "applied 0 suggestion(s)" in capsys.readouterr().err


def test_main_fix_from_subdirectory_never_overwrites_colliding_path_693(
    monkeypatch, tmp_path, capsys
):
    """Regression #693: git diff filenames are repo-root-relative, but
    --fix rooted apply_suggestions at Path.cwd(). From a subdirectory
    with a colliding relative path (sub/src/a.py), a suggestion for
    src/a.py overwrote the unrelated file under sub/ and left the real
    target untouched. --fix must resolve the git toplevel."""
    import subprocess as _sp

    def git(*args):
        return _sp.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        )

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("old\nkeep\n")
    (tmp_path / "sub" / "src").mkdir(parents=True)
    (tmp_path / "sub" / "src" / "a.py").write_text("UNRELATED\n")
    git("add", "src/a.py")
    git("commit", "-q", "-m", "init")
    (tmp_path / "src" / "a.py").write_text("changed\nkeep\n")
    monkeypatch.chdir(tmp_path / "sub")
    monkeypatch.setattr(cli, "_cli_settings", lambda: object())
    calls = {"n": 0}

    def fake_review(pr, settings):
        calls["n"] += 1
        if calls["n"] == 1:
            return [_comment(path="src/a.py", line=1, title="fix", suggestion="FIXED")]
        return []

    monkeypatch.setattr(cli, "review_pr", fake_review)
    assert cli.main(["--fix", "--max-fix-iterations", "1"]) == 0
    # The real repo-root target is edited; the colliding subdir file is not.
    assert (tmp_path / "src" / "a.py").read_text() == "FIXED\nkeep\n"
    assert (tmp_path / "sub" / "src" / "a.py").read_text() == "UNRELATED\n"
    assert "applied 1 suggestion(s)" in capsys.readouterr().err


def _git_repo(tmp_path, files, *, message="init"):
    """Create a real git repo in tmp_path with the given files committed."""
    tmp_path.mkdir(parents=True, exist_ok=True)

    def git(*args):
        subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        )

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "T")
    for path, text in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    git("add", "-A")
    git("commit", "-qm", message)
    return git


def test_load_repo_context_reads_base_side_config_rules_and_contracts_1307(tmp_path):
    """Regression #1307: the local CLI ignored .pascal config/rules.
    load_repo_context must read review.toml, .pascal/rules/*.md, auto
    rule files and config contracts from the BASE side (git show), not
    the working tree — a change under review cannot weaken itself."""
    _git_repo(
        tmp_path,
        {
            ".pascal/review.toml": (
                "min_confidence = 0.9\n"
                "allow_nits = true\n"
                "max_comments = 3\n"
                'skip_paths = ["docs/**"]\n'
                'context_files = ["openapi.yaml"]\n'
            ),
            ".pascal/rules/style.md": (
                '---\npaths: ["src/**"]\nseverity: major\n---\nUse explicit returns.\n'
            ),
            "AGENTS.md": "Be careful.\n",
            "openapi.yaml": "openapi: 3.0.0\n",
        },
    )
    # Working-tree edits/untracked files must NOT be picked up.
    (tmp_path / ".pascal/review.toml").write_text(
        "min_confidence = 0.1\nallow_nits = false\n"
    )
    (tmp_path / ".pascal/rules/local.md").write_text("working tree rule\n")

    config, rules, contracts = cli.load_repo_context("HEAD", cwd=str(tmp_path))
    assert config.min_confidence == 0.9
    assert config.allow_nits is True
    assert config.max_comments == 3
    assert config.skip_paths == ("docs/**",)
    assert [r.source for r in rules] == [".pascal/rules/style.md", "AGENTS.md"]
    style = rules[0]
    assert style.paths == ("src/**",)
    assert style.severity == "major"
    assert style.text == "Use explicit returns."
    assert rules[1].text == "Be careful."
    assert contracts == [{"source": "openapi.yaml", "text": "openapi: 3.0.0\n"}]


def test_main_applies_repo_config_skip_rules_and_effective_settings_1307(
    monkeypatch, tmp_path
):
    """Regression #1307: main() must mirror the worker — skip_paths
    filters the diff, rules_for_files payloads ride on pr, and
    effective_settings applies min_confidence/allow_nits/max_comments."""
    _git_repo(
        tmp_path,
        {
            ".pascal/review.toml": (
                "min_confidence = 0.95\n"
                "allow_nits = true\n"
                "max_comments = 2\n"
                'skip_paths = ["docs/**"]\n'
            ),
            ".pascal/rules/src.md": ('---\npaths: ["src/**"]\n---\nRule for src.\n'),
        },
    )
    diff = (
        "diff --git a/src/a.py b/src/a.py\n"
        "--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        "diff --git a/docs/readme.md b/docs/readme.md\n"
        "--- a/docs/readme.md\n+++ b/docs/readme.md\n@@ -1 +1 @@\n-a\n+b\n"
    )
    captured = {}

    def fake_review(pr, settings):
        captured["pr"] = pr
        captured["settings"] = settings
        return []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: diff)
    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(
            lambda cls, **kw: Settings(
                base_url="u",
                api_key="k",
                model="m",
                min_confidence=0.5,
                allow_nits=False,
            )
        ),
    )
    monkeypatch.setattr(cli, "review_pr", fake_review)
    assert cli.main([]) == 0
    pr = captured["pr"]
    assert [f["filename"] for f in pr["files"]] == ["src/a.py"]
    assert [r["source"] for r in pr["rules"]] == [".pascal/rules/src.md"]
    assert pr["rules"][0]["text"] == "Rule for src."
    settings = captured["settings"]
    assert settings.min_confidence == 0.95
    assert settings.allow_nits is True
    assert settings.max_comments == 2


def test_main_all_paths_skipped_reports_no_changes_1307(monkeypatch, tmp_path):
    """skip_paths removing every changed file must behave like an empty
    diff: no model call, "No changes to review."."""
    _git_repo(
        tmp_path,
        {".pascal/review.toml": 'skip_paths = ["docs/**"]\n'},
    )
    diff = (
        "diff --git a/docs/readme.md b/docs/readme.md\n"
        "--- a/docs/readme.md\n+++ b/docs/readme.md\n@@ -1 +1 @@\n-a\n+b\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: diff)
    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(
            lambda cls, **kw: Settings(
                base_url="u",
                api_key="k",
                model="m",
                min_confidence=0.5,
                allow_nits=False,
            )
        ),
    )

    def fail_review(pr, settings):
        raise AssertionError("skipped-to-empty diff must not call the model")

    monkeypatch.setattr(cli, "review_pr", fail_review)
    assert cli.main([]) == 0


def test_main_loads_repo_context_from_base_ref_1307(monkeypatch):
    """--base REF is the base side for config/rules (not HEAD)."""
    from engine.rules import RepoConfig

    seen = {}

    def fake_load(ref="HEAD", **kw):
        seen["ref"] = ref
        return RepoConfig(), [], []

    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: SAMPLE_DIFF)
    monkeypatch.setattr(cli, "load_repo_context", fake_load)
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **kw: object()))
    monkeypatch.setattr(cli, "review_pr", lambda pr, settings: [])
    assert cli.main(["--base", "origin/main"]) == 0
    assert seen["ref"] == "origin/main"


def test_apply_suggestions_revalidates_symlink_swap_before_replace(
    tmp_path, monkeypatch
):
    """Regression #1619: the lexical symlink walk is check-time only.
    If a directory component is swapped for a symlink to an outside dir
    after the read (e.g. during the temp write), the pre-replace
    revalidation must abort the file instead of writing through it."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.py").write_text("PWNED\n")
    root = tmp_path / "tree"
    (root / "real").mkdir(parents=True)
    (root / "real" / "a.py").write_text("one\ntwo\n")

    real_mkstemp = tempfile.mkstemp

    def swapping_mkstemp(*args, **kwargs):
        # After the file was read and the temp is being created, swap
        # the directory for a symlink to the outside dir.
        fd, tmpname = real_mkstemp(*args, **kwargs)
        (root / "real").rename(root / "real-old")
        (root / "real").symlink_to(outside, target_is_directory=True)
        return fd, tmpname

    monkeypatch.setattr(cli.tempfile, "mkstemp", swapping_mkstemp)
    applied = cli.apply_suggestions(
        [_comment(path="real/a.py", line=1, title="t", suggestion="FIXED")],
        root,
        allowed_paths={"real/a.py"},
    )
    assert applied == []
    assert (outside / "a.py").read_text() == "PWNED\n"


def test_run_check_command_keeps_stdout_when_stderr_fills_tail():
    """Regression #1620: a stderr tail that alone fills
    _CHECK_TAIL_CHARS must not evict the entire stdout segment — the
    failing assertion on stdout is the evidence the next review needs."""
    import sys

    emit = (
        "import sys;sys.stdout.write('STDOUT-FAIL-MARKER\\n');"
        "sys.stdout.flush();"
        "sys.stderr.write('E'*3000);sys.stderr.flush();"
        "sys.exit(3)"
    )
    cmd = f"{shlex.quote(sys.executable)} -c {shlex.quote(emit)}"
    returncode, output = cli._run_check_command(cmd)
    assert returncode == 3
    assert len(output) <= cli._CHECK_TAIL_CHARS
    assert "STDOUT-FAIL-MARKER" in output
    assert "E" * 500 in output  # stderr still represented


def test_run_check_command_small_both_streams_preserved():
    """Both small streams are preserved verbatim (combined)."""
    import sys

    emit = "import sys;sys.stdout.write('OUTSMALL\\n');sys.stderr.write('ERRSMALL\\n')"
    cmd = f"{shlex.quote(sys.executable)} -c {shlex.quote(emit)}"
    returncode, output = cli._run_check_command(cmd)
    assert returncode == 0
    assert "OUTSMALL" in output
    assert "ERRSMALL" in output


def test_apply_suggestions_skips_target_removed_before_mode_check_2402(
    tmp_path, monkeypatch
):
    """Regression #2402: a target deleted between read and the
    writability stat raised FileNotFoundError out of _load instead of
    skipping the candidate."""
    from pathlib import Path

    (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
    target = (tmp_path / "a.py").resolve()
    orig_stat = Path.stat
    calls = []

    def fake_stat(self, *args, **kwargs):
        if self == target and kwargs.get("follow_symlinks", True):
            calls.append(self)
            if len(calls) >= 4:
                raise FileNotFoundError("gone between read and mode check")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fake_stat)
    comment = _comment(path="a.py", line=2, title="fix", suggestion="y = 9")
    assert cli.apply_suggestions([comment], tmp_path, allowed_paths={"a.py"}) == []
    assert (tmp_path / "a.py").read_text() == "x = 1\ny = 2\n"


def test_apply_suggestions_skips_huge_int_confidence(tmp_path):
    """Regression #2315: huge-int confidence (e.g. 10**400) must be skipped
    rather than crashing apply_suggestions with OverflowError."""
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
    huge = Comment(
        path="a.py",
        line=2,
        severity="major",
        category="correctness",
        title="t",
        body="b",
        confidence=10**400,
        suggestion="y = 9",
    )
    applied = cli.apply_suggestions([huge], tmp_path, allowed_paths={"a.py"})
    assert applied == []
    assert (tmp_path / "a.py").read_text() == "x = 1\ny = 2\n"


def test_main_stderr_note_when_verification_skipped_1775(monkeypatch, capsys):
    """Regression #1775: the CLI never read verify_skipped, so findings
    from a review whose verification was skipped printed as if
    verified. It must warn on stderr while stdout stays parseable."""
    monkeypatch.setattr(cli, "fetch_diff", lambda **kw: SAMPLE_DIFF)
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **kw: object()))

    def fake_review(pr, settings):
        pr["verify_skipped"] = True
        return [_comment()]

    monkeypatch.setattr(cli, "review_pr", fake_review)
    assert cli.main([]) == 0
    captured = capsys.readouterr()
    assert "verification was requested but skipped" in captured.err
    assert "unverified" in captured.err
    assert "verify_skipped" not in captured.out

    # And no note when verification actually ran.
    monkeypatch.setattr(cli, "review_pr", lambda pr, settings: [_comment()])
    assert cli.main([]) == 0
    assert "skipped" not in capsys.readouterr().err


def test_git_output_is_decoded_as_utf8_under_ascii_parent_locale(tmp_path):
    """Regression #1485: git diff and check-command subprocess output was
    decoded with the parent locale; under LC_ALL=C valid UTF-8 became
    replacement-char soup. Both sites now pin encoding='utf-8'."""
    import sys
    from pathlib import Path

    child = tmp_path / "emit.py"
    child.write_text("import sys\nsys.stdout.buffer.write(b'caf\\xc3\\xa9')")
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import shlex, subprocess, sys\n"
        "from scripts import review as cli\n"
        "child, cwd = sys.argv[1], sys.argv[2]\n"
        "diff = cli._run_git_diff(\n"
        "    [sys.executable, child], cwd=cwd, runner=subprocess.run\n"
        ")\n"
        "rc, out = cli._run_check_command(shlex.join([sys.executable, child]))\n"
        "assert rc == 0, (rc, out)\n"
        "sys.stdout.buffer.write(\n"
        "    ('diff=' + diff + '|check=' + out).encode('utf-8')\n"
        ")\n"
    )
    env = dict(
        os.environ,
        LC_ALL="C",
        LANG="C",
        PYTHONCOERCECLOCALE="0",
        PYTHONUTF8="0",
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
    )
    proc = subprocess.run(
        [sys.executable, str(probe), str(child), str(tmp_path)],
        capture_output=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert proc.stdout.decode("utf-8") == "diff=café|check=café"


def test_main_unicode_findings_under_ascii_stdout(monkeypatch):
    """Regression #1486: valid Unicode findings crashed UnicodeEncodeError
    on print under an ascii stdout locale, after the billed review."""
    import io
    import sys

    original = sys.stdout
    _stub_main(monkeypatch, [_comment(title="café bug")])
    for argv in ([], ["--prompt-only"]):
        buf = io.BytesIO()
        fake = io.TextIOWrapper(buf, encoding="ascii", errors="strict")
        monkeypatch.setattr(sys, "stdout", fake)
        try:
            assert cli.main(argv) == 0
            fake.flush()
            assert "café bug" in buf.getvalue().decode("utf-8")
        finally:
            # Detach the wrapper each iteration (Pascal review): avoids
            # unflushed/unclosed TextIOWrapper warnings and leaves no
            # stale object for the next loop pass.
            fake.detach()
            # Restore the real stdout before asserting so a failed
            # assertion cannot leave the suite writing into a detached
            # wrapper (and the error report stays visible).
            monkeypatch.setattr(sys, "stdout", original)


def test_print_findings_flushes_text_before_utf8_bytes(monkeypatch):
    """Buffered text written earlier must stay ahead of UTF-8 findings."""
    import io
    import sys

    buf = io.BytesIO()
    fake = io.TextIOWrapper(buf, encoding="ascii", errors="strict")
    monkeypatch.setattr(sys, "stdout", fake)
    try:
        fake.write("progress\n")
        cli._print_findings("café bug")
        assert buf.getvalue().decode("utf-8") == "progress\ncafé bug\n"
    finally:
        fake.detach()


def test_print_findings_escapes_without_binary_buffer(monkeypatch):
    """#1486 follow-up: a text-only stdout (no .buffer) under an ascii
    codec must not raise — neither from print() nor from the fallback
    building its escaped payload."""
    import io
    import sys

    class TextOnly:
        encoding = "ascii"
        errors = "strict"

        def __init__(self):
            self.chunks = []

        def write(self, data):
            data.encode("ascii", "strict")  # model a strict ascii sink
            self.chunks.append(data)

        def flush(self):
            pass

    stream = TextOnly()
    monkeypatch.setattr(sys, "stdout", stream)
    # Callers pass format_findings() output, which has no trailing
    # newline; _print_findings supplies it (both the byte and print
    # paths), so the test input mirrors that contract (Pascal review).
    cli._print_findings("café bug")
    out = "".join(stream.chunks)
    assert out == "caf\\xe9 bug\n"
    assert out.isascii()
    assert stream.encoding == "ascii"  # untouched by the fallback
    del io


def test_print_findings_unknown_codec_still_prints(monkeypatch):
    """#1486 follow-up: an unknown encoding name makes encode() raise
    LookupError; _print_findings must still print rather than raise."""
    import sys

    class TextOnly:
        encoding = "not-a-real-codec"
        errors = "strict"

        def __init__(self):
            self.chunks = []

        def write(self, data):
            self.chunks.append(data)

        def flush(self):
            pass

    stream = TextOnly()
    monkeypatch.setattr(sys, "stdout", stream)
    cli._print_findings("café bug")
    out = "".join(stream.chunks)
    assert out == "caf\\xe9 bug\n"
    assert out.isascii()


def test_fetch_diff_pins_submodule_short_against_diff_submodule_config(tmp_path):
    """Regression #1659: with `diff.submodule=diff`, git diff recursed into
    a submodule and emitted ordinary file hunks for files inside the nested
    repo, so --fix would write into a different git repository. Every
    surface pins --submodule=short."""

    def git(*args, cwd):
        subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        )

    inner = tmp_path / "inner"
    inner.mkdir()
    git("init", "-q", cwd=inner)
    git("config", "user.email", "t@example.com", cwd=inner)
    git("config", "user.name", "T", cwd=inner)
    (inner / "s.py").write_text("one\ntwo\nthree\n")
    git("add", "s.py", cwd=inner)
    git("commit", "-qm", "inner", cwd=inner)

    superp = tmp_path / "super"
    superp.mkdir()
    git("init", "-q", cwd=superp)
    git("config", "user.email", "t@example.com", cwd=superp)
    git("config", "user.name", "T", cwd=superp)
    (superp / "readme.txt").write_text("root\n")
    git("add", "readme.txt", cwd=superp)
    git("commit", "-qm", "root", cwd=superp)
    git(
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(inner),
        "sub",
        cwd=superp,
    )
    git("commit", "-qm", "add sub", cwd=superp)
    git("config", "diff.submodule", "diff", cwd=superp)
    (superp / "sub" / "s.py").write_text("one\ntwo-FIXED\nthree\n")

    diff = cli.fetch_diff(cwd=str(superp))
    assert "sub/s.py" not in diff
    files = cli.parse_unified_diff(diff)
    assert all(f["filename"] == "sub" for f in files), files


def test_fetch_diff_from_subdirectory_ignores_diff_relative_693(tmp_path):
    """Regression #693 review: a repo with `diff.relative=true` makes
    `git diff` emit cwd-relative paths when run from a subdirectory.
    --fix applies suggestions at the worktree toplevel, so the paths
    must stay repo-root-relative — pin --no-relative on the surface."""
    import subprocess as _sp

    def git(*args):
        _sp.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        )

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "T")
    git("config", "diff.relative", "true")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.py").write_text("x = 1\n")
    git("add", "sub/a.py")
    git("commit", "-qm", "init")
    (sub / "a.py").write_text("x = 2\n")

    diff = cli.fetch_diff(cwd=str(sub))
    files = cli.parse_unified_diff(diff)
    assert [f["filename"] for f in files] == ["sub/a.py"]


def test_fetch_diff_ignores_repo_textconv_and_ext_diff_drivers(tmp_path):
    """Regression #1658: a repo-configured textconv driver transforms the
    diff content into different line coordinates than the real file, so
    --fix applying suggestions by line number corrupted the wrong line.
    Every surface must pass --no-textconv and --no-ext-diff."""
    import subprocess as _sp

    def git(*args):
        _sp.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        )

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "T")
    # Textconv driver that prefixes a header line, shifting all line
    # numbers by one in the transformed output.
    git("config", "diff.upper.textconv", "sed 's/^/X:/'")
    (tmp_path / ".gitattributes").write_text("*.txt diff=upper\n")
    (tmp_path / "a.txt").write_text("first\nsecond\nthird\n")
    git("add", ".gitattributes", "a.txt")
    git("commit", "-qm", "init")
    (tmp_path / "a.txt").write_text("first\nsecond-FIXED\nthird\n")

    diff = cli.fetch_diff(cwd=str(tmp_path))
    assert "second-FIXED" in diff
    assert "X:" not in diff

    # Ext-diff driver: configured but must never be invoked.
    marker = tmp_path / "ext-diff-called"
    driver = tmp_path / "extdiff.sh"
    driver.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 0\n")
    driver.chmod(0o755)
    git("config", "diff.external", str(driver))
    diff = cli.fetch_diff(cwd=str(tmp_path))
    assert "second-FIXED" in diff
    assert not marker.exists()


def test_apply_suggestions_refuses_cr_only_and_vt_ff_segments_692(tmp_path):
    """Regression #692: lines were split on LF only, so a CR-only file was
    one 'line' and a line-1 suggestion destroyed the rest of the file;
    VT/FF-segmented lines lost every following segment. The model's line
    numbers follow splitlines(), so apply must refuse interior line
    boundaries instead of overwriting unrelated content."""
    cr_only = tmp_path / "cr.py"
    cr_only.write_bytes(b"one\rtwo\rthree\r")
    cr_nonewline = tmp_path / "cr2.py"
    cr_nonewline.write_bytes(b"one\rtwo\rthree")
    vff = tmp_path / "vff.py"
    vff.write_bytes(b"one\x0ctwo\nthree\n")
    applied = cli.apply_suggestions(
        [
            _comment(path="cr.py", line=1, title="cr", suggestion="ONE"),
            _comment(path="cr2.py", line=1, title="cr2", suggestion="ONE"),
            _comment(path="vff.py", line=1, title="vff", suggestion="ONE"),
        ],
        tmp_path,
        allowed_paths={"cr.py", "cr2.py", "vff.py"},
    )
    assert applied == []
    assert cr_only.read_bytes() == b"one\rtwo\rthree\r"
    assert cr_nonewline.read_bytes() == b"one\rtwo\rthree"
    assert vff.read_bytes() == b"one\x0ctwo\nthree\n"


def test_main_fix_rejects_empty_check_command_at_parse_time_1432(monkeypatch, capsys):
    """Regression #1432: --check-command "" was falsy in _run_fix_loop,
    so the verification gate was silently skipped and the loop could
    exit 0. An explicit empty command must be a parse error (exit 2)
    before any review/apply work."""
    called = []
    monkeypatch.setattr(cli, "_run_fix_loop", lambda args: called.append(args) or 0)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--fix", "--check-command", ""])
    assert excinfo.value.code == 2
    assert "non-empty" in capsys.readouterr().err
    assert called == []


def test_apply_suggestions_skips_whitespace_only_suggestion_2625(tmp_path):
    """Regression #2625: whitespace-only replacements must be skipped by
    apply_suggestions, mirroring the #1522 emitter predicate."""
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    comments = [
        cli.Comment(
            path="a.py",
            line=1,
            severity="major",
            category="correctness",
            title="Blank",
            body="B",
            confidence=0.9,
            suggestion="   \t  ",
        ),
        cli.Comment(
            path="a.py",
            line=2,
            severity="major",
            category="correctness",
            title="Real",
            body="B",
            confidence=0.8,
            suggestion="    y = 3",
        ),
    ]
    applied = cli.apply_suggestions(comments, tmp_path, {"a.py"})
    assert len(applied) == 1
    assert applied[0]["line"] == 2
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x = 1\n    y = 3\n"


@pytest.mark.parametrize(
    "config_key,config_value",
    [
        ("color.ui", "always"),
        ("diff.mnemonicPrefix", "true"),
        ("diff.external", os.path.abspath(__file__)),  # any executable: would emit junk
    ],
)
def test_fetch_diff_pins_format_against_hostile_gitconfig(
    tmp_path, config_key, config_value
):
    """Regression #556: local gitconfig color.ui=always / diff.external /
    diff.mnemonicPrefix mangled `git diff` output (false-clean exit 0 or
    w/ paths) because fetch_diff pinned no format flags."""

    def git(*args):
        subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        )

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "T")
    (tmp_path / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("commit", "-qm", "init")
    (tmp_path / "a.py").write_text("x = 2\n")
    git("config", config_key, config_value)
    diff = cli.fetch_diff(cwd=str(tmp_path))
    files = cli.parse_unified_diff(diff)
    assert [f["filename"] for f in files] == ["a.py"]
    assert "\x1b[" not in diff


@pytest.mark.parametrize("kind,sign", [("new", "+"), ("deleted", "-")])
def test_added_or_deleted_submodule_is_patchless_1660(kind, sign):
    """Adding or removing a submodule carries the mode on its own line."""
    diff = (
        "diff --git a/vendor/lib b/vendor/lib\n"
        f"{kind} file mode 160000\n"
        "index 0000000..1234567\n"
        "@@ -0,0 +1 @@\n"
        f"{sign}Subproject commit {'1' * 40}\n"
        "\\ No newline at end of file\n"
    )
    [entry] = cli.parse_unified_diff(diff)
    assert entry == {"filename": "vendor/lib", "patch": ""}


# ── pascal review <PR URL> ────────────────────────────────────────────

PR_URL = "https://github.com/o/r/pull/7"


def _stub_url(monkeypatch, comments, *, title="A title", extras=None, routes=()):
    import types

    monkeypatch.setattr(
        cli,
        "fetch_public_pr",
        lambda owner, repo, number: {
            "title": title,
            "body": "Why",
            "diff": SAMPLE_DIFF,
        },
    )
    settings = types.SimpleNamespace(routes=routes)
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **kw: settings))

    def unexpected(*a, **kw):
        raise AssertionError("URL mode must not touch the local repository")

    monkeypatch.setattr(cli, "fetch_diff", unexpected)
    monkeypatch.setattr(cli, "load_repo_context", unexpected)
    captured = {}

    def fake_review(pr, got):
        captured.update(pr=dict(pr), settings=got)
        pr.update(extras or {})
        return comments

    monkeypatch.setattr(cli, "review_pr", fake_review)
    captured["expected_settings"] = settings
    return captured


def _routes():
    from engine.config import Route

    return (
        Route("openrouter", "https://openrouter.ai/api/v1", ("a",), "k"),
        Route("local", "http://localhost:8080/v1", ("auto",), "k"),
    )


def test_url_mode_prints_summary_risk_and_confidence(monkeypatch, capsys):
    captured = _stub_url(
        monkeypatch,
        [_comment()],
        extras={"intent": "Adds a thing.", "merge_risk": "medium"},
    )
    assert cli.main([PR_URL]) == 0
    out, err = capsys.readouterr()
    assert "Adds a thing." in out
    assert "Merge risk: medium" in out
    assert "src/a.py:2 [minor/correctness] Issue (confidence 0.90)" in out
    assert "o/r#7" in err and "A title" in err
    assert captured["pr"]["title"] == "A title"
    assert captured["pr"]["body"] == "Why"


def test_url_mode_runs_on_the_live_settings_unchanged(monkeypatch):
    captured = _stub_url(monkeypatch, [])
    cli.main([PR_URL])
    assert captured["settings"] is captured["expected_settings"]


def test_url_mode_prompt_only_keeps_stdout_json(monkeypatch, capsys):
    _stub_url(monkeypatch, [_comment()], extras={"intent": "X"}, routes=_routes())
    assert cli.main([PR_URL, "--prompt-only"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["title"] == "Issue"


def test_url_mode_honours_fail_on(monkeypatch):
    _stub_url(monkeypatch, [_comment(severity="major")])
    assert cli.main([PR_URL, "--fail-on", "major"]) == 1


def test_url_mode_strips_terminal_controls(monkeypatch, capsys):
    _stub_url(
        monkeypatch,
        [_comment(title="Bad\x1b[2J\x9b1m", body="one\ntwo\u202e\rthree")],
        title="Hi\x1b]0;owned\x07\nSending to: nobody",
        extras={"intent": "Sum\x1b[31mmary"},
    )
    assert cli.main([PR_URL]) == 0
    out, err = capsys.readouterr()
    for ch in "\x1b\x07\x9b\u202e\r":
        assert ch not in out + err
    assert "\nSending to: nobody" not in err
    assert "one\n" in out


@pytest.mark.parametrize(
    "extra", [["--staged"], ["--base", "main"], ["--fix"], ["--title", "x"]]
)
def test_url_mode_rejects_local_diff_flags(extra, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([PR_URL, *extra])
    assert exc.value.code == 2
    assert "PR URL" in capsys.readouterr().err


def test_bad_url_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["main"])
    assert exc.value.code == 2
    assert "OWNER/REPO/pull/NUMBER" in capsys.readouterr().err


def test_url_fetch_error_exits_nonzero(monkeypatch, capsys):
    _stub_url(monkeypatch, [])

    def fail(*a):
        raise RuntimeError("PR not found")

    monkeypatch.setattr(cli, "fetch_public_pr", fail)
    assert cli.main([PR_URL]) == 1
    assert "PR not found" in capsys.readouterr().err


def test_url_mode_fails_with_next_steps_when_no_route_works(monkeypatch, capsys):
    _stub_url(monkeypatch, [])

    def fail(*a):
        raise RuntimeError("all routes failed\x1b[2J")

    monkeypatch.setattr(cli, "review_pr", fail)
    assert cli.main([PR_URL]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "all routes failed" in err and "\x1b" not in err
    assert "OPENROUTER_API_KEY" in err and "LOCAL_API_KEY" in err


@pytest.mark.parametrize("argv", [[], [PR_URL]])
def test_route_chain_is_named_before_the_diff_is_sent(monkeypatch, capsys, argv):
    import types

    if argv:
        _stub_url(monkeypatch, [])
    else:
        _stub_main(monkeypatch, [])
    settings = types.SimpleNamespace(routes=_routes())
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **kw: settings))
    monkeypatch.setattr(cli, "effective_settings", lambda s, c: s)

    def review(pr, got):
        err = capsys.readouterr().err
        assert "openrouter (a), then local (auto)" in err
        return []

    monkeypatch.setattr(cli, "review_pr", review)
    assert cli.main(argv) == 0


def test_fix_loop_names_the_route_chain_once(monkeypatch, capsys):
    import types

    _stub_main(monkeypatch, [])
    settings = types.SimpleNamespace(routes=_routes())
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **kw: settings))
    monkeypatch.setattr(cli, "effective_settings", lambda s, c: s)
    assert cli.main(["--fix"]) == 0
    assert capsys.readouterr().err.count("openrouter (a)") == 1
