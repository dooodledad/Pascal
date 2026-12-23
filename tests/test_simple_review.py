"""TDD for scripts/simple_review argv handling (issue #62)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from engine.prompt import PROMPT_VERSION
from scripts import review as review_cli, simple_review


def test_main_empty_list_is_usage_error_regardless_of_sys_argv(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["prog", "/nonexistent.jsonl"])
    assert simple_review.main([]) == 2
    assert "Usage:" in capsys.readouterr().err


def test_main_extra_args_are_usage_error_and_never_review(
    tmp_path, monkeypatch, capsys
):
    """#1723: arguments after the PR path were silently ignored and
    the billed review ran anyway. Any extra arg is the same usage
    error (exit 2) as empty argv, and review_pr is never called."""
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{"title": "t", "files": []}\n')

    calls = []
    monkeypatch.setattr(
        simple_review, "review_pr", lambda *a, **k: calls.append(1) or []
    )

    for extra in (["--bogus"], ["--help"], ["extra"], ["--bogus", "more"]):
        assert simple_review.main([str(pr_file), *extra]) == 2
        assert "Usage:" in capsys.readouterr().err
    assert calls == []


def test_main_help_flag_prints_usage_and_exits_zero(capsys, monkeypatch):
    """Regression #254: --help/-h was treated as a PR file path and
    exited 1 with "PR file not found: --help" instead of printing usage
    with exit 0 like sibling scripts."""
    calls = []
    monkeypatch.setattr(
        simple_review, "review_pr", lambda *a, **k: calls.append(1) or []
    )
    for flag in ("--help", "-h"):
        assert simple_review.main([flag]) == 0
        captured = capsys.readouterr()
        assert "Usage:" in captured.out
        assert captured.err == ""
    assert calls == []


def test_serialize_comments_rejects_non_finite_confidence():
    """#1725: non-finite confidence serialized to bare NaN/Infinity
    (invalid strict JSON) -- the #1712 allow_nan=False fix missed
    this sibling runner. Raises loudly; finite output unchanged."""
    from engine.schema import Comment

    def comment(confidence):
        return Comment(
            path="a.py",
            line=1,
            severity="major",
            category="correctness",
            title="t",
            body="b",
            confidence=confidence,
        )

    for bad in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            simple_review._serialize_comments([comment(bad)])
    finite = simple_review._serialize_comments([comment(0.5)])
    assert json.loads(finite)[0]["confidence"] == 0.5


def test_main_non_finite_confidence_is_clean_error(tmp_path, monkeypatch, capsys):
    """#1725: the print of serialized comments sat outside any try,
    so a non-finite confidence tracebacks after the billed review.
    It now exits 1 with the clean error line and no traceback."""
    from engine.schema import Comment

    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{"title": "t", "files": []}\n')
    bad = Comment(
        path="a.py",
        line=1,
        severity="major",
        category="correctness",
        title="t",
        body="b",
        confidence=float("inf"),
    )
    monkeypatch.setattr(simple_review, "review_pr", lambda pr, settings: [bad])
    monkeypatch.setattr(
        review_cli.Settings, "from_env", staticmethod(lambda **kw: object())
    )
    assert simple_review.main([str(pr_file)]) == 1
    err = capsys.readouterr().err
    assert "Error reviewing PR" in err
    assert "Traceback" not in err


def test_main_settings_failure_is_clean_error(tmp_path, monkeypatch, capsys):
    """Regression #93: settings load failure exits 1, no traceback."""
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{"title": "t", "files": []}\n')

    def boom(**kw):
        raise ValueError("REVIEW_TIMEOUT_S must be a number, got 'banana'")

    monkeypatch.setattr(review_cli.Settings, "from_env", staticmethod(boom))
    assert simple_review.main([str(pr_file)]) == 1
    err = capsys.readouterr().err
    assert "Error loading settings" in err
    assert "REVIEW_TIMEOUT_S must be a number" in err


def test_main_review_failure_is_clean_error(tmp_path, monkeypatch, capsys):
    """Regression #1046: engine/transport failures from review_pr exit 1
    with a clean stderr line, never a raw traceback (mirrors #93)."""
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{"title": "t", "files": []}\n')

    def boom(pr, settings):
        raise ConnectionError("endpoint refused")

    monkeypatch.setattr(simple_review, "review_pr", boom)
    # Settings must load for the test to reach review_pr: stub a benign
    # Settings.from_env (real route resolution now fails in key-less CI
    # envs — the review-failure path is what this pins, cf. #93 twin).
    monkeypatch.setattr(
        review_cli.Settings, "from_env", staticmethod(lambda **kw: object())
    )
    assert simple_review.main([str(pr_file)]) == 1
    err = capsys.readouterr().err
    assert "Error reviewing PR" in err
    assert "endpoint refused" in err
    assert "Traceback" not in err


def test_main_none_falls_back_to_sys_argv(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["prog"])
    assert simple_review.main(None) == 2
    assert "Usage:" in capsys.readouterr().err
    # With a path in sys.argv it is used (and fails to load, exit 1) —
    # proving the None fallback reads process argv.
    monkeypatch.setattr(sys, "argv", ["prog", "/nonexistent.jsonl"])
    assert simple_review.main(None) == 1


def test_load_pr_reads_lazily_without_materializing_whole_file_255(
    tmp_path, monkeypatch
):
    """Regression #255: _load_pr called path.read_text() and splitlines,
    materializing a whole JSONL dataset just to read its first record.
    It must iterate the file lazily instead."""
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{"title": "first", "files": []}\n' + '{"x": 1}\n' * 5000)

    def fail_read_text(self, *a, **k):
        raise AssertionError("_load_pr must not materialize the whole file")

    monkeypatch.setattr(Path, "read_text", fail_read_text)
    assert simple_review._load_pr(pr_file) == {"title": "first", "files": []}


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_load_pr_preserves_unicode_separators_in_jsonl(tmp_path, separator, newline):
    pr_file = tmp_path / "pr.jsonl"
    record = {
        "title": f"Fix{separator}thing",
        "body": f"First{separator}second",
        "files": [],
    }
    contents = newline.join(
        ["", "  ", json.dumps(record, ensure_ascii=False), '{"title": "later"}', ""]
    )
    pr_file.write_bytes(contents.encode("utf-8"))

    # Isolate the line-boundary regression from the system encoding issue (#317).
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-c",
            "import json, sys; from pathlib import Path; from scripts.simple_review import _load_pr; "
            "print(json.dumps(_load_pr(Path(sys.argv[1]))))",
            str(pr_file),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == record


@pytest.mark.parametrize(
    "payload", ["[1, 2]", "42", '"a string"'], ids=["list", "number", "string"]
)
def test_main_non_dict_toplevel_is_clean_error(tmp_path, capsys, payload):
    """Regression #730: valid JSON that is not an object must not traceback."""
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text(payload + "\n")

    assert simple_review.main([str(pr_file)]) == 1
    err = capsys.readouterr().err
    assert "Error loading PR" in err
    assert "JSON object" in err


def test_load_pr_rejects_non_dict_record(tmp_path):
    """#730: the shape guard lives in _load_pr, like scripts/review.py."""
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text("[1, 2]\n")

    with pytest.raises(ValueError, match="JSON object"):
        simple_review._load_pr(pr_file)


def test_load_pr_still_accepts_an_object_record(tmp_path):
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{"title": "t", "files": []}\n')

    assert simple_review._load_pr(pr_file) == {"title": "t", "files": []}


def test_serialize_comments_handles_lone_surrogates_1367():
    """Regression #1367: ensure_ascii=False emitted raw lone surrogates
    that crashed print() with UnicodeEncodeError after the billed review.
    Escaped JSON must encode to UTF-8 and round-trip."""
    from engine.schema import Comment

    comment = Comment(
        path="a.py",
        line=1,
        severity="major",
        category="correctness",
        title="x",
        body="b",
        confidence=0.5,
    )
    # Comment replaces surrogates itself since #2984; put them back, so that
    # this still covers the serializer on its own.
    object.__setattr__(comment, "title", "\ud800x")
    object.__setattr__(comment, "body", "b\udfff")
    output = simple_review._serialize_comments([comment])
    encoded = output.encode("utf-8")  # must not raise
    assert "\\ud800" in output  # escaped, not raw
    parsed = json.loads(encoded.decode("utf-8"))
    assert parsed[0]["title"] == "\ud800x"
    assert parsed[0]["body"] == "b\udfff"


def test_load_pr_rejects_all_whitespace_file(tmp_path):
    """#929: a PR file with no JSON line raises ValueError, not None."""
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text("   \n\n  \n")

    with pytest.raises(ValueError, match="contains no JSON data"):
        simple_review._load_pr(pr_file)


def test_main_all_whitespace_pr_file_is_clean_error(tmp_path, capsys):
    """#929: main() turns the no-JSON guard into rc=1, not a traceback."""
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text("   \n\n  \n")

    assert simple_review.main([str(pr_file)]) == 1
    err = capsys.readouterr().err
    assert "Error loading PR" in err
    assert "contains no JSON data" in err


def test_load_pr_still_accepts_object_after_blank_lines(tmp_path):
    """#929: blank leading lines before a real record still load."""
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('\n\n{"title": "t", "files": []}\n')

    assert simple_review._load_pr(pr_file) == {"title": "t", "files": []}


@pytest.mark.parametrize(
    "override,expected", [(None, PROMPT_VERSION), ("", PROMPT_VERSION), ("v6", "v6")]
)
def test_simple_review_uses_the_worker_prompt_unless_overridden(
    monkeypatch, override, expected
):
    """Sibling of #1234's CLI test: simple_review must not silently run v6."""
    monkeypatch.setattr("engine.config.load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    if override is None:
        monkeypatch.delenv("REVIEW_PROMPT_VERSION", raising=False)
    else:
        monkeypatch.setenv("REVIEW_PROMPT_VERSION", override)

    assert simple_review._cli_settings().prompt_version == expected


def test_serialize_comments_degrades_huge_int_line_and_confidence():
    """#1739: huge-int line/confidence crashed json.dumps with the
    raw 4300-digit ValueError after the billed review. The
    serializer degrades them to None (worker _bounded_int twin);
    ordinary findings serialize byte-identically."""
    from engine.schema import Comment

    def comment(**kw):
        base = dict(
            path="a.py",
            line=1,
            severity="major",
            category="correctness",
            title="t",
            body="b",
            confidence=0.9,
        )
        base.update(kw)
        return Comment(**base)

    huge = 10**5000
    out = json.loads(
        simple_review._serialize_comments(
            [comment(line=huge), comment(confidence=huge)]
        )
    )
    assert out[0]["line"] is None and out[0]["confidence"] == 0.9
    assert out[1]["line"] == 1 and out[1]["confidence"] is None
    finite = json.loads(simple_review._serialize_comments([comment()]))
    assert finite[0]["line"] == 1 and finite[0]["confidence"] == 0.9


def test_main_huge_int_line_is_clean_not_traceback(tmp_path, monkeypatch, capsys):
    """#1739: findings must print (degraded) instead of dying with
    a post-billing traceback at the serialize/print site."""
    from engine.schema import Comment

    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{"title": "t", "files": []}\n')
    bad = Comment(
        path="a.py",
        line=10**5000,
        severity="major",
        category="correctness",
        title="t",
        body="b",
        confidence=0.9,
    )
    monkeypatch.setattr(simple_review, "review_pr", lambda pr, settings: [bad])
    monkeypatch.setattr(
        review_cli.Settings, "from_env", staticmethod(lambda **kw: object())
    )
    assert simple_review.main([str(pr_file)]) == 0
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert json.loads(captured.out)[0]["line"] is None


def test_load_pr_rejects_deeply_nested_json_with_value_error(tmp_path):
    """Regression #1519: deeply nested JSON raises RecursionError out of
    json.loads; _load_pr must normalize it to its documented ValueError."""
    pr_file = tmp_path / "deep.jsonl"
    pr_file.write_text('{"title": ' + "[" * 50000 + "1" + "]" * 50000 + "}\n")
    with pytest.raises(ValueError, match="nesting depth"):
        simple_review._load_pr(pr_file)


def test_simple_review_warns_when_verification_skipped_1775(
    tmp_path, monkeypatch, capsys
):
    """Regression #1775: simple_review must surface verify_skipped on
    stderr so unverified findings are not presented as verified."""
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{"title": "t", "files": [], "verify_skipped": true}\n')
    monkeypatch.setattr(
        review_cli.Settings, "from_env", staticmethod(lambda **kw: object())
    )
    monkeypatch.setattr(simple_review, "review_pr", lambda pr, settings: [])
    assert simple_review.main([str(pr_file)]) == 0
    captured = capsys.readouterr()
    assert "verification was requested but skipped" in captured.err
    assert captured.out.strip() == "[]"


def test_simple_review_main_wires_install_dotenv_into_from_env_826(
    tmp_path, monkeypatch, capsys
):
    """Regression #826: the success path must pass dotenv_install_dir=True
    to Settings.from_env so a tree .env cannot redirect the endpoint.
    Mutation-verified: deleting dotenv_install_dir=True from _cli_settings
    makes this fail."""
    seen = {}

    def spy_from_env(**kw):
        seen.update(kw)
        return object()

    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{"title": "t", "files": []}\n')
    monkeypatch.setattr(review_cli.Settings, "from_env", staticmethod(spy_from_env))
    monkeypatch.setattr(simple_review, "review_pr", lambda pr, settings: [])
    assert simple_review.main([str(pr_file)]) == 0
    assert seen.get("dotenv_install_dir") is True
    assert seen.get("default_prompt_version") == PROMPT_VERSION
    assert json.loads(capsys.readouterr().out) == []


def test_simple_review_shares_review_cli_settings_helper_1457():
    """Regression #1457: simple_review duplicated scripts.review._cli_settings.
    It must import the single shared helper so sibling drift (#1302) cannot
    recur."""
    assert simple_review._cli_settings is review_cli._cli_settings


def test_load_pr_reads_utf8_bom_and_c_locale_317(tmp_path):
    """Regression #317: _load_pr used Path.read_text() with no encoding,
    so a UTF-8 BOM broke json.loads and under the C locale valid UTF-8
    raised UnicodeDecodeError. It must read utf-8-sig regardless of
    parent locale."""
    import os

    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_bytes(
        ("\ufeff" + json.dumps({"title": "café"}) + "\n").encode("utf-8")
    )
    assert simple_review._load_pr(pr_file)["title"] == "café"

    probe = tmp_path / "probe317.py"
    probe.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "from scripts.simple_review import _load_pr\n"
        "pr = _load_pr(Path(sys.argv[1]))\n"
        "sys.stdout.buffer.write(pr['title'].encode('utf-8'))\n"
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
        [sys.executable, str(probe), str(pr_file)],
        capture_output=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert proc.stdout.decode("utf-8") == "café"


def test_load_pr_accepts_pretty_printed_json_467(tmp_path):
    """Regression #467: a pretty-printed JSON PR file is valid JSON and
    must load, not fail on its first line."""
    pr_file = tmp_path / "pr.json"
    pr_file.write_text('{\n  "title": "pretty",\n  "files": []\n}\n')

    assert simple_review._load_pr(pr_file) == {"title": "pretty", "files": []}


def test_load_pr_pretty_printed_non_dict_is_clean_error_467(tmp_path):
    pr_file = tmp_path / "pr.json"
    pr_file.write_text("[\n  1,\n  2\n]\n")

    with pytest.raises(ValueError, match="JSON object"):
        simple_review._load_pr(pr_file)


def test_load_pr_jsonl_still_reads_first_record_after_pretty_fix_467(tmp_path):
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{\n"title": "later"}\n{"title": "second"}\n')

    # First line alone is not valid JSON, so the JSONL fallback still
    # rejects it rather than silently skipping to a later record.
    with pytest.raises(json.JSONDecodeError):
        simple_review._load_pr(pr_file)


def test_main_unicode_output_under_ascii_stdout_1487(tmp_path, monkeypatch):
    """Regression #1487: valid Unicode output crashed print under an ascii
    stdout locale; the entry point now reconfigures stdout to utf-8."""
    import io

    from engine.schema import Comment

    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{"title": "t", "files": []}\n')
    comment = Comment(
        path="a.py",
        line=1,
        severity="minor",
        category="correctness",
        title="café",
        body="b",
        confidence=0.5,
    )
    monkeypatch.setattr(simple_review, "review_pr", lambda pr, settings: [comment])
    monkeypatch.setattr(
        review_cli.Settings, "from_env", staticmethod(lambda **kw: object())
    )
    buf = io.BytesIO()
    fake = io.TextIOWrapper(buf, encoding="ascii", errors="strict")
    monkeypatch.setattr(sys, "stdout", fake)
    assert simple_review.main([str(pr_file)]) == 0
    fake.flush()
    # #1367: output is ASCII-escaped JSON, so compare the decoded value.
    assert json.loads(buf.getvalue().decode("utf-8"))[0]["title"] == "café"
