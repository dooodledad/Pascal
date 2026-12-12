"""TDD for scripts/simple_review argv handling (issue #62)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import simple_review


def test_main_empty_list_is_usage_error_regardless_of_sys_argv(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["prog", "/nonexistent.jsonl"])
    assert simple_review.main([]) == 2
    assert "Usage:" in capsys.readouterr().err


def test_main_settings_failure_is_clean_error(tmp_path, monkeypatch, capsys):
    """Regression #93: settings load failure exits 1, no traceback."""
    pr_file = tmp_path / "pr.jsonl"
    pr_file.write_text('{"title": "t", "files": []}\n')

    def boom():
        raise ValueError("REVIEW_TIMEOUT_S must be a number, got 'banana'")

    monkeypatch.setattr(simple_review.Settings, "from_env", staticmethod(boom))
    assert simple_review.main([str(pr_file)]) == 1
    err = capsys.readouterr().err
    assert "Error loading settings" in err
    assert "REVIEW_TIMEOUT_S must be a number" in err


def test_main_none_falls_back_to_sys_argv(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["prog"])
    assert simple_review.main(None) == 2
    assert "Usage:" in capsys.readouterr().err
    # With a path in sys.argv it is used (and fails to load, exit 1) —
    # proving the None fallback reads process argv.
    monkeypatch.setattr(sys, "argv", ["prog", "/nonexistent.jsonl"])
    assert simple_review.main(None) == 1


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_load_pr_preserves_unicode_separators_in_jsonl(tmp_path, separator, newline):
    pr_file = tmp_path / "pr.jsonl"
    record = {"title": f"Fix{separator}thing", "body": f"First{separator}second", "files": []}
    contents = newline.join(["", "  ", json.dumps(record, ensure_ascii=False), '{"title": "later"}', ""])
    pr_file.write_bytes(contents.encode("utf-8"))

    # Isolate the line-boundary regression from the system encoding issue (#317).
    result = subprocess.run(
        [
            sys.executable, "-X", "utf8", "-c",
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


@pytest.mark.parametrize("payload", ["[1, 2]", "42", '"a string"'], ids=["list", "number", "string"])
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
