"""TDD for scripts/simple_review argv handling (issue #62)."""
import sys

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
