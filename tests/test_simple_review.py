"""TDD for scripts/simple_review argv handling (issue #62)."""
import sys

from scripts import simple_review


def test_main_empty_list_is_usage_error_regardless_of_sys_argv(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["prog", "/nonexistent.jsonl"])
    assert simple_review.main([]) == 2
    assert "Usage:" in capsys.readouterr().err


def test_main_none_falls_back_to_sys_argv(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["prog"])
    assert simple_review.main(None) == 2
    assert "Usage:" in capsys.readouterr().err
    # With a path in sys.argv it is used (and fails to load, exit 1) —
    # proving the None fallback reads process argv.
    monkeypatch.setattr(sys, "argv", ["prog", "/nonexistent.jsonl"])
    assert simple_review.main(None) == 1
