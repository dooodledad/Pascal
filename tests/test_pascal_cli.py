"""The installed `pascal` command."""

import os

import pytest

from scripts import pascal


@pytest.fixture(autouse=True)
def _no_install_dotenv(monkeypatch, tmp_path):
    monkeypatch.delenv("REVIEW_CACHE_DIR", raising=False)
    monkeypatch.setattr(pascal, "_install_dotenv_path", lambda: tmp_path / ".env")
    return tmp_path / ".env"


def test_review_forwards_arguments_and_exit_code(monkeypatch):
    seen = []
    monkeypatch.setattr(pascal.review, "main", lambda argv: seen.append(argv) or 7)
    assert pascal.main(["review", "URL", "--prompt-only"]) == 7
    assert seen == [["URL", "--prompt-only"]]


@pytest.mark.parametrize("argv,code", [([], 2), (["--help"], 0), (["-h"], 0)])
def test_usage_leads_with_the_pr_url_example(argv, code, capsys):
    assert pascal.main(argv) == code
    captured = capsys.readouterr()
    assert "pascal review https://github.com/" in captured.out + captured.err


def test_unknown_command_is_an_error(capsys):
    assert pascal.main(["revew"]) == 2
    assert "revew" in capsys.readouterr().err


def _cache_dir_seen(monkeypatch):
    seen = []
    monkeypatch.setattr(
        pascal.review,
        "main",
        lambda argv: seen.append(os.environ.get("REVIEW_CACHE_DIR")) or 0,
    )
    pascal.main(["review"])
    return seen[0]


def test_cache_defaults_to_the_home_directory(monkeypatch):
    assert _cache_dir_seen(monkeypatch) == "~/.cache/pascal"


def test_environment_cache_dir_wins(monkeypatch):
    monkeypatch.setenv("REVIEW_CACHE_DIR", "/env/cache")
    assert _cache_dir_seen(monkeypatch) == "/env/cache"


def test_install_dotenv_cache_dir_wins(monkeypatch, _no_install_dotenv):
    _no_install_dotenv.write_text("REVIEW_CACHE_DIR=/dotenv/cache\n")
    assert _cache_dir_seen(monkeypatch) == "/dotenv/cache"
