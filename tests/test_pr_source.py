"""Public PR fetch for `pascal review <PR URL>`."""

import email.message
import io
import json
import urllib.error

import pytest

from scripts import pr_source


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/pallets/flask/pull/6133",
        "https://github.com/pallets/flask/pull/6133/",
        "https://github.com/pallets/flask/pull/6133/files",
        "https://github.com/pallets/flask/pull/6133?w=1#discussion_r1",
    ],
)
def test_parse_pr_url_accepts_pr_pages(url):
    assert pr_source.parse_pr_url(url) == ("pallets", "flask", 6133)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "main",
        "http://github.com/o/r/pull/1",
        "https://github.com.evil.test/o/r/pull/1",
        "https://github.com@evil.test/o/r/pull/1",
        "https://user:pw@github.com/o/r/pull/1",
        "https://github.com/o/../pull/1",
        "https://github.com/o/./pull/1",
        "https://github.com/o/r%2F..%2Fx/pull/1",
        "https://github.com/o/r/pull/abc",
        "https://github.com/o/r/pull/0",
        "https://github.com/o/r/pull/1x",
        "https://github.com/o/r/pull/\u0661",
        "https://github.com/o/r/issues/1",
        "https://github.com/o/r/pull/1\n",
        "https://gitlab.com/o/r/-/merge_requests/1",
    ],
)
def test_parse_pr_url_rejects_everything_else(url):
    with pytest.raises(ValueError, match="https://github.com/OWNER/REPO/pull/NUMBER"):
        pr_source.parse_pr_url(url)


class _Response(io.BytesIO):
    headers = email.message.Message()


def _opener(calls, meta=None, diff=b"diff --git a/x b/x\n"):
    meta = {"title": "T", "body": "B"} if meta is None else meta

    def open_(request, *, timeout):
        calls.append(request)
        accept = request.get_header("Accept")
        return _Response(diff if "diff" in accept else json.dumps(meta).encode())

    return open_


def test_fetch_reads_metadata_and_diff_without_credentials(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    monkeypatch.setenv("GH_TOKEN", "secret")
    calls = []
    monkeypatch.setattr(pr_source, "open_no_redirect", _opener(calls))
    pr = pr_source.fetch_public_pr("o", "r", 7)
    assert pr == {"title": "T", "body": "B", "diff": "diff --git a/x b/x\n"}
    assert [c.full_url for c in calls] == [
        "https://api.github.com/repos/o/r/pulls/7"
    ] * 2
    assert all(c.get_method() == "GET" for c in calls)
    assert all(not c.has_header("Authorization") for c in calls)
    assert "secret" not in repr([c.header_items() for c in calls])


def test_fetch_tolerates_null_body(monkeypatch):
    monkeypatch.setattr(
        pr_source, "open_no_redirect", _opener([], {"title": "T", "body": None})
    )
    assert pr_source.fetch_public_pr("o", "r", 7)["body"] == ""


@pytest.mark.parametrize(
    "code,expected",
    [
        (301, "moved"),
        (403, "rate limit"),
        (404, "private"),
        (406, "too large"),
        (429, "rate limit"),
        (500, "HTTP 500"),
    ],
)
def test_http_errors_are_plain(monkeypatch, code, expected):
    def fail(request, *, timeout):
        raise urllib.error.HTTPError(request.full_url, code, "x", None, None)

    monkeypatch.setattr(pr_source, "open_no_redirect", fail)
    with pytest.raises(RuntimeError, match=expected):
        pr_source.fetch_public_pr("o", "r", 7)


@pytest.mark.parametrize("exc", [TimeoutError("slow"), urllib.error.URLError("dns")])
def test_network_errors_are_plain(monkeypatch, exc):
    def fail(request, *, timeout):
        raise exc

    monkeypatch.setattr(pr_source, "open_no_redirect", fail)
    with pytest.raises(RuntimeError, match="could not reach GitHub"):
        pr_source.fetch_public_pr("o", "r", 7)


def test_oversized_diff_is_refused(monkeypatch):
    monkeypatch.setattr(pr_source, "MAX_DIFF_BYTES", 10)
    monkeypatch.setattr(pr_source, "open_no_redirect", _opener([], diff=b"x" * 11))
    with pytest.raises(RuntimeError, match="too large"):
        pr_source.fetch_public_pr("o", "r", 7)


@pytest.mark.parametrize("meta", [[], {"title": 3}])
def test_malformed_metadata_is_refused(monkeypatch, meta):
    monkeypatch.setattr(pr_source, "open_no_redirect", _opener([], meta))
    with pytest.raises(RuntimeError, match="unexpected response"):
        pr_source.fetch_public_pr("o", "r", 7)
