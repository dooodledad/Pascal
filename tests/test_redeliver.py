import io
import json

import scripts.redeliver as redeliver_module
from scripts.redeliver import main, redeliver_failed


class FakeApp:
    def __init__(
        self,
        deliveries,
        *,
        listing_body=None,
        listing_error=None,
        fail_posts=(),
        post_error=None,
    ):
        self.posted = []
        self._deliveries = deliveries
        self._listing_body = listing_body
        self._listing_error = listing_error
        self._fail_posts = set(fail_posts)
        self._post_error = post_error
        self._opener = self

    def _make_jwt(self):
        return "jwt"

    def open(self, request, timeout):
        import urllib.error

        if request.get_method() == "POST":
            delivery_id = request.full_url.split("/")[-2]
            self.posted.append(delivery_id)
            if delivery_id in self._fail_posts:
                raise urllib.error.HTTPError(
                    request.full_url, 500, "Server Error", {}, None
                )
            if self._post_error is not None:
                raise self._post_error
            return io.BytesIO(b"{}")
        if self._listing_error is not None:
            raise self._listing_error
        if self._listing_body is not None:
            return io.BytesIO(self._listing_body)
        return io.BytesIO(json.dumps(self._deliveries).encode())


def test_resends_each_failed_guid_once_and_skips_recovered_ones():
    app = FakeApp(
        [  # newest first, as GitHub lists them
            {"id": 5, "guid": "recovered", "status": "OK"},
            {"id": 4, "guid": "down", "status": "Invalid HTTP Response: 503"},
            {"id": 3, "guid": "recovered", "status": "failed to connect to host"},
            {"id": 2, "guid": "down", "status": "failed to connect to host"},
            {"id": 1, "guid": "fine", "status": "OK"},
        ]
    )

    assert redeliver_failed(app) == 1
    assert app.posted == ["4"]


def test_redeliver_tolerates_malformed_listing():
    """A non-list body / partial rows must degrade to 0 resends,
    never crash the cron entrypoint."""
    assert redeliver_failed(FakeApp({"unexpected": "shape"})) == 0
    app = FakeApp([{"id": 1}, "garbage", {"guid": "x"}])
    assert redeliver_failed(app) == 0


def test_redeliver_listing_http_error_and_deep_json_return_zero_1276():
    """Regression #1276: listing transport/parse failures must degrade
    to 0 resends instead of crashing the cron entrypoint."""
    import urllib.error

    err = urllib.error.HTTPError("https://api.github.com/x", 401, "bad", {}, None)
    assert redeliver_failed(FakeApp(None, listing_error=err)) == 0
    assert redeliver_failed(FakeApp(None, listing_body=b"[" * 5000 + b"]" * 5000)) == 0


def test_redeliver_bounded_read_has_total_deadline_1313(monkeypatch):
    """Regression #1313: the listing read was capped but had no total
    deadline (socket timeout is per-recv only), so a slow-drip body
    could hold the cron forever. _read_bounded must receive timeout_s."""
    seen = {}
    real = redeliver_module._read_bounded

    def spy(response, *, cap=None, timeout_s=None):
        seen["cap"] = cap
        seen["timeout_s"] = timeout_s
        return real(response, cap=cap, timeout_s=timeout_s)

    monkeypatch.setattr(redeliver_module, "_read_bounded", spy)
    app = FakeApp([{"id": 1, "guid": "a", "status": "failed"}])
    assert redeliver_failed(app) == 1
    assert seen["timeout_s"] is not None and seen["timeout_s"] > 0
    assert seen["cap"] == redeliver_module._MAX_LISTING_BYTES


def test_redeliver_deep_or_huge_json_is_clean_listing_error_1313():
    """Regression #1313: deeply nested or huge-int JSON must surface as
    the module's clean ListingError, not a raw parse exception."""
    import pytest

    deep = b"[" * 5000 + b"]" * 5000
    huge_int = b'{"id": ' + b"9" * 5000 + b"}"
    for body in (deep, huge_int):
        with pytest.raises(redeliver_module.ListingError, match="invalid JSON"):
            redeliver_failed(FakeApp(None, listing_body=body), strict_listing=True)


def test_redeliver_failed_post_continues_remaining_1276():
    """Regression #1276: one failed POST must not skip later deliveries;
    only successful resends are counted."""
    app = FakeApp(
        [
            {"id": 2, "guid": "b", "status": "failed"},
            {"id": 1, "guid": "a", "status": "failed"},
        ],
        fail_posts={"2"},
    )
    assert redeliver_failed(app) == 1
    assert app.posted == ["1", "2"]


def test_main_listing_failure_returns_1_with_clean_error_1276(monkeypatch, capsys):
    import urllib.error

    class BadApp(FakeApp):
        def __init__(self):
            super().__init__(
                None,
                listing_error=urllib.error.HTTPError(
                    "https://api.github.com/x", 401, "bad", {}, None
                ),
            )

    monkeypatch.setenv("GITHUB_APP_ID", "12345")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_PATH", "/does/not/matter.pem")
    monkeypatch.setattr(redeliver_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(redeliver_module, "GitHubApp", lambda **kwargs: BadApp())
    assert main() == 1
    err = capsys.readouterr().err
    assert "redeliver failed" in err
    assert "Traceback" not in err


def test_main_missing_env_returns_1_without_traceback(monkeypatch, capsys):
    """Regression #1625: cron startup with no GitHub creds must fail
    with a one-line error and return 1, not a raw traceback."""
    monkeypatch.delenv("GITHUB_APP_ID", raising=False)
    monkeypatch.delenv("GITHUB_APP_PRIVATE_KEY_PATH", raising=False)
    monkeypatch.setattr(redeliver_module, "load_dotenv", lambda: None)
    assert main() == 1
    err = capsys.readouterr().err
    assert "GITHUB_APP_ID" in err


def test_main_bad_app_id_returns_1_without_traceback(monkeypatch, capsys):
    """Regression #1625: non-decimal app id raises ValueError in the
    ctor; main must catch it and return 1."""
    monkeypatch.setenv("GITHUB_APP_ID", "not-digits")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_PATH", "/does/not/matter.pem")
    monkeypatch.setattr(redeliver_module, "load_dotenv", lambda: None)
    assert main() == 1
    assert "positive decimal" in capsys.readouterr().err


def test_main_empty_key_path_returns_1_without_traceback(monkeypatch, capsys):
    """Regression #1625: empty key path made Path('').read_bytes()
    raise IsADirectoryError; main must catch OSError and return 1."""
    monkeypatch.setenv("GITHUB_APP_ID", "12345")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_PATH", "")
    monkeypatch.setattr(redeliver_module, "load_dotenv", lambda: None)
    assert main() == 1
    assert capsys.readouterr().err.strip() != ""


def test_main_success_path_still_resends(monkeypatch, capsys, tmp_path):
    """The guard must not break the normal cron flow."""
    key = tmp_path / "key.pem"
    key.write_bytes(_rsa_pem())
    monkeypatch.setenv("GITHUB_APP_ID", "12345")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_PATH", str(key))
    monkeypatch.setattr(redeliver_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(redeliver_module, "redeliver_failed", lambda app, **kwargs: 3)
    assert main() == 0
    assert "resend 3" in capsys.readouterr().out


def test_main_rejects_args_before_live_redelivery_1554(monkeypatch):
    """Regression #1554: --help/typo'd flags must not run live POSTs.
    Unknown args exit 2 via argparse before GitHubApp construction."""
    import pytest

    monkeypatch.setenv("GITHUB_APP_ID", "1")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_PATH", "/nonexistent.pem")
    with pytest.raises(SystemExit) as exc:
        main(["--dry-run-typo"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_main_returns_1_when_every_resend_post_fails_2461(
    monkeypatch, capsys, tmp_path
):
    """Regression #2461: main returned 0 when listing succeeded even if
    every redelivery POST failed, hiding total cron failure; it now
    reports the failure count and returns 1 while still attempting all."""
    key = tmp_path / "key.pem"
    key.write_bytes(b"fake-key")
    app = FakeApp(
        [
            {"id": 2, "guid": "b", "status": "failed"},
            {"id": 1, "guid": "a", "status": "failed"},
        ],
        fail_posts={"1", "2"},
    )
    monkeypatch.setenv("GITHUB_APP_ID", "12345")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_PATH", str(key))
    monkeypatch.setattr(redeliver_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(redeliver_module, "GitHubApp", lambda **kwargs: app)
    assert main() == 1
    captured = capsys.readouterr()
    assert app.posted == ["1", "2"]
    assert "resend 0" in captured.out
    assert "2 resend request(s) failed" in captured.err


def _rsa_pem() -> bytes:
    """A real key: GitHubApp parses it at construction (#307)."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    return rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def test_redeliver_skips_permanent_4xx_and_old_deliveries_1305():
    """Regression #1305: deliveries rejected with 4xx (401/403/400/409)
    were resent on every cron run, and entries older than GitHub's
    3-day window too. Only transport (0) and 5xx within 3 days resend."""
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    recent = (now - timedelta(hours=1)).isoformat()
    old = (now - timedelta(days=5)).isoformat()
    app = FakeApp(
        [
            {
                "id": 1,
                "guid": "g401",
                "status": "failed",
                "status_code": 401,
                "delivered_at": recent,
            },
            {
                "id": 2,
                "guid": "g403",
                "status": "failed",
                "status_code": 403,
                "delivered_at": recent,
            },
            {
                "id": 3,
                "guid": "g400",
                "status": "failed",
                "status_code": 400,
                "delivered_at": recent,
            },
            {
                "id": 4,
                "guid": "g409",
                "status": "failed",
                "status_code": 409,
                "delivered_at": recent,
            },
            {
                "id": 5,
                "guid": "g500",
                "status": "failed",
                "status_code": 500,
                "delivered_at": recent,
            },
            {
                "id": 6,
                "guid": "g0",
                "status": "failed",
                "status_code": 0,
                "delivered_at": recent,
            },
            {
                "id": 7,
                "guid": "gold",
                "status": "failed",
                "status_code": 503,
                "delivered_at": old,
            },
            {
                "id": 8,
                "guid": "gok",
                "status": "OK",
                "status_code": 200,
                "delivered_at": recent,
            },
        ]
    )
    assert redeliver_failed(app) == 2
    assert app.posted == ["6", "5"]


def test_redeliver_partial_rows_age_applies_but_missing_code_resends_2713():
    """Regression #2713: the age window applies regardless of status_code
    (GitHub cannot redeliver past 3 days); a recent row with missing or
    unparseable status_code keeps the historical resend behavior instead of
    being dropped, matching the corrected docstring."""
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    recent = (now - timedelta(hours=1)).isoformat()
    old = (now - timedelta(days=5)).isoformat()
    app = FakeApp(
        [
            {
                "id": 1,
                "guid": "g-nocode-recent",
                "status": "failed",
                "delivered_at": recent,
            },
            {"id": 2, "guid": "g-nocode-old", "status": "failed", "delivered_at": old},
            {
                "id": 3,
                "guid": "g-strcode-recent",
                "status": "failed",
                "status_code": "junk",
                "delivered_at": recent,
            },
        ]
    )
    assert redeliver_failed(app) == 2
    assert app.posted == ["3", "1"]


def test_main_returns_0_when_all_resends_succeed_2461(monkeypatch, capsys, tmp_path):
    key = tmp_path / "key.pem"
    key.write_bytes(_rsa_pem())
    app = FakeApp([{"id": 1, "guid": "a", "status": "failed"}])
    monkeypatch.setenv("GITHUB_APP_ID", "12345")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_PATH", str(key))
    monkeypatch.setattr(redeliver_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(redeliver_module, "GitHubApp", lambda **kwargs: app)
    assert main() == 0
    assert "resend 1" in capsys.readouterr().out


def test_redeliver_skips_wrong_typed_rows_and_traversal_ids_1433():
    """Regression #1433: an unhashable guid crashed the set build before
    transport, and string/traversal ids were interpolated raw into the
    POST path. Only positive int ids with non-empty str guids may post."""
    app = FakeApp(
        [
            {"id": 1, "guid": ["x"], "status": "OK"},
            {"id": 2, "guid": ["x"], "status": "FAIL"},
            {"id": 3, "guid": {"a": 1}, "status": "FAIL"},
            {"id": "1/../../app/installations", "guid": "trav", "status": "FAIL"},
            {"id": 1.5, "guid": "flt", "status": "FAIL"},
            {"id": True, "guid": "bool", "status": "FAIL"},
            {"id": 0, "guid": "zero", "status": "FAIL"},
            {"id": -4, "guid": "neg", "status": "FAIL"},
            {"id": 7, "guid": "ok", "status": "FAIL"},
        ]
    )
    assert redeliver_failed(app) == 1
    assert app.posted == ["7"]
    # An OK row with a malformed id still marks its guid done (#1433
    # Pascal review): a later FAIL row for that guid is not redelivered.
    dup_app = FakeApp(
        [
            {"id": "abc", "guid": "g-done", "status": "OK"},
            {"id": 9, "guid": "g-done", "status": "FAIL"},
            {"id": 10, "guid": "g-fail", "status": "FAIL"},
        ]
    )
    assert redeliver_failed(dup_app) == 1
    assert dup_app.posted == ["10"]


def test_redeliver_follows_link_pagination_to_older_failed_deliveries_1530():
    """Regression #1530: only the newest 100 deliveries were fetched, so
    older failed deliveries in the same cron interval never resent.
    Follow the Link rel="next" cursor across pages (bounded)."""

    class PagedResponse(io.BytesIO):
        def __init__(self, body, headers=None):
            super().__init__(body)
            self.headers = headers or {}

    class PagedApp(FakeApp):
        def __init__(self, pages, total):
            super().__init__([])
            self._pages = pages
            self._total = total
            self._gets = 0

        def _make_jwt(self):
            return "jwt"

        def open(self, request, timeout):
            if request.get_method() == "POST":
                delivery_id = request.full_url.split("/")[-2]
                self.posted.append(delivery_id)
                return PagedResponse(b"{}")
            page = self._gets
            self._gets += 1
            start = self._total - page * 100 - 99
            end = self._total - page * 100
            items = [
                {"id": i, "guid": f"g{i}", "status": "failed"}
                for i in range(max(start, 1), end + 1)
            ][::-1]
            headers = {}
            if page + 1 < self._pages:
                headers["Link"] = (
                    f"<https://api.github.com/app/hook/deliveries"
                    f'?per_page=100&page={page + 2}>; rel="next", '
                    f"<https://api.github.com/app/hook/deliveries"
                    f'?per_page=100&page={self._pages}>; rel="last"'
                )
            return PagedResponse(json.dumps(items).encode(), headers)

    app = PagedApp(pages=2, total=150)
    assert redeliver_failed(app) == 150
    assert len(app.posted) == 150
    assert "1" in app.posted and "150" in app.posted


def test_redeliver_ignores_off_origin_link_cursor_1530():
    """Regression #1530 (Pascal review): a hostile/compromised Link
    header must not make the JWT-bearing listing follow a URL on another
    host (or cleartext http); the cursor is ignored and only the same-API
    page is requested."""

    class Resp(io.BytesIO):
        def __init__(self, body, headers=None):
            super().__init__(body)
            self.headers = headers or {}

    class HostileApp(FakeApp):
        def __init__(self):
            super().__init__([])
            self.urls = []

        def _make_jwt(self):
            return "jwt"

        def open(self, request, timeout):
            self.urls.append(request.full_url)
            if request.get_method() == "POST":
                self.posted.append(request.full_url.split("/")[-2])
                return Resp(b"{}")
            return Resp(
                json.dumps([{"id": 1, "guid": "g1", "status": "failed"}]).encode(),
                {"Link": '<https://evil.example/steal?page=2>; rel="next"'},
            )

    app = HostileApp()
    assert redeliver_failed(app) == 1
    assert app.urls
    assert all(url.startswith("https://api.github.com/") for url in app.urls), app.urls
    assert not any("evil.example" in url for url in app.urls)


def test_redeliver_keeps_fetched_deliveries_when_later_page_fails_1530():
    """Regression #1530 (Pascal review): a transient failure on page 2+
    must not discard page 1's failed deliveries — they are still resent
    in this run."""

    class Resp(io.BytesIO):
        def __init__(self, body, headers=None):
            super().__init__(body)
            self.headers = headers or {}

    class SecondPageFailsApp(FakeApp):
        def __init__(self):
            super().__init__([])
            self.gets = 0

        def _make_jwt(self):
            return "jwt"

        def open(self, request, timeout):
            if request.get_method() == "POST":
                self.posted.append(request.full_url.split("/")[-2])
                return Resp(b"{}")
            self.gets += 1
            if self.gets == 1:
                return Resp(
                    json.dumps([{"id": 5, "guid": "g5", "status": "failed"}]).encode(),
                    {
                        "Link": (
                            "<https://api.github.com/app/hook/deliveries"
                            '?per_page=100&page=2>; rel="next"'
                        )
                    },
                )
            raise OSError("transient network failure on page 2")

    app = SecondPageFailsApp()
    assert redeliver_failed(app) == 1
    assert app.posted == ["5"]
