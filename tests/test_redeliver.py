import io
import json

import scripts.redeliver as redeliver_module
from scripts.redeliver import main, redeliver_failed


class FakeApp:
    def __init__(self, deliveries):
        self.posted = []
        self._deliveries = deliveries
        self._opener = self

    def _make_jwt(self):
        return "jwt"

    def open(self, request, timeout):
        if request.get_method() == "POST":
            self.posted.append(request.full_url.split("/")[-2])
            return io.BytesIO(b"{}")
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
    key.write_bytes(b"fake-key")
    monkeypatch.setenv("GITHUB_APP_ID", "12345")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_PATH", str(key))
    monkeypatch.setattr(redeliver_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(redeliver_module, "redeliver_failed", lambda app: 3)
    assert main() == 0
    assert "resend 3" in capsys.readouterr().out
