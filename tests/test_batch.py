"""TDD for engine.batch: the Batch API protocol and the idempotency ledger.

The HTTP layer is faked; the ledger and the response cache are real
(tmp cwd — both live under data/). The hard invariant under test:
never two submissions for one review request, whatever crashes.
"""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from engine import batch, cache
from engine.config import Route

OR = "https://openrouter.ai/api/v1"


class _FakeHTTP:
    """Records calls and serves a scripted (status, body) sequence."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, method, base_url, api_key, path, body=None):
        self.calls.append((method, path, body))
        if not self.script:
            raise AssertionError("unexpected extra HTTP call")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _install(monkeypatch, script):
    fake = _FakeHTTP(script)
    monkeypatch.setattr(batch, "_http", fake)
    monkeypatch.setattr(batch, "POLL_INTERVAL_S", 0.0)
    return fake


def _submitted(batch_id="b-1"):
    return 202, {"data": {"id": batch_id, "status": "validating"}}


def _open(status="in_progress"):
    return 200, {"data": {"status": status}}


def _completed(custom_id, content="batch-answer"):
    return 200, {"data": {"status": "completed", "results": [{
        "custom_id": custom_id, "error": None,
        "response": {"status_code": 200, "body": {"choices": [
            {"message": {"content": content}}]}}}]}}


def _claim_file(tmp_path, key, batch_id):
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{key}.json"
    p.write_text(json.dumps(
        {"custom_id": key, "batch_id": batch_id, "created_at": 0}))
    return p


KEY = "k" * 40
BODY = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0}


class _BoundedResp:
    """HTTPResponse-like fake honoring read(n) (#146)."""

    def __init__(self, body, status=200):
        self._body = body
        self._offset = 0
        self.status = status

    def read(self, size=-1):
        if size is None or size < 0:
            out = self._body[self._offset:]
            self._offset = len(self._body)
            return out
        out = self._body[self._offset:self._offset + size]
        self._offset += len(out)
        return out

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def test_http_refuses_oversized_success_body(monkeypatch):
    """#146: a body over the batch cap must raise; that cap is sized
    for inline results (which scale with batch contents), NOT the
    4 MiB provider default — the reviewer round-1 point."""
    oversized = b"x" * (batch._MAX_BODY_BYTES + 1)
    monkeypatch.setattr(
        batch.providers, "open_no_redirect",
        lambda req, timeout=None: _BoundedResp(oversized),
    )
    with pytest.raises(ValueError, match="exceeds"):
        batch._http("GET", OR, "k", "/batches/b-1")


def test_http_accepts_batch_body_above_provider_cap(monkeypatch):
    """Round 1: 5 MiB of valid JSON parses — polling a legitimate
    multi-result body must not be refused by the 4 MiB catalog cap."""
    import json as _json
    payload = _json.dumps(
        {"data": {"pad": "x" * (5 * 1024 * 1024)}}
    ).encode()
    assert len(payload) > 4 * 1024 * 1024
    assert len(payload) <= batch._MAX_BODY_BYTES
    monkeypatch.setattr(
        batch.providers, "open_no_redirect",
        lambda req, timeout=None: _BoundedResp(payload),
    )
    status, body = batch._http("GET", OR, "k", "/batches/b-1")
    assert status == 200
    assert body["data"]["pad"].startswith("x")


def test_http_caps_error_body_to_none(monkeypatch):
    """#146: an oversized error body degrades to (code, None)."""
    import email.message
    import urllib.error

    oversized = b"x" * (batch._ERROR_BODY_CAP + 1)

    def raise_with_body(req, timeout=None):
        raise urllib.error.HTTPError(
            url=req.full_url, code=400, msg="bad request",
            hdrs=email.message.Message(),
            fp=_BoundedResp(oversized, status=400),
        )

    monkeypatch.setattr(batch.providers, "open_no_redirect", raise_with_body)
    status, body = batch._http("GET", OR, "k", "/batches/b-1")
    assert status == 400
    assert body is None


def test_http_does_not_forward_credentials_across_redirects():
    source_authorization = []
    destination_authorization = []

    class DestinationHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            destination_authorization.append(self.headers.get("Authorization"))
            body = b"{}"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    destination = ThreadingHTTPServer(("127.0.0.1", 0), DestinationHandler)
    destination_thread = threading.Thread(target=destination.serve_forever, daemon=True)
    destination_thread.start()

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            source_authorization.append(self.headers.get("Authorization"))
            self.send_response(302)
            self.send_header(
                "Location",
                f"http://127.0.0.1:{destination.server_port}/capture",
            )
            self.end_headers()

        def log_message(self, format, *args):
            pass

    source = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    source_thread = threading.Thread(target=source.serve_forever, daemon=True)
    source_thread.start()
    try:
        status, _ = batch._http(
            "GET", f"http://127.0.0.1:{source.server_port}", "batch-key-test", "/start"
        )

        assert source_authorization == ["Bearer batch-key-test"]
        assert status == 302
        assert destination_authorization == []
    finally:
        source.shutdown()
        destination.shutdown()
        source.server_close()
        destination.server_close()
        source_thread.join(timeout=2)
        destination_thread.join(timeout=2)


def test_fresh_submit_polls_and_files_answer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [
        _submitted("b-1"),
        _open("in_progress"),
        (200, {"error": "not readable yet"}),      # observed live: transient
        _completed(KEY, "answer-1"),
    ])
    out = batch.call(OR, "k", "m/x:batch", KEY, BODY,
                     provider_only=["Anthropic"], wait_s=30)
    assert out == "answer-1"

    posts = [c for c in fake.calls if c[0] == "POST"]
    assert len(posts) == 1
    path, body = posts[0][1], posts[0][2]
    assert path == "/batches"
    # batch-level model is the BASE slug; the suffix selects the variant
    assert body["model"] == "m/x"
    assert body["endpoint"] == "/v1/chat/completions"
    assert body["provider"] == {"only": ["Anthropic"],
                                 "allow_fallbacks": False}
    assert body["requests"][0]["custom_id"] == KEY
    assert body["requests"][0]["body"] == BODY
    # `requests` must serialize last (the API stream-parses and 400s if first)
    assert list(body)[-1] == "requests"

    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()
    assert cache.read(KEY) == "answer-1"          # filed under the cache key


def test_late_batch_call_uses_cached_answer_without_resubmitting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_submitted("b-1"), _completed(KEY, "answer-1")])
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer-1"
    assert cache.read(KEY) == "answer-1"
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()

    late_call = _install(monkeypatch, [])

    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer-1"
    assert late_call.calls == []
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_completed_answer_is_durable_before_claim_clears(
        tmp_path, monkeypatch):
    """F1 regression: the answer must be in the cache BEFORE the
    claim is cleared. Clearing first loses both (no answer filed,
    no claim), and the next call submits a SECOND batch for the
    same review request — proven live by an ENOSPC probe. Here a
    write failure stands in for the crash."""
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [
        _submitted("b-1"),
        _completed(KEY, "answer-1"),
    ])
    real_write = cache.write

    def boom(key, content):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cache, "write", boom)
    with pytest.raises(OSError):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    # The write failed AFTER the answer was durable in the batch:
    # the claim survives (batch id recorded), so no resubmit can
    # ever happen for this request — that is the invariant.
    assert (tmp_path / "data" / "batch" / f"{KEY}.json").exists()
    assert json.loads(
        (tmp_path / "data" / "batch" / f"{KEY}.json").read_text()
    )["batch_id"] == "b-1"
    assert cache.read(KEY) is None

    # Second call: the write is healed, the claim still stands.
    monkeypatch.setattr(cache, "write", real_write)
    fake2 = _install(monkeypatch, [_completed(KEY, "answer-1")])
    out = batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert out == "answer-1"
    # The claim was still open, so this call ADOPTED it — zero
    # fresh submits. One POST total across both calls.
    posts = [c for c in fake.calls + fake2.calls if c[0] == "POST"]
    assert len(posts) == 1
    assert cache.read(KEY) == "answer-1"
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_cache_commit_failure_keeps_batch_claim_recoverable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_submitted("b-cache"), _completed(KEY, "answer-1")])
    real_replace = os.replace
    cache_path = tmp_path / "data" / "cache" / f"{KEY}.json"

    def fail_cache_commit(src, dst):
        if Path(dst).resolve() == cache_path:
            raise OSError("simulated cache commit failure")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_cache_commit)
    with pytest.raises(OSError, match="cache commit failure"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)

    claim_path = tmp_path / "data" / "batch" / f"{KEY}.json"
    assert json.loads(claim_path.read_text())["batch_id"] == "b-cache"
    assert cache.read(KEY) is None

    monkeypatch.setattr(os, "replace", real_replace)
    recovery = _install(monkeypatch, [_completed(KEY, "answer-1")])
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer-1"
    assert [call[0] for call in recovery.calls] == ["GET"]
    assert cache.read(KEY) == "answer-1"
    assert not claim_path.exists()


def test_corrupt_cache_entry_is_treated_as_a_miss(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cache.cache_dir().mkdir(parents=True, exist_ok=True)
    (cache.cache_dir() / f"{KEY}.json").write_text('{"content":')

    assert cache.read(KEY) is None


def test_existing_claim_is_adopted_never_resubmitted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _claim_file(tmp_path, KEY, "b-9")
    fake = _install(monkeypatch, [_completed(KEY, "adopted")])
    out = batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert out == "adopted"
    assert all(c[0] == "GET" for c in fake.calls)   # zero POSTs — adopted


def test_unresolved_claim_never_resubmits(tmp_path, monkeypatch):
    """The hard invariant: a claim whose POST's fate is unknown (crash
    window; the list endpoint cannot find it) blocks batch for that key
    rather than risking a repeated submission."""
    monkeypatch.chdir(tmp_path)
    p = _claim_file(tmp_path, KEY, None)
    fake = _install(monkeypatch, [])
    with pytest.raises(batch.BatchError, match="refusing to resubmit"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert fake.calls == []
    assert p.read_text()                            # claim untouched


def test_definitive_rejection_clears_claim_for_one_retry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [
        (400, {"error": {"message": "no :batch endpoint"}}),
        _submitted("b-2"), _completed(KEY, "second-try"),
    ])
    with pytest.raises(batch.BatchError, match="rejected"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "second-try"
    assert len([c for c in fake.calls if c[0] == "POST"]) == 2


def test_ambiguous_submit_failure_keeps_claim_forever(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [RuntimeError("gateway blip")])
    with pytest.raises(batch.BatchError, match="ambiguously"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    claim = json.loads((tmp_path / "data" / "batch" / f"{KEY}.json").read_text())
    assert claim["batch_id"] is None                # unresolved — kept
    with pytest.raises(batch.BatchError, match="refusing to resubmit"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert len([c for c in fake.calls if c[0] == "POST"]) == 1  # never a second


def test_deadline_expiry_keeps_claim(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_submitted("b-3"), _open()])
    with pytest.raises(batch.BatchPendingError, match="claim kept"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=0)
    claim = json.loads((tmp_path / "data" / "batch" / f"{KEY}.json").read_text())
    assert claim["batch_id"] == "b-3"               # kept for a later reconcile


def test_failed_batch_clears_claim(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [
        _submitted("b-4"),
        (200, {"data": {"status": "failed", "error": {"message": "nope"}}}),
    ])
    with pytest.raises(batch.BatchError, match="failed"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_per_request_error_clears_claim(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [
        _submitted("b-5"),
        (200, {"data": {"status": "completed", "results": [{
            "custom_id": KEY, "error": {"message": "provider blew up"},
            "response": {"status_code": 500, "body": {}}}]}}),
    ])
    with pytest.raises(batch.BatchRequestError):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_completed_batch_missing_result_keeps_claim(tmp_path, monkeypatch):
    """A completed batch with no result for us is a state that must not
    trigger a resubmit — the batch billed."""
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [
        _submitted("b-6"),
        (200, {"data": {"status": "completed", "results": [
            {"custom_id": "someone-else", "error": None,
             "response": {"status_code": 200, "body": {"choices": []}}}]}}),
    ])
    with pytest.raises(batch.BatchError, match="no result"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_purged_results_keep_claim(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_submitted("b-7"), (410, {"error": {"message": "gone"}})])
    with pytest.raises(batch.BatchError, match="410"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_reconcile_files_clears_and_leaves_open(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    key_a, key_b, key_c, key_d = "a" * 40, "b" * 40, "c" * 40, "d" * 40
    _claim_file(tmp_path, key_a, "b-a")       # completed → filed + cleared
    _claim_file(tmp_path, key_b, "b-b")       # still open → left alone
    _claim_file(tmp_path, key_c, "b-c")       # failed → cleared
    _claim_file(tmp_path, key_d, None)        # unresolved → untouched
    fake = _install(monkeypatch, [
        _completed(key_a, "answer-a"),
        _open(),
        (200, {"data": {"status": "expired"}}),
    ])
    filed = batch.reconcile(OR, "k")
    assert filed == [key_a]
    assert cache.read(key_a) == "answer-a"
    assert not (tmp_path / "data" / "batch" / f"{key_a}.json").exists()
    assert (tmp_path / "data" / "batch" / f"{key_b}.json").exists()
    assert not (tmp_path / "data" / "batch" / f"{key_c}.json").exists()
    p = tmp_path / "data" / "batch" / f"{key_d}.json"
    assert p.exists() and json.loads(p.read_text())["batch_id"] is None
    assert len(fake.calls) == 3                  # unresolved claim: no GET


def test_reconcile_drops_claim_whose_answer_is_already_cached(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _claim_file(tmp_path, KEY, "b-done")
    cache.write(KEY, "already-here")
    fake = _install(monkeypatch, [])              # zero HTTP calls
    assert batch.reconcile(OR, "k") == []
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()
    assert fake.calls == []


def test_reconcile_recovers_completed_batch_with_corrupt_cache_entry(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    _claim_file(tmp_path, KEY, "b-recover")
    cache.cache_dir().mkdir(parents=True, exist_ok=True)
    (cache.cache_dir() / f"{KEY}.json").write_text('{"content":')
    _install(monkeypatch, [_completed(KEY, "recovered-answer")])

    assert batch.reconcile(OR, "k") == [KEY]
    assert cache.read(KEY) == "recovered-answer"
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_main_reconciles_with_the_first_keyed_openrouter_route(
        tmp_path, monkeypatch):
    """`python -m engine.batch` reconciles once with the OpenRouter creds
    resolved from Settings, and reports nothing without such a route."""
    monkeypatch.chdir(tmp_path)
    n = {"reconcile": 0}

    class _S:
        routes = (Route(provider="openrouter", base_url=OR,
                        models=("m/x",), api_key="k"),)

        @staticmethod
        def from_env():
            return _S()
    monkeypatch.setattr(batch, "Settings", _S)     # type: ignore[misc]

    def fake_reconcile(base_url, api_key):
        n["reconcile"] += 1
        assert (base_url, api_key) == (OR, "k")
        return ["a" * 40]
    monkeypatch.setattr(batch, "reconcile", fake_reconcile)
    assert batch.main() == 0 and n["reconcile"] == 1

    class _NoOR:
        routes = ()

        @staticmethod
        def from_env():
            return _NoOR()
    monkeypatch.setattr(batch, "Settings", _NoOR)  # type: ignore[misc]
    assert batch.main() == 0 and n["reconcile"] == 1   # unchanged — nothing to do


def test_main_settings_failure_is_clean_error(monkeypatch, capsys):
    """Regression #93: batch CLI reports settings errors without a traceback."""

    class _Boom:
        @staticmethod
        def from_env():
            raise ValueError("REVIEW_TIMEOUT_S must be a number, got 'banana'")

    monkeypatch.setattr(batch, "Settings", _Boom)  # type: ignore[misc]
    assert batch.main() == 1
    err = capsys.readouterr().err
    assert "Error loading settings" in err
    assert "REVIEW_TIMEOUT_S must be a number" in err


def test_record_failure_after_submit_preserves_batch_id(tmp_path, monkeypatch, caplog):
    """Regression #657: _record failing after a successful 202 must
    not escape as a raw OSError with the batch id lost. The id is
    logged at error level and carried in the BatchError message;
    the claim file is kept (batch_id null), so the operator can
    recover the handle and must NOT delete+resubmit."""
    import logging
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_submitted("batch_123")])

    def boom(key, batch_id):
        raise OSError("disk full")

    monkeypatch.setattr(batch, "_record", boom)
    with caplog.at_level(logging.ERROR):
        with pytest.raises(batch.BatchError) as excinfo:
            batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert "batch_123" in str(excinfo.value)
    assert "batch_123" in caplog.text
    claim = tmp_path / "data" / "batch" / f"{KEY}.json"
    assert claim.exists()
    assert json.loads(claim.read_text())["batch_id"] is None


def test_clear_failure_after_filing_keeps_answer(tmp_path, monkeypatch, caplog):
    """Regression #657: _clear failing after cache.write on the
    completed path must not turn a filed answer into a raw
    exception (route fallthrough + second synchronous spend). The
    answer is returned; the stuck claim is recoverable by
    reconcile, which drops claims whose answer is already cached."""
    import logging
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_submitted("b-1"), _completed(KEY, "answer-1")])

    real_unlink = Path.unlink

    def failing_unlink(self, *args, **kwargs):
        if self.name == f"{KEY}.json":
            raise OSError("disk full")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", failing_unlink)
    with caplog.at_level(logging.WARNING):
        out = batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert out == "answer-1"
    assert cache.read(KEY) == "answer-1"
    assert KEY in caplog.text
