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
    return 200, {
        "data": {
            "status": "completed",
            "results": [
                {
                    "custom_id": custom_id,
                    "error": None,
                    "response": {
                        "status_code": 200,
                        "body": {"choices": [{"message": {"content": content}}]},
                    },
                }
            ],
        }
    }


def _claim_file(tmp_path, key, batch_id, directory=None):
    d = directory or (tmp_path / "data" / "batch")
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{key}.json"
    p.write_text(json.dumps({"custom_id": key, "batch_id": batch_id, "created_at": 0}))
    return p


KEY = "e" * 40
BODY = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0}


class _BoundedResp:
    """HTTPResponse-like fake honoring read(n) (#146)."""

    def __init__(self, body, status=200):
        self._body = body
        self._offset = 0
        self.status = status

    def read(self, size=-1):
        if size is None or size < 0:
            out = self._body[self._offset :]
            self._offset = len(self._body)
            return out
        out = self._body[self._offset : self._offset + size]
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
        batch.providers,
        "open_no_redirect",
        lambda req, timeout=None: _BoundedResp(oversized),
    )
    with pytest.raises(ValueError, match="exceeds"):
        batch._http("GET", OR, "k", "/batches/b-1")


def test_http_accepts_batch_body_above_provider_cap(monkeypatch):
    """Round 1: 5 MiB of valid JSON parses — polling a legitimate
    multi-result body must not be refused by the 4 MiB catalog cap."""
    import json as _json

    payload = _json.dumps({"data": {"pad": "x" * (5 * 1024 * 1024)}}).encode()
    assert len(payload) > 4 * 1024 * 1024
    assert len(payload) <= batch._MAX_BODY_BYTES
    monkeypatch.setattr(
        batch.providers,
        "open_no_redirect",
        lambda req, timeout=None: _BoundedResp(payload),
    )
    status, body = batch._http("GET", OR, "k", "/batches/b-1")
    assert status == 200
    assert body["data"]["pad"].startswith("x")


def test_http_decodes_gzipped_response_1495(monkeypatch):
    """Regression #1495: engine.batch._http parsed the raw gzip bytes,
    raising UnicodeDecodeError instead of returning the JSON body."""
    import gzip

    from engine import providers

    payload = json.dumps({"id": "batch-1"}).encode()
    gz = gzip.compress(payload)

    class Resp:
        status = 200
        headers = {"Content-Encoding": "gzip"}

        def __init__(self):
            self._offset = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            out = gz[self._offset : self._offset + n]
            self._offset += len(out)
            return out

    monkeypatch.setattr(providers, "open_no_redirect", lambda *a, **kw: Resp())
    assert batch._http("GET", "https://openrouter.ai/api/v1", "k", "/batches/b") == (
        200,
        {"id": "batch-1"},
    )


def test_http_caps_error_body_to_none(monkeypatch):
    """#146: an oversized error body degrades to (code, None)."""
    import email.message
    import urllib.error

    oversized = b"x" * (batch._ERROR_BODY_CAP + 1)

    def raise_with_body(req, timeout=None):
        raise urllib.error.HTTPError(
            url=req.full_url,
            code=400,
            msg="bad request",
            hdrs=email.message.Message(),
            fp=_BoundedResp(oversized, status=400),
        )

    monkeypatch.setattr(batch.providers, "open_no_redirect", raise_with_body)
    status, body = batch._http("GET", OR, "k", "/batches/b-1")
    assert status == 400
    assert body is None


def test_http_error_response_is_closed(monkeypatch):
    """Regression #789: HTTPError is raised by open(), so its response
    body is never entered as a with-block. The error path must close
    it on both the parseable-body and unreadable/oversized-body paths."""
    import email.message
    import io
    import urllib.error

    raised = []
    for raw, expected in (
        (b'{"message":"nope"}', {"message": "nope"}),
        (b"not-json", None),
        (b"x" * (batch._ERROR_BODY_CAP + 1), None),
    ):
        fp = io.BytesIO(raw)

        def raise_with_body(req, timeout=None, _fp=fp):
            err = urllib.error.HTTPError(
                url=req.full_url,
                code=400,
                msg="bad request",
                hdrs=email.message.Message(),
                fp=_fp,
            )
            raised.append(err)
            raise err

        monkeypatch.setattr(batch.providers, "open_no_redirect", raise_with_body)
        status, body = batch._http("GET", OR, "k", "/batches/b-1")
        assert (status, body) == (400, expected)
        assert fp.closed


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
    destination_thread = threading.Thread(
        target=destination.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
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
    source_thread = threading.Thread(
        target=source.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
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
    fake = _install(
        monkeypatch,
        [
            _submitted("b-1"),
            _open("in_progress"),
            (200, {"error": "not readable yet"}),  # observed live: transient
            _completed(KEY, "answer-1"),
        ],
    )
    out = batch.call(
        OR, "k", "m/x:batch", KEY, BODY, provider_only=["Anthropic"], wait_s=30
    )
    assert out == "answer-1"

    posts = [c for c in fake.calls if c[0] == "POST"]
    assert len(posts) == 1
    path, body = posts[0][1], posts[0][2]
    assert path == "/batches"
    # batch-level model is the BASE slug; the suffix selects the variant
    assert body["model"] == "m/x"
    assert body["endpoint"] == "/v1/chat/completions"
    assert body["provider"] == {"only": ["Anthropic"], "allow_fallbacks": False}
    assert body["requests"][0]["custom_id"] == KEY
    assert body["requests"][0]["body"] == BODY
    # `requests` must serialize last (the API stream-parses and 400s if first)
    assert list(body)[-1] == "requests"

    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()
    assert cache.read(KEY) == "answer-1"  # filed under the cache key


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


def test_call_cache_write_oserror_returns_answer_and_keeps_claim_670(
    tmp_path, monkeypatch, caplog
):
    """Regression #670: a transient OSError from cache.write on the
    completed path must not escape into route fallthrough (a second
    billed call); return the extracted answer, keep the claim for
    reconcile, and log the failure."""
    import logging

    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [_submitted("b-1"), _completed(KEY, "answer-1")])
    real_write = cache.write

    def boom(key, content):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cache, "write", boom)
    with caplog.at_level(logging.WARNING):
        assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer-1"
    assert KEY in caplog.text
    claim = tmp_path / "data" / "batch" / f"{KEY}.json"
    assert claim.exists()
    assert json.loads(claim.read_text())["batch_id"] == "b-1"
    assert cache.read(KEY) is None

    monkeypatch.setattr(cache, "write", real_write)
    fake2 = _install(monkeypatch, [_completed(KEY, "answer-1")])
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer-1"
    posts = [c for c in fake.calls + fake2.calls if c[0] == "POST"]
    assert len(posts) == 1
    assert cache.read(KEY) == "answer-1"
    assert not claim.exists()


def test_reconcile_cache_write_oserror_keeps_claim_and_continues_670(
    tmp_path, monkeypatch, caplog
):
    """Regression #670: cache.write raising OSError in reconcile must
    keep that claim for the next pass and continue filing the rest of
    the claims instead of aborting the whole pass."""
    import logging

    monkeypatch.chdir(tmp_path)
    key_a, key_b = "a" * 40, "b" * 40
    _claim_file(tmp_path, key_a, "b-a")
    _claim_file(tmp_path, key_b, "b-b")
    _install(
        monkeypatch,
        [_completed(key_a, "answer-a"), _completed(key_b, "answer-b")],
    )
    real_write = cache.write

    def fail_a(key, content):
        if key == key_a:
            raise OSError(28, "No space left on device")
        return real_write(key, content)

    monkeypatch.setattr(cache, "write", fail_a)
    with caplog.at_level(logging.WARNING):
        filed = batch.reconcile(OR, "k")
    assert filed == [key_b]
    assert key_a in caplog.text
    assert cache.read(key_a) is None
    assert (tmp_path / "data" / "batch" / f"{key_a}.json").exists()
    assert cache.read(key_b) == "answer-b"
    assert not (tmp_path / "data" / "batch" / f"{key_b}.json").exists()


def test_completed_answer_is_durable_before_claim_clears(tmp_path, monkeypatch):
    """F1 regression: the answer must be in the cache BEFORE the
    claim is cleared. Clearing first loses both (no answer filed,
    no claim), and the next call submits a SECOND batch for the
    same review request — proven live by an ENOSPC probe. Here a
    write failure stands in for the crash."""
    monkeypatch.chdir(tmp_path)
    fake = _install(
        monkeypatch,
        [
            _submitted("b-1"),
            _completed(KEY, "answer-1"),
        ],
    )
    real_write = cache.write

    def boom(key, content):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cache, "write", boom)
    # #670: the paid answer is returned rather than raising OSError into
    # route fallthrough (a second synchronous spend); the claim survives
    # so no resubmit can ever happen for this request.
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer-1"
    # The write failed AFTER the answer was durable in the batch:
    # the claim survives (batch id recorded), so no resubmit can
    # ever happen for this request — that is the invariant.
    assert (tmp_path / "data" / "batch" / f"{KEY}.json").exists()
    assert (
        json.loads((tmp_path / "data" / "batch" / f"{KEY}.json").read_text())[
            "batch_id"
        ]
        == "b-1"
    )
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


def test_unusable_cache_destination_keeps_batch_claim(tmp_path, monkeypatch):
    """Regression #2113: cache.write silently skips an unusable cache
    destination; call() must NOT clear the paid batch claim — otherwise
    the next identical request submits a second billed batch."""
    monkeypatch.chdir(tmp_path)
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(blocker))
    fake = _install(monkeypatch, [_submitted("b-1"), _completed(KEY, "answer-1")])
    out = batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert out == "answer-1"
    assert cache.read(KEY) is None
    claim = tmp_path / "batch" / f"{KEY}.json"
    assert claim.exists()
    assert json.loads(claim.read_text())["batch_id"] == "b-1"

    # Second identical call adopts the recorded claim — zero fresh POSTs.
    fake2 = _install(monkeypatch, [_completed(KEY, "answer-1")])
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer-1"
    assert [c[0] for c in fake2.calls] == ["GET"]
    posts = [c for c in fake.calls + fake2.calls if c[0] == "POST"]
    assert len(posts) == 1


def test_reconcile_unusable_cache_keeps_claim_and_does_not_report_filed(
    tmp_path, monkeypatch
):
    """Regression #2113: a skipped cache write means the answer was not
    filed — reconcile must keep the claim and leave key out of `filed`."""
    monkeypatch.chdir(tmp_path)
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(blocker))
    _claim_file(tmp_path, KEY, "b-done", directory=tmp_path / "batch")
    _install(monkeypatch, [_completed(KEY, "answer-1")])
    assert batch.reconcile(OR, "k") == []
    assert cache.read(KEY) is None
    claim = tmp_path / "batch" / f"{KEY}.json"
    assert claim.exists()
    assert json.loads(claim.read_text())["batch_id"] == "b-done"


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
    # #670: cache commit failure keeps the claim and still returns the
    # already-billed answer (no OSError into route fallthrough).
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer-1"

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


@pytest.mark.parametrize("bad_data", [[], "x", 42, None, True])
def test_status_of_non_dict_data_returns_none(bad_data):
    """Regression #975: non-dict data wrapper must not crash the poller."""
    assert batch._status_of(200, {"data": bad_data}) is None
    assert batch._batch_of({"data": bad_data}) == {
        "data": bad_data
    }  # falls back to outer body


def test_call_polls_through_non_dict_data_wrapper(tmp_path, monkeypatch):
    """Regression #975: a 200 with {"data": []} polls, never AttributeError."""
    monkeypatch.chdir(tmp_path)
    fake = _install(
        monkeypatch, [_submitted("b-975"), (200, {"data": []}), _completed(KEY)]
    )
    out = batch.call(OR, "k", "m/x:batch", KEY, {"messages": []}, wait_s=30)
    assert out == "batch-answer"
    assert len(fake.calls) == 3


def test_existing_claim_is_adopted_never_resubmitted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _claim_file(tmp_path, KEY, "b-9")
    fake = _install(monkeypatch, [_completed(KEY, "adopted")])
    out = batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert out == "adopted"
    assert all(c[0] == "GET" for c in fake.calls)  # zero POSTs — adopted


def test_cross_pin_claim_is_not_adopted(tmp_path, monkeypatch):
    """Regression #983: second caller pinned elsewhere must not adopt."""
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [_open("completed")])
    # Claim owned by Anthropic pin; caller pinned to OpenAI.
    owner = batch._owner_identity(OR, ["Anthropic"])
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{KEY}.json").write_text(
        json.dumps(
            {"custom_id": KEY, "batch_id": "b-9", "created_at": 0, "owner": owner}
        )
    )
    with pytest.raises(batch.BatchError, match="cross-pin|belongs to"):
        batch.call(
            base_url=OR,
            api_key="k",
            model="m/x:batch",
            custom_id=KEY,
            request_body={"messages": []},
            provider_only=["OpenAI"],
            wait_s=1,
        )
    assert fake.calls == []  # never polled/submitted under wrong pin


def test_cross_pin_refusal_survives_unrepresentable_owner(tmp_path, monkeypatch):
    """Regression #1902: the refusal message must not format a corrupt
    claim owner with a bare repr() that raises past the BatchError
    contract (digit-limit ValueError / deep-container RecursionError)."""
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [])
    monkeypatch.setattr(
        batch, "_read_claim", lambda key: {"owner": 10**5000, "batch_id": "b-9"}
    )
    with pytest.raises(batch.BatchError, match="cross-pin"):
        batch.call(
            base_url=OR,
            api_key="k",
            model="m/x:batch",
            custom_id=KEY,
            request_body={"messages": []},
            provider_only=["OpenAI"],
            wait_s=1,
        )
    assert fake.calls == []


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
    assert p.read_text()  # claim untouched


# 401/403 (#343) are equally definitive: the auth check rejects the
# request before any batch is created, so keeping the null-id claim
# permanently poisons batch eligibility for that key.
@pytest.mark.parametrize("status", [400, 401, 403, 404, 422, 429])
def test_definitive_rejection_clears_claim_for_one_retry(tmp_path, monkeypatch, status):
    monkeypatch.chdir(tmp_path)
    fake = _install(
        monkeypatch,
        [
            (status, {"error": {"message": "no :batch endpoint"}}),
            _submitted("b-2"),
            _completed(KEY, "second-try"),
        ],
    )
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
    assert claim["batch_id"] is None  # unresolved — kept
    with pytest.raises(batch.BatchError, match="refusing to resubmit"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert len([c for c in fake.calls if c[0] == "POST"]) == 1  # never a second


def test_batch_poll_sleep_is_capped_to_remaining_wait_242(tmp_path, monkeypatch):
    """Regression #242: the poll loop slept a full POLL_INTERVAL_S (15s)
    even when wait_s was smaller, overshooting the deadline and polling
    again after expiry."""
    monkeypatch.chdir(tmp_path)
    clock = {"t": 0.0}

    def fake_monotonic():
        return clock["t"]

    def fake_sleep(s):
        sleeps.append(s)
        clock["t"] += s

    sleeps = []
    fake = _install(monkeypatch, [_submitted("b-242"), _open(), _open()])
    monkeypatch.setattr(batch.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(batch.time, "sleep", fake_sleep)
    monkeypatch.setattr(batch, "POLL_INTERVAL_S", 15.0)
    with pytest.raises(batch.BatchPendingError, match="claim kept"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=1.0)
    assert sleeps == [1.0]
    polls = [c for c in fake.calls if c[0] == "GET"]
    assert len(polls) == 1  # no extra poll after the budget expired


def test_wait_s_must_be_finite_and_non_negative_284(tmp_path, monkeypatch):
    """Regression #284: wait_s=NaN/inf never expired the poll deadline
    and a negative value was accepted; validate at call() entry before
    any claim/HTTP work."""
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [])
    for bad in (float("nan"), float("inf"), -float("inf"), -1, -0.5):
        with pytest.raises(ValueError):
            batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=bad)
    for bad in ("30", True, None):
        with pytest.raises(TypeError):
            batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=bad)
    assert fake.calls == []
    assert not (tmp_path / "data" / "batch").exists()


def test_deadline_expiry_keeps_claim(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_submitted("b-3"), _open()])
    with pytest.raises(batch.BatchPendingError, match="claim kept"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=0)
    claim = json.loads((tmp_path / "data" / "batch" / f"{KEY}.json").read_text())
    assert claim["batch_id"] == "b-3"  # kept for a later reconcile


def test_failed_batch_clears_claim(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install(
        monkeypatch,
        [
            _submitted("b-4"),
            (200, {"data": {"status": "failed", "error": {"message": "nope"}}}),
        ],
    )
    with pytest.raises(batch.BatchError, match="failed"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_per_request_error_clears_claim(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install(
        monkeypatch,
        [
            _submitted("b-5"),
            (
                200,
                {
                    "data": {
                        "status": "completed",
                        "results": [
                            {
                                "custom_id": KEY,
                                "error": {"message": "provider blew up"},
                                "response": {"status_code": 500, "body": {}},
                            }
                        ],
                    }
                },
            ),
        ],
    )
    with pytest.raises(batch.BatchRequestError):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_completed_result_with_empty_choices_clears_claim(tmp_path, monkeypatch):
    """#901: our completed result with choices=[] ran and failed — the
    empty-choices guard raises BatchRequestError so call() clears the
    claim for one retry instead of stranding it behind an IndexError
    that escapes _extract (call catches only BatchRequestError)."""
    monkeypatch.chdir(tmp_path)
    _install(
        monkeypatch,
        [
            _submitted("b-8"),
            (
                200,
                {
                    "data": {
                        "status": "completed",
                        "results": [
                            {
                                "custom_id": KEY,
                                "error": None,
                                "response": {
                                    "status_code": 200,
                                    "body": {"choices": []},
                                },
                            }
                        ],
                    }
                },
            ),
        ],
    )
    with pytest.raises(batch.BatchRequestError, match="no choices"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_completed_batch_missing_result_keeps_claim(tmp_path, monkeypatch):
    """A completed batch with no result for us is a state that must not
    trigger a resubmit — the batch billed."""
    monkeypatch.chdir(tmp_path)
    _install(
        monkeypatch,
        [
            _submitted("b-6"),
            (
                200,
                {
                    "data": {
                        "status": "completed",
                        "results": [
                            {
                                "custom_id": "someone-else",
                                "error": None,
                                "response": {
                                    "status_code": 200,
                                    "body": {"choices": []},
                                },
                            }
                        ],
                    }
                },
            ),
        ],
    )
    with pytest.raises(batch.BatchError, match="no result"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


@pytest.mark.parametrize("status", [401, 403])
def test_poll_auth_rejection_fails_fast_keeping_claim_170(
    tmp_path, monkeypatch, status
):
    """Regression #170: a poll returning 401/403 is definitive, not a
    transient blip — call() must raise BatchError immediately instead of
    looping for the whole wait budget (so this wait_s=0 run raises now),
    while keeping the claim because the batch may exist and have billed.
    Mutation-verified: without the status guard this raises
    BatchPendingError instead."""
    monkeypatch.chdir(tmp_path)
    _install(
        monkeypatch,
        [_submitted("b-170"), (status, {"error": {"message": "unauthorized"}})],
    )
    with pytest.raises(batch.BatchError, match=f"HTTP {status}") as excinfo:
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=0)
    assert not isinstance(excinfo.value, batch.BatchPendingError)
    assert (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_purged_results_keep_claim(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_submitted("b-7"), (410, {"error": {"message": "gone"}})])
    with pytest.raises(batch.BatchError, match="410"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_purged_results_tombstone_claim_and_never_repoll_179(tmp_path, monkeypatch):
    """Regression #179: a 410-purged claim is tombstoned in place (dead:
    true, file kept so it is never resubmitted) and neither call() nor
    reconcile() polls it again — no unbounded repeated GETs."""
    monkeypatch.chdir(tmp_path)
    fake = _install(
        monkeypatch, [_submitted("b-179"), (410, {"error": {"message": "gone"}})]
    )
    with pytest.raises(batch.BatchError, match="410"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    p = tmp_path / "data" / "batch" / f"{KEY}.json"
    assert p.exists()
    tomb = json.loads(p.read_text())
    assert tomb["dead"] is True and tomb["batch_id"] == "b-179"
    assert len(fake.calls) == 2

    # A later call refuses from the tombstone without any HTTP poll.
    with pytest.raises(batch.BatchError, match="410"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=0)
    assert len(fake.calls) == 2

    # Reconcile likewise skips the dead claim with no GET.
    assert batch.reconcile(OR, "k") == []
    assert len(fake.calls) == 2


def test_reconcile_tombstones_410_claim_so_next_pass_skips_it_179(
    tmp_path, monkeypatch
):
    """Regression #179: reconcile's 410 arm tombstones the claim; a second
    reconcile makes no HTTP call at all."""
    monkeypatch.chdir(tmp_path)
    key = "e" * 40
    _claim_file(tmp_path, key, "b-dead")
    fake = _install(monkeypatch, [(410, {"error": {"message": "gone"}})])
    assert batch.reconcile(OR, "k") == []
    assert len(fake.calls) == 1
    p = tmp_path / "data" / "batch" / f"{key}.json"
    assert p.exists()
    tomb = json.loads(p.read_text())
    assert tomb["dead"] is True and tomb["batch_id"] == "b-dead"

    # No script left: any extra poll raises AssertionError inside the fake.
    assert batch.reconcile(OR, "k") == []
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "exc",
    [
        batch._BodyTooLarge("body exceeds the size cap"),
        batch.providers.ContentEncodingError("undecodable encoding"),
    ],
    ids=["body-too-large-1497", "content-encoding-1495"],
)
def test_reconcile_tombstones_claim_on_deterministic_body_failure_3170(
    tmp_path, monkeypatch, exc
):
    """Regression #3170: reconcile folded _BodyTooLarge (and
    ContentEncodingError) into the generic "poll failed — next pass
    retries" arm, so an oversize completed body — one that can never
    shrink — was re-downloaded (up to 32 MiB) on every later pass.
    Tombstone the claim instead: the file stays (never-resubmit) but
    later passes skip the poll, like the 410 arm."""
    monkeypatch.chdir(tmp_path)
    key = "f" * 40
    _claim_file(tmp_path, key, "b-big")
    fake = _install(monkeypatch, [exc])
    assert batch.reconcile(OR, "k") == []
    assert len(fake.calls) == 1
    p = tmp_path / "data" / "batch" / f"{key}.json"
    assert p.exists()  # never-resubmit invariant: the file is kept
    tomb = json.loads(p.read_text())
    assert tomb["dead"] is True and tomb["batch_id"] == "b-big"

    # No script left: any extra poll raises AssertionError inside the fake.
    assert batch.reconcile(OR, "k") == []
    assert len(fake.calls) == 1


@pytest.mark.parametrize("status", [200, 201])
def test_submit_accepts_usable_id_on_http_200_201_1537(tmp_path, monkeypatch, status):
    """Regression #1537: OR-compatible endpoints answering 200/201 with
    a usable batch id were rejected, keeping a null-id claim that
    poisoned the key and orphaned the created batch. Accept the id,
    record it, poll it, and return the answer like 202."""
    monkeypatch.chdir(tmp_path)
    fake = _install(
        monkeypatch,
        [
            (status, {"data": {"id": "b-created", "status": "validating"}}),
            _completed(KEY, "answer"),
        ],
    )
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer"
    assert cache.read(KEY) == "answer"
    assert [c[0] for c in fake.calls] == ["POST", "GET"]
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_submit_unusable_id_keeps_claim_and_reports_returned_id_1537(
    tmp_path, monkeypatch
):
    """#1537: a non-string/empty id still keeps the claim (the batch may
    exist) and the error carries the returned id for operator recovery."""
    monkeypatch.chdir(tmp_path)
    for raw_id in ("", ["x"]):
        fake = _install(monkeypatch, [(202, {"data": {"id": raw_id}})])
        try:
            with pytest.raises(batch.BatchError) as exc:
                batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
            assert "without a usable id" in str(exc.value)
            if raw_id != "":
                assert str(raw_id) in str(exc.value)
            assert [c[0] for c in fake.calls] == ["POST"]
            claim = json.loads(
                (tmp_path / "data" / "batch" / f"{KEY}.json").read_text()
            )
            assert claim["batch_id"] is None
        finally:
            (tmp_path / "data" / "batch" / f"{KEY}.json").unlink(missing_ok=True)


def test_submit_accepts_numeric_id_on_202_1537(tmp_path, monkeypatch):
    """Regression #1537 (Pascal review): a 202 whose body carries a
    positive numeric id (previously accepted by the truthiness check)
    must still be recorded and polled instead of poisoning the key."""
    monkeypatch.chdir(tmp_path)
    fake = _install(
        monkeypatch,
        [
            (202, {"data": {"id": 123, "status": "validating"}}),
            _completed(KEY, "answer"),
        ],
    )
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer"
    assert cache.read(KEY) == "answer"
    assert [c[0] for c in fake.calls] == ["POST", "GET"]
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_reconcile_files_clears_and_leaves_open(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    key_a, key_b, key_c, key_d = "a" * 40, "b" * 40, "c" * 40, "d" * 40
    _claim_file(tmp_path, key_a, "b-a")  # completed → filed + cleared
    _claim_file(tmp_path, key_b, "b-b")  # still open → left alone
    _claim_file(tmp_path, key_c, "b-c")  # failed → cleared
    _claim_file(tmp_path, key_d, None)  # unresolved → untouched
    fake = _install(
        monkeypatch,
        [
            _completed(key_a, "answer-a"),
            _open(),
            (200, {"data": {"status": "expired"}}),
        ],
    )
    filed = batch.reconcile(OR, "k")
    assert filed == [key_a]
    assert cache.read(key_a) == "answer-a"
    assert not (tmp_path / "data" / "batch" / f"{key_a}.json").exists()
    assert (tmp_path / "data" / "batch" / f"{key_b}.json").exists()
    assert not (tmp_path / "data" / "batch" / f"{key_c}.json").exists()
    p = tmp_path / "data" / "batch" / f"{key_d}.json"
    assert p.exists() and json.loads(p.read_text())["batch_id"] is None
    assert len(fake.calls) == 3  # unresolved claim: no GET


def test_extract_content_filter_not_cached_claim_kept_1536(tmp_path, monkeypatch):
    """Regression #1536: a content_filter (or other empty) answer was
    cached as successful "", pinning false-clean [] to the key forever.
    _extract now raises plain BatchError (claim kept), matching length."""
    body = {
        "choices": [
            {
                "finish_reason": "content_filter",
                "message": {"content": "", "refusal": "blocked"},
            }
        ]
    }
    with pytest.raises(batch.BatchError) as exc:
        batch._extract(_completed_body(body), "b-1", KEY)
    assert not isinstance(exc.value, batch.BatchRequestError)
    assert "content_filter" in str(exc.value)
    monkeypatch.chdir(tmp_path)
    # End-to-end: call() raises and nothing is written to the cache; claim stays.
    _install(
        monkeypatch,
        [
            _submitted("b-filter"),
            (
                200,
                {
                    "data": {
                        "status": "completed",
                        "results": [
                            {
                                "custom_id": KEY,
                                "error": None,
                                "response": {"status_code": 200, "body": body},
                            }
                        ],
                    }
                },
            ),
        ],
    )
    with pytest.raises(batch.BatchError, match="content_filter"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert cache.read(KEY) is None
    assert (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_deeply_nested_claim_does_not_break_reconcile_688(tmp_path, monkeypatch):
    """Regression #688: json.loads of a deeply nested claim raises
    RecursionError, which reconcile only caught as ValueError — one poison
    file aborted every pass before later claims could be filed."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    # Sorted first: with the bug it aborts before zzz is reached.
    (d / "aaa.json").write_text("[" * 5000 + "]" * 5000)
    _claim_file(tmp_path, KEY, "b-zzz")
    fake = _install(monkeypatch, [_completed(KEY, "answer-zzz")])
    assert batch.reconcile(OR, "k") == [KEY]
    assert cache.read(KEY) == "answer-zzz"
    assert len(fake.calls) == 1


def test_call_validates_wait_s_before_any_submit_1354(tmp_path, monkeypatch):
    """Regression #1354: an unvalidated wait_s ("30", 10**400, True)
    crashed after _record persisted a billed batch_id. It must fail at
    call() entry, before any HTTP call or claim is written."""
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [])
    for bad, exc_type in (
        ("30", TypeError),
        (True, TypeError),
        (float("nan"), ValueError),
    ):
        with pytest.raises(exc_type):
            batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=bad)
    assert fake.calls == []
    assert not (tmp_path / "data" / "batch").exists()


def test_deeply_nested_claim_does_not_escape_batch_call_688(tmp_path, monkeypatch):
    """Regression #688: a deeply nested claim made _read_claim raise
    RecursionError out of batch.call() instead of treating the claim as
    unreadable. The unreadable file still blocks a new claim (the O_EXCL
    invariant), so call() must stand down with the documented BatchError,
    never a raw RecursionError, and never submit."""
    monkeypatch.chdir(tmp_path)
    path = batch._claim_path(KEY)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[" * 5000 + "]" * 5000)
    fake = _install(monkeypatch, [])
    assert batch._read_claim(KEY) is None
    with pytest.raises(batch.BatchError):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert fake.calls == []


def test_non_dict_claim_json_is_unreadable_688(tmp_path, monkeypatch):
    """Regression #688 residual: a claim file holding valid JSON that is
    not an object (a deep array a newer CPython parses instead of raising
    RecursionError, or any list/string/number) must read as unreadable so
    call() stands down with BatchError instead of AttributeError."""
    monkeypatch.chdir(tmp_path)
    path = batch._claim_path(KEY)
    path.parent.mkdir(parents=True, exist_ok=True)
    for body in ("[]", "[1, 2]", '"x"', "3"):
        path.write_text(body)
        assert batch._read_claim(KEY) is batch._CORRUPT_CLAIM, body
    fake = _install(monkeypatch, [])
    path.write_text('["not", "an", "object"]')
    with pytest.raises(batch.BatchError):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert fake.calls == []


def test_reconcile_ignores_tmp_orphans(tmp_path, monkeypatch):
    """Regression #1918: _record's temp name is <key>.tmp, so reconcile's
    *.json scan never sees it (and the old p.suffix == ".tmp" guard was
    unreachable). A .tmp orphan must not be adopted or polled."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    (d / "orphan.tmp").write_text(
        json.dumps({"custom_id": "orphan", "batch_id": "b-orphan", "created_at": 0})
    )
    fake = _install(monkeypatch, [])
    assert batch.reconcile(OR, "k") == []
    assert fake.calls == []
    assert (d / "orphan.tmp").exists()


def test_record_failure_removes_tmp_file_787(tmp_path, monkeypatch):
    """Regression #787: a failed _record must not leak <key>.tmp."""
    import os

    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk"))
    )
    with pytest.raises(OSError):
        batch._record(KEY, "b-fail")
    assert list(d.glob("*.tmp")) == []


def test_reconcile_sweeps_aged_tmp_orphans_787(tmp_path, monkeypatch):
    """Regression #787: reconcile sweeps aged *.tmp orphans but leaves
    fresh ones for a possible concurrent writer."""
    import os

    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    aged = d / "aged.tmp"
    fresh = d / "fresh.tmp"
    aged.write_text("{}")
    fresh.write_text("{}")
    old = batch.time.time() - batch.TMP_ORPHAN_AGE_S - 10
    os.utime(aged, (old, old))
    fake = _install(monkeypatch, [])
    assert batch.reconcile(OR, "k") == []
    assert fake.calls == []
    assert not aged.exists()
    assert fresh.exists()


def test_reconcile_keeps_aged_tmp_file_still_locked_by_writer_787(
    tmp_path, monkeypatch
):
    """Regression #787 review: an aged temp file whose writer still holds
    the exclusive lock must not be swept, even after a long pause."""
    import fcntl
    import os

    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    active = d / "active.tmp"
    orphan = d / "orphan.tmp"
    active.write_text("{}")
    orphan.write_text("{}")
    old = batch.time.time() - batch.TMP_ORPHAN_AGE_S - 10
    os.utime(active, (old, old))
    os.utime(orphan, (old, old))
    with active.open("r+") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        fake = _install(monkeypatch, [])
        assert batch.reconcile(OR, "k") == []
        assert fake.calls == []
        assert active.exists()
        assert not orphan.exists()


def test_reconcile_rejects_traversal_custom_id_282(tmp_path, monkeypatch):
    """Regression #282: a planted claim custom_id like ../victim was used
    as a cache/ledger path — a cache hit then deleted the traversed file.
    Only 40-hex custom_ids matching the claim filename are accepted."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    victim = tmp_path / "data" / "victim.json"
    victim.write_text(json.dumps({"content": "secret"}))
    (d / "evil.json").write_text(
        json.dumps({"custom_id": "../victim", "batch_id": "b-evil", "created_at": 0})
    )
    fake = _install(monkeypatch, [])
    assert batch.reconcile(OR, "k") == []
    assert fake.calls == []  # never polled or cleared anything
    assert victim.exists() and json.loads(victim.read_text())["content"] == "secret"
    assert (d / "evil.json").exists()


def test_reconcile_ignores_mismatched_or_nonhex_claim_name_282(tmp_path, monkeypatch):
    """Regression #282: a claim file aaa.json with custom_id=goodkey was
    filed, but aaa.json was never cleared because _clear targeted the
    content-derived path. Claim filename must equal custom_id, and the key
    must be the sha1-hex shape production always uses."""
    monkeypatch.chdir(tmp_path)
    good = "a" * 40
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    mismatched = d / "aaa.json"
    mismatched.write_text(
        json.dumps({"custom_id": good, "batch_id": "b-1", "created_at": 0})
    )
    nonhex = "k" * 40
    nonhex_claim = d / f"{nonhex}.json"
    nonhex_claim.write_text(
        json.dumps({"custom_id": nonhex, "batch_id": "b-2", "created_at": 0})
    )
    fake = _install(monkeypatch, [])
    assert batch.reconcile(OR, "k") == []
    assert fake.calls == []
    assert mismatched.exists() and nonhex_claim.exists()
    assert cache.read(good) is None


def test_reconcile_continues_past_malformed_and_directory_claims_282(
    tmp_path, monkeypatch
):
    """Regression #282: a non-dict claim crashed the pass; a claim whose
    content key pointed at a directory aborted it via _clear. Malformed
    entries are skipped and later claims are still processed."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{'0' * 40}.json").write_text("[]")
    (d / f"{'1' * 40}.json").mkdir()
    good = "a" * 40
    good_claim = _claim_file(tmp_path, good, "b-good")
    fake = _install(monkeypatch, [_completed(good, "good answer")])
    assert batch.reconcile(OR, "k") == [good]
    assert cache.read(good) == "good answer"
    assert not good_claim.exists()
    assert len(fake.calls) == 1


def test_batch_id_is_quoted_as_one_path_segment_282(tmp_path, monkeypatch):
    """Regression #282: a claim batch_id like ../../generation?id=... was
    interpolated into the request path unquoted, escaping /batches/."""
    import urllib.parse

    monkeypatch.chdir(tmp_path)
    bad_id = "../../generation?id=gen-secret"
    expected = "/batches/" + urllib.parse.quote(bad_id, safe="").replace(".", "%2E")
    claim = _claim_file(tmp_path, KEY, bad_id)
    assert claim.exists()

    # reconcile path
    fake = _install(monkeypatch, [_open()])
    assert batch.reconcile(OR, "k") == []
    assert fake.calls[0][1] == expected

    # call() polling path (batch id recorded on our own claim)
    fake = _install(monkeypatch, [_completed(KEY, "answer")])
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer"
    assert fake.calls[0][1] == expected


@pytest.mark.parametrize("payload", ["123", "null", '"x"', "[1, 2]"])
def test_non_dict_claim_raises_batch_error_in_call_172(tmp_path, monkeypatch, payload):
    """Regression #172: valid JSON that is not an object crashed call()
    with AttributeError; it must surface as an unresolved-claim BatchError
    and never resubmit."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{KEY}.json"
    p.write_text(payload)
    fake = _install(monkeypatch, [])
    with pytest.raises(batch.BatchError, match="unresolved|corrupt"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=1)
    assert fake.calls == []
    assert p.read_text() == payload


def test_reconcile_skips_non_dict_claim_and_processes_later_claims_172(
    tmp_path, monkeypatch
):
    """Regression #172: a non-dict claim aborted reconcile before later
    valid claims were processed; it must be skipped."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    bad_scalar = "a" * 40
    bad_null = "b" * 40
    (d / f"{bad_scalar}.json").write_text("123")
    (d / f"{bad_null}.json").write_text("null")
    other = "c" * 40
    _claim_file(tmp_path, other, "b-good")
    fake = _install(monkeypatch, [_completed(other, "good-answer")])

    assert batch.reconcile(OR, "k") == [other]
    assert cache.read(other) == "good-answer"
    assert fake.calls and fake.calls[0][1] == "/batches/b-good"
    # Corrupt claim files are left untouched.
    assert (d / f"{bad_scalar}.json").read_text() == "123"
    assert (d / f"{bad_null}.json").read_text() == "null"


def test_reconcile_drops_claim_whose_answer_is_already_cached(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _claim_file(tmp_path, KEY, "b-done")
    cache.write(KEY, "already-here")
    fake = _install(monkeypatch, [])  # zero HTTP calls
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


def test_reconcile_skips_claim_with_non_string_owner_1352(tmp_path, monkeypatch):
    """Regression #1352: a shallow claim with a non-str owner raised raw
    AttributeError on owner.split and aborted the entire reconcile pass,
    leaving later completed batches unfiled forever."""
    monkeypatch.chdir(tmp_path)
    ledger = tmp_path / "data" / "batch"
    ledger.mkdir(parents=True)
    # Truthy and falsy non-str owners alike are skipped as foreign
    # claims (#2622 review: truthiness gating let 0/False/[]/{} through).
    bad_owners = [123, 0, False, [], {}]
    for i, bad in enumerate(bad_owners):
        stem = f"{i:040x}"
        (ledger / f"{stem}.json").write_text(
            json.dumps({"custom_id": stem, "batch_id": f"b-bad{i}", "owner": bad})
        )
    good, legacy = "b" * 40, "c" * 40
    (ledger / f"{good}.json").write_text(
        json.dumps({"custom_id": good, "batch_id": "b-good", "owner": f"{OR}|m"})
    )
    # A claim without an owner keeps the legacy own-claim path.
    (ledger / f"{legacy}.json").write_text(
        json.dumps({"custom_id": legacy, "batch_id": "b-legacy"})
    )
    calls = []

    def fake_http(method, base_url, api_key, path, body=None):
        calls.append(path)
        if path in ("/batches/b-good", "/batches/b-legacy"):
            return 200, {"status": "completed", "output": []}
        raise AssertionError(f"unexpected call for poison claim: {path}")

    monkeypatch.setattr(batch, "_http", fake_http)
    monkeypatch.setattr(batch, "_extract", lambda body, bid, key: "answer")
    monkeypatch.setattr(
        batch,
        "_clear",
        lambda key, expect_batch_id=None: (ledger / f"{key}.json").unlink(),
    )
    assert sorted(batch.reconcile(OR, "k")) == [good, legacy]
    assert sorted(calls) == ["/batches/b-good", "/batches/b-legacy"]
    assert cache.read(good) == "answer"
    for i in range(len(bad_owners)):
        assert (ledger / f"{i:040x}.json").exists()


def test_main_reconciles_with_the_first_keyed_openrouter_route(tmp_path, monkeypatch):
    """`python -m engine.batch` reconciles once with the OpenRouter creds
    resolved from Settings, and reports nothing without such a route."""
    monkeypatch.chdir(tmp_path)
    n = {"reconcile": 0}

    class _S:
        routes = (
            Route(provider="openrouter", base_url=OR, models=("m/x",), api_key="k"),
        )

        @staticmethod
        def from_env():
            return _S()

    monkeypatch.setattr(batch, "Settings", _S)  # type: ignore[misc]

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
    assert batch.main() == 0 and n["reconcile"] == 1  # unchanged — nothing to do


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


def test_main_reconcile_failure_is_clean_error(tmp_path, monkeypatch, capsys):
    """Regression #1624: a ledger dir that cannot be created (a regular
    file sits at data/batch) is a clean exit-1 error, not a traceback."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "batch").write_text("blocker")

    class _S:
        routes = (
            Route(provider="openrouter", base_url=OR, models=("m/x",), api_key="k"),
        )

        @staticmethod
        def from_env():
            return _S()

    monkeypatch.setattr(batch, "Settings", _S)  # type: ignore[misc]
    assert batch.main() == 1
    err = capsys.readouterr().err
    assert "Error reconciling batches" in err
    assert "Traceback" not in err


def test_reconcile_memoizes_unchanged_claim_parses_461(tmp_path, monkeypatch, caplog):
    """Regression #461: reconcile re-read and re-parsed the whole ledger on
    every pass (and re-warned 410 claims forever). Unchanged claims are
    cached by stat identity; unresolved claims are parsed once; a 410
    claim is tombstoned, so it warns and polls only once."""
    import logging

    monkeypatch.chdir(tmp_path)
    key_open, key_unres, key_gone = "a" * 40, "b" * 40, "c" * 40
    open_claim = _claim_file(tmp_path, key_open, "b-open")
    _claim_file(tmp_path, key_unres, None)
    _claim_file(tmp_path, key_gone, "b-gone")
    fake = _install(
        monkeypatch,
        [
            _open(),
            (410, {"error": {"message": "gone"}}),
            _open(),
            (410, {"error": {"message": "gone"}}),
        ],
    )

    real_read = cache.read_regular_text
    reads = []

    def counting_read(path):
        if path.parent.name == "batch" and path.suffix == ".json":
            reads.append(path.name)
        return real_read(path)

    monkeypatch.setattr(cache, "read_regular_text", counting_read)
    with caplog.at_level(logging.WARNING, logger="engine.batch"):
        assert batch.reconcile(OR, "k") == []
        first_reads = list(reads)
        assert batch.reconcile(OR, "k") == []
    # Only the first pass parsed the ledger; the second pass re-used the
    # stat-keyed cache; only the tombstoned 410 claim changed and is re-read.
    assert first_reads.count("b" * 40 + ".json") == 1
    assert reads.count("b" * 40 + ".json") == 1
    assert reads.count(f"{key_open}.json") == 1
    assert reads.count(f"{key_gone}.json") == 2
    # Open claim still polled once per pass; 410 claim polled and warned once.
    assert [c[0] for c in fake.calls] == ["GET", "GET", "GET"]
    gone_warnings = [
        r.getMessage()
        for r in caplog.records
        if "b-gone results are gone (410)" in r.getMessage()
    ]
    assert len(gone_warnings) == 1, gone_warnings

    # An in-place rewrite changes the stat identity and re-parses.
    open_claim.write_text(
        json.dumps({"custom_id": key_open, "batch_id": "b-open-2", "created_at": 0})
    )
    _install(monkeypatch, [_open()])
    assert batch.reconcile(OR, "k") == []
    assert reads.count(f"{key_open}.json") == 2


def test_reconcile_retries_transient_claim_read_oserror_461(tmp_path, monkeypatch):
    """Regression #461 review: a transient OSError on a write-once claim
    file must not be memoized — the file's stat identity never changes,
    so caching the sentinel made the claim permanently skippable and its
    ready result never filed. ValueError (unparseable content) stays
    cached."""
    monkeypatch.chdir(tmp_path)
    key = "d" * 40
    _claim_file(tmp_path, key, "b-ready")
    fake = _install(monkeypatch, [_completed(key, "ANSWER")])

    real_read = cache.read_regular_text
    state = {"failed": False}

    def flaky_read(path):
        if path.parent.name == "batch" and path.stem == key and not state["failed"]:
            state["failed"] = True
            return None  # what read_regular_text returns on an OSError
        return real_read(path)

    monkeypatch.setattr(cache, "read_regular_text", flaky_read)
    # First pass: the read fails, the claim is skipped this pass.
    assert batch.reconcile(OR, "k") == []
    # Second pass: the read succeeds (failure was NOT memoized) and the
    # ready result is filed.
    assert batch.reconcile(OR, "k") == [key]
    assert cache.read(key) == "ANSWER"
    assert fake.calls and fake.calls[0][1] == "/batches/b-ready"


def test_record_failure_after_submit_preserves_batch_id(tmp_path, monkeypatch, caplog):
    """Regression #657: _record failing after a successful 202 must
    not escape as a raw OSError with the batch id lost. The id is
    logged at error level and carried in the BatchError message;
    the claim file is kept (batch_id null), so the operator can
    recover the handle and must NOT delete+resubmit."""
    import logging

    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_submitted("batch_123")])

    def boom(key, batch_id, owner=""):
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


@pytest.mark.parametrize(
    "bad_id",
    [{"x": 1}, ["b-1"], True, "", "   "],
)
def test_submit_202_with_non_string_batch_id_refuses_and_keeps_claim_423(
    tmp_path, monkeypatch, bad_id
):
    """Regression #423: a non-string/blank id in a 202 submit response must
    not be recorded and polled as a URL component."""
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [(202, {"id": bad_id})])
    with pytest.raises(batch.BatchError, match="without a usable id"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert fake.calls == [("POST", "/batches", fake.calls[0][2])]
    claim_path = tmp_path / "data" / "batch" / f"{KEY}.json"
    assert claim_path.exists()
    claim = json.loads(claim_path.read_text())
    assert claim["batch_id"] is None


@pytest.mark.parametrize("torn", ["", "{", "not json"])
def test_call_clears_torn_claim_instead_of_standing_down_428(
    tmp_path, monkeypatch, torn
):
    """Regression #428: an empty/torn claim file must be cleared and
    treated as no claim, not reported as 'another process just claimed'."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True)
    (d / f"{KEY}.json").write_text(torn)
    os.utime(d / f"{KEY}.json", (1, 1))
    fake = _install(monkeypatch, [_submitted("b-new"), _completed(KEY, "ANS")])
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "ANS"
    assert [c[0] for c in fake.calls] == ["POST", "GET"]
    assert not (d / f"{KEY}.json").exists()


def test_reconcile_clears_torn_claims_428(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True)
    (d / "empty.json").write_text("")
    (d / "torn.json").write_text("{")
    for name in ("empty.json", "torn.json"):
        os.utime(d / name, (1, 1))
    fake = _install(monkeypatch, [])
    assert batch.reconcile(OR, "k") == []
    assert fake.calls == []
    assert not (d / "empty.json").exists()
    assert not (d / "torn.json").exists()


def test_submit_202_with_padded_batch_id_records_stripped_id_423(tmp_path, monkeypatch):
    """Regression #423 review: a padded id ("  b-1  ") passes the
    non-blank guard; it must be recorded STRIPPED so the later batch URL
    never carries surrounding whitespace (an invalid URL / failed poll)."""
    monkeypatch.chdir(tmp_path)
    fake = _install(
        monkeypatch,
        [(202, {"data": {"id": "  b-1  ", "status": "validating"}}), _completed(KEY)],
    )
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "batch-answer"
    # The poll URL uses the stripped id, never the padded form.
    assert fake.calls[1] == ("GET", "/batches/b-1", None)

    # And the recorded claim carries the stripped id (claim survives when
    # the cache write fails after the batch answered).
    monkeypatch.setattr(
        batch.cache,
        "write",
        lambda key, content: (_ for _ in ()).throw(OSError(28, "no space")),
    )
    key2 = "j" * 40
    fake2 = _install(
        monkeypatch,
        [(202, {"data": {"id": "  b-2  ", "status": "validating"}}), _completed(key2)],
    )
    # #670 on main: a failed cache write keeps the claim and still answers.
    assert batch.call(OR, "k", "m/x:batch", key2, BODY, wait_s=30) == "batch-answer"
    claim = json.loads((tmp_path / "data" / "batch" / f"{key2}.json").read_text())
    assert claim["batch_id"] == "b-2"
    assert fake2.calls[1][1] == "/batches/b-2"


def test_batch_ledger_dir_follows_review_cache_dir_217(tmp_path, monkeypatch):
    """Regression #217: the batch ledger was hardcoded to cwd-relative
    data/batch, so with an absolute REVIEW_CACHE_DIR two workers in
    different cwds used separate claims and could double-submit. The
    ledger now derives from the cache dir's parent lazily (or an
    explicit REVIEW_BATCH_DIR)."""
    shared = tmp_path / "shared"
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(shared / "cache"))
    assert batch.batch_dir() == shared / "batch"
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    monkeypatch.chdir(a)
    assert batch._create_claim("key217") is True
    monkeypatch.chdir(b)
    assert batch._read_claim("key217") is not None
    assert (shared / "batch" / "key217.json").exists()
    # Explicit override wins regardless of cwd.
    monkeypatch.setenv("REVIEW_BATCH_DIR", str(tmp_path / "custom"))
    assert batch.batch_dir() == tmp_path / "custom"
    # Unset both overrides still defaults to data/cache's sibling.
    monkeypatch.delenv("REVIEW_BATCH_DIR")
    monkeypatch.delenv("REVIEW_CACHE_DIR")
    assert batch.batch_dir() == Path("data/batch")


def test_create_claim_and_record_fsync_file_and_directory(tmp_path, monkeypatch):
    """Regression #1002: claim create/record must fsync (power loss)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch, "LEDGER_DIR", tmp_path / "data" / "batch")
    calls: list[int] = []
    real_fsync = os.fsync

    def spy(fd):
        calls.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy)
    assert batch._create_claim("kfsync") is True
    after_create = len(calls)
    # file fsync + directory fsync
    assert after_create >= 2
    batch._record("kfsync", "batch-abc")
    assert len(calls) > after_create
    data = json.loads((tmp_path / "data" / "batch" / "kfsync.json").read_text())
    assert data["batch_id"] == "batch-abc"


def test_batch_claim_file_and_ledger_dir_private_permissions_484(tmp_path, monkeypatch):
    """Regression #484: newly created batch claims were 0755/0644 under
    umask 022 (os.open default mode); they must be 0600 with a 0700
    ledger directory, and _record's atomic replace must keep 0600."""
    import stat

    monkeypatch.chdir(tmp_path)
    ledger_dir = tmp_path / "data" / "batch"
    monkeypatch.setattr(batch, "LEDGER_DIR", ledger_dir)
    old_umask = os.umask(0o022)
    try:
        assert batch._create_claim("kperm") is True
        claim_path = ledger_dir / "kperm.json"
        assert stat.S_IMODE(ledger_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(claim_path.stat().st_mode) == 0o600
        batch._record("kperm", "batch-perm")
        assert stat.S_IMODE(claim_path.stat().st_mode) == 0o600
    finally:
        os.umask(old_umask)


def test_claim_create_write_failure_cleans_up_and_raises_batch_error(
    tmp_path, monkeypatch
):
    """Regression #1954: a write/flush/fsync OSError during _create_claim
    must remove the fresh claim file and surface as BatchError so the
    key is not permanently wedged as an unresolved claim."""
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [])
    claim_path = tmp_path / "data" / "batch" / f"{KEY}.json"
    real_fsync = os.fsync

    def fail_fsync(fd):
        raise OSError(28, "ENOSPC simulated")

    monkeypatch.setattr(os, "fsync", fail_fsync)
    with pytest.raises(batch.BatchError, match="claim"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert not claim_path.exists()
    assert fake.calls == []

    monkeypatch.setattr(os, "fsync", real_fsync)
    _install(monkeypatch, [_submitted("b-1"), _completed(KEY, "answer")])
    assert batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30) == "answer"


def test_claim_create_write_failure_does_not_double_close_fd(tmp_path, monkeypatch):
    """Regression #1954 review: once os.fdopen owns fd, the failure handler
    must not close it again (fd number reuse could close an unrelated file)."""
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [])
    real_open = os.open
    real_close = os.close
    opened_fds = []
    closed_fds = []

    def tracking_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        opened_fds.append(fd)
        return fd

    def tracking_close(fd):
        closed_fds.append(fd)
        return real_close(fd)

    def fail_fsync(fd):
        raise OSError(28, "ENOSPC simulated")

    monkeypatch.setattr(os, "open", tracking_open)
    monkeypatch.setattr(os, "close", tracking_close)
    monkeypatch.setattr(os, "fsync", fail_fsync)
    with pytest.raises(batch.BatchError, match="claim"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert opened_fds
    assert opened_fds[0] not in closed_fds


def _completed_truncated(key):
    return (
        200,
        {
            "data": {
                "status": "completed",
                "results": [
                    {
                        "custom_id": key,
                        "error": None,
                        "response": {
                            "status_code": 200,
                            "body": {
                                "choices": [
                                    {
                                        "finish_reason": "length",
                                        "message": {"content": "partial"},
                                    }
                                ]
                            },
                        },
                    }
                ],
            }
        },
    )


def test_batch_length_truncated_answer_not_cached_claim_kept(tmp_path, monkeypatch):
    """Regression #1034: a finish_reason=length batch answer is a
    partial review, not a success — call() must not cache it (the
    ordinary cache would serve cut-off JSON forever) and must keep
    the claim (the batch billed; a resubmit would double-pay)."""
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_submitted("b-len"), _completed_truncated(KEY)])
    with pytest.raises(batch.BatchError, match="truncated"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert cache.read(KEY) is None
    assert (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_reconcile_length_truncated_answer_not_cached_claim_kept(tmp_path, monkeypatch):
    """#1034 (reconcile twin): standalone reconciliation must not file
    a truncated answer into the cache either; the claim is kept for a
    later pass and nothing is reported filed."""
    monkeypatch.chdir(tmp_path)
    _claim_file(tmp_path, KEY, "b-len-reconcile")
    _install(monkeypatch, [_completed_truncated(KEY)])
    assert batch.reconcile(OR, "k") == []
    assert cache.read(KEY) is None
    assert (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_batch_imports_on_windows_without_fcntl_2633():
    """Regression #2633: top-level `import fcntl` (Unix-only) crashed every
    Windows launch at import time. With fcntl unavailable the module must
    still import and degrade the lock to a no-op."""
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "import engine.client, engine.batch as b; "
        "assert b.fcntl is None"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert proc.returncode == 0, proc.stderr


def test_record_and_aged_tmp_sweep_work_without_fcntl_2633(tmp_path, monkeypatch):
    """Without fcntl, _record still writes the claim atomically and reconcile's
    sweep still removes aged tmp orphans.

    Note: the no-fcntl sweep closes the file before unlinking so it works
    with Windows deletion semantics (unlink while a handle is open raises
    PermissionError there); this POSIX run cannot enforce that part."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch, "fcntl", None)
    (tmp_path / "data" / "batch").mkdir(parents=True, exist_ok=True)
    batch._record("key-nolock", "batch-nolock", "owner")
    claim = tmp_path / "data" / "batch" / "key-nolock.json"
    assert json.loads(claim.read_text())["batch_id"] == "batch-nolock"

    claim.unlink()  # no *.json claims for reconcile to poll
    orphan = claim.with_suffix(".tmp")
    orphan.write_text("stale")
    old = batch.time.time() - batch.TMP_ORPHAN_AGE_S - 1
    os.utime(orphan, (old, old))
    unlinked = []
    real_unlink = os.unlink

    def track(path):
        unlinked.append(Path(path).name)
        return real_unlink(path)

    monkeypatch.setattr(batch.os, "unlink", track)
    assert batch.reconcile(OR, "k") == []
    assert not orphan.exists()
    assert orphan.name in unlinked


def test_submit_202_without_batch_id_refuses_and_keeps_claim(tmp_path, monkeypatch):
    """#895: a 202 response carrying no usable batch id must stop at
    submit — do not poll a None id, and keep the claim so the possibly
    billed batch is never resubmitted (never-two-submissions)."""
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [(202, {})])
    with pytest.raises(batch.BatchError, match="without a usable id"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=0)
    assert fake.calls == [("POST", "/batches", fake.calls[0][2])]
    claim_path = tmp_path / "data" / "batch" / f"{KEY}.json"
    assert claim_path.exists()
    claim = json.loads(claim_path.read_text())
    assert claim["batch_id"] is None
    # The unresolved claim blocks any resubmit by a later call.
    with pytest.raises(batch.BatchError, match="refusing to resubmit"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert len([c for c in fake.calls if c[0] == "POST"]) == 1


def test_batch_call_rejects_string_provider_only(tmp_path, monkeypatch):
    """Regression #865: provider_only="StreamLake" built the
    payload pin char-by-char (['S','t','r',...]) — a string where
    a sequence-of-strings is annotated must raise TypeError
    before any submit; a real list still submits the pin intact
    (control). (Mutation-verified: dropping the guard re-fails
    this test with the char-split pin; nothing is submitted.)"""
    monkeypatch.chdir(tmp_path)
    key1, key2 = "1" * 40, "2" * 40
    fake = _install(monkeypatch, [_submitted(), _completed(key1)])
    with pytest.raises(TypeError, match="provider_only"):
        batch.call(
            OR,
            KEY,
            "model-x",
            key1,
            {"messages": []},
            provider_only="StreamLake",
            wait_s=1,
        )
    assert fake.calls == []  # nothing submitted
    # Control: a real list pin submits verbatim.
    fake2 = _install(monkeypatch, [_submitted(), _completed(key2)])
    out = batch.call(
        OR,
        KEY,
        "model-x",
        key2,
        {"messages": []},
        provider_only=["StreamLake"],
        wait_s=1,
    )
    assert out == "batch-answer"
    assert fake2.calls[0][2]["provider"] == {
        "only": ["StreamLake"],
        "allow_fallbacks": False,
    }


# ── #1293: a malformed completed-batch result is a BatchRequestError ──


def _call_in_thread(fn, timeout=5.0):
    """Run fn in a daemon thread; return (finished, value, thread, fifo_unblock)."""
    import threading

    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    return thread.is_alive(), box, thread


def test_reconcile_and_read_claim_skip_fifo_entries_1590(tmp_path, monkeypatch):
    """Regression #1590: read_text() on a FIFO blocks forever, wedging
    reconcile/chat() entry housekeeping. Readers must skip non-regular
    files with is_file() instead of opening them."""
    import os

    ledger = tmp_path / "batch"
    ledger.mkdir()
    monkeypatch.setattr(batch, "LEDGER_DIR", ledger)
    fifo = ledger / "deadbeef.json"
    os.mkfifo(fifo)

    alive, _, thread = _call_in_thread(
        lambda: (batch._read_claim("deadbeef"), batch.reconcile("http://x", "k"))
    )
    if alive:
        # Unblock the base implementation so the test process can exit.
        try:
            fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            os.write(fd, b'{"custom_id":"deadbeef","batch_id":null}')
            os.close(fd)
        except OSError:
            pass
        thread.join(1.0)
    assert not alive, "FIFO entry blocked _read_claim/reconcile forever"


def test_clear_skips_fifo_claim_without_blocking_3169(tmp_path, monkeypatch):
    """Regression #3169: _clear re-reads the claim with read_text(), so a
    FIFO at the claim path blocks forever. It must skip non-regular files
    (cannot prove the claim is ours) without blocking."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch, "LEDGER_DIR", tmp_path / "data" / "batch")
    path = batch._claim_path(KEY)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(path)

    alive, box, thread = _call_in_thread(lambda: batch._clear(KEY, "b-1"))
    if alive:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
            os.close(fd)
        except OSError:
            pass
        thread.join(1.0)
    assert not alive, "FIFO at the claim path blocked _clear forever"
    assert "error" not in box
    assert path.exists()


def test_clear_ignores_deeply_nested_claim_3169(tmp_path, monkeypatch):
    """Regression #3169: _clear caught only (OSError, ValueError) around
    json.loads, so a deeply nested claim raised RecursionError out of it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch, "LEDGER_DIR", tmp_path / "data" / "batch")
    path = batch._claim_path(KEY)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[" * 5000 + "]" * 5000)

    batch._clear(KEY, "b-1")
    assert path.exists(), "unprovable claim must not be deleted"


def test_clear_skips_non_utf8_claim_3169(tmp_path, monkeypatch):
    """Regression #3169: non-UTF-8 bytes made read_text() raise
    UnicodeDecodeError (a ValueError, but the point is _clear reads via
    read_regular_text like the sibling readers)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch, "LEDGER_DIR", tmp_path / "data" / "batch")
    path = batch._claim_path(KEY)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xfe")

    batch._clear(KEY, "b-1")
    assert path.exists()


def test_read_regular_text_closes_check_then_open_race_1590(tmp_path):
    """Regression #1590 (Pascal review): the non-blocking read opens
    O_NONBLOCK and checks S_ISREG on the opened fd, so it never blocks
    on a FIFO (and reads regular files normally)."""
    import os

    from engine import cache

    regular = tmp_path / "ok.json"
    regular.write_text('{"content": "x"}', encoding="utf-8")
    assert cache.read_regular_text(regular) == '{"content": "x"}'
    fifo = tmp_path / "pipe.json"
    os.mkfifo(fifo)
    alive, _, thread = _call_in_thread(lambda: cache.read_regular_text(fifo))
    if alive:
        try:
            fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            os.close(fd)
        except OSError:
            pass
        thread.join(1.0)
    assert not alive, "read_regular_text blocked on a FIFO"
    assert thread is not None


def test_read_cached_owner_survives_non_utf8_sidecar_3156(tmp_path, monkeypatch):
    """Regression #3156: a corrupt (non-UTF-8) owner sidecar must read as
    "no recorded owner" instead of raising UnicodeDecodeError out of the
    sweep and wedging chat() for that key."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch, "LEDGER_DIR", tmp_path / "data" / "batch")
    owner_path = batch._owner_path(KEY)
    owner_path.parent.mkdir(parents=True, exist_ok=True)
    owner_path.write_bytes(b"https://x/\xff\xfe|slug")

    assert batch._read_cached_owner(KEY) is None
    # Callers already treat None as "no recorded owner": unpinned-only.
    assert batch.cached_owner_allows(KEY, OR, None) is True
    assert batch.cached_owner_allows(KEY, OR, ["OpenAI"]) is False


def test_read_cached_owner_skips_fifo_3156(tmp_path, monkeypatch):
    """Regression #3156: read_text() on a FIFO at owners/<key>.owner blocks
    forever, wedging the chat-entry member sweep. The owner reader must
    skip non-regular entries like the claim readers do (#1590)."""
    import os

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch, "LEDGER_DIR", tmp_path / "data" / "batch")
    owner_path = batch._owner_path(KEY)
    owner_path.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(owner_path)

    alive, box, thread = _call_in_thread(lambda: batch._read_cached_owner(KEY))
    if alive:
        # Unblock the base implementation so the test process can exit.
        try:
            fd = os.open(owner_path, os.O_WRONLY | os.O_NONBLOCK)
            os.close(fd)
        except OSError:
            pass
        thread.join(1.0)
    assert not alive, "FIFO at the owner sidecar blocked _read_cached_owner forever"
    assert box.get("value") is None


def _completed_body(body):
    return {
        "results": [
            {
                "custom_id": KEY,
                "error": None,
                "response": {"status_code": 200, "body": body},
            }
        ]
    }


@pytest.mark.parametrize(
    "body",
    [
        "not a body",
        {},
        {"choices": "x"},
        {"choices": ["x"]},
        {"choices": [{"finish_reason": "stop", "message": "x"}]},
        {"choices": [{"message": {"content": 123}}]},
        {"choices": [{"message": {"content": ["a"]}}]},
        {"choices": [{"message": None}]},
    ],
)
def test_extract_refuses_a_malformed_result(body):
    with pytest.raises(batch.BatchRequestError):
        batch._extract(_completed_body(body), "b-1", KEY)


def test_extract_huge_int_error_raises_batch_request_error():
    """#1899: formatting the provider error must never raise a raw
    ValueError out of _extract — a >int-max-str-digits error value is
    still the documented BatchRequestError."""
    import sys

    huge = 10 ** (sys.get_int_max_str_digits() + 1)
    with pytest.raises(batch.BatchRequestError, match="request failed"):
        batch._extract({"results": [{"custom_id": KEY, "error": huge}]}, "b-1", KEY)
    # Control: an ordinary string error stays verbatim.
    with pytest.raises(batch.BatchRequestError, match="request failed: boom"):
        batch._extract({"results": [{"custom_id": KEY, "error": "boom"}]}, "b-1", KEY)


def test_extract_huge_or_deep_ids_raise_batch_error():
    """#1952: formatting huge-int/deep-container batch_id/custom_id must
    not escape the BatchError family with raw digit-limit ValueError or
    RecursionError."""
    import sys

    huge = 10 ** (sys.get_int_max_str_digits() + 1)
    deep = ["x"]
    for _ in range(3000):
        deep = [deep]
    body = {"results": [{"custom_id": KEY, "error": "boom"}]}
    for bad in (huge, deep):
        with pytest.raises(batch.BatchRequestError, match="request failed"):
            batch._extract(body, bad, KEY)
        with pytest.raises(batch.BatchError, match="has no result"):
            batch._extract({}, "b-1", bad)
        with pytest.raises(batch.BatchError, match="has no result"):
            batch._extract({}, bad, bad)


def test_extract_refuses_a_malformed_response_object():
    body = {"results": [{"custom_id": KEY, "response": "x"}]}
    with pytest.raises(batch.BatchRequestError, match="malformed response body"):
        batch._extract(body, "b-1", KEY)


def test_extract_returns_text_and_rejects_an_empty_string_1536():
    assert (
        batch._extract(
            _completed_body({"choices": [{"message": {"content": "hi"}}]}), "b-1", KEY
        )
        == "hi"
    )
    with pytest.raises(batch.BatchError) as exc:
        batch._extract(
            _completed_body({"choices": [{"message": {"content": ""}}]}), "b-1", KEY
        )
    assert not isinstance(exc.value, batch.BatchRequestError)
    assert "empty content" in str(exc.value)
    # #1536 review: whitespace-only content must be refused too — it
    # parses as no findings and would pin the same false-clean "".
    for blank in ("\n", "   ", "\n\t \n"):
        with pytest.raises(batch.BatchError) as exc:
            batch._extract(
                _completed_body({"choices": [{"message": {"content": blank}}]}),
                "b-1",
                KEY,
            )
        assert not isinstance(exc.value, batch.BatchRequestError)
        assert "empty content" in str(exc.value)


@pytest.mark.parametrize("results", [123, True, "wrong", {"custom_id": KEY}])
def test_extract_keeps_claim_for_malformed_results_container(results):
    with pytest.raises(batch.BatchError) as exc:
        batch._extract({"results": results}, "b-1", KEY)
    assert not isinstance(exc.value, batch.BatchRequestError)


def test_reconcile_continues_past_malformed_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bad_key, good_key = "a" * 40, "b" * 40
    bad_claim = _claim_file(tmp_path, bad_key, "bad")
    good_claim = _claim_file(tmp_path, good_key, "good")
    _install(
        monkeypatch,
        [
            (200, {"data": {"status": "completed", "results": 123}}),
            _completed(good_key, "good answer"),
        ],
    )
    assert batch.reconcile(OR, "k") == [good_key]
    assert bad_claim.exists()
    assert not good_claim.exists()
    assert cache.read(good_key) == "good answer"


@pytest.mark.parametrize(
    ("model", "request_body"),
    [
        (None, BODY),
        ("m/x", {"messages": [{"role": "user", "content": {"not JSON"}}]}),
    ],
    ids=["invalid-model", "non-json-body"],
)
def test_invalid_batch_request_does_not_reserve_key(
    tmp_path, monkeypatch, model, request_body
):
    monkeypatch.chdir(tmp_path)

    def no_transport(*args, **kwargs):
        pytest.fail("an invalid request must not reach the transport")

    monkeypatch.setattr(batch.providers, "open_no_redirect", no_transport)
    with pytest.raises((AttributeError, TypeError, batch.BatchError)):
        batch.call(OR, "test-key", model, KEY, request_body)

    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()
    fake = _install(monkeypatch, [_submitted(), _completed(KEY)])
    assert batch.call(OR, "test-key", "m/x", KEY, BODY) == "batch-answer"
    assert [method for method, _, _ in fake.calls] == ["POST", "GET"]


def test_main_rejects_args_before_reconciling_1857(monkeypatch, capsys):
    """Regression #1857: --help prints usage (exit 0) and any other
    flag is a usage error (exit 2), instead of running a reconcile."""

    class _Boom:
        @staticmethod
        def from_env():
            raise AssertionError("settings must not load for argv errors")

    monkeypatch.setattr(batch, "Settings", _Boom)  # type: ignore[misc]
    for argv, code in ((["--help"], 0), (["--bogus"], 2)):
        with pytest.raises(SystemExit) as exc:
            batch.main(argv)
        assert exc.value.code == code, argv
    assert "usage" in capsys.readouterr().out.lower()


@pytest.mark.parametrize(
    "raw",
    [
        "[" * 5000 + "]" * 5000,  # RecursionError on json.loads
        "1" + "0" * 5000,  # huge int -> ValueError
        "{not json",
        "[1, 2, 3]",
        '"x"',
        "42",
        "null",
    ],
    ids=["deep", "huge-int", "invalid", "list", "string", "int", "null"],
)
def test_read_claim_corrupt_files_degrade_to_none_1292(tmp_path, monkeypatch, raw):
    """Regression #1292: corrupt claim files (deep nesting, huge ints,
    non-dict JSON) must read as 'no claim', never raise into call()."""
    monkeypatch.chdir(tmp_path)
    key = "a" * 40
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{key}.json").write_text(raw)
    assert not isinstance(batch._read_claim(key), dict)


def test_reconcile_skips_deep_and_non_dict_claim_files_1292(
    tmp_path, monkeypatch, caplog
):
    """Regression #1292: one non-dict or deeply nested claim file must
    not abort the whole reconcile pass; later valid claims still file."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    list_path = d / f"{'1' * 40}.json"
    deep_path = d / f"{'2' * 40}.json"
    good_key = "b" * 40
    list_path.write_text("[1, 2, 3]")
    deep_path.write_text("[" * 5000 + "]" * 5000)
    good_claim = _claim_file(tmp_path, good_key, "good")
    _install(monkeypatch, [_completed(good_key, "good answer")])
    with caplog.at_level("WARNING", logger="engine.batch"):
        assert batch.reconcile(OR, "k") == [good_key]
    assert list_path.exists() and deep_path.exists()
    assert not good_claim.exists()
    assert cache.read(good_key) == "good answer"


@pytest.mark.parametrize(
    "raw",
    [
        b"{not json",
        ("[" * 5000 + "]" * 5000).encode(),
        ("1" + "0" * 5000).encode(),
    ],
    ids=["invalid", "deep", "huge-int"],
)
def test_http_malformed_success_body_returns_status_none_1292(monkeypatch, raw):
    """Regression #1292: a 2xx body that is invalid JSON, deeply nested or
    holds a huge int degrades to (status, None) like the error path
    instead of raising raw JSONDecodeError/RecursionError/ValueError."""
    monkeypatch.setattr(
        batch.providers,
        "open_no_redirect",
        lambda req, timeout=None: _BoundedResp(raw, status=200),
    )
    assert batch._http("GET", OR, "k", "/batches/b-1") == (200, None)


@pytest.mark.parametrize("bad_pin", [[None], [1], [True], [{"p": 1}], ("ok", 2)])
def test_call_rejects_non_str_provider_only_elements(tmp_path, monkeypatch, bad_pin):
    """Regression #2331: non-str elements in provider_only must fail with a
    named TypeError at the boundary instead of crashing inside str.join."""
    monkeypatch.chdir(tmp_path)

    def no_transport(*args, **kwargs):
        pytest.fail("invalid provider_only must not reach the transport")

    monkeypatch.setattr(batch.providers, "open_no_redirect", no_transport)
    with pytest.raises(TypeError, match="provider_only elements must be strings"):
        batch.call(OR, "test-key", "m/x", KEY, BODY, provider_only=bad_pin)
    assert not (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


def test_call_and_reconcile_proceed_past_corrupt_cache_entry_1291(
    tmp_path, monkeypatch
):
    """Regression #1291: a deep/huge-int corrupt cache entry for the key
    must be treated as a miss so batch.call() re-answers and reconcile
    files a completed answer instead of crashing on cache.read."""
    monkeypatch.chdir(tmp_path)
    cache.cache_dir().mkdir(parents=True, exist_ok=True)
    corrupt = "[" * 5000 + "]" * 5000
    (cache.cache_dir() / f"{KEY}.json").write_text(corrupt)
    _install(monkeypatch, [_submitted("b-1291"), _completed(KEY, "fresh-answer")])
    out = batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert out == "fresh-answer"
    assert cache.read(KEY) == "fresh-answer"

    good_key = "c" * 40
    (cache.cache_dir() / f"{good_key}.json").write_text(
        '{"content": ' + "9" * 5000 + "}"
    )
    claim = _claim_file(tmp_path, good_key, "good")
    _install(monkeypatch, [_completed(good_key, "reconciled")])
    assert batch.reconcile(OR, "k") == [good_key]
    assert not claim.exists()
    assert cache.read(good_key) == "reconciled"


def test_poll_oversized_success_body_fails_fast_1497(tmp_path, monkeypatch):
    """Regression #1497: a >cap success body raised a plain ValueError
    that poll treated as a transient blip, re-downloading it for the
    whole wait budget. It now fails the route with BatchError on the
    first oversized read."""
    monkeypatch.chdir(tmp_path)
    _claim_file(tmp_path, KEY, "b-1497")
    monkeypatch.setattr(batch, "_MAX_BODY_BYTES", 256)
    payload = b'{"data": {"status": "completed", "pad": "' + b"x" * 1024 + b'"}}'
    reads = {"n": 0}

    def fake_open(req, timeout=None):
        reads["n"] += 1
        return _BoundedResp(payload)

    clock = {"t": 0.0}

    def fake_monotonic():
        clock["t"] += 1000.0
        return clock["t"]

    sleeps = []
    monkeypatch.setattr(batch.providers, "open_no_redirect", fake_open)
    monkeypatch.setattr(batch.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(batch.time, "sleep", lambda s: sleeps.append(s))
    with pytest.raises(batch.BatchError, match="size cap|exceeds"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=1800)
    assert reads["n"] == 1  # no re-download loop
    assert sleeps == []


def test_create_claim_o_excl_rejects_second_claim_1427(tmp_path, monkeypatch):
    """Regression #1427: dropping O_EXCL let a second _create_claim
    overwrite the first claim and return True, breaking the
    never-two-submissions invariant."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)

    assert batch._create_claim("k-excl", "owner-a") is True
    claim = d / "k-excl.json"
    original = claim.read_text()
    assert json.loads(original)["owner"] == "owner-a"

    # A racing second claimant must stand down and not overwrite.
    assert batch._create_claim("k-excl", "owner-b") is False
    assert claim.read_text() == original


def test_concurrent_claim_creation_allows_only_one_owner_1309(tmp_path, monkeypatch):
    """Concurrent chat() passes (#1309) racing for the same batch key
    must not both submit: O_EXCL lets exactly one claim win."""
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.chdir(tmp_path)

    def claim(_):
        return batch._create_claim(KEY, owner=batch._owner_identity(OR, None))

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(claim, range(16)))
    assert sum(results) == 1
    claim_path = tmp_path / "data" / "batch" / f"{KEY}.json"
    assert claim_path.exists()
    data = json.loads(claim_path.read_text())
    assert data["custom_id"] == KEY
    assert data["owner"] == f"{OR}|"


def test_reconcile_uses_claim_filename_not_internal_custom_id_424(
    tmp_path, monkeypatch
):
    """Regression #424: a claim file whose internal custom_id differs from
    its stem must be treated as corrupt (skipped), never used to clear or
    file another key's claim."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True)
    # A real custom_id is the 40-hex cache key (#1296: cache.write raises
    # for anything else), so the mismatched-stem claim keeps a valid key.
    key = "f" * 40
    bad = d / "abc.json"
    bad.write_text(json.dumps({"custom_id": key, "batch_id": "b1", "created_at": 0}))
    good = d / f"{key}.json"
    good.write_text(
        json.dumps({"custom_id": key, "batch_id": "b-LEGIT", "created_at": 0})
    )
    fake = _install(monkeypatch, [_completed(key, "ANSWER")])
    assert batch.reconcile(OR, "k") == [key]
    assert bad.exists()
    assert not good.exists()
    assert cache.read(key) == "ANSWER"
    assert fake.calls == [("GET", "/batches/b-LEGIT", None)]


def test_reconcile_mismatched_claim_is_skipped_without_polling_424(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True)
    key = "f" * 40
    bad = d / "abc.json"
    bad.write_text(json.dumps({"custom_id": key, "batch_id": "b1", "created_at": 0}))
    fake = _install(monkeypatch, [])
    assert batch.reconcile(OR, "k") == []
    assert bad.exists()
    assert cache.read(key) is None
    assert fake.calls == []


def test_reconcile_skips_claim_with_non_cache_key_stem_1296(tmp_path, monkeypatch):
    """Regression #1296/#424 interaction: cache.write raises for a key
    that is not the 40-hex sha1 shape, so a corrupt claim file whose stem
    is not a cache key (matched by its own custom_id) must be skipped
    instead of crashing the reconcile sweep for every later claim."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True)
    bad = d / "notakey.json"
    bad.write_text(
        json.dumps({"custom_id": "notakey", "batch_id": "b1", "created_at": 0})
    )
    key = "e" * 40
    good = d / f"{key}.json"
    good.write_text(
        json.dumps({"custom_id": key, "batch_id": "b-GOOD", "created_at": 0})
    )
    fake = _install(monkeypatch, [_completed(key, "ANSWER")])
    assert batch.reconcile(OR, "k") == [key]
    assert bad.exists()
    assert cache.read(key) == "ANSWER"
    assert fake.calls == [("GET", "/batches/b-GOOD", None)]


def test_stale_clear_never_deletes_a_fresh_claim_637(tmp_path, monkeypatch):
    """Regression #637: a stale reconcile poll must not unlink a claim
    another caller re-created for the same key in the meantime (that
    would let the next call() POST a second billed batch)."""
    import json as _json

    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True)
    key = "a" * 40
    claim = d / f"{key}.json"
    claim.write_text(_json.dumps({"custom_id": key, "batch_id": "b2", "created_at": 0}))
    # A stale caller that polled b1 must not clear b2's claim.
    batch._clear(key, "b1")
    assert claim.exists()
    assert _json.loads(claim.read_text())["batch_id"] == "b2"
    # The owner of b2 can still clear it.
    batch._clear(key, "b2")
    assert not claim.exists()


def test_reconcile_stale_poll_keeps_fresh_claim_637(tmp_path, monkeypatch):
    """Regression #637 (interleaving): the reconciler polls b1 while
    another caller clears b1 and re-claims the key with b2; b1's answer
    must be filed without deleting b2's live claim."""
    import json as _json

    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True)
    key = "b" * 40
    claim = d / f"{key}.json"
    claim.write_text(_json.dumps({"custom_id": key, "batch_id": "b1", "created_at": 0}))

    state = {}

    def http(method, base_url, api_key, path, body=None):
        state["calls"] = state.get("calls", []) + [(method, path)]
        # Between the reconcile read and its clear, the original caller
        # clears b1 and a second caller re-claims the key with b2.
        claim.write_text(
            _json.dumps({"custom_id": key, "batch_id": "b2", "created_at": 0})
        )
        return _completed(key, "ANSWER")

    monkeypatch.setattr(batch, "_http", http)
    assert batch.reconcile(OR, "k") == [key]
    assert cache.read(key) == "ANSWER"
    # b2's fresh claim survived the stale clear.
    assert claim.exists()
    assert _json.loads(claim.read_text())["batch_id"] == "b2"


def test_fresh_torn_claim_is_a_live_claimant_428(tmp_path, monkeypatch):
    """The winner may be between create and write: stand down, keep its file."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True)
    (d / f"{KEY}.json").write_text("")
    fake = _install(monkeypatch, [])
    assert batch.reconcile(OR, "k") == []
    with pytest.raises(batch.BatchError):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=0)
    assert fake.calls == []
    assert (d / f"{KEY}.json").exists()
