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


def _claim_file(tmp_path, key, batch_id):
    d = tmp_path / "data" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{key}.json"
    p.write_text(json.dumps({"custom_id": key, "batch_id": batch_id, "created_at": 0}))
    return p


KEY = "f" * 40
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
    with pytest.raises(OSError):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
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
    claim = tmp_path / "data" / "batch" / f"{KEY}.json"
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
    _claim_file(tmp_path, KEY, "b-done")
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setenv("REVIEW_CACHE_DIR", str(blocker))
    _install(monkeypatch, [_completed(KEY, "answer-1")])
    assert batch.reconcile(OR, "k") == []
    assert cache.read(KEY) is None
    claim = tmp_path / "data" / "batch" / f"{KEY}.json"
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


@pytest.mark.parametrize("status", [400, 404, 422, 429])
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


def test_purged_results_keep_claim(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_submitted("b-7"), (410, {"error": {"message": "gone"}})])
    with pytest.raises(batch.BatchError, match="410"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
    assert (tmp_path / "data" / "batch" / f"{KEY}.json").exists()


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


def test_submit_202_without_batch_id_refuses_and_keeps_claim(tmp_path, monkeypatch):
    """#895: a 202 response carrying no usable batch id must stop at
    submit — do not poll a None id, and keep the claim so the possibly
    billed batch is never resubmitted (never-two-submissions)."""
    monkeypatch.chdir(tmp_path)
    fake = _install(monkeypatch, [(202, {})])
    with pytest.raises(batch.BatchError, match="without a usable id"):
        batch.call(OR, "k", "m/x:batch", KEY, BODY, wait_s=30)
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
    fake = _install(monkeypatch, [_submitted(), _completed("k1")])
    with pytest.raises(TypeError, match="provider_only"):
        batch.call(
            OR,
            KEY,
            "model-x",
            "k1",
            {"messages": []},
            provider_only="StreamLake",
            wait_s=1,
        )
    assert fake.calls == []  # nothing submitted
    # Control: a real list pin submits verbatim.
    fake2 = _install(monkeypatch, [_submitted(), _completed("k2")])
    out = batch.call(
        OR,
        KEY,
        "model-x",
        "k2",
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


def test_extract_still_returns_text_and_an_empty_string():
    assert (
        batch._extract(
            _completed_body({"choices": [{"message": {"content": "hi"}}]}), "b-1", KEY
        )
        == "hi"
    )
    assert (
        batch._extract(
            _completed_body({"choices": [{"message": {"content": ""}}]}), "b-1", KEY
        )
        == ""
    )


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
