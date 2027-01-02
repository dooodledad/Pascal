import hashlib
import hmac
import json

import pytest

from delivery.store import DeliveryStore
from delivery.webhook import (
    ALLOWED_INSTALLATIONS_ENV,
    APP_SLUG_ENV,
    MAX_BODY_BYTES,
    allowed_installations,
    handle_webhook,
    parse_pascal_command,
)

SECRET = "webhook-secret-for-tests"


def _request(payload, *, delivery="delivery-1", secret=SECRET, event="pull_request"):
    body = json.dumps(payload, separators=(",", ":")).encode()
    signature = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return (
        {
            "X-GitHub-Event": event,
            "X-GitHub-Delivery": delivery,
            "X-Hub-Signature-256": f"sha256={signature}",
        },
        body,
    )


def _payload(action="opened"):
    return {
        "action": action,
        "installation": {"id": 3},
        "repository": {"full_name": "owner/repo"},
        "pull_request": {
            "number": 17,
            "draft": False,
            "head": {"sha": "a" * 40},
        },
    }


def _comment_payload(
    body="@pascal review",
    *,
    number=17,
    user_type="User",
    action="created",
    author_association="OWNER",
):
    return {
        "action": action,
        "installation": {"id": 3},
        "repository": {"full_name": "owner/repo"},
        "issue": {
            "number": number,
            "pull_request": {"url": "https://api.github.com/x/pulls/17"},
        },
        "comment": {
            "id": 555,
            "body": body,
            "user": {"login": "alice", "type": user_type},
            "author_association": author_association,
        },
    }


def test_allowed_installations_env_parsing(monkeypatch):
    monkeypatch.delenv(ALLOWED_INSTALLATIONS_ENV, raising=False)
    assert allowed_installations() is None  # unset = unrestricted
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "  ")
    assert allowed_installations() is None
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "186743631, 192542383")
    assert allowed_installations() == frozenset({186743631, 192542383})
    # A set-but-unusable value must deny everything, never widen access.
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "not-an-id")
    assert allowed_installations() == frozenset()


def test_allowed_installations_rejects_int_spellings(monkeypatch):
    """#1252: int() spellings (1_000, +42, Unicode digits) must not
    silently name a different installation than the one shown."""
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "1_000, 42")
    assert allowed_installations() == frozenset({42})
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "+42, ٠١٢٣")
    assert allowed_installations() == frozenset()
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "9" * 5000)
    assert allowed_installations() == frozenset()


def test_disallowed_installation_is_rejected_before_queueing(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "192542383")
    headers, raw = _request(_payload())  # payload installs as id 3
    assert handle_webhook(headers, raw, SECRET, store) == (
        403,
        {"status": "installation_not_allowed"},
    )
    assert store.claim_next(worker_id="test") is None

    # Comment commands are gated at the same boundary, not just PR events.
    headers, raw = _request(
        _comment_payload(), event="issue_comment", delivery="delivery-cmd"
    )
    assert handle_webhook(headers, raw, SECRET, store) == (
        403,
        {"status": "installation_not_allowed"},
    )
    assert store.pending_commands() == []


def test_unparsable_allowlist_denies_every_delivery(tmp_path, monkeypatch):
    """Fail-closed through the handler, not just the parser: an empty set is
    falsy, so a truthiness test here would allow everything."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "not-an-id")
    headers, raw = _request(_payload())
    assert handle_webhook(headers, raw, SECRET, store) == (
        403,
        {"status": "installation_not_allowed"},
    )
    assert store.claim_next(worker_id="test") is None
    headers, raw = _request(_comment_payload(), event="issue_comment", delivery="d-fc")
    assert handle_webhook(headers, raw, SECRET, store) == (
        403,
        {"status": "installation_not_allowed"},
    )
    assert store.pending_commands() == []


def test_allowed_installation_still_queues(tmp_path, monkeypatch):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, "3")
    headers, raw = _request(_payload())
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "queued"})
    assert store.claim_next(worker_id="test") is not None


def test_webhook_stamps_prompt_version_sentinel_2277(tmp_path, monkeypatch):
    """Regression #2277: webhook intake must stamp the same code
    PROMPT_VERSION sentinel as the worker's internal enqueue paths so
    the (repo, number, head_sha, prompt_version, pass_mode) dedup key
    stays shared; REVIEW_PROMPT_VERSION is resolved by the worker."""
    from engine.prompt import PROMPT_VERSION

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    monkeypatch.setenv("REVIEW_PROMPT_VERSION", "v15")
    headers, raw = _request(_payload())
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "queued"})
    claim = store.claim_next(worker_id="test")
    assert claim is not None
    assert claim.prompt_version == PROMPT_VERSION


def test_issue_comment_review_command_is_queued_for_worker(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(_comment_payload(), event="issue_comment")
    assert handle_webhook(headers, raw, SECRET, store) == (
        202,
        {"status": "command_queued"},
    )
    pending = store.pending_commands()
    assert len(pending) == 1
    assert pending[0]["command"] == "review"
    assert pending[0]["actor"] == "alice"
    assert pending[0]["source_comment_id"] == 555
    # Nothing is enqueued as a review job by the webhook itself.
    assert store.claim_next(worker_id="test") is None


def test_parse_pascal_command_rejects_unicode_line_separator_argument_2459():
    """Pascal review of #2459: \\s matched U+0085/U+2028/U+2029, so an
    argument after a Unicode line break was parsed as if same-line."""
    for brk in ("\u0085", "\u2028", "\u2029"):
        assert parse_pascal_command(f"@pascal explain{brk}2") == ("explain", None)
        assert parse_pascal_command(f"@pascal explain\u00a0{brk}2") == (
            "explain",
            None,
        )


def test_parse_pascal_command_argument_stays_on_command_line():
    r"""Regression #1474: \s separators span newlines, so a comment
    that ends its command line captured the next line's first token
    as the argument ("@pascal explain\nsee above" -> ('explain',
    'see')). Separators are horizontal-only now: the argument is
    captured from the command's own line or not at all. Explicit
    decision: "@pascal explain\n2" (number on the next line) is a
    bare explain — the next-line number is not captured; same-line
    behaviour ("@pascal explain 2") is unchanged."""
    cases = [
        ("@pascal review\n@gh-approve", ("review", None)),
        ("@pascal review\nplease re-review", ("review", None)),
        ("@pascal explain\nsee above", ("explain", None)),
        ("@pascal explain\n2", ("explain", None)),
        # Controls (same-line behaviour byte-identical):
        ("@pascal explain 2", ("explain", "2")),
        ("see @pascal explain 2\nthanks", ("explain", "2")),
        ("@pascal review, now", ("review", None)),
        ("@pascal\treview", ("review", None)),
        ("@pascal explain\t2", ("explain", "2")),
    ]
    for text, expected in cases:
        assert parse_pascal_command(text) == expected, text


def test_parse_pascal_command_accepts_app_slug_mention(monkeypatch):
    """Regression #397: the deployed bot login is ``<app_slug>[bot]``,
    so users nudge it by that name — those mentions must queue a
    command instead of being silently ignored. An explicit slug
    argument wins; with none, the alias resolves from operator
    config (#2242: real payloads carry no ``installation.app_slug``)."""
    monkeypatch.delenv(APP_SLUG_ENV, raising=False)
    slug = "pascal-review"
    cases = [
        ("@Pascal-Review review this PR", ("review", "this")),
        ("@pascal-review review", ("review", None)),
        ("@pascal-review[bot] review", ("review", None)),
        ("@pascal-review[bot] explain 2", ("explain", "2")),
        ("@pascal-review explain\t3", ("explain", "3")),
        # Controls: the plain mention still works beside the alias.
        ("@pascal review", ("review", None)),
        ("@pascal[bot] review", ("review", None)),
        # A different slug (or none) does not alias this deployment.
        ("@pascal-reviewer review", None),
        ("@pascal-reviewing review", None),
        # #1474 horizontal-separator rule holds for the alias too.
        ("@pascal-review explain\n2", ("explain", None)),
    ]
    for text, expected in cases:
        assert parse_pascal_command(text, app_slug=slug) == expected, text
    # Without a payload slug the deployed default login (#2242:
    # pascal-review, the login pascal-lgtm.yml posts as) still aliases.
    assert parse_pascal_command("@pascal-review review") == ("review", None)
    assert parse_pascal_command("@pascal-reviewer review") is None
    # A configured slug replaces the default entirely.
    monkeypatch.setenv(APP_SLUG_ENV, "custom-bot")
    assert parse_pascal_command("@custom-bot[bot] explain 2") == ("explain", "2")
    assert parse_pascal_command("@pascal-review review") is None
    assert parse_pascal_command("@pascal review") == ("review", None)
    # A set-but-malformed configured slug fails closed to plain only.
    monkeypatch.setenv(APP_SLUG_ENV, "bad slug!")
    assert parse_pascal_command("@pascal-review review") is None
    assert parse_pascal_command("@pascal review") == ("review", None)
    monkeypatch.delenv(APP_SLUG_ENV, raising=False)
    # The previous deployment's login works under its own slug.
    assert parse_pascal_command(
        "@pascal-reviewer[bot] review", app_slug="pascal-reviewer"
    ) == ("review", None)


def test_parse_pascal_command_rejects_malformed_app_slug(monkeypatch):
    """The payload slug is validated before it reaches the regex: a
    hostile or malformed slug widens nothing, and the plain mention
    keeps working. (``None`` is not malformed — it means "no payload
    slug" and resolves through config, #2242.)"""
    monkeypatch.delenv(APP_SLUG_ENV, raising=False)
    for slug in [
        "pascal-review|pascal",
        "pascal.*",
        "pascal-review[bot]",
        "a b",
        "-pascal-review",
        "pascal_review",
        "p" * 100,
        "",
        "\u00e9",
        123,
        ["pascal-review"],
    ]:
        assert parse_pascal_command("@pascal-review review", app_slug=slug) is None, (
            slug
        )
        assert parse_pascal_command("@pascal review", app_slug=slug) == (
            "review",
            None,
        ), slug
    # Case/padding normalize into the same valid slug.
    assert parse_pascal_command(
        "@pascal-review review", app_slug=" PASCAL-REVIEW "
    ) == ("review", None)
    # No payload slug at all resolves through config (env unset here,
    # so the deployed default applies, #2242).
    assert parse_pascal_command("@pascal-review review", app_slug=None) == (
        "review",
        None,
    )
    # Non-string comment bodies are untrusted noise, never a crash.
    assert parse_pascal_command(None) is None
    assert parse_pascal_command(b"@pascal review") is None


def test_bot_login_mention_queues_command_through_webhook(tmp_path, monkeypatch):
    """End to end (#397): an ``@pascal-review review`` comment queues
    a command when the payload carries the matching app_slug."""
    monkeypatch.delenv(APP_SLUG_ENV, raising=False)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    payload = _comment_payload(body="@Pascal-Review review this PR")
    payload["installation"]["app_slug"] = "pascal-review"
    headers, raw = _request(payload, event="issue_comment")
    assert handle_webhook(headers, raw, SECRET, store) == (
        202,
        {"status": "command_queued"},
    )
    pending = store.pending_commands()
    assert len(pending) == 1
    assert pending[0]["command"] == "review"


def test_bot_login_mention_queues_on_real_payload_shape(tmp_path, monkeypatch):
    """Regression #2242: real issue_comment payloads carry
    ``installation`` as ``{"id", "node_id"}`` only — no ``app_slug``.
    The bot-login mention must still queue (deployed default), which
    the #397 payload-synthetic test above could not catch."""
    monkeypatch.delenv(APP_SLUG_ENV, raising=False)
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    payload = _comment_payload(body="@pascal-review review")
    payload["installation"] = {"id": 3, "node_id": "MDIzOkludGVncmF0aW9uMQ=="}
    headers, raw = _request(payload, event="issue_comment")
    assert handle_webhook(headers, raw, SECRET, store) == (
        202,
        {"status": "command_queued"},
    )
    pending = store.pending_commands()
    assert len(pending) == 1
    assert pending[0]["command"] == "review"

    # The [bot] login form queues too, on the same payload shape.
    payload = _comment_payload(body="@pascal-review[bot] review")
    payload["installation"] = {"id": 3, "node_id": "MDIzOkludGVncmF0aW9uMQ=="}
    payload["comment"]["id"] = 556
    headers, raw = _request(payload, delivery="d-botform", event="issue_comment")
    assert handle_webhook(headers, raw, SECRET, store) == (
        202,
        {"status": "command_queued"},
    )
    assert len(store.pending_commands()) == 2

    # A malformed configured slug fails closed: bot-login mention
    # ignored, plain mention unaffected.
    monkeypatch.setenv(APP_SLUG_ENV, "bad slug!")
    payload = _comment_payload(body="@pascal-review review")
    payload["installation"] = {"id": 3, "node_id": "MDIzOkludGVncmF0aW9uMQ=="}
    payload["comment"]["id"] = 557
    headers, raw = _request(payload, delivery="d-badenv", event="issue_comment")
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "ignored"})
    assert len(store.pending_commands()) == 2


def test_long_pascal_argument_is_truncated_and_queued_782(tmp_path):
    """Regression #782: a long @pascal explain argument must be truncated
    to the store's 50-char cap and queued (202), not passed through to
    record_command where the cap raises and the webhook 400s, silently
    losing the command. Mutation-verified: not cutting it makes
    handle_webhook return 400 invalid_payload with nothing pending."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    long_arg = "x" * 70
    headers, raw = _request(
        _comment_payload(body=f"@pascal explain {long_arg}"),
        event="issue_comment",
        delivery="delivery-long-arg",
    )
    assert handle_webhook(headers, raw, SECRET, store) == (
        202,
        {"status": "command_queued"},
    )
    pending = store.pending_commands()
    assert len(pending) == 1
    assert pending[0]["command"] == "explain"
    assert pending[0]["argument"] == "x" * 49 + "\u2026"
    assert len(pending[0]["argument"]) == 50


def test_review_comment_explain_command_carries_argument(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    payload = _comment_payload(body="@pascal explain 2")
    payload["pull_request"] = {"number": 17, "head": {"sha": "a" * 40}}
    headers, raw = _request(payload, event="pull_request_review_comment")
    assert handle_webhook(headers, raw, SECRET, store) == (
        202,
        {"status": "command_queued"},
    )
    pending = store.pending_commands()
    assert pending[0]["command"] == "explain"
    assert pending[0]["argument"] == "2"


def test_webhook_non_scalar_action_is_ignored_not_500(tmp_path):
    """Regression #2267: the payload is untrusted JSON, so `action` can be
    a list/dict — set membership hashes it and raises a raw TypeError out
    of the handler (do_POST catches that as a 500). It must answer the
    handler's documented 202 ignored instead."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    payload = _payload(action=["opened"])
    headers, raw = _request(payload)
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "ignored"})

    dict_payload = _payload(action={"action": "opened"})
    headers, raw = _request(dict_payload, delivery="d-dict")
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "ignored"})


def test_comment_commands_ignore_bots_non_prs_and_non_create_actions(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    cases = [
        _comment_payload(user_type="Bot"),  # Pascal must never trigger itself
        _comment_payload(body="just a comment, no command"),
        _comment_payload(action="deleted"),
    ]
    for i, payload in enumerate(cases):
        headers, raw = _request(payload, delivery=f"d-{i}", event="issue_comment")
        assert handle_webhook(headers, raw, SECRET, store) == (
            202,
            {"status": "ignored"},
        )
    non_pr = _comment_payload()
    del non_pr["issue"]["pull_request"]
    headers, raw = _request(non_pr, delivery="d-nonpr", event="issue_comment")
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "ignored"})
    assert store.pending_commands() == []


def test_edited_comment_command_is_queued_once(tmp_path):
    """#1900: a @pascal command added/fixed by editing a comment queues
    exactly one command; a second edit of the same comment queues none."""
    for event in ("issue_comment", "pull_request_review_comment"):
        store = DeliveryStore(tmp_path / f"{event}.sqlite3")
        payload = _comment_payload(action="edited")
        payload["pull_request"] = {"number": 17, "head": {"sha": "a" * 40}}
        headers, raw = _request(payload, delivery=f"d-{event}-1", event=event)
        assert handle_webhook(headers, raw, SECRET, store) == (
            202,
            {"status": "command_queued"},
        )
        headers, raw = _request(payload, delivery=f"d-{event}-2", event=event)
        assert handle_webhook(headers, raw, SECRET, store) == (
            202,
            {"status": "command_queued"},
        )
        assert len(store.pending_commands()) == 1


def test_comment_command_requires_valid_signature(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(_comment_payload(), event="issue_comment", secret="wrong")
    assert handle_webhook(headers, raw, SECRET, store) == (
        401,
        {"status": "invalid_signature"},
    )
    assert store.pending_commands() == []


def test_invalid_signature_is_rejected_before_json_parsing(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    status, body = handle_webhook(
        {
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d",
            "X-Hub-Signature-256": "sha256=" + "0" * 64,
        },
        b"{not json",
        SECRET,
        store,
    )

    assert status == 401
    assert body["status"] == "invalid_signature"
    assert store.claim_next(worker_id="test") is None


def test_valid_pull_request_is_queued_once_and_bound_to_head(tmp_path, caplog):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(_payload())
    import logging

    with caplog.at_level(logging.INFO, logger="delivery.webhook"):
        first = handle_webhook(headers, raw, SECRET, store)
        duplicate = handle_webhook(headers, raw, SECRET, store)

    assert first == (202, {"status": "queued"})
    assert duplicate == (202, {"status": "duplicate"})
    claim = store.claim_next(worker_id="test")
    assert (claim.repo, claim.number, claim.head_sha) == ("owner/repo", 17, "a" * 40)
    # Both the queued and duplicate outcomes are logged with the delivery id so
    # a GitHub delivery can be traced to the server's decision.
    assert "queued job=" in caplog.text
    assert "duplicate (already queued)" in caplog.text
    assert "delivery-1" in caplog.text


def test_webhook_rejects_reserved_delivery_prefixes_2234(tmp_path):
    """Regression #2234: X-GitHub-Delivery is caller-controlled and not
    covered by the body HMAC; it must not impersonate internal
    reconcile:/command:/takeover:/redo: delivery ids."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    for prefix in ("reconcile:", "command:", "takeover:", "redo:"):
        headers, raw = _request(_payload(), delivery=prefix + "spoofed")
        assert handle_webhook(headers, raw, SECRET, store) == (
            400,
            {"status": "invalid_delivery_id"},
        )
    assert store.claim_next(worker_id="test") is None


def test_unsupported_action_and_draft_are_accepted_without_queueing(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(_payload("closed"))
    status, body = handle_webhook(headers, raw, SECRET, store)
    assert (status, body) == (202, {"status": "ignored"})

    draft = _payload("opened")
    draft["pull_request"]["draft"] = True
    headers, raw = _request(draft, delivery="delivery-2")
    status, body = handle_webhook(headers, raw, SECRET, store)
    assert (status, body) == (202, {"status": "ignored"})
    assert store.claim_next(worker_id="test") is None


def test_ready_for_review_requeues_blocked_same_head_job_1304(tmp_path):
    """Regression #1304: a PR queued while draft (or before it was
    closed) and blocked when the worker reached it must be reviewable
    again when GitHub delivers ready_for_review/reopened for the same
    head — no new commit is needed."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(_payload("opened"), delivery="delivery-open")
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "queued"})
    claim = store.claim_next(worker_id="w")
    assert claim is not None
    assert store.finish(claim.job_id, claim.lease_token, state="blocked") is True

    headers, raw = _request(_payload("ready_for_review"), delivery="delivery-ready")
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "duplicate"})
    claim2 = store.claim_next(worker_id="w")
    assert claim2 is not None and claim2.job_id == claim.job_id
    assert claim2.attempt == 1


def test_oversized_body_is_rejected_before_signature_check(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    status, body = handle_webhook({}, b"x" * (MAX_BODY_BYTES + 1), SECRET, store)

    assert status == 413
    assert body["status"] == "body_too_large"
    assert store.claim_next(worker_id="test") is None


def test_valid_signature_with_malformed_json_is_bad_request(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    raw = b"{not json"
    signature = hmac.new(SECRET.encode(), raw, hashlib.sha256).hexdigest()
    status, body = handle_webhook(
        {
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d",
            "X-Hub-Signature-256": f"sha256={signature}",
        },
        raw,
        SECRET,
        store,
    )

    assert status == 400
    assert body["status"] == "invalid_json"


def test_valid_signature_with_deep_json_or_huge_int_is_bad_request_1288(
    tmp_path, monkeypatch
):
    """Regression #1288: RecursionError from deeply nested JSON and
    ValueError from an over-long integer are invalid_json 400s, not 500s.

    CPython 3.12.16+ decodes deep nesting iteratively, so the RecursionError
    shape is injected (as in the GitLab twin test); the huge-int shape is
    exercised for real under the minimum digit limit.
    """
    import sys

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    old_limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(640)
    try:
        raw = b'{"n": ' + b"9" * 5000 + b"}"
        signature = hmac.new(SECRET.encode(), raw, hashlib.sha256).hexdigest()
        status, body = handle_webhook(
            {
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "d-1288-int",
                "X-Hub-Signature-256": f"sha256={signature}",
            },
            raw,
            SECRET,
            store,
        )
        assert status == 400
        assert body["status"] == "invalid_json"
    finally:
        sys.set_int_max_str_digits(old_limit)

    def raise_recursion(*args, **kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(json, "loads", raise_recursion)
    raw = b"[" * 5000 + b"]" * 5000
    signature = hmac.new(SECRET.encode(), raw, hashlib.sha256).hexdigest()
    status, body = handle_webhook(
        {
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d-1288-deep",
            "X-Hub-Signature-256": f"sha256={signature}",
        },
        raw,
        SECRET,
        store,
    )
    assert status == 400
    assert body["status"] == "invalid_json"


@pytest.mark.parametrize("bad_id", [None, "oops", 0, -5, True, 1.5, [555]])
def test_comment_command_rejects_invalid_source_comment_id_517(tmp_path, bad_id):
    """Regression #517: an invalid comment.id was silently converted to
    None, which disables record_command's ON CONFLICT dedupe — a
    redelivery after a crash-before-response queued the same command
    twice. Invalid ids must be a strict 400 like the number/installation."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    payload = _comment_payload()
    if bad_id is None:
        payload["comment"].pop("id", None)
    else:
        payload["comment"]["id"] = bad_id
    for delivery in ("dup-1", "dup-2"):
        headers, raw = _request(payload, delivery=delivery, event="issue_comment")
        status, body = handle_webhook(headers, raw, SECRET, store)
        assert status == 400, (bad_id, status, body)
        assert body == {"status": "invalid_payload"}
    assert store.pending_commands() == []


def test_base_branch_edit_queues_fresh_review_1226(tmp_path):
    """Regression #1226: an edited event changing the base branch must
    queue a new review for the same head; title-only edits stay ignored."""
    import sqlite3

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(_payload("opened"), delivery="d-open")
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "queued"})

    base_payload = _payload("edited")
    base_payload["changes"] = {"base": {"ref": {"from": "release"}}}
    headers, raw = _request(base_payload, delivery="d-base")
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "queued"})
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM review_jobs").fetchone()[0] == 2
        rows = conn.execute(
            "SELECT state, received_at FROM review_jobs ORDER BY rowid"
        ).fetchall()
    # The edited event spawned a distinct incarnation (stamped
    # received_at) while the original opened row is untouched; the
    # worker re-fetches the PR by head, so this re-reviews the new diff.
    assert rows[0][0] == "queued"
    assert rows[1][0] == "queued"
    assert rows[1][1] is not None
    assert rows[1][1] != rows[0][1]

    title_payload = _payload("edited")
    title_payload["changes"] = {"title": {"from": "old"}}
    headers, raw = _request(title_payload, delivery="d-title")
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "ignored"})
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM review_jobs").fetchone()[0] == 2


def test_repeated_base_branch_edits_queue_distinct_incarnations_1226(tmp_path):
    """Regression #1226 review: the constant incarnation stamp does not
    collapse repeated base edits — the partial head-key unique index only
    covers received_at IS NULL, so each edit inserts its own queued row
    and every incarnation is claimable (no ramp)."""
    import sqlite3

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(_payload("opened"), delivery="d-open")
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "queued"})
    for i in range(2, 5):
        base_payload = _payload("edited")
        base_payload["changes"] = {"base": {"ref": {"from": "release"}}}
        headers, raw = _request(base_payload, delivery=f"d-base-{i}")
        assert handle_webhook(headers, raw, SECRET, store) == (
            202,
            {"status": "queued"},
        )
    with sqlite3.connect(store.path) as conn:
        rows = conn.execute(
            "SELECT job_id, state, received_at FROM review_jobs ORDER BY rowid"
        ).fetchall()
    assert len(rows) == 4
    assert len({r[0] for r in rows}) == 4
    assert all(r[1] == "queued" for r in rows)
    claims = [store.claim_next(worker_id="w") for _ in range(5)]
    assert sum(1 for c in claims if c is not None) == 4


def test_overlong_command_argument_never_becomes_another_number_1445(tmp_path):
    """Regression #1445: an over-long argument was truncated to 50 chars
    before validation, mutating the requested finding number (e.g. a
    61-char token for #2 became #0). The cut must not read as a number,
    while a 50-char argument still queues intact."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def post(argument, comment_id):
        payload = _comment_payload(body=f"@pascal explain {argument}", number=17)
        payload["comment"]["id"] = comment_id
        headers, raw = _request(
            payload, delivery=f"arg-{comment_id}", event="issue_comment"
        )
        return handle_webhook(headers, raw, SECRET, store)

    assert post("0" * 60 + "2", 901) == (202, {"status": "command_queued"})
    ok_arg = "0" * 49 + "2"
    assert post(ok_arg, 903) == (202, {"status": "command_queued"})
    pending = store.pending_commands()
    assert [cmd["argument"] for cmd in pending] == ["0" * 49 + "\u2026", ok_arg]
    assert not pending[0]["argument"].isdecimal()


def test_empty_command_argument_still_normalized_to_none_1445(tmp_path):
    """Regression #1445 (Pascal review): dropping the slice must not drop
    the empty-argument -> None normalization; a bare `@pascal explain`
    still stores a NULL argument, not ""."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    payload = _comment_payload(body="@pascal explain", number=17)
    payload["comment"]["id"] = 950
    headers, raw = _request(payload, delivery="arg-empty", event="issue_comment")
    assert handle_webhook(headers, raw, SECRET, store) == (
        202,
        {"status": "command_queued"},
    )
    pending = store.pending_commands()
    assert len(pending) == 1
    assert pending[0]["argument"] is None


def test_webhook_ignore_paths_without_delivery_id_are_ignored_847(tmp_path):
    """Regression #847: the GitHub delivery-id check sat above the
    action/draft/comment ignore paths, so ignored payloads without an
    X-GitHub-Delivery header returned 400 missing_delivery_id while
    GitLab (#806) returned 202 ignored. Ignore paths must win even
    without the header; only a queueable delivery still refuses 400."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def send(payload, *, event="pull_request", delivery=None):
        headers, raw = _request(payload, event=event)
        if delivery is None:
            headers.pop("X-GitHub-Delivery", None)
        else:
            headers["X-GitHub-Delivery"] = delivery
        return handle_webhook(headers, raw, SECRET, store)

    # Non-queueable actions and drafts are ignored without the header.
    assert send(_payload("closed")) == (202, {"status": "ignored"})
    draft = _payload("opened")
    draft["pull_request"]["draft"] = True
    assert send(draft) == (202, {"status": "ignored"})

    # Comment ignore paths (wrong action, bot author, non-command body).
    deleted = _comment_payload(action="deleted")
    assert send(deleted, event="issue_comment") == (202, {"status": "ignored"})
    bot = _comment_payload()
    bot["comment"]["user"] = {"login": "pascal-review[bot]", "type": "Bot"}
    assert send(bot, event="issue_comment") == (202, {"status": "ignored"})
    chat = _comment_payload(body="thanks!")
    assert send(chat, event="issue_comment") == (202, {"status": "ignored"})

    # Queueable PR/comment payloads still refuse a missing delivery id.
    assert send(_payload()) == (400, {"status": "missing_delivery_id"})
    assert send(_comment_payload(), event="issue_comment") == (
        400,
        {"status": "missing_delivery_id"},
    )

    # Reserved prefixes are still refused on queueable deliveries.
    assert send(_payload(), delivery="reconcile:spoofed") == (
        400,
        {"status": "invalid_delivery_id"},
    )
    assert send(
        _comment_payload(), event="issue_comment", delivery="command:spoofed"
    ) == (400, {"status": "invalid_delivery_id"})

    # And a well-formed queueable delivery still queues exactly once.
    assert send(_payload(), delivery="d-847") == (202, {"status": "queued"})
    assert send(_payload(), delivery="d-847") == (202, {"status": "duplicate"})
    assert send(_comment_payload(), event="issue_comment", delivery="d-847-cmd") == (
        202,
        {"status": "command_queued"},
    )
    assert store.claim_next(worker_id="w") is not None


def test_whitespace_delivery_id_is_rejected_1565(tmp_path):
    """Regression #1565: a whitespace-only X-GitHub-Delivery id passed the
    missing-id check and collided on the store dedupe key, dropping distinct
    signed deliveries with 409 delivery_conflict. It must be 400
    missing_delivery_id instead."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(_payload(), delivery="   ")
    assert handle_webhook(headers, raw, SECRET, store) == (
        400,
        {"status": "missing_delivery_id"},
    )
    assert store.claim_next(worker_id="test") is None


def test_reused_delivery_id_with_different_signed_payload_conflicts(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(_payload())
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "queued"})

    changed = _payload()
    changed["pull_request"]["number"] = 18
    headers, raw = _request(changed)
    assert handle_webhook(headers, raw, SECRET, store) == (
        409,
        {"status": "delivery_conflict"},
    )


def test_lone_surrogate_secret_returns_401_not_raise_1315(tmp_path):
    """Regression #1315: a configured secret with a lone surrogate
    (surrogateescape env decoding) made secret.encode('utf-8') raise
    UnicodeEncodeError on every delivery, turning into a 500 through the
    server. It must be a structured 401 invalid_signature."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers = {
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": "surrogate-1315",
        "X-Hub-Signature-256": "sha256=" + "0" * 64,
    }
    assert handle_webhook(headers, b"{}", "\udcffsecret", store) == (
        401,
        {"status": "invalid_signature"},
    )
    assert store.claim_next(worker_id="w") is None


def test_comment_command_ignores_malformed_user_shapes(tmp_path):
    """Regression #703: the self-command guard must default-deny.
    A missing/non-dict user, a missing or unrecognized type, or a
    lowercase 'bot' must be ignored — never queued as a command
    (with actor=None)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def with_user(user):
        payload = _comment_payload()
        payload["comment"]["user"] = user
        return payload

    cases = [
        with_user(None),
        with_user({}),
        with_user({"login": "alice"}),
        with_user({"login": "alice", "type": "bot"}),
        with_user({"login": "alice", "type": "Robot"}),
        with_user("whoever"),
    ]
    for i, payload in enumerate(cases):
        headers, raw = _request(payload, delivery=f"shape-{i}", event="issue_comment")
        assert handle_webhook(headers, raw, SECRET, store) == (
            202,
            {"status": "ignored"},
        ), payload["comment"]["user"]
    assert store.pending_commands() == []

    # Control: a well-shaped human user still queues.
    headers, raw = _request(
        _comment_payload(), delivery="shape-ok", event="issue_comment"
    )
    assert handle_webhook(headers, raw, SECRET, store) == (
        202,
        {"status": "command_queued"},
    )
    assert len(store.pending_commands()) == 1


def test_comment_command_requires_trusted_author_association(tmp_path):
    """Regression #1919: any GitHub user who can comment could queue
    @pascal review and resurrect dead-lettered jobs with a fresh spend
    budget. The payload's author_association must be OWNER/MEMBER/
    COLLABORATOR; NONE, FIRST_TIME_CONTRIBUTOR, missing or non-string
    associations are ignored."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    untrusted = [
        "NONE",
        "FIRST_TIME_CONTRIBUTOR",
        "FIRST_TIMER",
        "MANNEQUIN",
        "none",
        "",
        None,
        ["OWNER"],
        123,
    ]
    for i, assoc in enumerate(untrusted):
        payload = _comment_payload(author_association=assoc)
        headers, raw = _request(
            payload, delivery=f"assoc-bad-{i}", event="issue_comment"
        )
        assert handle_webhook(headers, raw, SECRET, store) == (
            202,
            {"status": "ignored"},
        ), assoc
        payload.pop("pull_request", None)
    # Missing key entirely.
    payload = _comment_payload()
    del payload["comment"]["author_association"]
    headers, raw = _request(payload, delivery="assoc-missing", event="issue_comment")
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "ignored"})
    assert store.pending_commands() == []

    for i, assoc in enumerate(["OWNER", "MEMBER", "COLLABORATOR"]):
        store = DeliveryStore(tmp_path / f"trusted-{i}.sqlite3")
        payload = _comment_payload(author_association=assoc)
        headers, raw = _request(
            payload, delivery=f"assoc-ok-{i}", event="issue_comment"
        )
        assert handle_webhook(headers, raw, SECRET, store) == (
            202,
            {"status": "command_queued"},
        ), assoc
        assert len(store.pending_commands()) == 1


def test_webhook_logs_sanitize_untrusted_headers_486(tmp_path, caplog):
    """Regression #486: pre-signature rejection logs delivery_id/event
    with %s; raw CRLF/ANSI in those headers must not inject control chars
    (forged log lines or terminal escapes) into operator logs."""
    import logging

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers = {
        "X-GitHub-Event": "pull_request\x1b[2K2027-01-01 FAKE INFO event",
        "X-GitHub-Delivery": "abc\x1b[31mRED-ALERT\x1b[0m\x85FAKE delivery",
        "X-Hub-Signature-256": "sha256=bad",
    }
    with caplog.at_level(logging.WARNING, logger="delivery.webhook"):
        code, _ = handle_webhook(headers, b"{}", SECRET, store)
    assert code == 401
    msgs = [
        r.getMessage() for r in caplog.records if "invalid_signature" in r.getMessage()
    ]
    assert msgs
    msg = msgs[-1]
    for ch in ("\r", "\n", "\x1b", "\x85"):
        assert ch not in msg
    assert "RED-ALERT" in msg and "FAKE" in msg

    # #1412: a line break is refused before anything is logged about it.
    caplog.clear()
    headers["X-GitHub-Event"] = "pull_request\r\nFAKE INFO event"
    with caplog.at_level(logging.WARNING, logger="delivery.webhook"):
        code, _ = handle_webhook(headers, b"{}", SECRET, store)
    assert code == 400
    assert "FAKE" not in caplog.text


def test_comment_event_ignores_missing_or_nondict_comment(tmp_path):
    """Regression #954: the `isinstance(comment, dict)` guard in
    _handle_comment_event is load-bearing — deleting it crashes
    (AttributeError on 'NoneType') on a signed payload whose `comment`
    key is absent. Missing/non-dict comments must return 202 ignored."""
    store = DeliveryStore(tmp_path / "q.db")
    base = _comment_payload()
    variants = []
    no_comment = dict(base)
    del no_comment["comment"]
    variants.append(no_comment)
    for bad in (None, "text", 123, ["x"]):
        v = dict(base)
        v["comment"] = bad
        variants.append(v)
    for payload in variants:
        headers, raw = _request(payload, event="issue_comment")
        assert handle_webhook(headers, raw, SECRET, store) == (
            202,
            {"status": "ignored"},
        )


def test_pull_request_store_error_returns_503_queue_unavailable(tmp_path, monkeypatch):
    """Regression #953: the `except sqlite3.Error -> 503 queue_unavailable`
    branch on the PR path is load-bearing — deleting it lets the store
    error escape the handler (GitHub then sees a dropped connection
    instead of a retryable 503)."""
    import sqlite3

    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "enqueue_review", boom)
    headers, raw = _request(_payload())
    assert handle_webhook(headers, raw, SECRET, store) == (
        503,
        {"status": "queue_unavailable"},
    )


def test_non_bytes_body_is_invalid_body_400(tmp_path):
    """Regression #952: the `isinstance(body, bytes)` guard is
    load-bearing — deleting it escapes TypeError (str body into
    hmac) instead of a clean 400 invalid_body. Non-bytes bodies must
    return (400, invalid_body) before any parsing."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers = {
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": "d",
        "X-Hub-Signature-256": "sha256=" + "0" * 64,
    }
    for bad_body in ("not bytes", None, 123, {"a": 1}):
        assert handle_webhook(headers, bad_body, SECRET, store) == (
            400,
            {"status": "invalid_body"},
        )


def test_non_ascii_signature_is_rejected_with_401(tmp_path):
    """Regression #183: non-ASCII signature must fail closed as 401,
    not raise TypeError from compare_digest (500 + traceback)."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(_payload(), delivery="d-nonascii")
    headers["X-Hub-Signature-256"] = "sha256=é"
    assert handle_webhook(headers, raw, SECRET, store) == (
        401,
        {"status": "invalid_signature"},
    )


def test_truthy_non_boolean_draft_is_rejected_1528(tmp_path):
    """Regression #1528: only a JSON boolean draft is valid; truthy
    non-booleans (1, "true", []) must be 400 invalid_payload instead
    of queueing a review; literal True stays ignored and False queues."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    for bad in (1, "true", []):
        payload = _payload("opened")
        payload["pull_request"]["draft"] = bad
        headers, raw = _request(payload, delivery="delivery-bad-draft")
        assert handle_webhook(headers, raw, SECRET, store) == (
            400,
            {"status": "invalid_payload"},
        )
    assert store.claim_next(worker_id="test") is None
    payload = _payload("opened")
    payload["pull_request"]["draft"] = True
    headers, raw = _request(payload, delivery="delivery-draft")
    assert handle_webhook(headers, raw, SECRET, store) == (
        202,
        {"status": "ignored"},
    )
    payload = _payload("opened")
    payload["pull_request"]["draft"] = False
    headers, raw = _request(payload, delivery="delivery-ready")
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "queued"})


def test_read_only_store_reports_queue_unavailable_not_invalid_payload_1526(tmp_path):
    """Regression #1526: a read-only store makes every valid signed
    delivery fail at enqueue/record_command with ValueError; that is a
    server-side queue outage (503 queue_unavailable), not a malformed
    client payload (400)."""
    path = tmp_path / "delivery.sqlite3"
    DeliveryStore(path)  # create the schema writable
    store = DeliveryStore(path, read_only=True)
    headers, raw = _request(_payload())
    assert handle_webhook(headers, raw, SECRET, store) == (
        503,
        {"status": "queue_unavailable"},
    )
    headers, raw = _request(
        _comment_payload(), event="issue_comment", delivery="delivery-cmd"
    )
    assert handle_webhook(headers, raw, SECRET, store) == (
        503,
        {"status": "queue_unavailable"},
    )


def test_parse_pascal_command_unicode_whitespace_and_newline_1488():
    """Regression #1488: same-line Unicode horizontal whitespace (NBSP,
    em-space) and mention-verb newline must parse; newline arguments
    stay deliberately unparsed."""
    assert parse_pascal_command("@pascal\u00a0explain\u00a02") == ("explain", "2")
    assert parse_pascal_command("@pascal explain\u00a02") == ("explain", "2")
    assert parse_pascal_command("@pascal\u2003review") == ("review", None)
    assert parse_pascal_command("@pascal\nexplain 2") == ("explain", "2")
    assert parse_pascal_command("@pascal explain\n2") == ("explain", None)
    # Every str.splitlines() boundary is a newline for the separator too.
    for sep in ("\v", "\f", "\x1c", "\x1d", "\x1e", "\u0085", "\u2028", "\u2029"):
        assert parse_pascal_command(f"@pascal explain{sep}2") == ("explain", None)


def test_parse_pascal_command_ignores_non_mentions_and_code_276():
    """Regression #276: the regex had no left boundary and fired inside
    code spans/fences (email addresses, quoted docs)."""
    assert parse_pascal_command("mail me@pascal review please") is None
    assert parse_pascal_command("```\n@pascal review\n```") is None
    assert parse_pascal_command("```python\n@pascal explain 2\n```") is None
    assert parse_pascal_command("~~~\n@pascal review\n~~~") is None
    assert parse_pascal_command("```\n@pascal review") is None
    assert parse_pascal_command("`@pascal explain 2`") is None
    # Controls: real mentions outside code still parse.
    assert parse_pascal_command("@pascal review") == ("review", None)
    assert parse_pascal_command("please @pascal review now") == ("review", "now")
    assert parse_pascal_command("(@pascal explain 2)") == ("explain", "2)")
    assert parse_pascal_command("```\n@pascal review\n```\nthen @pascal explain 2") == (
        "explain",
        "2",
    )


def test_webhook_missing_delivery_id_rejected_and_not_queued_430(tmp_path):
    """Regression #430: a correctly signed delivery with no
    X-GitHub-Delivery header must be rejected as missing_delivery_id,
    not queued under 'unknown'."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, body = _request(_payload())
    headers.pop("X-GitHub-Delivery")
    assert handle_webhook(headers, body, SECRET, store) == (
        400,
        {"status": "missing_delivery_id"},
    )
    # Whitespace-only id takes the same rejection (#1565).
    headers2, body2 = _request(_payload(), delivery="   ")
    assert handle_webhook(headers2, body2, SECRET, store) == (
        400,
        {"status": "missing_delivery_id"},
    )
    assert store.claim_next(worker_id="worker") is None


def _dup_headers(pairs):
    """A Mapping whose .items() yields duplicate header names (like an
    email.message.Message with repeated fields)."""
    from email.message import Message

    msg = Message()
    for key, value in pairs:
        msg[key] = value
    return msg


def test_direct_call_duplicate_singleton_headers_rejected_1411(tmp_path):
    """Regression #1411: direct-call mappings were last-wins while the
    server path was first-wins, so a duplicate X-Hub-Signature-256 (valid,
    wrong) authenticated directly but failed over HTTP. Duplicates must be
    rejected uniformly with 400 invalid_header."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, body = _request(_payload(), delivery="dup-sig")
    dup = _dup_headers(
        [
            ("X-GitHub-Event", headers["X-GitHub-Event"]),
            ("X-GitHub-Delivery", headers["X-GitHub-Delivery"]),
            ("X-Hub-Signature-256", headers["X-Hub-Signature-256"]),
            ("X-Hub-Signature-256", "sha256=" + "0" * 64),
        ]
    )
    assert handle_webhook(dup, body, SECRET, store) == (
        400,
        {"status": "duplicate_header"},
    )
    # Reversed order still rejected, and a duplicated event header too.
    dup = _dup_headers(
        [
            ("X-GitHub-Event", "ping"),
            ("X-GitHub-Event", headers["X-GitHub-Event"]),
            ("X-GitHub-Delivery", headers["X-GitHub-Delivery"]),
            ("X-Hub-Signature-256", headers["X-Hub-Signature-256"]),
        ]
    )
    assert handle_webhook(dup, body, SECRET, store) == (
        400,
        {"status": "duplicate_header"},
    )
    # A single occurrence still works.
    assert handle_webhook(headers, body, SECRET, store) == (202, {"status": "queued"})


def test_trailing_ows_trimmed_and_obs_fold_rejected_on_singleton_headers_1412(tmp_path):
    """Regression #1412: legal trailing OWS on signature/event headers
    dropped otherwise-valid deliveries (401 / 202 ignored); an obs-folded
    security header was neither normalized nor rejected. Trailing SP/HTAB
    must be trimmed and an embedded CR/LF rejected with 400."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(_payload(), delivery="ows-valid")
    headers = {
        k: (v + " ") if k != "X-GitHub-Event" else (v + "\t")
        for k, v in headers.items()
    }
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "queued"})
    headers, raw = _request(_payload(), delivery="fold-event")
    headers["X-GitHub-Event"] = "pull_request\r\n X-Ignored: 1"
    assert handle_webhook(headers, raw, SECRET, store) == (
        400,
        {"status": "invalid_header"},
    )
    headers, raw = _request(_payload(), delivery="fold-sig")
    headers["X-Hub-Signature-256"] = headers["X-Hub-Signature-256"] + "\r\n tail"
    assert handle_webhook(headers, raw, SECRET, store) == (
        400,
        {"status": "invalid_header"},
    )


def test_webhook_invalid_payload_type_guards_430(tmp_path):
    """Regression #430: non-dict JSON, missing/non-dict head,
    non-dict installation/repository and non-bool draft must all return
    400 invalid_payload instead of queueing or crashing."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    # Non-dict top-level JSON.
    body = b"[1, 2, 3]"
    signature = hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    headers = {
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": "d-nondict",
        "X-Hub-Signature-256": f"sha256={signature}",
    }
    assert handle_webhook(headers, body, SECRET, store) == (
        400,
        {"status": "invalid_payload"},
    )

    # Missing head.
    no_head = _payload()
    del no_head["pull_request"]["head"]
    headers, body = _request(no_head, delivery="d-nohead")
    assert handle_webhook(headers, body, SECRET, store) == (
        400,
        {"status": "invalid_payload"},
    )

    # Non-dict installation / repository.
    for field in ("installation", "repository"):
        bad = _payload()
        bad[field] = "junk"
        headers, body = _request(bad, delivery=f"d-bad-{field}")
        assert handle_webhook(headers, body, SECRET, store) == (
            400,
            {"status": "invalid_payload"},
        )

    # Non-boolean draft.
    bad_draft = _payload()
    bad_draft["pull_request"]["draft"] = "true"
    headers, body = _request(bad_draft, delivery="d-baddraft")
    assert handle_webhook(headers, body, SECRET, store) == (
        400,
        {"status": "invalid_payload"},
    )
    assert store.claim_next(worker_id="worker") is None


def test_allowed_installations_oversized_entry_log_is_bounded_1529(caplog, monkeypatch):
    """Regression #1529: decimal-but-unusable entries (0*5000 or
    >4300-digit int()) must be truncated in the warning like the
    non-decimal sibling, not logged in full on every delivery."""
    import logging

    from delivery.webhook import allowed_installations

    with caplog.at_level(logging.WARNING, logger="delivery.webhook"):
        for raw in ("0" * 5000, "9" * 5000):
            caplog.clear()
            monkeypatch.setenv(ALLOWED_INSTALLATIONS_ENV, raw)
            assert allowed_installations() == frozenset()
            monkeypatch.delenv(ALLOWED_INSTALLATIONS_ENV, raising=False)
            assert caplog.records
            for record in caplog.records:
                message = record.getMessage()
                assert "0" * 51 not in message and "9" * 51 not in message
                assert len(message) < 300


def test_source_comment_id_over_int64_is_nulled_and_queued_1446(tmp_path):
    """Regression #1446: a comment id above SQLite's signed 64-bit max
    reached record_command and raised, so the webhook returned 400 on
    every redelivery and dropped the command forever. Overflow ids must
    take the same NULL-and-queue path as every other invalid id."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def post(cid, delivery):
        payload = _comment_payload()
        payload["comment"]["id"] = cid
        headers, raw = _request(payload, delivery=delivery, event="issue_comment")
        return handle_webhook(headers, raw, SECRET, store)

    assert post(2**63, "overflow-id") == (202, {"status": "command_queued"})
    pending = store.pending_commands()
    assert len(pending) == 1
    assert pending[0]["source_comment_id"] is None
    # Control: the largest representable id is still stored verbatim.
    assert post(2**63 - 1, "max-id") == (202, {"status": "command_queued"})
    pending = store.pending_commands()
    assert any(cmd["source_comment_id"] == 2**63 - 1 for cmd in pending)


def test_comment_user_without_login_is_ignored_1442(tmp_path):
    """Regression #1442: type=="User" with a missing/non-string/empty
    login queued a command with actor=None; it must be ignored like every
    other malformed user shape, while a real User+login still queues."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    cases = [
        {"type": "User"},
        {"type": "User", "login": None},
        {"type": "User", "login": 123},
        {"type": "User", "login": ["alice"]},
        {"type": "User", "login": ""},
        {"type": "User", "login": "   "},
    ]
    for i, user in enumerate(cases):
        payload = _comment_payload()
        payload["comment"]["user"] = user
        headers, raw = _request(payload, delivery=f"nologin-{i}", event="issue_comment")
        assert handle_webhook(headers, raw, SECRET, store) == (
            202,
            {"status": "ignored"},
        ), user
    assert store.pending_commands() == []
    headers, raw = _request(
        _comment_payload(), delivery="login-ok", event="issue_comment"
    )
    assert handle_webhook(headers, raw, SECRET, store) == (
        202,
        {"status": "command_queued"},
    )
    assert [c["actor"] for c in store.pending_commands()] == ["alice"]


def test_hyphen_glued_verb_suffix_is_ignored_1444(tmp_path):
    """Regression #1444: a hyphen after the verb is not a separator —
    `review-foo` spent a paid review and `explain-1` lost its number.
    Word-char and hyphen-glued suffixes must not match a command."""
    for text in (
        "@pascal review-foo",
        "@pascal review-2",
        "@pascal explain-1",
        "@pascal explain-x",
    ):
        assert parse_pascal_command(text) is None, text
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(
        _comment_payload(body="@pascal review-foo"),
        delivery="hyphen-glued",
        event="issue_comment",
    )
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "ignored"})
    assert store.pending_commands() == []
    # Controls: punctuation/space boundaries still parse.
    assert parse_pascal_command("@pascal review, now") == ("review", None)
    assert parse_pascal_command("@pascal explain 1") == ("explain", "1")


def test_comment_actor_login_sanitised_at_record_time_1443(tmp_path):
    """Regression #1443: malformed logins (newline/@/spaces/overlong)
    must not be stored as the command actor; a well-formed login is."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def queue(login, delivery, comment_id):
        payload = _comment_payload(body="@pascal review")
        payload["comment"]["id"] = comment_id
        payload["comment"]["user"] = {"login": login, "type": "User"}
        headers, raw = _request(payload, delivery=delivery, event="issue_comment")
        return handle_webhook(headers, raw, SECRET, store)

    for i, login in enumerate(["alice\n@victim", " alice bob ", "@victim", "a" * 40]):
        assert queue(login, f"bad-login-{i}", 700 + i) == (
            202,
            {"status": "command_queued"},
        )
    assert queue("good-user", "good-login", 800) == (202, {"status": "command_queued"})
    actors = [cmd["actor"] for cmd in store.pending_commands()]
    assert actors == [None, None, None, None, "good-user"]


def test_command_parsing_skips_code_but_keeps_quoted_arguments_276():
    from delivery.webhook import parse_pascal_command

    for quoted in (
        "`@pascal review`",
        "`` a ` @pascal review ``",
        "`one\n@pascal review`",
        "```\n@pascal review\n```",
        "~~~ text\n@pascal review",
        "me\u00e9@pascal review",
    ):
        assert parse_pascal_command(quoted) is None, quoted
    for live in (
        "use ` then @pascal review",
        "a `\n\n@pascal review `",  # a blank line ends the paragraph
        "\\`@pascal review\\`",  # escaped backticks are plain text
        "```\nx\n```\n@pascal review",
        "`@pascal explain a` @pascal review",
    ):
        assert parse_pascal_command(live) is not None, live
        assert parse_pascal_command(live)[0] == "review", live
    assert parse_pascal_command("@pascal explain `a.py`") == ("explain", "`a.py`")


def test_command_parsing_skips_indented_code_blocks_3118():
    """Regression #3118: 4-space/tab indented code blocks are quoted too."""
    from delivery.webhook import parse_pascal_command

    for quoted in (
        "    @pascal review",
        "\t@pascal review",
        "  \t@pascal review",
        "\n    @pascal review",
        "quoted:\n\n    @pascal review",
        "    @pascal review\n    @pascal explain 2",
        "    quoted:\n\n    @pascal review",
        "~~~\n    @pascal review",
        "```\n    @pascal review\n```",
    ):
        assert parse_pascal_command(quoted) is None, quoted
    for live in (
        "   @pascal review",  # 3 spaces is not an indented code block
        "text\n    @pascal review",  # cannot interrupt a paragraph
        "    quoted\n@pascal review",  # unindented line ends the block
        "    quoted:\n\n@pascal review",
        "    quoted: `x`\n\n@pascal review",
    ):
        assert parse_pascal_command(live) == ("review", None), live


def test_indented_code_block_command_not_queued_3118(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    headers, raw = _request(
        _comment_payload(body="Example:\n\n    @pascal review"),
        delivery="indented-quote",
        event="issue_comment",
    )
    assert handle_webhook(headers, raw, SECRET, store) == (202, {"status": "ignored"})
    assert store.pending_commands() == []


def test_surrogate_secret_rejection_logs_sanitized_delivery_id_3117(tmp_path, caplog):
    """Regression #3117: the not-UTF-8-encodable secret path is reachable
    before signature verification and logged delivery_id raw, so a
    sender-controlled header could inject ANSI escapes/forged lines. It
    must pass through log_safe like every sibling log site (#486)."""
    import logging

    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    # #1412 rejects a CR/LF-bearing header as 400 obs-fold before this
    # line, so the delivery id here carries the C0 ESC and C1 NEL
    # controls that can still reach the secret check.
    headers = {
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": "abc\x1b[31mRED-ALERT\x1b[0m\x85FAKE",
        "X-Hub-Signature-256": "sha256=" + "0" * 64,
    }
    with caplog.at_level(logging.WARNING, logger="delivery.webhook"):
        assert handle_webhook(headers, b"{}", "\udcffsecret", store) == (
            401,
            {"status": "invalid_signature"},
        )
    msgs = [
        r.getMessage()
        for r in caplog.records
        if "not UTF-8 encodable" in r.getMessage()
    ]
    assert msgs, caplog.text
    msg = msgs[-1]
    for ch in ("\r", "\n", "\x1b", "\x85"):
        assert ch not in msg
    assert "RED-ALERT" in msg and "FAKE" in msg


