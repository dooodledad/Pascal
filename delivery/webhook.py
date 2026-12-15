"""Authenticated intake for GitHub pull-request webhooks."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import sqlite3
from collections.abc import Mapping

from engine.prompt import PROMPT_VERSION

from .store import DeliveryConflict, DeliveryStore

logger = logging.getLogger(__name__)

ALLOWED_INSTALLATIONS_ENV = "PASCAL_ALLOWED_INSTALLATIONS"

MAX_BODY_BYTES = 1_048_576
SUPPORTED_ACTIONS = {"opened", "reopened", "synchronize", "ready_for_review"}
COMMENT_EVENTS = {"issue_comment", "pull_request_review_comment"}
# Horizontal separators only (#1474): \s spans newlines, so a
# comment ending its command line captured the next line's first
# token as the argument ("@pascal explain\nsee above" -> arg "see").
# The argument comes from the command's own line or not at all, so
# "@pascal explain\n2" is deliberately a bare explain.
_COMMAND_RE = re.compile(
    r"@pascal[ \t]+(review|explain)\b(?:[ \t]+(\S+))?", re.IGNORECASE
)

# Valid GitHub App slug shape (lowercase alnum + hyphens, <=64 chars).
# The deployed bot login is ``<app_slug>[bot]``, so users naturally
# nudge it by that name ("@pascal-review review") — a silent no-op
# until the payload's ``installation.app_slug`` is accepted as an
# alias mention (#397). The slug is validated before it ever reaches
# a regex: anything else (whitespace, metacharacters, lookalikes)
# is just not an alias, never a pattern-string injection.
_APP_SLUG_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")


def _command_re(app_slug: object = None) -> re.Pattern[str]:
    """The command regex, optionally accepting the app's own slug.

    ``@<app_slug>`` and the bot-login form ``@<app_slug>[bot]`` work
    alongside ``@pascal``; ``[bot]`` is accepted after either mention
    because that bracketed form is how GitHub renders this bot.
    """
    slug = app_slug.strip().lower() if isinstance(app_slug, str) else ""
    if _APP_SLUG_RE.fullmatch(slug) is None:
        slug = "pascal"  # unusable slug: plain mention only
    alternatives = "pascal" if slug == "pascal" else rf"(?:pascal|{re.escape(slug)})"
    mention = rf"{alternatives}(?:\[bot\])?"
    return re.compile(
        rf"@{mention}[ \t]+(review|explain)\b(?:[ \t]+(\S+))?", re.IGNORECASE
    )


def allowed_installations() -> frozenset[int] | None:
    """Installation ids this deployment will act for.

    ``None`` means unrestricted (the pre-existing behavior, and the default
    when the env var is unset). Any non-empty value restricts: a *set but
    unparsable* value yields an empty set, so a typo denies everything
    rather than silently widening an authorization boundary.
    """
    raw = os.environ.get(ALLOWED_INSTALLATIONS_ENV, "")
    if not raw.strip():
        return None
    ids: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        # Only the plain decimal ids the operator sees (#1252):
        # int() also accepts underscores (1_000), signs (+42) and
        # Unicode digits, silently naming a different installation.
        if not (part.isascii() and part.isdecimal()):
            logger.warning(
                "%s: ignoring unusable entry %r (expected a positive integer)",
                ALLOWED_INSTALLATIONS_ENV,
                part[:50],
            )
            continue
        try:
            value = int(part)
        except ValueError:
            value = 0
        if value <= 0:
            logger.warning(
                "%s: ignoring unusable entry %r (expected a positive integer)",
                ALLOWED_INSTALLATIONS_ENV,
                part,
            )
            continue
        ids.add(value)
    return frozenset(ids)


def _installation_id_of(payload: dict) -> int | None:
    """The delivery's installation id, or None when absent/malformed."""
    installation = payload.get("installation")
    if not isinstance(installation, dict):
        return None
    value = installation.get("id")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def parse_pascal_command(
    text: str, *, app_slug: object = None
) -> tuple[str, str | None] | None:
    """Extract an `@pascal review|explain [arg]` command from a comment.

    ``app_slug`` (the webhook payload's ``installation.app_slug``)
    additionally accepts the bot's own login as the mention (#397).

    Comment bodies are untrusted input — this only recognizes the
    mention; the worker re-validates everything against current PR
    state before acting. Returns (verb, argument-or-None) or None.
    """
    if not isinstance(text, str):
        return None
    match = _command_re(app_slug).search(text)
    if match is None:
        return None
    return match.group(1).lower(), match.group(2)


def _response(status: int, value: str) -> tuple[int, dict[str, str]]:
    return status, {"status": value}


def handle_webhook(
    headers: Mapping[str, str],
    body: bytes,
    secret: str,
    store: DeliveryStore,
) -> tuple[int, dict[str, str]]:
    """Verify and durably queue one supported PR event.

    The signature covers the exact raw bytes. Parsing or trusting payload
    fields before the constant-time HMAC check would cross the webhook trust
    boundary.
    """
    if not isinstance(secret, str) or not secret.strip():
        raise ValueError("GitHub webhook secret is required")
    secret = secret.strip()  # #976: padded config must match stripped HMAC key
    if not isinstance(body, bytes):
        return _response(400, "invalid_body")
    if len(body) > MAX_BODY_BYTES:
        return _response(413, "body_too_large")

    normalized = {str(key).lower(): str(value) for key, value in headers.items()}
    delivery_id = normalized.get("x-github-delivery", "") or "unknown"
    event = normalized.get("x-github-event", "unknown")
    signature = normalized.get("x-hub-signature-256", "")
    expected = (
        "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    )
    if not hmac.compare_digest(signature, expected):
        logger.warning(
            "webhook %s event=%s rejected: invalid_signature",
            delivery_id,
            event,
        )
        return _response(401, "invalid_signature")

    if event != "pull_request" and event not in COMMENT_EVENTS:
        logger.info(
            "webhook %s event=%s ignored (unsupported event)", delivery_id, event
        )
        return _response(202, "ignored")
    if not delivery_id or delivery_id == "unknown":
        logger.warning("webhook delivery=%s missing x-github-delivery", delivery_id)
        return _response(400, "missing_delivery_id")

    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        logger.warning("webhook %s event=%s rejected: invalid_json", delivery_id, event)
        return _response(400, "invalid_json")
    if not isinstance(payload, dict):
        logger.warning(
            "webhook %s event=%s rejected: invalid_payload", delivery_id, event
        )
        return _response(400, "invalid_payload")

    # Installations this deployment may act for. Unset = every installation
    # (the pre-existing behavior); set = default-deny, so a public App cannot
    # be used by a stranger's install to run reviews under this bot's
    # identity and budget. Checked above the event fan-out so comment
    # commands are covered, not just pull_request deliveries.
    allowed = allowed_installations()
    # `is not None`, not truthiness: an empty set (unparsable value) must deny
    # every delivery, and `not frozenset()` is True — truthiness here fails open.
    if allowed is not None and _installation_id_of(payload) not in allowed:
        logger.warning(
            "webhook %s event=%s rejected: installation_not_allowed id=%r",
            delivery_id,
            event,
            _installation_id_of(payload),
        )
        return _response(403, "installation_not_allowed")

    if event in COMMENT_EVENTS:
        return _handle_comment_event(event, delivery_id, payload, store)

    action = payload.get("action")
    pr = payload.get("pull_request")
    installation = payload.get("installation")
    repository = payload.get("repository")
    if action not in SUPPORTED_ACTIONS or not isinstance(pr, dict):
        logger.info("webhook %s action=%r ignored", delivery_id, action)
        return _response(202, "ignored")
    if pr.get("draft") is True:
        logger.info("webhook %s action=%s ignored: draft", delivery_id, action)
        return _response(202, "ignored")
    if not isinstance(installation, dict) or not isinstance(repository, dict):
        logger.warning(
            "webhook %s rejected: invalid_payload (missing installation/repo)",
            delivery_id,
        )
        return _response(400, "invalid_payload")
    head = pr.get("head")
    if not isinstance(head, dict):
        logger.warning(
            "webhook %s rejected: invalid_payload (missing head)", delivery_id
        )
        return _response(400, "invalid_payload")
    repo_name = repository.get("full_name")
    number = pr.get("number")
    head_sha = head.get("sha")
    installation_id = installation.get("id")
    if (
        not isinstance(repo_name, str)
        or not isinstance(head_sha, str)
        or isinstance(number, bool)
        or not isinstance(number, int)
        or isinstance(installation_id, bool)
        or not isinstance(installation_id, int)
    ):
        logger.warning(
            "webhook %s rejected: invalid_payload repo=%r pr=%r head=%r",
            delivery_id,
            repo_name,
            number,
            head_sha,
        )
        return _response(400, "invalid_payload")

    try:
        result = store.enqueue_review(
            delivery_id=delivery_id,
            payload_sha256=hashlib.sha256(body).hexdigest(),
            repo=repo_name,
            number=number,
            head_sha=head_sha,
            installation_id=installation_id,
            prompt_version=PROMPT_VERSION,
            pass_mode="single",  # webhook deliveries default to single-pass
        )
    except DeliveryConflict:
        logger.warning("webhook %s delivery_conflict", delivery_id)
        return _response(409, "delivery_conflict")
    except ValueError:
        logger.warning("webhook %s rejected: invalid_payload (enqueue)", delivery_id)
        return _response(400, "invalid_payload")
    except sqlite3.Error:
        # Do not acknowledge work that was not durably queued.
        # NOTE: GitHub does NOT automatically redeliver failed
        # deliveries — scripts/redeliver.py (cron) resends them
        # within GitHub's 3-day manual-redelivery window (#1237).
        logger.error("webhook %s queue_unavailable", delivery_id, exc_info=True)
        return _response(503, "queue_unavailable")

    if result.duplicate_delivery or not result.created:
        logger.info(
            "webhook %s action=%s %s#%s duplicate (already queued)",
            delivery_id,
            action,
            repo_name,
            number,
        )
        return _response(202, "duplicate")
    logger.info(
        "webhook %s action=%s %s#%s queued job=%s head=%s",
        delivery_id,
        action,
        repo_name,
        number,
        result.job_id,
        head_sha[:12],
    )
    return _response(202, "queued")


def _handle_comment_event(
    event: str,
    delivery_id: str,
    payload: dict,
    store: DeliveryStore,
) -> tuple[int, dict[str, str]]:
    """Queue an `@pascal review|explain` command from a PR comment.

    The webhook only records the command durably; the worker drains it
    later and re-validates against current PR state (the comment-webhook
    payload carries no trustworthy head SHA for issue comments).
    Bot-authored comments are ignored so Pascal can never command
    itself, and non-PR issue comments are ignored.
    """
    if payload.get("action") != "created":
        return _response(202, "ignored")
    comment = payload.get("comment")
    if not isinstance(comment, dict):
        return _response(202, "ignored")
    user = comment.get("user")
    # Default-deny (#703): only a well-shaped human record queues a
    # command. "Bot" authors are ignored so Pascal can never command
    # itself, and every unrecognized user shape (missing/non-dict
    # user, missing or unknown type, lowercase "bot") is treated as
    # untrusted noise rather than a command with actor=None.
    if not isinstance(user, dict) or user.get("type") != "User":
        return _response(202, "ignored")
    text = comment.get("body")
    if not isinstance(text, str):
        return _response(202, "ignored")
    # #397: accept the bot's own login (``installation.app_slug``)
    # as the mention, so nudging `@pascal-review review` queues a
    # command instead of being silently ignored.
    _inst = payload.get("installation")
    app_slug = _inst.get("app_slug") if isinstance(_inst, dict) else None
    parsed = parse_pascal_command(text, app_slug=app_slug)
    if parsed is None:
        return _response(202, "ignored")
    verb, argument = parsed

    if event == "issue_comment":
        issue = payload.get("issue")
        if not isinstance(issue, dict) or not isinstance(
            issue.get("pull_request"), dict
        ):
            return _response(202, "ignored")
        number = issue.get("number")
    else:  # pull_request_review_comment
        pr = payload.get("pull_request")
        if not isinstance(pr, dict):
            return _response(202, "ignored")
        number = pr.get("number")

    repository = payload.get("repository")
    installation = payload.get("installation")
    repo_name = repository.get("full_name") if isinstance(repository, dict) else None
    installation_id = installation.get("id") if isinstance(installation, dict) else None
    if (
        not isinstance(repo_name, str)
        or isinstance(number, bool)
        or not isinstance(number, int)
        or number <= 0
        or isinstance(installation_id, bool)
        or not isinstance(installation_id, int)
        or installation_id <= 0
    ):
        logger.warning(
            "webhook %s rejected: invalid_payload (comment command)", delivery_id
        )
        return _response(400, "invalid_payload")

    actor = user.get("login") if isinstance(user, dict) else None
    source_comment_id = comment.get("id")
    try:
        command_id = store.record_command(
            repo=repo_name,
            number=number,
            installation_id=installation_id,
            command=verb,
            argument=argument[:50] if argument else None,
            actor=actor if isinstance(actor, str) else None,
            source_comment_id=(
                source_comment_id
                if isinstance(source_comment_id, int)
                and not isinstance(source_comment_id, bool)
                and source_comment_id > 0
                else None
            ),
            # #346: GitHub allocates issue-comment and review-comment ids
            # from separate sequences, so the numeric id alone cannot
            # dedupe across the two event kinds.
            source_kind=event,
        )
    except ValueError:
        return _response(400, "invalid_payload")
    except sqlite3.Error:
        logger.error("webhook %s queue_unavailable", delivery_id, exc_info=True)
        return _response(503, "queue_unavailable")
    logger.info(
        "webhook %s command=%s %s#%s queued command=%s",
        delivery_id,
        verb,
        repo_name,
        number,
        command_id,
    )
    return _response(202, "command_queued")
