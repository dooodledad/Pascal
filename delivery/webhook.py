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
from engine.safe_repr import log_safe

from .store import RESERVED_DELIVERY_PREFIXES, DeliveryConflict, DeliveryStore

# #1226: a base-branch edit spawns a fresh incarnation of the same head.
# 0.0 mirrors worker._NO_TAKEOVER_RAMP ("roam-free, claimable at once"):
# it is a non-NULL stamp, so the partial head-key unique index (WHERE
# received_at IS NULL) never collides — repeated base edits each insert a
# distinct queued row, and loading takes the newest by rowid.
_BASE_EDIT_INCARNATION_STAMP = 0.0

logger = logging.getLogger(__name__)

ALLOWED_INSTALLATIONS_ENV = "PASCAL_ALLOWED_INSTALLATIONS"
APP_SLUG_ENV = "PASCAL_APP_SLUG"
# The deployed bot login is hard-coded in this repo's own merge gate
# (.github/workflows/pascal-lgtm.yml posts as ``pascal-review[bot]``),
# so it is the default alias when neither the payload nor the operator
# config names a slug. Other deployments set PASCAL_APP_SLUG.
_DEFAULT_APP_SLUG = "pascal-review"

MAX_BODY_BYTES = 1_048_576
SUPPORTED_ACTIONS = {"opened", "reopened", "synchronize", "ready_for_review"}
COMMENT_EVENTS = {"issue_comment", "pull_request_review_comment"}
# Only repo-trusted commenters may drive a @pascal command (#1919):
# a command resurrects dead-lettered jobs with a fresh spend budget, so
# an untrusted commenter on a public repo must not be able to trigger
# billed reviews. Default-deny: missing/unknown associations are ignored.
TRUSTED_COMMAND_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
# Valid GitHub App slug shape (lowercase alnum + hyphens, <=64 chars).
# The deployed bot login is ``<app_slug>[bot]``, so users naturally
# nudge it by that name ("@pascal-review review") — a silent no-op
# until the bot-login form is accepted as an alias mention (#397).
# The slug is validated before it ever reaches a regex: anything else
# (whitespace, metacharacters, lookalikes) is just not an alias, never
# a pattern-string injection.
#
# #2242: the alias slug cannot come from ``installation.app_slug`` —
# real issue_comment/pull_request webhooks carry ``installation`` as
# ``{"id", "node_id"}`` only (``app_slug`` appears solely on
# installation events), so the #397 payload read never fired in
# production and every ``@pascal-review review`` comment was dropped
# at intake. Resolution order is now: a valid payload slug, else
# PASCAL_APP_SLUG, else the deployed default. A set-but-malformed
# env slug fails closed to the plain mention, mirroring
# ALLOWED_INSTALLATIONS_ENV above.
_APP_SLUG_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")


def _valid_app_slug(value: object) -> str:
    """The normalized slug, or "" when absent/unusable."""
    slug = value.strip().lower() if isinstance(value, str) else ""
    return slug if _APP_SLUG_RE.fullmatch(slug) else ""


def _configured_app_slug() -> str:
    """Alias slug from operator config, falling back to the default.

    Unset env -> the deployed default. Set-but-malformed env -> ""
    (plain mention only), so a typo narrows the alias instead of
    silently widening it to a slug nobody chose.
    """
    raw = os.environ.get(APP_SLUG_ENV, "")
    if not raw.strip():
        return _DEFAULT_APP_SLUG
    slug = _valid_app_slug(raw)
    if not slug:
        logger.warning(
            "%s: ignoring malformed slug %r (expected lowercase alnum/hyphens)",
            APP_SLUG_ENV,
            raw[:50],
        )
    return slug


def _command_re(app_slug: object = None) -> re.Pattern[str]:
    """The command regex, optionally accepting the app's own slug.

    ``@<app_slug>`` and the bot-login form ``@<app_slug>[bot]`` work
    alongside ``@pascal``; ``[bot]`` is accepted after either mention
    because that bracketed form is how GitHub renders this bot.

    An explicit ``app_slug`` argument is authoritative (malformed
    means plain mention only); ``None`` — the normal real-payload
    case, whose installation object has no slug (#2242) — resolves
    through operator config via :func:`_configured_app_slug`.
    """
    slug = _valid_app_slug(app_slug)
    if not slug and app_slug is None:
        slug = _configured_app_slug()
    if not slug:
        slug = "pascal"  # unusable slug: plain mention only
    alternatives = "pascal" if slug == "pascal" else rf"(?:pascal|{re.escape(slug)})"
    mention = rf"{alternatives}(?:\[bot\])?"
    # #1488: same-line Unicode horizontal whitespace (NBSP/em-space) for
    # the argument separator; mention-to-verb may wrap onto the next line.
    # #2459 (Pascal review): \s also matches the Unicode line separators
    # NEL (U+0085), LS (U+2028) and PS (U+2029), and the separator class
    # is also bounded to exclude the other str.splitlines() boundaries
    # (VT, FF, FS/GS/RS) — an argument on a new line must stay unparsed.
    # #1444: the verb boundary must reject word chars AND hyphens.
    # `\b` fired on hyphen-glued compound tokens (`review-foo` spent a
    # paid review; `explain-1` swallowed the number as no argument), so
    # the boundary is a negative lookahead, not `\b`.
    return re.compile(
        # #276: no word character before "@", so email addresses like
        # "me@pascal review" do not trigger commands.
        rf"(?<!\w)@{mention}\s+(review|explain)(?![\w-])"
        r"(?:[^\S\r\n\v\f\x1c-\x1e\u0085\u2028\u2029]+(\S+))?",
        re.IGNORECASE,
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
                part[:50],
            )
            continue
        ids.add(value)
    return frozenset(ids)


def installation_authorized(
    allowed: frozenset[int] | None, installation_id: int | None
) -> bool:
    """Whether this deployment may act for ``installation_id`` (#1351).

    Shared by the GitHub and GitLab handlers so PASCAL_ALLOWED_INSTALLATIONS
    is a single default-deny boundary on both platforms. ``allowed is None``
    means unrestricted; an empty set (unparsable value) denies everything
    and must not be treated as falsy/open.
    """
    return allowed is None or installation_id in allowed


def _installation_id_of(payload: dict) -> int | None:
    """The delivery's installation id, or None when absent/malformed."""
    installation = payload.get("installation")
    if not isinstance(installation, dict):
        return None
    value = installation.get("id")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _inline_code_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Inline code in one paragraph: a backtick run up to the next equal run."""
    runs = [(m.start(), m.end()) for m in re.finditer("`+", text[start:end])]
    later: dict[int, list[int]] = {}
    for index in range(len(runs) - 1, -1, -1):
        later.setdefault(runs[index][1] - runs[index][0], []).append(index)
    spans = []
    index = 0
    while index < len(runs):
        left, right = runs[index]
        before = text[start : start + left]
        if (len(before) - len(before.rstrip("\\"))) % 2:
            left += 1  # an escaped backtick is literal text, not a delimiter
        closers = later.get(right - left, [])
        while closers and closers[-1] <= index:
            closers.pop()
        if closers:
            index = closers.pop()
            spans.append((start + left, start + runs[index][1]))
        index += 1
    return spans


def _is_indented_code_line(line: str) -> bool:
    """Whether a line starts with four columns of indentation (tabs stop at 4)."""
    column = 0
    for character in line:
        if character == " ":
            column += 1
        elif character == "\t":
            column += 4 - column % 4
        else:
            break
        if column >= 4:
            return True
    return False


def _code_spans(text: str) -> list[tuple[int, int]]:
    """Offsets of fenced, indented and inline code, where commands are quoted (#276, #3118)."""
    spans: list[tuple[int, int]] = []
    fence: str | None = None
    fence_start = paragraph = position = 0
    for line in text.split("\n"):
        end = position + len(line) + 1
        marker = re.match(r" {0,3}(`{3,}(?=[^`]*$)|~{3,})", line)
        if fence is not None:
            run = marker.group(1) if marker else ""
            if run.startswith(fence) and not line[marker.end() :].strip():
                spans.append((fence_start, end))
                fence, paragraph = None, end
        elif marker or not line.strip():
            spans.extend(_inline_code_spans(text, paragraph, position))
            paragraph = end
            if marker:
                fence, fence_start = marker.group(1), position
        elif paragraph == position and _is_indented_code_line(line):
            spans.append((position, end))
            paragraph = end
        position = end
    if fence is not None:
        spans.append((fence_start, position))
    else:
        spans.extend(_inline_code_spans(text, paragraph, len(text)))
    return spans


def parse_pascal_command(
    text: str, *, app_slug: object = None
) -> tuple[str, str | None] | None:
    """Extract an `@pascal review|explain [arg]` command from a comment.

    ``app_slug`` optionally names the bot's own login as an alias
    mention (#397); when it is ``None`` the slug resolves from
    ``PASCAL_APP_SLUG`` / the deployed default, because real webhook
    payloads carry no ``installation.app_slug`` (#2242).

    Comment bodies are untrusted input — this only recognizes the
    mention; the worker re-validates everything against current PR
    state before acting. Returns (verb, argument-or-None) or None.
    """
    if not isinstance(text, str):
        return None
    # Match the original text, so an argument may itself be quoted as code.
    code: list[tuple[int, int]] | None = None
    for match in _command_re(app_slug).finditer(text):
        if code is None:
            code = _code_spans(text)
        if not any(start <= match.start() < end for start, end in code):
            return match.group(1).lower(), match.group(2)
    return None


def _response(status: int, value: str) -> tuple[int, dict[str, str]]:
    return status, {"status": value}


def clean_header_value(value: object) -> str | None:
    """Trim legal surrounding OWS from a presented header value (#1412).

    RFC 9110 §5.5 allows leading/trailing SP/HTAB around a field value
    (the stdlib parser strips only the leading side), so a valid signed
    delivery with trailing whitespace on the signature/event/token
    header used to fail closed. Returns None when the value carries a
    CR/LF (obs-fold or injected line break), which is never legal in
    HTTP/1.1 field values and must be rejected as 400.
    """
    text = str(value)
    if "\r" in text or "\n" in text:
        return None
    return text.strip(" \t")


_SINGLETON_HEADERS = frozenset(
    {"x-github-event", "x-github-delivery", "x-hub-signature-256"}
)


def _delivery_id_refusal(delivery_id: str) -> tuple[int, dict[str, str]] | None:
    """Refuse unusable delivery ids, or None when the id is usable.

    Called below every ignore path (#847, mirroring GitLab #806) but
    still before enqueue, so ignore-shaped payloads need no delivery
    header while queueable deliveries do.
    """
    if not delivery_id or not delivery_id.strip() or delivery_id == "unknown":
        # #1565: a whitespace-only id is truthy and would collide on the
        # store's dedupe key, dropping distinct signed deliveries.
        logger.warning(
            "webhook delivery=%s missing x-github-delivery", log_safe(delivery_id)
        )
        return _response(400, "missing_delivery_id")
    if delivery_id.startswith(RESERVED_DELIVERY_PREFIXES):
        # #2234: X-GitHub-Delivery is caller-controlled and not covered
        # by the body HMAC; internal reconcile:/command:/takeover: ids
        # must never be impersonated from outside.
        logger.warning(
            "webhook %s rejected: invalid_delivery_id", log_safe(delivery_id)
        )
        return _response(400, "invalid_delivery_id")
    return None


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

    # #1411: singleton security/event headers must not be duplicated. The
    # server path used first-wins while direct-call mappings were last-wins,
    # so a front parser and the origin could disagree on the credential.
    # Reject any duplicate occurrence consistently as a 400.
    normalized: dict[str, str] = {}
    seen_singletons: set[str] = set()
    for key, value in headers.items():
        name = str(key).lower()
        if name in _SINGLETON_HEADERS:
            if name in seen_singletons:
                logger.warning("webhook rejected: duplicate %s header (#1411)", name)
                return _response(400, "duplicate_header")
            seen_singletons.add(name)
        cleaned = clean_header_value(value)
        if cleaned is None:
            if name in _SINGLETON_HEADERS:
                logger.warning("webhook rejected: obs-fold in %s header (#1412)", name)
                return _response(400, "invalid_header")
            cleaned = ""
        normalized[name] = cleaned
    delivery_id = normalized.get("x-github-delivery", "") or "unknown"
    event = normalized.get("x-github-event", "unknown")
    signature = normalized.get("x-hub-signature-256", "")
    # #1315: a lone-surrogate secret (POSIX env decoded with
    # surrogateescape) raised UnicodeEncodeError on every delivery and
    # surfaced as a 500. Degrade to the structured refusal like GitLab.
    try:
        secret_bytes = secret.encode("utf-8")
    except UnicodeEncodeError:
        logger.warning(
            "webhook %s rejected: configured secret is not UTF-8 encodable",
            log_safe(delivery_id),
        )
        return _response(401, "invalid_signature")
    expected = "sha256=" + hmac.new(secret_bytes, body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(
        signature.encode("utf-8", errors="surrogatepass"), expected.encode("utf-8")
    ):
        logger.warning(
            "webhook %s event=%s rejected: invalid_signature",
            log_safe(delivery_id),
            log_safe(event),
        )
        return _response(401, "invalid_signature")

    if event != "pull_request" and event not in COMMENT_EVENTS:
        logger.info(
            "webhook %s event=%s ignored (unsupported event)",
            log_safe(delivery_id),
            log_safe(event),
        )
        return _response(202, "ignored")
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, ValueError, RecursionError):
        # #1288: JSONDecodeError is a ValueError, but over-long ints
        # (>4300 digits) raise plain ValueError and deeply nested
        # bodies raise RecursionError — both deterministic parse
        # failures must be a 400 like GitLab's twin (#389), not a 500.
        logger.warning(
            "webhook %s event=%s rejected: invalid_json",
            log_safe(delivery_id),
            log_safe(event),
        )
        return _response(400, "invalid_json")
    if not isinstance(payload, dict):
        logger.warning(
            "webhook %s event=%s rejected: invalid_payload",
            log_safe(delivery_id),
            log_safe(event),
        )
        return _response(400, "invalid_payload")

    # Installations this deployment may act for. Unset = every installation
    # (the pre-existing behavior); set = default-deny, so a public App cannot
    # be used by a stranger's install to run reviews under this bot's
    # identity and budget. Checked above the event fan-out so comment
    # commands are covered, not just pull_request deliveries.
    allowed = allowed_installations()
    if not installation_authorized(allowed, _installation_id_of(payload)):
        logger.warning(
            "webhook %s event=%s rejected: installation_not_allowed id=%r",
            log_safe(delivery_id),
            log_safe(event),
            _installation_id_of(payload),
        )
        return _response(403, "installation_not_allowed")

    if event in COMMENT_EVENTS:
        return _handle_comment_event(event, delivery_id, payload, store)

    action = payload.get("action")
    pr = payload.get("pull_request")
    installation = payload.get("installation")
    repository = payload.get("repository")
    # #1226: editing a PR's base branch changes the diff, so it must
    # queue a fresh review even though the head SHA is unchanged. A
    # title/body edit has no changes.base and stays ignored.
    changes = payload.get("changes")
    base_edit = (
        action == "edited"
        and isinstance(changes, dict)
        and changes.get("base") is not None
    )
    # #2267: the payload is untrusted JSON, so `action` can be a
    # list/dict — set membership hashes it and raises a raw TypeError
    # out of the handler (do_POST catches it as a 500, not this
    # handler's documented 202 ignored). Only a hashable string is an
    # action at all.
    if (
        not isinstance(action, str)
        or (action not in SUPPORTED_ACTIONS and not base_edit)
        or not isinstance(pr, dict)
    ):
        logger.info(
            "webhook %s action=%r ignored", log_safe(delivery_id), log_safe(action)
        )
        return _response(202, "ignored")
    if "draft" in pr and not isinstance(pr["draft"], bool):
        # Truthy non-boolean draft values (1, "true") previously queued a
        # review of a draft PR; the field is strictly a boolean in GitHub's
        # payload, so reject malformed types like other payload fields (#1528).
        logger.warning(
            "webhook %s rejected: invalid_payload (draft)", log_safe(delivery_id)
        )
        return _response(400, "invalid_payload")
    if pr.get("draft") is True:
        logger.info(
            "webhook %s action=%s ignored: draft",
            log_safe(delivery_id),
            log_safe(action),
        )
        return _response(202, "ignored")
    # #847: the delivery-id refusal sits below every ignore path
    # (mirroring GitLab #806), still before enqueue.
    refusal = _delivery_id_refusal(delivery_id)
    if refusal is not None:
        return refusal
    if not isinstance(installation, dict) or not isinstance(repository, dict):
        logger.warning(
            "webhook %s rejected: invalid_payload (missing installation/repo)",
            log_safe(delivery_id),
        )
        return _response(400, "invalid_payload")
    head = pr.get("head")
    if not isinstance(head, dict):
        logger.warning(
            "webhook %s rejected: invalid_payload (missing head)", log_safe(delivery_id)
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
            log_safe(delivery_id),
            log_safe(repo_name),
            number,
            log_safe(head_sha),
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
            # #1304: lifecycle events for an already-queued head requeue
            # a result-less blocked job (e.g. PR was draft/closed when
            # the worker reached it) instead of deduping forever.
            requeue_blocked=action in ("opened", "reopened", "ready_for_review"),
            # #1226: a base-branch change reopens the same head under a
            # new incarnation: spawn inserts a fresh review_jobs row
            # carrying _BASE_EDIT_INCARNATION_STAMP (non-NULL, so it is
            # outside the partial head-key unique index; every repeat
            # edit gets its own row), claimable at once, while the old
            # job's result/spend ledger stays immutable.
            spawn=base_edit,
            received_at=_BASE_EDIT_INCARNATION_STAMP if base_edit else None,
        )
    except DeliveryConflict:
        logger.warning("webhook %s delivery_conflict", log_safe(delivery_id))
        return _response(409, "delivery_conflict")
    except ValueError:
        if getattr(store, "read_only", False):
            logger.error(
                "webhook %s queue_unavailable (read-only store)", log_safe(delivery_id)
            )
            return _response(503, "queue_unavailable")
        logger.warning(
            "webhook %s rejected: invalid_payload (enqueue)", log_safe(delivery_id)
        )
        return _response(400, "invalid_payload")
    except sqlite3.Error:
        # Do not acknowledge work that was not durably queued.
        # NOTE: GitHub does NOT automatically redeliver failed
        # deliveries — scripts/redeliver.py (cron) resends them
        # within GitHub's 3-day manual-redelivery window (#1237).
        logger.error(
            "webhook %s queue_unavailable", log_safe(delivery_id), exc_info=True
        )
        return _response(503, "queue_unavailable")

    if result.duplicate_delivery or not result.created:
        logger.info(
            "webhook %s action=%s %s#%s duplicate (already queued)",
            log_safe(delivery_id),
            log_safe(action),
            log_safe(repo_name),
            number,
        )
        return _response(202, "duplicate")
    logger.info(
        "webhook %s action=%s %s#%s queued job=%s head=%s",
        log_safe(delivery_id),
        log_safe(action),
        log_safe(repo_name),
        number,
        result.job_id,
        log_safe(head_sha[:12]),
    )
    return _response(202, "queued")


_ACTOR_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")


def _actor_login(value: object) -> str | None:
    """Validate a comment author login at record time (#1443)."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if _ACTOR_LOGIN_RE.fullmatch(value) else None


def _stored_argument(argument: str | None) -> str | None:
    """Fit a command argument into the store's 50-character column.

    The command is still queued (#782), but a plain cut turned an over-long
    index into a different one (#1445): sixty zeros and a 2 became finding
    #0. The ellipsis keeps the cut from reading as a number, so the worker
    answers with its usage reply.
    """
    if not argument:
        return None
    return argument if len(argument) <= 50 else argument[:49] + "\u2026"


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
    # #1900: a command added or fixed by editing a comment is a normal way
    # to invoke it; record_command dedupes on the source comment id so a
    # second edit of the same comment cannot queue it twice.
    if payload.get("action") not in ("created", "edited"):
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
    # #1442: a type=="User" record without a non-empty string login is an
    # unrecognized shape — default-deny like #703 instead of queueing a
    # command with actor=None (an anonymous review-spend trigger).
    login = user.get("login")
    if not isinstance(login, str) or not login.strip():
        return _response(202, "ignored")
    # #1919: require the commenter to be associated with the repo
    # (owner/member/collaborator). The payload's author_association is
    # present on both issue_comment and pull_request_review_comment
    # events; anything else (NONE, FIRST_TIME_CONTRIBUTOR, missing,
    # non-string) cannot queue a command.
    association = comment.get("author_association")
    if (
        not isinstance(association, str)
        or association.upper() not in TRUSTED_COMMAND_ASSOCIATIONS
    ):
        return _response(202, "ignored")
    text = comment.get("body")
    if not isinstance(text, str):
        return _response(202, "ignored")
    # #397/#2242: accept the bot's own login as the mention, so nudging
    # `@pascal-review review` queues a command instead of being silently
    # ignored. Real payloads carry no ``installation.app_slug`` (only
    # id/node_id), so that read is a fallback for installation-shaped
    # payloads; the env/default resolution in parse_pascal_command is
    # what actually fires in production.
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

    # #847: queueable comment commands still require a usable delivery id
    # after every comment ignore path above.
    refusal = _delivery_id_refusal(delivery_id)
    if refusal is not None:
        return refusal

    repository = payload.get("repository")
    installation = payload.get("installation")
    repo_name = repository.get("full_name") if isinstance(repository, dict) else None
    installation_id = installation.get("id") if isinstance(installation, dict) else None
    # #517: source_comment_id is the command's exactly-once dedupe key;
    # an invalid id must be rejected (400), not silently nulled — a NULL
    # id disables record_command's ON CONFLICT dedupe, so a redelivery
    # after a crash-before-response would queue and execute the same
    # command twice.
    source_comment_id = comment.get("id")
    if (
        not isinstance(repo_name, str)
        or isinstance(number, bool)
        or not isinstance(number, int)
        or number <= 0
        or isinstance(installation_id, bool)
        or not isinstance(installation_id, int)
        or installation_id <= 0
        or isinstance(source_comment_id, bool)
        or not isinstance(source_comment_id, int)
        or source_comment_id <= 0
    ):
        logger.warning(
            "webhook %s rejected: invalid_payload (comment command)",
            log_safe(delivery_id),
        )
        return _response(400, "invalid_payload")

    actor = login.strip()
    try:
        command_id = store.record_command(
            repo=repo_name,
            number=number,
            installation_id=installation_id,
            command=verb,
            argument=_stored_argument(argument),
            actor=_actor_login(actor),
            # #1446: an id beyond SQLite int64 is stored as NULL.
            source_comment_id=(
                source_comment_id if source_comment_id <= 2**63 - 1 else None
            ),
            # #346: GitHub allocates issue-comment and review-comment ids
            # from separate sequences, so the numeric id alone cannot
            # dedupe across the two event kinds.
            source_kind=event,
        )
    except ValueError:
        if getattr(store, "read_only", False):
            logger.error(
                "webhook %s queue_unavailable (read-only store)", log_safe(delivery_id)
            )
            return _response(503, "queue_unavailable")
        return _response(400, "invalid_payload")
    except sqlite3.Error:
        logger.error(
            "webhook %s queue_unavailable", log_safe(delivery_id), exc_info=True
        )
        return _response(503, "queue_unavailable")
    logger.info(
        "webhook %s command=%s %s#%s queued command=%s",
        log_safe(delivery_id),
        verb,
        log_safe(repo_name),
        number,
        command_id,
    )
    return _response(202, "command_queued")
