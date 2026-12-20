"""review_pr: prompt -> model -> tolerant parse -> gate -> sorted comments."""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import replace

from .budget import SpendAttemptUnsettled
from .client import chat
from .config import Settings
from .gate import (
    apply_gate,
    file_path_key,
    filter_added_line_comments,
    filter_expert_agreement,
    is_well_formed,
)
from .prompt import (
    EXPERT_SYSTEMS,
    PROMPT_VERSION_CHECKLIST,
    build_messages,
    build_messages_expert,
    build_messages_v7,
    build_messages_v8,
    build_messages_v9,
    build_messages_v11,
    build_messages_v12,
    build_messages_v14,
    build_messages_v15,
    build_messages_v16,
    build_messages_checklist,
)
from .schema import Comment
from .executor import ephemeral_workspace, parse_check_command, run_check
from .verify import VERIFY_PROMPT_VERSION, build_verify_messages

logger = logging.getLogger(__name__)

VALID_SEVERITIES = ("blocker", "major", "minor", "nit")


def _first_wins_object(pairs: list[tuple[str, object]]) -> dict:
    """JSON object builder that keeps the FIRST value for a duplicate key.

    Python's default decoder is last-wins: a duplicated ``findings`` or
    ``severity`` key silently erases the earlier (often the real)
    value — e.g. a v15 envelope with ``findings:[blocker]`` followed by
    ``findings:[]`` parsed to a false-clean APPROVE (#1608). First-wins
    makes the duplicate key a no-op instead of silent erasure.
    """
    result: dict = {}
    for key, value in pairs:
        if key not in result:
            result[key] = value
    return result


def _loads_first_wins(text: str):
    """json.loads with the shared first-wins duplicate-key policy (#1608)."""
    return json.loads(text, object_pairs_hook=_first_wins_object)


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: UTF-8 byte length // 4 (#161).

    Byte length, not char count: 8000 CJK chars estimate as 2000
    tokens by chars but cost ~8000 real tokens (3-byte UTF-8). The
    byte-based figure is a floor — ASCII text is unchanged
    (1 byte/char), so ordinary batches group exactly as before."""
    return (
        len(text.encode("utf-8", "surrogatepass")) // 4
    )  # lone surrogates (#1799): estimate, never raise


# Fixed per-call prompt overhead reserved against max_tokens_per_call
# (#161): the system prompt plus title/body/rules ride along with
# every batch but were previously uncounted, so a batch could exceed
# its token budget several-fold once overhead was added. 2000 tokens
# ≈ 8000 chars of system/rules text at the 4-chars-per-token rate.
PROMPT_OVERHEAD_TOKENS = 2000


def _group_files_for_review(
    files: list[dict], max_files_per_call: int = 2, max_tokens_per_call: int = 8000
) -> list[list[dict]]:
    """Group files into batches for per-file review.

    Strategy:
    - Large files (estimated tokens over patch + context >
      max_tokens_per_call - PROMPT_OVERHEAD_TOKENS): one per batch
    - Small files: group up to max_files_per_call per batch
    - Every batch reserves PROMPT_OVERHEAD_TOKENS for the system
      prompt/title/body/rules that ride along with each call (#161),
      so the file content budget is max_tokens_per_call minus the
      reserve (never negative: a giant single file still batches
      alone rather than vanishing).
    """
    files_with_patch = [
        f for f in files or [] if isinstance(f, dict) and f.get("patch")
    ]  # None tolerated (#163)
    if not files_with_patch:
        return []

    content_budget = max(max_tokens_per_call - PROMPT_OVERHEAD_TOKENS, 0)

    def estimate_tokens(f):
        return _estimate_tokens(f.get("patch", "") + f.get("context", ""))

    batches = []
    current_batch = []
    current_tokens = 0

    for f in files_with_patch:
        tokens = estimate_tokens(f)

        # If single file exceeds limit, put it in its own batch
        if tokens > content_budget:
            if current_batch:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0
            batches.append([f])
            continue

        # Check if adding this file would exceed limits
        if (
            len(current_batch) >= max_files_per_call
            or current_tokens + tokens > content_budget
        ):
            if current_batch:
                batches.append(current_batch)
            current_batch = [f]
            current_tokens = tokens
        else:
            current_batch.append(f)
            current_tokens += tokens

    if current_batch:
        batches.append(current_batch)

    return batches


def _builder_parser(prompt_version: str):
    """Shared prompt-version dispatch (#54): (builder, parse-kind).

    Both single-pass and per-file paths must select identically —
    per-file previously dispatched only v7/v8/v9 and silently ran
    the v6 prompt for v10/v11/v14/v15 while caching under the
    requested version.
    """
    if prompt_version == "v11":
        return build_messages_v11, "v8"
    if prompt_version == "v10":
        return build_messages_checklist, "v8"
    if prompt_version == "v9":
        return build_messages_v9, "v8"
    if prompt_version == "v8":
        return build_messages_v8, "v8"
    if prompt_version == "v7":
        return build_messages_v7, "v7"
    if prompt_version == "v12":
        return build_messages_v12, "v8"
    if prompt_version == "v14":
        return build_messages_v14, "v8"
    if prompt_version == "v15":
        return build_messages_v15, "v15"
    if prompt_version == "v16":
        return build_messages_v16, "v15"
    return build_messages, "v8"  # v8 parser tolerates findings without quotes


def _parse_versioned(kind: str, text: str, pr: dict, files_override=None) -> list[dict]:
    # files_override scopes the evidence-quote source to one batch
    # (#944): parse against the batch's own files, not the whole PR.
    parse_pr = {**pr, "files": files_override} if files_override is not None else pr
    if kind == "v7":
        return parse_findings_v7(text, parse_pr)
    if kind == "v15":
        summary, findings, extras = parse_review_v15(text, parse_pr)
        if summary and not pr.get("summary"):
            pr["summary"] = summary
        for key in ("effort", "merge_risk", "intent", "proof", "update_summary"):
            if key in extras and key not in pr:
                pr[key] = extras[key]
        return findings
    return parse_findings_v8(text, parse_pr)


def _review_files_batch(
    pr: dict, files: list[dict], settings: Settings, *, budget=None
) -> list[Comment]:
    """Review a batch of files in a single call."""
    prompt_version = settings.prompt_version
    build, kind = _builder_parser(prompt_version)
    messages = build(
        pr.get("title", ""),
        pr.get("body") or "",
        files,
        rules=pr.get("rules"),
        linked_issues=pr.get("linked_issues"),
        memory=pr.get("feedback_memory"),
        contracts=pr.get("contracts"),
    )
    kwargs = {"budget": budget} if budget is not None else {}
    text = chat(messages, settings, prompt_version, **kwargs)
    # Parse against the batch's own files (#944): the gate below already
    # scopes to the batch, but the parse used the full pr — re-joining
    # and scanning the entire PR source for every batch (quadratic),
    # and on v7 accepting evidence quotes from outside the batch (#404).
    comments = [
        c
        for c in (
            to_comment(d)
            for d in _parse_versioned(kind, text, pr, files_override=files)
        )
        if c is not None
    ]
    comments, _ = filter_added_line_comments(
        comments, [f for f in files or [] if isinstance(f, dict) and f.get("patch")]
    )
    comments = apply_gate(
        comments,
        settings.min_confidence,
        settings.allow_nits,
        settings.category_thresholds,
        max_comments=getattr(settings, "max_comments", None),
    )
    return sorted(comments, key=lambda c: c.sort_key())


def _dedupe_comments(comments: list[Comment]) -> list[Comment]:
    """Union of findings, deduped by (path, line) keeping the most severe,
    then the most confident — matching the gate's severity-first dedupe
    (#1229/#1606): a confident minor must not replace a same-line blocker."""
    seen: dict[tuple[str, int], Comment] = {}
    for c in (c for c in comments if is_well_formed(c)):
        key = (c.path, c.line)
        existing = seen.get(key)
        if existing is None or c.sort_key() < existing.sort_key():
            seen[key] = c
    return sorted(seen.values(), key=lambda c: c.sort_key())


def parse_findings(text: str) -> list[dict]:
    """Tolerantly extract the JSON array from model output."""
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = _loads_first_wins(text[start : end + 1])
    except (
        json.JSONDecodeError,
        ValueError,
        RecursionError,
    ):  # #1240 deep/huge-int model output degrades to no-findings
        return []
    return [d for d in data if isinstance(d, dict)]


def parse_findings_v7(text: str, pr: dict) -> list[dict]:
    """Parse v7 findings with mandatory evidence_quote validation.

    v7 requires every finding to quote the exact source line(s) from supplied diff/context.
    Findings without quote in supplied source are discarded by the parser.
    """
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = _loads_first_wins(text[start : end + 1])
    except (
        json.JSONDecodeError,
        ValueError,
        RecursionError,
    ):  # #1240 deep/huge-int model output degrades to no-findings
        return []
    if not isinstance(data, list):
        return []

    # Build source blobs from diff + context for verbatim check
    source_blobs = []
    for f in pr.get("files") or []:  # "files": null tolerated (#163)
        if not isinstance(f, dict):  # junk entries skipped, never crash (#163)
            continue
        patch = f.get("patch")
        context = f.get("context")
        if isinstance(patch, str) and patch:
            source_blobs.append(patch)
        if isinstance(context, str) and context:
            source_blobs.append(context)

    def _lf_only(value: str) -> str:
        # #1631: the v7 builder joins source/patch lines with LF (dropping
        # the CR of CRLF files), so a multi-line quote copied from the
        # supplied payload is LF-joined while the raw blob retains CRLF.
        # Normalize CRLF -> LF on both sides before the verbatim check.
        parts = value.split("\n")
        if any(part.endswith("\r") for part in parts):
            parts = [part[:-1] if part.endswith("\r") else part for part in parts]
        return "\n".join(parts)

    # #1506: validate against each blob individually, never the joined
    # text — a quote stitching two blobs across the synthetic "\n" seam
    # is verbatim in no supplied diff/context.
    normalized_blobs = [_lf_only(blob) for blob in source_blobs]

    valid = []
    for d in data:
        if not isinstance(d, dict):
            continue
        ev = d.get("evidence_quote")
        # v7 requires evidence_quote to be present and verbatim in source
        if not isinstance(ev, str) or not ev.strip():
            continue  # discard - v7 requires it
        normalized_ev = _lf_only(ev)
        if not any(normalized_ev in blob for blob in normalized_blobs):
            continue  # discard - must be verbatim in supplied source
        valid.append(d)
    return valid


def parse_findings_v8(text: str, pr: dict) -> list[dict]:
    """Parse v8 findings with optional evidence_quote validation (most permissive).

    v8 accepts findings with or without evidence_quote. If a quote is
    provided, it is checked verbatim against source for diagnostics
    only (#159): a mismatch is debug-logged and the finding is still
    accepted — v8 never discards (contrast parse_findings_v7, which
    discards on mismatch). Findings without quotes are always accepted,
    and with no files there is no source to check against, so nothing
    is joined or logged. The old code built the joined source text and
    then ``pass``ed on mismatch despite promising a warning — dead work
    plus a false docstring. The source join is also lazy (#2261): the
    diagnostic check only runs when DEBUG logging is enabled and a
    finding actually carries a non-blank evidence_quote, so the default
    INFO path never concatenates or scans every patch/context.
    """
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = _loads_first_wins(text[start : end + 1])
    except (
        json.JSONDecodeError,
        ValueError,
        RecursionError,
    ):  # #1240 deep/huge-int model output degrades to no-findings
        return []
    if not isinstance(data, list):
        return []

    debug_quotes = logger.isEnabledFor(logging.DEBUG)
    source_text: str | None = None
    source_built = False

    def _source_text() -> str | None:
        nonlocal source_text, source_built
        if not source_built:
            source_built = True
            source_blobs = []
            for f in pr.get("files") or []:  # "files": null tolerated (#163)
                if isinstance(f, dict):
                    patch = f.get("patch")
                    context = f.get("context")
                    if isinstance(patch, str) and patch:
                        source_blobs.append(patch)
                    if isinstance(context, str) and context:
                        source_blobs.append(context)
            source_text = "\n".join(source_blobs) if source_blobs else None
        return source_text

    valid = []
    for d in data:
        if not isinstance(d, dict):
            continue
        ev = d.get("evidence_quote")
        if debug_quotes and isinstance(ev, str) and ev.strip():
            source = _source_text()
            if source is not None and ev not in source:
                logger.debug(
                    "v8 evidence_quote not found verbatim in source; accepting anyway"
                )
        valid.append(d)
    return valid


def parse_review_v15(text: str, pr: dict) -> tuple[str, list[dict], dict]:
    """v15: object envelope {"summary", "effort"?, "merge_risk"?, "findings"}.

    Returns (summary, findings, extras) where extras carries validated
    walkthrough fields (effort int 1-5, merge_risk low|medium|high) —
    invalid/absent fields are omitted, never guessed. Tolerant: an
    object that parses is preferred; anything else falls back to the
    v8 array parser with empty summary/extras, so a model that emits a
    bare array (or garbage) still yields findings.
    """
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            data = _loads_first_wins(text[start : end + 1])
        except (
            json.JSONDecodeError,
            ValueError,
            RecursionError,
        ):  # #1240 deep/huge-int model output degrades to no-findings
            data = None
        if isinstance(data, dict):
            # Walkthrough fields are computed from the parsed dict
            # first (#1671): findings absent/non-list must not discard
            # an already-parsed summary/effort/merge_risk/intent/proof
            # — the identical envelope with findings=[] keeps them.
            summary = data.get("summary")
            extras: dict = {}
            effort = data.get("effort")
            if (
                isinstance(effort, int)
                and not isinstance(effort, bool)
                and 1 <= effort <= 5
            ):
                extras["effort"] = effort
            risk = data.get("merge_risk")
            if isinstance(risk, str) and risk.strip().lower() in (
                "low",
                "medium",
                "high",
            ):
                extras["merge_risk"] = risk.strip().lower()
            # Structured intent/proof (#659): same validation
            # posture — strings only (bools are not str, so the
            # isinstance check drops them), stripped, non-blank.
            # Caps are applied again at storage in the worker.
            for field in ("intent", "proof", "update_summary"):
                value = data.get(field)
                if isinstance(value, str) and value.strip():
                    extras[field] = value.strip()
            summary = summary if isinstance(summary, str) else ""
            raw = data.get("findings")
            if isinstance(raw, list):
                return (
                    summary,
                    [d for d in raw if isinstance(d, dict)],
                    extras,
                )
            # Valid envelope, unusable findings shape: keep the
            # walkthrough, fall back to the v8 parser for findings.
            return summary, parse_findings_v8(text, pr), extras
    return "", parse_findings_v8(text, pr), {}


# Strict ASCII numeric grammar for the float fallback (#2137): optional
# leading `-`, at least one ASCII digit before the dot and at least one
# after it when a fraction is present, then an optional exponent.
# Python's float() also accepts PEP 515 underscores ("1_0"), a leading
# "+", trailing-dot/missing-integer forms ("1.", ".0"), and non-ASCII
# digits, so those spellings must be refused before calling it.
_STRICT_FLOAT_RE = re.compile(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", re.ASCII)


def _strict_integral_float(stripped: str) -> int | None:
    """Coerce a strict ASCII numeric string to an integral int, or None."""
    if not _STRICT_FLOAT_RE.fullmatch(stripped):
        return None
    try:
        as_float = float(stripped)
    except ValueError:
        return None
    if not math.isfinite(as_float) or not as_float.is_integer():
        return None
    return int(as_float)


def _integral_string_index(raw: str) -> int | None:
    """Parse an integral index from a model string (#1604, #998).

    Mirrors the verify parser's string branch: ASCII-gated int() for
    decimal spellings, then float() for integral forms like ``"2.0"``
    or ``"1e1"``. Non-integral, non-finite, Unicode-digit, and junk
    strings stay malformed (None).
    """
    stripped = raw.strip()
    if stripped.removeprefix("-").isdecimal() and stripped.isascii():
        try:
            return int(stripped)
        except ValueError:
            return None
    return _strict_integral_float(stripped)


_PATH_ALIASES = ("path", "filename", "file_path")


def _first_usable_path(d: dict) -> str | None:
    """First usable string among path → filename → file_path (#1607).

    A non-string or blank `path` must not shadow a valid `filename`,
    mirroring the `file_path_key` idiom in engine/gate.py."""
    for key in _PATH_ALIASES:
        value = d.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def to_comment(d: dict) -> Comment | None:
    """Map one raw model dict to a Comment, clamping junk values."""
    path = _first_usable_path(d)
    # Keep the raw path so a legitimate filename with leading/trailing
    # whitespace survives the gate (#1907). Reject whitespace-only paths
    # here; the gate resolves padded model output via its stripped
    # fallback (#580).
    if path is None:
        return None
    raw_line = d.get("line")
    if raw_line is None:
        # #1607: model finding-side alias — fall back to line_number only
        # when `line` itself is absent (None is absent, not a value).
        raw_line = d.get("line_number")
    if isinstance(raw_line, bool):
        return None
    raw_confidence = d.get("confidence")
    if isinstance(raw_confidence, bool):
        return None
    if isinstance(raw_line, str) and raw_line:
        # Integral float-strings ("2.0", "1e1") coerce like the verify
        # parser's indices (#1604); plain/junk strings keep their old
        # int() behavior for decimal spellings, None otherwise.
        line = _integral_string_index(raw_line)
        if line is None:
            return None
    else:
        try:
            line = int(raw_line or 0)
        except (TypeError, ValueError, OverflowError):
            return None
        if isinstance(raw_line, float) and raw_line != line:
            return None
    if isinstance(raw_confidence, str):
        # #1269: accept only strict ASCII JSON-number spellings for
        # model-supplied confidence strings; float() also accepts
        # underscores, leading "+", surrounding whitespace and
        # non-ASCII digits ("١" -> 1.0), manufacturing certainty.
        if not _STRICT_FLOAT_RE.fullmatch(raw_confidence):
            return None
        try:
            confidence = float(raw_confidence)
        except ValueError:
            return None
    else:
        try:
            confidence = float(raw_confidence or 0.0)
        except (TypeError, ValueError, OverflowError):
            return None
    if not math.isfinite(confidence):
        return None
    # Normalize case/padding before validation (#155): the model
    # emits "BLOCKER"/" Style " freely; case-sensitive membership
    # degraded BLOCKER to "minor" (wrong sort/cap priority) and let
    # "Style" bypass the style confidence bar (case-sensitive NIT
    # match in passes_gate). Non-str severity degrades to "minor"
    # (also avoids unhashable-value TypeError on set membership).
    _sev = d.get("severity")
    _sev = _sev.strip().lower() if isinstance(_sev, str) else ""
    severity = _sev if _sev in VALID_SEVERITIES else "minor"
    suggestion = d.get("suggestion")
    if not isinstance(suggestion, str):
        suggestion = ""
    else:
        # Trim only surrounding newlines (#155): a full .strip()
        # de-indented "    return x" and broke the GitHub
        # suggestion block's suggested line.
        suggestion = suggestion.strip("\n")
        # Fence injection is dropped at the trust boundary; the payload
        # builder emits suggestions verbatim into the PR body. Length is
        # not capped: v15/v16 ask for a bare replacement of the anchored
        # line with no bound, and completion-token limits already bound
        # model output (#1633).
        if "```" in suggestion:
            suggestion = ""

    # Present-but-non-str text fields degrade like ``suggestion``
    # above instead of str()-coercing unvalidated values (#1694):
    # str() on a huge int from model JSON raises the CPython
    # digit-limit ValueError, which escaped to_comment and killed
    # the whole review. The isinstance guard makes that crash
    # unreachable; small ints/floats keep their old coercion (#363
    # tracks the garbage-text arm for containers separately).
    def _text(key, fallback=""):
        value = d.get(key)
        if value is None:
            return fallback
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                return str(value)
            except ValueError:
                return fallback
        return fallback

    title = _text("title").strip()
    body = _text("body").strip()
    # #1605: a finding with BOTH title and body blank posts a
    # contentless comment (just the `**[severity/category] **` header),
    # burning a capped comment slot while telling the author nothing.
    # Drop it here; either one present still posts (preserving the
    # #866 blank-title-with-body behavior). A suggestion still carries
    # actionable content, but `reasoning` is never rendered by the
    # emitter (#2180), so a reasoning-only finding posts the bare header
    # and is dropped too.
    if not title and not body and not suggestion:
        return None
    return Comment(
        path=path,
        line=max(line, 0),
        severity=severity,
        # Category normalized like severity (#155): stored
        # lowercased+stripped so passes_gate's NIT_CATEGORIES match
        # cannot be bypassed by case/padding.
        category=_text("category", "correctness").strip().lower() or "correctness",
        # Missing/blank title stays "" (#866): the old "untitled"
        # fallback fabricated a shared title that dedupe and
        # expert-agreement treated as genuine agreement.
        title=title,
        body=body,
        confidence=min(max(confidence, 0.0), 1.0),
        reasoning=_text("reasoning").strip(),
        suggestion=suggestion,
    )


def _exec_evidence(pr: dict, settings: Settings) -> str:
    """Optional executed-check evidence for the verify prompt (#25).

    Runs the OPERATOR-configured check command (env only, never repo
    config) as a separate subprocess in an ephemeral workspace of
    fetched head contents. Not a security sandbox (worker UID +
    network; see engine/executor.py) — operator opt-in is the trust
    decision. Returns evidence text or "" when disabled/unavailable;
    execution can never approve by itself.
    """
    command = getattr(settings, "verify_exec_cmd", None)
    if not command:
        return ""
    try:
        argv = parse_check_command(command)
    except ValueError as exc:
        logger.warning("verify exec command unparseable (%s); skipping", exc)
        return ""
    files = {}
    for f in pr.get("files") or []:  # "files": null tolerated (#163)
        if not isinstance(f, dict):
            continue
        # Canonical identity (#152): same filename-first resolution
        # the gate applies, via file_path_key (#1040).
        path = file_path_key(f)
        context = f.get("context")
        if isinstance(path, str) and path and isinstance(context, str) and context:
            files[path] = context
    if not files:
        logger.info("verify exec skipped: no fetched file contents available")
        return ""
    try:
        with ephemeral_workspace(files) as workspace:
            result = run_check(argv, workspace=workspace)
    except (OSError, ValueError) as exc:
        logger.warning(
            "verify exec workspace failed (%s); skipping", type(exc).__name__
        )
        return ""
    return result.evidence_text()


def _apply_verification(
    comments: list[Comment], pr: dict, settings: Settings, budget
) -> list[Comment]:
    findings = [
        {
            "index": i,
            "path": c.path,
            "line": c.line,
            "title": c.title,
            "body": c.body,
        }
        for i, c in enumerate(comments)
    ]
    pr_for_verify = {"title": pr.get("title") or "", "files": pr.get("files") or []}
    messages = build_verify_messages(
        pr_for_verify, findings, exec_evidence=_exec_evidence(pr, settings)
    )

    def fail(reason: str) -> list[Comment]:
        # Surfaced (#69): flag it for the caller's result record and log
        # loudly — silently returning unverified findings hid a broken
        # verifier indefinitely.
        pr["verify_failed"] = True
        logger.warning(
            "verification failed (%s); returning unverified findings", reason
        )
        return comments

    try:
        text = chat(messages, settings, VERIFY_PROMPT_VERSION, budget=budget)
    except Exception:
        return fail("verify chat failed")
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return fail("unparseable verify output")
    try:
        data = _loads_first_wins(text[start : end + 1])
    except (
        json.JSONDecodeError,
        ValueError,
        RecursionError,
    ):  # #1240 deep/huge-int model output degrades to no-findings
        return fail("invalid JSON in verify output")
    if not isinstance(data, list):
        return fail("verify verdicts not a list")
    # Per-item tolerance (#656): a cosmetic deviation in one
    # verdict (capitalized "Confirmed", digit-string index) must
    # not discard valid verdicts for the others — in particular an
    # explicit refutation. Parse tolerantly, skip only the
    # malformed item, and fail open (keep, flagged) solely for
    # indices with no usable verdict.
    verdicts = {}
    seen: set[int] = set()
    duplicated: set[int] = set()
    malformed = 0
    for item in data:
        if not isinstance(item, dict):
            malformed += 1
            continue
        idx = item.get("index")
        # Integral floats (and their string forms) coerce like
        # to_comment does for line (#998): a structured-output
        # model emitting 0.0 / "0.0" must not lose its refutation.
        # Non-integral floats stay malformed. NaN/inf: is_integer()
        # is False for NaN and raises OverflowError for inf in
        # int conversion, so check isfinite first via math.
        if isinstance(idx, float) and math.isfinite(idx) and idx.is_integer():
            idx = int(idx)
        elif isinstance(idx, str):
            stripped = idx.strip()
            if stripped.removeprefix("-").isdecimal() and stripped.isascii():
                try:
                    idx = int(stripped)
                except ValueError:
                    # Huge digit strings exceed CPython's int string
                    # conversion limit (#1967): stay malformed rather
                    # than crashing the per-item tolerance.
                    pass
            else:
                # Strict ASCII numeric grammar only (#2137): float()
                # accepts underscores/signs/non-ASCII digits ("١" -> 1.0,
                # "1_0" -> 10), so gate the spelling before converting.
                coerced = _strict_integral_float(stripped)
                if coerced is not None:
                    idx = coerced
        if isinstance(idx, bool) or not isinstance(idx, int):
            malformed += 1
            continue
        if not 0 <= idx < len(comments):
            malformed += 1
            continue
        if idx in seen:
            # Duplicate indices are malformed (#148): the earlier
            # last-win dict assignment silently kept whichever verdict
            # came last. Drop the index's verdict so its finding fails
            # open (kept, flagged) instead of trusting either copy.
            # `seen` is tracked for every in-range index BEFORE
            # verdict/evidence validation: an invalid first copy never
            # reaches `verdicts`, so checking only `verdicts` would let
            # a second valid copy through as if it were the sole verdict.
            duplicated.add(idx)
            verdicts.pop(idx, None)
            malformed += 1
            continue
        seen.add(idx)
        v = item.get("verdict")
        ev = item.get("evidence")
        if not isinstance(ev, str) or not ev.strip():
            ev = item.get("evidence_quote")
        v = v.strip().lower() if isinstance(v, str) else v
        if (
            v not in ("confirmed", "refuted")
            or not isinstance(ev, str)
            or not ev.strip()
        ):
            malformed += 1
            continue
        verdicts[idx] = (v, ev)
    uncovered = [i for i in range(len(comments)) if i not in verdicts]
    if malformed or uncovered:
        pr["verify_failed"] = True
        logger.warning(
            "verification partial (%d malformed verdict(s), %d "
            "finding(s) with no usable verdict); refutations honored, "
            "uncovered findings kept unverified",
            malformed,
            len(uncovered),
        )
    kept = []
    for i, c in enumerate(comments):
        verdict = verdicts.get(i)
        if verdict is None or verdict[0] == "confirmed":
            kept.append(c)
    if not kept:
        # Every finding explicitly refuted with evidence and none
        # uncovered: a correct outcome (verify.py documents
        # all-refuted), not a verifier failure — return [] without
        # flagging (#148). Uncovered/malformed indices keep their
        # findings above, so kept is non-empty whenever coverage is
        # incomplete; fail-open remains for those cases only.
        logger.info("verification refuted all %d finding(s)", len(comments))
        return []
    return kept


def _maybe_verify(comments, pr, settings, budget):
    """Run verification when requested (#150).

    With a budget, delegate to _apply_verification. Without one,
    flag + log that verification never ran so callers can tell
    "verified clean" from "verification never ran" — silently
    skipping hid the gap in per_file mode entirely and in
    single/experts mode whenever no budget was supplied. A no-op
    when verify is off or there is nothing to verify.
    """
    if not getattr(settings, "verify", False):
        return comments
    # Nothing to verify: no-op even without a budget (Pascal review
    # on PR#1754) — a clean result must not be flagged/logged as
    # "unverified findings".
    if not comments:
        return comments
    if budget is None:
        pr["verify_skipped"] = True
        logger.warning(
            "verification skipped (no budget); returning unverified findings"
        )
        return comments
    return _apply_verification(comments, pr, settings, budget)


def review_pr(pr: dict, settings: Settings, *, budget=None) -> list[Comment]:
    """pr: one record from data/prs.jsonl (title, body, files)."""
    pass_mode = getattr(settings, "pass_mode", "single")

    if pass_mode == "per_file":
        return review_pr_per_file(pr, settings, budget=budget)

    if pass_mode == "experts":
        return review_pr_experts(pr, settings, budget=budget)

    prompt_version = settings.prompt_version
    build, kind = _builder_parser(prompt_version)
    chat_version = prompt_version
    if pass_mode == "checklist":
        # The checklist prompt IS v10: pass_mode wins over the version
        # knob so cache keys/fingerprints attribute checklist runs to
        # v10 rather than silently running v6 under a checklist label
        # (#72). prompt_version="v10" reaches the same builder via the
        # table above, so both knobs agree there.
        build, kind = build_messages_checklist, "v8"
        chat_version = PROMPT_VERSION_CHECKLIST

    extra = {}
    if chat_version in ("v15", "v16", PROMPT_VERSION_CHECKLIST) and pr.get(
        "update_diff"
    ):
        extra["update_diff"] = pr["update_diff"]
    messages = build(
        pr.get("title", ""),
        pr.get("body") or "",
        pr.get("files") or [],
        rules=pr.get("rules"),
        linked_issues=pr.get("linked_issues"),
        memory=pr.get("feedback_memory"),
        contracts=pr.get("contracts"),
        **extra,
    )
    kwargs = {"budget": budget} if budget is not None else {}
    text = chat(messages, settings, chat_version, **kwargs)
    raw_findings = _parse_versioned(kind, text, pr)
    comments = [c for c in (to_comment(d) for d in raw_findings) if c is not None]
    comments, _ = filter_added_line_comments(comments, pr.get("files") or [])
    comments = sorted(
        apply_gate(
            comments,
            settings.min_confidence,
            settings.allow_nits,
            settings.category_thresholds,
            max_comments=getattr(settings, "max_comments", None),
        ),
        key=lambda c: c.sort_key(),
    )
    return _maybe_verify(comments, pr, settings, budget)


def _expert_categories(settings: Settings) -> list[str]:
    """Configured specialists ∩ known systems, core trio as fallback."""
    # Dedupe first occurrence wins (#1538): duplicates otherwise passed
    # the <2 fallback and the pass-counted quorum, billing duplicate
    # identical passes that the distinct-expert agreement gate then
    # dropped wholesale into a false-clean [].
    known = list(
        dict.fromkeys(
            c
            for c in getattr(settings, "expert_categories", ())
            if isinstance(c, str) and c in EXPERT_SYSTEMS
        )
    )
    return known if len(known) >= 2 else ["correctness", "security", "performance"]


def review_pr_experts(pr: dict, settings: Settings, *, budget=None) -> list[Comment]:
    """Deep mode (issue #20): specialist passes + agreement gate.

    Each configured specialist reviews the same diff under its own
    system prompt and a `for_batch`-split share of the review budget,
    so the per-review cost cap still holds across passes. Findings are
    tagged with `expert_origin`, unioned through
    `filter_expert_agreement` (≥2 distinct experts must directly agree),
    then the normal precision gate. That trades recall for precision —
    a finding only one specialist saw does not post.

    One specialist failing (route down, transport error, its own budget
    share exhausted) does not sink the review: the remaining passes
    still run through agreement. Spend-integrity failures propagate
    immediately, and if fewer passes succeed than the two-expert
    agreement quorum, the first failure propagates instead of
    silently returning a false-clean empty review.
    """
    files = [f for f in pr.get("files") or [] if isinstance(f, dict) and f.get("patch")]
    if not files:
        return []
    categories = _expert_categories(settings)
    if len(categories) < 2:
        # Degenerate config (bypassing Settings validation): fail
        # clearly here rather than misfiring the quorum raise below.
        raise RuntimeError("experts mode needs at least 2 specialist passes")
    # Mirror #1825 (review_pr_per_file): when verification is on it runs
    # as one more RPC after the specialist passes, so split the review
    # budget into categories+1 equal shares for BOTH the specialists and
    # the verify pass (#1917). Splitting only the specialists while
    # verify took the root budget let per-RPC caps sum to 2x the review
    # budget, so verify's reservation sized from the live prompt could
    # exceed the remaining budget and block the head with BudgetExceeded.
    shares = (
        len(categories) + 1 if getattr(settings, "verify", False) else len(categories)
    )
    batch_budget = budget.for_batch(shares) if budget is not None else None
    verify_budget = batch_budget

    union: list[Comment] = []
    failures: list[Exception] = []
    for category in categories:
        messages = build_messages_expert(
            pr.get("title", ""),
            pr.get("body") or "",
            files,
            category,
            rules=pr.get("rules"),
            linked_issues=pr.get("linked_issues"),
            memory=pr.get("feedback_memory"),
            contracts=pr.get("contracts"),
            update_diff=pr.get("update_diff") or None,
        )
        kwargs = {"budget": batch_budget} if budget is not None else {}
        # Parse inside the same try as the transport call (#654): a
        # parse-time crash (deep nesting, giant ints) from one expert
        # counts as that pass failing under the quorum rule below,
        # rather than propagating and killing the remaining passes.
        try:
            text = chat(messages, settings, settings.prompt_version, **kwargs)
            findings = parse_findings_v8(text, pr)
            comments = [
                replace(c, expert_origin=category)
                for c in (to_comment(f) for f in findings)
                if c is not None
            ]
        except SpendAttemptUnsettled:
            raise
        except Exception as exc:  # noqa: BLE001 — one specialist down ≠ review down
            logger.warning("expert pass %s failed (%s)", category, type(exc).__name__)
            failures.append(exc)
            continue
        union.extend(comments)
    if len(categories) - len(failures) < 2:
        # Below the agreement quorum every attributed finding would be
        # dropped anyway — surface the failure instead of a false-clean.
        # failures is non-empty here (categories >= 2 checked above),
        # but guard anyway so this path can never raise IndexError.
        if failures:
            raise failures[0]
        raise RuntimeError("experts mode needs at least 2 specialist passes")

    comments, _ = filter_added_line_comments(union, files)
    comments = filter_expert_agreement(comments, min_experts=2)
    comments = sorted(
        apply_gate(
            comments,
            settings.min_confidence,
            settings.allow_nits,
            settings.category_thresholds,
            max_comments=getattr(settings, "max_comments", None),
        ),
        key=lambda c: c.sort_key(),
    )
    return _maybe_verify(comments, pr, settings, verify_budget)


# Envelope walkthrough fields parse_review_v15 / _parse_versioned can set
# on pr (#340): parsed on a scratch copy per batch in per-file mode.
_WALKTHROUGH_KEYS = (
    "summary",
    "effort",
    "merge_risk",
    "intent",
    "proof",
    "update_summary",
)
_MERGE_RISK_ORDER = {"low": 0, "medium": 1, "high": 2}


def review_pr_per_file(pr: dict, settings: Settings, *, budget=None) -> list[Comment]:
    """Review PR by processing files in focused batches, then union + dedupe."""
    all_files = [
        f for f in pr.get("files") or [] if isinstance(f, dict) and f.get("patch")
    ]
    if not all_files:
        return []

    # Group files into batches
    batches = _group_files_for_review(all_files)
    if not batches:
        return []

    # Determine budget per batch. The verify pass (#150) runs as one
    # more RPC on top of the batches, so when verification is on the
    # review budget is split into batches+1 equal shares for BOTH the
    # batches and the verify pass (#1825). Splitting the batches by N
    # while verify took C/(N+1) let the per-RPC caps sum to more than
    # the review budget, so early batches could consume the share the
    # verification reservation needed.
    shares = len(batches) + 1 if getattr(settings, "verify", False) else len(batches)
    batch_budget = None
    if budget is not None:
        batch_budget = budget.for_batch(shares)

    all_comments = []
    # #340: parse each batch's v15/v16 envelope against a scratch copy so
    # batch 1's summary/effort/merge_risk do not permanently stick on the
    # shared pr dict; aggregate the per-batch walkthrough extras below.
    summaries: list[str] = []
    efforts: list[int] = []
    risks: list[str] = []
    first_strings: dict[str, str] = {}
    for batch in batches:
        scratch = {key: value for key, value in pr.items() if key not in _WALKTHROUGH_KEYS}
        batch_comments = _review_files_batch(
            scratch, batch, settings, budget=batch_budget
        )
        all_comments.extend(batch_comments)
        summary = scratch.get("summary")
        if isinstance(summary, str) and summary.strip():
            summaries.append(summary.strip())
        effort = scratch.get("effort")
        if isinstance(effort, int) and not isinstance(effort, bool):
            efforts.append(effort)
        risk = scratch.get("merge_risk")
        if risk in _MERGE_RISK_ORDER:
            risks.append(risk)
        for key in ("intent", "proof", "update_summary"):
            value = scratch.get(key)
            if isinstance(value, str) and value.strip() and key not in first_strings:
                first_strings[key] = value
    # One whole-PR walkthrough from every batch: summaries are joined in
    # batch order, effort is the max estimate, merge_risk the highest of
    # low/medium/high. Caller-provided values still win.
    if summaries and not pr.get("summary"):
        pr["summary"] = " ".join(dict.fromkeys(summaries))
    if efforts and "effort" not in pr:
        pr["effort"] = max(efforts)
    if risks and "merge_risk" not in pr:
        pr["merge_risk"] = max(risks, key=_MERGE_RISK_ORDER.__getitem__)
    for key, value in first_strings.items():
        pr.setdefault(key, value)

    # Union + dedupe by (path, line), keeping highest confidence,
    # then re-apply the per-PR cap (#149), then verify the capped
    # union (#150): the cap ran per batch in _review_files_batch, so
    # without the re-cap the union multiplies it by the batch count;
    # per_file mode previously never verified at all. The verify pass
    # gets its own budget share -- batches+1 equal shares -- when the
    # budget supports splitting.
    comments = _dedupe_comments(all_comments)
    max_comments = getattr(settings, "max_comments", None)
    if max_comments is not None:
        if (
            isinstance(max_comments, bool)
            or not isinstance(max_comments, int)
            or max_comments <= 0
        ):
            raise ValueError("max_comments must be a positive integer or None")
        if len(comments) > max_comments:
            comments = sorted(comments, key=lambda c: c.sort_key())[:max_comments]
    if budget is not None and hasattr(budget, "for_batch"):
        verify_budget = budget.for_batch(shares)
    else:
        verify_budget = budget
    return _maybe_verify(comments, pr, settings, verify_budget)
