"""review_pr: prompt -> model -> tolerant parse -> gate -> sorted comments."""

from __future__ import annotations

import json
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace

from .budget import SpendAttemptUnsettled, SpendBreachError
from .client import chat
from .config import Settings
from .gate import (
    apply_gate,
    dedupe,
    file_path_key,
    filter_added_line_comments,
    filter_expert_agreement,
    gate_rejection_reason,
)
from .prompt import (
    EXPERT_SYSTEMS,
    EXPERTS_PROMPT_VERSION,
    PROMPT_VERSION_CHECKLIST,
    build_messages,
    cut_paths,
    build_expert_messages,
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
from .prompt import build_payload_files
from .schema import Comment
from .executor import ephemeral_workspace, parse_check_command, run_check
from .verify import VERIFY_PROMPT_VERSION, build_verify_messages

logger = logging.getLogger(__name__)

VALID_SEVERITIES = ("blocker", "major", "minor", "nit")

# Bound on concurrent specialist/batch passes (#1309): independent
# model calls run in parallel, but never unboundedly many at once.
_MAX_PARALLEL_PASSES = 4


def _map_parallel(fn, items):
    """Run ``fn(item)`` on a small bounded pool, returning results in
    input order (#1309). A single item runs inline without a thread.

    The first exception cancels every pass that has not started, so a
    spend-integrity failure stops further paid calls. Calls already in
    flight finish first: they have been sent and must settle."""
    items = list(items)
    workers = min(_MAX_PARALLEL_PASSES, len(items))
    if workers <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="review-pass"
    ) as executor:
        futures = [executor.submit(fn, item) for item in items]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            # Waits for calls in flight: each holds a spend reservation that
            # must settle before the job's failure is recorded.
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        return [future.result() for future in futures]


# Trust-boundary caps and sanitization for model-supplied comment text
# (#212). GitHub rejects comment bodies over 65,536 characters, which
# would sink the whole review POST; title/category newlines break the
# first-line ``**[severity/category] Title**`` contract every parser
# relies on. Body is capped well under the git-host limit so the
# header and a suggestion block still fit.
MAX_TITLE_CHARS = 300
MAX_BODY_CHARS = 60000
MAX_CATEGORY_CHARS = 64
_TRUNCATED_SUFFIX = " … [truncated]"


def _truncate_field(value: str, limit: int) -> str:
    """Cap a text field at `limit` chars, marking the cut (#212)."""
    if len(value) <= limit:
        return value
    keep = limit - len(_TRUNCATED_SUFFIX)
    if keep <= 0:
        return value[:limit]
    return value[:keep].rstrip() + _TRUNCATED_SUFFIX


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


def _loads_first_json_object(text: str) -> dict | None:
    """First decodable JSON object envelope in model output (#721).

    Prose before/after the v15/v16 envelope may contain braces (``hope
    {this helps}`` or a leading ``{draft}``). Slicing from the first
    ``{`` to the last ``}`` pulls those braces into the JSON text and
    fails the decode, silently dropping summary/effort/merge_risk/
    intent/proof. Try ``raw_decode`` at each ``{`` instead: prefer the
    first object carrying the envelope's ``findings``/``summary`` key
    so an unrelated small JSON object in prose cannot shadow it, fall
    back to the first decodable object, and return None when nothing
    decodes.
    """
    decoder = json.JSONDecoder(object_pairs_hook=_first_wins_object)
    fallback: dict | None = None
    pos = text.find("{")
    while pos != -1:
        try:
            value, _end = decoder.raw_decode(text, pos)
        except (json.JSONDecodeError, ValueError, RecursionError):
            # ValueError covers digit-limited huge ints; RecursionError
            # covers deeply nested output (#1240/#1967).
            pos = text.find("{", pos + 1)
            continue
        if isinstance(value, dict):
            if "findings" in value or "summary" in value:
                return value
            if fallback is None:
                fallback = value
        pos = text.find("{", pos + 1)
    return fallback


def _loads_first_json_array(text: str) -> list | None:
    """First decodable top-level JSON array in model output (#720).

    Prose around the array may itself contain brackets — a leading
    label like ``Verdicts [verify]:`` or a trailing citation like
    ``[1]``. Slicing from the first ``[`` to the last ``]`` pulls those
    brackets into the JSON text and fails the decode. Instead try
    ``raw_decode`` at each ``[`` and prefer the first array shaped like
    the payload (empty or containing an object), falling back to the
    first decodable array; None when nothing decodes. Decoding starts
    at the array itself, so nested brackets inside JSON strings are
    handled by the decoder, not a bracket scan.
    """
    decoder = json.JSONDecoder(object_pairs_hook=_first_wins_object)
    fallback: list | None = None
    pos = text.find("[")
    while pos != -1:
        try:
            value, _end = decoder.raw_decode(text, pos)
        except (json.JSONDecodeError, ValueError, RecursionError):
            # ValueError covers digit-limited huge ints; RecursionError
            # covers deeply nested output (#1240/#1967) — never crash
            # the tolerant verify parser.
            pos = text.find("[", pos + 1)
            continue
        if isinstance(value, list):
            if not value or any(isinstance(item, dict) for item in value):
                return value
            if fallback is None:
                fallback = value
        pos = text.find("[", pos + 1)
    return fallback


def _extract_json_container(text: str, opener: str, want: type):
    """Extract the first parseable JSON container of type `want` (#220).

    Scans from every `opener` (`[` or `{`) with ``JSONDecoder.raw_decode``
    so bracketed prose around the payload (citations like ``[1]`` before
    the array, trailing markers like ``[ok]``) no longer corrupts the
    first-bracket-to-last-bracket slice and yields a false-clean [].
    Non-dict-only arrays are skipped as prose; empty arrays and arrays
    with at least one dict are accepted. Deep/huge-int output still
    fails closed (None) as before (#1240).
    """
    decoder = json.JSONDecoder(object_pairs_hook=_first_wins_object)
    idx = 0
    while True:
        start = text.find(opener, idx)
        if start == -1:
            return None
        idx = start + 1
        try:
            value, _end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        except (ValueError, RecursionError):
            return None
        if not isinstance(value, want):
            continue
        if want is list and value and not any(isinstance(x, dict) for x in value):
            continue
        return value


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


def _normalized_patch_files(pr: object) -> list[dict]:
    """Files with a usable string patch, or [] for any malformed shape (#1459).

    review_pr_experts and review_pr_per_file both previously iterated
    ``pr.get("files") or []`` and trusted each entry's patch/context to
    be strings; malformed inputs crashed before the tolerant prompt
    builder could drop them (unlike single-pass mode).
    """
    if not isinstance(pr, dict):
        return []
    raw = pr.get("files")
    out: list[dict] = []
    for f in raw if isinstance(raw, (list, tuple)) else []:
        if not isinstance(f, dict):
            continue
        patch = f.get("patch")
        if not isinstance(patch, str) or not patch:
            continue
        if "context" in f and not isinstance(f.get("context"), str):
            # Normalise every present non-str context, including explicit
            # None (#1459 Pascal review); an absent key stays absent.
            f = {**f, "context": ""}
        out.append(f)
    return out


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
    # #1459: malformed entries (non-dict, non-str patch/context) must be
    # dropped here too, not only by the callers — this helper is also
    # called directly and by tests.
    files_with_patch = []
    for f in files if isinstance(files, (list, tuple)) else []:
        if not isinstance(f, dict):
            continue
        patch = f.get("patch")
        if not isinstance(patch, str) or not patch:
            continue
        if "context" in f and not isinstance(f.get("context"), str):
            # Normalise explicit None too (#1459 Pascal review).
            f = {**f, "context": ""}
        files_with_patch.append(f)
    if not files_with_patch:
        return []

    content_budget = max(max_tokens_per_call - PROMPT_OVERHEAD_TOKENS, 0)

    def estimate_tokens(f):
        # #722: patch/context may be malformed (non-str) in externally
        # supplied file records; only concatenate strings.
        patch = f.get("patch") if isinstance(f.get("patch"), str) else ""
        context = f.get("context") if isinstance(f.get("context"), str) else ""
        return _estimate_tokens(patch + context)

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


class UnparseableReviewError(ValueError):
    """Model output was not a parseable review payload (#844).

    Distinct from a parseable-empty result (`[]` / `{"findings": []}`):
    callers must block/refuse rather than treat the PR as vetted-clean.
    """


def _has_parseable_review_output(kind: str, text: object) -> bool:
    """True when model output is a usable review payload (#844).

    A parseable empty array (or a v15 envelope whose ``findings`` is a
    list) is valid and yields zero findings; malformed JSON, prose-only
    garbage, or an envelope with a wrong-shape/missing ``findings`` is
    not a vetted-clean review.
    """
    if not isinstance(text, str):
        return False
    if kind == "v15":
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                data = _loads_first_wins(text[start : end + 1])
            except (json.JSONDecodeError, ValueError, RecursionError):
                data = None
            if isinstance(data, dict):
                return isinstance(data.get("findings"), list)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return False
    try:
        data = _loads_first_wins(text[start : end + 1])
    except (json.JSONDecodeError, ValueError, RecursionError):
        return False
    return isinstance(data, list)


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
    pr: dict,
    files: list[dict],
    settings: Settings,
    *,
    budget=None,
    rejected_out: list[dict[str, str]] | None = None,
) -> list[Comment]:
    """Review a batch of files in a single call.

    ``rejected_out`` collects this batch's discards (#845) instead of
    mutating ``pr["rejected_findings"]``: batches run concurrently, so the
    caller owns the shared pr dict and merges each batch's own list in
    batch order on the main thread.
    """
    prompt_version = settings.prompt_version
    build, kind = _builder_parser(prompt_version)
    # #1393: if the payload builder drops every file (e.g. non-string
    # patches), skip the billed call instead of sending an empty payload.
    if not build_payload_files(files):
        # #3110: the batch still has patched files the model never saw
        # (path cap, failed normalize), so record them here too. Pass modes
        # record before they dispatch, but a direct caller of this batch
        # helper must not turn an empty payload into a false-clean [].
        unread = pr.get("unread_files")
        unread = list(unread) if isinstance(unread, list) else []
        for path in cut_paths(files):
            if path not in unread:
                unread.append(path)
        pr["unread_files"] = unread
        return []
    extra = {}
    if prompt_version in ("v15", "v16") and isinstance(pr.get("update_diff"), list):
        # #830: forward the follow-up diff in per_file mode too, scoped
        # to this batch's files so each batch gets only its own changes
        # (no N-way duplication of the whole update_diff).
        batch_paths = {file_path_key(f) for f in files or [] if isinstance(f, dict)}
        scoped = [
            f
            for f in pr["update_diff"]
            if isinstance(f, dict) and file_path_key(f) in batch_paths
        ]
        if scoped:
            extra["update_diff"] = scoped
    messages = build(
        pr.get("title", ""),
        pr.get("body") or "",
        files,
        rules=pr.get("rules"),
        linked_issues=pr.get("linked_issues"),
        memory=pr.get("feedback_memory"),
        contracts=pr.get("contracts"),
        **extra,
    )
    kwargs = {"budget": budget} if budget is not None else {}
    text = chat(messages, settings, prompt_version, **kwargs)
    if not _has_parseable_review_output(kind, text):
        raise UnparseableReviewError(
            f"model returned unparseable review output ({kind})"
        )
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
    comments, anchor_rejected = filter_added_line_comments(
        comments,
        [
            f
            for f in files or []
            if isinstance(f, dict)
            and isinstance(f.get("patch"), str)
            and f.get("patch")
        ],
    )
    gated = apply_gate(
        comments,
        settings.min_confidence,
        settings.allow_nits,
        settings.category_thresholds,
        max_comments=getattr(settings, "max_comments", None),
    )
    rejected = list(anchor_rejected) + _gate_rejections(comments, settings, gated)
    if rejected_out is not None:
        rejected_out.extend(rejected)
    else:
        _record_rejections(pr, rejected)
    return sorted(gated, key=lambda c: c.sort_key())


def _dedupe_comments(comments: list[Comment]) -> list[Comment]:
    """Union of findings, deduped with the gate's exact semantics (#724).

    Per-file mode unions batches; collapsing only exact (path, line) let
    ±3-line and same-file identical-title duplicates from different
    batches post where single and experts modes would drop them. Delegating
    to gate.dedupe keeps the severity-first ordering (#1229/#1606), the
    malformed-input filter, and the same-file title clause (#154).
    """
    return dedupe(comments)


def parse_findings(text: str) -> list[dict]:
    """Tolerantly extract the JSON array from model output."""
    data = _extract_json_container(text, "[", list)
    if data is None:
        return []
    return [d for d in data if isinstance(d, dict)]


def parse_findings_v7(text: str, pr: dict) -> list[dict]:
    """Parse v7 findings with mandatory evidence_quote validation.

    v7 requires every finding to quote the exact source line(s) from supplied diff/context.
    Findings without quote in supplied source are discarded by the parser.
    """
    data = _extract_json_container(text, "[", list)
    if data is None:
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
    data = _extract_json_container(text, "[", list)
    if data is None:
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


def _has_parseable_expert_output(text: object) -> bool:
    """True when an expert pass returned a parseable findings array or
    review envelope (#406).

    ``parse_findings_v8`` degrades garbage/prose to ``[]`` — the same
    value as a genuine clean pass. Experts mode must tell the two apart:
    unparseable output counts as that specialist failing, so the quorum
    check surfaces the failure instead of a false-clean approval.
    """
    if not isinstance(text, str):
        return False
    for opener, closer in (("[", "]"), ("{", "}")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start == -1 or end <= start:
            continue
        try:
            data = _loads_first_wins(text[start : end + 1])
        except (TypeError, ValueError, RecursionError):
            continue
        # Finding-shaped only (#406 review): "upstream timeout [500]" or
        # "lines [10, 20]" slices to a JSON list of scalars and must not
        # count as a clean findings pass; an envelope must carry a
        # findings list too, not just a summary key.
        if isinstance(data, list):
            if all(isinstance(item, dict) for item in data):
                return True
        if isinstance(data, dict) and isinstance(data.get("findings"), list):
            return True
    return False


def parse_review_v15(text: str, pr: dict) -> tuple[str, list[dict], dict]:
    """v15: object envelope {"summary", "effort"?, "merge_risk"?, "findings"}.

    Returns (summary, findings, extras) where extras carries validated
    walkthrough fields (effort int 1-5, merge_risk low|medium|high) —
    invalid/absent fields are omitted, never guessed. Tolerant: an
    object that parses is preferred; anything else falls back to the
    v8 array parser with empty summary/extras, so a model that emits a
    bare array (or garbage) still yields findings.
    """
    if "{" in text:
        data = _loads_first_json_object(text)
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
            # #639: only an absent line defaults to 0; falsy malformed
            # containers ("", [], {}) must be dropped like their
            # non-empty siblings rather than coerced via `or`.
            line = int(0 if raw_line is None else raw_line)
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
            confidence = float(0.0 if raw_confidence is None else raw_confidence)
        except (TypeError, ValueError, OverflowError):
            return None
    if not math.isfinite(confidence):
        return None
    # #509: out-of-range confidence is rejected, not clamped. Clamping
    # >1 up to 1.0 promoted a 0-10-scale model value (5/10 = a coin
    # flip) to manufactured certainty that passed the strictest
    # nit/style gates; [0, 1] is the only valid scale.
    if not 0.0 <= confidence <= 1.0:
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
        # #298: a suggestion replaces ONE anchored line — internal
        # newlines/CRs break that contract, the local --fix applier
        # silently skips them, and they post as mangled multi-line
        # blocks, so drop them here alongside fence injection.
        # Whitespace-only replacements (#1633, #2629) are dropped at the
        # trust boundary too: the emitter skips them (#1522), so keeping
        # one alive with blank title/body would emit a bare header.
        if (
            "```" in suggestion
            or "\n" in suggestion
            or "\r" in suggestion
            or not suggestion.strip()
        ):
            suggestion = ""
        # #2629: a whitespace-only replacement carries no content. The
        # #1605 contentless check below must treat it as absent so it
        # cannot keep a blank title/body finding alive and post a bare
        # header after the emitter drops the suggestion (#1522).
        if not suggestion.strip():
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

    # #212: collapse whitespace/newlines in the single-line fields so a
    # model-supplied newline cannot forge a second header line or break
    # the first-line severity/category/title parsers, and cap every
    # field so one oversized finding cannot sink the review POST.
    title = _truncate_field(" ".join(_text("title").split()), MAX_TITLE_CHARS)
    body = _truncate_field(_text("body").strip(), MAX_BODY_CHARS)
    category = _truncate_field(
        " ".join(_text("category", "correctness").split()).lower() or "correctness",
        MAX_CATEGORY_CHARS,
    )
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
        # Category normalized like severity (#155/#212): stored
        # lowercased, whitespace-collapsed and capped so passes_gate's
        # NIT_CATEGORIES match cannot be bypassed by case/padding and
        # newlines cannot break the header line.
        category=category,
        # Missing/blank title stays "" (#866): the old "untitled"
        # fallback fabricated a shared title that dedupe and
        # expert-agreement treated as genuine agreement.
        title=title,
        body=body,
        confidence=confidence,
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
        # #443: the executor contract requires full head content; a file
        # cut mid-text by the context char budget would fabricate false
        # check failures, so it is excluded from the workspace.
        if f.get("context_truncated") is True:
            continue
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

    def fail(reason: str) -> list[Comment]:
        # Surfaced (#69): flag it for the caller's result record and log
        # loudly — silently returning unverified findings hid a broken
        # verifier indefinitely.
        pr["verify_failed"] = True
        logger.warning(
            "verification failed (%s); returning unverified findings", reason
        )
        return comments

    # #1312: prompt construction is part of the documented fail-open
    # verifier — an unserializable/deep Comment field (or exec evidence)
    # must flag and return unverified findings, not crash the review
    # with a raw TypeError/RecursionError from json.dumps.
    try:
        messages = build_verify_messages(
            pr_for_verify, findings, exec_evidence=_exec_evidence(pr, settings)
        )
    except Exception:  # noqa: BLE001 — fail-open contract
        return fail("verify prompt build failed")

    try:
        text = chat(messages, settings, VERIFY_PROMPT_VERSION, budget=budget)
    except (SpendAttemptUnsettled, SpendBreachError):
        # Spend-integrity failures are terminal/deliberate state, never an
        # ordinary verify failure (#337, #668): let the worker map them.
        raise
    except SpendAttemptUnsettled:
        # #337: spend-integrity failures are never swallowed — the
        # request may have been accepted/billed, so the worker's
        # SpendAttemptUnsettled handler (retry_later awaiting
        # reconciliation, else blocked) must see it. Ordinary provider
        # errors keep the deliberate fail-open below.
        raise
    except Exception:
        return fail("verify chat failed")
    if "[" not in text:
        return fail("unparseable verify output")
    data = _loads_first_json_array(text)
    if data is None:
        return fail("invalid JSON in verify output")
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


def _record_rejections(pr: dict, rejected: list[dict[str, str]]) -> None:
    """Append reviewer discards to ``pr["rejected_findings"]`` (#845).

    The worker's no-APPROVE decision reads this list; without it the
    reviewer's anchor/gate drops vanished and an all-discarded review
    looked identical to a genuinely clean one.
    """
    if not rejected:
        return
    bucket = pr.setdefault("rejected_findings", [])
    if isinstance(bucket, list):
        bucket.extend(rejected)


def _gate_rejections(
    comments: list[Comment], settings: Settings, gated: list[Comment]
) -> list[dict[str, str]]:
    """Findings in ``comments`` that the gate kept out of ``gated``.

    Includes those cut by ``max_comments``: verification may still drop
    every survivor, and the result must not look clean then. Duplicates of
    a kept finding are not rejections (dedupe drops them, and they have no
    distinct identity to report).

    The set is computed once — ``comments`` minus ``gated`` — and each
    dropped comment is classified exactly once: ``over_max_comments`` when
    it survives the uncapped gate, otherwise ``gate_rejection_reason``.
    Building a cap list and a reason list from two different predicates
    recorded a finding twice with conflicting reasons.
    """
    uncapped = apply_gate(
        comments,
        settings.min_confidence,
        settings.allow_nits,
        settings.category_thresholds,
    )
    kept = {id(c) for c in gated}
    reported = {id(c) for c in uncapped if id(c) in kept}
    rejected = []
    for c in uncapped:
        if id(c) in kept:
            continue
        reported.add(id(c))
        rejected.append({"title": c.title, "reason": "over_max_comments"})
    for c in comments:
        if id(c) in reported:
            continue
        # ``gate_rejection_reason`` mirrors the gate on the updated
        # thresholds (#338), so a comment it flags really was dropped.
        reason = gate_rejection_reason(
            c,
            settings.min_confidence,
            settings.allow_nits,
            settings.category_thresholds,
        )
        if reason is not None:
            reported.add(id(c))
            rejected.append({"title": c.title, "reason": reason})
    return rejected


def review_pr(pr: dict, settings: Settings, *, budget=None) -> list[Comment]:
    """pr: one record from data/prs.jsonl (title, body, files)."""
    pass_mode = getattr(settings, "pass_mode", "single")

    # #3110: record the path cap's cuts before dispatching to any pass mode,
    # so no mode's own early return (no files, no batches, an empty payload)
    # can leave the list unset and let delivery post a false APPROVE
    # (#1220/#3108). Each mode still recomputes this against the files it
    # actually sends, so a mode that scopes the file list stays accurate.
    pr["unread_files"] = cut_paths(pr.get("files") or [])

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

    # Every builder accepts update_diff (#2419): forwarding is no longer
    # gated per version, so a follow-up round cannot pay for the compare
    # fetch and then drop it (the #810/#830 dead-scoping class). The
    # shared builder appends the neutral follow-up scope by default.
    extra = {}
    if pr.get("update_diff"):
        extra["update_diff"] = pr["update_diff"]
    # #1220: record files whose patch the prompt builder cuts short so
    # the worker never approves a diff the model did not fully see.
    pr["unread_files"] = cut_paths(pr.get("files") or [])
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
    if not _has_parseable_review_output(kind, text):
        raise UnparseableReviewError(
            f"model returned unparseable review output ({kind})"
        )
    raw_findings = _parse_versioned(kind, text, pr)
    comments = [c for c in (to_comment(d) for d in raw_findings) if c is not None]
    comments, anchor_rejected = filter_added_line_comments(
        comments, pr.get("files") or []
    )
    gated = apply_gate(
        comments,
        settings.min_confidence,
        settings.allow_nits,
        settings.category_thresholds,
        max_comments=getattr(settings, "max_comments", None),
    )
    _record_rejections(
        pr, list(anchor_rejected) + _gate_rejections(comments, settings, gated)
    )
    comments = sorted(gated, key=lambda c: c.sort_key())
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
    files = _normalized_patch_files(pr)
    # #3110: record the cuts before ANY early return below, so a batch
    # whose payload the path cap empties can never skip the unread record
    # that stops delivery posting a false APPROVE (#1220/#3108).
    pr["unread_files"] = cut_paths(files)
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
    pr["unread_files"] = cut_paths(files)

    union: list[Comment] = []
    failures: list[Exception] = []

    # Every specialist reviews the same diff, so shape and serialize the
    # shared user payload once for the whole pass set (#525), then pair it
    # with each specialist's system prompt.
    expert_messages = build_expert_messages(
        pr.get("title", ""),
        pr.get("body") or "",
        files,
        categories,
        rules=pr.get("rules"),
        linked_issues=pr.get("linked_issues"),
        memory=pr.get("feedback_memory"),
        contracts=pr.get("contracts"),
        update_diff=pr.get("update_diff") or None,
    )

    def run_expert_pass(category: str):
        messages = expert_messages[category]
        kwargs = {"budget": batch_budget} if budget is not None else {}
        # Parse inside the same try as the transport call (#654): a
        # parse-time crash (deep nesting, giant ints) from one expert
        # counts as that pass failing under the quorum rule below,
        # rather than propagating and killing the remaining passes.
        try:
            text = chat(messages, settings, EXPERTS_PROMPT_VERSION, **kwargs)
            findings = parse_findings_v8(text, pr)
            if not _has_parseable_expert_output(text):
                # #406: garbage output is a failed specialist pass, not a
                # clean one — quorum accounting below decides whether the
                # review can proceed.
                raise ValueError(f"expert pass {category} returned unparseable output")
            comments = [
                replace(c, expert_origin=category)
                for c in (to_comment(f) for f in findings)
                if c is not None
            ]
        except (SpendAttemptUnsettled, SpendBreachError):
            # Spend-integrity failures must not be swallowed as an ordinary
            # failed specialist pass (#337, #668).
            raise
        except Exception as exc:  # noqa: BLE001 — one specialist down ≠ review down
            logger.warning("expert pass %s failed (%s)", category, type(exc).__name__)
            return None, exc
        return comments, None

    # Specialists are independent calls (#1309): run them on a bounded
    # pool but collect in category order so findings/failures stay
    # deterministic. A spend-integrity failure cancels the passes that
    # have not started and propagates.
    results = _map_parallel(run_expert_pass, categories)
    for comments, exc in results:
        if exc is not None:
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

    comments, anchor_rejected = filter_added_line_comments(union, files)
    agreed = filter_expert_agreement(comments, min_experts=2)
    gated = apply_gate(
        agreed,
        settings.min_confidence,
        settings.allow_nits,
        settings.category_thresholds,
        max_comments=getattr(settings, "max_comments", None),
    )
    _record_rejections(
        pr, list(anchor_rejected) + _gate_rejections(agreed, settings, gated)
    )
    comments = sorted(gated, key=lambda c: c.sort_key())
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
    all_files = _normalized_patch_files(pr)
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

    # Every batch builds its own prompt with its own caps, so the cuts are
    # per batch; no prompt here ever holds the full file list.
    pr["unread_files"] = [p for batch in batches for p in cut_paths(batch)]

    # #339: isolate per-batch failures like experts mode — a permanent
    # per-batch failure (e.g. a provider 400 on one batch's content)
    # must not discard findings from batches that already succeeded.
    # Spend-integrity failures propagate immediately; other failures are
    # logged and collected, and only raised (the first one) when every
    # batch failed, so a total failure still surfaces to the worker.
    all_comments = []
    # #340: parse each batch's v15/v16 envelope against a scratch copy so
    # batch 1's summary/effort/merge_risk do not permanently stick on the
    # shared pr dict; aggregate the per-batch walkthrough extras below.
    summaries: list[str] = []
    efforts: list[int] = []
    risks: list[str] = []
    first_strings: dict[str, str] = {}
    failures: list[Exception] = []

    def run_batch(batch):
        # #1311: isolate each batch like experts mode (#654) — one
        # batch's provider/transport/parse failure must not discard
        # findings already paid for by sibling batches. Spend-integrity
        # failures still propagate, and a review where every batch failed
        # propagates the first failure instead of returning a false-clean
        # empty result.
        scratch = {
            key: value for key, value in pr.items() if key not in _WALKTHROUGH_KEYS
        }
        scratch["rejected_findings"] = []
        try:
            comments = _review_files_batch(
                scratch, batch, settings, budget=batch_budget, rejected_out=None
            )
            return (comments, scratch), None
        except (SpendAttemptUnsettled, SpendBreachError):
            # Spend-integrity failures must not be swallowed as an ordinary
            # failed batch (#337, #668, #3120).
            raise
        except Exception as exc:  # noqa: BLE001 — one batch down ≠ review down
            paths = [file_path_key(f) for f in batch if isinstance(f, dict)]
            logger.warning(
                "per-file batch failed (%s) for %s", type(exc).__name__, paths
            )
            return None, exc

    # Batches are independent calls (#1309): run them on a bounded pool
    # and collect in batch order so the union stays deterministic.
    for batch, (outcome, exc) in zip(batches, _map_parallel(run_batch, batches)):
        if exc is not None:
            failures.append(exc)
            # #3109: a failed batch's files were never sent to any model, yet
            # the #1311 isolation keeps surviving batches' results — when
            # those are clean the worker takes the "truly clean" APPROVE
            # branch. Mark the failed batch's files unread so APPROVE is
            # suppressed; the worker still posts surviving findings.
            pr["unread_files"].extend(
                p
                for p in (file_path_key(f) for f in batch if isinstance(f, dict))
                if p and p not in pr["unread_files"]
            )
            continue
        batch_comments, scratch = outcome
        all_comments.extend(batch_comments)
        _record_rejections(pr, scratch["rejected_findings"])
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
    if len(failures) == len(batches) and failures:
        raise failures[0]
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
            capped = sorted(comments, key=lambda c: c.sort_key())[:max_comments]
            # #3122: the union cap drops findings the batches already
            # gated in. Record them like _gate_rejections does, so a
            # verify pass that refutes every survivor cannot make the
            # review look clean when a gated finding was only cut here.
            kept_ids = {id(c) for c in capped}
            _record_rejections(
                pr,
                [
                    {"title": c.title, "reason": "over_max_comments"}
                    for c in comments
                    if id(c) not in kept_ids
                ],
            )
            comments = capped
    if budget is not None and hasattr(budget, "for_batch"):
        verify_budget = budget.for_batch(shares)
    else:
        verify_budget = budget
    return _maybe_verify(comments, pr, settings, verify_budget)
