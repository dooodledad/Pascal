"""review_pr: prompt -> model -> tolerant parse -> gate -> sorted comments."""
from __future__ import annotations

import json
import logging
import math
from dataclasses import replace

from .budget import SpendAttemptUnsettled
from .client import chat
from .config import Settings
from .gate import apply_gate, filter_added_line_comments, filter_expert_agreement
from .prompt import EXPERT_SYSTEMS, PROMPT_VERSION_CHECKLIST, build_messages, build_messages_expert, build_messages_v7, build_messages_v8, build_messages_v9, build_messages_v11, build_messages_v12, build_messages_v14, build_messages_v15, build_messages_v16, build_messages_checklist
from .schema import Comment
from .executor import ephemeral_workspace, parse_check_command, run_check
from .verify import VERIFY_PROMPT_VERSION, build_verify_messages

logger = logging.getLogger(__name__)

VALID_SEVERITIES = ("blocker", "major", "minor", "nit")




def _group_files_for_review(files: list[dict], max_files_per_call: int = 2, max_tokens_per_call: int = 8000) -> list[list[dict]]:
    """Group files into batches for per-file review.
    
    Strategy:
    - Large files (patch > max_tokens_per_call): one per batch
    - Small files: group up to max_files_per_call per batch
    """
    files_with_patch = [f for f in files if f.get("patch")]
    if not files_with_patch:
        return []
    
    # Estimate token count per file (rough approximation: 4 chars ≈ 1 token)
    def estimate_tokens(f):
        patch = f.get("patch", "")
        context = f.get("context", "")
        return (len(patch) + len(context)) // 4
    
    batches = []
    current_batch = []
    current_tokens = 0
    
    for f in files_with_patch:
        tokens = estimate_tokens(f)
        
        # If single file exceeds limit, put it in its own batch
        if tokens > max_tokens_per_call:
            if current_batch:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0
            batches.append([f])
            continue
        
        # Check if adding this file would exceed limits
        if len(current_batch) >= max_files_per_call or current_tokens + tokens > max_tokens_per_call:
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
        summary, findings, extras = parse_review_v15(text, pr)
        if summary and not pr.get("summary"):
            pr["summary"] = summary
        for key in ("effort", "merge_risk", "intent", "proof"):
            if key in extras and key not in pr:
                pr[key] = extras[key]
        return findings
    return parse_findings_v8(text, parse_pr)


def _review_files_batch(pr: dict, files: list[dict], settings: Settings, *, budget=None) -> list[Comment]:
    """Review a batch of files in a single call."""
    prompt_version = settings.prompt_version
    build, kind = _builder_parser(prompt_version)
    messages = build(pr.get("title", ""), pr.get("body") or "", files, rules=pr.get("rules"), linked_issues=pr.get("linked_issues"), memory=pr.get("feedback_memory"), contracts=pr.get("contracts"))
    kwargs = {"budget": budget} if budget is not None else {}
    text = chat(messages, settings, prompt_version, **kwargs)
    # Parse against the batch's own files (#944): the gate below already
    # scopes to the batch, but the parse used the full pr — re-joining
    # and scanning the entire PR source for every batch (quadratic),
    # and on v7 accepting evidence quotes from outside the batch (#404).
    comments = [c for c in (to_comment(d) for d in _parse_versioned(kind, text, pr, files_override=files)) if c is not None]
    comments, _ = filter_added_line_comments(comments, [f for f in files if f.get("patch")])
    comments = apply_gate(comments, settings.min_confidence, settings.allow_nits, settings.category_thresholds, max_comments=getattr(settings, "max_comments", None))
    return sorted(comments, key=lambda c: c.sort_key())


def _dedupe_comments(comments: list[Comment]) -> list[Comment]:
    """Union of findings, deduped by (path, line) keeping highest confidence."""
    seen: dict[tuple[str, int], Comment] = {}
    for c in comments:
        key = (c.path, c.line)
        existing = seen.get(key)
        if existing is None or c.confidence > existing.confidence:
            seen[key] = c
    return sorted(seen.values(), key=lambda c: c.sort_key())




def parse_findings(text: str) -> list[dict]:
    """Tolerantly extract the JSON array from model output."""
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError, RecursionError):  # #1240 deep/huge-int model output degrades to no-findings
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
        data = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError, RecursionError):  # #1240 deep/huge-int model output degrades to no-findings
        return []
    if not isinstance(data, list):
        return []

    # Build source blobs from diff + context for verbatim check
    source_blobs = []
    for f in pr.get("files", []):
        if f.get("patch"):
            source_blobs.append(f["patch"])
        if f.get("context"):
            source_blobs.append(f["context"])
    source_text = "\n".join(source_blobs)

    valid = []
    for d in data:
        if not isinstance(d, dict):
            continue
        ev = d.get("evidence_quote")
        # v7 requires evidence_quote to be present and verbatim in source
        if not isinstance(ev, str) or not ev.strip():
            continue  # discard - v7 requires it
        if ev not in source_text:
            continue  # discard - must be verbatim in supplied source
        valid.append(d)
    return valid


def parse_findings_v8(text: str, pr: dict) -> list[dict]:
    """Parse v8 findings with optional evidence_quote validation (most permissive).

    v8 accepts findings with or without evidence_quote. If a quote is provided,
    it is validated verbatim against source; if it fails, the finding is still
    accepted (warning logged). Findings without quotes are always accepted.
    """
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError, RecursionError):  # #1240 deep/huge-int model output degrades to no-findings
        return []
    if not isinstance(data, list):
        return []

    # Build source blobs from diff + context for verbatim check
    source_blobs = []
    for f in pr.get("files", []):
        if f.get("patch"):
            source_blobs.append(f["patch"])
        if f.get("context"):
            source_blobs.append(f["context"])
    source_text = "\n".join(source_blobs)

    valid = []
    for d in data:
        if not isinstance(d, dict):
            continue
        ev = d.get("evidence_quote")
        # If quote provided, validate it verbatim but don't discard on failure
        if isinstance(ev, str) and ev.strip():
            if ev not in source_text:
                # Quote provided but not in source - log warning but accept anyway
                pass  # Accept anyway, just log warning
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
            data = json.loads(text[start : end + 1])
        except (json.JSONDecodeError, ValueError, RecursionError):  # #1240 deep/huge-int model output degrades to no-findings
            data = None
        if isinstance(data, dict):
            # Walkthrough fields are computed from the parsed dict
            # first (#1671): findings absent/non-list must not discard
            # an already-parsed summary/effort/merge_risk/intent/proof
            # — the identical envelope with findings=[] keeps them.
            summary = data.get("summary")
            extras: dict = {}
            effort = data.get("effort")
            if isinstance(effort, int) and not isinstance(effort, bool) \
                    and 1 <= effort <= 5:
                extras["effort"] = effort
            risk = data.get("merge_risk")
            if isinstance(risk, str) and risk.strip().lower() in (
                "low", "medium", "high",
            ):
                extras["merge_risk"] = risk.strip().lower()
            # Structured intent/proof (#659): same validation
            # posture — strings only (bools are not str, so the
            # isinstance check drops them), stripped, non-blank.
            # Caps are applied again at storage in the worker.
            for field in ("intent", "proof"):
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


def to_comment(d: dict) -> Comment | None:
    """Map one raw model dict to a Comment, clamping junk values."""
    path = d.get("path")
    # Strip like every other string field below (#580): a padded
    # path could never match the gate's filename keys, and a
    # whitespace-only path must fail the emptiness check.
    if not isinstance(path, str) or not path.strip():
        return None
    path = path.strip()
    raw_line = d.get("line")
    if isinstance(raw_line, bool):
        return None
    raw_confidence = d.get("confidence")
    if isinstance(raw_confidence, bool):
        return None
    try:
        line = int(raw_line or 0)
        confidence = float(raw_confidence or 0.0)
    except (TypeError, ValueError, OverflowError):
        return None
    if isinstance(raw_line, float) and raw_line != line:
        return None
    if not math.isfinite(confidence):
        return None
    severity = d.get("severity") if d.get("severity") in VALID_SEVERITIES else "minor"
    suggestion = d.get("suggestion")
    if not isinstance(suggestion, str):
        suggestion = ""
    else:
        suggestion = suggestion.strip()
        # Fence injection and runaway suggestions are dropped at the trust
        # boundary; the payload builder emits them verbatim into the PR body.
        if len(suggestion) > 500 or "```" in suggestion:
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

    return Comment(
        path=path,
        line=max(line, 0),
        severity=severity,
        category=_text("category", "correctness") or "correctness",
        # Missing/blank title stays "" (#866): the old "untitled"
        # fallback fabricated a shared title that dedupe and
        # expert-agreement treated as genuine agreement.
        title=_text("title").strip(),
        body=_text("body").strip(),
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
    for f in pr.get("files", []):
        path = f.get("path") or f.get("filename")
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
        logger.warning("verify exec workspace failed (%s); skipping", type(exc).__name__)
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
    pr_for_verify = {"title": pr.get("title") or "", "files": pr.get("files", [])}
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
        data = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError, RecursionError):  # #1240 deep/huge-int model output degrades to no-findings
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
                idx = int(stripped)
            elif stripped.isascii():
                # float() is also Unicode-digit aware ("١" -> 1.0),
                # so the ASCII gate must cover this fallback too (#947).
                try:
                    as_float = float(stripped)
                except ValueError:
                    as_float = None
                if as_float is not None and math.isfinite(as_float) and as_float.is_integer():
                    idx = int(as_float)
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
        if v not in ("confirmed", "refuted") or not isinstance(ev, str) or not ev.strip():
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
            malformed, len(uncovered),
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
    if chat_version in ("v15", "v16") and pr.get("update_diff"):
        extra["update_diff"] = pr["update_diff"]
    messages = build(pr.get("title", ""), pr.get("body") or "", pr.get("files", []), rules=pr.get("rules"), linked_issues=pr.get("linked_issues"), memory=pr.get("feedback_memory"), contracts=pr.get("contracts"), **extra)
    kwargs = {"budget": budget} if budget is not None else {}
    text = chat(messages, settings, chat_version, **kwargs)
    raw_findings = _parse_versioned(kind, text, pr)
    comments = [c for c in (to_comment(d) for d in raw_findings) if c is not None]
    comments, _ = filter_added_line_comments(comments, pr.get("files") or [])
    comments = sorted(
        apply_gate(comments, settings.min_confidence, settings.allow_nits, settings.category_thresholds, max_comments=getattr(settings, "max_comments", None)),
        key=lambda c: c.sort_key(),
    )
    if getattr(settings, "verify", False) and comments and budget is not None:
        comments = _apply_verification(comments, pr, settings, budget)
    return comments


def _expert_categories(settings: Settings) -> list[str]:
    """Configured specialists ∩ known systems, core trio as fallback."""
    known = [
        c for c in getattr(settings, "expert_categories", ())
        if isinstance(c, str) and c in EXPERT_SYSTEMS
    ]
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
    files = [f for f in pr.get("files", []) if f.get("patch")]
    if not files:
        return []
    categories = _expert_categories(settings)
    if len(categories) < 2:
        # Degenerate config (bypassing Settings validation): fail
        # clearly here rather than misfiring the quorum raise below.
        raise RuntimeError("experts mode needs at least 2 specialist passes")
    batch_budget = budget.for_batch(len(categories)) if budget is not None else None

    union: list[Comment] = []
    failures: list[Exception] = []
    for category in categories:
        messages = build_messages_expert(
            pr.get("title", ""), pr.get("body") or "", files, category,
            rules=pr.get("rules"), linked_issues=pr.get("linked_issues"),
            memory=pr.get("feedback_memory"), contracts=pr.get("contracts"),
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
            comments, settings.min_confidence, settings.allow_nits,
            settings.category_thresholds,
            max_comments=getattr(settings, "max_comments", None),
        ),
        key=lambda c: c.sort_key(),
    )
    if getattr(settings, "verify", False) and comments and budget is not None:
        comments = _apply_verification(comments, pr, settings, budget)
    return comments


def review_pr_per_file(pr: dict, settings: Settings, *, budget=None) -> list[Comment]:
    """Review PR by processing files in focused batches, then union + dedupe."""
    all_files = [f for f in pr.get("files", []) if f.get("patch")]
    if not all_files:
        return []
    
    # Group files into batches
    batches = _group_files_for_review(all_files)
    if not batches:
        return []
    
    # Determine budget per batch
    batch_budget = None
    if budget is not None:
        batch_budget = budget.for_batch(len(batches))
    
    all_comments = []
    for batch in batches:
        batch_comments = _review_files_batch(pr, batch, settings, budget=batch_budget)
        all_comments.extend(batch_comments)
    
    # Union + dedupe by (path, line), keeping highest confidence
    return _dedupe_comments(all_comments)