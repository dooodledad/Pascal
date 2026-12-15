"""Linked GitHub-issue context for reviews (issue #19).

A PR body/title saying ``Closes #123`` states intent Pascal previously
never saw: only the PR title/body reached the model. This module
extracts the referenced issue numbers, fetches those issues via the
GitHub API, and hands capped title/body text to the worker, which
injects it into the prompt payload as untrusted data (same banner as
the diff itself).

Everything is best-effort: a missing/forbidden issue, a client without
``get_issue``, or an oversized body degrades to less context, never to
a blocked review. No external trackers (Jira/Linear) — GitHub-native
only, per the issue's scope.
"""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures import as_completed

logger = logging.getLogger(__name__)

MAX_LINKED_ISSUES = 5
MAX_ISSUE_BODY_CHARS = 4000
MAX_LINKED_TOTAL_CHARS = 8000
# Overall deadline for the linked-issue fetch burst (#584): the client
# timeout applies per call, so without a bound a hung endpoint cost up
# to MAX_LINKED_ISSUES sequential timeouts on the review's critical
# path. Mirrors the worker's repo-context burst (#384).
_FETCH_DEADLINE_S = 15.0

_KEYWORD_RE = re.compile(
    # GitHub's full closing-keyword list (close/closed, fix/fixed,
    # resolve/resolved) plus refs/references — singular and past-tense
    # forms link issues on GitHub too, so they count here.
    r"\b(?:clos(?:e|es|ed)|fix(?:es|ed)?|resolv(?:e|es|ed)|refs|references)\b",
    re.IGNORECASE,
)
# Same-line only: [ \t] (not \s) so a bare #N on a following line is
# not swept into the previous keyword's list as a continuation.
_NUMBER_LIST_RE = re.compile(r"(?:[ \t]*#(\d+)[ \t]*(?:,|\band\b)?)+", re.IGNORECASE)

# Markdown code constructs (#1039): a keyword+#N inside a code span,
# fenced block, or blank-line-preceded indented block is documentation,
# not a closing reference GitHub would honor. Stripped before the
# keyword scan (same treatment #276 gave the @pascal command parser), so
# documentation text can neither trigger phantom issue fetches nor crowd
# real references out of the MAX_LINKED_ISSUES cap. Order matters:
# fenced blocks first (a fence inside a span cannot desynchronize the
# span pass), then indented blocks, then inline spans.
# Line-anchored fence closed by a run of the SAME char/length
# (`{3,}/~{3,}` backreference): a ```` block documenting a ``` fence
# must not close at the inner ```, and ~~~ fences count too.
_FENCED_BLOCK_RE = re.compile(
    r"(?m)^[ \t]{0,3}(`{3,})[^`\n]*\n.*?^[ \t]{0,3}\1[`~]*[ \t]*\r?$"
    r"|^[ \t]{0,3}(~{3,})[^\n]*\n.*?^[ \t]{0,3}\2[`~]*[ \t]*\r?$",
    re.DOTALL,
)
_FENCE_OPENER_RE = re.compile(r"(?m)^[ \t]{0,3}(?:`{3,}|~{3,})")
# Indented block: blank-line-preceded (or start-of-text) run of
# lines indented 4+ spaces or a tab (Markdown indented-code rule;
# 1-3-space prose/list continuations are NOT code), allowing blank
# lines BETWEEN indented lines so a later indented paragraph
# ('Example:\n\n    Closes #42\n\n    Fixes #43') is part of the
# same block, not leaked prose (#1039 review).
_INDENTED_BLOCK_RE = re.compile(
    r"(?:\A|\r?\n[ \t]*\r?\n)(?:(?:    |\t)[^\n]*\n?|[ \t]*\r?\n(?=(?:    |\t)))+"
)
# Inline code span: a backtick run closed by the SAME-length run,
# possibly across lines — ``Closes #123`` (double-backtick) and
# multi-line spans must not leak their contents as real references.
# No blank line inside a span: a stray backtick in one paragraph
# must not swallow a real reference in the next paragraph.
_INLINE_SPAN_RE = re.compile(r"(`+)(?:(?!\r?\n[ \t]*\r?\n).)*?\1", re.DOTALL)
_FENCE_RUN_RE = re.compile(r"`{3,}|~{3,}")
_BLANK_LINE_RE = re.compile(r"\r?\n[ \t]*\r?\n")


def _blank_unterminated_fences(text: str) -> str:
    """Blank unterminated fence tails before the inline-span pass.

    A valid fence opener (line-anchored, <=3 spaces indent, and for
    backtick fences an info string without backticks) with no closing
    fence runs to end-of-text in Markdown, so everything from it is
    blanked. Any other unterminated run (mid-line, >3-space indent,
    backticks in the info string) is not a fence: only its own
    paragraph is blanked, so a stray run can never swallow a real
    reference in a later paragraph. Closed inline ``` spans and
    closed fences are skipped (other passes strip them).
    """
    deletions: list[tuple[int, int]] = []
    pos = 0
    while True:
        m = _FENCE_RUN_RE.search(text, pos)
        if m is None:
            break
        run = m.group(0)
        line_start = text.rfind("\n", 0, m.start()) + 1
        prefix = text[line_start:m.start()]
        line_end = text.find("\n", m.end())
        if line_end == -1:
            line_end = len(text)
        info = text[m.end():line_end]
        valid_opener = (
            re.fullmatch(r" {0,3}", prefix) is not None
            and not (run[0] == "`" and "`" in info)
        )
        # For a valid opener only a line-anchored closing fence counts
        # (same run, <=3 spaces, nothing else but spaces/CR on the
        # line); any same-run occurrence closes a non-opener inline
        # span. Search to EOF for valid openers (fences may contain
        # blank lines); non-openers stop at the paragraph end.
        blank = _BLANK_LINE_RE.search(text, m.end())
        if valid_opener:
            closing_re = re.compile(
                r"(?m)^ {0,3}" + re.escape(run) + r"[`~]*[ \t]*\r?$"
            )
            closing = closing_re.search(text, m.end())
            if closing is not None:
                pos = closing.end()
                continue
            deletions.append((m.start(), len(text)))
            break
        limit = blank.start() if blank else len(text)
        closing = re.search(re.escape(run), text[m.end():limit])
        if closing is not None:
            pos = m.end() + closing.end()
            continue
        deletions.append((m.start(), limit))
        pos = limit
    if not deletions:
        return text
    pieces = []
    prev = 0
    for start, end in deletions:
        pieces.append(text[prev:start])
        prev = end
    pieces.append(text[prev:])
    return "".join(pieces)


def _strip_code_constructs(text: str) -> str:
    """Blank out Markdown code spans/blocks before keyword matching.

    Fenced blocks (```...```) first, then blank-line-preceded indented
    blocks (4+ spaces/tab after a blank line), then inline `spans`. Each
    construct is replaced by a single space so neighbouring prose can
    never fuse into a new keyword. Unterminated/pathological input
    degrades to scanning the (partially) stripped text — never raises.
    """
    try:
        text = _FENCED_BLOCK_RE.sub(" ", text)
        # Indented blocks next (before unterminated-fence blanking, so
        # a fence run inside an indented block cannot swallow following
        # prose, and before inline spans, so a leading span cannot
        # push a 1-3-space prose line to 4 spaces).
        text = _INDENTED_BLOCK_RE.sub(" ", text)
        # Unterminated fences run to end-of-text: blank them before the
        # inline pass (which would mangle stray ``` into single-backtick
        # spans and leak their contents). Non-opener runs only blank
        # their own paragraph (see helper).
        text = _blank_unterminated_fences(text)
        text = _INLINE_SPAN_RE.sub(" ", text)
    except Exception:  # noqa: BLE001 — best-effort sanitize, scan raw on failure
        return text
    return text


def parse_linked_issue_numbers(text: str) -> list[int]:
    """Issue numbers referenced by Closes/Fixes/Refs-style keywords.

    Handles keyword lists ("Closes #1, #2 and #3"), is
    case-insensitive, dedupes preserving first-seen order, and ignores
    bare ``#N`` mentions without a linking keyword. At most
    ``MAX_LINKED_ISSUES`` numbers are returned (fetch cap applies too).
    """
    if not isinstance(text, str) or not text:
        return []
    text = _strip_code_constructs(text)
    numbers: list[int] = []
    seen: set[int] = set()
    for keyword in _KEYWORD_RE.finditer(text):
        tail = _NUMBER_LIST_RE.match(text, keyword.end())
        if tail is None:
            continue
        for digits in re.findall(r"#(\d+)", tail.group(0)):
            # Check the full digit run so a mixed reference like #12٣
            # cannot be mistaken for either #12 or #123.
            if not digits.isascii():
                continue
            # Cap the run before int() (#1238): GitHub issue numbers
            # are far smaller than 10 digits, and a >4300-digit run
            # raises ValueError from Python's int-string limit,
            # escaping the worker's best-effort context entirely.
            if len(digits) > 10:
                continue
            number = int(digits)
            if number > 0 and number not in seen:
                seen.add(number)
                numbers.append(number)
                if len(numbers) >= MAX_LINKED_ISSUES:
                    return numbers
    return numbers


def fetch_linked_issues(
    github,
    repo: str,
    numbers: list[int],
    installation_id: int,
    *,
    max_issues: int = MAX_LINKED_ISSUES,
    per_issue_chars: int = MAX_ISSUE_BODY_CHARS,
    total_chars: int = MAX_LINKED_TOTAL_CHARS,
) -> list[dict]:
    """Fetch capped {number, title, body[, state]} dicts for `numbers`.

    Per-issue failures (404, forbidden, client without get_issue,
    malformed payload, number mismatch) skip that issue only; the
    remaining context is still returned. Total body text across all
    issues never exceeds ``total_chars``.
    """
    # A bytes/bytearray container iterates as ints (49, 50, ...), so
    # every byte value would become a "requested" issue number and
    # silently fetch unrelated issues (#1722). It never means that --
    # mirrors the str outcome below (no numbers -> no context).
    if isinstance(numbers, (bytes, bytearray)) or not numbers:
        return []
    # Input hygiene (#1251): only real positive ints, deduped in
    # order — bools (True == 1), floats and duplicates previously
    # passed straight through, triple-charging the total budget.
    seen: set[int] = set()
    cleaned: list[int] = []
    for n in numbers:
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0 or n in seen:
            continue
        seen.add(n)
        cleaned.append(n)
    selected = cleaned[:max_issues]
    if not selected:
        return []

    def fetch_one(number):
        try:
            return github.get_issue(repo, number, installation_id)
        except Exception:  # noqa: BLE001 — linked context is best-effort
            logger.debug("linked issue %s#%s skipped", repo, number)
            return None

    # Fetch concurrently under one overall deadline (#584), like the
    # worker's repo-context burst (#384): caps and the total budget are
    # applied afterwards in `numbers` order, so results (including
    # budget truncation) are identical to the old serial loop.
    deadline = time.monotonic() + _FETCH_DEADLINE_S
    by_number: dict[int, object] = {}
    ex = ThreadPoolExecutor(max_workers=min(len(selected), MAX_LINKED_ISSUES))
    futures = {}
    try:
        futures = {ex.submit(fetch_one, n): n for n in selected}
        try:
            for fut in as_completed(futures, timeout=_FETCH_DEADLINE_S):
                if time.monotonic() > deadline:
                    break
                try:
                    by_number[futures[fut]] = fut.result()
                except Exception:  # noqa: BLE001 — fetch_one already swallows
                    by_number[futures[fut]] = None
        except FuturesTimeoutError:
            # Deadline passed with futures outstanding: degrade to the
            # results collected so far; missing numbers skip below.
            pass
    finally:
        # Cancel what never started and do NOT wait for in-flight calls:
        # shutdown(wait=True) would drain a hung fetch and defeat the
        # deadline. In-flight threads end on their own client timeout;
        # their results are simply unused.
        for fut in futures:
            fut.cancel()
        ex.shutdown(wait=False, cancel_futures=True)

    fetched: list[dict] = []
    budget = total_chars
    for number in selected:
        if budget <= 0:
            break
        issue = by_number.get(number)
        # Response identity is type-strict (#1721): True == 1 and
        # 1.0 == 1 under loose equality, so a bool/float "number" would
        # pass as the requested issue and be re-emitted under it.
        if (
            not isinstance(issue, dict)
            or type(issue.get("number")) is not int
            or issue["number"] != number
        ):
            continue
        title = issue.get("title") if isinstance(issue.get("title"), str) else ""
        body = issue.get("body") if isinstance(issue.get("body"), str) else ""
        body = body[: min(per_issue_chars, budget)]
        budget -= len(body)
        entry = {"number": number, "title": title, "body": body}
        state = issue.get("state")
        if isinstance(state, str) and state:
            entry["state"] = state
        fetched.append(entry)
    return fetched
