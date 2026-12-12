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


def parse_linked_issue_numbers(text: str) -> list[int]:
    """Issue numbers referenced by Closes/Fixes/Refs-style keywords.

    Handles keyword lists ("Closes #1, #2 and #3"), is
    case-insensitive, dedupes preserving first-seen order, and ignores
    bare ``#N`` mentions without a linking keyword. At most
    ``MAX_LINKED_ISSUES`` numbers are returned (fetch cap applies too).
    """
    if not isinstance(text, str) or not text:
        return []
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
    if not numbers:
        return []
    selected = list(numbers[:max_issues])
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
        if not isinstance(issue, dict) or issue.get("number") != number:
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
