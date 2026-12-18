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

import json
import logging
import re
import time
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures import as_completed

from .prompt import _utf8_len, _utf8_prefix

logger = logging.getLogger(__name__)

MAX_LINKED_ISSUES = 5
MAX_ISSUE_BODY_CHARS = 4000
MAX_LINKED_TOTAL_CHARS = 8000
# Byte cap for the free-form API `state` field (#2094 review).
_MAX_STATE_BYTES = 64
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
# Line-anchored fences are handled by the linear scanner below rather
# than one DOTALL regex (#1792/#1824): the old pattern backtracked over
# the `{3,}` opener run and re-scanned to end-of-text for every opener,
# so a 65KB PR body made of `~` characters or repeated ``` openers cost
# seconds of worker CPU per review. A fence is closed by a run of the
# SAME char at least as long as its opener, so a ```` block documenting
# a ``` fence must not close at the inner ```, and ~~~ fences count too.
# Indented block: blank-line-preceded (or start-of-text) run of
# lines indented 4+ spaces or a tab (Markdown indented-code rule;
# 1-3-space prose/list continuations are NOT code), allowing blank
# lines BETWEEN indented lines so a later indented paragraph
# ('Example:\n\n    Closes #42\n\n    Fixes #43') is part of the
# same block, not leaked prose (#1039 review).
_INDENTED_BLOCK_RE = re.compile(
    r"(?:\A|\r?\n[ \t]*\r?\n)(?:(?:    |\t)[^\n]*\n?|[ \t]*\r?\n(?=(?:    |\t)))+"
)
# Inline code span: a backtick run closed by the SAME-length MAXIMAL
# run, possibly across lines — ``Closes #123`` (double-backtick) and
# multi-line spans must not leak their contents as real references.
# CommonMark §6.1: a backtick string is a maximal run, so the opener
# must not be part of a longer run and the closer must be exactly the
# opener's length — `Closes #99` followed by `` (a longer run) is
# literal prose, not a span (#2292).
# No blank line inside a span: a stray backtick in one paragraph
# must not swallow a real reference in the next paragraph.
_INLINE_SPAN_RE = re.compile(
    r"(?<!`)(`+)(?!`)(?:(?!\r?\n[ \t]*\r?\n).)*?(?<!`)\1(?!`)", re.DOTALL
)
_FENCE_RUN_RE = re.compile(r"`{3,}|~{3,}")
_BLANK_LINE_RE = re.compile(r"\r?\n[ \t]*\r?\n")

_FENCE_CHARS = "`~ \t"


def _line_starts(text: str) -> list[int]:
    """Offsets of every line start (the index the scanners below use)."""
    starts = [0]
    pos = text.find("\n")
    while pos != -1:
        starts.append(pos + 1)
        pos = text.find("\n", pos + 1)
    return starts


def _line_end(starts: list[int], index: int, length: int) -> int:
    """End offset of line `index`, excluding its newline."""
    if index + 1 < len(starts):
        return starts[index + 1] - 1
    return length


def _fence_opener(line: str) -> tuple[str, int] | None:
    """(char, run length) when `line` opens a fence, else None.

    At most three leading SPACES, then >=3 backticks whose info string
    holds no backtick, or >=3 tildes with any info string.

    A tab is not fence indentation: it expands to the next multiple of
    4 columns (CommonMark §2.2), so a tab-indented run is a 4-column
    indented code line, and a fence opener accepted there blanked a
    real closing reference (#2293).
    """
    i = 0
    while i < 3 and i < len(line) and line[i] == " ":
        i += 1
    if i >= len(line) or line[i] not in "`~":
        return None
    char = line[i]
    j = i
    while j < len(line) and line[j] == char:
        j += 1
    if j - i < 3:
        return None
    if char == "`" and "`" in line[j:]:
        return None
    return char, j - i


def _fence_closer(line: str, indent: str) -> tuple[str, int] | None:
    """(char, run length) when `line` is a closing fence line, else None.

    A closing fence line is <=3 `indent` characters, then a run of one
    fence char, then nothing but spaces, tabs and one trailing CR
    (CommonMark: the closing fence uses the same char as the opener and
    may only be followed by spaces/tabs, so `` ```~ `` is content, not a
    closer).
    """
    if line.endswith("\r"):
        line = line[:-1]
    i = 0
    while i < 3 and i < len(line) and line[i] in indent:
        i += 1
    if i >= len(line) or line[i] not in "`~":
        return None
    char = line[i]
    j = i
    while j < len(line) and line[j] == char:
        j += 1
    run = j - i
    if run < 3:
        return None
    if any(c not in " \t" for c in line[j:]):
        return None
    return char, run


class _CloserIndex:
    """Closing-fence lines indexed for "next closer after line i" queries.

    For each fence char and each run length the lines whose closing run
    is at least that long are kept in ascending order, so a query is one
    binary search instead of a rescan to end-of-text — the quadratic
    term #1792/#1824 was about. Building the per-length lists costs the
    sum of the closer runs, which is bounded by the text length.
    """

    def __init__(self, text: str, starts: list[int], indent: str) -> None:
        length = len(text)
        entries: dict[str, list[tuple[int, int]]] = {"`": [], "~": []}
        longest = {"`": 0, "~": 0}
        for index, start in enumerate(starts):
            if start >= length:
                continue
            line = text[start : _line_end(starts, index, length)]
            found = _fence_closer(line, indent)
            if found is not None:
                char, run = found
                entries[char].append((index, run))
                longest[char] = max(longest[char], run)
        self._longest_after: dict[str, list[int]] = {}
        for char in "`~":
            # Longest closing run at or after each line. A tilde opener
            # may back off to a shorter run than it typed, and the old
            # regex backtracked from the longest run downwards — so it
            # settled on the longest run that still had a closer.
            suffix = [0] * (len(starts) + 1)
            for index, run in reversed(entries[char]):
                suffix[index] = run
            for index in range(len(starts) - 1, -1, -1):
                suffix[index] = max(suffix[index], suffix[index + 1])
            self._longest_after[char] = suffix
        self._lines: dict[str, list[list[int]]] = {}
        for char in "`~":
            by_run: list[list[int]] = [[] for _ in range(longest[char] + 1)]
            for index, run in entries[char]:
                for minimum in range(3, run + 1):
                    by_run[minimum].append(index)
            self._lines[char] = by_run

    def longest_after(self, index: int, char: str) -> int:
        """Longest closing run at or after line `index`."""
        return self._longest_after[char][index]

    def next_after(self, index: int, char: str, run: int) -> int | None:
        """Line index of the first closer after `index` with run >= `run`."""
        by_run = self._lines[char]
        if run < 3 or run >= len(by_run):
            return None
        lines = by_run[run]
        position = bisect_right(lines, index)
        if position >= len(lines):
            return None
        return lines[position]


def _blank_fenced_blocks(text: str) -> str:
    """Replace closed line-anchored fenced blocks with a single space.

    Linear equivalent of the old `_FENCED_BLOCK_RE.sub(" ", text)`:
    opener lines are checked in order and a closed block's span is
    blanked, resuming after the closing line. An opener without a
    closing line is left in place for `_blank_unterminated_fences`.
    """
    length = len(text)
    starts = _line_starts(text)
    # Space-only indent (#2293): a tab-indented run is 4-column
    # indented code, never a closing fence (CommonMark §4.5), matching
    # `_blank_unterminated_fences`'s ` {0,3}` opener regex.
    closers = _CloserIndex(text, starts, indent=" ")
    pieces: list[str] = []
    previous = 0
    index = 0
    while index + 1 < len(starts):
        start = starts[index]
        opener = _fence_opener(text[start : _line_end(starts, index, length)])
        if opener is not None:
            # A backtick fence closes only on a run at least as long as
            # its opener (a shorter run would leave backticks in the
            # info string). A tilde opener may back off to a shorter run
            # than it typed, up to the longest closing run that follows.
            if opener[0] == "`":
                need = opener[1]
            else:
                need = min(opener[1], closers.longest_after(index + 1, "~"))
            closer = closers.next_after(index, opener[0], need)
            if closer is not None:
                pieces.append(text[previous:start])
                pieces.append(" ")
                previous = _line_end(starts, closer, length)
                index = closer + 1
                continue
        index += 1
    pieces.append(text[previous:])
    return "".join(pieces)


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

    Line starts, blank lines and closing fences are indexed once, so a
    body of repeated ``` runs costs one scan instead of a scan to
    end-of-text per run (#1824).
    """
    length = len(text)
    starts = _line_starts(text)
    closers = _CloserIndex(text, starts, indent=" ")
    blanks = [match.start() for match in _BLANK_LINE_RE.finditer(text)]
    deletions: list[tuple[int, int]] = []
    pos = 0
    while True:
        m = _FENCE_RUN_RE.search(text, pos)
        if m is None:
            break
        run = m.group(0)
        line_index = bisect_right(starts, m.start()) - 1
        line_end = _line_end(starts, line_index, length)
        prefix = text[starts[line_index] : m.start()]
        info = text[m.end() : line_end]
        valid_opener = re.fullmatch(r" {0,3}", prefix) is not None and not (
            run[0] == "`" and "`" in info
        )
        # For a valid opener only a line-anchored closing fence counts
        # (same run, <=3 spaces, nothing else but spaces/CR on the
        # line); any same-run occurrence closes a non-opener inline
        # span. Search to EOF for valid openers (fences may contain
        # blank lines); non-openers stop at the paragraph end.
        blank_at = bisect_left(blanks, m.end())
        limit = blanks[blank_at] if blank_at < len(blanks) else length
        if valid_opener:
            closing = closers.next_after(line_index, run[0], len(run))
            if closing is not None:
                pos = _line_end(starts, closing, length)
                continue
            deletions.append((m.start(), length))
            break
        closing_run = text.find(run, m.end(), limit)
        if closing_run != -1:
            pos = closing_run + len(run)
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
        text = _blank_fenced_blocks(text)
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


def _fit_json_field(entry: dict, field: str, text: str, budget: int) -> int:
    """Set entry[field] to the longest UTF-8 byte-prefix of text whose
    serialized entry stays within budget; return the serialized byte
    length (#2094).  Monotonic in the byte cap, so binary search instead
    of a shrink loop that can stall or overshoot on multi-byte text.
    """
    lo, hi = 0, _utf8_len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        entry[field] = _utf8_prefix(text, mid)
        if _utf8_len(json.dumps(entry, ensure_ascii=False)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    entry[field] = _utf8_prefix(text, lo)
    return _utf8_len(json.dumps(entry, ensure_ascii=False))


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
    remaining context is still returned. Total serialized payload bytes
    across all issues (titles, bodies, state, and JSON overhead) never
    exceed ``total_chars``.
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
        state = issue.get("state")
        # Charge the title and JSON overhead against the total budget
        # too (#2094 review): an uncapped title could otherwise ship
        # arbitrary bytes beside the budgeted body.
        entry: dict = {"number": number, "title": "", "body": ""}
        if isinstance(state, str) and state:
            # Cap the free-form API `state` too (#2094 review): every
            # field is bounded so the serialized payload cannot exceed
            # the budget through an oversized state string. GitHub
            # states are short enums, so a small fixed byte cap is safe.
            entry["state"] = _utf8_prefix(state, min(_MAX_STATE_BYTES, budget))
        # Not even an empty-title/body entry fits in what remains.
        if _utf8_len(json.dumps(entry, ensure_ascii=False)) > budget:
            break
        shell = _fit_json_field(entry, "title", title, budget)
        body = _utf8_prefix(body, min(per_issue_chars, max(budget - shell, 0)))
        size = _fit_json_field(entry, "body", body, budget)
        budget -= size
        fetched.append(entry)
    return fetched
