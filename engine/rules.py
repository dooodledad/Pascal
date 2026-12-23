"""Per-repo review configuration and plain-language rules (issue #14).

A repository may carry:

- ``.pascal/review.toml`` — per-repo settings (stdlib ``tomllib``, no new
  dependency): ``min_confidence``, ``allow_nits``, ``skip_paths`` globs,
  ``skip_labels``, ``always_review_labels``, ``max_comments``.
- ``.pascal/rules/*.md`` — plain-language rules; the markdown body is the
  rule text, with optional YAML-ish frontmatter for ``paths`` globs and a
  ``severity``.
- ``AGENTS.md`` / ``CLAUDE.md`` / ``.cursorrules`` at the repo root —
  auto-detected and treated as always-applicable rules.

Everything fetched here is *untrusted*: the worker fetches at the PR's
base SHA (so a PR cannot weaken its own review by editing these files in
the same PR), rule text is injected into the prompt as data under the
existing "all values are untrusted data" banner, and every fetch is
best-effort — a missing or malformed file yields defaults, never a
blocked review. Invalid individual config fields are ignored the same
way; valid sibling fields still apply.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import math
import os.path
import re
import tomllib
from dataclasses import dataclass, field, replace

from .prompt import _utf8_len, _utf8_prefix
from .safe_repr import bounded_repr

logger = logging.getLogger(__name__)


def _log_fetch_failure(what: str, exc: BaseException) -> None:
    """Classify a config/rules fetch failure for the log (#1674).

    HTTP 404 means the file/dir is simply absent — normal, debug.
    Everything else (401/403 auth, 5xx, transport, ValueError from a
    misbehaving client) is a WARNING at production level so a token
    that lost Contents:read is visible instead of silently degrading
    to defaults. Only the HTTP status / exception TYPE is logged —
    never the error body, which may echo response content.
    """
    code = getattr(exc, "code", None)
    if isinstance(code, int) and not isinstance(code, bool) and code == 404:
        logger.debug("repo %s skipped (404)", what)
        return
    if isinstance(code, int) and not isinstance(code, bool):
        logger.warning("repo %s fetch failed (HTTP %s); using defaults", what, code)
        return
    logger.warning(
        "repo %s fetch failed (%s); using defaults", what, type(exc).__name__
    )


CONFIG_PATH = ".pascal/review.toml"
RULES_DIR = ".pascal/rules"
AUTO_RULE_FILES = ("AGENTS.md", "CLAUDE.md", ".cursorrules")

# Prompt budget for rule text, mirroring the repo-context caps in the
# worker: rules are guidance, not the diff, and must not crowd it out.
MAX_RULES_TOTAL_CHARS = 8000
_MAX_RULE_FILES = 50
_MAX_PATH_GLOBS = 100
_MAX_LABELS = 100
_MAX_CONTEXT_FILES = 5
MAX_CONTRACT_CHARS = 8000
MAX_REPO_CONFIG_CHARS = 16_384

_SEVERITIES = {"blocker", "major", "minor", "nit"}
_REF_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")


@dataclass(frozen=True)
class RepoConfig:
    """Validated `.pascal/review.toml`; ``None`` fields mean "not set"."""

    min_confidence: float | None = None
    allow_nits: bool | None = None
    skip_paths: tuple[str, ...] = ()
    skip_labels: tuple[str, ...] = ()
    always_review_labels: tuple[str, ...] = ()
    max_comments: int | None = None
    # In-repo contract files (@file:openapi.yaml) fetched as untrusted
    # prompt context (#27 narrow slice — no external network).
    context_files: tuple[str, ...] = ()
    # Sibling repos searched for call sites of changed symbols (#30).
    linked_repos: tuple[str, ...] = ()


@dataclass(frozen=True)
class Rule:
    """One plain-language rule from a repo markdown file."""

    source: str
    text: str
    paths: tuple[str, ...] = ()
    severity: str | None = None
    # #1808: true when the fetch-side total budget cut this rule's file
    # text before parsing, so the prompt payload can mark it truncated.
    truncated: bool = False
    _matcher: re.Pattern[str] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    # Literal prefix/suffix EVERY glob in `paths` must match (the
    # longest common run across globs). A path missing either can
    # never match, so `rules_for_files` rejects it with two cheap
    # string ops instead of one 100-glob alternation regex (#943).
    _required_prefix: str = field(default="", init=False, repr=False, compare=False)
    _required_suffix: str = field(default="", init=False, repr=False, compare=False)
    # #1470: per-glob match buckets for mixed-scope rules. A rule
    # mixing `*.ext` and `dir/**` globs has no common prefix/suffix, so
    # the old rule-level bucketing left it unbucketed and ran one big
    # alternation regex per (rule x file). Each bucket groups only the
    # globs sharing a leading/trailing literal run (kind "first"/"last")
    # or no affix at all ("any"), with that group's own required prefix/
    # suffix and combined matcher. Tuple entries:
    # (kind, anchor_char, required_prefix, required_suffix, matcher).
    _buckets: tuple = field(default=(), init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Boundary validation (#1328): Rule is the type every consumer
        # trusts (rules_for_files bucketing, _matches_normcased,
        # as_payload). Refuse loudly here instead of letting a bare-
        # string `paths` iterate per-character into one glob per char
        # (silently unscoped rule), non-string globs die raw in
        # os.path.normcase, and non-string source/text or an off-set
        # severity flow unchecked into the prompt payload.
        if not isinstance(self.source, str):
            raise TypeError(
                f"Rule.source must be str, got {type(self.source).__name__}"
            )
        if not isinstance(self.text, str):
            raise TypeError(f"Rule.text must be str, got {type(self.text).__name__}")
        if isinstance(self.paths, str):
            raise TypeError(
                "Rule.paths must be a tuple of globs, not a bare string "
                "(iterate-per-character would silently un-scope the rule)"
            )
        if not isinstance(self.paths, tuple):
            raise TypeError(
                f"Rule.paths must be a tuple, got {type(self.paths).__name__}"
            )
        for glob in self.paths:
            if not isinstance(glob, str):
                raise TypeError(
                    f"Rule.paths entries must be str, got {type(glob).__name__}"
                )
        if self.severity is not None and (
            not isinstance(self.severity, str) or self.severity not in _SEVERITIES
        ):
            raise ValueError(
                f"Rule.severity must be one of {sorted(_SEVERITIES)} or None, "
                f"got {bounded_repr(self.severity)}"
            )
        if not isinstance(self.truncated, bool):
            raise TypeError(
                f"Rule.truncated must be bool, got {type(self.truncated).__name__}"
            )
        # One combined regex per rule (#749): at the documented caps
        # (53 rules x 100 globs x 3000 files) per-glob fnmatch spent
        # ~8.5s per review matching. fnmatch.translate already emits
        # (?s:...)\\Z patterns, so the alternation keeps fnmatch's
        # semantics exactly (pinned by a corpus test). Globs are
        # normcased at compile time and the path at match time so
        # fnmatch's OS-case folding is preserved (#749 review).
        if self.paths:
            normcased = [os.path.normcase(g) for g in self.paths]
            # #341: a whole-segment `**/` means zero or more directories
            # (gitignore/globset dialect), but fnmatch requires the slash
            # — so `**/*.py` missed root-level `main.py`. Compile the
            # original glob plus every zero-directory collapse.
            expanded: list[str] = []
            for glob in normcased:
                expanded.extend(_globstar_zero_variants(glob))
            combined = (
                "(?:"
                + "|".join(fnmatch.translate(g).removesuffix("\\Z") for g in expanded)
                + ")\\Z"
            )
            object.__setattr__(self, "_matcher", re.compile(combined))
            runs = [_glob_literal_runs(g) for g in expanded]
            object.__setattr__(
                self, "_required_prefix", _common_prefix([p for p, _ in runs])
            )
            object.__setattr__(
                self, "_required_suffix", _common_suffix([s for _, s in runs])
            )
            groups: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
            for g, (prefix, suffix) in zip(expanded, runs):
                if prefix:
                    key = ("first", prefix[0])
                elif suffix:
                    key = ("last", suffix[-1])
                else:
                    key = ("any", "")
                groups.setdefault(key, []).append((g, prefix, suffix))
            buckets = []
            for (kind, char), members in groups.items():
                bucket_regex = (
                    "(?:"
                    + "|".join(
                        fnmatch.translate(g).removesuffix("\\Z") for g, _, _ in members
                    )
                    + ")\\Z"
                )
                buckets.append(
                    (
                        kind,
                        char,
                        _common_prefix([p for _, p, _ in members]),
                        _common_suffix([s for _, _, s in members]),
                        re.compile(bucket_regex),
                    )
                )
            object.__setattr__(self, "_buckets", tuple(buckets))

    def _matches_normcased(self, normcased_path: str) -> bool:
        # Sound pre-filter per bucket (#943/#1470): every glob's literal
        # run must be a prefix/suffix of any string it matches, so a
        # path missing the bucket's common run cannot match that bucket.
        # Survivors go through that bucket's exact regex (false
        # positives allowed, false negatives not).
        for _kind, _char, prefix, suffix, matcher in self._buckets:
            if prefix and not normcased_path.startswith(prefix):
                continue
            if suffix and not normcased_path.endswith(suffix):
                continue
            if matcher.match(normcased_path) is not None:
                return True
        return False

    def as_payload(self) -> dict:
        entry = {"source": self.source, "text": self.text}
        if self.paths:
            entry["paths"] = list(self.paths)
        if self.severity:
            entry["severity"] = self.severity
        if self.truncated:
            entry["truncated"] = True
        return entry


def _clean_str_list(value: object, cap: int, *, strip: bool = True) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    # Strip, drop junk, then dedup (first occurrence wins) BEFORE the
    # cap slice: duplicates must not evict distinct valid trailing
    # entries from the bounded list (#1007, mirroring _clean_linked_repos).
    # Path globs pass strip=False: TOML preserves edge spaces in legal
    # filenames, so trimming silently retargets a skip/context path (#1531).
    items = (
        (v.strip() for v in value if isinstance(v, str) and v.strip())
        if strip
        else (v for v in value if isinstance(v, str) and v.strip())
    )
    cleaned = dict.fromkeys(items)
    return tuple(list(cleaned)[:cap])


def parse_repo_config(text: str | None) -> RepoConfig:
    """Parse + validate review.toml text; any defect falls back to defaults."""
    # #299: tomllib rejects a leading U+FEFF, which silently discarded
    # the whole config for BOM-saved (e.g. Windows-editor) review.toml
    # files. Strip the BOM before the emptiness/length checks.
    if isinstance(text, str):
        text = text.removeprefix("\ufeff")
    if not text or not text.strip():
        return RepoConfig()
    if len(text) > MAX_REPO_CONFIG_CHARS:
        logger.warning(
            "repo review.toml exceeds %d chars (%d); ignoring",
            MAX_REPO_CONFIG_CHARS,
            len(text),
        )
        return RepoConfig()
    try:
        data = tomllib.loads(text)
    except (ValueError, RecursionError):
        # TOMLDecodeError is a ValueError subclass; a >4300-digit TOML
        # integer raises a plain ValueError from Python's int-string
        # limit (#292), and a deeply nested inline array/table raises
        # RecursionError (a RuntimeError) under the char cap that gates
        # size (#1518) — the same hazard _parse_category_thresholds
        # guards in engine/config.py. Best-effort contract (#2246):
        # malformed config costs the repo its settings, never its reviews.
        logger.warning("repo review.toml is not valid TOML; ignoring")
        return RepoConfig()
    if not isinstance(data, dict):
        return RepoConfig()

    min_confidence = data.get("min_confidence")
    if (
        isinstance(min_confidence, bool)
        or not isinstance(min_confidence, (int, float))
        # Range-check the ORIGINAL numeric first: float() on a huge
        # TOML int raises OverflowError before isfinite/range can
        # reject it (#450). int-vs-int/float comparisons never
        # overflow, and for in-range values float() is safe.
        or not 0 <= min_confidence <= 1
        or not math.isfinite(float(min_confidence))
    ):
        min_confidence = None
    else:
        min_confidence = float(min_confidence)

    allow_nits = data.get("allow_nits")
    if not isinstance(allow_nits, bool):
        allow_nits = None

    max_comments = data.get("max_comments")
    if (
        isinstance(max_comments, bool)
        or not isinstance(max_comments, int)
        or max_comments <= 0
    ):
        max_comments = None

    return RepoConfig(
        min_confidence=min_confidence,
        allow_nits=allow_nits,
        skip_paths=_clean_str_list(
            data.get("skip_paths"), _MAX_PATH_GLOBS, strip=False
        ),
        skip_labels=_clean_str_list(data.get("skip_labels"), _MAX_LABELS),
        always_review_labels=_clean_str_list(
            data.get("always_review_labels"), _MAX_LABELS
        ),
        max_comments=max_comments,
        context_files=_clean_context_files(data.get("context_files")),
        linked_repos=_clean_linked_repos(data.get("linked_repos")),
    )


_LINKED_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_MAX_LINKED_REPOS = 3


def _clean_linked_repos(value: object) -> tuple[str, ...]:
    """Validated owner/repo strings for cross-repo symbol search (#30).

    Invalid entries are filtered BEFORE the cap so malformed values
    cannot evict valid repos from the bounded list. Duplicates are
    dropped case-insensitively (keeping the first spelling): GitHub and
    GitLab repo names are case-insensitive, so ``"o/r"`` and ``"O/R"``
    are the same project and must not spend a cap slot or a search
    (#1675).
    """
    if not isinstance(value, list):
        return ()
    valid: list[str] = []
    seen: set[str] = set()
    for raw in value:
        if not isinstance(raw, str):
            continue
        repo = raw.strip()
        if (
            _LINKED_REPO_RE.fullmatch(repo)
            and not any(part in (".", "..") for part in repo.split("/"))
            and repo.casefold() not in seen
        ):
            valid.append(repo)
            seen.add(repo.casefold())
            if len(valid) >= _MAX_LINKED_REPOS:
                break
    return tuple(valid)


def _clean_context_files(value: object) -> tuple[str, ...]:
    """Validate @file:/plain repo-relative contract paths (#27).

    Filter-then-cap (#158, mirroring _clean_linked_repos): invalid
    paths and duplicates are dropped BEFORE the _MAX_CONTEXT_FILES
    cap, so five ../ entries (or repeated duplicates) cannot evict
    a valid trailing entry from the bounded list. Dedupe happens on
    the normalized path (@file: stripped), first occurrence wins —
    "@file:openapi.yaml" and "openapi.yaml" are one entry.
    """
    if not isinstance(value, list):
        return ()
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in value:
        if not isinstance(raw, str):
            continue
        if not raw.strip():
            continue
        # Preserve edge spaces on literal paths (#1531): "_clean_str_list"
        # and the frontmatter parser both keep them, so a legal filename
        # with significant leading/trailing space must not be retargeted.
        path = raw[len("@file:") :].strip() if raw.startswith("@file:") else raw
        if (
            not path
            or path.startswith("/")
            or any(part in ("", ".", "..") for part in path.split("/"))
            or path in seen
        ):
            continue
        seen.add(path)
        cleaned.append(path)
        if len(cleaned) >= _MAX_CONTEXT_FILES:
            break
    return tuple(cleaned)


def effective_settings(settings, config: RepoConfig):
    """Repo config overrides env settings field-by-field, when set."""
    changes = {}
    if config.min_confidence is not None:
        changes["min_confidence"] = config.min_confidence
    if config.allow_nits is not None:
        changes["allow_nits"] = config.allow_nits
    if config.max_comments is not None:
        changes["max_comments"] = config.max_comments
    return replace(settings, **changes) if changes else settings


def _parse_path_item(raw: str) -> str:
    """Parse one ``paths`` frontmatter item (#1940).

    Double-quoted items are JSON strings (``draft_rules`` emits them
    via ``json.dumps``), so decode backslash/control escapes instead of
    keeping them verbatim; malformed JSON falls back to the raw inner
    text. Single-quoted and bare items keep the historical quote strip.
    """
    item = raw.strip()
    if len(item) >= 2 and item[0] == item[-1] == '"':
        try:
            decoded = json.loads(item)
        except (ValueError, RecursionError):
            return item[1:-1]
        return decoded if isinstance(decoded, str) else item[1:-1]
    return item.strip("'\"")


def _split_inline_path_list(inner: str) -> list[str]:
    """Split an inline ``paths: [...]`` body on unquoted commas (#367).

    A quoted glob may legally contain a comma (and may carry JSON
    escapes for quotes/backslashes); splitting raw on "," shredded it
    into two wrong globs. Tracks double/single quotes, backslash escapes
    inside double quotes, and doubled single quotes (YAML escape). An
    unterminated quote consumes the rest as one item rather than crashing.
    """
    items: list[str] = []
    start = 0
    quote: str | None = None
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if quote == '"':
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                quote = None
        elif quote == "'":
            if ch == "'":
                if i + 1 < n and inner[i + 1] == "'":
                    i += 2
                    continue
                quote = None
        else:
            if ch in ("'", '"'):
                quote = ch
            elif ch == ",":
                items.append(inner[start:i])
                start = i + 1
        i += 1
    items.append(inner[start:])
    return items


def _strip_yaml_comment(line: str) -> str:
    """Strip a YAML end-of-line comment (#230).

    A ``#`` starts a comment only at line start or after whitespace and
    only outside single/double quotes, so globs like ``d#e.py`` and
    quoted ``"b # c.py"`` survive.
    """
    quote: str | None = None
    escaped = False
    for i, ch in enumerate(line):
        if quote is not None:
            if quote == '"' and escaped:
                escaped = False
            elif quote == '"' and ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
    return line


def _parse_paths_flow(inner: str) -> list[str]:
    items = (_parse_path_item(raw) for raw in _split_inline_path_list(inner))
    return [item for item in items if item]


def _is_frontmatter_delimiter(line: str) -> bool:
    """True for a `---` YAML document marker, optionally followed by a
    trailing comment/whitespace (#447). A line of 4+ dashes or a token
    like `---x` is not a delimiter."""
    stripped = line.strip()
    return stripped == "---" or (
        stripped.startswith("---") and (len(stripped) == 3 or stripped[3] in " \t#")
    )


def parse_rule_file(source: str, text: str, *, truncated: bool = False) -> Rule:
    """Split optional frontmatter (``paths`` / ``severity``) from the body.

    Frontmatter is a deliberately tiny YAML subset parsed by hand (no new
    dependency): ``key: value`` lines, an inline ``[a, b]`` list or a
    following ``- item`` block list for ``paths``, and a scalar
    ``severity``. Anything unrecognized is ignored; the body is the rule.
    ``truncated`` marks text already cut by the caller's fetch budget
    (#1808) and rides through to ``as_payload()``.
    """
    paths: tuple[str, ...] = ()
    severity: str | None = None
    # A UTF-8 BOM before the opening --- must not defeat frontmatter
    # detection (str.strip does not remove U+FEFF) (#229).
    text = text.removeprefix("\ufeff")
    body = text
    # Split on "\n" only (never splitlines(), which also breaks on
    # VT/FF/FS/NEL/U+2028/U+2029 and would silently rewrite those bytes
    # inside frontmatter-bearing rule bodies to "\n" — #1041, third site
    # of the #755/#294 class). Body is sliced out of the original text so
    # every non-"\n" separator survives byte-for-byte.
    lines = text.split("\n")
    if lines and _is_frontmatter_delimiter(lines[0]):
        end = next(
            (i for i in range(1, len(lines)) if _is_frontmatter_delimiter(lines[i])),
            None,
        )
        if end is not None:
            fm = lines[1:end]
            body = "\n".join(lines[end + 1 :])
            current_key: str | None = None
            collected: list[str] = []
            flow_buffer: str | None = None
            for raw_line in fm:
                # End-of-line comments are stripped quote-aware before any
                # value parsing (#230): a trailing comment must not break
                # an inline list or severity scalar.
                line = _strip_yaml_comment(raw_line)
                stripped = line.strip()
                if flow_buffer is not None:
                    # Multiline flow list: keep accumulating until a line
                    # closes with "]"; an unterminated list at frontmatter
                    # end is rejected (collected stays empty).
                    flow_buffer += " " + stripped
                    if stripped.endswith("]"):
                        collected = _parse_paths_flow(
                            flow_buffer[: flow_buffer.rfind("]")]
                        )
                        flow_buffer = None
                        current_key = None
                    continue
                if current_key == "paths" and stripped.startswith("-"):
                    item = _parse_path_item(stripped[1:])
                    if item:
                        collected.append(item)
                    continue
                # Blank lines and YAML comments are legal inside a block
                # sequence and must not terminate the paths list (#228).
                if current_key == "paths" and (
                    not stripped or stripped.startswith("#")
                ):
                    continue
                current_key = None
                if ":" not in line:
                    continue
                key, _, value = line.partition(":")
                # Keys are the only documented lowercase words here;
                # normalize so Paths:/Severity: scope identically
                # instead of being silently dropped (#579).
                key, value = key.strip().lower(), value.strip()
                if key == "paths":
                    # #508: a repeated paths: key replaces the previous
                    # scope in BOTH syntaxes. Inline lists already reset
                    # collected, but a block list appended to the prior
                    # key's items — so duplicate keys merged in block
                    # form while overwriting inline. Last key wins.
                    collected = []
                    current_key = "paths"
                    if value.startswith("["):
                        if value.endswith("]"):
                            collected = _parse_paths_flow(value[1:-1])
                            current_key = None
                        else:
                            collected = []
                            flow_buffer = value[1:]
                    elif value:
                        item = _parse_path_item(value)
                        if item:
                            collected = [item]
                elif key == "severity":
                    # #2490: trim whitespace inside the quotes too, so
                    # severity: " minor " normalizes like unquoted  minor .
                    candidate = value.strip().strip("'\"").strip().lower()
                    severity = candidate if candidate in _SEVERITIES else None
            paths = tuple(collected[:_MAX_PATH_GLOBS])
    return Rule(
        source=source,
        text=body.strip(),
        paths=paths,
        severity=severity,
        truncated=truncated,
    )


_MAX_GLOBSTAR_SEGMENTS = 5


def _globstar_zero_variants(glob: str) -> list[str]:
    """Every variant of ``glob`` with whole-segment ``**/`` collapsed (#341).

    ``**/`` at the start or right after a ``/`` means zero or more
    directories in common glob dialects; fnmatch treats it as requiring
    a literal slash, so ``**/*.py`` never matched root-level files. Each
    eligible ``**/`` can be removed; the original glob is always kept so
    fnmatch semantics still apply. Non-segment occurrences (``a**/b``)
    are left untouched.

    Each distinct ``**/`` doubles the variants, so repeats are merged first
    and a glob with more than ``_MAX_GLOBSTAR_SEGMENTS`` left only gets the
    original and the fully collapsed form."""
    collapsed_all = re.sub(r"(?:(?<=/)|^)(?:\*\*/)+", "", glob)
    glob = re.sub(r"(?:(?<=/)|^)(?:\*\*/)+", "**/", glob)
    if len(re.findall(r"(?:(?<=/)|^)\*\*/", glob)) > _MAX_GLOBSTAR_SEGMENTS:
        return [glob, collapsed_all]
    variants = {glob}
    frontier = [glob]
    while frontier:
        current = frontier.pop()
        index = 0
        while True:
            pos = current.find("**/", index)
            if pos == -1:
                break
            index = pos + 1
            if pos == 0 or current[pos - 1] == "/":
                collapsed = current[:pos] + current[pos + 3 :]
                if collapsed not in variants:
                    variants.add(collapsed)
                    frontier.append(collapsed)
    return list(variants)


def _glob_literal_runs(glob: str) -> tuple[str, str]:
    """Leading/trailing literal runs of a glob, tokenised like fnmatch.

    `*` and `?` each consume a character position; a well-formed
    ``[...]`` class likewise (so it ends any leading run and starts
    no trailing run). An unterminated ``[`` is a literal per
    fnmatch.translate, so scanning continues past it. Only literals
    present in EVERY match of the glob are collected — the leading
    run up to the first non-literal, the trailing run after the
    last non-literal. (#943)
    """
    n = len(glob)
    # #1364: precompute every class start/end once (linear) so the
    # suffix scan's per-"]" membership test is O(1); the old
    # _class_start rescans were super-quadratic on bracket-heavy globs.
    closed_starts, class_ends = _glob_classes(glob)
    i = 0
    prefix = ""
    while i < n:
        c = glob[i]
        if c == "[" and i in closed_starts:
            break
        if c in "*?":
            break
        prefix += c
        i += 1
    suffix = ""
    j = n
    suffix_start = None
    while j > 0:
        if suffix_start is None:
            suffix_start = j
        c = glob[j - 1]
        if c in "*?":
            break
        if c == "]" and j in class_ends:
            break
        suffix = c + suffix
        j -= 1
    else:  # glob had no non-literal at all: suffix == whole glob
        return glob, glob
    if suffix_start is None or j == suffix_start:
        suffix = ""
    return prefix, suffix


def _glob_classes(glob: str) -> tuple[frozenset[int], frozenset[int]]:
    """Every complete fnmatch ``[...]`` class in ``glob`` (#1364).

    Returns ``(starts, ends)``: the indices of the opening ``[`` and the
    indices just past each closing ``]``. Computed with one backward pass
    for the next-``]`` table and one forward pass for the classes, so
    bracket-heavy globs stay linear instead of rescanning per trailing
    ``]``. Mirrors ``_class_end``/``_class_start`` exactly: an optional
    ``!``, an optional literal ``]`` as the first member, then the next
    ``]`` closes the class; an unterminated ``[`` is a literal.
    """
    n = len(glob)
    next_close = [n] * (n + 1)
    for idx in range(n - 1, -1, -1):
        next_close[idx] = idx if glob[idx] == "]" else next_close[idx + 1]
    starts: set[int] = set()
    ends: set[int] = set()
    for i, c in enumerate(glob):
        if c != "[":
            continue
        j = i + 1
        if j < n and glob[j] == "!":
            j += 1
        if j < n and glob[j] == "]":
            j += 1
        close = next_close[j] if j <= n else n
        if close < n:
            starts.add(i)
            ends.add(close + 1)
    return frozenset(starts), frozenset(ends)


def _class_end(glob: str, i: int) -> int | None:
    """Index just past the ``]`` closing the class at ``i``, or None
    if fnmatch would treat the ``[`` as a literal (unterminated).

    Mirrors fnmatch.translate's own scan: optional ``!``, then an
    optional literal ``]`` as the first member, then up to the
    closing ``]``.
    """
    n = len(glob)
    j = i + 1
    if j < n and glob[j] == "!":
        j += 1
    if j < n and glob[j] == "]":
        j += 1
    while j < n and glob[j] != "]":
        j += 1
    return j + 1 if j < n else None


def _class_start(glob: str, end: int) -> int | None:
    """Index of the ``[`` opening the class that closes at ``end-1``,
    or None if the trailing ``]`` does not belong to a complete class.

    Scans forward from the last unmatched ``[`` candidates instead
    of guessing backward: the class (if any) ending at the final
    ``]`` must start at a ``[`` whose forward scan lands exactly
    there. (#943)
    """
    for i in range(len(glob)):
        if glob[i] == "[" and _class_end(glob, i) == end:
            return i
    # The class ending at `end-1` starts at the FIRST `[` whose scan
    # reaches it; earlier identical starts were consumed by it.
    return None


def _common_prefix(strings: list[str]) -> str:
    if not strings:
        return ""
    prefix = strings[0]
    for s in strings[1:]:
        while prefix and not s.startswith(prefix):
            prefix = prefix[:-1]
        if not prefix:
            break
    return prefix


def _common_suffix(strings: list[str]) -> str:
    if not strings:
        return ""
    suffix = strings[0]
    for s in strings[1:]:
        while suffix and not s.endswith(suffix):
            suffix = suffix[1:]
        if not suffix:
            break
    return suffix


def rules_for_files(rules: list[Rule], files: list[dict]) -> list[Rule]:
    """Rules applicable to at least one changed file (pathless rules always).

    Inverted vs. the original rules-outer scan (#943): distinct
    paths are normcased once, a rule is settled the moment any file
    matches it (shared any-file early exit), and `pending` shrinks
    as rules settle — so with every rule matched early the loop
    exits instead of scanning all files per rule. The no-match case
    still costs rules×files cheap pre-filter rejects (Rule's
    literal prefix/suffix) rather than regex runs on a
    100-glob alternation. Selection and order are unchanged:
    output follows the input rule order.
    """
    from .gate import file_path_key  # local: rules stays importable standalone

    # Container guard (#867): a non-list/tuple files value (None,
    # 123, ...) degrades to "no files" instead of raising TypeError
    # out of the review path. Entry-level and per-field guards live
    # in file_path_key (#1040).
    if not isinstance(files, (list, tuple)):
        files = []
    paths = [p for p in (file_path_key(f) for f in files) if p is not None]
    normcased = list(dict.fromkeys(os.path.normcase(p) for p in paths))
    # Partition scoped rules per glob bucket (#943/#1470): a rule is
    # indexed under every anchor char any of its bucketed globs
    # requires, plus the always-tested list if one of its globs has no
    # literal affix. A file then only tests the rules in its first-char
    # and last-char buckets plus the always-tested rules, instead of
    # every scoped rule (and mixed-scope globs no longer defeat the
    # fast path).
    by_first: dict[str, list[Rule]] = {}
    by_last: dict[str, list[Rule]] = {}
    unbucketed: list[Rule] = []
    for rule in rules:
        if not rule.paths:
            continue
        first_seen: set[str] = set()
        last_seen: set[str] = set()
        has_any = False
        for kind, char, _prefix, _suffix, _matcher in rule._buckets:
            if kind == "first":
                if char not in first_seen:
                    first_seen.add(char)
                    by_first.setdefault(char, []).append(rule)
            elif kind == "last":
                if char not in last_seen:
                    last_seen.add(char)
                    by_last.setdefault(char, []).append(rule)
            else:
                has_any = True
        if has_any:
            unbucketed.append(rule)
    pending: set[int] = {id(r) for r in unbucketed}
    for bucket in (*by_first.values(), *by_last.values()):
        pending.update(id(r) for r in bucket)
    matched: set[int] = set()
    for normcased_path in normcased:
        if not pending:
            break
        candidates = list(unbucketed)
        if normcased_path:
            candidates += by_first.get(normcased_path[0], ())
            candidates += by_last.get(normcased_path[-1], ())
        for rule in candidates:
            if id(rule) not in pending:
                continue
            if rule._matches_normcased(normcased_path):
                matched.add(id(rule))
                pending.discard(id(rule))
    return [r for r in rules if not r.paths or id(r) in matched]


def fetch_repo_config(github, repo: str, ref: str | None, installation_id: int):
    """Fetch + parse only review.toml at a pinned ref; best-effort.

    Split from fetch_repo_rules (#652) so the label-skip decision —
    which needs only the config — happens before the rules listing,
    rule files, auto files, and contracts are fetched. A
    missing/invalid ref or any fetch failure yields defaults.
    """
    if not isinstance(ref, str) or not _REF_RE.fullmatch(ref):
        logger.debug("repo config skipped (invalid ref)")
        return RepoConfig()
    try:
        text = github.get_file_contents(repo, CONFIG_PATH, ref, installation_id)
    except Exception as exc:  # noqa: BLE001 — config is best-effort
        _log_fetch_failure("config", exc)
        return RepoConfig()
    return parse_repo_config(text if isinstance(text, str) and text else None)


def _rule_scope_text(text: str) -> str | None:
    """Return just the frontmatter block as a parseable rule stub, or
    None when the text has no closed frontmatter (#1228)."""
    stripped = text.removeprefix("\ufeff")
    lines = stripped.split("\n")
    if lines and lines[0].strip() == "---":
        end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
        if end is not None:
            return "\n".join(lines[: end + 1]) + "\nx"
    return None


def fetch_repo_rules(
    github, repo: str, ref: str | None, installation_id: int, config=None, files=None
):
    """Fetch (config, rules, contracts) at a pinned ref; best-effort.

    ``github`` is duck-typed like ``GitHubApp`` (``get_file_contents`` /
    ``list_directory``). A missing/invalid ref or any fetch failure yields
    defaults for that piece — repo config must never block a review.
    Rules cut by the total budget carry Rule.truncated (#1808). Contracts
    are the config-named in-repo files (#27), capped at
    MAX_CONTRACT_CHARS total, as {"source", "text"} dicts with a
    "truncated" flag on partial text. ``config`` may be pre-fetched via
    fetch_repo_config (#652) to avoid a second review.toml read.
    """
    if not isinstance(ref, str) or not _REF_RE.fullmatch(ref):
        logger.debug("repo config/rules skipped (invalid ref)")
        return RepoConfig(), [], []

    def fetch(path: str) -> str | None:
        try:
            text = github.get_file_contents(repo, path, ref, installation_id)
        except Exception as exc:  # noqa: BLE001 — config/rules are best-effort
            _log_fetch_failure(f"file {path}", exc)
            return None
        return text if isinstance(text, str) and text else None

    if config is None:
        config = parse_repo_config(fetch(CONFIG_PATH))

    rules: list[Rule] = []
    budget = MAX_RULES_TOTAL_CHARS

    def add(source: str, text: str | None) -> None:
        nonlocal budget
        if budget <= 0 or not text:
            return
        # #1228: a path-scoped rule for an untouched folder neither gets
        # cut inside its frontmatter nor consumes chars needed by a rule
        # that matches the changed files. Decide applicability from the
        # frontmatter alone so a huge non-matching body is never parsed.
        if files is not None:
            scope = _rule_scope_text(text)
            if scope is not None:
                probe = parse_rule_file(source, scope)
                if probe.paths and not rules_for_files([probe], files):
                    return
        rule = parse_rule_file(source, text)
        if not rule.text:
            return
        # #408: charge the serialized frontmatter (source/paths/severity,
        # as they ship in the prompt payload) in addition to the body, so
        # a tiny body cannot smuggle huge path lists past the budget.
        payload = {**rule.as_payload(), "text": ""}
        frontmatter_bytes = _utf8_len(json.dumps(payload, ensure_ascii=False))
        kept = _utf8_prefix(rule.text, max(0, budget - frontmatter_bytes))
        if not kept:
            # No room for any of the body: skip the rule rather than
            # emitting an empty one.
            return
        rule = replace(
            rule,
            text=kept,
            truncated=rule.truncated or _utf8_len(kept) < _utf8_len(rule.text),
        )
        budget -= frontmatter_bytes + _utf8_len(kept)
        rules.append(rule)

    try:
        names = github.list_directory(repo, RULES_DIR, ref, installation_id)
        # Consume the listing inside the try (#355): a misbehaving
        # client returning None, or a generator raising mid-iteration,
        # must degrade to "no rules dir" like any other fetch failure —
        # the docstring above promises repo config never blocks a review.
        rule_names = sorted(
            n for n in names if isinstance(n, str) and n.endswith(".md")
        )[:_MAX_RULE_FILES]
    except Exception as exc:  # noqa: BLE001 — no rules dir is the common case
        _log_fetch_failure("rules directory", exc)
        rule_names = []
    for name in rule_names:
        if budget <= 0:
            # #295: check the budget before fetching (mirroring the
            # contracts loop) so an exhausted budget never downloads
            # more rule files only to discard them.
            break
        add(f"{RULES_DIR}/{name}", fetch(f"{RULES_DIR}/{name}"))
    for auto in AUTO_RULE_FILES:
        if budget <= 0:
            break
        add(auto, fetch(auto))

    contracts: list[dict] = []
    contract_budget = MAX_CONTRACT_CHARS
    for contract_path in config.context_files:
        if contract_budget <= 0:
            break
        text = fetch(contract_path)
        if not text:
            continue
        kept = _utf8_prefix(text, contract_budget)
        contract_budget -= _utf8_len(kept)
        contract: dict[str, str | bool] = {"source": contract_path, "text": kept}
        if _utf8_len(kept) < _utf8_len(text):
            contract["truncated"] = True
        contracts.append(contract)
    return config, rules, contracts
