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
import logging
import math
import os.path
import re
import tomllib
from dataclasses import dataclass, field, replace

logger = logging.getLogger(__name__)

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
    _matcher: re.Pattern[str] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        # One combined regex per rule (#749): at the documented caps
        # (53 rules x 100 globs x 3000 files) per-glob fnmatch spent
        # ~8.5s per review matching. fnmatch.translate already emits
        # (?s:...)\\Z patterns, so the alternation keeps fnmatch's
        # semantics exactly (pinned by a corpus test). Globs are
        # normcased at compile time and the path at match time so
        # fnmatch's OS-case folding is preserved (#749 review).
        if self.paths:
            combined = "(?:" + "|".join(
                fnmatch.translate(os.path.normcase(g)).removesuffix("\\Z")
                for g in self.paths
            ) + ")\\Z"
            object.__setattr__(self, "_matcher", re.compile(combined))

    def applies_to(self, path: str) -> bool:
        if not self.paths:
            return True
        return self._matcher.match(os.path.normcase(path)) is not None

    def as_payload(self) -> dict:
        entry = {"source": self.source, "text": self.text}
        if self.paths:
            entry["paths"] = list(self.paths)
        if self.severity:
            entry["severity"] = self.severity
        return entry


def _clean_str_list(value: object, cap: int) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    cleaned = [v.strip() for v in value if isinstance(v, str) and v.strip()]
    return tuple(cleaned[:cap])


def parse_repo_config(text: str | None) -> RepoConfig:
    """Parse + validate review.toml text; any defect falls back to defaults."""
    if not text or not text.strip():
        return RepoConfig()
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        logger.debug("repo review.toml is not valid TOML; ignoring")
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
        skip_paths=_clean_str_list(data.get("skip_paths"), _MAX_PATH_GLOBS),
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
    cannot evict valid repos from the bounded list.
    """
    if not isinstance(value, list):
        return ()
    valid: list[str] = []
    for raw in value:
        if not isinstance(raw, str):
            continue
        repo = raw.strip()
        if (
            _LINKED_REPO_RE.fullmatch(repo)
            and not any(part in (".", "..") for part in repo.split("/"))
            and repo not in valid
        ):
            valid.append(repo)
            if len(valid) >= _MAX_LINKED_REPOS:
                break
    return tuple(valid)


def _clean_context_files(value: object) -> tuple[str, ...]:
    """Validate @file:/plain repo-relative contract paths (#27)."""
    cleaned = []
    for raw in _clean_str_list(value, _MAX_CONTEXT_FILES):
        path = raw[len("@file:"):].strip() if raw.startswith("@file:") else raw
        if (
            path
            and not path.startswith("/")
            and all(part not in ("", ".", "..") for part in path.split("/"))
        ):
            cleaned.append(path)
    return tuple(dict.fromkeys(cleaned))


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


def parse_rule_file(source: str, text: str) -> Rule:
    """Split optional frontmatter (``paths`` / ``severity``) from the body.

    Frontmatter is a deliberately tiny YAML subset parsed by hand (no new
    dependency): ``key: value`` lines, an inline ``[a, b]`` list or a
    following ``- item`` block list for ``paths``, and a scalar
    ``severity``. Anything unrecognized is ignored; the body is the rule.
    """
    paths: tuple[str, ...] = ()
    severity: str | None = None
    body = text
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
        if end is not None:
            fm = lines[1:end]
            body = "\n".join(lines[end + 1:])
            current_key: str | None = None
            collected: list[str] = []
            for line in fm:
                stripped = line.strip()
                if current_key == "paths" and stripped.startswith("-"):
                    item = stripped[1:].strip().strip("'\"")
                    if item:
                        collected.append(item)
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
                    current_key = "paths"
                    if value.startswith("[") and value.endswith("]"):
                        collected = [
                            v.strip().strip("'\"")
                            for v in value[1:-1].split(",")
                            if v.strip()
                        ]
                        current_key = None
                    elif value:
                        collected = [value.strip("'\"")]
                elif key == "severity":
                    candidate = value.strip().strip("'\"").lower()
                    severity = candidate if candidate in _SEVERITIES else None
            paths = tuple(collected[:_MAX_PATH_GLOBS])
    return Rule(source=source, text=body.strip(), paths=paths, severity=severity)


def rules_for_files(rules: list[Rule], files: list[dict]) -> list[Rule]:
    """Rules applicable to at least one changed file (pathless rules always)."""
    paths = [
        f.get("filename") or f.get("path")
        for f in files
        if isinstance(f.get("filename") or f.get("path"), str)
    ]
    return [r for r in rules if not r.paths or any(r.applies_to(p) for p in paths)]


def fetch_repo_config(github, repo: str, ref: str | None, installation_id: int):
    """Fetch + parse only review.toml at a pinned ref; best-effort.

    Split from fetch_repo_rules (#652) so the label-skip decision —
    which needs only the config — happens before the rules listing,
    rule files, auto files, and contracts are fetched. A
    missing/invalid ref or any fetch failure yields defaults.
    """
    if not isinstance(ref, str) or not _REF_RE.fullmatch(ref):
        return RepoConfig()
    try:
        text = github.get_file_contents(repo, CONFIG_PATH, ref, installation_id)
    except Exception:  # noqa: BLE001 — config is best-effort
        logger.debug("repo config skipped")
        return RepoConfig()
    return parse_repo_config(text if isinstance(text, str) and text else None)


def fetch_repo_rules(github, repo: str, ref: str | None, installation_id: int, config=None):
    """Fetch (config, rules, contracts) at a pinned ref; best-effort.

    ``github`` is duck-typed like ``GitHubApp`` (``get_file_contents`` /
    ``list_directory``). A missing/invalid ref or any fetch failure yields
    defaults for that piece — repo config must never block a review.
    Contracts are the config-named in-repo files (#27), capped at
    MAX_CONTRACT_CHARS total, as {"source", "text"} dicts. ``config``
    may be pre-fetched via fetch_repo_config (#652) to avoid a
    second review.toml read.
    """
    if not isinstance(ref, str) or not _REF_RE.fullmatch(ref):
        return RepoConfig(), [], []

    def fetch(path: str) -> str | None:
        try:
            text = github.get_file_contents(repo, path, ref, installation_id)
        except Exception:  # noqa: BLE001 — config/rules are best-effort
            logger.debug("repo file %s skipped", path)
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
        rule = parse_rule_file(source, text[:budget])
        if not rule.text:
            return
        budget -= len(rule.text)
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
    except Exception:  # noqa: BLE001 — no rules dir is the common case
        logger.debug("repo rules directory skipped")
        rule_names = []
    for name in rule_names:
        add(f"{RULES_DIR}/{name}", fetch(f"{RULES_DIR}/{name}"))
    for auto in AUTO_RULE_FILES:
        add(auto, fetch(auto))

    contracts: list[dict] = []
    contract_budget = MAX_CONTRACT_CHARS
    for contract_path in config.context_files:
        if contract_budget <= 0:
            break
        text = fetch(contract_path)
        if not text:
            continue
        kept = text[:contract_budget]
        contract_budget -= len(kept)
        contracts.append({"source": contract_path, "text": kept})
    return config, rules, contracts
