"""Local CLI: review a git diff before pushing (issue #16).

Builds the same PR dict the worker feeds to ``review_pr`` from
``git diff`` — working tree vs HEAD by default, ``--staged`` for the
index, or ``--base <ref>`` for ``<ref>...HEAD`` (merge-base diff, the
same surface a PR would show). No new dependencies: git is invoked via
subprocess.

Given a public GitHub PR URL instead, reviews that PR and prints the
result; nothing is posted.

Flags:
  --staged              review only staged changes
  --base <ref>          review <ref>...HEAD (commits on this branch)
  --fail-on <severity>  exit 1 when any finding is at/above the severity
                        (blocker|major|minor|nit) — CI-gateable
  --prompt-only         compact single-line JSON findings for agent loops
  --title <text>        PR title handed to the model (default: empty)
  --fix                 apply gated suggestion blocks to the working
                        tree and re-review, bounded (issue #22)
  --max-fix-iterations  --fix loop cap (default 2, hard max 5)
  --check-command <cmd> with --fix: run cmd after each apply round;
                        its failure output feeds the next review

--fix is deliberately local-only: it edits your working tree and
re-reviews, never pushes, branches, or merges. A worker-side
auto-fix-PR (with CI iteration) needs bounded write access this
CLI surface does not have — see issue #22.

Runs entirely against the same env-configured model route as the
worker (local model included — see README "Local Model Setup").
"""

from __future__ import annotations

from scripts._cli import quiet_broken_pipe

import argparse
import codecs
import contextlib
import errno
import io
import json
import math
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from engine.config import Settings
from engine.gate import path_skipped
from engine.git_path import unquote_git_path
from engine.prompt import PROMPT_VERSION, _utf8_len, _utf8_prefix
from engine.reviewer import review_pr
from engine.rules import (
    AUTO_RULE_FILES,
    CONFIG_PATH,
    MAX_CONTRACT_CHARS,
    MAX_RULES_TOTAL_CHARS,
    RULES_DIR,
    _MAX_RULE_FILES,
    effective_settings,
    parse_repo_config,
    parse_rule_file,
    rules_for_files,
)
from engine.schema import SEVERITIES, Comment, is_finite_number
from scripts.pr_source import fetch_public_pr, parse_pr_url

# Single subprocess.run reference (pinned by test_capability_boundary):
# every helper takes this as its injectable runner default.
_DEFAULT_RUNNER = subprocess.run

# Same order simple_review.py serializes Comment fields, minus reasoning
# noise for the compact agent-loop output.
_PROMPT_ONLY_FIELDS = (
    "path",
    "line",
    "severity",
    "category",
    "title",
    "body",
    "confidence",
    "suggestion",
)


def _cli_settings() -> Settings:
    # install .env, never the tree's (#809). Prompt: what the delivery
    # worker queues; the engine default (v6) never asks for the
    # suggestions --fix applies (#1234).
    return Settings.from_env(
        dotenv_install_dir=True, default_prompt_version=PROMPT_VERSION
    )


def _diff_target_path(line: str, fallback: str) -> str:
    """Path from a `+++ b/<path>` / `--- a/<path>` header line.

    The header is `+++ <path>\t<timestamp>` in traditional diffs and
    `+++ <path>` in git's; git uses a literal tab as the delimiter and
    C-quotes any path containing a literal tab. Split at the first tab
    and strip nothing else (#352): a filename's own leading/trailing
    spaces are significant and `.strip()` would eat them, misattributing
    findings and making `--fix` silently skip the real file.
    """
    raw = line[4:].split("\t", 1)[0]
    # CRLF diff text (#696): the line's trailing \r is line ending,
    # not filename — drop exactly one (spaces preserved, #352) so
    # the /dev/null sentinel, quote guard, and a//b/ strips see the
    # real token.
    raw = raw.removesuffix("\r")
    if raw == "/dev/null":
        return fallback
    raw = unquote_git_path(raw)
    for prefix in ("a/", "b/"):
        if raw.startswith(prefix):
            return raw[len(prefix) :]
    return raw


def parse_unified_diff(diff: str) -> list[dict]:
    """Split `git diff` output into [{"filename": ..., "patch": ...}].

    The patch per file starts at its first hunk header (the gate and the
    prompt truncation both work from hunks). Binary/mode-only files get
    an empty patch and are filtered out downstream like patch-less
    GitHub files. Deletions take their path from the `--- a/` header.
    """
    files: list[dict] = []
    current: dict | None = None
    old_path = ""
    # #313: accumulate patch lines in a list and join once per file;
    # `current["patch"] += line` per line was quadratic on large hunks.
    patch_lines: list[str] = []
    # #1660: a submodule pointer change (gitlink, mode 160000) is
    # header-only numeric data, not file content to review.
    gitlink = False
    # Split on \n only: str.splitlines() also breaks on \x0b/\x0c/U+0085
    # etc., which git emits verbatim inside changed lines — splitting
    # there would insert spurious newlines mid-hunk.
    lines = diff.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # artifact of a trailing newline, not a body line
    for line in lines:
        if line.startswith(("diff --cc ", "diff --combined ")):
            # Combined format (merge conflicts): ONE path token, no
            # a/ b/ pair (#449). Like `diff --git` it starts a new
            # file — ignoring it merged its text into the previous
            # file's patch or dropped the file entirely.
            rest = line.split(" ", 2)[2] if line.count(" ") >= 2 else ""
            rest = rest.removesuffix("\r")  # CRLF line ending (#696)
            fallback = (
                unquote_git_path(rest) if rest.startswith('"') else rest.strip('"')
            )
            if current is not None:
                current["patch"] = "".join(patch_lines)
            current = {"filename": fallback, "patch": ""}
            files.append(current)
            patch_lines = []
            old_path = ""
            gitlink = False
            continue
        if line.startswith("diff --git "):
            # Fallback name for files without ---/+++ headers (binary,
            # mode-only): the b-side of `diff --git a/<path> b/<path>`.
            rest = line[len("diff --git ") :].removesuffix("\r")  # CRLF (#696)

            # Git quotes each token independently (#697): a non-ASCII
            # side is C-quoted while the ASCII side stays bare, so
            # parse the two tokens one at a time rather than assuming
            # both-quoted or neither. "fallback" is the bare filename
            # (b/ prefix removed exactly once, where the prefix is
            # consumed); a bare filename may itself start with b/
            # and must keep it. No .strip() (#352): remainder verbatim.
            def _quoted_token(s: str) -> tuple[str, str]:
                m = re.match(r'"(?:\\.|[^"\\])*"', s)
                if m:
                    return unquote_git_path(m.group(0)), s[m.end() :].lstrip(" ")
                return "", s

            def _bare_name(s: str) -> str:
                return s[2:] if s.startswith("b/") else s

            if rest.startswith('"'):
                # Quoted a-side: quoted token, then the b-side token.
                _a_side, rest = _quoted_token(rest)
                if rest.startswith('"'):
                    b_side, _ = _quoted_token(rest)
                    fallback = _bare_name(b_side)
                else:
                    # Bare b-side is the remainder, ``b/`` prefix and
                    # all (spaces preserved, #352).
                    fallback = _bare_name(rest.strip('"'))
            else:
                # Bare a-side. A quoted b-side boundary is found
                # FIRST: a bare ` b/` partition could match inside
                # the a-path or the quoted token and hijack the name.
                if ' "b/' in rest:
                    _head, _sep, _tail = rest.partition(' "')
                    b_side, _ = _quoted_token('"' + _tail)
                    fallback = _bare_name(b_side)
                else:
                    # Bare token may itself contain spaces (#352/#207):
                    # the ` b/` boundary delimits it. When the path
                    # itself contains " b/", prefer a boundary whose
                    # a-side and b-side halves match (binary/mode-only
                    # entries carry the same path twice).
                    _head, sep, b_rest = rest.partition(" b/")
                    fallback = b_rest.strip('"') if sep else ""
                    if rest.startswith("a/"):
                        pos = rest.find(" b/")
                        while pos != -1:
                            if rest[2:pos] and rest[2:pos] == rest[pos + 3 :]:
                                fallback = rest[pos + 3 :].strip('"')
                                break
                            pos = rest.find(" b/", pos + 1)
            if current is not None:
                current["patch"] = "".join(patch_lines)
            current = {"filename": fallback, "patch": ""}
            files.append(current)
            patch_lines = []
            old_path = ""
            gitlink = False
            continue
        if current is None:
            continue
        if not patch_lines:
            # Still in this file's header region: only ---/+++ (and the
            # first @@, which starts the patch) are meaningful. Once a
            # hunk has started, EVERY line is body until the next
            # `diff --git` — a removed line `-- foo` arrives as
            # `--- foo` and must not be reparsed as a file header.
            if line.startswith(
                ("index ", "new file mode ", "deleted file mode ")
            ) and line.removesuffix("\r").rstrip().endswith(" 160000"):
                # #1660: gitlink header — `index <a>..<b> 160000` is a
                # submodule pointer, not a file. Its body is only
                # `Subproject commit <hash>` lines in a 1-line pseudo-
                # hunk; parsing it as text would bill a review of two
                # hashes and anchor findings at a directory that --fix
                # can never apply. Treat it as patchless (like binary).
                gitlink = True
                continue
            if line.startswith("--- "):
                old_path = _diff_target_path(line, "")
            elif line.startswith("+++ "):
                current["filename"] = _diff_target_path(line, old_path)
            elif line.startswith("@@"):
                if gitlink:
                    continue
                patch_lines.append(line + "\n")
            continue
        if line.startswith(("-Subproject commit ", "+Subproject commit ")) and all(
            previous.startswith(("@@", "-Subproject commit ", "+Subproject commit "))
            for previous in patch_lines
        ):
            # #1660 belt-and-braces: a gitlink's pointer body is not
            # reviewable text even if its header carried no index line.
            # #2665: only clear an all-gitlink pseudo-hunk; an ordinary
            # file adding/removing such a line keeps its patch.
            gitlink = True
            patch_lines = []
            continue
        patch_lines.append(line + "\n")
    if current is not None:
        current["patch"] = "".join(patch_lines)
    return [f for f in files if f["filename"]]


def build_pr_from_diff(diff: str, *, title: str = "", body: str = "") -> dict:
    """PR dict in the shape review_pr/worker use, from raw diff text."""
    return {"title": title, "body": body, "files": parse_unified_diff(diff)}


def _git_show(
    ref: str, path: str, *, cwd: str | None = None, runner=_DEFAULT_RUNNER
) -> str | None:
    """Read a blob at ``ref`` (the BASE side) or return None (#1307).

    Best-effort like the worker's fetch_repo_rules: a missing git,
    missing path, or non-blob is simply "no repo context".
    """
    try:
        result = runner(
            ["git", "show", f"{ref}:{path}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            check=False,
            timeout=_FETCH_DIFF_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if getattr(result, "returncode", 1) != 0:
        return None
    text = getattr(result, "stdout", None)
    return text if isinstance(text, str) and text else None


def _git_list_md_dir(
    ref: str, path: str, *, cwd: str | None = None, runner=_DEFAULT_RUNNER
) -> list[str]:
    """Names of direct ``.md`` entries under ``path`` at ``ref`` (#1307)."""
    try:
        result = runner(
            ["git", "ls-tree", "--name-only", ref, f"{path}/"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            check=False,
            timeout=_FETCH_DIFF_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
    except (subprocess.TimeoutExpired, OSError):
        return []
    if getattr(result, "returncode", 1) != 0:
        return []
    prefix = f"{path}/"
    names: list[str] = []
    for line in (getattr(result, "stdout", "") or "").splitlines():
        entry = line.strip()
        if not entry.startswith(prefix):
            continue
        name = entry[len(prefix) :]
        if name and "/" not in name and name.endswith(".md"):
            names.append(name)
    return names


def load_repo_context(
    ref: str = "HEAD", *, cwd: str | None = None, runner=_DEFAULT_RUNNER
):
    """Load ``(config, rules, contracts)`` from the BASE side ref (#1307).

    Mirrors the worker's fetch_repo_rules so pre-push results match the
    PR review: `.pascal/review.toml`, `.pascal/rules/*.md`, and the
    auto-detected AGENTS.md / CLAUDE.md / .cursorrules, plus config
    context contracts. Read via ``git show <ref>:<path>`` — never the
    working tree — so the change under review cannot weaken its own
    review (matches the worker reading the PR's base SHA).
    """
    config = parse_repo_config(_git_show(ref, CONFIG_PATH, cwd=cwd, runner=runner))
    rules = []
    budget = MAX_RULES_TOTAL_CHARS

    def add(source: str, text: str | None) -> None:
        nonlocal budget
        if budget <= 0 or not text:
            return
        rule = parse_rule_file(
            source, _utf8_prefix(text, budget), truncated=_utf8_len(text) > budget
        )
        if not rule.text:
            return
        budget -= _utf8_len(rule.text)
        rules.append(rule)

    names = sorted(_git_list_md_dir(ref, RULES_DIR, cwd=cwd, runner=runner))[
        :_MAX_RULE_FILES
    ]
    for name in names:
        add(
            f"{RULES_DIR}/{name}",
            _git_show(ref, f"{RULES_DIR}/{name}", cwd=cwd, runner=runner),
        )
    for auto in AUTO_RULE_FILES:
        add(auto, _git_show(ref, auto, cwd=cwd, runner=runner))

    contracts: list[dict] = []
    contract_budget = MAX_CONTRACT_CHARS
    for contract_path in config.context_files:
        if contract_budget <= 0:
            break
        text = _git_show(ref, contract_path, cwd=cwd, runner=runner)
        if not text:
            continue
        kept = _utf8_prefix(text, contract_budget)
        contract_budget -= _utf8_len(kept)
        contract: dict = {"source": contract_path, "text": kept}
        if _utf8_len(kept) < _utf8_len(text):
            contract["truncated"] = True
        contracts.append(contract)
    return config, rules, contracts


def apply_repo_context(pr: dict, settings, *, base_ref: str = "HEAD"):
    """Filter/annotate a local PR with base-side config, rules, contracts.

    Returns the effective settings (repo config overrides env settings,
    like the worker's effective_settings) (#1307).
    """
    config, rules, contracts = load_repo_context(base_ref)
    files = pr.get("files") or []
    if config.skip_paths:
        files = [f for f in files if not path_skipped(f, config.skip_paths)]
        pr["files"] = files
    pr["rules"] = [r.as_payload() for r in rules_for_files(rules, files)]
    pr["contracts"] = contracts
    return effective_settings(settings, config)


# Well-known empty-tree object id: `git diff <empty-tree>` works on a
# repository with no commits.
_EMPTY_TREE_HASH = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


# Total byte cap for one `git diff` capture (#225): git diff used to
# buffer the child's whole stdout via capture_output before
# parse_unified_diff/prompt caps applied, so a huge generated/minified
# diff grew memory without bound. The real subprocess path streams and
# fails cleanly past this budget instead.
_MAX_DIFF_BYTES = 16 * 1024 * 1024
_DIFF_STDERR_TAIL_BYTES = 8192


def _run_git_diff_streaming(args, *, cwd) -> str:
    """Stream `git diff` with a hard byte cap and timeout (#225)."""
    try:
        proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            start_new_session=True,
        )
    except OSError as exc:
        raise RuntimeError(str(exc) or "git diff failed") from exc
    assert proc.stdout is not None and proc.stderr is not None
    out_chunks: list[bytes] = []
    out_bytes = 0
    overflow = threading.Event()
    err_tail = [b""]

    def read_stdout() -> None:
        nonlocal out_bytes
        try:
            for chunk in iter(lambda: proc.stdout.read(65536), b""):
                out_bytes += len(chunk)
                if out_bytes > _MAX_DIFF_BYTES:
                    overflow.set()
                    _kill_group(proc)
                    return
                out_chunks.append(chunk)
        except (OSError, ValueError):
            pass

    def read_stderr() -> None:
        try:
            for chunk in iter(lambda: proc.stderr.read(65536), b""):
                err_tail[0] = (err_tail[0] + chunk)[-_DIFF_STDERR_TAIL_BYTES:]
        except (OSError, ValueError):
            pass

    readers = [
        threading.Thread(target=read_stdout, daemon=True),
        threading.Thread(target=read_stderr, daemon=True),
    ]
    for reader in readers:
        reader.start()
    timed_out = False
    try:
        returncode = proc.wait(timeout=_FETCH_DIFF_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(proc)
        try:
            returncode = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            returncode = 124
    if overflow.is_set():
        _kill_group(proc)
    elif timed_out:
        _kill_group(proc)
    for reader in readers:
        reader.join(timeout=5)
    if not any(reader.is_alive() for reader in readers):
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(OSError, ValueError):
                stream.close()
    if timed_out:
        raise RuntimeError(f"git diff timed out after {_FETCH_DIFF_TIMEOUT_S}s")
    if overflow.is_set():
        raise RuntimeError(f"git diff output exceeds {_MAX_DIFF_BYTES}-byte limit")
    stderr_text = err_tail[0].decode("utf-8", "replace")
    if returncode != 0:
        detail = stderr_text.strip() or f"git diff exited {returncode}"
        raise RuntimeError(detail)
    # errors="replace": a changed line in a legacy-encoded file must not
    # crash the CLI with UnicodeDecodeError — review what we can decode.
    return b"".join(out_chunks).decode("utf-8", "replace")


def _run_git_diff(args, *, cwd, runner) -> str:
    # The default real-subprocess path streams the diff with a byte cap
    # (#225). Injected runners (the test seam) keep the simple
    # capture_output contract.
    if (
        getattr(runner, "__module__", None) == "subprocess"
        and getattr(runner, "__name__", None) == "run"
    ):
        # Identity check without a second `subprocess.run` reference so
        # the capability-boundary pin (run: 1) keeps guarding the sole
        # default-arg binding.
        return _run_git_diff_streaming(args, cwd=cwd)
    # errors="replace": a changed line in a legacy-encoded file must not
    # crash the CLI with UnicodeDecodeError — review what we can decode.
    # timeout/stdin (#567): a stalling external diff/textconv/filter driver
    # must not hang the pre-push gate forever, and git must never read a
    # credential/filter prompt from the inherited terminal.
    try:
        result = runner(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            check=False,
            timeout=_FETCH_DIFF_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"git diff timed out after {_FETCH_DIFF_TIMEOUT_S}s"
        ) from exc
    except OSError as exc:
        # #1621: a spawn error (git missing, cwd gone) must surface as
        # RuntimeError like every other fetch_diff failure — the same
        # contract _head_resolves enforces for the default surface.
        raise RuntimeError(str(exc) or "git diff failed") from exc
    if result.returncode != 0:
        detail = (result.stderr or "").strip() or f"git diff exited {result.returncode}"
        raise RuntimeError(detail)
    return result.stdout


def _head_resolves(runner, cwd) -> bool:
    """True iff HEAD names a commit (False on an unborn HEAD, #694).

    Only a clean non-zero exit means unborn. OSError (git missing /
    cwd gone) and TimeoutExpired (a hanging git on a committed repo
    must not silently switch to the empty-tree surface) surface as
    the same RuntimeError the diff path raises — a raw spawn error
    must not leak from the default surface while staged/base raise
    RuntimeError.
    """
    try:
        probe = runner(
            ["git", "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            check=False,
            timeout=_FETCH_DIFF_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"git diff timed out after {_FETCH_DIFF_TIMEOUT_S}s"
        ) from exc
    except OSError as exc:
        raise RuntimeError(str(exc) or "git rev-parse failed") from exc
    return probe.returncode == 0


def _empty_tree_hash(runner, cwd) -> str:
    """Empty-tree object id in the repository's own object format (#2102).

    ``git hash-object -t tree /dev/null`` returns the SHA-1 id in a
    SHA-1 repo and the SHA-256 id in a SHA-256 repo, so an unborn
    SHA-256 HEAD diffs against an object that exists. On any probe
    failure (missing git, timeout, unexpected output) fall back to the
    well-known SHA-1 id (#694)."""
    try:
        probe = runner(
            ["git", "hash-object", "-t", "tree", os.devnull],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            check=False,
            timeout=_FETCH_DIFF_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
    except (subprocess.TimeoutExpired, OSError):
        return _EMPTY_TREE_HASH
    if probe.returncode != 0:
        return _EMPTY_TREE_HASH
    candidate = (probe.stdout or "").strip().lower()
    if len(candidate) in (40, 64) and all(ch in "0123456789abcdef" for ch in candidate):
        return candidate
    return _EMPTY_TREE_HASH


def fetch_diff(
    *,
    staged: bool = False,
    base: str | None = None,
    cwd: str | None = None,
    runner=_DEFAULT_RUNNER,
) -> str:
    """Run git diff for the requested surface; raise RuntimeError on failure.

    `--submodule=short` is pinned on every surface (#1659): a repo
    configured with `diff.submodule=diff` otherwise recurses into
    nested submodule repos and emits ordinary file hunks for files
    inside them, so `--fix` would write into a different git repo
    than the one being reviewed.

    `--no-ext-diff` and `--no-textconv` are pinned on every surface
    (#1658): external diff drivers and textconv filters transform the
    diff content into a different coordinate space than the working-
    tree file, so `--fix` applying a suggestion by line number would
    write to the wrong line (or overwrite a binary file).

    `--no-relative` is pinned on every surface (#693): a repo with
    `diff.relative=true` emits cwd-relative paths when run from a
    subdirectory, so `allowed_paths` would be cwd-relative while
    `--fix` applies at the worktree toplevel — writing the wrong file.

    Output format is pinned too (#556): local gitconfig `color.ui=always`
    or `diff.mnemonicPrefix` otherwise color the output or rewrite the
    `a/`/`b/` prefixes, which the parser cannot handle (false-clean exit
    0, or findings anchored to `w/a.py`).
    """
    # #420: an explicit empty/blank base must not silently fall back to the
    # working-tree surface (git diff HEAD).
    if base is not None and not base.strip():
        raise ValueError("base must not be empty")
    if base:
        if base.startswith("-"):
            # #570: a leading-dash base is parsed by git as an option
            # (e.g. --output=FILE diverts the diff and the CLI sees an
            # empty stdout, reporting a false-clean "No changes to
            # review." exit 0). Refuse it before spawning git.
            raise RuntimeError(f"invalid diff base {base!r}: must not start with '-'")
        args = [
            "git",
            "diff",
            "--submodule=short",
            "--no-ext-diff",
            "--no-textconv",
            "--no-relative",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            f"{base}...HEAD",
        ]
    elif staged:
        args = [
            "git",
            "diff",
            "--submodule=short",
            "--no-ext-diff",
            "--no-textconv",
            "--no-relative",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--staged",
        ]
    else:
        # Default surface diffs against HEAD; on an unborn HEAD (no
        # commits yet, #694) `git diff HEAD` errors outright, so fall
        # back to the empty tree — the same working-tree surface.
        target = (
            "HEAD" if _head_resolves(runner, cwd) else _empty_tree_hash(runner, cwd)
        )
        args = [
            "git",
            "diff",
            "--submodule=short",
            "--no-ext-diff",
            "--no-textconv",
            "--no-relative",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            target,
        ]
    return _run_git_diff(args, cwd=cwd, runner=runner)


def untracked_files(*, cwd: str | None = None, runner=subprocess.run) -> list[str]:
    """List untracked, non-ignored files (#559). Best-effort: [] on failure."""
    try:
        result = runner(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            check=False,
            timeout=_FETCH_DIFF_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0 or not result.stdout:
        return []
    return sorted(p for p in result.stdout.split("\0") if p)


def _print_untracked_notice() -> None:
    """Tell the operator when an empty diff hides untracked files (#559)."""
    paths = untracked_files()
    if not paths:
        return
    print(
        "Note: untracked files are not reviewed (stage them with `git add`):",
        file=sys.stderr,
    )
    for path in paths[:50]:
        print(f"  {path}", file=sys.stderr)
    if len(paths) > 50:
        print(f"  ... and {len(paths) - 50} more", file=sys.stderr)


def _bounded_number(value):
    # #1738: a huge-int line/confidence (10**5000) crashes both
    # output arms with the raw 4300-digit ValueError after the
    # billed review. Degrade past-sane magnitudes (mirrors the
    # worker's _bounded_int) so findings still print; ordinary
    # values pass verbatim.
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and abs(value) >= 10**18:
        return None
    if isinstance(value, float):
        # Non-finite floats pass through: allow_nan=False still
        # raises loudly for them (#1712); only finite-huge degrades.
        if math.isfinite(value) and abs(value) >= 10**18:
            return None
    return value


def _finding_dict(comment: Comment) -> dict:
    data = {name: getattr(comment, name) for name in _PROMPT_ONLY_FIELDS}
    data["line"] = _bounded_number(data["line"])
    data["confidence"] = _bounded_number(data["confidence"])
    if not data["suggestion"]:
        del data["suggestion"]
    return data


def format_findings(comments: list[Comment], *, prompt_only: bool) -> str:
    if prompt_only:
        # allow_nan=False (#1712): a directly-constructed Comment can
        # carry non-finite confidence (to_comment guards the model
        # path, but replace/rehydration bypass it) — bare NaN/Infinity
        # literals are invalid JSON for every strict consumer. Raising
        # loudly mirrors the store contract (_dumps_json).
        return json.dumps(
            [_finding_dict(c) for c in comments],
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    if not comments:
        return "No findings."
    lines = []
    for c in comments:
        lines.append(
            f"{c.path}:{_bounded_number(c.line)} [{c.severity}/{c.category}] {c.title}"
        )
        if c.body:
            lines.append(f"    {c.body}")
    return "\n".join(lines)


MAX_FIX_SUGGESTIONS_PER_ITERATION = 20
HARD_MAX_FIX_ITERATIONS = 5
# Upper bound for a file the --fix applier reads into memory (#1964).
# Mirrors engine.providers.MAX_FETCH_BYTES (4 MiB): a larger target is
# inapplicable at selection time instead of reading and line-splitting
# the whole file (~3x memory) into file_cache.
MAX_FIX_FILE_BYTES = 4 * 1024 * 1024


def _repo_root(runner=subprocess.run, cwd: str | Path | None = None) -> Path | None:
    """Git worktree root for --fix path resolution (#693).

    `git diff` emits repo-root-relative filenames regardless of the cwd
    it ran in, so applying suggestions from a subdirectory must be
    rooted at the toplevel. Rooting at cwd silently missed the diff's
    file and could overwrite an unrelated colliding path under the
    subdirectory instead. Returns None outside a git worktree (tests
    stub fetch_diff) so callers can fall back to cwd.
    """
    try:
        probe = runner(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(cwd) if cwd is not None else None,
            check=False,
            timeout=_FETCH_DIFF_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if probe.returncode != 0:
        return None
    raw = (probe.stdout or "").strip()
    return Path(raw) if raw else None


def _snapshot_working_tree(
    paths, *, root: str | Path | None = None
) -> dict[str, list[str]]:
    """Capture the reviewed working-tree content for the given paths (#1618).

    `--fix` applies each suggestion to the file *as it exists at apply
    time*, after a billed, multi-second review. Snapshotting the lines
    the model actually reviewed lets `apply_suggestions` skip any
    `(path, line)` whose current text no longer matches, instead of
    overwriting an unrelated concurrent edit at that line number.
    """
    root = Path.cwd() if root is None else Path(root)
    root_resolved = root.resolve()
    snapshot: dict[str, list[str]] = {}
    for path in paths:
        if not isinstance(path, str):
            continue
        try:
            lexical = root / path
            # Mirror _load's selection guards (#2177): refuse symlinked
            # components, oversized files, and read-only targets, so the
            # pre-review snapshot only covers paths apply_suggestions
            # could actually apply to and never reads/splits a huge file.
            probe = lexical
            symlinked = False
            while True:
                # root itself is probed before the break: when probe
                # reaches root the is_symlink check runs first.
                if probe.is_symlink():
                    symlinked = True
                    break
                if probe == root or root not in probe.parents:
                    break
                probe = probe.parent
            if symlinked:
                continue
            target = lexical.resolve()
            if not target.is_relative_to(root_resolved) or not target.is_file():
                continue
            st = target.stat()
            if st.st_size > MAX_FIX_FILE_BYTES:
                continue
            if not (stat.S_IMODE(st.st_mode) & stat.S_IWUSR):
                continue
            with target.open("r", encoding="utf-8", newline="") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        if text.startswith("\ufeff"):
            text = text[1:]
        snapshot[path] = text.split("\n")
    return snapshot


def apply_suggestions(
    comments: list[Comment],
    root: str | Path,
    allowed_paths,
    *,
    reviewed_snapshot: dict[str, list[str]] | None = None,
) -> list[dict]:
    """Apply single-line suggestion blocks to working-tree files (#22).

    Only gated findings reach here (review_pr already applied the
    precision gate). Writable targets are restricted to
    `allowed_paths` — the paths in the reviewed diff — so a
    model-supplied path can never write into .git/, untracked files,
    or anywhere the re-review's own diff would not surface the edit.
    Highest-confidence suggestions win (cap
    MAX_FIX_SUGGESTIONS_PER_ITERATION per round; one per path+line);
    multi-line suggestions, paths escaping `root`, non-UTF-8 files,
    and out-of-range lines are skipped. Edits are applied bottom-up
    per file so line numbers stay valid. Returns applied entries.

    A target whose path (any component, or the final file itself) is
    a symlink is skipped (#349): candidates are filtered lexically
    by `allowed_paths`, but resolving follows symlinks, so writing
    through one would overwrite its target — which may lie outside
    `allowed_paths` and outside the re-review diff's surface.

    Writes land via temp+replace on a fresh inode in the target's
    directory, never in-place (#808): an in-place truncate/write
    follows hardlinks, so an allowed path hardlinked to a file
    outside the tree would overwrite that outside inode (hardlinks
    are not symlinks and pass every lexical check). Replace keeps
    the edit inside the allowed path, preserves the target's mode
    (mkstemp creates 0600), and is atomic like every other writer
    in the tree.
    """
    root_path = Path(root).resolve()
    candidates = sorted(
        (
            c
            for c in comments
            if (
                # The applier boundary validates field types (#2051,
                # mirroring build_inline_comments' isinstance guards):
                # a Comment is a plain dataclass and is_well_formed does
                # not check `suggestion` or reject a bool/non-int `line`.
                # A non-str suggestion crashed the candidate filter with
                # TypeError, and a bool line passed 1 <= True and edited
                # line 1.
                isinstance(c.suggestion, str)
                and c.suggestion.strip()
                and "\n" not in c.suggestion
                and "\r" not in c.suggestion
                and isinstance(c.line, int)
                and not isinstance(c.line, bool)
                # #2269/#2315: `is_finite_number` also guards against huge
                # ints (`10**400`) that raise OverflowError in math.isfinite.
                and isinstance(c.path, str)
                and is_finite_number(c.confidence)
                and c.path in allowed_paths
            )
        ),
        key=lambda c: -c.confidence,
    )
    # No cap slice here (#1244): suggestions that can never apply
    # (missing file, line out of range) burned every slot before
    # applicability was checked. The cap counts APPLIED suggestions
    # and is enforced in CONFIDENCE order: applicability is checked
    # per candidate (highest confidence first), the first
    # MAX_FIX_SUGGESTIONS_PER_ITERATION applicable ones are selected,
    # and only then applied grouped by file bottom-up. Enforcing the
    # cap during the per-file application loop would spend the
    # budget in alphabetical-file/descending-line order, dropping
    # high-confidence suggestions in later files.
    seen: set[tuple[str, int]] = set()
    deduped: list[Comment] = []
    for comment in candidates:
        key = (comment.path, comment.line)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(comment)

    # Per-file read cache: target path, lines, real line count, BOM.
    # None means the file cannot be written (symlink, escapes root,
    # missing, non-UTF-8) — every candidate for it is inapplicable.
    file_cache: dict[str, tuple[Path, list[str], int, bool] | None] = {}
    # Identity of each loaded target (resolved path, st_dev, st_ino) for
    # the write-time revalidation (#1619): the static symlink walk in
    # _load is check-time only, so a directory component swapped for a
    # symlink before the replace would write through it outside the
    # tree. Just before os.replace, re-walk and re-stat; abort on change.
    target_identity: dict[str, tuple[Path, int, int]] = {}

    def _lexical_has_symlink(path: str) -> bool:
        probe = root_path / path
        while True:
            if probe.is_symlink():
                return True
            if probe == root_path or root_path not in probe.parents:
                return False
            probe = probe.parent

    def _target_still_safe(path: str) -> bool:
        identity = target_identity.get(path)
        if identity is None or _lexical_has_symlink(path):
            return False
        expected_target, expected_dev, expected_ino = identity
        try:
            resolved = (root_path / path).resolve()
            st = resolved.stat()
        except OSError:
            return False
        return resolved == expected_target and (st.st_dev, st.st_ino) == (
            expected_dev,
            expected_ino,
        )

    def _load(path: str):
        if path in file_cache:
            return file_cache[path]
        loaded = None
        # Lexical path first (#349): resolve() follows symlinks, so a
        # symlinked component (dir or final file) must be refused
        # before resolving — otherwise the write lands on the link
        # target, not on the allowed path.
        lexical = root_path / path
        if not _lexical_has_symlink(path):
            target = lexical.resolve()
            if target.is_relative_to(root_path) and target.is_file():
                ident: tuple[int, int] = (0, 0)
                try:
                    # Refuse oversized targets at selection time (#1964):
                    # st_size bounds the read before opening, so a huge
                    # file named by a suggestion cannot OOM --fix.
                    st = target.stat()
                    ident = (st.st_dev, st.st_ino)
                    if st.st_size > MAX_FIX_FILE_BYTES:
                        text = None
                    else:
                        # newline="" keeps CRLF endings intact so untouched
                        # bytes survive the round-trip (no whole-file diff
                        # rewrite).
                        with target.open("r", encoding="utf-8", newline="") as fh:
                            text = fh.read()
                    if text is not None and not (
                        stat.S_IMODE(target.stat().st_mode) & stat.S_IWUSR
                    ):
                        # A read-only target is inapplicable at selection
                        # time (#1689):
                        # its candidates must not spend the #1244 cap.
                        # The write-time check stays as TOCTOU backstop.
                        text = None
                except (OSError, UnicodeDecodeError):
                    # #2402: the mode stat is inside the guarded block,
                    # so a file removed between read and mode check is
                    # skipped like any other vanished target.
                    text = None
                if text is not None:
                    target_identity[path] = (target, ident[0], ident[1])
                    has_bom = text.startswith("\ufeff")
                    if has_bom:
                        text = text[1:]
                    lines = text.split("\n")
                    # split("\n") on a newline-terminated file yields a
                    # phantom trailing element; the real line count
                    # excludes it. A 0-byte file splits to [""] and has
                    # NO real lines (#605).
                    real_line_count = (
                        0
                        if text == ""
                        else len(lines) - (1 if text.endswith("\n") else 0)
                    )
                    loaded = (target, lines, real_line_count, has_bom)
        file_cache[path] = loaded
        return loaded

    def _adjusted_line(original: str, suggestion: str) -> str:
        """Indent-preserving replacement, keeping a trailing CR (#572)."""
        had_cr = original.endswith("\r")
        core = original[:-1] if had_cr else original
        replacement = suggestion
        if replacement and replacement[0] not in " \t":
            # Preserve the replaced line's indentation when the
            # suggestion omits it (else broken syntax) — including
            # whitespace-only originals, whose whole text is the
            # indent (#695).
            indent = core[: len(core) - len(core.lstrip(" \t"))]
            replacement = indent + replacement
        return replacement + ("\r" if had_cr else "")

    # Select in confidence order (candidates is already sorted by
    # -confidence): a candidate is selected iff its file loads and
    # its line is in range; inapplicable ones never spend the cap.
    selected_by_file: dict[str, list[Comment]] = {}
    selected_count = 0
    for comment in deduped:
        if selected_count >= MAX_FIX_SUGGESTIONS_PER_ITERATION:
            break
        loaded = _load(comment.path)
        if loaded is None:
            continue
        target, lines, real_line_count, _ = loaded
        if not 1 <= comment.line <= real_line_count:
            continue
        # #692: lines are split on LF only, so a CR-only file is one
        # "line" and VT/FF can sit inside a segment. Replacing such a
        # target line with a single-line suggestion would overwrite
        # content beyond the boundary the prompt/gate numbers against
        # (or drop following segments), so refuse interior line breaks.
        target_line = lines[comment.line - 1]
        target_core = target_line[:-1] if target_line.endswith("\r") else target_line
        if any(ch in target_core for ch in ("\r", "\x0b", "\x0c")):
            continue
        if reviewed_snapshot is not None:
            # #1618: the suggestion was authored against the reviewed
            # snapshot. If the file changed during the billed review
            # (editor save, formatter, another process) the target line
            # now holds different text — skip instead of overwriting an
            # unrelated edit. A path absent from the snapshot (changed
            # shape/unreadable) also fails closed.
            snap_lines = reviewed_snapshot.get(comment.path)
            if (
                snap_lines is None
                or comment.line > len(snap_lines)
                or snap_lines[comment.line - 1] != lines[comment.line - 1]
            ):
                continue
        original = lines[comment.line - 1]
        if _adjusted_line(original, comment.suggestion) == original:
            # #572: a suggestion identical to the line it would replace
            # is a no-op. Counting it as applied told --fix it made
            # progress and spent another billed re-review round on a
            # byte-identical diff; skip it like any inapplicable
            # candidate (and don't let it spend the cap).
            continue
        selected_by_file.setdefault(comment.path, []).append(comment)
        selected_count += 1

    applied: list[dict] = []
    for path in sorted(selected_by_file):
        loaded = file_cache[path]
        assert loaded is not None  # selected implies loaded above
        target, lines, _real_line_count, has_bom = loaded
        file_applied = []
        for comment in sorted(selected_by_file[path], key=lambda c: -c.line):
            original = lines[comment.line - 1]
            lines[comment.line - 1] = _adjusted_line(original, comment.suggestion)
            file_applied.append(
                {"path": path, "line": comment.line, "title": comment.title}
            )
        if file_applied:
            data = ("\ufeff" if has_bom else "") + "\n".join(lines)
            # Temp+replace on a fresh inode (#808): an in-place write
            # would follow a hardlink to an outside inode. mkstemp
            # creates 0600, so restore the target's mode before the
            # rename; fsync file, then parent dir (best-effort after
            # the commit), mirroring delivery/server.py (#754).
            # A read-only target is skipped first: rename would
            # otherwise succeed in a writable dir and defeat the
            # read-only bit (the old in-place write failed on it).
            try:
                existing_mode = stat.S_IMODE(target.stat().st_mode)
                if not existing_mode & stat.S_IWUSR:
                    continue
                # Fixed short prefix (#880): the target's basename can
                # be up to 255 bytes, so prefixing it blows the
                # filename cap (ENAMETOOLONG) and the write silently
                # never happened.
                fd, tmp = tempfile.mkstemp(
                    dir=target.parent, prefix=".pascal-fix-", suffix=".tmp"
                )
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(data.encode("utf-8"))
                        fh.flush()
                        os.fsync(fh.fileno())
                    # #1619: the symlink walk in _load is check-time
                    # only; the window includes reading the file plus
                    # temp write/fsync. Revalidate after the temp write
                    # and again right before the replace: if a
                    # component was swapped for a symlink or the target
                    # identity changed, discard the temp and abort this
                    # file rather than write through the link outside
                    # the tree.
                    if not _target_still_safe(path):
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass
                        continue
                    os.chmod(tmp, existing_mode)
                    if not _target_still_safe(path):
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass
                        continue
                    os.replace(tmp, target)
                except BaseException:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    raise
                try:
                    dir_fd = os.open(target.parent, os.O_RDONLY)
                except OSError:
                    pass
                else:
                    try:
                        os.fsync(dir_fd)
                    except OSError:
                        pass  # best-effort: the rename already committed
                    finally:
                        os.close(dir_fd)
            except OSError as exc:
                # Surface everything except a stale ENAMETOOLONG
                # (now impossible with the fixed prefix, but keep the
                # guard): a blanket swallow under-reported what
                # --fix did (#880).
                if exc.errno == errno.ENAMETOOLONG:
                    continue
                raise
            applied.extend(file_applied)
    return applied


# Retained output per stream for the check command (#143). Capture
# is streamed — a chatty child can no longer grow memory without
# bound over the 600s window.
_CHECK_TAIL_CHARS = 2000
_CHECK_TIMEOUT_S = 600
# Shared deadline for joining both output-reader threads after the
# check exits (#314): previously each reader got its own 5s join, so a
# setsid escapee holding the pipes stalled up to 10s per check.
_CHECK_READER_JOIN_S = 5.0

# fetch_diff bound (#567): `git diff` itself never legitimately runs
# tens of seconds; a stalled external diff/filter driver must fail the
# pre-push gate cleanly rather than hang it.
_FETCH_DIFF_TIMEOUT_S = 30


def _drain_tail(stream, keep: int = _CHECK_TAIL_CHARS, publish=None) -> str:
    """Read a pipe to EOF keeping only the bounded tail (#143).

    Same bounded-tail contract as engine.executor._drain_stream
    (there the sink keeps up to 2x in flight; here the accumulator
    is trimmed to `keep` so the tail length is exact): incremental
    capture so a runaway check cannot OOM the CLI before the timeout.
    The local
    CLI cannot reuse run_check itself — that scrubs the environment
    and runs in an ephemeral workspace; the check here must run in
    the user's tree with their env — so the bounded drain is
    duplicated rather than the execution contract changed.

    ``publish`` gets the whole bounded tail after each read, not the new
    chunk: the caller keeps the latest value, so a reader abandoned at the
    join deadline still leaves everything it had captured.
    """
    tail = ""
    # Prefer the underlying binary stream's read1: it returns whatever
    # bytes are already available (a TextIOWrapper read(n)/readline(limit)
    # can block waiting for a newline or n chars), so incremental
    # publication is observable for a live pipe; fall back to line reads
    # for text-only streams such as io.StringIO.
    binary = getattr(stream, "buffer", None)

    def _chunks():
        if binary is None:
            yield from iter(lambda: stream.readline(4096), "")
            return
        # A character may be split across two reads.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            data = binary.read1(4096)
            yield decoder.decode(data, final=not data)
            if not data:
                return

    try:
        for chunk in _chunks():
            tail = (tail + chunk)[-keep:]
            # #314: publish incrementally so a descendant that escapes
            # the process group and keeps the pipe open past our join
            # deadline cannot discard the parent's already-read output.
            if publish is not None:
                publish(tail)
    except (OSError, ValueError):
        pass
    return tail


def _preflight_check_command(command: str) -> str | None:
    """Return an error message when the check command cannot be spawned (#464).

    A typo'd or missing executable used to surface only after a billed
    model round and applied edits, as a generic "Check command failed
    (exit 127)". Validate the command line up front (once a non-empty
    diff is confirmed) so the loop aborts immediately and names the
    missing command.
    """
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        return f"invalid check command: {exc}"
    if not argv:
        return "empty check command"
    if shutil.which(argv[0]) is None:
        return (
            f"check command not found or not executable: {argv[0]!r} "
            "— fix --check-command or omit it"
        )
    return None


def _run_check_command(command: str) -> tuple[int, str]:
    """Run the user's check command (no shell); return (exit, output tail).

    Output is streamed with a bounded tail (#143, same treatment as
    engine.executor.run_check): subprocess.run(capture_output=True)
    buffered the child's entire stdout+stderr before the tail slice,
    so a chatty/runaway check grew memory without bound for the full
    600s timeout. A timeout kills the child's process group so
    grandchildren cannot outlive it; spawn errors return 127.
    """
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        return 2, f"invalid check command: {exc}"
    if not argv:
        return 2, "empty check command"
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
    except (OSError, ValueError) as exc:
        return 127, str(exc)
    assert proc.stdout is not None and proc.stderr is not None
    tails: dict[str, str] = {}

    def _reader(key: str, stream) -> None:
        def publish(value: str) -> None:
            tails[key] = value

        _drain_tail(stream, publish=publish)

    readers = [
        threading.Thread(target=_reader, args=("out", proc.stdout), daemon=True),
        threading.Thread(target=_reader, args=("err", proc.stderr), daemon=True),
    ]
    # POSIX-only primitives (os.killpg/SIGKILL/start_new_session) —
    # same conscious platform commitment as engine.executor (#25);
    # on Windows the kill degrades to proc.kill() and no new
    # session is implied (guard below; the oversized-output test
    # skips there for the same reason). Same for signal handlers:
    # SIGHUP is POSIX-only and signal.signal only wires
    # SIGINT/SIGTERM/BREAK on Windows — resolve constants with
    # getattr so a missing handler degrades to the old orphan
    # behavior instead of crashing the CLI before the check runs (#678).
    #
    # The detached child (own session) sees no terminal signals:
    # SIGINT arrives as KeyboardInterrupt (handled below), but
    # SIGHUP/SIGTERM would kill the CLI and orphan the child where
    # the old subprocess.run child shared our group and died with
    # us. Install handlers that kill the group, restore the default
    # handler, and re-raise so exit semantics stay conventional
    # (128+signo). Restored in the finally below.
    _active_check_proc.proc = proc  # type: ignore[attr-defined]
    previous_handlers: dict[int, object] = {}
    for sig_name in ("SIGHUP", "SIGTERM"):
        signum = getattr(signal, sig_name, None)
        if signum is None:
            continue
        try:
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, _signal_cleanup_handler)
        except (OSError, ValueError):
            previous_handlers.pop(signum, None)
    timed_out = False
    try:
        for reader in readers:
            reader.start()
        try:
            returncode = proc.wait(timeout=_CHECK_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            # Bound the post-kill wait: _kill_group swallows kill
            # failures (e.g. PermissionError against a uid-dropping
            # check) — an unbounded wait would hang the CLI forever
            # instead of returning the timeout code.
            try:
                returncode = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                returncode = 124
    except BaseException:
        # #786: Ctrl-C (the child has its own session, so it never sees
        # the terminal SIGINT), a reader.start() failure, SystemExit or
        # any other non-timeout error used to skip the kill entirely —
        # orphaning the child with the check timeout gone — and left the
        # CLI signal handlers and active-proc marker pointing at it.
        _kill_group(proc)
        # A second Ctrl-C while reaping must not skip the cleanup below. The
        # first exception is raised again after it, so the caller still stops.
        with contextlib.suppress(subprocess.TimeoutExpired, OSError, KeyboardInterrupt):
            proc.wait(timeout=30)
        for reader in readers:
            if reader.ident is not None:
                reader.join(timeout=2)
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(OSError, ValueError):
                stream.close()
        _active_check_proc.proc = None  # type: ignore[attr-defined]
        _restore_signal_handlers(previous_handlers)
        raise
    # Kill the group on BOTH paths: a child that exits leaving a
    # background descendant holding the pipes would block the readers
    # forever (same guard as engine.executor.run_check).
    _kill_group(proc)
    join_deadline = time.monotonic() + _CHECK_READER_JOIN_S
    for reader in readers:
        remaining = join_deadline - time.monotonic()
        if remaining > 0:
            reader.join(timeout=remaining)
    # Close the parent-side pipes once the readers have reached EOF
    # (#2214): the success path otherwise leaves both TextIOWrapper
    # objects to GC, emitting two ResourceWarnings per check. A reader
    # still alive means a setsid escapee holds the pipe; leave that
    # path to the #1469/#314 handling rather than blocking in close().
    if not any(reader.is_alive() for reader in readers):
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(OSError, ValueError):
                stream.close()
    out_tail = tails.get("out", "")
    err_tail = tails.get("err", "")
    # #1620: split the combined budget between streams instead of
    # re-slicing the concatenation — a stderr tail that alone fills
    # _CHECK_TAIL_CHARS evicted the entire stdout segment, silently
    # discarding the failing assertion printed to stdout. A short or
    # empty stream donates its unused budget to the other; a single
    # non-empty stream keeps the old tail-only behavior.
    if out_tail and err_tail:
        err_budget = min(_CHECK_TAIL_CHARS // 2, len(err_tail))
        out_budget = _CHECK_TAIL_CHARS - err_budget
        if len(out_tail) < out_budget:
            out_budget = len(out_tail)
            err_budget = min(_CHECK_TAIL_CHARS - out_budget, len(err_tail))
        output = out_tail[-out_budget:] + err_tail[-err_budget:]
    else:
        output = (out_tail + err_tail)[-_CHECK_TAIL_CHARS:]
    # 124 matches timeout(1): the killed child's -SIGKILL is not a
    # meaningful exit code to hand back to the fix loop.
    # Restore handlers: our handlers delegate to the defaults via
    # re-raise, and leaving them installed after the check would
    # kill a *finished* child's group on a later unrelated signal.
    _active_check_proc.proc = None  # type: ignore[attr-defined]
    _restore_signal_handlers(previous_handlers)
    return (124 if timed_out else returncode), output


def _signal_cleanup_handler(signum, _frame) -> None:
    """Kill the check child's group, then die the default way.

    Installed for SIGHUP/SIGTERM while the check runs (#143 review):
    the child is in its own session and would otherwise be orphaned.
    Restoring SIG_DFL and re-sending the signal to ourselves keeps
    the CLI's exit status conventional (terminated by the signal)
    instead of swallowing it — handlers run on the main thread, so
    the re-sent signal terminates immediately.
    """
    proc = getattr(_active_check_proc, "proc", None)
    if proc is not None:
        _kill_group(proc)
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def _restore_signal_handlers(previous: dict[int, object]) -> None:
    for signum, handler in previous.items():
        try:
            signal.signal(signum, handler)  # type: ignore[arg-type]
        except (OSError, ValueError):
            pass


_active_check_proc: threading.local = threading.local()


def _kill_group(proc: subprocess.Popen) -> None:
    # os.killpg/SIGKILL are POSIX-only. On Windows (os.name == 'nt')
    # neither exists and start_new_session is a no-op — fall back to
    # killing just the child; a leaked grandchild there degrades to
    # the old behavior rather than crashing the CLI. AttributeError
    # is caught too so a missing symbol can never escape this guard.
    if os.name == "nt" or not hasattr(os, "killpg"):
        try:
            proc.kill()
        except (OSError, ValueError):
            pass
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError, AttributeError):
        pass


def _meets_fail_threshold(comments: list[Comment], fail_on: str | None) -> bool:
    if fail_on is None:
        return False
    threshold = SEVERITIES.index(fail_on)
    return any(
        (SEVERITIES.index(c.severity) if c.severity in SEVERITIES else len(SEVERITIES))
        <= threshold
        for c in comments
    )


def _print_findings(text: str) -> None:
    """Print findings without ever raising UnicodeEncodeError (#1486).

    ``main`` reconfigures stdout to utf-8 first; whatever it could not
    reconfigure (custom/captured streams in embedded runs) keeps its
    original codec. Encode the payload up front and, when it does not
    fit, write raw utf-8 bytes to the underlying binary buffer so a
    valid Unicode finding never turns the billed review into a
    traceback at print time.
    """
    stream = sys.stdout
    encoding = getattr(stream, "encoding", None) or "utf-8"
    errors = getattr(stream, "errors", None) or "strict"
    try:
        text.encode(encoding, errors)
    except (UnicodeEncodeError, LookupError):
        payload = (text + "\n").encode("utf-8", "backslashreplace")
        buffer = getattr(stream, "buffer", None)
        if buffer is not None:
            stream.flush()
            buffer.write(payload)
            buffer.flush()
            return
        # No binary escape hatch: print the text escaped against the
        # stream's own codec rather than crashing (the CLI still reports
        # its findings and exit code). Round-tripping through utf-8 and
        # then ascii (as the byte payload above does) cannot work here:
        # decode("ascii") raises UnicodeDecodeError on the non-ASCII
        # utf-8 bytes, and the stream would still refuse them. encode()
        # itself raises LookupError for an unknown codec name, so that
        # too must be escaped: this helper never raises (Pascal review).
        try:
            text = text.encode(encoding, "backslashreplace").decode(encoding, "replace")
        except LookupError:
            text = text.encode("ascii", "backslashreplace").decode("ascii")
    print(text, file=stream)


@quiet_broken_pipe
def main(argv: list[str] | None = None) -> int:
    # #1486: valid Unicode findings must not crash under an ascii stdout
    # locale (cron/CI with LANG=C) after the billed review has already
    # run. Guarded because pytest capsys and embedded runs may replace
    # sys.stdout with a stream that has no reconfigure() (or one that
    # refuses it, e.g. io.UnsupportedOperation) — _print_findings then
    # keeps the output encodable, and the warning makes that path
    # diagnosable instead of silent.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError, io.UnsupportedOperation):
        print(
            "Warning: could not set stdout encoding to utf-8; "
            "using encoding-safe output.",
            file=sys.stderr,
        )
    parser = argparse.ArgumentParser(
        prog="review",
        description="Review a public GitHub PR, or a local git diff before pushing. "
        "Prints the review; never posts it.",
    )
    parser.add_argument(
        "pr_url",
        nargs="?",
        metavar="PR_URL",
        help="public PR to review, e.g. https://github.com/OWNER/REPO/pull/NUMBER "
        "(default: local changes)",
    )
    surface = parser.add_mutually_exclusive_group()
    surface.add_argument(
        "--staged", action="store_true", help="review staged changes only"
    )
    surface.add_argument("--base", metavar="REF", help="review REF...HEAD")
    parser.add_argument(
        "--fail-on",
        choices=SEVERITIES,
        default=None,
        help="exit 1 if any finding is at or above this severity",
    )
    parser.add_argument(
        "--prompt-only",
        action="store_true",
        help="emit compact single-line JSON findings (for agent fix loops)",
    )
    parser.add_argument("--title", default="", help="title handed to the model")
    parser.add_argument(
        "--fix",
        action="store_true",
        help="apply gated suggestions to the working tree and re-review (bounded loop)",
    )
    parser.add_argument(
        "--max-fix-iterations",
        type=int,
        default=None,
        help="requires --fix: apply/re-review rounds, 1..5 (default 2)",
    )
    parser.add_argument(
        "--check-command",
        default=None,
        help="requires --fix: command run after each apply round; failure output feeds the next review",
    )
    args = parser.parse_args(argv)

    # #1431: --base "" fell through fetch_diff's `if base:` and silently
    # reviewed the default HEAD surface (a false-clean pre-push gate when
    # "$BASE" is unset). Reject an empty ref at parse time.
    if args.base is not None and not args.base.strip():
        parser.error("--base requires a non-empty ref")

    if args.base is not None and args.base.startswith("-"):
        # #570: reject a leading-dash --base up front rather than letting
        # git parse it as an option (see fetch_diff).
        parser.error("--base must not start with '-'")
    if args.fix and (args.staged or args.base):
        parser.error(
            "--fix requires the default working-tree diff (cannot combine with --staged/--base)"
        )
    # Check explicit options before filling defaults, including an explicit cap of 2.
    if not args.fix:
        if args.check_command is not None:
            parser.error("--check-command requires --fix")
        if args.max_fix_iterations is not None:
            parser.error("--max-fix-iterations requires --fix")
    # #420: blank-but-present flags must error instead of silently falling
    # back to defaults (quoted-empty CI variables like --base "$BASE").
    if args.base is not None and not args.base.strip():
        parser.error("--base must not be empty")
    # #1432: an explicit empty --check-command is not "no check": it was
    # silently falsy in _run_fix_loop, skipping the verification gate while
    # exiting 0. Reject it at parse time like other invalid option values.
    if args.check_command is not None and not args.check_command.strip():
        parser.error(
            "--check-command must not be empty: it requires a non-empty command"
        )
    if args.max_fix_iterations is None:
        args.max_fix_iterations = 2
    if args.fix and not 1 <= args.max_fix_iterations <= HARD_MAX_FIX_ITERATIONS:
        parser.error(f"--max-fix-iterations must be 1..{HARD_MAX_FIX_ITERATIONS}")

    if args.pr_url is not None:
        if args.staged or args.base or args.fix or args.title:
            parser.error(
                "--staged, --base, --fix and --title cannot be used with a PR URL"
            )
        try:
            target = parse_pr_url(args.pr_url)
        except ValueError as exc:
            parser.error(str(exc))
        return _review_public_pr(args, *target)

    if args.fix:
        return _run_fix_loop(args)

    try:
        diff = fetch_diff(staged=args.staged, base=args.base)
    except (RuntimeError, OSError) as exc:
        print(f"Error running git diff: {exc}", file=sys.stderr)
        return 1

    pr = build_pr_from_diff(diff, title=args.title)
    if not any(f["patch"] for f in pr["files"]):
        # An empty diff with only untracked new code used to look like a
        # clean pass (#559); point at the files `git diff` cannot see.
        _print_untracked_notice()
        print("[]" if args.prompt_only else "No changes to review.")
        return 0
    try:
        settings = _cli_settings()
    except Exception as exc:  # noqa: BLE001 — CLI surface: report, exit nonzero
        print(f"Error reviewing diff: {exc}", file=sys.stderr)
        return 1
    try:
        settings = apply_repo_context(pr, settings, base_ref=args.base or "HEAD")
    except Exception as exc:  # noqa: BLE001 — CLI surface: report, exit nonzero
        print(f"Error loading repo config: {exc}", file=sys.stderr)
        return 1
    if not any(f["patch"] for f in pr["files"]):
        # The repo config skips every changed file.
        print("[]" if args.prompt_only else "No changes to review.")
        return 0

    _print_route_notice(settings)
    try:
        comments = review_pr(pr, settings)
    except Exception as exc:  # noqa: BLE001 — CLI surface: report, exit nonzero
        print(f"Error reviewing diff: {exc}", file=sys.stderr)
        return 1
    _warn_if_verify_skipped(pr)

    try:
        output = format_findings(comments, prompt_only=args.prompt_only)
    except Exception as exc:  # noqa: BLE001 — same clean-error boundary (#1738)
        print(f"Error reviewing diff: {exc}", file=sys.stderr)
        return 1
    _print_findings(output)
    return 1 if _meets_fail_threshold(comments, args.fail_on) else 0


# C0/C1 controls except tab and newline, plus the bidi overrides.
_TERMINAL_CONTROLS = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]"
)


def _terminal_safe(text: str) -> str:
    """Drop characters a stranger's PR could use to drive the terminal."""
    return _TERMINAL_CONTROLS.sub("", text)


def _print_route_notice(settings) -> None:
    """Name every provider that may receive the diff, before it is sent."""
    routes = getattr(settings, "routes", ())
    if routes:
        chain = ", then ".join(f"{r.provider} ({r.model})" for r in routes)
        print(f"Sending this diff to: {chain}", file=sys.stderr)


def _format_pr_review(pr: dict, comments: list[Comment]) -> str:
    lines = []
    summary = pr.get("summary") or pr.get("intent")
    if summary:
        lines.append(f"Summary: {summary}")
    if pr.get("merge_risk"):
        lines.append(f"Merge risk: {pr['merge_risk']}")
    if lines:
        lines.append("")
    if not comments:
        lines.append("No findings.")
    for c in comments:
        lines.append(
            f"{c.path}:{_bounded_number(c.line)} [{c.severity}/{c.category}] "
            f"{c.title} (confidence {c.confidence:.2f})"
        )
        if c.body:
            lines.append(f"    {c.body}")
    return _terminal_safe("\n".join(lines))


def _review_public_pr(args, owner: str, repo: str, number: int) -> int:
    """Review one public PR on the configured route chain and print it.

    The PR's own repo rules are not loaded, and the current directory is
    never read: it may be an unrelated repository.
    """
    try:
        fetched = fetch_public_pr(owner, repo, number)
    except RuntimeError as exc:
        print(f"Error fetching {owner}/{repo}#{number}: {exc}", file=sys.stderr)
        return 1
    pr = build_pr_from_diff(
        fetched["diff"], title=fetched["title"], body=fetched["body"]
    )
    title = _terminal_safe(" ".join(fetched["title"].split()))
    print(
        f'Reviewing {owner}/{repo}#{number}: "{title}" ({len(pr["files"])} file(s))',
        file=sys.stderr,
    )
    if not any(f["patch"] for f in pr["files"]):
        print("[]" if args.prompt_only else "No changes to review.")
        return 0
    try:
        settings = _cli_settings()
        _print_route_notice(settings)
        print("This can take a few minutes.", file=sys.stderr)
        comments = review_pr(pr, settings)
        _warn_if_verify_skipped(pr)
        output = (
            format_findings(comments, prompt_only=True)
            if args.prompt_only
            else _format_pr_review(pr, comments)
        )
    except Exception as exc:  # noqa: BLE001 — CLI surface: report, exit nonzero
        print(f"Error reviewing PR: {_terminal_safe(str(exc))}", file=sys.stderr)
        print(
            "No configured model route produced a review. Try again, set "
            "OPENROUTER_API_KEY, or use a local model with LOCAL_API_KEY and "
            "REVIEW_LOCAL_BASE_URL.",
            file=sys.stderr,
        )
        return 1
    _print_findings(output)
    return 1 if _meets_fail_threshold(comments, args.fail_on) else 0


def _warn_if_verify_skipped(pr: dict) -> None:
    """#1775: say so on stderr when verification was skipped (no budget),
    so unverified findings are never printed as if they were verified."""
    if pr.get("verify_skipped"):
        print(
            "Note: verification was requested but skipped (no budget supplied); "
            "findings are unverified.",
            file=sys.stderr,
        )


def _run_fix_loop(args) -> int:
    """Bounded apply→(check)→re-review loop over the working tree (#22).

    Each round reviews `git diff HEAD`, applies up to
    MAX_FIX_SUGGESTIONS_PER_ITERATION gated suggestion blocks, and
    optionally runs the check command (its failure tail becomes the
    next round's PR-body context). At most `max_fix_iterations`
    apply rounds run, followed by one final review whose findings
    drive output/exit code.
    """
    applied_total = 0
    check_context = ""
    last_check_returncode: int | None = None
    last_check_output = ""
    comments: list[Comment] = []
    # #693: git diff filenames are repo-root-relative; resolve the
    # toplevel once so snapshot and apply never root at a subdirectory
    # (where a colliding relative path would overwrite the wrong file).
    repo_root = _repo_root() or Path.cwd()
    # Settings resolve lazily on the first non-empty diff: an empty
    # tree must not require model keys to report "no changes".
    settings = None
    check_preflighted = False
    for iteration in range(args.max_fix_iterations + 1):
        try:
            diff = fetch_diff()
        except (RuntimeError, OSError) as exc:
            print(f"Error running git diff: {exc}", file=sys.stderr)
            return 1
        pr = build_pr_from_diff(diff, title=args.title, body=check_context)
        if any(f.get("patch") for f in pr["files"]):
            try:
                if settings is None:
                    settings = _cli_settings()
            except Exception as exc:  # noqa: BLE001 — CLI boundary
                print(f"Error reviewing diff: {exc}", file=sys.stderr)
                return 1
            try:
                settings = apply_repo_context(pr, settings)
            except Exception as exc:  # noqa: BLE001 — CLI boundary
                print(f"Error loading repo config: {exc}", file=sys.stderr)
                return 1
        if not any(f.get("patch") for f in pr["files"]):
            # Empty diff: keep the last review's findings (#80) — an
            # empty final model round must not clobber them into a
            # false-clean exit 0. BUT when at least one fix was
            # applied (applied_total > 0), the retained findings are
            # stale by construction: the fixes landed and there is
            # nothing left to review (#997; e.g. a suggestion that
            # reverts the tree to HEAD).
            if applied_total > 0:
                comments = []
            elif iteration == 0:
                _print_untracked_notice()
            break
        if args.check_command and not check_preflighted:
            check_preflighted = True
            problem = _preflight_check_command(args.check_command)
            if problem is not None:
                print(problem, file=sys.stderr)
                return 1
        allowed_paths = {f["filename"] for f in pr["files"] if f.get("patch")}
        # Snapshot BEFORE the (billed, multi-second) review call (#1618):
        # the working tree the model reviews is what suggestions are
        # authored against; a concurrent edit during the call makes the
        # target line text differ, so apply_suggestions skips it.
        try:
            reviewed_snapshot = _snapshot_working_tree(allowed_paths, root=repo_root)
        except Exception:  # noqa: BLE001 — fail closed to no snapshot
            reviewed_snapshot = {}
        if iteration == 0:
            _print_route_notice(settings)
        try:
            comments = review_pr(pr, settings)
            _warn_if_verify_skipped(pr)
        except Exception as exc:  # noqa: BLE001 — CLI surface: report, exit nonzero
            print(f"Error reviewing diff: {exc}", file=sys.stderr)
            return 1
        if iteration >= args.max_fix_iterations:
            break
        try:
            applied = apply_suggestions(
                comments,
                repo_root,
                allowed_paths=allowed_paths,
                reviewed_snapshot=reviewed_snapshot,
            )
        except OSError as exc:
            # #1396: an apply-time OSError (e.g. PermissionError on the
            # second file after the first was already rewritten) used to
            # escape as a raw traceback with no summary. Report cleanly
            # like the sibling fetch/review steps and exit nonzero;
            # apply_suggestions' own pinned raise is unchanged.
            print(f"Error applying suggestions: {exc}", file=sys.stderr)
            return 1
        if not applied:
            break
        applied_total += len(applied)
        print(f"Applied {len(applied)} suggestion(s).", file=sys.stderr)
        if args.check_command is not None:
            returncode, output = _run_check_command(args.check_command)
            last_check_returncode = returncode
            last_check_output = output
            check_context = (
                ""
                if returncode == 0
                else f"Previous fix attempt failed its check (exit {returncode}):\n{output}"
            )
    print(
        f"--fix: applied {applied_total} suggestion(s) "
        f"within {args.max_fix_iterations} iteration(s).",
        file=sys.stderr,
    )
    try:
        output = format_findings(comments, prompt_only=args.prompt_only)
    except Exception as exc:  # noqa: BLE001 — same clean-error boundary (#1738)
        print(f"Error reviewing diff: {exc}", file=sys.stderr)
        return 1
    _print_findings(output)
    if last_check_returncode not in (None, 0):
        print(
            f"Check command failed (exit {last_check_returncode}):\n{last_check_output}",
            file=sys.stderr,
        )
        return 1
    return 1 if _meets_fail_threshold(comments, args.fail_on) else 0


if __name__ == "__main__":
    sys.exit(main())
