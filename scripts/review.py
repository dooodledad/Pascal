"""Local CLI: review a git diff before pushing (issue #16).

Builds the same PR dict the worker feeds to ``review_pr`` from
``git diff`` — working tree vs HEAD by default, ``--staged`` for the
index, or ``--base <ref>`` for ``<ref>...HEAD`` (merge-base diff, the
same surface a PR would show). No new dependencies: git is invoked via
subprocess.

Flags:
  --staged              review only staged changes
  --base <ref>          review <ref>...HEAD (commits on this branch)
  --fail-on <severity>  exit 1 when any finding is at/above the severity
                        (blocker|major|minor|nit) — CI-gateable
  --prompt-only         compact single-line JSON findings for agent loops
  --title <text>        PR title handed to the model (default: empty)

Runs entirely against the same env-configured model route as the
worker (local model included — see README "Local Model Setup").
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

from engine.config import Settings
from engine.reviewer import review_pr
from engine.schema import SEVERITIES, Comment

# Same order simple_review.py serializes Comment fields, minus reasoning
# noise for the compact agent-loop output.
_PROMPT_ONLY_FIELDS = (
    "path", "line", "severity", "category", "title", "body", "confidence", "suggestion",
)


def _unquote_git_path(raw: str) -> str:
    """Unescape a git C-style quoted path (`"b/\\303\\251.txt"` → `b/é.txt`).

    Git quotes non-ASCII paths as octal byte escapes under the default
    core.quotepath; json.loads rejects those, so decode octal escapes
    to bytes and UTF-8-decode the result instead.
    """
    if len(raw) < 2 or raw[0] != '"' or raw[-1] != '"':
        return raw
    body = raw[1:-1]
    out = bytearray()
    i = 0
    simple = {"a": 7, "b": 8, "n": 10, "t": 9, "v": 11, "f": 12, "r": 13}
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in "01234567":
                j = i + 1
                while j < len(body) and j < i + 4 and body[j] in "01234567":
                    j += 1
                out.append(int(body[i + 1:j], 8))
                i = j
            elif nxt in simple:
                out.append(simple[nxt])
                i += 2
            else:  # \" and \\ (and any other escaped char, taken literally)
                out.extend(nxt.encode("utf-8"))
                i += 2
        else:
            out.extend(ch.encode("utf-8"))
            i += 1
    return out.decode("utf-8", errors="replace")


def _diff_target_path(line: str, fallback: str) -> str:
    """Path from a `+++ b/<path>` / `--- a/<path>` header line."""
    raw = line[4:].strip()
    if raw == "/dev/null":
        return fallback
    raw = _unquote_git_path(raw)
    for prefix in ("a/", "b/"):
        if raw.startswith(prefix):
            return raw[len(prefix):]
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
    # Split on \n only: str.splitlines() also breaks on \x0b/\x0c/U+0085
    # etc., which git emits verbatim inside changed lines — splitting
    # there would insert spurious newlines mid-hunk.
    lines = diff.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # artifact of a trailing newline, not a body line
    for line in lines:
        if line.startswith("diff --git "):
            # Fallback name for files without ---/+++ headers (binary,
            # mode-only): the b-side of `diff --git a/<path> b/<path>`.
            rest = line[len("diff --git "):]
            if rest.startswith('"'):
                tokens = re.findall(r'"(?:\\.|[^"\\])*"', rest)
                fallback = _unquote_git_path(tokens[1]) if len(tokens) >= 2 else ""
                fallback = fallback[2:] if fallback.startswith("b/") else fallback
            else:
                fallback = rest.split(" b/", 1)[1] if " b/" in rest else ""
                fallback = fallback.strip().strip('"')
            current = {"filename": fallback, "patch": ""}
            files.append(current)
            old_path = ""
            continue
        if current is None:
            continue
        if not current["patch"]:
            # Still in this file's header region: only ---/+++ (and the
            # first @@, which starts the patch) are meaningful. Once a
            # hunk has started, EVERY line is body until the next
            # `diff --git` — a removed line `-- foo` arrives as
            # `--- foo` and must not be reparsed as a file header.
            if line.startswith("--- "):
                old_path = _diff_target_path(line, "")
            elif line.startswith("+++ "):
                current["filename"] = _diff_target_path(line, old_path)
            elif line.startswith("@@"):
                current["patch"] += line + "\n"
            continue
        current["patch"] += line + "\n"
    return [f for f in files if f["filename"]]


def build_pr_from_diff(diff: str, *, title: str = "", body: str = "") -> dict:
    """PR dict in the shape review_pr/worker use, from raw diff text."""
    return {"title": title, "body": body, "files": parse_unified_diff(diff)}


def fetch_diff(
    *, staged: bool = False, base: str | None = None, cwd: str | None = None,
    runner=subprocess.run,
) -> str:
    """Run git diff for the requested surface; raise RuntimeError on failure."""
    if base:
        args = ["git", "diff", f"{base}...HEAD"]
    elif staged:
        args = ["git", "diff", "--staged"]
    else:
        args = ["git", "diff", "HEAD"]
    # errors="replace": a changed line in a legacy-encoded file must not
    # crash the CLI with UnicodeDecodeError — review what we can decode.
    result = runner(
        args, capture_output=True, text=True, errors="replace", cwd=cwd, check=False
    )
    if result.returncode != 0:
        detail = (result.stderr or "").strip() or f"git diff exited {result.returncode}"
        raise RuntimeError(detail)
    return result.stdout


def _finding_dict(comment: Comment) -> dict:
    data = {name: getattr(comment, name) for name in _PROMPT_ONLY_FIELDS}
    if not data["suggestion"]:
        del data["suggestion"]
    return data


def format_findings(comments: list[Comment], *, prompt_only: bool) -> str:
    if prompt_only:
        return json.dumps(
            [_finding_dict(c) for c in comments],
            ensure_ascii=False, separators=(",", ":"),
        )
    if not comments:
        return "No findings."
    lines = []
    for c in comments:
        lines.append(f"{c.path}:{c.line} [{c.severity}/{c.category}] {c.title}")
        if c.body:
            lines.append(f"    {c.body}")
    return "\n".join(lines)


def _meets_fail_threshold(comments: list[Comment], fail_on: str | None) -> bool:
    if fail_on is None:
        return False
    threshold = SEVERITIES.index(fail_on)
    return any(
        (SEVERITIES.index(c.severity) if c.severity in SEVERITIES else len(SEVERITIES))
        <= threshold
        for c in comments
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="review",
        description="Review a git diff locally with Pascal before pushing.",
    )
    surface = parser.add_mutually_exclusive_group()
    surface.add_argument("--staged", action="store_true", help="review staged changes only")
    surface.add_argument("--base", metavar="REF", help="review REF...HEAD")
    parser.add_argument(
        "--fail-on", choices=SEVERITIES, default=None,
        help="exit 1 if any finding is at or above this severity",
    )
    parser.add_argument(
        "--prompt-only", action="store_true",
        help="emit compact single-line JSON findings (for agent fix loops)",
    )
    parser.add_argument("--title", default="", help="title handed to the model")
    args = parser.parse_args(argv)

    try:
        diff = fetch_diff(staged=args.staged, base=args.base)
    except (RuntimeError, OSError) as exc:
        print(f"Error running git diff: {exc}", file=sys.stderr)
        return 1

    pr = build_pr_from_diff(diff, title=args.title)
    if not any(f["patch"] for f in pr["files"]):
        print("[]" if args.prompt_only else "No changes to review.")
        return 0

    try:
        settings = Settings.from_env()
        comments = review_pr(pr, settings)
    except Exception as exc:  # noqa: BLE001 — CLI surface: report, exit nonzero
        print(f"Error reviewing diff: {exc}", file=sys.stderr)
        return 1

    print(format_findings(comments, prompt_only=args.prompt_only))
    return 1 if _meets_fail_threshold(comments, args.fail_on) else 0


if __name__ == "__main__":
    sys.exit(main())
