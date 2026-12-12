from __future__ import annotations

import json
import sys
from pathlib import Path

from engine.reviewer import review_pr
from engine.config import Settings
from engine.schema import Comment

def _load_pr(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"PR file not found: {path}")
    # JSONL records use LF (CRLF is translated by read_text), not Unicode separators.
    for raw in path.read_text().split("\n"):
        line = raw.strip()
        if line:
            pr = json.loads(line)
            # Valid JSON that is not an object (a JSONL array export, a bare
            # number) reaches review_pr's pr.get() and tracebacks there; fail
            # here instead so the CLI reports it like any other bad file (#730).
            if not isinstance(pr, dict):
                raise ValueError("PR file must be a JSON object")
            return pr
    raise ValueError(f"PR file {path} contains no JSON data")

def _serialize_comments(comments: list[Comment]) -> str:
    return json.dumps([c.__dict__ for c in comments], ensure_ascii=False, indent=2)

def main(argv: list[str] | None = None) -> int:
    # Explicit [] means "no args" (usage error), not "read sys.argv" (#62).
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("Usage: python -m scripts.simple_review <pr_jsonl>", file=sys.stderr)
        return 2
    pr_path = Path(argv[0])
    try:
        pr = _load_pr(pr_path)
    except Exception as exc:
        print(f"Error loading PR: {exc}", file=sys.stderr)
        return 1
    try:
        settings = Settings.from_env()
    except Exception as exc:  # noqa: BLE001 — same clean-error pattern as _load_pr
        print(f"Error loading settings: {exc}", file=sys.stderr)
        return 1
    comments = review_pr(pr, settings)
    print(_serialize_comments(comments))
    return 0

if __name__ == "__main__":
    sys.exit(main())