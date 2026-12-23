from __future__ import annotations

from scripts._cli import quiet_broken_pipe

import json
import math
import sys
from pathlib import Path

from engine.reviewer import review_pr
from engine.schema import Comment
from scripts.review import _cli_settings


def _load_pr(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"PR file not found: {path}")

    def _parse(raw: str) -> dict:
        try:
            pr = json.loads(raw)
        except RecursionError as exc:
            raise ValueError(
                f"PR file {path} exceeds maximum JSON nesting depth"
            ) from exc
        # Valid JSON that is not an object (a JSONL array export, a bare
        # number) reaches review_pr's pr.get() and tracebacks there; fail
        # here instead so the CLI reports it like any other bad file (#730).
        if not isinstance(pr, dict):
            raise ValueError("PR file must be a JSON object")
        return pr

    # #255: a large JSONL dataset must not be materialized just to read its
    # first record. A first line that parses on its own is the whole answer:
    # if it is not an object, neither reading below could be a PR either.
    first = ""
    # #317: an explicit encoding avoids the parent locale (C locale rejected
    # valid UTF-8) and strips a leading BOM that would fail json.loads.
    with path.open(encoding="utf-8-sig") as handle:
        for raw in handle:
            first = raw.strip()
            if first:
                break
    if first:
        try:
            return _parse(first)
        except json.JSONDecodeError:
            pass
    text = path.read_text(encoding="utf-8-sig")
    # #467: pretty-printed JSON is a valid PR file; try the whole document
    # before falling back to the first non-empty line of a JSONL export.
    try:
        return _parse(text)
    except json.JSONDecodeError:
        pass
    # JSONL records use LF (CRLF is translated by read_text), not Unicode separators.
    for raw in text.split("\n"):
        line = raw.strip()
        if line:
            return _parse(line)
    raise ValueError(f"PR file {path} contains no JSON data")


def _bounded_number(value):
    # #1739: a huge-int line/confidence (10**5000) crashes json.dumps
    # with the raw 4300-digit ValueError after the billed review.
    # Degrade past-sane magnitudes instead (mirrors the worker's
    # _bounded_int / _finite_or_none); ordinary values pass verbatim.
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and abs(value) >= 10**18:
        return None
    if isinstance(value, float):
        # Non-finite floats pass through: allow_nan=False still
        # raises loudly for them (#1725); only finite-huge degrades.
        if math.isfinite(value) and abs(value) >= 10**18:
            return None
    return value


def _serialize_comments(comments: list[Comment]) -> str:
    # allow_nan=False (#1725, twin of #1712): a directly-constructed
    # Comment can carry non-finite confidence (to_comment guards the
    # model path, dataclasses.replace/rehydration bypass it) -- bare
    # NaN/Infinity literals are invalid strict JSON. Raising loudly
    # mirrors scripts/review.py prompt_only; finite output is unchanged.
    rows = []
    for c in comments:
        row = dict(c.__dict__)
        row["line"] = _bounded_number(row.get("line"))
        row["confidence"] = _bounded_number(row.get("confidence"))
        rows.append(row)
    # #1367: ensure_ascii=False emitted raw lone surrogates (legitimate
    # JSON \ud800 escapes from model output), and print() then crashed
    # with UnicodeEncodeError. Escaped ASCII is always encodable.
    return json.dumps(rows, indent=2, allow_nan=False)


@quiet_broken_pipe
def main(argv: list[str] | None = None) -> int:
    # #1487: valid Unicode findings must not crash under an ascii stdout
    # locale after the billed review; guarded for streams without
    # reconfigure() (pytest capsys, embedded runners).
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    # Explicit [] means "no args" (usage error), not "read sys.argv" (#62).
    argv = sys.argv[1:] if argv is None else argv
    # Exactly one argument (#1723): anything after the PR path -- a
    # --help, a typo'd flag, a stray second path -- must be a usage
    # error, never a billed review run as if it were not there.
    if len(argv) == 1 and argv[0] in ("--help", "-h"):
        # #254: --help/-h was treated as a file path and exited 1; print
        # usage and exit 0 like the sibling argparse scripts.
        print("Usage: python -m scripts.simple_review <pr_jsonl>")
        return 0
    if len(argv) != 1:
        print("Usage: python -m scripts.simple_review <pr_jsonl>", file=sys.stderr)
        return 2
    pr_path = Path(argv[0])
    try:
        pr = _load_pr(pr_path)
    except Exception as exc:
        print(f"Error loading PR: {exc}", file=sys.stderr)
        return 1
    try:
        settings = _cli_settings()
    except Exception as exc:  # noqa: BLE001 — same clean-error pattern as _load_pr
        print(f"Error loading settings: {exc}", file=sys.stderr)
        return 1
    try:
        comments = review_pr(pr, settings)
    except Exception as exc:  # noqa: BLE001 — same clean-error pattern as _load_pr (#1046)
        print(f"Error reviewing PR: {exc}", file=sys.stderr)
        return 1
    if pr.get("verify_skipped"):
        # #1775: distinguish skipped verification from verified-clean.
        print(
            "Note: verification was requested but skipped (no budget supplied); "
            "findings are unverified.",
            file=sys.stderr,
        )
    # Serialize inside the clean-error boundary (#1725): with
    # allow_nan=False a non-finite confidence now raises here -- after
    # the billed review -- so report it like every other failure
    # instead of tracebacks after the model call already ran.
    try:
        output = _serialize_comments(comments)
    except Exception as exc:  # noqa: BLE001 -- same clean-error pattern as review_pr
        print(f"Error reviewing PR: {exc}", file=sys.stderr)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
