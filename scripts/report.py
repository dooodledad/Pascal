"""Delivery metrics report over the SQLite ledger (issue #24).

Read-only aggregation (`DeliveryStore.review_metrics`): per-repo
review counts, findings by severity, settled cost, and a daily
series. The smallest first slice of the metrics dashboard — JSON
for tooling, CSV for spreadsheets:

    python -m scripts.report                       # JSON, all time
    python -m scripts.report --format csv          # per-repo CSV rows
    python -m scripts.report --since-days 30       # last 30 days (UTC)
    python -m scripts.report --db path/to.sqlite3  # explicit ledger

The store is opened read-only: reporting never creates or migrates
a database, and a missing ledger is a clean error (exit 1).
"""

from __future__ import annotations

from scripts._cli import quiet_broken_pipe

import argparse
import csv
import json
import os
import sqlite3
import sys
import time
import unicodedata

from delivery.store import DeliveryStore


_CSV_FORMULA_TRIGGERS = "=+-@|%"


def _neutralize_csv_field(value):
    """Prefix spreadsheet formula triggers with ' (#989, #1300).

    Invisible/whitespace/control prefixes (BOM, zero-width joiners,
    VT/FF/LF/NUL) are skipped before the trigger check because
    spreadsheets strip them before evaluating a cell, and ``|``/``%``
    are formula triggers per OWASP CSV-injection guidance.
    """
    if isinstance(value, str) and value:
        for ch in value:
            if ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf"):
                continue
            if ch in _CSV_FORMULA_TRIGGERS:
                return "'" + value
            break
    return value


def _csv_rows(metrics: dict) -> list[dict]:
    return [
        {
            "repo": _neutralize_csv_field(repo["repo"]),
            "jobs": repo["jobs"],
            "completed": repo["completed"],
            "posted_reviews": repo["posted_reviews"],
            "findings_total": repo["findings_total"],
            "blocker": repo["findings_by_severity"]["blocker"],
            "major": repo["findings_by_severity"]["major"],
            "minor": repo["findings_by_severity"]["minor"],
            "nit": repo["findings_by_severity"]["nit"],
            "unknown": repo["findings_by_severity"]["unknown"],
            "cost_usd": repo["cost_usd"],
        }
        for repo in metrics["repos"]
    ]


@quiet_broken_pipe
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="report",
        description="Delivery metrics from the review ledger (read-only).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "csv"),
        default="json",
        help="output format (default: json)",
    )
    parser.add_argument(
        "--since-days",
        type=int,
        default=None,
        help="only include jobs created within the last N days (UTC)",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="ledger path (default: $REVIEW_DELIVERY_DB or data/delivery.sqlite3)",
    )
    args = parser.parse_args(argv)
    if args.db is not None and not args.db.strip():
        parser.error("--db must not be empty")
    if args.since_days is not None and args.since_days < 0:
        parser.error("--since-days must be >= 0")
    # Bound the window before the float arithmetic below: a 400-digit
    # value parses as an int fine but raises raw OverflowError when
    # multiplied/subtracted as a float (#1938).
    if args.since_days is not None and args.since_days > 1_000_000:
        parser.error("--since-days must be <= 1000000")

    # The worker and the server read .env (delivery/worker.py, delivery/server.py);
    # without this, a REVIEW_DELIVERY_DB set there is ignored and these tools
    # report on the default ledger, or fail to open it (#1232).
    from engine.config import load_dotenv

    load_dotenv()
    db_path = args.db or os.environ.get("REVIEW_DELIVERY_DB", "data/delivery.sqlite3")
    try:
        store = DeliveryStore(db_path, read_only=True)
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"Error opening delivery ledger {db_path}: {exc}", file=sys.stderr)
        return 1

    since = None
    if args.since_days is not None:
        since = time.time() - args.since_days * 86400
    try:
        metrics = store.review_metrics(since=since)
    except sqlite3.Error as exc:
        print(f"Error reading delivery ledger {db_path}: {exc}", file=sys.stderr)
        return 1

    if args.format == "csv":
        # #1578: an ASCII stdout (PYTHONIOENCODING=ascii / LC_ALL=C)
        # crashed with UnicodeEncodeError mid-CSV on a non-ASCII repo
        # name. Escape unencodable characters like the JSON arm does —
        # and restore the process-wide handler afterwards (#2418): the
        # swap must not leak into later stdout writes of this process.
        prev_errors = getattr(sys.stdout, "errors", None)
        try:
            sys.stdout.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            prev_errors = None
        writer = csv.DictWriter(
            sys.stdout,
            fieldnames=[
                "repo",
                "jobs",
                "completed",
                "posted_reviews",
                "findings_total",
                "blocker",
                "major",
                "minor",
                "nit",
                "unknown",
                "cost_usd",
            ],
        )
        try:
            writer.writeheader()
            writer.writerows(_csv_rows(metrics))
        finally:
            if prev_errors is not None:
                try:
                    sys.stdout.reconfigure(errors=prev_errors)
                except (AttributeError, ValueError):
                    pass
    else:
        metrics["generated_at"] = time.time()
        if since is not None:
            metrics["since"] = since
        print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
