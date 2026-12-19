"""Resend webhook deliveries that failed; GitHub never does this itself.

Run from cron, more often than every 3 days (GitHub's redelivery window):

    python -m scripts.redeliver

A delivery that arrives while the server is down (restart/deploy) or
errors (503 queue_unavailable) is LOST otherwise — GitHub does not
automatically redeliver failed deliveries. A redelivery keeps the same
delivery id (guid), and a failed delivery left no row behind, so the
stored dedupe lets it queue normally.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import urllib.request
from urllib.parse import quote

from delivery.github import (
    GITHUB_API,
    GITHUB_API_VERSION,
    GitHubApp,
    _read_bounded,
)
from engine.config import load_dotenv

logger = logging.getLogger(__name__)
_MAX_LISTING_BYTES = 4 * 1024 * 1024


class ListingError(Exception):
    """The delivery listing could not be fetched or parsed."""


def redeliver_failed(app: GitHubApp, *, strict_listing: bool = False) -> int:
    def call(path: str, method: str = "GET"):
        request = urllib.request.Request(
            f"{GITHUB_API}{path}",
            method=method,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {app._make_jwt()}",
                "X-GitHub-Api-Version": GITHUB_API_VERSION,
            },
        )
        with app._opener.open(request, timeout=30) as response:
            body = _read_bounded(response, cap=_MAX_LISTING_BYTES)
        return json.loads(body) if body else None

    # shortcut: newest 100 deliveries only; follow the Link cursor if cron runs rarely.
    try:
        deliveries = call("/app/hook/deliveries?per_page=100")
    except Exception as exc:  # noqa: BLE001 — cron must never crash on one request
        if strict_listing:
            raise ListingError(
                f"could not list deliveries ({type(exc).__name__})"
            ) from exc
        logger.warning("redeliver: listing failed (%s)", type(exc).__name__)
        return 0
    if not isinstance(deliveries, list):
        if strict_listing:
            raise ListingError("malformed delivery listing")
        logger.warning("redeliver: malformed delivery listing")
        return 0
    # #1433: validate row types before building sets/URLs. A non-str
    # (unhashable) guid crashed pre-transport in the set comprehension,
    # and a non-int/string id was interpolated raw into the endpoint
    # path (traversal/bool/float). Malformed rows are skipped.
    rows = [
        d
        for d in deliveries
        if isinstance(d, dict)
        and isinstance(d.get("guid"), str)
        and d.get("guid")
        and isinstance(d.get("id"), int)
        and not isinstance(d.get("id"), bool)
        and d.get("id") > 0
    ]
    # A redelivery keeps the guid: skip any guid that has succeeded once.
    done = {d["guid"] for d in rows if d.get("status") == "OK"}
    failed = {d["guid"]: d["id"] for d in reversed(rows) if d["guid"] not in done}
    sent = 0
    for delivery_id in failed.values():
        try:
            call(
                f"/app/hook/deliveries/{quote(str(delivery_id), safe='')}/attempts",
                method="POST",
            )
        except Exception as exc:  # noqa: BLE001 — continue with the remaining ones
            logger.warning(
                "redeliver: delivery %s failed (%s)", delivery_id, type(exc).__name__
            )
            continue
        sent += 1
    return sent


def main(argv=None) -> int:
    # Unknown args (incl. typos like --dry-run) exit 2 and --help prints
    # usage (exit 0) BEFORE any live redelivery POST (#1554).
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args([] if argv is None else argv)
    load_dotenv()
    app_id = os.environ.get("GITHUB_APP_ID", "")
    private_key_path = os.environ.get("GITHUB_APP_PRIVATE_KEY_PATH", "")
    if not app_id or not private_key_path:
        print(
            "GITHUB_APP_ID and GITHUB_APP_PRIVATE_KEY_PATH are required",
            file=sys.stderr,
        )
        return 1
    try:
        app = GitHubApp(app_id=app_id, private_key_path=private_key_path)
    except (ValueError, OSError) as exc:
        print(f"cannot start redeliver: {exc}", file=sys.stderr)
        return 1
    try:
        sent = redeliver_failed(app, strict_listing=True)
    except ListingError as exc:
        print(f"redeliver failed: {exc}", file=sys.stderr)
        return 1
    print(f"asked GitHub to resend {sent} failed deliveries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
