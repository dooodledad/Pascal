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

from delivery.github import (
    GITHUB_API,
    GITHUB_API_VERSION,
    GitHubApp,
    _read_bounded,
)
from engine.config import load_dotenv

logger = logging.getLogger(__name__)
_MAX_LISTING_BYTES = 4 * 1024 * 1024
_LISTING_TIMEOUT_S = 30.0


class ListingError(Exception):
    """The delivery listing could not be fetched or parsed."""


def redeliver_failed(
    app: GitHubApp,
    *,
    strict_listing: bool = False,
    failed_posts: list[str] | None = None,
) -> int:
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
            # #1313: total read deadline (not just per-recv socket
            # timeout) so a slow-drip body cannot hold the cron forever.
            body = _read_bounded(
                response, cap=_MAX_LISTING_BYTES, timeout_s=_LISTING_TIMEOUT_S
            )
        if not body:
            return None
        try:
            return json.loads(body)
        except (ValueError, RecursionError) as exc:
            # #1313: deep/huge-int JSON is a clean listing/delivery
            # failure, never a raw RecursionError/ValueError traceback.
            raise ListingError("delivery response has invalid JSON") from exc

    # shortcut: newest 100 deliveries only; follow the Link cursor if cron runs rarely.
    try:
        deliveries = call("/app/hook/deliveries?per_page=100")
    except ListingError as exc:
        # #1313: keep the clean parse-error message instead of wrapping
        # it as a generic transport failure.
        if strict_listing:
            raise
        logger.warning("redeliver: listing failed (%s)", exc)
        return 0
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
    # A redelivery keeps the guid: skip any guid that has succeeded once.
    done = {
        d.get("guid")
        for d in deliveries
        if isinstance(d, dict) and d.get("status") == "OK"
    }
    failed = {
        d["guid"]: d["id"]
        for d in reversed(deliveries)
        if isinstance(d, dict)
        and d.get("guid") not in done
        and d.get("guid")
        and d.get("id") is not None
    }
    sent = 0
    for delivery_id in failed.values():
        try:
            call(f"/app/hook/deliveries/{delivery_id}/attempts", method="POST")
        except Exception as exc:  # noqa: BLE001 — continue with the remaining ones
            logger.warning(
                "redeliver: delivery %s failed (%s)", delivery_id, type(exc).__name__
            )
            # #2461: record the failure so main can exit nonzero even
            # though the remaining deliveries are still attempted (#1276).
            if failed_posts is not None:
                failed_posts.append(str(delivery_id))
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
    failed_posts: list[str] = []
    try:
        sent = redeliver_failed(app, strict_listing=True, failed_posts=failed_posts)
    except ListingError as exc:
        print(f"redeliver failed: {exc}", file=sys.stderr)
        return 1
    print(f"asked GitHub to resend {sent} failed deliveries")
    if failed_posts:
        print(
            f"redeliver: {len(failed_posts)} resend request(s) failed",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
