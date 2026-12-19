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
# Hard bound on followed Link pages (x100 deliveries/page): a broken or
# hostile Link header cannot loop the cron forever (#1530).
_MAX_LISTING_PAGES = 100


class ListingError(Exception):
    """The delivery listing could not be fetched or parsed."""


def _next_link(link_header: str | None) -> str | None:
    """Extract the `rel="next"` URL from a GitHub `Link` header (#1530)."""
    if not isinstance(link_header, str) or not link_header:
        return None
    for part in link_header.split(","):
        segments = [segment.strip() for segment in part.split(";")]
        if len(segments) < 2:
            continue
        url = segments[0]
        relations = {
            segment.split("=", 1)[1].strip().strip('"').lower()
            for segment in segments[1:]
            if segment.lower().startswith("rel=") and "=" in segment
        }
        if "next" in relations and url.startswith("<") and url.endswith(">"):
            return url[1:-1]
    return None


def redeliver_failed(app: GitHubApp, *, strict_listing: bool = False) -> int:
    def call(path: str, method: str = "GET"):
        url = (
            path if path.startswith(("http://", "https://")) else f"{GITHUB_API}{path}"
        )
        request = urllib.request.Request(
            url,
            method=method,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {app._make_jwt()}",
                "X-GitHub-Api-Version": GITHUB_API_VERSION,
            },
        )
        with app._opener.open(request, timeout=30) as response:
            body = _read_bounded(response, cap=_MAX_LISTING_BYTES)
            headers = getattr(response, "headers", None)
            link = headers.get("Link") if headers is not None else None
        return (json.loads(body) if body else None), link

    # Follow every Link: rel="next" page, not just the newest 100
    # deliveries (#1530): older failed deliveries in the same cron
    # interval fell out of the single-page window permanently.
    try:
        deliveries: list = []
        path: str | None = "/app/hook/deliveries?per_page=100"
        seen: set[str] = set()
        while path and path not in seen and len(seen) < _MAX_LISTING_PAGES:
            seen.add(path)
            page, link = call(path)
            if not isinstance(page, list):
                raise ListingError("malformed delivery listing")
            deliveries.extend(page)
            path = _next_link(link)
        if path and path not in seen:
            logger.warning("redeliver: page cap reached; older deliveries not listed")
    except Exception as exc:  # noqa: BLE001 — cron must never crash on one request
        if strict_listing:
            if isinstance(exc, ListingError):
                raise
            raise ListingError(
                f"could not list deliveries ({type(exc).__name__})"
            ) from exc
        if isinstance(exc, ListingError):
            logger.warning("redeliver: malformed delivery listing")
        else:
            logger.warning("redeliver: listing failed (%s)", type(exc).__name__)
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
