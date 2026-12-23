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

from scripts._cli import quiet_broken_pipe

import argparse
import json
import logging
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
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
_LISTING_TIMEOUT_S = 30.0
# Hard bound on followed Link pages (x100 deliveries/page): a broken or
# hostile Link header cannot loop the cron forever (#1530).
_MAX_LISTING_PAGES = 100
_MAX_DELIVERY_AGE_S = 3 * 24 * 60 * 60  # GitHub redelivers for 3 days


def _delivery_is_redeliverable(delivery: dict, now: float) -> bool:
    """Whether a failed delivery should be resent (#1305).

    Only transport failures (status_code 0) and 5xx are transient; a
    4xx was rejected on purpose (bad signature, disallowed install,
    ...) and redelivering bakes a new failed attempt on every cron run.
    Deliveries older than GitHub's 3-day redelivery window are skipped
    too, whatever their status_code — GitHub will not resend them.

    Each check is skipped independently when its field is missing or
    unparseable (a partial row is treated as the historical "resend"
    for that check rather than silently dropped)."""
    code = delivery.get("status_code")
    if isinstance(code, int) and not isinstance(code, bool):
        if not (code == 0 or code >= 500):
            return False
    delivered_at = delivery.get("delivered_at")
    if isinstance(delivered_at, str) and delivered_at.strip():
        try:
            stamp = datetime.fromisoformat(delivered_at.strip().replace("Z", "+00:00"))
        except ValueError:
            stamp = None
        if stamp is not None:
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            if now - stamp.timestamp() > _MAX_DELIVERY_AGE_S:
                return False
    return True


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
            candidate = url[1:-1]
            # Never follow an off-origin Link (#1530 Pascal review): the
            # next request carries the app JWT, so a hostile/compromised
            # Link header must not redirect it to another host (or to
            # cleartext http). Only same-API relative/absolute URLs pass.
            if candidate.startswith("/") or candidate.startswith(f"{GITHUB_API}/"):
                return candidate
            logger.warning("redeliver: ignoring off-origin Link cursor")
    return None


def redeliver_failed(
    app: GitHubApp,
    *,
    strict_listing: bool = False,
    failed_posts: list[str] | None = None,
) -> int:
    def call(path: str, method: str = "GET"):
        if path.startswith("/"):
            url = f"{GITHUB_API}{path}"
        elif path.startswith(f"{GITHUB_API}/"):
            url = path
        else:
            raise ListingError("refusing to request an off-origin URL")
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
            # #1313: total read deadline (not just per-recv socket
            # timeout) so a slow-drip body cannot hold the cron forever.
            body = _read_bounded(
                response, cap=_MAX_LISTING_BYTES, timeout_s=_LISTING_TIMEOUT_S
            )
            headers = getattr(response, "headers", None)
            link = headers.get("Link") if headers is not None else None
        if not body:
            return None, link
        try:
            return json.loads(body), link
        except (ValueError, RecursionError) as exc:
            # #1313: deep/huge-int JSON is a clean listing/delivery
            # failure, never a raw RecursionError/ValueError traceback.
            raise ListingError("delivery response has invalid JSON") from exc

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
        if not deliveries:
            if isinstance(exc, ListingError):
                logger.warning("redeliver: malformed delivery listing")
            else:
                logger.warning("redeliver: listing failed (%s)", type(exc).__name__)
            return 0
        # A failure on a later page must not discard deliveries already
        # fetched (#1530 Pascal review): process what we have instead of
        # returning 0 and redelivering nothing this run.
        if isinstance(exc, ListingError):
            logger.warning(
                "redeliver: malformed listing page after %d deliveries; "
                "processing those",
                len(deliveries),
            )
        else:
            logger.warning(
                "redeliver: listing failed after %d deliveries (%s); processing those",
                len(deliveries),
                type(exc).__name__,
            )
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
    # Derive `done` from ALL dict deliveries with a usable guid, not the
    # id-filtered `rows` (Pascal review #1433): an OK delivery whose id
    # is malformed still succeeded and must keep a later FAIL row for
    # the same guid from being redelivered (duplicate POST).
    done = {
        d["guid"]
        for d in deliveries
        if isinstance(d, dict)
        and isinstance(d.get("guid"), str)
        and d.get("guid")
        and d.get("status") == "OK"
    }
    now = time.time()
    failed = {
        d["guid"]: d["id"]
        for d in reversed(rows)
        if d["guid"] not in done and _delivery_is_redeliverable(d, now)
    }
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
            # #2461: record the failure so main can exit nonzero even
            # though the remaining deliveries are still attempted (#1276).
            if failed_posts is not None:
                failed_posts.append(str(delivery_id))
            continue
        sent += 1
    return sent


@quiet_broken_pipe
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
