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

import json
import os
import sys
import urllib.request

from delivery.github import GITHUB_API, GITHUB_API_VERSION, GitHubApp
from engine.config import load_dotenv


def redeliver_failed(app: GitHubApp) -> int:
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
            body = response.read()
        return json.loads(body) if body else None

    # shortcut: newest 100 deliveries only; follow the Link cursor if cron runs rarely.
    deliveries = call("/app/hook/deliveries?per_page=100")
    if not isinstance(deliveries, list):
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
    for delivery_id in failed.values():
        call(f"/app/hook/deliveries/{delivery_id}/attempts", method="POST")
    return len(failed)


def main() -> int:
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
    print(f"asked GitHub to resend {redeliver_failed(app)} failed deliveries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
