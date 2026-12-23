"""Stub-`gh` simulation of the pascal-lgtm sweep workflow.

``pascal-lgtm.yml`` relies on ``pull_request_review`` to recompute the
status after Pascal reviews. GitHub runs that event from the PR's merge
ref, so it never fires while the PR has merge conflicts and the status
posted at push time stays red. The sweep runs from the default branch,
finds those stale statuses and re-runs the existing gate run, which
keeps the verdict logic in one place.

These tests run the workflow's real ``run:`` block against a fake
``gh`` that serves fixture pull requests and records every call.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

WORKFLOW = (
    Path(__file__).resolve().parent.parent
    / ".github"
    / "workflows"
    / "pascal-lgtm-sweep.yml"
)
HEAD_SHA = "a" * 40
OLD_SHA = "b" * 40
REPO = "dooodledad/Pascal"


def _run_block() -> str:
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "run: |")
    indent = len(lines[start]) - len(lines[start].lstrip())
    block: list[str] = []
    for line in lines[start + 1 :]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        block.append(line[indent + 2 :])
    return "\n".join(block).rstrip() + "\n"


FAKE_GH = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$GH_CALLS"
case "$*" in
  *graphql*)
    if [ -n "${FAKE_LIST_FAIL:-}" ]; then exit 3; fi
    cat "$FAKE_PAGES"
    ;;
  *"/rerun"*)
    case "$*" in *"/runs/${FAKE_RERUN_FAIL:-none}/rerun"*) exit 1 ;; esac
    ;;
  *"head_sha="*)
    if [ -n "${FAKE_NO_RUNS:-}" ]; then
      echo '{"workflow_runs": []}'
    else
      args="$*"
      sha="${args##*head_sha=}"
      echo "{\\"workflow_runs\\": [{\\"id\\": \\"run-${sha%%&*}\\"}]}"
    fi
    ;;
esac
"""


def _pr(
    number: int = 17,
    *,
    review: str | None = "APPROVED",
    reviewed_sha: str | None = None,
    status: str | None = "FAILURE",
    status_at: str = "2026-12-21T06:00:00Z",
    review_at: str = "2026-12-21T07:00:00Z",
    fork: bool = False,
    author: str = "pascal-review",
) -> dict:
    head = f"{number:040x}"
    reviews = []
    if review:
        reviews.append(
            {
                "author": {"login": author},
                "state": review,
                "submittedAt": review_at,
                "commit": {"oid": reviewed_sha or head},
            }
        )
    contexts = (
        [{"context": "pascal-lgtm", "state": status, "createdAt": status_at}]
        if status
        else []
    )
    return {
        "number": number,
        "headRefOid": head,
        "isCrossRepository": fork,
        "reviews": {"nodes": reviews},
        "commits": {
            "nodes": [{"commit": {"oid": head, "status": {"contexts": contexts}}}]
        },
    }


def _sweep(tmp_path: Path, *prs: dict, **extra_env: str) -> tuple[int, list[int]]:
    """Run the sweep; return (exit code, PR numbers whose gate was re-run)."""
    # One PR per page, so pagination is always exercised.
    pages = [{"data": {"repository": {"pullRequests": {"nodes": [pr]}}}} for pr in prs]
    (tmp_path / "pages.json").write_text(json.dumps(pages), encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(FAKE_GH, encoding="utf-8")
    (bin_dir / "gh").chmod(0o755)
    (tmp_path / "calls.txt").write_text("", encoding="utf-8")
    (tmp_path / "sweep.sh").write_text(_run_block(), encoding="utf-8")
    env = dict(os.environ)
    env.update(
        PATH=f"{bin_dir}{os.pathsep}{env['PATH']}",
        GH_CALLS=str(tmp_path / "calls.txt"),
        FAKE_PAGES=str(tmp_path / "pages.json"),
        REPO=REPO,
        MAX_RERUNS="50",
    )
    env.update(extra_env)
    proc = subprocess.run(
        ["bash", str(tmp_path / "sweep.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    reran = [
        int(line.split("/runs/run-")[1].split("/")[0], 16)
        for line in (tmp_path / "calls.txt").read_text().splitlines()
        if line.endswith("/rerun")
    ]
    return proc.returncode, reran


def test_reruns_gate_when_approval_is_newer_than_red_status(tmp_path):
    assert _sweep(tmp_path, _pr(17), _pr(18)) == (0, [17, 18])


def test_reruns_gate_when_status_raced_the_approval(tmp_path):
    raced = _pr(status_at="2026-12-21T07:00:05Z")
    assert _sweep(tmp_path, raced) == (0, [17])


def test_reruns_gate_when_approved_head_has_no_status(tmp_path):
    assert _sweep(tmp_path, _pr(status=None)) == (0, [17])


def test_reruns_gate_when_green_status_lost_its_approval(tmp_path):
    commented = _pr(17, review="COMMENTED", status="SUCCESS")
    dismissed = _pr(18, review="DISMISSED", status="SUCCESS")
    assert _sweep(tmp_path, commented, dismissed) == (0, [17, 18])


def test_leaves_statuses_that_already_match(tmp_path):
    prs = (
        _pr(1, status="SUCCESS"),
        _pr(2, review="COMMENTED"),
        # The gate judged this approval and still said no (missing
        # marker): re-running it forever would change nothing.
        _pr(3, status_at="2026-12-21T07:10:00Z"),
    )
    assert _sweep(tmp_path, *prs) == (0, [])


def test_ignores_heads_pascal_has_not_reviewed(tmp_path):
    prs = (
        _pr(1, review=None),
        _pr(2, reviewed_sha=OLD_SHA),
        _pr(3, author="someone-else"),
    )
    assert _sweep(tmp_path, *prs) == (0, [])


def test_never_touches_fork_pull_requests(tmp_path):
    assert _sweep(tmp_path, _pr(fork=True, status=None)) == (0, [])


def test_caps_reruns_per_sweep(tmp_path):
    prs = (_pr(1), _pr(2), _pr(3))
    assert _sweep(tmp_path, *prs, MAX_RERUNS="2") == (0, [1, 2])


def test_failed_rerun_fails_the_job_after_trying_the_rest(tmp_path):
    code, reran = _sweep(tmp_path, _pr(1), _pr(2), FAKE_RERUN_FAIL=f"run-{1:040x}")
    assert code != 0
    assert reran == [1, 2]


def test_head_without_a_gate_run_is_skipped(tmp_path):
    assert _sweep(tmp_path, _pr(), FAKE_NO_RUNS="1") == (0, [])


def test_listing_failure_fails_the_job(tmp_path):
    code, reran = _sweep(tmp_path, _pr(), FAKE_LIST_FAIL="1")
    assert code != 0
    assert reran == []


def test_runs_from_the_default_branch_with_rerun_permission():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "schedule:" in text
    assert "workflow_dispatch:" in text
    assert "actions: write" in text
    # No checkout: nothing from a PR branch is ever executed.
    assert "actions/checkout" not in text
    # The job must not add a second check run named like the gate.
    assert "name: pascal-lgtm\n    runs-on" not in text
