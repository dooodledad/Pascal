"""Stub-`gh` simulation of the pascal-lgtm gate workflow (#1855).

The gate's step script is inline bash in
``.github/workflows/pascal-lgtm.yml``; no test referenced it, so the
fork-head behaviour shipped untested. These tests extract the actual
``run: |`` block from the workflow file and execute it against a fake
``gh`` binary, asserting the observable contract:

- fork head (#1855): no status POST is attempted at all — the
  opened-run POST can succeed on a fork head and plant an
  un-overwritable FAILURE StatusContext, while the review-run POST
  403s — and the job result follows the verdict (pass 0, fail 1);
- same-repo head: the verdict is POSTed as the ``pascal-lgtm``
  StatusContext and the job stays a neutral reporter (exit 0),
  except a failed POST fails the step loudly (#1812).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "pascal-lgtm.yml"
HEAD_SHA = "a" * 40
PR_NUMBER = "17"
REPO = "dooodledad/Pascal"


def _header_prose(text: str) -> str:
    """The leading comment block, before the workflow's `on:` key, as
    prose: comment markers dropped and wrapped lines rejoined.

    A raw comment block keeps a `# ` prefix on every wrapped line, so a
    negative regex like ``requires the\\s+`pascal-lgtm` context`` could
    never match a claim split across lines — exactly how the old header
    was written. Assertions here must see the sentence, not the comment
    layout."""
    lines = text.splitlines()
    # No default: a missing or reformatted `on:` must fail the test
    # loudly instead of silently widening the header to the whole file,
    # where the negative assertions would then match the run script and
    # job comments for reasons unrelated to the header.
    end = next(i for i, line in enumerate(lines) if line == "on:")
    words: list[str] = []
    for line in lines[:end]:
        stripped = line.strip()
        if stripped.startswith("#"):
            stripped = stripped[1:].strip()
        if stripped:
            words.append(stripped)
    return " ".join(words)


def _header() -> str:
    return _header_prose(WORKFLOW.read_text(encoding="utf-8"))


def test_header_prose_fails_loudly_without_an_on_key() -> None:
    """A workflow whose `on:` key is missing or reformatted must raise
    rather than silently widen the header to the whole file."""
    with pytest.raises(StopIteration):
        _header_prose("name: x\njobs:\n  a:\n    steps: []\n")


def test_header_does_not_claim_the_gate_is_enforced() -> None:
    """Regression #1856: main's live ruleset requires only `test` (and
    classic protection only `test` + one approval); `pascal-lgtm` and
    `lint` are NOT required. The header claimed otherwise, so the next
    auditor built on a requirement that is not there. Until the settings
    are changed by a human, the header must say the gate is advisory and
    name the checks that actually are required."""
    header = _header()
    assert re.search(r"requires the\s+`pascal-lgtm` context", header) is None
    assert "no PR can merge to `main` without a" not in header
    assert "advisory" in header
    assert "required status checks on `main` live in the GitHub repo settings" in header
    # Unlike the required context, it is not a check-run of the gate's
    # own name on same-repo heads (the job stays green when `gh` exits
    # 10 after posting the failure status).
    assert "The posted StatusContext is the required context" not in header
    # The live-verified required context, so the header cannot drift to
    # a different set without editing this test.
    assert "`test`" in header


def _extract_run_block() -> str:
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "run: |":
            run_indent = len(line) - len(line.lstrip(" "))
            block: list[str] = []
            block_indent: int | None = None
            for following in lines[idx + 1 :]:
                if not following.strip():
                    block.append("")
                    continue
                indent = len(following) - len(following.lstrip(" "))
                if indent <= run_indent:
                    break
                if block_indent is None:
                    block_indent = indent
                block.append(following[block_indent:])
            script = "\n".join(block).rstrip() + "\n"
            assert "pascal-lgtm:" in script
            return script
    raise AssertionError("no run: | block found in pascal-lgtm workflow")


FAKE_GH = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$GH_CALLS"
case "$*" in
  *" -X POST "*)
    exit "${FAKE_POST_EXIT:-0}"
    ;;
esac
if [ -n "${FAKE_GET_FAIL:-}" ]; then exit 3; fi
cat "$FAKE_REVIEWS_JSON"
"""


def _review(
    state: str,
    *,
    commit_id: str = HEAD_SHA,
    body: str | None = None,
) -> dict:
    if body is None:
        body = f"LGTM <!-- pascal:lgtm:{REPO}#{PR_NUMBER}:{commit_id} -->"
    return {
        "user": {"login": "pascal-review[bot]"},
        "commit_id": commit_id,
        "state": state,
        "body": body,
    }


def _run_gate(
    tmp_path: Path,
    *,
    head_repo: str,
    approved: bool = True,
    post_exit: str = "0",
    get_fail: bool = False,
    null_user_approved: bool = False,
    reviews_pages: list | None = None,
    head_sha: str = HEAD_SHA,
) -> tuple[int, str]:
    if reviews_pages is not None:
        pages = reviews_pages
    elif approved:
        pages = [[_review("APPROVED")]]
        if null_user_approved:
            # A review record whose user is null must not crash the
            # filter (#1839); it precedes the real approval.
            pages[0].insert(
                0,
                {
                    "user": None,
                    "commit_id": HEAD_SHA,
                    "state": "COMMENTED",
                    "body": "noise",
                },
            )
    else:
        pages = [[]]
    reviews_json = tmp_path / "reviews.json"
    reviews_json.write_text(json.dumps(pages), encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    gh = bin_dir / "gh"
    gh.write_text(FAKE_GH, encoding="utf-8")
    gh.chmod(0o755)

    calls = tmp_path / "gh-calls.txt"
    calls.write_text("", encoding="utf-8")
    script = tmp_path / "gate.sh"
    script.write_text(_extract_run_block(), encoding="utf-8")

    env = dict(os.environ)
    env.update(
        {
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
            "GH_TOKEN": "test-token",
            "PR_NUMBER": PR_NUMBER,
            "HEAD_SHA": head_sha,
            "HEAD_REPO": head_repo,
            "REPO": REPO,
            "GH_CALLS": str(calls),
            "FAKE_REVIEWS_JSON": str(reviews_json),
            "FAKE_POST_EXIT": post_exit,
            "FAKE_GET_FAIL": "1" if get_fail else "",
        }
    )
    proc = subprocess.run(
        ["bash", str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc.returncode, calls.read_text(encoding="utf-8")


def _posts(calls: str) -> list[str]:
    return [line for line in calls.splitlines() if " -X POST " in line]


def _posted_state(calls: str) -> str:
    posts = _posts(calls)
    assert len(posts) == 1
    if "state=success" in posts[0]:
        return "success"
    if "state=failure" in posts[0]:
        return "failure"
    raise AssertionError(f"unexpected status POST: {posts[0]}")


pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("python3") is None,
    reason="gate simulation needs bash and python3",
)


def test_fork_head_approved_posts_nothing_and_exits_zero(tmp_path: Path) -> None:
    code, calls = _run_gate(tmp_path, head_repo="someone/Pascal", approved=True)
    assert code == 0
    assert _posts(calls) == []


def test_fork_head_unapproved_posts_nothing_and_exits_one(tmp_path: Path) -> None:
    code, calls = _run_gate(tmp_path, head_repo="someone/Pascal", approved=False)
    assert code == 1
    assert _posts(calls) == []


def test_same_repo_approved_posts_success_status(tmp_path: Path) -> None:
    code, calls = _run_gate(tmp_path, head_repo=REPO, approved=True)
    assert code == 0
    posts = _posts(calls)
    assert len(posts) == 1
    assert "statuses/" in posts[0]
    assert "state=success" in posts[0]
    assert "context=pascal-lgtm" in posts[0]


def test_same_repo_unapproved_posts_failure_status_but_job_neutral(
    tmp_path: Path,
) -> None:
    code, calls = _run_gate(tmp_path, head_repo=REPO, approved=False)
    # Same-repo design (#1458/#1819): the posted StatusContext carries
    # the verdict; the job itself stays neutral so no red CheckRun of
    # the required name is ever left on the head.
    assert code == 0
    posts = _posts(calls)
    assert len(posts) == 1
    assert "state=failure" in posts[0]


def test_same_repo_failed_post_fails_the_step(tmp_path: Path) -> None:
    code, calls = _run_gate(tmp_path, head_repo=REPO, approved=True, post_exit="1")
    # #1812: green-with-no-required-status must never pass silently.
    assert code == 1
    assert len(_posts(calls)) == 1


def test_reviews_fetch_failure_posts_nothing_and_exits_nonzero(
    tmp_path: Path,
) -> None:
    """Regression #1839: a failed reviews fetch must fail the job
    WITHOUT posting any verdict — a posted FAILURE masquerades as a
    definitive not-approved verdict and no event re-runs the gate."""
    code, calls = _run_gate(tmp_path, head_repo=REPO, approved=True, get_fail=True)
    assert code != 0
    assert _posts(calls) == []


def test_fork_head_fetch_failure_posts_nothing_and_exits_nonzero(
    tmp_path: Path,
) -> None:
    """Regression #1839 (fork arm): same fail-closed behaviour; the
    fork CheckRun fails instead of carrying a fake verdict."""
    code, calls = _run_gate(
        tmp_path, head_repo="someone/Pascal", approved=True, get_fail=True
    )
    assert code != 0
    assert _posts(calls) == []


def test_null_user_review_does_not_crash_filter(tmp_path: Path) -> None:
    """Regression #1839: a review with user null must not crash the
    login filter; the real approval still produces a success post."""
    code, calls = _run_gate(
        tmp_path, head_repo=REPO, approved=True, null_user_approved=True
    )
    assert code == 0
    posts = _posts(calls)
    assert len(posts) == 1
    assert "state=success" in posts[0]


@pytest.mark.parametrize(
    "reviews_pages",
    [
        # Latest decisive review wins: a later CHANGES_REQUESTED on the
        # same head supersedes the earlier APPROVED.
        [[_review("APPROVED"), _review("CHANGES_REQUESTED", body="still broken")]],
        # An approval whose commit_id is not the current head fails even
        # if the marker happens to name the current head.
        [
            [
                _review(
                    "APPROVED",
                    commit_id="b" * 40,
                    body=f"LGTM <!-- pascal:lgtm:{REPO}#{PR_NUMBER}:{HEAD_SHA} -->",
                )
            ]
        ],
        # Marker naming a different PR number fails.
        [
            [
                _review(
                    "APPROVED",
                    body=f"LGTM <!-- pascal:lgtm:{REPO}#999:{HEAD_SHA} -->",
                )
            ]
        ],
        # Marker naming a different head SHA fails even when commit_id
        # matches the head.
        [
            [
                _review(
                    "APPROVED",
                    body=f"LGTM <!-- pascal:lgtm:{REPO}#{PR_NUMBER}:{'b' * 40} -->",
                )
            ]
        ],
        # A COMMENTED review is not decisive, even with an approval marker.
        [
            [
                _review(
                    "COMMENTED",
                    body=f"LGTM <!-- pascal:lgtm:{REPO}#{PR_NUMBER}:{HEAD_SHA} -->",
                )
            ]
        ],
        # A later COMMENTED findings review on the same head invalidates
        # an earlier APPROVED (#1821): the latest Pascal verdict is the
        # findings review, not the clean one it superseded.
        [
            [
                _review("APPROVED"),
                _review("COMMENTED", body="**[major/correctness] Regression**"),
            ]
        ],
        # A dismissed latest approval must not fall back to an earlier
        # APPROVED on the same head (#2239).
        [
            [
                _review("APPROVED"),
                _review("DISMISSED"),
            ]
        ],
        # No decisive review at the head fails closed.
        [[]],
    ],
)
def test_verdict_fails_closed_unless_latest_decisive_review_approves_exact_head(
    tmp_path: Path, reviews_pages: list
) -> None:
    """#1869: pin the gate's verdict selection — latest decisive review
    must be an APPROVED on the exact head whose marker names this PR
    and head."""
    code, calls = _run_gate(tmp_path, head_repo=REPO, reviews_pages=reviews_pages)
    assert code == 0
    assert _posted_state(calls) == "failure"


def test_verdict_changes_requested_then_approved_passes_across_pages(
    tmp_path: Path,
) -> None:
    """#1869: decisive-review order is the flattened submission order
    across paginated reviews, and a later APPROVED supersedes an
    earlier CHANGES_REQUESTED on the same head."""
    pages = [[_review("CHANGES_REQUESTED", body="fix")], [_review("APPROVED")]]
    code, calls = _run_gate(tmp_path, head_repo=REPO, reviews_pages=pages)
    assert code == 0
    assert _posted_state(calls) == "success"


def test_commented_then_approved_on_same_head_passes(tmp_path: Path) -> None:
    """#1821 control: a later APPROVED still passes after an earlier
    COMMENTED findings review on the same head — only the order of the
    latest Pascal review decides."""
    pages = [
        [
            _review("COMMENTED", body="**[minor] nit**"),
            _review("APPROVED"),
        ]
    ]
    code, calls = _run_gate(tmp_path, head_repo=REPO, reviews_pages=pages)
    assert code == 0
    assert _posted_state(calls) == "success"


def test_same_repo_sha256_head_approved_posts_success_status(tmp_path: Path) -> None:
    """#1807: a 64-hex SHA (SHA-256 repo) marker matches the gate."""
    sha256 = "a" * 64
    code, calls = _run_gate(
        tmp_path,
        head_repo=REPO,
        reviews_pages=[[_review("APPROVED", commit_id=sha256)]],
        head_sha=sha256,
    )
    assert code == 0
    assert _posted_state(calls) == "success"


def test_same_repo_partial_longer_marker_does_not_match_40_hex_head(
    tmp_path: Path,
) -> None:
    """#1807: a 41-63 hex fragment must not partial-match a 40-hex
    approval marker."""
    body = f"LGTM <!-- pascal:lgtm:{REPO}#{PR_NUMBER}:{'a' * 41} -->"
    code, calls = _run_gate(
        tmp_path, head_repo=REPO, reviews_pages=[[_review("APPROVED", body=body)]]
    )
    assert code == 0
    assert _posted_state(calls) == "failure"


def test_forged_bare_marker_does_not_fail_valid_wrapped_approval(
    tmp_path: Path,
) -> None:
    """#1802: a plain-text pascal:lgtm token earlier in the body (e.g.
    echoed model summary) must not shadow the real appended marker."""
    body = (
        f"pascal:lgtm:{REPO}#{PR_NUMBER}:{'b' * 40} summary "
        f"<!-- pascal:lgtm:{REPO}#{PR_NUMBER}:{HEAD_SHA} -->"
    )
    code, calls = _run_gate(
        tmp_path, head_repo=REPO, reviews_pages=[[_review("APPROVED", body=body)]]
    )
    assert code == 0
    assert _posted_state(calls) == "success"


def test_bare_marker_without_comment_wrapper_does_not_pass(tmp_path: Path) -> None:
    """#1802: only the real HTML-comment-wrapped marker counts."""
    body = f"summary pascal:lgtm:{REPO}#{PR_NUMBER}:{HEAD_SHA} done"
    code, calls = _run_gate(
        tmp_path, head_repo=REPO, reviews_pages=[[_review("APPROVED", body=body)]]
    )
    assert code == 0
    assert _posted_state(calls) == "failure"


def test_any_wrapped_marker_matching_pr_and_head_passes(tmp_path: Path) -> None:
    """#1802: matching scans every wrapped marker instead of taking the
    first one."""
    body = (
        f"<!-- pascal:lgtm:{REPO}#{PR_NUMBER}:{'b' * 40} --> "
        f"<!-- pascal:lgtm:{REPO}#{PR_NUMBER}:{HEAD_SHA} -->"
    )
    code, calls = _run_gate(
        tmp_path, head_repo=REPO, reviews_pages=[[_review("APPROVED", body=body)]]
    )
    assert code == 0
    assert _posted_state(calls) == "success"
