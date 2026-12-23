"""Delivery-platform boundary (issue #23).

The worker and webhook intake were written against `GitHubApp`
directly. This protocol names the surface they actually use, in
GitHub-normalized shapes (a "pull request" is a merge request on
GitLab, a "review comment" is a discussion note, ...), so a second
platform adapter (`delivery/gitlab.py`) can serve the same queue,
worker, and commands without the worker knowing which host it is
talking to.

`GitHubApp` satisfies this protocol structurally (verified by a
conformance test); `GitLabClient` implements it over the GitLab API.
Optional capabilities the worker probes with `getattr` (status posts,
review-comment listing, issue fetch, directory listing) are part of
the protocol but adapters may degrade them (e.g. GitLab reaction
summaries are not available in discussion payloads).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable


class PageBoundExceeded(ValueError):
    """A listed collection exceeded the adapter's pagination bound (#1803).

    Permanent for a given PR/head: retrying the same read can never
    shrink the collection, so the worker blocks on it deterministically
    instead of burning every attempt as a transient retry_later.
    Subclasses ValueError so existing adapter callers/tests that catch
    ValueError keep working.
    """


@runtime_checkable
class DeliveryClient(Protocol):
    """Normalized pull-request operations used by worker/webhook paths."""

    def get_pull_request(self, repo: str, number: int, installation_id: int) -> dict:
        """PR/MR record: number, title, body, state ("open"/...), draft (bool),
        head {sha}, base {sha, ref}, labels [{name}]."""
        ...

    def list_open_pull_requests(
        self,
        repo: str,
        installation_id: int,
        *,
        on_page: Callable[[], None] | None = None,
    ) -> list[dict]:
        """Open PR/MR heads ({number, draft, head {sha}, ...}) for reconciliation (#1772).

        Same normalized shape as get_pull_request. May raise; the
        worker's reconciliation sweep logs and skips a sick repo.
        ``on_page`` is called before each page fetch so the worker can
        observe its pass deadline / refresh its heartbeat mid-listing
        (#1782 review); it may raise to abort the listing.
        """
        ...

    def list_pull_files(
        self,
        repo: str,
        number: int,
        installation_id: int,
        skip_globs: tuple[str, ...] = (),
    ) -> list[dict]:
        """Changed files as {"filename": ..., "patch": ...} dicts.

        `skip_globs` are the repo's excluded paths: a diff withheld for a
        path matching one of them must not fail the fetch (#186). A
        counted change whose patch the platform withheld carries
        "patch_omitted": True instead of raising (#1218) — the worker
        blocks on it deterministically; compare_pull_files still raises.
        """
        ...

    def compare_pull_files(
        self,
        repo: str,
        number: int,
        installation_id: int,
        prev_head_sha: str,
        head_sha: str,
    ) -> list[dict]:
        """Incremental changed files between two pinned heads (#634).

        Same shape as list_pull_files. Adapters may raise; the worker
        treats a compare failure as no follow-up scope (full summary).
        """
        ...

    def get_file_contents(
        self, repo: str, path: str, ref: str, installation_id: int
    ) -> str | None:
        """File text at a pinned ref, or None when unusable/missing."""
        ...

    def list_directory(
        self, repo: str, path: str, ref: str, installation_id: int
    ) -> list[str]:
        """Plain file names directly under a directory at a ref."""
        ...

    def get_issue(self, repo: str, number: int, installation_id: int) -> dict:
        """Issue record: number, title, body, state.

        `number` is an ISSUE number (the linked-issues fetch passes
        numbers parsed from Closes/Fixes/Refs #N in the PR body), NOT
        the PR/MR number — on GitHub the two share a namespace, on
        GitLab they are independent iid sequences, so adapters must
        query the issues namespace here while PR-scoped methods
        (create_issue_comment, create_review, ...) take the MR number.
        """
        ...

    def list_reviews(self, repo: str, number: int, installation_id: int) -> list[dict]:
        """Posted review/summary records ({id, body}) for idempotency checks."""
        ...

    def create_review(
        self,
        repo: str,
        number: int,
        installation_id: int,
        *,
        commit_id: str,
        body: str,
        comments: list[dict],
        event: str = "COMMENT",
    ) -> int:
        """Post inline comments + summary body; return the review/note id."""
        ...

    def create_issue_comment(
        self, repo: str, number: int, installation_id: int, body: str
    ) -> int:
        """Post a conversation comment on the PR/MR; return its id."""
        ...

    def search_code(self, repo: str, query: str, installation_id: int) -> list[dict]:
        """Code-search hits for `query` in `repo`: [{path, snippet}] (#30)."""
        ...

    def list_review_comments(
        self,
        repo: str,
        number: int,
        installation_id: int,
        *,
        since: str | None = None,
    ) -> list[dict]:
        """Inline review comments ({id, path, line, body, reactions}).

        ``since`` (ISO-8601, #369) restricts results to comments updated
        after that time where the platform supports it, so reaction-
        feedback polling need not page through the whole history.
        """
        ...

    def create_status(
        self,
        repo: str,
        sha: str,
        installation_id: int,
        state: str,
        description: str,
        *,
        context: str = "pascal/review",
        target_url: str | None = None,
    ) -> None:
        """Post a commit status for the head SHA."""
        ...
