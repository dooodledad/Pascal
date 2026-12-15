import sqlite3

import pytest

from delivery.store import DeliveryStore


def _seed_corrupt(tmp_path, raw):
    path = tmp_path / f"corrupt-{abs(hash(raw)) % 10**8}.sqlite3"
    store = DeliveryStore(path)
    job = store.enqueue_review(
        delivery_id="d-corrupt",
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=17,
        head_sha="a" * 40,
        installation_id=3,
        prompt_version="v15",
    )
    store.save_review_result(job.job_id, "marker-corrupt", {"comments": []})
    store.mark_review_posted(job.job_id, "marker-corrupt", 42)
    conn = sqlite3.connect(path)
    conn.execute(
        "UPDATE review_results SET result_json=? WHERE job_id=?", (raw, job.job_id)
    )
    conn.commit()
    conn.close()
    return DeliveryStore(path), job.job_id


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[" * 3000 + "]" * 3000,
        '{"x": ' + "9" * 5000 + "}",
    ],
)
def test_corrupt_result_json_readers_never_raise(tmp_path, raw):
    """Regression #1246: invalid/deep/huge-int result_json must read
    tolerantly through every reader instead of crashing raw."""
    store, job_id = _seed_corrupt(tmp_path, raw)
    # get_review_result: non-dict sentinel -> _resume's #1076 guard
    # terminal-blocks instead of retry-burning attempts. (The deep
    # parametrize parses successfully on very deep-recursion-limit
    # interpreters as a list — still a non-dict sentinel.)
    prior = store.get_review_result(job_id)
    assert not isinstance(prior["result"], dict)
    assert prior["state"] == "posted"
    # Comment readers degrade to empty.
    assert store.latest_review_comments("owner/repo", 17) == []
    assert (
        store.previous_review_result("owner/repo", 17, exclude_head_sha="b" * 40)
        is None
    )
    # Aggregate readers skip the row instead of crashing the CLI.
    assert store.finding_clusters(repo="owner/repo", min_occurrences=1) == []
    metrics = store.review_metrics()
    assert metrics["findings_total"] == 0
    jobs = store.recent_jobs(limit=5)
    assert jobs[0]["comments"] == [] and jobs[0]["comments_count"] == 0
