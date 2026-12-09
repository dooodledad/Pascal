"""TDD for delivery metrics + scripts/report.py (issue #24)."""
import json
import time

from delivery.store import DeliveryStore
from scripts import report as report_mod

DAY = 86400


def _settle(store, job_id, attempt_id, actual):
    store.reserve_attempt(job_id, attempt_id, "0.01")
    store.record_attempt_response(
        job_id, attempt_id,
        {"generation_id": f"gen-{attempt_id}", "response_content": "[]"},
    )
    store.settle_attempt(
        job_id, attempt_id, actual,
        details={
            "model": "m", "provider": "p", "quantization": "none",
            "prompt_tokens": 10, "completion_tokens": 5,
            "max_prompt_tokens": 1000, "max_completion_tokens": 100,
            "completion_limit_parameter": "max_completion_tokens",
            "actual_cost_usd": actual, "attestation_valid": True,
        },
    )


def _seed(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    now = time.time()
    specs = [
        # (repo, age_days, posted, comments, cost)
        ("owner/repo", 2, True, [
            {"path": "a.py", "line": 1, "body": "**[blocker/correctness] Boom**\n\nx"},
            {"path": "a.py", "line": 2, "body": "**[minor/style] Meh**\n\nx"},
            {"path": "a.py", "line": 3, "body": "unformatted body"},
        ], "0.0010"),
        ("owner/repo", 40, True, [
            {"path": "b.py", "line": 1, "body": "**[major/security] Hole**\n\nx"},
        ], "0.0020"),
        ("other/repo", 2, False, [
            {"path": "c.py", "line": 1, "body": "**[nit/style] Tiny**\n\nx"},
        ], None),
    ]
    for index, (repo, age_days, posted, comments, cost) in enumerate(specs):
        job = store.enqueue_review(
            delivery_id=f"d{index}", payload_sha256=chr(97 + index) * 64,
            repo=repo, number=index + 1, head_sha=chr(97 + index) * 40,
            installation_id=3, prompt_version="v15",
            received_at=now - age_days * DAY,
        )
        store.set_review_budget(job.job_id, "0.50")
        if posted:
            store.save_review_result(
                job.job_id, f"marker-{index}", {"comments": comments}, state="ready"
            )
            store.mark_review_posted(job.job_id, f"marker-{index}", 42)
        else:
            store.save_review_result(
                job.job_id, f"marker-{index}", {"comments": comments}, state="dry_run"
            )
        if cost:
            _settle(store, job.job_id, f"attempt-{index}", cost)
    return tmp_path / "delivery.sqlite3"


def test_review_metrics_aggregates(tmp_path):
    db_path = _seed(tmp_path)
    store = DeliveryStore(db_path, read_only=True)
    metrics = store.review_metrics()

    assert metrics["total_jobs"] == 3
    assert metrics["posted_reviews"] == 2
    assert metrics["findings_total"] == 5
    assert metrics["findings_by_severity"] == {
        "blocker": 1, "major": 1, "minor": 1, "nit": 1, "unknown": 1,
    }
    assert metrics["cost_usd_total"] == "0.0030"
    by_repo = {r["repo"]: r for r in metrics["repos"]}
    assert by_repo["owner/repo"]["jobs"] == 2
    assert by_repo["owner/repo"]["cost_usd"] == "0.0030"
    assert by_repo["other/repo"]["posted_reviews"] == 0
    # Daily series covers both seeded days, costs attributed by job day.
    assert [d["jobs"] for d in metrics["daily"]] == [1, 2]


def test_review_metrics_since_filter(tmp_path):
    db_path = _seed(tmp_path)
    store = DeliveryStore(db_path, read_only=True)
    metrics = store.review_metrics(since=time.time() - 10 * DAY)
    assert metrics["total_jobs"] == 2
    assert metrics["findings_by_severity"]["major"] == 0  # 40-day job excluded
    assert metrics["cost_usd_total"] == "0.0010"


def test_report_cli_json_and_csv(tmp_path, capsys):
    db_path = _seed(tmp_path)
    assert report_mod.main(["--db", str(db_path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_jobs"] == 3
    assert payload["repos"][0]["repo"] == "owner/repo"

    assert report_mod.main(["--db", str(db_path), "--format", "csv"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("repo,jobs,completed,posted_reviews")
    assert any(line.startswith("owner/repo,2,") for line in lines[1:])


def test_report_cli_missing_db_is_clean_error(tmp_path, capsys):
    assert report_mod.main(["--db", str(tmp_path / "nope.sqlite3")]) == 1
    assert "Error opening delivery ledger" in capsys.readouterr().err


def test_report_cli_since_days_filter(tmp_path, capsys):
    db_path = _seed(tmp_path)
    assert report_mod.main(["--db", str(db_path), "--since-days", "10"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_jobs"] == 2
