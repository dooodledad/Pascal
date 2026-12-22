"""TDD for delivery metrics + scripts/report.py (issue #24)."""

import json
import time

import pytest

from delivery.store import DeliveryStore
from scripts import report as report_mod

DAY = 86400


def _settle(store, job_id, attempt_id, actual):
    store.reserve_attempt(job_id, attempt_id, "0.01")
    store.record_attempt_response(
        job_id,
        attempt_id,
        {"generation_id": f"gen-{attempt_id}", "response_content": "[]"},
    )
    store.settle_attempt(
        job_id,
        attempt_id,
        actual,
        details={
            "model": "m",
            "provider": "p",
            "quantization": "none",
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "max_prompt_tokens": 1000,
            "max_completion_tokens": 100,
            "completion_limit_parameter": "max_completion_tokens",
            "actual_cost_usd": actual,
            "attestation_valid": True,
        },
    )


def _seed(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    now = time.time()
    specs = [
        # (repo, age_days, posted, comments, cost)
        (
            "owner/repo",
            2,
            True,
            [
                {
                    "path": "a.py",
                    "line": 1,
                    "body": "**[blocker/correctness] Boom**\n\nx",
                },
                {"path": "a.py", "line": 2, "body": "**[minor/style] Meh**\n\nx"},
                {"path": "a.py", "line": 3, "body": "unformatted body"},
            ],
            "0.0010",
        ),
        (
            "owner/repo",
            40,
            True,
            [
                {"path": "b.py", "line": 1, "body": "**[major/security] Hole**\n\nx"},
            ],
            "0.0020",
        ),
        (
            "other/repo",
            2,
            False,
            [
                {"path": "c.py", "line": 1, "body": "**[nit/style] Tiny**\n\nx"},
            ],
            None,
        ),
    ]
    for index, (repo, age_days, posted, comments, cost) in enumerate(specs):
        job = store.enqueue_review(
            delivery_id=f"d{index}",
            payload_sha256=chr(97 + index) * 64,
            repo=repo,
            number=index + 1,
            head_sha=chr(97 + index) * 40,
            installation_id=3,
            prompt_version="v15",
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
    # Posted-only findings (#142): the dry-run job's nit is excluded —
    # dry-run never reached the git host. 3 posted (blocker/minor/
    # unknown) + 1 posted (major) = 4.
    assert metrics["findings_total"] == 4
    assert metrics["findings_by_severity"] == {
        "blocker": 1,
        "major": 1,
        "minor": 1,
        "nit": 0,
        "unknown": 1,
    }
    assert metrics["cost_usd_total"] == "0.0030"
    by_repo = {r["repo"]: r for r in metrics["repos"]}
    assert by_repo["owner/repo"]["jobs"] == 2
    assert by_repo["owner/repo"]["cost_usd"] == "0.0030"
    assert by_repo["other/repo"]["posted_reviews"] == 0
    # Daily series covers both seeded days, costs attributed by job day.
    assert [d["jobs"] for d in metrics["daily"]] == [1, 2]


def test_metrics_skip_anomalous_costs_and_keep_cents(tmp_path):
    """Regression #992: only canonical money text counts; huge sums exact."""
    db_path = _seed(tmp_path)
    # Seed one real job_id to attach anomalous settled rows to.
    import sqlite3 as _sq

    conn = _sq.connect(db_path)
    job_id = conn.execute("SELECT job_id FROM review_jobs LIMIT 1").fetchone()[0]
    amounts = ["-1.50", "abc", "NaN", "1_000.00", " 2.50 ", "Infinity"]
    for i, amt in enumerate(amounts):
        conn.execute(
            "INSERT INTO spend_attempts"
            " (job_id, attempt_id, reserved_usd, actual_usd, state, details_json, created_at)"
            " VALUES (?, ?, '0.01', ?, 'settled', '{}', 0)",
            (job_id, f"odd-{i}", amt),
        )
    # One huge canonical amount: prec must keep cents (.99) after summation.
    conn.execute(
        "INSERT INTO spend_attempts"
        " (job_id, attempt_id, reserved_usd, actual_usd, state, details_json, created_at)"
        " VALUES (?, 'huge-0', '0.01', ?, 'settled', '{}', 0)",
        (job_id, "9" * 40 + ".99"),
    )
    conn.commit()
    conn.close()
    metrics = DeliveryStore(db_path, read_only=True).review_metrics()
    # Anomalous rows skipped; canonical seeded 0.0030 + huge kept exact.
    assert metrics["cost_usd_total"] == "9" * 40 + ".9930"


def test_review_metrics_since_excludes_future_jobs(tmp_path):
    """Regression #990: --since-days window must end at now."""
    db_path = _seed(tmp_path)
    w = DeliveryStore(db_path)
    job = w.enqueue_review(
        delivery_id="future-1",
        payload_sha256="f" * 64,
        repo="owner/repo",
        number=99,
        head_sha="f" * 40,
        installation_id=3,
        prompt_version="v15",
        received_at=time.time() + 365 * DAY,
    )
    w.save_review_result(
        job.job_id,
        "mf",
        {"comments": [{"path": "a.py", "line": 1, "body": "**[minor/style] Future**"}]},
        state="ready",
    )
    w.mark_review_posted(job.job_id, "mf", 42)
    metrics = DeliveryStore(db_path, read_only=True).review_metrics(
        since=time.time() - 10 * DAY
    )
    # 2 seeded recent jobs only; future job excluded.
    assert metrics["total_jobs"] == 2


def test_csv_rows_neutralize_formula_injection():
    """Regression #989: leading =,+,-,@ must be prefixed with '."""
    metrics = {
        "repos": [
            {
                "repo": "=2+2",
                "jobs": 1,
                "completed": 0,
                "posted_reviews": 0,
                "findings_total": 0,
                "findings_by_severity": {
                    "blocker": 0,
                    "major": 0,
                    "minor": 0,
                    "nit": 0,
                    "unknown": 0,
                },
                "cost_usd": "0",
            },
            {
                "repo": " =evil",
                "jobs": 1,
                "completed": 0,
                "posted_reviews": 0,
                "findings_total": 0,
                "findings_by_severity": {
                    "blocker": 0,
                    "major": 0,
                    "minor": 0,
                    "nit": 0,
                    "unknown": 0,
                },
                "cost_usd": "0",
            },
        ]
    }
    rows = report_mod._csv_rows(metrics)
    assert rows[0]["repo"].startswith("'")
    assert rows[1]["repo"].startswith("'")


@pytest.mark.parametrize(
    "value",
    [
        "|calc",
        "%cmd",
        "\ufeff=cmd",
        "\u200b=cmd",
        "\u200c=cmd",
        "\u200d=cmd",
        "\x0b=cmd",
        "\x0c=cmd",
        "\n=cmd",
        "\x00=cmd",
    ],
)
def test_neutralize_csv_field_invisible_prefix_and_pipe_percent_1300(value):
    """Regression #1300: leading |/% and invisible/control prefixes in
    front of a formula trigger must be neutralized with a single quote."""
    assert report_mod._neutralize_csv_field(value) == "'" + value


def test_neutralize_csv_field_leaves_plain_values_alone_1300():
    assert report_mod._neutralize_csv_field("owner/repo") == "owner/repo"
    assert report_mod._neutralize_csv_field("") == ""


def test_review_metrics_since_filter(tmp_path):
    db_path = _seed(tmp_path)
    store = DeliveryStore(db_path, read_only=True)
    metrics = store.review_metrics(since=time.time() - 10 * DAY)
    assert metrics["total_jobs"] == 2
    assert metrics["findings_by_severity"]["major"] == 0  # 40-day job excluded
    assert metrics["cost_usd_total"] == "0.0010"


def test_review_metrics_excludes_unposted_states(tmp_path):
    """#142: dry_run/ready/blocked findings must not inflate metrics."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")

    def _job(index, state, n_comments, posted=False):
        job = store.enqueue_review(
            delivery_id=f"mixed-{index}",
            payload_sha256=str(index) * 64,
            repo="owner/repo",
            number=index + 1,
            head_sha=str(index) * 40,
            installation_id=3,
            prompt_version="v15",
        )
        comments = [
            {"path": "a.py", "line": i, "body": f"**[major/correctness] F{i}**"}
            for i in range(n_comments)
        ]
        if posted:
            store.save_review_result(
                job.job_id, f"m{index}", {"comments": comments}, state="ready"
            )
            store.mark_review_posted(job.job_id, f"m{index}", 42)
        else:
            store.save_review_result(
                job.job_id, f"m{index}", {"comments": comments}, state=state
            )
        return job

    _job(2, "posted", 2, posted=True)  # 2 posted findings count
    _job(3, "dry_run", 3)  # excluded
    _job(4, "ready", 4)  # excluded: not yet delivered
    _job(5, "blocked", 5)  # excluded

    metrics = DeliveryStore(
        tmp_path / "delivery.sqlite3", read_only=True
    ).review_metrics()
    assert metrics["posted_reviews"] == 1
    assert metrics["findings_total"] == 2
    assert metrics["findings_by_severity"]["major"] == 2
    repo_entry = metrics["repos"][0]
    assert repo_entry["findings_total"] == 2
    assert sum(d["findings"] for d in metrics["daily"]) == 2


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


def test_report_cli_memory_db_is_clean_error(capsys):
    """Regression #1945: the store rejects :memory: with ValueError;
    the CLI must print the clean ledger error and exit 1, not traceback."""
    assert report_mod.main(["--db", ":memory:"]) == 1
    err = capsys.readouterr().err
    assert "Error opening delivery ledger" in err
    assert "Traceback" not in err


def test_report_cli_empty_ledger_is_clean_error(tmp_path, capsys):
    """Regression #204: a 0-byte ledger is a clean exit-1 error, not a
    sqlite3.OperationalError traceback."""
    empty = tmp_path / "empty.sqlite3"
    empty.write_bytes(b"")
    assert report_mod.main(["--db", str(empty)]) == 1
    err = capsys.readouterr().err
    assert "Error reading delivery ledger" in err
    assert "Traceback" not in err


def test_report_cli_huge_since_days_is_clean_error(tmp_path, capsys):
    """Regression #1938: a 400-digit --since-days parsed fine but the
    float multiplication raised a raw OverflowError traceback; it must
    be rejected with a clean argparse error instead."""
    db_path = _seed(tmp_path)
    with pytest.raises(SystemExit) as exc:
        report_mod.main(["--db", str(db_path), "--since-days", "9" * 400])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--since-days" in err
    assert "Traceback" not in err


def test_report_rejects_empty_db_flag_420(capsys):
    """Regression #420: --db '' must error, not silently use the default."""
    with pytest.raises(SystemExit) as excinfo:
        report_mod.main(["--db", ""])
    assert excinfo.value.code == 2
    assert "--db must not be empty" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        report_mod.main(["--db", "   "])
    assert excinfo.value.code == 2


@pytest.mark.parametrize("raw", ["-1", "-365"])
def test_report_cli_negative_since_days_is_usage_error_680(tmp_path, capsys, raw):
    """Regression #680: --since-days < 0 must be rejected as a parser
    usage error (exit 2), not silently produce an empty future-dated
    report with exit 0 if the guard is deleted."""
    db_path = _seed(tmp_path)
    with pytest.raises(SystemExit) as exc:
        report_mod.main(["--db", str(db_path), "--since-days", raw])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--since-days must be >= 0" in err
    assert "Traceback" not in err


def test_report_cli_since_days_filter(tmp_path, capsys):
    db_path = _seed(tmp_path)
    assert report_mod.main(["--db", str(db_path), "--since-days", "10"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_jobs"] == 2


def test_report_csv_handles_non_ascii_repo_under_ascii_stdout_1578(monkeypatch):
    """Regression #1578: under an ASCII stdout the CSV arm crashed with
    UnicodeEncodeError mid-output on a non-ASCII repo name while the
    JSON arm escaped it. The CSV arm must escape unencodable chars."""
    import io

    metrics = {
        "repos": [
            {
                "repo": "café/repo",
                "jobs": 1,
                "completed": 1,
                "posted_reviews": 1,
                "findings_total": 0,
                "findings_by_severity": {
                    "blocker": 0,
                    "major": 0,
                    "minor": 0,
                    "nit": 0,
                    "unknown": 0,
                },
                "cost_usd": 0.0,
            }
        ]
    }

    class FakeStore:
        def __init__(self, *a, **k):
            pass

        def review_metrics(self, since=None):
            return metrics

    monkeypatch.setattr(report_mod, "DeliveryStore", FakeStore)
    buf = io.BytesIO()
    out = io.TextIOWrapper(buf, encoding="ascii", errors="strict", write_through=True)
    monkeypatch.setattr(report_mod.sys, "stdout", out)
    try:
        assert report_mod.main(["--db", "ignored.sqlite3", "--format", "csv"]) == 0
        out.flush()
    finally:
        out.detach()
    text = buf.getvalue().decode("ascii")
    assert "caf\\xe9/repo" in text


def test_reads_the_ledger_named_in_dotenv(tmp_path, monkeypatch, capsys):
    """The worker reads .env, so a ledger named there must be the one reported on."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REVIEW_DELIVERY_DB", raising=False)
    (tmp_path / ".env").write_text(
        "REVIEW_DELIVERY_DB=dotenv-ledger.sqlite3\n", encoding="utf-8"
    )

    assert report_mod.main([]) == 1
    assert "dotenv-ledger.sqlite3" in capsys.readouterr().err


def test_report_csv_restores_stdout_error_handler_2418(monkeypatch):
    """Regression #2418: the #1578 CSV arm reconfigured the process-wide
    sys.stdout error handler to backslashreplace and never restored it,
    so every later stdout write in the same process silently escaped
    unencodable characters instead of raising."""
    import io

    metrics = {
        "repos": [
            {
                "repo": "café/repo",
                "jobs": 1,
                "completed": 1,
                "posted_reviews": 1,
                "findings_total": 0,
                "findings_by_severity": {
                    "blocker": 0,
                    "major": 0,
                    "minor": 0,
                    "nit": 0,
                    "unknown": 0,
                },
                "cost_usd": 0.0,
            }
        ]
    }

    class FakeStore:
        def __init__(self, *a, **k):
            pass

        def review_metrics(self, since=None):
            return metrics

    monkeypatch.setattr(report_mod, "DeliveryStore", FakeStore)
    buf = io.BytesIO()
    out = io.TextIOWrapper(buf, encoding="ascii", errors="strict", write_through=True)
    monkeypatch.setattr(report_mod.sys, "stdout", out)
    try:
        assert report_mod.main(["--db", "ignored.sqlite3", "--format", "csv"]) == 0
        out.flush()
    finally:
        errors_after = out.errors
        out.detach()
    assert errors_after == "strict", errors_after
