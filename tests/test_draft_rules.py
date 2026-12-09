"""TDD for finding clusters + draft rule generation (issue #26)."""
import time

from delivery.store import DeliveryStore
from scripts import draft_rules


def _posted_result(store, *, delivery, head, comments, posted=True):
    job = store.enqueue_review(
        delivery_id=delivery, payload_sha256="a" * 64, repo="owner/repo",
        number=17, head_sha=head, installation_id=3, prompt_version="v15",
        received_at=time.time(),
    )
    state = "ready" if posted else "dry_run"
    store.save_review_result(
        job.job_id, f"marker-{delivery}", {"comments": comments}, state=state
    )
    if posted:
        store.mark_review_posted(job.job_id, f"marker-{delivery}", 42)
    return job


def _comment(line, severity, title):
    return {
        "path": "src/a.py", "line": line,
        "body": f"**[{severity}/correctness] {title}**\n\nbody",
    }


def _seed(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _posted_result(store, delivery="d1", head="a" * 40, comments=[
        _comment(10, "major", "Missing null check"),
        _comment(20, "major", "Missing null check"),
        _comment(30, "minor", "One off"),
    ])
    _posted_result(store, delivery="d2", head="b" * 40, comments=[
        _comment(44, "blocker", "Missing null check"),
    ])
    # Never-posted findings must not form clusters (#26 posted-only).
    _posted_result(store, delivery="d3", head="c" * 40, posted=False, comments=[
        _comment(1, "major", "Missing null check"),
        _comment(2, "major", "Missing null check"),
        _comment(3, "major", "Missing null check"),
    ])
    return tmp_path / "delivery.sqlite3"


def test_finding_clusters_group_posted_repeats(tmp_path):
    db_path = _seed(tmp_path)
    store = DeliveryStore(db_path, read_only=True)
    clusters = store.finding_clusters(repo="owner/repo", min_occurrences=3)
    assert len(clusters) == 1
    cluster = clusters[0]
    assert cluster["path"] == "src/a.py"
    assert cluster["title"] == "Missing null check"
    assert cluster["occurrences"] == 3  # dry-run copies excluded
    assert cluster["reviews"] == 2
    assert cluster["severity"] == "major"  # modal (2 major vs 1 blocker)
    assert cluster["last_line"] == 44


def test_finding_clusters_threshold_and_repo_filter(tmp_path):
    db_path = _seed(tmp_path)
    store = DeliveryStore(db_path, read_only=True)
    assert store.finding_clusters(repo="owner/repo", min_occurrences=4) == []
    assert store.finding_clusters(repo="other/repo", min_occurrences=1) == []


def test_draft_rules_cli_writes_draft_files(tmp_path, capsys):
    db_path = _seed(tmp_path)
    out_dir = tmp_path / "drafts"
    rc = draft_rules.main([
        "--db", str(db_path), "--repo", "owner/repo", "--out-dir", str(out_dir),
    ])
    assert rc == 0
    files = sorted(out_dir.glob("*.md"))
    assert len(files) == 1
    text = files[0].read_text()
    assert 'paths: ["src/a.py"]' in text
    assert "severity: major" in text
    assert "Never auto-enabled" in text
    assert str(files[0]) in capsys.readouterr().out


def test_draft_rules_cli_limit_truncation_is_reported(tmp_path, capsys):
    db_path = _seed(tmp_path)
    out_dir = tmp_path / "drafts"
    # --limit 0 is invalid; --limit 1 with 1 qualifying cluster is exact,
    # so use min-occurrences 1 (3 clusters qualify) truncated to 1.
    rc = draft_rules.main([
        "--db", str(db_path), "--repo", "owner/repo",
        "--min-occurrences", "1", "--limit", "1", "--out-dir", str(out_dir),
    ])
    assert rc == 0
    assert len(list(out_dir.glob("*.md"))) == 1
    assert "more qualifying clusters omitted" in capsys.readouterr().err


def test_draft_rules_cli_missing_db_is_clean_error(tmp_path, capsys):
    assert draft_rules.main(["--db", str(tmp_path / "nope.sqlite3")]) == 1
    assert "Error opening delivery ledger" in capsys.readouterr().err
