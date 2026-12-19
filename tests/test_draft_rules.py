"""TDD for finding clusters + draft rule generation (issue #26)."""

import time

import pytest

from delivery.store import DeliveryStore
from engine.rules import parse_rule_file
from scripts import draft_rules
from scripts.draft_rules import draft_rule_text


def _posted_result(store, *, delivery, head, comments, posted=True):
    job = store.enqueue_review(
        delivery_id=delivery,
        payload_sha256="a" * 64,
        repo="owner/repo",
        number=17,
        head_sha=head,
        installation_id=3,
        prompt_version="v15",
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
        "path": "src/a.py",
        "line": line,
        "body": f"**[{severity}/correctness] {title}**\n\nbody",
    }


def _seed(tmp_path):
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _posted_result(
        store,
        delivery="d1",
        head="a" * 40,
        comments=[
            _comment(10, "major", "Missing null check"),
            _comment(20, "major", "Missing null check"),
            _comment(30, "minor", "One off"),
        ],
    )
    _posted_result(
        store,
        delivery="d2",
        head="b" * 40,
        comments=[
            _comment(44, "blocker", "Missing null check"),
        ],
    )
    # Never-posted findings must not form clusters (#26 posted-only).
    _posted_result(
        store,
        delivery="d3",
        head="c" * 40,
        posted=False,
        comments=[
            _comment(1, "major", "Missing null check"),
            _comment(2, "major", "Missing null check"),
            _comment(3, "major", "Missing null check"),
        ],
    )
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


def test_finding_clusters_parse_multiline_titles(tmp_path):
    """Regression #991: titles spanning lines must cluster; ]/** inside
    the title must not truncate it. (A ] inside the *category* is no
    longer seeded here: the reader cannot distinguish it from a ] in
    the title, so that half is fixed at the emitter — see
    test_build_inline_comments_strips_bracket_from_category.)"""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    bodies = [
        # multiline title (#991 core)
        "**[major/correctness] Title\nspanning lines**\n\nbody",
        "**[major/correctness] Title\nspanning lines**\n\nbody",
        # ] inside the title must not truncate it
        "**[major/correctness] Guard items[0] access**\n\nbody",
        "**[major/correctness] Guard items[0] access**\n\nbody",
        # ** inside the title must not truncate it
        "**[major/correctness] Forwarding **kwargs drops timeout**\n\nbody",
        "**[major/correctness] Forwarding **kwargs drops timeout**\n\nbody",
        # ** later in the body must not be taken as the title close
        "**[major/correctness] Missing null check**\n\nSee arr[0] and **this**",
        "**[major/correctness] Missing null check**\n\nSee arr[0] and **this**",
    ]
    comments = [
        {"path": "src/a.py", "line": i + 1, "body": body}
        for i, body in enumerate(bodies)
    ]
    _posted_result(store, delivery="m1", head="d" * 40, comments=comments)
    db_path = tmp_path / "delivery.sqlite3"
    clusters = DeliveryStore(db_path, read_only=True).finding_clusters(
        repo="owner/repo", min_occurrences=2
    )
    by_title = {c["title"]: c for c in clusters}
    assert set(by_title) == {
        "Title\nspanning lines",
        "Guard items[0] access",
        "Forwarding **kwargs drops timeout",
        "Missing null check",
    }
    assert all(c["occurrences"] == 2 for c in clusters)


def test_finding_clusters_rejects_bool_and_negative_lines(tmp_path):
    """Regression #993: bool/negative lines must not reach draft text."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    for i, (delivery, line) in enumerate(
        [
            ("b1", 44),
            ("b2", True),
            ("n1", -5),
            ("n2", 7),
        ]
    ):
        path = "src/bool.py" if delivery.startswith("b") else "src/neg.py"
        _posted_result(
            store,
            delivery=delivery,
            head=chr(97 + i) * 40,
            comments=[
                {
                    "path": path,
                    "line": line,
                    "body": "**[major/correctness] Missing null check**\n\nbody",
                }
            ],
        )
    store2 = DeliveryStore(tmp_path / "delivery.sqlite3", read_only=True)
    clusters = {
        c["path"]: c
        for c in store2.finding_clusters(repo="owner/repo", min_occurrences=1)
    }
    # bool.py cluster: initial True must not seed last_line=True; the later
    # valid-update path also rejects it, but first-seen 44 (b1) is older...
    assert clusters["src/bool.py"]["last_line"] in (0, 44)
    assert clusters["src/bool.py"]["last_line"] is not True
    assert clusters["src/neg.py"]["last_line"] == 7


def test_draft_rules_cli_writes_draft_files(tmp_path, capsys):
    db_path = _seed(tmp_path)
    out_dir = tmp_path / "drafts"
    rc = draft_rules.main(
        [
            "--db",
            str(db_path),
            "--repo",
            "owner/repo",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    files = sorted(out_dir.glob("*.md"))
    assert len(files) == 1
    text = files[0].read_text()
    assert 'paths:\n  - "src/a.py"' in text
    assert "severity: major" in text
    assert "Never auto-enabled" in text
    assert str(files[0]) in capsys.readouterr().out


def test_draft_rules_cli_limit_truncation_is_reported(tmp_path, capsys):
    db_path = _seed(tmp_path)
    out_dir = tmp_path / "drafts"
    # --limit 0 is invalid; --limit 1 with 1 qualifying cluster is exact,
    # so use min-occurrences 1 (3 clusters qualify) truncated to 1.
    rc = draft_rules.main(
        [
            "--db",
            str(db_path),
            "--repo",
            "owner/repo",
            "--min-occurrences",
            "1",
            "--limit",
            "1",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert len(list(out_dir.glob("*.md"))) == 1
    assert "more qualifying clusters omitted" in capsys.readouterr().err


def test_draft_rules_cli_missing_db_is_clean_error(tmp_path, capsys):
    assert draft_rules.main(["--db", str(tmp_path / "nope.sqlite3")]) == 1
    assert "Error opening delivery ledger" in capsys.readouterr().err


def test_draft_rules_cli_memory_db_is_clean_error(capsys):
    """Regression #1945: the store rejects :memory: with ValueError;
    the CLI must print the clean ledger error and exit 1, not traceback."""
    assert draft_rules.main(["--db", ":memory:"]) == 1
    err = capsys.readouterr().err
    assert "Error opening delivery ledger" in err
    assert "Traceback" not in err


def test_draft_rules_cli_empty_ledger_is_clean_error(tmp_path, capsys):
    """Regression #204: a 0-byte ledger is a clean exit-1 error, not a
    sqlite3.OperationalError traceback."""
    empty = tmp_path / "empty.sqlite3"
    empty.write_bytes(b"")
    assert draft_rules.main(["--db", str(empty)]) == 1
    err = capsys.readouterr().err
    assert "Error reading delivery ledger" in err
    assert "Traceback" not in err


def test_draft_rules_cli_out_dir_file_is_clean_error(tmp_path, capsys):
    """Regression #204: --out-dir pointing at an existing file is a
    clean exit-1 error, not a FileExistsError traceback."""
    db_path = _seed(tmp_path)
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    assert (
        draft_rules.main(
            [
                "--db",
                str(db_path),
                "--repo",
                "owner/repo",
                "--out-dir",
                str(blocker),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "Error creating output directory" in err
    assert "Traceback" not in err


@pytest.mark.parametrize(
    "path",
    [
        "app/users/[id]/page.tsx",
        "src/café.py",
        "a*b?.py",
        'a"b.py',
        "a\\b.py",
        "a\tb.py",
    ],
)
def test_drafted_rule_applies_to_the_file_it_was_drafted_from(path):
    text = draft_rule_text(
        {
            "repo": "owner/repo",
            "path": path,
            "title": "t",
            "severity": "major",
            "occurrences": 3,
            "reviews": 3,
            "last_line": 1,
        }
    )

    assert parse_rule_file("draft.md", text).applies_to(path)


def test_reads_the_ledger_named_in_dotenv(tmp_path, monkeypatch, capsys):
    """scripts.draft_rules must read .env like the worker does (#1232)."""
    from scripts import draft_rules as draft_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REVIEW_DELIVERY_DB", raising=False)
    (tmp_path / ".env").write_text(
        "REVIEW_DELIVERY_DB=dotenv-ledger.sqlite3\n", encoding="utf-8"
    )

    assert draft_mod.main([]) == 1
    assert "dotenv-ledger.sqlite3" in capsys.readouterr().err


def test_draft_rules_survive_lone_surrogates(tmp_path):
    """Regression #2188: a lone surrogate in the stored path/title must
    not crash _slug's digest encode or the UTF-8 draft write."""
    cluster = {
        "repo": "owner/repo",
        "path": "a\ud800.py",
        "title": "bad \ud800 title",
        "severity": "minor",
        "occurrences": 3,
        "reviews": 2,
        "last_line": 1,
    }
    target = tmp_path / draft_rules._slug(cluster)
    target.write_text(draft_rule_text(cluster), encoding="utf-8")
    text = target.read_text(encoding="utf-8")
    assert "\ud800" not in text
    assert "bad" in text and "a" in text


def test_draft_rules_refuses_same_run_slug_collision_and_uses_long_digest_1430(
    tmp_path, capsys, monkeypatch
):
    """Regression #1430: an 8-hex slug collision silently overwrote an
    earlier draft in the same run while reporting 'wrote 2'. Digests are
    now 16 hex, and a same-run collision refuses with exit 1 instead of
    losing a cluster."""
    a = {"repo": "owner/repo", "path": "src/a.py", "title": "Missing null check"}
    b = {"repo": "owner/repo", "path": "src/b.py", "title": "Missing null check"}
    assert len(draft_rules._slug(a).split("-")[-1].removesuffix(".md")) == 16
    assert draft_rules._slug(a) != draft_rules._slug(b)
    db_path = _seed(tmp_path)
    out_dir = tmp_path / "drafts"
    # Two qualifying clusters (min-occurrences 1), forced to one slug.
    monkeypatch.setattr(draft_rules, "_slug", lambda cluster: "same-slug.md")
    rc = draft_rules.main(
        [
            "--db",
            str(db_path),
            "--repo",
            "owner/repo",
            "--min-occurrences",
            "1",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 1
    assert "collision" in capsys.readouterr().err
    assert len(list(out_dir.glob("*.md"))) == 1


def test_draft_rule_text_cannot_be_broken_out_of_frontmatter_1299():
    """Regression #1299: a crafted finding title or severity containing
    newlines / frontmatter delimiters must not add a second paths: line
    that rewrites the drafted rule's scope, and repo/path stay on one
    line in the body."""
    cluster = {
        "repo": "owner/repo\n---\npaths: [**/*.py]",
        "path": "src/a.py",
        "title": "t\n---\npaths: [**/*.py]",
        "severity": "major\npaths: [**/*.py]",
        "occurrences": 3,
        "reviews": 3,
        "last_line": 1,
    }
    text = draft_rule_text(cluster)
    rule = parse_rule_file("draft.md", text)
    assert rule.paths == ("src/a.py",)
    assert rule.severity == "major"
    # Frontmatter is exactly the generated delimiters: the injected
    # path list never became a second frontmatter key.
    frontmatter = text.split("---\n")[1]
    assert frontmatter.count("paths:") == 1
    assert "paths: [" not in frontmatter
    assert frontmatter.count("severity:") == 1
    # Body fields are collapsed to one line each.
    body = text.split("---\n", 2)[2]
    assert "\n---\n" not in body
    assert "**t --- paths: [**/*.py]**" in body
    assert "owner/repo --- paths: [**/*.py] reviews" in body


def test_draft_rule_text_collapses_newlines_in_body_path_and_repo_1299():
    """A newline in repo/path cannot break the generated body layout."""
    text = draft_rule_text(
        {
            "repo": "owner/\nrepo",
            "path": "src/a.py\n---\npaths: [**]",
            "title": "t",
            "severity": "minor",
            "occurrences": 3,
            "reviews": 3,
            "last_line": 1,
        }
    )
    rule = parse_rule_file("draft.md", text)
    assert rule.applies_to("src/a.py --- paths: [**]")
    body = text.split("---\n", 2)[2]
    assert "owner/ repo reviews" in body
    assert "`src/a.py --- paths: [**]:1`" in body


def test_draft_rule_text_rejects_unknown_severity_1299():
    """An unrecognised severity is dropped from frontmatter instead of
    being interpolated verbatim."""
    text = draft_rule_text(
        {
            "repo": "owner/repo",
            "path": "a.py",
            "title": "t",
            "severity": "critical\npaths: [**]",
            "occurrences": 3,
            "reviews": 3,
            "last_line": 1,
        }
    )
    rule = parse_rule_file("draft.md", text)
    assert rule.severity is None
    assert rule.paths == ("a.py",)
