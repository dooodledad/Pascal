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


def test_finding_clusters_skips_wrong_shape_comments_rows_802(tmp_path):
    """Regression #802: a valid-JSON result whose comments field (or one
    entry in it) has the wrong shape must be skipped like a truncated-JSON
    row, not crash finding_clusters with TypeError/AttributeError.
    Mutation-verified: deleting either shape guard makes this raise."""
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _posted_result(store, delivery="d-int", head="a" * 40, comments=123)
    _posted_result(store, delivery="d-list", head="b" * 40, comments=[123, "x"])
    _posted_result(store, delivery="d-str", head="c" * 40, comments="nope")

    reader = DeliveryStore(tmp_path / "delivery.sqlite3", read_only=True)
    assert reader.finding_clusters(repo="owner/repo", min_occurrences=1) == []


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


def test_slug_digest_distinguishes_same_title_clusters_647():
    """Regression #647: same-title clusters in different paths/repos must
    get distinct draft filenames (the digest suffix is the only
    differentiator), and the same cluster must slug stably.
    Mutation-verified: dropping the digest suffix collapses all three
    filenames to the same name.

    The suffix is 16 hex chars, not the 8 the issue text quotes: #1430
    widened it (32 bits collided on legal paths/titles), so the regex
    below pins the current implementation width."""
    import re

    cluster = {
        "repo": "owner/repo",
        "path": "src/a.py",
        "title": "Missing null check",
        "severity": "major",
        "occurrences": 3,
        "reviews": 2,
        "last_line": 1,
    }
    a = draft_rules._slug(cluster)
    other_path = draft_rules._slug({**cluster, "path": "src/b.py"})
    other_repo = draft_rules._slug({**cluster, "repo": "other/repo"})

    assert len({a, other_path, other_repo}) == 3
    assert draft_rules._slug(dict(cluster)) == a
    assert re.fullmatch(r"missing-null-check-[0-9a-f]{16}\.md", a)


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


@pytest.mark.parametrize(
    ("flag", "raw", "message"),
    [
        ("--limit", "0", "--limit must be >= 1"),
        ("--limit", "-1", "--limit must be >= 1"),
        ("--min-occurrences", "0", "--min-occurrences must be >= 1"),
        ("--min-occurrences", "-2", "--min-occurrences must be >= 1"),
    ],
)
def test_draft_rules_cli_rejects_nonpositive_bounds_680(
    tmp_path, capsys, flag, raw, message
):
    """Regression #680: --limit < 1 and --min-occurrences < 1 must be
    parser usage errors (exit 2), not silently write zero drafts and
    exit 0 with a misleading 'raise --limit' summary if the guards are
    deleted."""
    db_path = _seed(tmp_path)
    out_dir = tmp_path / "drafts"
    with pytest.raises(SystemExit) as exc:
        draft_rules.main(["--db", str(db_path), flag, raw, "--out-dir", str(out_dir)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert message in err
    assert "Traceback" not in err
    assert not out_dir.exists()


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


@pytest.mark.parametrize("blank", ["", "   "])
def test_draft_rules_cli_blank_out_dir_is_parser_error_573(blank, capsys):
    """Regression #573: an explicitly empty/whitespace --out-dir must be
    rejected with a parser error, not resolve to Path('.') and write
    draft files into the CWD. Mutation-verified: dropping the blank
    check lets it proceed into the ledger-open path instead of exiting
    2 from argparse."""
    with pytest.raises(SystemExit) as exc:
        draft_rules.main(["--db", "unused.sqlite3", "--out-dir", blank])
    assert exc.value.code == 2
    assert "--out-dir" in capsys.readouterr().err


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


def test_draft_rules_rejects_empty_db_flag_420(capsys):
    """Regression #420: --db '' must error, not silently use the default."""
    with pytest.raises(SystemExit) as excinfo:
        draft_rules.main(["--db", ""])
    assert excinfo.value.code == 2
    assert "--db must not be empty" in capsys.readouterr().err


def test_worker_and_store_share_finding_title_parser_1263(tmp_path):
    """Regression #1263: worker._parsed_title and store.finding_clusters
    must agree on the multiline/invalid header table from the issue."""
    from delivery.worker import _parsed_title

    bodies = [
        "**[major/c] l1\nl2**\n\nbody",
        "**[major/c] a\n\nb**\n\nbody",
        "**[minor] T**\n\nbody",
        "**[major/c] T** trailing\n\nbody",
    ]
    store = DeliveryStore(tmp_path / "delivery.sqlite3")
    _posted_result(
        store,
        delivery="d-parity",
        head="c" * 40,
        comments=[
            {"path": f"src/{i}.py", "line": 1, "body": body}
            for i, body in enumerate(bodies)
        ],
    )
    clusters = DeliveryStore(
        tmp_path / "delivery.sqlite3", read_only=True
    ).finding_clusters(repo="owner/repo", min_occurrences=1)
    by_path = {c["path"]: c for c in clusters}
    # Multiline title parses identically in both readers.
    assert by_path["src/0.py"]["title"] == "l1\nl2"
    assert _parsed_title({"body": bodies[0]}) == "l1\nl2"
    # Shapes the store rejects must not manufacture a title in the worker.
    for i in (1, 2, 3):
        assert f"src/{i}.py" not in by_path
        assert _parsed_title({"body": bodies[i]}) == ""
    # Non-header comment bodies keep the first-line fallback.
    assert _parsed_title({"body": "plain first line\nrest"}) == "plain first line"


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

    from engine.rules import rules_for_files

    rule = parse_rule_file("draft.md", text)
    assert rules_for_files([rule], [{"path": path}]) == [rule]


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
    assert rule._matches_normcased("src/a.py --- paths: [**]")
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


def test_draft_rules_cli_preserves_existing_hand_edited_draft_unless_force_208(
    tmp_path, capsys
):
    """Regression #208: re-running draft_rules unconditionally overwrote
    a draft a human had edited. Existing files are skipped by default
    (with a notice) and only --force overwrites them."""
    db_path = _seed(tmp_path)
    out_dir = tmp_path / "drafts"
    base = [
        "--db",
        str(db_path),
        "--repo",
        "owner/repo",
        "--out-dir",
        str(out_dir),
    ]
    assert draft_rules.main(base) == 0
    files = list(out_dir.glob("*.md"))
    assert len(files) == 1
    hand_edited = '--- paths: ["src/a.py"] ---\n# my careful edit\n'
    files[0].write_text(hand_edited, encoding="utf-8")
    capsys.readouterr()

    assert draft_rules.main(base) == 0
    captured = capsys.readouterr()
    assert files[0].read_text(encoding="utf-8") == hand_edited
    assert "skipped" in captured.err and "--force" in captured.err
    assert "wrote 0 draft rule(s)" in captured.err

    assert draft_rules.main(base + ["--force"]) == 0
    regenerated = files[0].read_text(encoding="utf-8")
    assert regenerated != hand_edited
    assert "Never auto-enabled" in regenerated
    assert "wrote 1 draft rule(s)" in capsys.readouterr().err


def test_draft_rules_outputs_are_private_536(tmp_path, monkeypatch, capsys):
    """Regression #536: draft files (PR-derived finding titles/paths)
    were written 0644 in a 0755 dir even after ledger hardening. The
    output dir must be 0700 and every draft 0600, independent of umask."""
    import os
    import stat

    db_path = _seed(tmp_path)
    out_dir = tmp_path / "drafts"
    old_umask = os.umask(0o022)
    try:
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
    finally:
        os.umask(old_umask)
    assert rc == 0
    files = sorted(out_dir.glob("*.md"))
    assert len(files) == 1
    assert stat.S_IMODE(out_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
    capsys.readouterr()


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


def test_draft_rules_refuses_symlink_escape_from_out_dir_316(
    tmp_path, capsys, monkeypatch
):
    """Regression #316: a pre-planted symlink in the output dir made
    target.write_text follow it and overwrite a file outside --out-dir.
    Resolve the target against the resolved out-dir and skip+warn when
    containment fails."""
    db_path = _seed(tmp_path)
    out_dir = tmp_path / "drafts"
    out_dir.mkdir()
    victim_dir = tmp_path / "victim"
    victim_dir.mkdir()
    victim = victim_dir / "important.md"
    victim.write_text("ORIGINAL")
    monkeypatch.setattr(draft_rules, "_slug", lambda cluster: "evil.md")
    (out_dir / "evil.md").symlink_to(victim)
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
    assert victim.read_text() == "ORIGINAL"
    err = capsys.readouterr().err
    assert "skipp" in err.lower() or "symlink" in err.lower()
    assert "evil.md" in err


def test_finding_clusters_tolerates_corrupt_created_at_1387(tmp_path):
    """Regression #1387: a posted job with a TEXT created_at crashed the
    >= comparison with raw TypeError and could leak a text last_seen."""
    import sqlite3

    db_path = _seed(tmp_path)
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT job_id, created_at FROM review_jobs WHERE created_at IS NOT NULL "
        "ORDER BY created_at"
    ).fetchall()
    # Corrupt all but the newest row's timestamp with garbage text.
    for job_id, _ in rows[:-1]:
        conn.execute(
            "UPDATE review_jobs SET created_at = 'garbage' WHERE job_id = ?",
            (job_id,),
        )
    conn.commit()
    conn.close()
    store = DeliveryStore(db_path, read_only=True)
    clusters = store.finding_clusters(repo="owner/repo", min_occurrences=3)
    assert len(clusters) == 1
    assert isinstance(clusters[0]["last_seen"], float)
    assert clusters[0]["occurrences"] == 3


def test_draft_rules_cli_unicode_output_under_ascii_stdout_1487(tmp_path, monkeypatch):
    """Regression #1487: printing a Unicode --out-dir path crashed
    UnicodeEncodeError mid-run under an ascii stdout locale."""
    import io
    import sys

    db_path = _seed(tmp_path)
    out_dir = tmp_path / "café-drafts"
    buf = io.BytesIO()
    fake = io.TextIOWrapper(buf, encoding="ascii", errors="strict")
    monkeypatch.setattr(sys, "stdout", fake)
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
    fake.flush()
    assert rc == 0
    assert len(list(out_dir.glob("*.md"))) == 1
    assert "café-drafts" in buf.getvalue().decode("utf-8")
