from engine.schema import Comment

from delivery.review_payload import build_inline_comments, changed_right_lines


def _comment(path="src/a.py", line=2, title="Finding", body="Failure mode."):
    return Comment(
        path=path,
        line=line,
        severity="major",
        category="correctness",
        title=title,
        body=body,
        confidence=0.9,
    )


def test_changed_right_lines_tracks_additions_across_hunks():
    patch = (
        "@@ -1,3 +1,4 @@\n"
        " context-1\n"
        "-removed-2\n"
        "+added-2\n"
        " context-3\n"
        "+added-4\n"
        "@@ -10 +11,2 @@\n"
        "-old-10\n"
        "+added-11\n"
        "+added-12\n"
    )

    assert changed_right_lines(patch) == {2, 4, 11, 12}


def test_build_inline_comments_posts_only_added_lines_and_known_files():
    files = [
        {
            "filename": "src/a.py",
            "patch": "@@ -1,2 +1,3 @@\n context\n+added\n old",
        }
    ]
    valid, rejected = build_inline_comments(
        [
            _comment(line=2),
            _comment(line=1, title="Context line"),
            _comment(path="src/missing.py", title="Unknown file"),
            _comment(line=0, title="Unknown line"),
        ],
        files,
    )

    assert valid == [
        {
            "path": "src/a.py",
            "line": 2,
            "side": "RIGHT",
            "body": "**[major/correctness] Finding**\n\nFailure mode.",
        }
    ]
    assert [item["reason"] for item in rejected] == [
        "line_not_added",
        "file_not_changed",
        "line_not_added",
    ]


def test_empty_body_omits_details_paragraph_and_title_line_still_parses():
    """#635: an empty/whitespace-only model body must not leave a
    trailing blank paragraph; the bold title stays on line 1 so the
    worker's _parsed_title/_finding_identity contract (#581) holds."""
    from delivery.worker import _parsed_title

    files = [{"filename": "src/a.py", "patch": "@@ -1 +1,2 @@\n+added\n+second"}]
    valid, _ = build_inline_comments(
        [_comment(line=1, body="  \n  "), _comment(line=2, body="  Real text.  ")],
        files,
    )
    assert valid[0]["body"] == "**[major/correctness] Finding**"
    assert _parsed_title(valid[0]) == "Finding"
    assert valid[1]["body"] == "**[major/correctness] Finding**\n\nReal text."


def test_malformed_hunk_cannot_authorize_a_comment_line():
    files = [{"filename": "src/a.py", "patch": "not a unified diff"}]
    valid, rejected = build_inline_comments([_comment()], files)
    assert valid == []
    assert rejected == [{"title": "Finding", "reason": "line_not_added"}]


def test_suggestion_emitted_as_suggestion_block():
    from engine.schema import Comment

    files = [{"filename": "src/a.py", "patch": "@@ -1,2 +1,3 @@\n context\n+added\n old"}]
    c = Comment(
        path="src/a.py", line=2, severity="major", category="correctness",
        title="T", body="B", confidence=0.9, suggestion="fixed = True",
    )
    valid, rejected = build_inline_comments([c], files)
    assert valid[0]["body"].endswith("\n\n```suggestion\nfixed = True\n```")


def test_no_suggestion_block_when_suggestion_empty():
    files = [{"filename": "src/a.py", "patch": "@@ -1,2 +1,3 @@\n context\n+added\n old"}]
    valid, _ = build_inline_comments([_comment(line=2)], files)
    assert "```suggestion" not in valid[0]["body"]


def test_build_inline_comments_drops_fence_bearing_suggestion():
    """Regression #609: the payload emitter appended suggestions
    verbatim inside a ```suggestion block. A suggestion containing
    ``` breaks out of the GitHub suggestion block — the rest posts
    as raw comment text (model-text injection into the PR body) and
    a second unclosed block opens. The emitter is the acknowledged
    trust boundary (to_comment guards its own producer only), so it
    must enforce the same contract itself: drop fence-bearing or
    over-500-char suggestions entirely."""
    def _c(suggestion):
        return Comment(
            path="a.py", line=_c.line, severity="major", category="correctness",
            title="Finding", body="Failure mode.", confidence=0.9,
            suggestion=suggestion,
        )
    evil = "x=1\n```\nINJECTED\n```suggestion\nattacker=1"
    _c.line = 1
    comments = [_c(evil)]
    _c.line = 2
    comments.append(_c("y" * 501))
    _c.line = 3
    comments.append(_c("clean = 1"))
    files = [{"filename": "a.py", "patch": "@@ -1 +1,3 @@\n+one\n+two\n+three"}]
    valid, _rejected = build_inline_comments(comments, files)
    bodies = [c["body"] for c in valid]
    assert "INJECTED" not in bodies[0] and "attacker" not in bodies[0]
    assert "```suggestion" not in bodies[0]
    assert "```suggestion" not in bodies[1]
    assert "```suggestion\nclean = 1\n```" in bodies[2]
