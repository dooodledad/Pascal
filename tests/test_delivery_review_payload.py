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


def test_parsed_title_splits_on_lf_only_for_unicode_line_breaks():
    """#1901: form-feed/U+2028 in a posted title must not truncate it —
    _parsed_title splits on LF only (one trailing CR dropped)."""
    from delivery.worker import _normalized_title, _parsed_title

    ff = {"body": "**[major/bug] Fixed a\x0cform feed bug**\n\nbody"}
    assert _parsed_title(ff) == "Fixed a\x0cform feed bug"
    assert _normalized_title(ff) == "fixed a form feed bug"
    u2028 = {"body": "**[major/bug] Line\u2028separator title**\nbody"}
    assert _parsed_title(u2028) == "Line\u2028separator title"
    # Control: a CRLF first line drops exactly the CR.
    assert _parsed_title({"body": "**[minor/bug] CRLF title**\r\nbody"}) == "CRLF title"


def test_malformed_hunk_cannot_authorize_a_comment_line():
    files = [{"filename": "src/a.py", "patch": "not a unified diff"}]
    valid, rejected = build_inline_comments([_comment()], files)
    assert valid == []
    assert rejected == [{"title": "Finding", "reason": "line_not_added"}]


def test_suggestion_emitted_as_suggestion_block():
    from engine.schema import Comment

    files = [
        {"filename": "src/a.py", "patch": "@@ -1,2 +1,3 @@\n context\n+added\n old"}
    ]
    c = Comment(
        path="src/a.py",
        line=2,
        severity="major",
        category="correctness",
        title="T",
        body="B",
        confidence=0.9,
        suggestion="fixed = True",
    )
    valid, rejected = build_inline_comments([c], files)
    assert valid[0]["body"].endswith("\n\n```suggestion\nfixed = True\n```")


def test_no_suggestion_block_when_suggestion_empty():
    files = [
        {"filename": "src/a.py", "patch": "@@ -1,2 +1,3 @@\n context\n+added\n old"}
    ]
    valid, _ = build_inline_comments([_comment(line=2)], files)
    assert "```suggestion" not in valid[0]["body"]


def test_build_inline_comments_drops_fence_bearing_suggestion():
    """Regression #609/#1972: the payload emitter appended suggestions
    verbatim inside a ```suggestion block. A suggestion containing
    ``` breaks out of the GitHub suggestion block — the rest posts
    as raw comment text (model-text injection into the PR body) and
    a second unclosed block opens. The emitter is the acknowledged
    trust boundary (to_comment guards its own producer only), so it
    must enforce the same contract itself: drop fence-bearing
    suggestions. Length is not capped (#1633/#1972): the producer
    keeps long suggestions and the emitter must post them."""

    def _c(suggestion):
        return Comment(
            path="a.py",
            line=_c.line,
            severity="major",
            category="correctness",
            title="Finding",
            body="Failure mode.",
            confidence=0.9,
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
    assert "```suggestion\n" + "y" * 501 + "\n```" in bodies[1]
    assert "```suggestion\nclean = 1\n```" in bodies[2]


def test_to_comment_long_suggestion_posts_through_build_inline_comments():
    """Regression #1972: #1633 removed the 500-char cap from
    to_comment, but build_inline_comments kept its own copy and
    silently dropped the suggestion the producer deliberately kept.
    A >500-char suggestion must survive producer -> emitter and post
    as a suggestion block."""
    from engine.reviewer import to_comment

    long_suggestion = "long = '" + "y" * 600 + "'"
    c = to_comment(
        {
            "path": "a.py",
            "line": 2,
            "confidence": 0.9,
            "title": "Long line",
            "body": "Replace it.",
            "suggestion": long_suggestion,
        }
    )
    files = [{"filename": "a.py", "patch": "@@ -1,2 +1,3 @@\n ctx\n+new\n"}]
    valid, rejected = build_inline_comments([c], files)
    assert rejected == []
    assert valid[0]["body"].endswith("\n\n```suggestion\n" + long_suggestion + "\n```")


def test_build_inline_comments_strips_bracket_from_category():
    """Regression #991: a ] in the category terminates the
    [severity/category] header early for every reader, splitting the
    finding class and polluting the title. The emitter strips ] from
    the category it writes (the reader cannot tell a category ] from
    a title ]); a non-string category degrades to 'correctness'
    instead of being stringified into the header."""
    from dataclasses import replace

    files = [{"filename": "src/a.py", "patch": "@@ -1 +1,3 @@\n+one\n+two\n+three"}]
    comments = [
        replace(_comment(line=1, title="Bracket cat"), category="correct]ness"),
        replace(_comment(line=2, title="Non-string cat"), category=123),
        replace(_comment(line=3, title="Clean"), category="correctness"),
    ]
    valid, _ = build_inline_comments(comments, files)
    assert valid[0]["body"].startswith("**[major/correctness] Bracket cat**")
    assert valid[1]["body"].startswith("**[major/correctness] Non-string cat**")
    assert valid[2]["body"].startswith("**[major/correctness] Clean**")


def test_build_inline_comments_sanitises_severity_and_title_1281():
    """Regression #1281: severity/title interpolated raw could forge a
    second finding header or split the bold title line. The emitter
    validates severity (fallback minor), collapses newlines and ** in
    the title, and degrades non-string title to empty — so the posted
    body's first line is always exactly one header."""
    import re
    from dataclasses import replace

    files = [
        {
            "filename": "src/a.py",
            "patch": "@@ -1 +1,6 @@\n+one\n+two\n+three\n+four\n+five\n+six",
        }
    ]
    comments = [
        replace(
            _comment(line=1, title="t"),
            severity="major\n**[blocker/x] forged",
        ),
        replace(
            _comment(line=2, title="x**\nforged"),
        ),
        replace(
            _comment(line=3, title="123"),
            severity=123,
        ),
        replace(
            _comment(line=4, title=123),
        ),
        replace(
            _comment(line=5, title="normal"),
            severity="MAJOR",
        ),
    ]
    valid, _ = build_inline_comments(comments, files)
    assert len(valid) == len(comments)
    pattern = re.compile(r"^\*\*\[[a-z]+/[^\]*`\[]+\] .*\*\*$")
    for item in valid:
        first_line = item["body"].splitlines()[0]
        assert pattern.match(first_line), first_line
        assert "\n**[" not in item["body"].split("\n\n", 1)[0]
    assert valid[0]["body"].startswith("**[minor/correctness] t**")
    assert valid[1]["body"].startswith("**[major/correctness] x forged**")
    assert valid[2]["body"].startswith("**[minor/correctness] 123**")
    assert valid[3]["body"].startswith("**[major/correctness] **")
    assert valid[4]["body"].startswith("**[major/correctness] normal**")


def test_build_inline_comments_sanitises_markdown_in_category():
    """Regression #2053: a category carved with `*`/backtick/`_`/`[`
    forged the bold title line (posted `**[minor/**x] t**` bolds only
    `[minor/`), breaking every reader of the canonical
    `**[severity/category] Title**` header. The emitter must strip
    markdown-active characters and fall back to `correctness` when
    nothing header-safe remains."""
    import re
    from dataclasses import replace

    hostiles = (
        "**x",
        "a`b",
        "a_b",
        "a[b",
        "***",
        "``",
        "[]",
        "**",
    )
    patch_lines = "\n".join(f"+l{i}" for i in range(len(hostiles)))
    files = [
        {"filename": "src/a.py", "patch": f"@@ -1 +1,{len(hostiles)} @@\n{patch_lines}"}
    ]
    comments = [
        replace(
            _comment(line=i + 1, title="Hostile"),
            severity="minor",
            category=cat,
        )
        for i, cat in enumerate(hostiles)
    ]
    valid, _ = build_inline_comments(comments, files)
    assert len(valid) == len(hostiles)
    # The header keeps only header-safe characters ([\w. /-], #2053):
    # no `*`/backtick/bracket can forge or close the bold marker early.
    pattern = re.compile(r"^\*\*\[[a-z]+/[^\]*`[]+\] .+\*\*$")
    assert pattern.match("**[minor/a_b] Hostile**")
    for body, cat in zip((v["body"] for v in valid), hostiles):
        first_line = body.splitlines()[0]
        assert pattern.match(first_line), (cat, first_line)
    # The exact forged header from the issue now posts safely.
    valid, _ = build_inline_comments(
        [replace(_comment(line=2, title="t"), severity="minor", category="**x")],
        files,
    )
    assert valid[0]["body"].startswith("**[minor/x] t**")
    # #2232: `\w` includes `_`, so underscores survived the #2053
    # sanitizer despite the comment promising to strip them.
    valid, _ = build_inline_comments(
        [replace(_comment(line=1, title="t"), severity="minor", category="a_b")],
        files[:1],
    )
    assert valid[0]["body"].startswith("**[minor/ab] t**")


def test_non_string_body_emits_title_only_comment():
    """Regression #963: the `isinstance(comment.body, str)` guard in
    build_inline_comments is load-bearing — a Comment reaching the
    emitter with body=123 (direct construction / stored-result
    rehydration) must degrade to a title-only comment, not crash
    with AttributeError on `.strip()`. Mutation-verified: deleting
    the guard fails this test."""
    files = [{"filename": "src/a.py", "patch": "@@ -1 +1,2 @@\n+added\n+second"}]
    valid, _ = build_inline_comments(
        [_comment(line=1, body=123), _comment(line=2, body=None)], files
    )
    assert valid[0]["body"] == "**[major/correctness] Finding**"
    assert valid[1]["body"] == "**[major/correctness] Finding**"


def test_non_string_suggestion_is_dropped_not_crashed_or_stringified():
    """Regression #877: the emitter assumed `suggestion: str`.
    int/bytes suggestions crashed the whole review (`len()` /
    `"```" in ...` TypeError), and list/dict suggestions were
    f-stringified into a ```suggestion block, posting Python
    `repr` as an applyable code suggestion. A non-str suggestion
    must be dropped (like referencing #963's body guard), never
    stringified, and must not crash — the finding itself still
    posts. (Mutation-verified: relaxing to `str(...)` or removing
    the isinstance guard fails this test.)"""
    files = [
        {
            "filename": "src/a.py",
            "patch": "@@ -1 +1,7 @@\n+one\n+two\n+three\n+four\n+five\n+six\n+seven",
        }
    ]
    from dataclasses import replace

    bad_suggestions = [123, b"x=1", ["x=1"], {"code": "x=1"}, 1.5, True]
    comments = [
        replace(_comment(line=i + 1, title=f"bad-{i}"), suggestion=bad)
        for i, bad in enumerate(bad_suggestions)
    ]
    comments.append(replace(_comment(line=1, title="good"), suggestion="clean = 1"))

    valid, _rejected = build_inline_comments(comments, files)

    assert len(valid) == len(bad_suggestions) + 1
    for i, entry in enumerate(valid[: len(bad_suggestions)]):
        assert "```suggestion" not in entry["body"], entry
        assert "x=1" not in entry["body"], entry
        assert entry["line"] == i + 1
    assert "```suggestion\nclean = 1\n```" in valid[-1]["body"]


def test_bool_float_and_unhashable_lines_never_reach_the_adapter():
    """Regression #877: `line=True`/`1.0` satisfied the gate's
    set-membership test (`True == 1`, `1.0 == 1`) and were emitted
    as non-int lines the shipped adapters reject pre-send ->
    post_uncertain blocks the whole review; an unhashable line
    crashed the gate outright. Only a non-bool `int` line may pass
    the emitter (rejected, not raised); a genuine int still posts.
    (Mutation-verified: dropping the int-type requirement or the
    bool conjunct fails this test.)"""
    files = [
        {
            "filename": "src/a.py",
            "patch": "@@ -1 +1,2 @@\n+one\n+two",
        }
    ]
    comments = [
        _comment(line=True, title="bool-line"),
        _comment(line=1.0, title="float-line"),
        _comment(line=[1], title="list-line"),
        _comment(line={"n": 1}, title="dict-line"),
        _comment(line=1, title="good-int"),
        _comment(line=2, title="good-int-2"),
    ]

    valid, rejected = build_inline_comments(comments, files)

    assert [v["line"] for v in valid] == [1, 2]
    assert all(type(v["line"]) is int for v in valid)
    assert [r["title"] for r in rejected] == [
        "bool-line",
        "float-line",
        "list-line",
        "dict-line",
    ]
    assert all(r["reason"] == "line_not_added" for r in rejected)


def test_reasoning_only_finding_never_posts_bare_header():
    """Regression #2180: to_comment -> build_inline_comments must not post
    a contentless `**[minor/correctness] **` body for a reasoning-only
    finding."""
    from engine.reviewer import to_comment

    comment = to_comment(
        {"path": "src/a.py", "line": 1, "confidence": 0.9, "reasoning": "why"}
    )
    files = [{"filename": "src/a.py", "patch": "@@ -0,0 +1 @@\n+added"}]
    assert comment is None
    valid, _rejected = build_inline_comments([comment] if comment else [], files)
    assert valid == []


def test_whitespace_only_suggestion_is_dropped_1522():
    """Regression #1522: a whitespace-only suggestion must not emit an
    applyable suggestion block that blanks the line; non-blank leading
    indentation is preserved verbatim."""
    files = [
        {"filename": "src/a.py", "patch": "@@ -1,3 +1,4 @@\n context\n+added\n+added2"}
    ]
    for blank in ("   ", "\n\n", "\t \n"):
        c = _comment(line=2)
        c = Comment(
            path=c.path,
            line=c.line,
            severity=c.severity,
            category=c.category,
            title=c.title,
            body=c.body,
            confidence=c.confidence,
            suggestion=blank,
        )
        valid, _ = build_inline_comments([c], files)
        assert "```suggestion" not in valid[0]["body"]
    indented = _comment(line=3)
    indented = Comment(
        path=indented.path,
        line=indented.line,
        severity=indented.severity,
        category=indented.category,
        title=indented.title,
        body=indented.body,
        confidence=indented.confidence,
        suggestion="    fixed = True",
    )
    valid, _ = build_inline_comments([indented], files)
    assert valid[0]["body"].endswith("\n\n```suggestion\n    fixed = True\n```")


def test_build_inline_comments_category_line_breaks_fall_back_1358():
    """Regression #1358: a category containing a line-break separator
    split the bold finding header so _parsed_title returned a fragment.
    Every splitlines whitespace separator falls back to correctness."""
    from dataclasses import replace

    from delivery.worker import _parsed_title

    seps = ["\n", "\r", "\x0b", "\x85", "\u2028", "\u2029"]
    files = [
        {
            "filename": "src/a.py",
            "patch": "@@ -1 +1,7 @@\n+1\n+2\n+3\n+4\n+5\n+6\n+7",
        }
    ]
    comments = [
        replace(
            _comment(line=i + 1, title="RealTitle"), category=f"correctness{sep}forged"
        )
        for i, sep in enumerate(seps)
    ]
    valid, _ = build_inline_comments(comments, files)
    assert len(valid) == len(seps)
    for row in valid:
        assert row["body"].splitlines()[0] == "**[major/correctness] RealTitle**"
        assert _parsed_title(row) == "RealTitle"
