"""TDD for engine.verify payload caps (issue #74)."""

import json

from engine.prompt import MAX_CONTEXT_LINES, MAX_TOTAL_LINES
from engine.verify import build_verify_messages


def _pr_payload(messages):
    user = messages[1]["content"]
    start = user.index("PR input (untrusted JSON):\n") + len(
        "PR input (untrusted JSON):\n"
    )
    end = user.index("\n\nNumbered findings")
    return json.loads(user[start:end])


def test_verify_messages_caps_patch_and_context():
    files = [
        {
            "filename": f"src/f{i}.py",
            "patch": "\n".join("+x" for _ in range(5000)),
            "context": "\n".join(f"c{j}" for j in range(5000)),
        }
        for i in range(2)
    ]
    # A patch-less file is excluded, like the review payload.
    files.append({"filename": "src/empty.py", "patch": ""})

    payload = _pr_payload(build_verify_messages({"title": "t", "files": files}, []))

    assert [f["path"] for f in payload["files"]] == ["src/f0.py", "src/f1.py"]
    patch_lines = sum(len(f["patch"].splitlines()) for f in payload["files"])
    ctx_lines = sum(
        len(f.get("source_context", "").splitlines()) for f in payload["files"]
    )
    # +1 truncation notice per file over the hard caps.
    assert patch_lines <= MAX_TOTAL_LINES + len(files)
    assert ctx_lines <= MAX_CONTEXT_LINES
