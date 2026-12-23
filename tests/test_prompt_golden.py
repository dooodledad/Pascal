"""Pin the exact bytes of every prompt the engine can send.

Prompt text and payload layout are part of the response cache key and of
every published eval result, so a refactor must not change them. If you
change a prompt on purpose, update its pin here and say so in the PR.
"""
import hashlib
import json

import pytest

from engine import prompt
from engine.verify import build_verify_messages

LONG_PATCH = "@@ -0,0 +1,500 @@\n" + "\n".join(f"+line_{i} = {i}" for i in range(500))
FILES = [
    {
        "filename": "src/a.py",
        "patch": "@@ -1,2 +1,3 @@\n def total(items):\n+    return items[0] + '€'\n     pass",
        "context": "\n".join(f"context line {i}" for i in range(700)),
    },
    {"path": "docs/b.md", "patch": "@@ -0,0 +1 @@\n+# Title"},
    {"filename": "gen/c.py", "patch": LONG_PATCH},
    {"filename": "gen/d.py", "patch": LONG_PATCH},
    {"filename": "gen/e.py", "patch": LONG_PATCH},
    {"filename": "gen/f.py", "patch": LONG_PATCH},
    {"filename": "assets/logo.png"},  # no patch: never sent
]
SECTIONS = {
    "rules": [{"source": "AGENTS.md", "text": "Prefer guard clauses.", "paths": ["src/*"]}],
    "linked_issues": [{"number": 7, "title": "Empty list crashes", "body": "total([])", "state": "open"}],
    "memory": [{"path": "src/a.py", "finding_title": "Guard it", "signal": "often-refuted",
                "positive": 0, "negative": 3}],
    "contracts": [{"source": "docs/api.md", "text": "total([]) returns 0."}],
}
UPDATE_DIFF = [{"filename": "src/a.py", "patch": "@@ -2 +2 @@\n-old\n+new"}]

PINS = {
    "build_messages": "a8fb0f960aa6e76cd605b3acf7f58ca23bb859a81e951fd3c0baac7f061ff577",
    "build_messages:update": "f12409e99b8b9d763b8e98ff8392d6970ece7819633c11dabbb9ac9f23973694",
    "build_messages_checklist": "d7cbec732ab42ee67f456c3903a569b2babbda65120c1e0d91d29e76ffb67d27",
    "build_messages_expert:correctness": "81b7f3a93621873295efca23eb39c49a0c2456b45c36f75b1d7c04caab9bd19b",
    "build_messages_expert:documentation": "ae26d5de1ab136882bb32edc2871fa2c8ed8eec4569c2782903a0742579acb89",
    "build_messages_expert:maintainability": "bf3146a6cdad5b59b6c4791127cd24da2e0e3a8b0b032832e171ca1b5fe6e6b8",
    "build_messages_expert:performance": "245c7f0af667800fb6459403ad0ff5d057d8fe0e9bd62ada1995fe82ebd18e2d",
    "build_messages_expert:security": "e13f3273947bfd6ba4480d669f8cf6a3d2d35459b979d3c605e064eef8aef48f",
    "build_messages_expert:style": "2a2a05c9308fd55d68d34e62396ecbeada8bf4c8c9d63473525780e9d0d4043f",
    "build_messages_v11": "d292182d56954eb216d4b309463194ad4b5e287dbb6d5a4dd28b501916ef0fb9",
    "build_messages_v12": "05c289c214e7d23f08fcbe344a3ba173509ddff1ee2b8f8771f2c5036d4ff1ad",
    "build_messages_v14": "2ce9c897ea1e913db9b295ed978ba15038175b0a1cedeff547941799bb1c541b",
    "build_messages_v15": "4bcca5c704a493f0ebc3cbfec276d18b7512a048757ba9e42ccb8929085e81e0",
    "build_messages_v15:update": "d1661005c44f05b7dd675a242a33105afd2d8a7cfa9c24f6db4e4cc49c662297",
    "build_messages_v16": "cb43adf40935bbe7e46e3e49e27e06874c187729f94ec77c852f4a432da5fa36",
    "build_messages_v16:update": "d88eff016a53543f910145fb26a9c2803b24770615333b998541c2397a65d0d3",
    "build_messages_v7": "ffb1f2471c249c00855ce9f6d80005c41c677640ee6bb35a3a4f41f1390b2e1f",
    "build_messages_v8": "67e4d6be94fb5695838e8bbd960adfc2dec7ce581708507e088851199346b206",
    "build_messages_v9": "141c20a0672c425ad29b9837657d259eef68dbb94124f7e9c320edfdc0d424db",
    "verify": "7649ff3961e59304a6be15b90b7e5df3301203c18c170de90e13ad970fb220a1",
    "verify:check exit 1": "826368b19146f687ebbb761b828a8dda62302f4949006fedf4c0b13d681029c0",
}


def _render(case: str) -> list[dict]:
    name, _, variant = case.partition(":")
    if name == "verify":
        finding = {"path": "src/a.py", "line": 2, "title": "Guard it"}
        return build_verify_messages(
            {"title": "Fix total()", "files": FILES}, [finding], exec_evidence=variant
        )
    args = ["Fix total()", "Closes #7", FILES]
    if name == "build_messages_expert":
        args.append(variant)
    extra = dict(SECTIONS)
    if variant == "update":
        extra["update_diff"] = UPDATE_DIFF
    return getattr(prompt, name)(*args, **extra)


def _digest(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()


@pytest.mark.parametrize("case", sorted(PINS))
def test_prompt_bytes_are_unchanged(case):
    assert _digest(_render(case)) == PINS[case]


def test_every_builder_has_a_pin():
    builders = {name for name in dir(prompt) if name.startswith("build_messages")}
    assert builders == {case.partition(":")[0] for case in PINS} - {"verify"}
    experts = {case.partition(":")[2] for case in PINS if case.startswith("build_messages_expert")}
    assert experts == set(prompt.EXPERT_SYSTEMS) == set(prompt.EXPERT_CATEGORIES)
