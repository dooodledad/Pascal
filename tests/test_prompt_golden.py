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
    "rules": [
        {"source": "AGENTS.md", "text": "Prefer guard clauses.", "paths": ["src/*"]}
    ],
    "linked_issues": [
        {
            "number": 7,
            "title": "Empty list crashes",
            "body": "total([])",
            "state": "open",
        }
    ],
    "memory": [
        {
            "path": "src/a.py",
            "finding_title": "Guard it",
            "signal": "often-refuted",
            "positive": 0,
            "negative": 3,
        }
    ],
    "contracts": [{"source": "docs/api.md", "text": "total([]) returns 0."}],
}
UPDATE_DIFF = [{"filename": "src/a.py", "patch": "@@ -2 +2 @@\n-old\n+new"}]

PINS = {
    "build_messages": "5aa7803c43ac6516280a802402433926da26b06382d4e87cd6cc265b08122b73",
    "build_messages:update": "c1754d16d6be6f6fc2d7fd48dd33e84cdc19249e29aba4c69df023c33d29c7ba",
    "build_messages_checklist": "78bc98c9ab2e9c187de79393a6ddd8acf41b3a5b0fe0d8443330febcd713ddd9",
    "build_messages_expert:correctness": "35645526d4b1829dd5d9ec3f029053b1f85dcafeb3ec71e614fd827a610b132a",
    "build_messages_expert:correctness:update": "42f89e4e5e2c0854177756675479a5f6a5b4c9913397638f8483669250c2f870",
    "build_messages_expert:documentation": "74418dd6912c3d321fb15dffccb6a166d2b97bfc8fff4bf6aab7c4c15a36b7d8",
    "build_messages_expert:maintainability": "62de74fddc29350e363a180cc5e2ac22681e0055e8978a56fb21a2430aa3be3c",
    "build_messages_expert:performance": "17bd2975cfb66ac24c4423de0c9b028a54ba1e77e32f1bfeb60bc81dd1c75c16",
    "build_messages_expert:security": "c3631df512b2f5ef9a32960aba0a5d180b67cce83e53433aa9f033d5216396d3",
    "build_messages_expert:style": "86385fc98a9ef5f7de8715aa7d6475ee9a89e51f5c43cc94b315da099bdb4b16",
    "build_messages_v11": "a6d502eb02e0155c4a0ea72cba5582a2eec4377b4cad221a3ba320753f21c909",
    "build_messages_v12": "5d2cbc1c40c59bb16f254a6c9f3dc009194c11ff90451c49ac618dfff22f4d3d",
    "build_messages_v14": "aa17719d645e6b6208a8ac388aa278cc648db1090aa0a96c3ca9e03e4ec786f1",
    "build_messages_v15": "e4e974079ab755ce0ceff7a9258b31fc6e847e5d9db38ab7cb29819b11e0c30f",
    "build_messages_v15:update": "2a010e9ecbd4192e05041a14ca6f228ce6ec9a72ed395191a8c0b95828be0b31",
    "build_messages_v16": "8c2aed288cf214a8afe9a702292cc5a1cb31ee63aaed98fb8ba917d302f74e2f",
    "build_messages_v16:update": "c7d96139681b2f11ac53e5e0d4343b6e08b635cd305d0e2badea78ec7c473a56",
    "build_messages_v7": "02f60a62578751ca7d20c49f2a2830cb7f3e9758cce6518e555259d6346f82c5",
    "build_messages_v8": "f20ee59d98ee3c4c369ffca7cb3c9cffc0de3b4487a74f1564212f1b645f4237",
    "build_messages_v9": "0afdbf3db147661164b100711cb4f60bbe2388dba3e6833a0a4f031befa8706d",
    "verify": "492ba5f4da704620aed668ed61b8d9054593b34836cea8f56ec56c2c7af41703",
    "verify:check exit 1": "f172742d48ce959278810f9e935610dd472b41935c4a2bbe9ac057ae3c21688c",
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
        expert, _, variant = variant.partition(":")
        args.append(expert)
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
    assert builders == {case.partition(":")[0] for case in PINS} - {"verify"}, (
        "add a pin for every prompt builder"
    )
    assert set(prompt.EXPERT_SYSTEMS) == set(prompt.EXPERT_CATEGORIES)
    # Every expert has a pin; one also pins the follow-up shape they all share.
    experts = {case for case in PINS if case.startswith("build_messages_expert:")}
    assert experts == {
        f"build_messages_expert:{expert}" for expert in prompt.EXPERT_SYSTEMS
    } | {"build_messages_expert:correctness:update"}
