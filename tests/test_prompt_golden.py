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
    "build_messages": "97b822a20f13e2f5da9b7720fd63b015f135156f3dcb502094535c9f889897d2",
    "build_messages:update": "415c5f86631b837cd8f23c982f2a239bee8d4c706041d0128345d80e5f07ce0d",
    "build_messages_checklist": "1f9f024a459407225e7daa6d3bb239bf4c0dd971a9f8b37e100cfc5a947ac83e",
    "build_messages_expert:correctness": "bef511b7e0fd35337d61b543579130815379ef5623a19d9cbbc73429e52c6c8c",
    "build_messages_expert:correctness:update": "9223876be2f1edb080044f0d6d5b52802202659be6d24140840e8077b7a7c9a5",
    "build_messages_expert:documentation": "899508ee3d0d506d6f4be6b1cf95067d6320695298059b98f8fde4ffb248fbaf",
    "build_messages_expert:maintainability": "ecc0671e7af2ac481eb17270cf01163f8e5fdbaf1ff1f4d2588776fe55e18900",
    "build_messages_expert:performance": "62bd0f7f241bbf11ae5ba129e65ff6d34bd484c6f63b73ba5fc54f05445f50ab",
    "build_messages_expert:security": "99b5ffa800cc8d75a4268725bf87bc777e4f3c4644f40c0ee380dbe5024b09fb",
    "build_messages_expert:style": "deda67fafdbfed5b16fda2c875d578e2821c9f3de50f7c8413f6b881307f1068",
    "build_messages_v11": "e04e6eccc7a51bd2c47345afdd3c80a40f1a29d1aad17b2e937424fdffad2f9c",
    "build_messages_v12": "b6115f479c856883279425652c745fc1cf506e9a6c665de650c2ee3753428a29",
    "build_messages_v14": "ec6fa59d07cf3623ba040f7cdbbfd1b82813887433b40e9076c7f24ab9255bb5",
    "build_messages_v15": "cdf58d6c7c340f451c90a9e9d1021f88ac82ca791e39b5bb6228525746feb0cd",
    "build_messages_v15:update": "e6a0e90f0a4818c6bc5d295ea302ebe75f261e4af54e56268d5b09dcebe4be0d",
    "build_messages_v16": "7f0ba3914bf111b6232304162a3587d1d67ef92c0baa4fde6110782682a53dba",
    "build_messages_v16:update": "627ac5220dfed52818339547342c7ede13a240230158f1e3b544587ce86d842d",
    "build_messages_v7": "9df23c8b587a73a20b481b1107780fdca5ef0cdd2adbd4c7f7d91a0b51200761",
    "build_messages_v8": "05e9647e0164099fb0ef221076b8ab235217a586735d8598fd56808ca7edf0ee",
    "build_messages_v9": "ae3a003ccefa8a088b11ea16d33227f3ca50d12c2be65b854e6e374c733145e2",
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
