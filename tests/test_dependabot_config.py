"""Pin .github/dependabot.yml grouping (#682).

The file's own comment promises "grouped per ecosystem so routine bumps
land as one reviewable PR each", but no update block configured groups:
or open-pull-requests-limit:. Dependabot defaults to one PR per
dependency (the pinned set arrives as ~8 separate weekly PRs instead of
one reviewable PR per ecosystem).
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".github" / "dependabot.yml"


def _update_blocks() -> list[str]:
    """Split the updates: list into one text block per ecosystem entry."""
    lines = CONFIG.read_text(encoding="utf-8").splitlines()
    blocks: list[list[str]] = []
    current: list[str] | None = None
    for line in lines:
        if line.startswith("  - "):
            current = [line]
            blocks.append(current)
        elif current is not None and (line.startswith("    ") or not line.strip()):
            current.append(line)
    return ["\n".join(block) for block in blocks]


def test_every_dependabot_ecosystem_groups_its_updates_682():
    blocks = _update_blocks()
    assert len(blocks) == 3
    ecosystems = set()
    for block in blocks:
        match = re.search(r'package-ecosystem:\s*"([^"]+)"', block)
        assert match, block
        ecosystems.add(match.group(1))
        assert "\n    groups:\n" in block, block
        # One catch-all group per ecosystem (patterns: "*").
        assert re.search(
            r"\n      [a-z0-9_-]+:\n        patterns:\n          - \"\*\"",
            block,
        ), block
        assert "\n    open-pull-requests-limit:" in block, block
    assert ecosystems == {"github-actions", "pip", "docker"}
