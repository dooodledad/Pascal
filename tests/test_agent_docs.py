"""Keep the agent instruction files small and true."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMED_PATH = re.compile(
    r"`((?:engine|delivery|scripts|tests|assets)/[^`\s*<>]*|index\.html|[A-Z]+\.md)`"
)


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_rules_files_leave_room_in_the_review_prompt_budget():
    """Pascal injects AGENTS.md and CLAUDE.md into its own review prompts,
    from an 8000-character budget shared with .pascal/rules (engine/rules.py)."""
    assert len(_text("AGENTS.md")) + len(_text("CLAUDE.md")) <= 3000


def test_tool_specific_files_only_point_at_agents_md():
    assert _text("CLAUDE.md").split() == ["@AGENTS.md"]
    assert _text("GEMINI.md").split() == ["@./AGENTS.md"]


def test_every_path_agents_md_names_exists():
    named = NAMED_PATH.findall(_text("AGENTS.md"))
    assert "delivery/store.py" in named and "REVIEW.md" in named
    assert [path for path in named if not (ROOT / path).exists()] == []
