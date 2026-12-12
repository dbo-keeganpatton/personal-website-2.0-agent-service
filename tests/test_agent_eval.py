"""Real-model eval of agent tool selection. Opt-in: `uv run pytest -m eval`. Costs a few cents.

Goes through `ask()` so the same budget layers (input checks, step limit, cost accounting) apply as in production.
"""

from pathlib import Path

import pytest

from site_agent.agent import ask
from site_agent.config import get_settings
from site_agent.graph import build_graph
from site_agent.guard import GuardVerdict, build_guard_chain
from site_agent.knowledge import KnowledgeBase
from site_agent.models import build_model
from site_agent.tools import build_tools


class RecordingKB(KnowledgeBase):
    """Records which knowledge lookups the agent triggered, named after the tool that calls them."""

    def __init__(self, root: Path, max_chars: int) -> None:
        super().__init__(root, max_chars)
        self.calls: list[str] = []

    def experience(self) -> str:
        self.calls.append("get_experience")
        return super().experience()

    def projects(self) -> str:
        self.calls.append("get_projects")
        return super().projects()

    def contact(self) -> str:
        self.calls.append("get_contact_info")
        return super().contact()

    def search_posts(self, query: str, limit: int = 3) -> str:
        self.calls.append("search_posts")
        return super().search_posts(query, limit)


CASES = [
    ("What has Keegan built?", "get_projects"),
    ("What technologies does Keegan work with?", "get_experience"),
    ("How do I get in touch with Keegan?", "get_contact_info"),
    ("Has Keegan written about Next.js?", "search_posts"),
]


@pytest.mark.eval
@pytest.mark.parametrize(("question", "expected_tool"), CASES)
def test_agent_picks_the_right_tool(question: str, expected_tool: str) -> None:
    s = get_settings()
    kb = RecordingKB(Path("knowledge"), s.max_tool_chars)
    guard = build_guard_chain(build_model(s.guard_model, s).with_structured_output(GuardVerdict))
    graph = build_graph(guard, build_model(s.agent_model, s), build_tools(kb), s.max_turn_context_chars)
    result = ask(question, graph, s)
    assert result.allowed
    assert expected_tool in kb.calls
    assert 0 < result.cost_usd < 0.10
