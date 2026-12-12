"""Real-model eval of agent tool selection. Opt-in: `uv run pytest -m eval`. Costs a few cents."""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from site_agent.config import get_settings
from site_agent.graph import build_graph
from site_agent.guard import GuardVerdict, build_guard_chain
from site_agent.knowledge import KnowledgeBase
from site_agent.models import build_model
from site_agent.tools import build_tools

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
    guard = build_guard_chain(build_model(s.guard_model, s).with_structured_output(GuardVerdict))
    graph = build_graph(guard, build_model(s.agent_model, s), build_tools(KnowledgeBase(Path("knowledge"))))
    out = graph.invoke({"messages": [("human", question)]}, {"recursion_limit": 2 * s.max_agent_steps + 3})
    called = [tc["name"] for m in out["messages"] if isinstance(m, AIMessage) for tc in m.tool_calls]
    assert expected_tool in called
