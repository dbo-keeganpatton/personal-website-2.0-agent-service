import argparse
from pathlib import Path

from site_agent.agent import ask
from site_agent.config import get_settings
from site_agent.graph import build_graph
from site_agent.guard import GuardVerdict, build_guard_chain
from site_agent.knowledge import KnowledgeBase
from site_agent.models import build_model
from site_agent.retrieval import build_retriever
from site_agent.tools import build_tools


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the site agent a question.")
    parser.add_argument("question")
    args = parser.parse_args()

    settings = get_settings()
    guard = build_guard_chain(build_model(settings.guard_model, settings).with_structured_output(GuardVerdict))
    root = Path("knowledge")
    kb = KnowledgeBase(root, build_retriever(settings.retriever, root), settings.max_tool_chars)
    graph = build_graph(
        guard, build_model(settings.agent_model, settings), build_tools(kb), settings.max_turn_context_chars
    )
    result = ask(args.question, graph, settings)
    print(result.answer)
    print(f"\n[allowed={result.allowed} reason={result.reason!r} est_cost=${result.cost_usd:.5f}]")
