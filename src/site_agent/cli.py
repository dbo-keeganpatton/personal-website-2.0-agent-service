import argparse
from pathlib import Path

from site_agent.answer import build_answer_chain
from site_agent.config import get_settings
from site_agent.guard import GuardVerdict, build_guard_chain
from site_agent.models import build_model
from site_agent.pipeline import load_context, run


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the site agent a question.")
    parser.add_argument("question")
    args = parser.parse_args()

    settings = get_settings()
    guard = build_guard_chain(build_model(settings.guard_model, settings).with_structured_output(GuardVerdict))
    answer = build_answer_chain(build_model(settings.agent_model, settings))
    result = run(
        args.question, guard=guard, answer=answer, context=load_context(Path("knowledge"), settings.max_context_chars),
        settings=settings,
    )
    print(result.answer)
    print(f"\n[allowed={result.allowed} reason={result.reason!r} est_cost=${result.cost_usd:.5f}]")
