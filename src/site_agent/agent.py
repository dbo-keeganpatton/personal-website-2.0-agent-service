"""Run the graph with budget guards: input checks, step limit, usage accounting."""

import logging

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from site_agent.config import Settings
from site_agent.pipeline import REFUSAL, Result, estimate_spend

log = logging.getLogger(__name__)

STEP_LIMIT_MESSAGE = "Sorry, I couldn't work that out. Please try a simpler question or use the contact form."


def ask(question: str, graph: CompiledStateGraph, settings: Settings) -> Result:
    if settings.kill_switch:
        return Result(REFUSAL, False, "kill switch", 0.0)
    question = question.strip()
    if not question or len(question) > settings.max_input_chars:
        return Result(REFUSAL, False, "empty or too long", 0.0)

    # One agent<->tools round trip = 2 graph steps; +3 covers guard, first agent call and the final answer.
    config = {"recursion_limit": 2 * settings.max_agent_steps + 3}
    with get_usage_metadata_callback() as usage:
        try:
            out = graph.invoke({"messages": [HumanMessage(question)]}, config)  # type: ignore[arg-type]
        except GraphRecursionError:
            cost = estimate_spend(usage.usage_metadata, question, settings, settings.max_agent_steps)
            return Result(STEP_LIMIT_MESSAGE, False, "step limit", cost)
        except Exception:
            log.error("agent failed; est cost $%.5f", estimate_spend(usage.usage_metadata, question, settings, 1))
            raise
    cost = estimate_spend(usage.usage_metadata, question, settings, 2)
    return Result(str(out["messages"][-1].content), bool(out["allowed"]), out["reason"], cost)
