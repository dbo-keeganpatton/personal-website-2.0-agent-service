"""Run the graph with budget guards: input checks, step limit, usage accounting."""

import logging
from collections.abc import Mapping

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.messages.ai import UsageMetadata
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from site_agent.config import Settings
from site_agent.cost import cost_usd, worst_case_turn_cost_usd
from site_agent.pipeline import REFUSAL, Result

log = logging.getLogger(__name__)

STEP_LIMIT_MESSAGE = "Sorry, I couldn't work that out. Please try a simpler question or use the contact form."


def recursion_limit(settings: Settings) -> int:
    """Graph steps allowing at most N agent calls: guard + N agent + N tool rounds = 2N + 1; call N+1 raises."""
    return 2 * settings.max_agent_steps + 1


def message_text(msg: BaseMessage) -> str:
    """Anthropic may return a list of content blocks; keep only the text ones."""
    content = msg.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def _turn_ceiling(settings: Settings) -> float:
    return worst_case_turn_cost_usd(
        settings.max_input_chars, settings.max_turn_context_chars, settings.max_output_tokens, settings.max_agent_steps
    )


def ask(question: str, graph: CompiledStateGraph, settings: Settings) -> Result:
    if settings.kill_switch:
        return Result(REFUSAL, False, "kill switch", 0.0)
    question = question.strip()
    if not question or len(question) > settings.max_input_chars:
        return Result(REFUSAL, False, "empty or too long", 0.0)

    with get_usage_metadata_callback() as usage:
        try:
            config = {"recursion_limit": recursion_limit(settings)}
            out = graph.invoke({"messages": [HumanMessage(question)]}, config)  # type: ignore[arg-type]
        except GraphRecursionError:
            return Result(STEP_LIMIT_MESSAGE, False, "step limit", _spend(usage.usage_metadata, settings))
        except Exception:
            # A paid call may have been in flight with no usage recorded: log real spend + ceiling of one more call.
            log.error("agent failed; est cost $%.5f", _spend(usage.usage_metadata, settings))
            raise
    answer = message_text(out["messages"][-1]).strip() or STEP_LIMIT_MESSAGE
    return Result(answer, bool(out["allowed"]), out["reason"], _spend(usage.usage_metadata, settings, answered=True))


def _spend(usage_by_model: Mapping[str, UsageMetadata], settings: Settings, answered: bool = False) -> float:
    """Real cost if usage was recorded; none -> whole-turn ceiling; failed runs also add one call's ceiling."""
    ceiling = _turn_ceiling(settings)
    if not usage_by_model:
        return ceiling
    real = cost_usd(usage_by_model)
    return real if answered else real + ceiling / (settings.max_agent_steps + 1)
