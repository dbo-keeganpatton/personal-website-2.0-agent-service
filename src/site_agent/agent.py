"""Run one conversation turn through the graph with per-turn budget guards and an output filter."""

import logging
from collections.abc import Mapping

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage
from langchain_core.messages.ai import UsageMetadata
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from site_agent.config import Settings
from site_agent.cost import cost_usd, worst_case_turn_cost_usd
from site_agent.graph import message_text
from site_agent.pii import find_pii
from site_agent.pipeline import REFUSAL, Result

log = logging.getLogger(__name__)

STEP_LIMIT_MESSAGE = "Sorry, I couldn't work that out. Please try a simpler question or use the contact form."
OUTPUT_BLOCKED_MESSAGE = "Sorry, I can't share that. Please use the contact form on this site to reach Keegan."


class TurnFailed(Exception):
    """The turn raised after possibly spending money. `cost_usd` is our estimate; `__cause__` is the original error."""

    def __init__(self, cost_usd: float) -> None:
        super().__init__("turn failed")
        self.cost_usd = cost_usd


def recursion_limit(settings: Settings) -> int:
    """Graph steps allowing at most N agent calls: guard + N agent + N tool rounds = 2N + 1; call N+1 raises."""
    return 2 * settings.max_agent_steps + 1


def turn_ceiling(settings: Settings) -> float:
    """Upper bound on one turn's cost: this is what the budget ledger reserves before any model call."""
    return worst_case_turn_cost_usd(
        settings.max_input_chars, settings.max_turn_context_chars, settings.max_output_tokens, settings.max_agent_steps
    )


def precheck(question: str, settings: Settings) -> Result | None:
    """Cheap rejections that must happen before anything is reserved or paid for. None means 'carry on'."""
    if settings.kill_switch:
        return Result(REFUSAL, False, "kill switch", 0.0)
    question = question.strip()
    if not question or len(question) > settings.max_input_chars:
        return Result(REFUSAL, False, "empty or too long", 0.0)
    return None


def filter_output(text: str) -> str | None:
    """Last line of defence: if the answer contains near-certain PII (email, phone, street address), drop it."""
    blocking = [f for f in find_pii(text) if f.level == "block"]
    if blocking:
        log.error("output filter blocked an answer (%s)", ", ".join(sorted({f.rule for f in blocking})))
        return None
    return text


def ask(question: str, graph: CompiledStateGraph, settings: Settings, session_id: str | None = None) -> Result:
    early = precheck(question, settings)
    if early:
        return early
    question = question.strip()

    config: dict = {"recursion_limit": recursion_limit(settings)}
    if session_id:
        config["configurable"] = {"thread_id": session_id}  # the checkpointer keys the stored conversation on this

    with get_usage_metadata_callback() as usage:
        try:
            out = graph.invoke({"messages": [HumanMessage(question)]}, config)  # type: ignore[arg-type]
        except GraphRecursionError:
            return Result(STEP_LIMIT_MESSAGE, False, "step limit", _spend(usage.usage_metadata, settings))
        except Exception as e:
            # A paid call may have been in flight with no usage recorded: real spend + ceiling of one more call.
            raise TurnFailed(_spend(usage.usage_metadata, settings)) from e
    answer = message_text(out["messages"][-1]).strip() or STEP_LIMIT_MESSAGE
    cost = _spend(usage.usage_metadata, settings, answered=True)
    if out["allowed"] and filter_output(answer) is None:
        return Result(OUTPUT_BLOCKED_MESSAGE, False, "output filter", cost)
    return Result(answer, bool(out["allowed"]), out["reason"], cost)


def _spend(usage_by_model: Mapping[str, UsageMetadata], settings: Settings, answered: bool = False) -> float:
    """Real cost if usage was recorded; none -> whole-turn ceiling; failed runs also add one call's ceiling."""
    ceiling = turn_ceiling(settings)
    if not usage_by_model:
        return ceiling
    real = cost_usd(usage_by_model)
    return real if answered else real + ceiling / (settings.max_agent_steps + 1)
