"""Run one conversation turn through the graph with per-turn budget guards."""

import logging
from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage
from langchain_core.messages.ai import UsageMetadata
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from site_agent.config import Settings
from site_agent.cost import PROMPT_OVERHEAD_CHARS, cost_usd, worst_case_cost_usd, worst_case_turn_cost_usd
from site_agent.graph import STEP_LIMIT_MESSAGE, message_text
from site_agent.models import MAX_RETRIES
from site_agent.pii import OUTPUT_BLOCKED_MESSAGE
from site_agent.pipeline import REFUSAL, Result

log = logging.getLogger(__name__)


class TurnFailed(Exception):
    """The turn raised. `cost_usd` is our conservative estimate of what it may have spent (recorded usage plus one
    possibly-unrecorded in-flight call); `recorded_usd` is only usage the callback saw. `__cause__` is the error."""

    def __init__(self, cost_usd: float, recorded_usd: float) -> None:
        super().__init__("turn failed")
        self.cost_usd, self.recorded_usd = cost_usd, recorded_usd


def recursion_limit(settings: Settings) -> int:
    """A loose BACKSTOP only. The real step limit is counted in `agent_node` (see graph.py): LangGraph raises when the
    step count REACHES this number, so using it as the limit threw away the answer of a turn needing exactly N calls."""
    return 4 * settings.max_agent_steps + 10


def turn_ceiling(settings: Settings) -> float:
    """Estimated upper bound on one turn's cost: what the budget ledger reserves before any model call."""
    return worst_case_turn_cost_usd(
        settings.max_input_chars, settings.max_turn_context_chars, settings.max_output_tokens, settings.max_agent_steps
    )


def per_call_ceiling(settings: Settings) -> float:
    """Estimated upper bound on the unrecorded call(s) in flight when a turn fails: one call plus its retries."""
    one = worst_case_cost_usd(settings.max_turn_context_chars + PROMPT_OVERHEAD_CHARS, settings.max_output_tokens, 1)
    return one * (MAX_RETRIES + 1)  # a timed-out attempt may still have been billed before the retry


def precheck(question: str, settings: Settings) -> Result | None:
    """Cheap rejections that must happen before anything is reserved or paid for. None means 'carry on'."""
    if settings.kill_switch:
        return Result(REFUSAL, False, "kill switch", 0.0)
    question = question.strip()
    if not question or len(question) > settings.max_input_chars:
        return Result(REFUSAL, False, "empty or too long", 0.0)
    return None


def _stage_after(node: str, update: dict[str, Any] | None) -> str | None:
    """Map 'this node just finished' to the UI progress hint for what runs next (or None for no change)."""
    if not update:
        return None
    if node == "guard":
        return "thinking" if update.get("allowed") else None
    if node == "agent":
        last = update["messages"][-1] if update.get("messages") else None
        return "searching" if getattr(last, "tool_calls", None) else "reviewing"
    if node == "tools":
        return "thinking"
    return None


def _run_streaming(graph: CompiledStateGraph, payload: dict, config: dict, on_stage: Callable[[str], None]) -> dict:
    """Run the graph reporting progress. A failing callback must never break the turn."""

    def notify(stage: str) -> None:
        try:
            on_stage(stage)
        except Exception as e:
            log.error("progress callback failed: %s", type(e).__name__)

    notify("checking")  # the guard is running
    final: dict | None = None
    stream: Any = graph.stream(payload, config, stream_mode=["updates", "values"])  # type: ignore[arg-type]
    for mode, chunk in stream:  # (mode, chunk) pairs; the typed overloads can't express a list of modes
        if mode == "values":
            final = chunk
        else:
            for node, update in chunk.items():
                if stage := _stage_after(node, update):
                    notify(stage)
    if final is None:
        raise RuntimeError("graph produced no state")
    return final


def ask(
    question: str,
    graph: CompiledStateGraph,
    settings: Settings,
    session_id: str | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> Result:
    """One turn. Raises only `TurnFailed` (never a bare provider/graph error), so callers can account for spend."""
    early = precheck(question, settings)
    if early:
        return early
    question = question.strip()

    config: dict = {"recursion_limit": recursion_limit(settings)}
    if session_id:
        config["configurable"] = {"thread_id": session_id}  # the checkpointer keys the stored conversation on this

    with get_usage_metadata_callback() as usage:
        try:
            payload = {"messages": [HumanMessage(question)]}
            if on_stage is None:
                out = graph.invoke(payload, config)  # type: ignore[arg-type]
            else:
                out = _run_streaming(graph, payload, config, on_stage)
            cost = _recorded_or_ceiling(usage.usage_metadata, settings)
            answer = message_text(out["messages"][-1]).strip() or STEP_LIMIT_MESSAGE
            if out.get("limited"):
                return Result(STEP_LIMIT_MESSAGE, False, out["limited"], cost)
            if out.get("blocked"):
                return Result(OUTPUT_BLOCKED_MESSAGE, False, "output filter", cost)
            return Result(answer, bool(out["allowed"]), out["reason"], cost)
        except GraphRecursionError:
            # Raised before the next model call, so nothing is in flight: recorded usage is the whole story.
            return Result(STEP_LIMIT_MESSAGE, False, "step limit", _recorded_or_ceiling(usage.usage_metadata, settings))
        except Exception as e:  # anything else, including surprises while reading the result
            recorded = cost_usd(usage.usage_metadata)
            raise TurnFailed(recorded + per_call_ceiling(settings), recorded) from e


def _recorded_or_ceiling(usage_by_model: Mapping[str, UsageMetadata], settings: Settings) -> float:
    """Real cost if usage was recorded; none at all means we cannot know, so charge the whole-turn ceiling."""
    return cost_usd(usage_by_model) if usage_by_model else turn_ceiling(settings)
