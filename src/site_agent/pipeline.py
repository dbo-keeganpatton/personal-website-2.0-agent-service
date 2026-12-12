"""Phase 1 pipeline: guard -> answer. Plain Python control flow; phase 2 turns this into a LangGraph.

NOTE: nothing here enforces a spend cap yet. Until phase 4 (persistent daily budget), the only hard
limit is the prepaid balance in the Anthropic Console. The per-call caps below only bound a single run.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages.ai import UsageMetadata
from langchain_core.runnables import Runnable

from site_agent.config import Settings
from site_agent.cost import cost_usd, worst_case_cost_usd

log = logging.getLogger(__name__)

REFUSAL = "Sorry, I can only answer questions about Keegan's professional background, projects and writing."


@dataclass
class Result:
    answer: str
    allowed: bool
    reason: str
    cost_usd: float
    degraded: bool = False  # True when the assistant was unavailable (provider/budget/store trouble)


def load_context(knowledge_dir: Path, max_chars: int) -> str:
    """Concatenate knowledge/*.md (except README.md). Fails closed if over the size cap: input cost must be bounded."""
    files = [f for f in sorted(knowledge_dir.glob("*.md")) if f.name.lower() != "readme.md"]
    text = "\n\n".join(f.read_text(encoding="utf-8") for f in files) or "(no information available)"
    if len(text) > max_chars:
        raise ValueError(f"knowledge context is {len(text)} chars, over the {max_chars} cap")
    return text


def run(question: str, *, guard: Runnable, answer: Runnable, context: str, settings: Settings) -> Result:
    if settings.kill_switch:
        return Result(REFUSAL, False, "kill switch", 0.0)
    question = question.strip()
    if not question or len(question) > settings.max_input_chars:  # cheap checks before any paid call
        return Result(REFUSAL, False, "empty or too long", 0.0)

    calls = 0
    with get_usage_metadata_callback() as usage:  # collects token usage from every model call inside
        try:
            calls = 1
            verdict = guard.invoke({"question": question, "history": "(none)"})
            if verdict is None or verdict.decision != "allow":  # anything but a clear "allow" is a refusal
                reason = verdict.reason if verdict else "no verdict"
                return Result(REFUSAL, False, reason, estimate_spend(usage.usage_metadata, question, settings, calls))
            calls = 2
            text = answer.invoke({"question": question, "context": context})
            return Result(
                text, True, verdict.reason, estimate_spend(usage.usage_metadata, question + context, settings, calls)
            )
        except Exception:
            # The paid call may have happened even though we have no result: record it, then re-raise.
            log.error(
                "run failed; est cost $%.5f", estimate_spend(usage.usage_metadata, question + context, settings, calls)
            )
            raise


def estimate_spend(
    usage_by_model: Mapping[str, UsageMetadata], input_text: str, settings: Settings, calls: int
) -> float:
    """Real cost if the callback saw usage, otherwise a worst-case estimate (never silently $0)."""
    if usage_by_model:
        return cost_usd(usage_by_model)
    return worst_case_cost_usd(len(input_text), settings.max_output_tokens, calls)
