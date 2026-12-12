"""Phase 1 pipeline: guard -> answer. Plain Python control flow; phase 2 turns this into a LangGraph."""

from dataclasses import dataclass
from pathlib import Path

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.runnables import Runnable

from site_agent.config import Settings
from site_agent.cost import cost_usd

REFUSAL = "Sorry, I can only answer questions about Keegan's professional background, projects and writing."


@dataclass
class Result:
    answer: str
    allowed: bool
    reason: str
    cost_usd: float


def load_context(knowledge_dir: Path) -> str:
    files = sorted(knowledge_dir.glob("*.md"))
    return "\n\n".join(f.read_text() for f in files) or "(no information available)"


def run(question: str, *, guard: Runnable, answer: Runnable, context: str, settings: Settings) -> Result:
    if settings.kill_switch:
        raise RuntimeError("Kill switch is on.")
    question = question.strip()
    if not question or len(question) > settings.max_input_chars:  # cheap checks before any paid call
        return Result(REFUSAL, False, "empty or too long", 0.0)

    with get_usage_metadata_callback() as usage:  # collects token usage from every model call inside
        verdict = guard.invoke({"question": question})
        if verdict.decision == "refuse":
            return Result(REFUSAL, False, verdict.reason, cost_usd(usage.usage_metadata))
        text = answer.invoke({"question": question, "context": context})
    return Result(text, True, verdict.reason, cost_usd(usage.usage_metadata))
