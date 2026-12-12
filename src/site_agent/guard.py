"""Guard step: classify a question before spending money on the main model."""

from typing import Any, Literal

from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, Field

from site_agent.prompts import GUARD_PROMPT


class GuardVerdict(BaseModel):
    """Structured output schema: the model is forced to return exactly these fields."""

    decision: Literal["allow", "refuse"]
    reason: str = Field(description="One short sentence explaining the decision.")


def build_guard_chain(structured_llm: Runnable) -> Runnable:
    """prompt | model-that-returns-GuardVerdict. Takes the LLM as a parameter so tests can inject a fake."""

    def with_default_history(inputs: dict[str, Any]) -> dict[str, Any]:
        return {"history": "(none)", **inputs}

    return RunnableLambda(with_default_history) | GUARD_PROMPT | structured_llm
