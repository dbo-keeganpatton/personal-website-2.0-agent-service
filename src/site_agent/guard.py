"""Guard step: classify a question before spending money on the main model."""

from typing import Literal

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from site_agent.prompts import GUARD_PROMPT


class GuardVerdict(BaseModel):
    """Structured output schema: the model is forced to return exactly these fields."""

    decision: Literal["allow", "refuse"]
    reason: str = Field(description="One short sentence explaining the decision.")


def build_guard_chain(structured_llm: Runnable) -> Runnable:
    """prompt | model-that-returns-GuardVerdict. Takes the LLM as a parameter so tests can inject a fake."""
    return GUARD_PROMPT | structured_llm
