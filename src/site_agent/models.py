"""Model factory. One place that knows how to build chat models, so providers/limits are swappable."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from site_agent.config import Settings

MAX_RETRIES = 1  # every retry is a billed call: keep `agent.per_call_ceiling` in sync (it reads this)


def build_model(name: str, settings: Settings) -> BaseChatModel:
    # max_tokens is a hard per-call output cap: the first budget safeguard (PLAN.md layer 4).
    return init_chat_model(
        name,
        model_provider="anthropic",
        api_key=settings.anthropic_api_key,
        max_tokens=settings.max_output_tokens,
        max_retries=MAX_RETRIES,  # every retry is a billed call
        timeout=30,
    )
