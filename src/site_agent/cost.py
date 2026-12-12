"""Token usage -> dollars. Feeds the budget layers built in phase 4.

PRICES ARE PLACEHOLDERS: deliberately high guesses (USD per million tokens). Check
https://www.anthropic.com/pricing and update before trusting any number. Unknown models are
charged at the most expensive rate, so errors overestimate spend (fail safe). Cache-write
surcharges are not modelled (caching is not enabled).
"""

from collections.abc import Mapping

from langchain_core.messages.ai import UsageMetadata

# (input, output) USD per 1M tokens, matched by longest model-name prefix. TODO(keegan): verify.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (1.0, 5.0),
    "claude-sonnet-5-5": (5.0, 25.0),
}
CHARS_PER_TOKEN = 2.0
_WORST_CASE = (max(i for i, _ in PRICES.values()), max(o for _, o in PRICES.values()))


def price_for(model_name: str) -> tuple[float, float]:
    for prefix in sorted(PRICES, key=len, reverse=True):
        if model_name.startswith(prefix):
            return PRICES[prefix]
    return _WORST_CASE


def cost_usd(usage_by_model: Mapping[str, UsageMetadata]) -> float:
    total = 0.0
    for model_name, usage in usage_by_model.items():
        in_price, out_price = price_for(model_name)
        total += usage["input_tokens"] * in_price / 1e6 + usage["output_tokens"] * out_price / 1e6
    return total


def worst_case_cost_usd(input_chars: int, max_output_tokens: int, calls: int) -> float:
    """Upper-bound estimate used when real usage is missing: 2 chars per token (English is ~4, code/CJK/emoji less),
    worst-case prices. Real usage is always what gets recorded; this only sizes reservations and fallbacks."""
    in_price, out_price = _WORST_CASE
    return calls * ((input_chars / CHARS_PER_TOKEN) * in_price + max_output_tokens * out_price) / 1e6


PROMPT_OVERHEAD_CHARS = 4000  # system prompt + tool schemas, generously


def worst_case_turn_cost_usd(
    max_input_chars: int, max_turn_context_chars: int, max_output_tokens: int, max_agent_steps: int
) -> float:
    """Ceiling for one turn: a guard call plus max_agent_steps agent calls, each resending a full-size context."""
    guard = worst_case_cost_usd(max_input_chars + PROMPT_OVERHEAD_CHARS, max_output_tokens, calls=1)
    agent = worst_case_cost_usd(
        max_turn_context_chars + PROMPT_OVERHEAD_CHARS, max_output_tokens, calls=max_agent_steps
    )
    return guard + agent
