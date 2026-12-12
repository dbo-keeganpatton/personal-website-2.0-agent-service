"""Token usage -> dollars. Feeds the budget layers built in phase 4.

PRICES ARE PLACEHOLDERS: deliberately high guesses (USD per million tokens). Check
https://www.anthropic.com/pricing and update before trusting any number. Unknown models are
charged at the most expensive rate, so errors overestimate spend (fail safe).
"""

from collections.abc import Mapping

from langchain_core.messages.ai import UsageMetadata

# (input, output) USD per 1M tokens, matched by model-name prefix. TODO(keegan): verify.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (1.0, 5.0),
    "claude-sonnet-5-5": (5.0, 25.0),
}
_WORST_CASE = max(PRICES.values())


def price_for(model_name: str) -> tuple[float, float]:
    for prefix, price in PRICES.items():
        if model_name.startswith(prefix):
            return price
    return _WORST_CASE


def cost_usd(usage_by_model: Mapping[str, UsageMetadata]) -> float:
    total = 0.0
    for model_name, usage in usage_by_model.items():
        in_price, out_price = price_for(model_name)
        total += usage["input_tokens"] * in_price / 1e6 + usage["output_tokens"] * out_price / 1e6
    return total
