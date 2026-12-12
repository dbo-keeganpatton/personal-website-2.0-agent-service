"""Token usage -> dollars. Feeds the budget layers built in phase 4.

Prices are USD per million tokens, as relayed by the owner from Anthropic's pricing page on 2026-12-12 (I cannot read
that page from here, so re-check it when prices change; a wrong number here only mis-sizes the soft budget: the
prepaid balance is the hard cap). Unknown models are charged at the most expensive rate, so errors overestimate
spend (fail safe).

Not modelled, because none of these are used: prompt caching (read/write rates), the Batch API (half price), and
`inference_geo="us"` (+10% on everything). If any is ever enabled, add it here first.
"""

from collections.abc import Mapping

from langchain_core.messages.ai import UsageMetadata

# (input, output) USD per 1M tokens, matched by longest model-name prefix.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0),
}
# Haiku 5.5 bills a request whose prompt exceeds 100K tokens at a higher rate for the WHOLE request. Our input caps make
# that impossible for the guard (a ~1K-char question plus a few truncated lines), but it must never be underpriced.
LONG_PROMPT_TOKENS = 100_000
LONG_PROMPT_PRICES: dict[str, tuple[float, float]] = {"claude-haiku-5-5": (0.50, 2.50)}
CHARS_PER_TOKEN = 2.0
_ALL_RATES = [*PRICES.values(), *LONG_PROMPT_PRICES.values()]
_WORST_CASE = (max(i for i, _ in _ALL_RATES), max(o for _, o in _ALL_RATES))


def price_for(model_name: str, input_tokens: int = 0) -> tuple[float, float]:
    for prefix in sorted(PRICES, key=len, reverse=True):
        if model_name.startswith(prefix):
            if input_tokens > LONG_PROMPT_TOKENS and prefix in LONG_PROMPT_PRICES:
                return LONG_PROMPT_PRICES[prefix]  # aggregated usage over the threshold: assume the pricier tier (safe)
            return PRICES[prefix]
    return _WORST_CASE


def cost_usd(usage_by_model: Mapping[str, UsageMetadata]) -> float:
    total = 0.0
    for model_name, usage in usage_by_model.items():
        in_price, out_price = price_for(model_name, usage["input_tokens"])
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
