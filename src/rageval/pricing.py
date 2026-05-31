"""USD prices per token for the Anthropic judge models, May 2026.

Update by hand when prices change. Pricing is /1M tokens on Anthropic's site;
we divide by 1_000_000 here so the call sites can multiply directly.
"""

PRICES_PER_TOKEN: dict[str, tuple[float, float]] = {
    # model_id : (input_usd_per_token, output_usd_per_token)
    "claude-haiku-4-5": (1.0 / 1_000_000, 5.0 / 1_000_000),
    "claude-sonnet-4-6": (3.0 / 1_000_000, 15.0 / 1_000_000),
    "claude-opus-4-7": (15.0 / 1_000_000, 75.0 / 1_000_000),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Return USD spent on a call. Unknown models cost 0 so callers can still
    add up token totals."""
    prices = PRICES_PER_TOKEN.get(model)
    if prices is None:
        return 0.0
    in_price, out_price = prices
    return input_tokens * in_price + output_tokens * out_price
