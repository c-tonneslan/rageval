"""USD prices for the Anthropic judge models (first-party API rates).

Update by hand when prices change. Anthropic lists prices per 1M tokens; the
table keeps that unit so it can be checked against the pricing page directly.
"""

from __future__ import annotations

from typing import NamedTuple


class Price(NamedTuple):
    input_per_mtok: float
    output_per_mtok: float
    # Some models charge more once the prompt passes a size threshold.
    long_threshold_tokens: int | None = None
    long_input_per_mtok: float | None = None
    long_output_per_mtok: float | None = None


PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(0.10, 0.50, 100_000, 0.50, 2.50),
    "claude-sonnet-5-5": Price(2.00, 10.00),
    "claude-opus-5-5": Price(4.00, 20.00),
    "claude-sonnet-5": Price(2.00, 10.00),
    "claude-opus-5": Price(5.00, 25.00),
    "claude-haiku-4-5": Price(1.00, 5.00),
    "claude-sonnet-4-6": Price(3.00, 15.00),
    "claude-opus-4-8": Price(5.00, 25.00),
    "claude-opus-4-7": Price(5.00, 25.00),
    "claude-opus-4-6": Price(5.00, 25.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """USD for one call, or None when the model isn't in the table.

    Returning None (rather than 0) lets the report say the cost is unknown
    instead of printing a confident $0.00.
    """
    p = PRICES.get(model)
    if p is None:
        return None
    in_rate, out_rate = p.input_per_mtok, p.output_per_mtok
    if p.long_threshold_tokens is not None and input_tokens > p.long_threshold_tokens:
        in_rate = p.long_input_per_mtok or in_rate
        out_rate = p.long_output_per_mtok or out_rate
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000
