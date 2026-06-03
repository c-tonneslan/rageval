from rageval.pricing import PRICES_PER_TOKEN, cost_usd


def test_cost_haiku_known_model():
    # 1M input + 1M output on haiku-4-5 = $1 + $5 = $6
    assert cost_usd("claude-haiku-4-5", 1_000_000, 1_000_000) == 6.0


def test_cost_sonnet_known_model():
    # 100k input + 50k output on sonnet-4-6 = $0.30 + $0.75 = $1.05
    assert abs(cost_usd("claude-sonnet-4-6", 100_000, 50_000) - 1.05) < 1e-9


def test_cost_unknown_model_returns_zero():
    # Callers want to keep accumulating token totals even when the model
    # falls off the pricing table, so unknowns cost nothing rather than
    # raising.
    assert cost_usd("claude-gpt-9", 1000, 1000) == 0.0


def test_cost_zero_tokens():
    assert cost_usd("claude-haiku-4-5", 0, 0) == 0.0


def test_prices_table_well_formed():
    # Sanity check: input is always cheaper than output, no negative prices.
    for model, (in_price, out_price) in PRICES_PER_TOKEN.items():
        assert in_price >= 0, f"{model}: negative input price"
        assert out_price >= 0, f"{model}: negative output price"
        assert in_price <= out_price, f"{model}: input price exceeds output price"
