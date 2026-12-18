import pytest

from rageval.pricing import PRICES, cost_usd


def test_cost_haiku_4_5():
    # 1M input + 1M output on haiku-4-5 = $1 + $5 = $6
    assert cost_usd("claude-haiku-4-5", 1_000_000, 1_000_000) == pytest.approx(6.0)


def test_cost_sonnet_4_6():
    # 100k input + 50k output on sonnet-4-6 = $0.30 + $0.75 = $1.05
    assert cost_usd("claude-sonnet-4-6", 100_000, 50_000) == pytest.approx(1.05)


def test_haiku_5_5_long_prompt_tier():
    # <= 100k input: $0.10 / $0.50 per MTok; above: $0.50 / $2.50.
    assert cost_usd("claude-haiku-5-5", 100_000, 0) == pytest.approx(0.01)
    assert cost_usd("claude-haiku-5-5", 200_000, 10_000) == pytest.approx(0.1 + 0.025)


def test_cost_unknown_model_is_none():
    # None, not 0: the report should say the cost is unknown, not $0.00.
    assert cost_usd("claude-gpt-9", 1000, 1000) is None


def test_cost_zero_tokens():
    assert cost_usd("claude-haiku-5-5", 0, 0) == 0.0


def test_prices_table_well_formed():
    for model, p in PRICES.items():
        assert 0 <= p.input_per_mtok <= p.output_per_mtok, model
        if p.long_threshold_tokens is not None:
            assert p.long_input_per_mtok and p.long_output_per_mtok, model
