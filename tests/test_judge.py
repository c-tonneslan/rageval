"""Judge behaviour against a fake Anthropic client: no network, no key."""

from types import SimpleNamespace

import pytest

from rageval.judge import ClaimVerdict, Judge, _Correctness, _FactSupport, _Faithfulness
from rageval.models import Source


class FakeMessages:
    def __init__(self, parsed, stop_reason="end_turn"):
        self.parsed = parsed
        self.stop_reason = stop_reason
        self.calls: list[dict] = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            parsed_output=self.parsed,
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
        )


def make_judge(parsed, stop_reason="end_turn", model="claude-haiku-5-5") -> tuple[Judge, FakeMessages]:
    j = Judge(model=model, api_key="test-key")
    fake = FakeMessages(parsed, stop_reason)
    j.client = SimpleNamespace(messages=fake)
    return j, fake


SOURCES = [Source(id="s1", text="The bridge opened in 1932."), Source(id="s2", text="It is 503 m long.")]


def test_faithfulness_grades_the_answer_and_drops_invented_source_ids():
    claims = [
        ClaimVerdict(claim="opened in 1932", supported=True, source_ids=["s1", "made-up"]),
        ClaimVerdict(claim="painted red", supported=False),
    ]
    j, fake = make_judge(_Faithfulness(claims=claims))
    out, call = j.faithfulness("It opened in 1932 and is painted red.", SOURCES)
    assert out is not None and [c.supported for c in out] == [True, False]
    assert out[0].source_ids == ["s1"]
    # The answer itself is what gets judged.
    assert "painted red" in fake.calls[0]["messages"][0]["content"]
    assert fake.calls[0]["output_format"] is _Faithfulness
    assert call.cost == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1e6)


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_no_verdict_is_none_not_zero(stop_reason):
    j, _ = make_judge(_Correctness(verdict=True, reason="ok"), stop_reason=stop_reason)
    verdict, _ = j.correctness("a", "b")
    assert verdict is None


def test_context_recall_rejects_wrong_length():
    j, _ = make_judge(_FactSupport(supported=[True]))
    found, _ = j.context_recall(["fact one", "fact two"], SOURCES)
    assert found is None


def test_context_recall_ok():
    j, _ = make_judge(_FactSupport(supported=[True, False]))
    found, _ = j.context_recall(["fact one", "fact two"], SOURCES)
    assert found == [True, False]


def test_no_sampling_params_and_effort_only_where_supported():
    j, fake = make_judge(_Correctness(verdict=True, reason="ok"))
    j.correctness("a", "b")
    sent = fake.calls[0]
    assert "temperature" not in sent
    assert sent["output_config"] == {"effort": "low"}

    old, fake_old = make_judge(_Correctness(verdict=True, reason="ok"), model="claude-haiku-4-5")
    old.correctness("a", "b")
    assert "output_config" not in fake_old.calls[0]


def test_unknown_model_cost_is_none():
    j, _ = make_judge(_Correctness(verdict=True, reason="ok"), model="claude-future-9")
    _, call = j.correctness("a", "b")
    assert call.cost is None
