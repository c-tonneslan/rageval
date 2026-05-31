"""LLM-as-judge implementations.

Faithfulness asks the judge to grade each provided claim against the
retrieved sources and return a 0/1 verdict per claim.

Correctness pairs the candidate answer against the gold answer and asks
for a single 0/1 verdict on whether they agree.

The judge runs Claude Haiku by default since it's cheap and consistent
enough for binary verdicts. Caller can pass any model id.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from anthropic import Anthropic

from .models import Source
from .pricing import cost_usd


@dataclass
class JudgeCall:
    input_tokens: int
    output_tokens: int
    cost: float


FAITHFULNESS_SYSTEM = """You are an evaluator grading whether each provided claim is supported by the retrieved sources.

For each claim, answer with a single 0 or 1:
- 1 if the sources clearly support the claim
- 0 otherwise (no support, contradicted, or only weakly suggested)

Return a JSON array, one number per claim, in the same order. Nothing else.
"""

CORRECTNESS_SYSTEM = """You compare a candidate answer against a reference answer and decide whether they agree on the question.

Output a single JSON object with two fields:
{"verdict": 0 or 1, "reason": "short explanation"}

Rules:
- 1 if the candidate communicates the same essential fact(s) as the reference.
- 0 if it contradicts, omits a key fact, or shifts the topic.
- Style, length, and word choice differences are fine. We care about substance.
"""


class Judge:
    def __init__(self, model: str = "claude-haiku-4-5", api_key: str | None = None):
        self.model = model
        self.client = Anthropic(api_key=api_key) if api_key else Anthropic()

    def faithfulness(
        self,
        claims: list[str],
        sources: list[Source],
    ) -> tuple[list[int], JudgeCall]:
        """For each claim, 0 or 1 whether the sources support it."""
        if not claims:
            return [], JudgeCall(0, 0, 0.0)

        srcs_block = "\n\n".join(f"[{i + 1}] id={s.id}\n{s.text}" for i, s in enumerate(sources))
        claims_block = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
        user = f"Sources:\n{srcs_block}\n\nClaims:\n{claims_block}"
        res = self.client.messages.create(
            model=self.model,
            max_tokens=256,
            system=FAITHFULNESS_SYSTEM,
            messages=[{"role": "user", "content": user}],
        )
        text = _first_text(res.content)
        verdicts = _parse_int_array(text, expected_len=len(claims))
        call = JudgeCall(
            input_tokens=res.usage.input_tokens,
            output_tokens=res.usage.output_tokens,
            cost=cost_usd(self.model, res.usage.input_tokens, res.usage.output_tokens),
        )
        return verdicts, call

    def correctness(self, candidate: str, gold: str) -> tuple[int, JudgeCall]:
        """0 or 1 whether candidate agrees with gold on the question."""
        user = f"Reference answer:\n{gold}\n\nCandidate answer:\n{candidate}"
        res = self.client.messages.create(
            model=self.model,
            max_tokens=200,
            system=CORRECTNESS_SYSTEM,
            messages=[{"role": "user", "content": user}],
        )
        text = _first_text(res.content)
        verdict = _parse_verdict_obj(text)
        call = JudgeCall(
            input_tokens=res.usage.input_tokens,
            output_tokens=res.usage.output_tokens,
            cost=cost_usd(self.model, res.usage.input_tokens, res.usage.output_tokens),
        )
        return verdict, call


def _first_text(blocks) -> str:
    for b in blocks:
        if getattr(b, "type", None) == "text":
            return b.text
    return ""


def _parse_int_array(text: str, expected_len: int) -> list[int]:
    """Parse '[1, 0, 1]' robustly. Fall back to zeros if the model wandered."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text).rstrip("`").rstrip()
    try:
        arr = json.loads(text)
        if isinstance(arr, list) and all(v in (0, 1) for v in arr):
            return [int(v) for v in arr[:expected_len]] + [0] * max(
                0, expected_len - len(arr)
            )
    except json.JSONDecodeError:
        pass
    # Best-effort regex: find every standalone 0 or 1
    nums = [int(m.group()) for m in re.finditer(r"\b[01]\b", text)]
    if len(nums) >= expected_len:
        return nums[:expected_len]
    return nums + [0] * (expected_len - len(nums))


def _parse_verdict_obj(text: str) -> int:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text).rstrip("`").rstrip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            v = obj.get("verdict")
            if v in (0, 1):
                return int(v)
    except json.JSONDecodeError:
        pass
    m = re.search(r'"verdict"\s*:\s*([01])', text)
    if m:
        return int(m.group(1))
    return 0
