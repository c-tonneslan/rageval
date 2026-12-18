"""LLM-as-judge implementations.

Three judgments, each one structured-output call:

- **faithfulness** reads the *answer*: it splits the answer into atomic claims
  and grades each against the retrieved sources, naming the sources that
  support it. Those per-claim source ids also drive citation precision.
- **context recall** reads the *gold key facts*: it grades whether each fact
  appears in the retrieved sources. That measures retrieval, not the answer.
- **correctness** compares the candidate answer with the gold answer.

Responses are constrained with structured outputs (``messages.parse`` with a
Pydantic schema), so there is no free-text parsing. When the judge can't give a
verdict (refusal, truncation, or a response that doesn't match the item), the
method returns ``None`` and the scorer counts a judge failure; it never turns a
failed judgment into a silent score of 0.

Claude Haiku 5.5 is the default: cheap and consistent enough for binary
verdicts. Sampling parameters (temperature) are not set: current models reject
non-default values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

from anthropic import Anthropic
from pydantic import BaseModel, Field

from .models import Source
from .pricing import cost_usd

DEFAULT_JUDGE_MODEL = "claude-haiku-5-5"

# `output_config.effort` is rejected by these older judge models.
_NO_EFFORT_PREFIXES = ("claude-haiku-4", "claude-sonnet-4-5", "claude-3")


@dataclass
class JudgeCall:
    input_tokens: int
    output_tokens: int
    cost: float | None  # None when the model isn't in the price table


class ClaimVerdict(BaseModel):
    claim: str
    supported: bool
    source_ids: list[str] = Field(default_factory=list)


class _Faithfulness(BaseModel):
    claims: list[ClaimVerdict]


class _FactSupport(BaseModel):
    supported: list[bool]


class _Correctness(BaseModel):
    verdict: bool
    reason: str


FAITHFULNESS_SYSTEM = """You check whether an answer is grounded in the sources it was given.

1. Split the answer into its atomic factual claims (one checkable fact each).
   Skip hedges, greetings, and statements that make no factual claim.
2. For each claim, set supported=true only if the sources clearly state it.
   Weak suggestion, contradiction, or no mention means supported=false.
3. For supported claims, list the id of every source that states it.
   Use the exact ids shown in the source headers.
"""

CONTEXT_RECALL_SYSTEM = """You check whether retrieved sources contain a list of facts.

For each fact, in order, answer true only if the sources clearly state it,
false otherwise. Return exactly one boolean per fact.
"""

CORRECTNESS_SYSTEM = """You compare a candidate answer against a reference answer.

verdict=true if the candidate communicates the same essential fact(s) as the
reference; false if it contradicts it, omits a key fact, or shifts the topic.
Style, length, and wording don't matter, only substance. Keep the reason short.
"""

T = TypeVar("T", bound=BaseModel)


def _sources_block(sources: list[Source]) -> str:
    return "\n\n".join(f"<source id={s.id!r}>\n{s.text}\n</source>" for s in sources)


class Judge:
    def __init__(
        self,
        model: str = DEFAULT_JUDGE_MODEL,
        api_key: str | None = None,
        effort: str | None = "low",
    ):
        self.model = model
        self.client = Anthropic(api_key=api_key) if api_key else Anthropic()
        self.effort = None if model.startswith(_NO_EFFORT_PREFIXES) else effort

    def _ask(self, system: str, user: str, schema: type[T]) -> tuple[T | None, JudgeCall]:
        kwargs = {}
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        res = self.client.messages.parse(
            model=self.model,
            # Current models think by default and thinking counts toward
            # max_tokens; leave room so the verdict isn't truncated.
            max_tokens=8000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
            **kwargs,
        )
        call = JudgeCall(
            input_tokens=res.usage.input_tokens,
            output_tokens=res.usage.output_tokens,
            cost=cost_usd(self.model, res.usage.input_tokens, res.usage.output_tokens),
        )
        if res.stop_reason != "end_turn":
            return None, call  # refusal or max_tokens: no trustworthy verdict
        return res.parsed_output, call

    def faithfulness(
        self, answer: str, sources: list[Source]
    ) -> tuple[list[ClaimVerdict] | None, JudgeCall]:
        """Claims extracted from the answer, each graded against the sources."""
        if not answer.strip() or not sources:
            return [], JudgeCall(0, 0, 0.0)
        user = f"Sources:\n{_sources_block(sources)}\n\nAnswer:\n{answer}"
        parsed, call = self._ask(FAITHFULNESS_SYSTEM, user, _Faithfulness)
        if parsed is None:
            return None, call
        known = {s.id for s in sources}
        for c in parsed.claims:  # drop ids the judge invented
            c.source_ids = [sid for sid in c.source_ids if sid in known]
        return parsed.claims, call

    def context_recall(
        self, facts: list[str], sources: list[Source]
    ) -> tuple[list[bool] | None, JudgeCall]:
        """One verdict per gold fact: is it present in the retrieved sources?"""
        if not facts:
            return [], JudgeCall(0, 0, 0.0)
        facts_block = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(facts))
        user = f"Sources:\n{_sources_block(sources)}\n\nFacts:\n{facts_block}"
        parsed, call = self._ask(CONTEXT_RECALL_SYSTEM, user, _FactSupport)
        if parsed is None or len(parsed.supported) != len(facts):
            return None, call
        return parsed.supported, call

    def correctness(self, candidate: str, gold: str) -> tuple[bool | None, JudgeCall]:
        """Whether the candidate agrees with the gold answer."""
        user = f"Reference answer:\n{gold}\n\nCandidate answer:\n{candidate}"
        parsed, call = self._ask(CORRECTNESS_SYSTEM, user, _Correctness)
        return (None if parsed is None else parsed.verdict), call
