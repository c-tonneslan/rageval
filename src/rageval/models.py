"""Public types for pipelines and eval sets."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Source(BaseModel):
    """A document fragment a pipeline retrieved."""

    id: str
    text: str
    score: float | None = None


class PipelineAnswer(BaseModel):
    """What a user pipeline must return from answer(query).

    Pipelines may also return a plain dict with the same shape and rageval
    will coerce it.
    """

    answer: str
    sources: list[Source] = Field(default_factory=list)
    cited_ids: list[str] | None = None
    """Subset of sources the answer actually cites. If None, all sources are
    treated as cited."""


class EvalItem(BaseModel):
    """One question in an eval set."""

    id: str
    query: str
    gold_answer: str | None = None
    """Optional: free-text reference answer for the LLM-as-judge."""
    gold_doc_ids: list[str] | None = None
    """Optional: source ids that should appear in retrieval."""
    key_facts: list[str] | None = None
    """Optional: short factual claims the answer must contain.

    Used by the context-recall judge to grade whether each fact is present
    in the retrieved sources.
    """
    tags: list[str] = Field(default_factory=list)


class ItemScore(BaseModel):
    """Per-question result."""

    item_id: str
    query: str
    tags: list[str] = Field(default_factory=list)

    answer: str = ""
    sources: list[Source] = Field(default_factory=list)
    cited_ids: list[str] | None = None

    hit_at_1: bool | None = None
    hit_at_3: bool | None = None
    hit_at_5: bool | None = None
    mrr: float | None = None

    faithfulness: float | None = None
    """Fraction of the answer's own claims that the retrieved sources support (LLM judge)."""
    context_recall: float | None = None
    """Fraction of the gold key_facts present in the retrieved sources (LLM judge)."""
    correctness: float | None = None
    """Pairwise judge of answer vs gold_answer (0..1)."""
    citation_precision: float | None = None
    """Of the cited sources, what fraction support at least one supported claim?"""
    judge_failures: int = 0
    """Judge calls on this item that returned no usable verdict (refusal, truncation,
    or a malformed response). Those metrics stay None rather than counting as 0."""

    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    error: str | None = None


class TagBreakdown(BaseModel):
    """Aggregate metrics for one cohort tag.

    Only metrics that have data for the tag's items appear; everything
    else stays None. This is the same convention the top-level RunSummary
    uses.
    """

    tag: str
    n_items: int

    hit_at_1: float | None = None
    hit_at_3: float | None = None
    hit_at_5: float | None = None
    mrr: float | None = None

    faithfulness: float | None = None
    context_recall: float | None = None
    correctness: float | None = None
    citation_precision: float | None = None


class RunSummary(BaseModel):
    """Aggregate over all items."""

    pipeline: str
    model: str
    eval_set: str
    n_items: int
    n_errors: int

    retrieval_hit_at_1: float | None = None
    retrieval_hit_at_3: float | None = None
    retrieval_hit_at_5: float | None = None
    retrieval_mrr: float | None = None

    avg_faithfulness: float | None = None
    avg_context_recall: float | None = None
    avg_correctness: float | None = None
    avg_citation_precision: float | None = None

    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    cost_complete: bool = True
    """False when some judge model wasn't in the price table, so total_cost_usd
    covers only the calls with known prices."""
    judge_failures: int = 0

    by_tag: dict[str, TagBreakdown] = Field(default_factory=dict)
    """Per-tag breakdown for items that carry one or more tags. Empty when
    the eval set has no tagged items."""

    items: list[ItemScore] = Field(default_factory=list)
