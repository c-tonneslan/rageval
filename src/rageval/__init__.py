"""rageval — a practical RAG eval harness."""

from .judge import Judge
from .metrics import citation_precision, hit_at_k, percentile, reciprocal_rank
from .models import (
    EvalItem,
    ItemScore,
    PipelineAnswer,
    RunSummary,
    Source,
)
from .scorer import score

__all__ = [
    "EvalItem",
    "ItemScore",
    "Judge",
    "PipelineAnswer",
    "RunSummary",
    "Source",
    "citation_precision",
    "hit_at_k",
    "percentile",
    "reciprocal_rank",
    "score",
]

__version__ = "0.1.0"
