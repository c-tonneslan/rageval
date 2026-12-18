"""Deterministic retrieval metrics. No LLM calls in here."""

from __future__ import annotations

from .models import Source


def hit_at_k(retrieved: list[Source], gold_ids: list[str], k: int) -> bool:
    """True if any gold id appears in the first k retrieved sources."""
    if not gold_ids:
        return False
    top_ids = {s.id for s in retrieved[:k]}
    return any(g in top_ids for g in gold_ids)


def reciprocal_rank(retrieved: list[Source], gold_ids: list[str]) -> float:
    """1 / (rank of first gold id), or 0 if none of them appear at all."""
    if not gold_ids:
        return 0.0
    gold = set(gold_ids)
    for idx, src in enumerate(retrieved):
        if src.id in gold:
            return 1.0 / (idx + 1)
    return 0.0


def citation_precision(cited_ids: list[str] | None, supporting_ids: set[str]) -> float | None:
    """Of the ids the answer cites, what fraction are actually supporting?

    A source is supporting if the faithfulness judge found it states at least
    one of the answer's supported claims. Returns None if nothing was cited
    (precision is undefined, not zero).
    """
    if not cited_ids:
        return None
    hits = sum(1 for cid in cited_ids if cid in supporting_ids)
    return hits / len(cited_ids)


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile, 0 <= p <= 100. Empty list returns 0."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * p / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1 - frac) + s[hi] * frac
