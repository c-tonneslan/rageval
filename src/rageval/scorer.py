"""Run a pipeline over an eval set and aggregate the metrics."""

from __future__ import annotations

import time

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from .judge import Judge
from .load import PipelineFn
from .metrics import citation_precision, hit_at_k, percentile, reciprocal_rank
from .models import EvalItem, ItemScore, RunSummary, TagBreakdown


def score(
    pipeline: PipelineFn,
    pipeline_name: str,
    items: list[EvalItem],
    eval_name: str,
    judge: Judge | None = None,
    judge_faithfulness: bool = True,
    judge_correctness: bool = True,
    console: Console | None = None,
) -> RunSummary:
    """Drive the pipeline over each item and roll up metrics.

    The pipeline is responsible for its own retrieval + answer. We just time
    each call, collect the sources, and ask the judge (if provided) about
    faithfulness, context recall, and correctness.
    """
    console = console or Console()
    judge_in = 0
    judge_out = 0
    judge_cost = 0.0
    cost_complete = True

    scores: list[ItemScore] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"eval {eval_name}", total=len(items))
        for item in items:
            sc = ItemScore(item_id=item.id, query=item.query, tags=list(item.tags))
            t0 = time.perf_counter()
            try:
                ans = pipeline(item.query)
            except Exception as e:
                sc.error = f"pipeline raised: {type(e).__name__}: {e}"
                sc.latency_ms = (time.perf_counter() - t0) * 1000
                scores.append(sc)
                progress.advance(task)
                continue
            sc.latency_ms = (time.perf_counter() - t0) * 1000
            sc.answer = ans.answer
            sc.sources = ans.sources
            sc.cited_ids = ans.cited_ids

            if item.gold_doc_ids:
                sc.hit_at_1 = hit_at_k(ans.sources, item.gold_doc_ids, 1)
                sc.hit_at_3 = hit_at_k(ans.sources, item.gold_doc_ids, 3)
                sc.hit_at_5 = hit_at_k(ans.sources, item.gold_doc_ids, 5)
                sc.mrr = reciprocal_rank(ans.sources, item.gold_doc_ids)

            def record(call) -> None:
                nonlocal judge_in, judge_out, judge_cost, cost_complete
                judge_in += call.input_tokens
                judge_out += call.output_tokens
                if call.cost is None:
                    cost_complete = False
                else:
                    judge_cost += call.cost

            if judge is not None and judge_faithfulness and ans.answer.strip() and ans.sources:
                claims, call = judge.faithfulness(ans.answer, ans.sources)
                record(call)
                if claims is None:
                    sc.judge_failures += 1
                elif claims:
                    sc.faithfulness = sum(c.supported for c in claims) / len(claims)
                    # A source supports the answer if it states a supported claim.
                    supporting = {sid for c in claims if c.supported for sid in c.source_ids}
                    sc.citation_precision = citation_precision(ans.cited_ids, supporting)

            if judge is not None and judge_faithfulness and item.key_facts and ans.sources:
                found, call = judge.context_recall(item.key_facts, ans.sources)
                record(call)
                if found is None:
                    sc.judge_failures += 1
                else:
                    sc.context_recall = sum(found) / len(found)

            if judge is not None and judge_correctness and item.gold_answer:
                verdict, call = judge.correctness(ans.answer, item.gold_answer)
                record(call)
                if verdict is None:
                    sc.judge_failures += 1
                else:
                    sc.correctness = float(verdict)

            scores.append(sc)
            progress.advance(task)

    return _aggregate(
        scores=scores,
        pipeline_name=pipeline_name,
        eval_name=eval_name,
        judge_model=judge.model if judge else "none",
        judge_in=judge_in,
        judge_out=judge_out,
        judge_cost=judge_cost,
        cost_complete=cost_complete,
    )


def _aggregate(
    scores: list[ItemScore],
    pipeline_name: str,
    eval_name: str,
    judge_model: str,
    judge_in: int,
    judge_out: int,
    judge_cost: float,
    cost_complete: bool = True,
) -> RunSummary:
    n = len(scores)
    errors = sum(1 for s in scores if s.error)

    def mean(getter) -> float | None:
        vals = [v for v in (getter(s) for s in scores) if v is not None]
        return sum(vals) / len(vals) if vals else None

    summary = RunSummary(
        pipeline=pipeline_name,
        model=judge_model,
        eval_set=eval_name,
        n_items=n,
        n_errors=errors,
        retrieval_hit_at_1=mean(lambda s: float(s.hit_at_1) if s.hit_at_1 is not None else None),
        retrieval_hit_at_3=mean(lambda s: float(s.hit_at_3) if s.hit_at_3 is not None else None),
        retrieval_hit_at_5=mean(lambda s: float(s.hit_at_5) if s.hit_at_5 is not None else None),
        retrieval_mrr=mean(lambda s: s.mrr),
        avg_faithfulness=mean(lambda s: s.faithfulness),
        avg_context_recall=mean(lambda s: s.context_recall),
        avg_correctness=mean(lambda s: s.correctness),
        avg_citation_precision=mean(lambda s: s.citation_precision),
        p50_latency_ms=percentile([s.latency_ms for s in scores], 50.0),
        p95_latency_ms=percentile([s.latency_ms for s in scores], 95.0),
        total_input_tokens=judge_in,
        total_output_tokens=judge_out,
        total_cost_usd=judge_cost,
        cost_complete=cost_complete,
        judge_failures=sum(s.judge_failures for s in scores),
        by_tag=_by_tag(scores),
        items=scores,
    )
    return summary


def _by_tag(scores: list[ItemScore]) -> dict[str, TagBreakdown]:
    """Aggregate the same metrics as the top-level run, but per cohort tag.

    Items with multiple tags contribute to every tag's bucket. Items with
    no tags don't appear here at all; the top-level RunSummary is the
    aggregate for "all items".
    """
    by_tag: dict[str, list[ItemScore]] = {}
    for s in scores:
        for t in s.tags:
            by_tag.setdefault(t, []).append(s)

    out: dict[str, TagBreakdown] = {}
    for tag, group in sorted(by_tag.items()):
        def m(getter, g=group):
            vals = [v for v in (getter(s) for s in g) if v is not None]
            return sum(vals) / len(vals) if vals else None

        out[tag] = TagBreakdown(
            tag=tag,
            n_items=len(group),
            hit_at_1=m(lambda s: float(s.hit_at_1) if s.hit_at_1 is not None else None),
            hit_at_3=m(lambda s: float(s.hit_at_3) if s.hit_at_3 is not None else None),
            hit_at_5=m(lambda s: float(s.hit_at_5) if s.hit_at_5 is not None else None),
            mrr=m(lambda s: s.mrr),
            faithfulness=m(lambda s: s.faithfulness),
            context_recall=m(lambda s: s.context_recall),
            correctness=m(lambda s: s.correctness),
            citation_precision=m(lambda s: s.citation_precision),
        )
    return out
