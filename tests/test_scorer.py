"""Drive the scorer end-to-end with a stub pipeline, no judge."""

from rageval.models import EvalItem, PipelineAnswer, Source
from rageval.scorer import score


def _stub_pipeline(query: str) -> PipelineAnswer:
    # Toy logic: returns the algorithm whose id appears in the query, plus two
    # decoys. The fixture below leans on this to verify metrics line up.
    catalog = {
        "binary search": "binary_search",
        "quicksort": "quicksort",
        "merge sort": "merge_sort",
    }
    primary = None
    for needle, doc_id in catalog.items():
        if needle in query.lower():
            primary = doc_id
            break
    if primary:
        sources = [
            Source(id=primary, text=f"about {primary}", score=2.0),
            Source(id="hash_table", text="about hash_table", score=1.0),
            Source(id="bfs", text="about bfs", score=0.5),
        ]
        return PipelineAnswer(
            answer=f"{primary} is the answer.", sources=sources, cited_ids=[primary]
        )
    return PipelineAnswer(answer="not sure", sources=[], cited_ids=[])


def test_score_runs_with_no_judge():
    items = [
        EvalItem(
            id="q1",
            query="What is the time complexity of binary search?",
            gold_doc_ids=["binary_search"],
        ),
        EvalItem(
            id="q2",
            query="When does quicksort go quadratic?",
            gold_doc_ids=["quicksort"],
        ),
        EvalItem(
            id="q3",
            query="Are dragons real?",
            gold_doc_ids=["mythology"],
        ),
    ]
    summary = score(
        pipeline=_stub_pipeline,
        pipeline_name="stub",
        items=items,
        eval_name="test",
        judge=None,
    )
    assert summary.n_items == 3
    assert summary.n_errors == 0
    # q1 + q2 hit at 1, q3 misses entirely → 2/3
    assert abs(summary.retrieval_hit_at_1 - 2 / 3) < 1e-9
    # MRR: 1.0 + 1.0 + 0.0, divided by 3
    assert abs(summary.retrieval_mrr - 2 / 3) < 1e-9
    # No judge means no faithfulness/correctness
    assert summary.avg_faithfulness is None
    assert summary.avg_correctness is None
    assert summary.p95_latency_ms >= summary.p50_latency_ms


def test_score_captures_pipeline_error():
    def bad(query):
        raise RuntimeError("boom")

    items = [EvalItem(id="q1", query="anything", gold_doc_ids=["x"])]
    summary = score(
        pipeline=bad,
        pipeline_name="bad",
        items=items,
        eval_name="t",
        judge=None,
    )
    assert summary.n_errors == 1
    assert summary.items[0].error is not None
    assert "boom" in summary.items[0].error
