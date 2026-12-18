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


def test_score_breaks_down_by_tag():
    # Two cohorts. "easy" items both hit at 1, "hard" misses outright.
    # by_tag should report hit@1 = 1.0 for easy and 0.0 for hard.
    items = [
        EvalItem(
            id="q1",
            query="What is the time complexity of binary search?",
            gold_doc_ids=["binary_search"],
            tags=["easy", "complexity"],
        ),
        EvalItem(
            id="q2",
            query="When does quicksort go quadratic?",
            gold_doc_ids=["quicksort"],
            tags=["easy"],
        ),
        EvalItem(
            id="q3",
            query="Are dragons real?",
            gold_doc_ids=["mythology"],
            tags=["hard"],
        ),
    ]
    summary = score(
        pipeline=_stub_pipeline,
        pipeline_name="stub",
        items=items,
        eval_name="test",
        judge=None,
    )

    assert set(summary.by_tag) == {"easy", "hard", "complexity"}

    easy = summary.by_tag["easy"]
    assert easy.n_items == 2
    assert easy.hit_at_1 == 1.0
    assert easy.mrr == 1.0
    # No judge in this run, so judge-derived fields stay None per tag.
    assert easy.faithfulness is None
    assert easy.correctness is None

    hard = summary.by_tag["hard"]
    assert hard.n_items == 1
    assert hard.hit_at_1 == 0.0
    assert hard.mrr == 0.0

    # Items carrying multiple tags appear under every one of their tags.
    complexity = summary.by_tag["complexity"]
    assert complexity.n_items == 1
    assert complexity.hit_at_1 == 1.0

    # ItemScore should carry its tags through so callers don't have to
    # join back to the original EvalItem.
    q1 = next(s for s in summary.items if s.item_id == "q1")
    assert q1.tags == ["easy", "complexity"]


def test_score_by_tag_empty_when_no_tags():
    items = [
        EvalItem(id="q1", query="x", gold_doc_ids=["x"]),
        EvalItem(id="q2", query="y", gold_doc_ids=["y"]),
    ]
    summary = score(
        pipeline=_stub_pipeline,
        pipeline_name="stub",
        items=items,
        eval_name="test",
        judge=None,
    )
    assert summary.by_tag == {}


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


class _FakeJudge:
    """Scripted judge: supports a claim if its text mentions the cited source."""

    model = "fake-judge"

    def __init__(self, fail_correctness: bool = False):
        self.fail_correctness = fail_correctness
        self.faithfulness_inputs: list[str] = []

    def faithfulness(self, answer, sources):
        from rageval.judge import ClaimVerdict, JudgeCall

        self.faithfulness_inputs.append(answer)
        top = sources[0].id
        claims = [
            ClaimVerdict(claim=f"{top} is the answer", supported=True, source_ids=[top]),
            ClaimVerdict(claim="it was invented in 1066", supported=False),
        ]
        return claims, JudgeCall(10, 5, None)  # unknown price

    def context_recall(self, facts, sources):
        from rageval.judge import JudgeCall

        return [True] * (len(facts) - 1) + [False], JudgeCall(10, 5, 0.001)

    def correctness(self, candidate, gold):
        from rageval.judge import JudgeCall

        return (None if self.fail_correctness else True), JudgeCall(10, 5, 0.001)


def _cite_all_pipeline(query: str) -> PipelineAnswer:
    ans = _stub_pipeline(query)
    # Cite the right source and a decoy, so citation precision is 1/2.
    return ans.model_copy(update={"cited_ids": [s.id for s in ans.sources[:2]]})


def test_judge_metrics_read_the_answer_and_count_failures():
    judge = _FakeJudge(fail_correctness=True)
    items = [
        EvalItem(
            id="q1",
            query="What is binary search?",
            gold_doc_ids=["binary_search"],
            key_facts=["halves the range", "needs sorted input"],
            gold_answer="It repeatedly halves a sorted range.",
        )
    ]
    summary = score(_cite_all_pipeline, "stub", items, "test", judge=judge)
    item = summary.items[0]

    assert judge.faithfulness_inputs == ["binary_search is the answer."]
    assert item.faithfulness == 0.5  # 1 of 2 claims supported
    assert item.context_recall == 0.5  # 1 of 2 gold facts retrieved
    # Cited binary_search (supports a claim) and hash_table (doesn't).
    assert item.citation_precision == 0.5
    # A failed judgment is a failure, not a 0.
    assert item.correctness is None
    assert summary.judge_failures == 1
    # One call had no known price, so the total is marked partial.
    assert summary.cost_complete is False
    assert summary.total_cost_usd == 0.002
