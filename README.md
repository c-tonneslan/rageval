# rageval

A practical RAG evaluation harness. Hand it a pipeline that exposes `answer(query)` and an eval set, get a scorecard: retrieval hit@k, MRR, faithfulness, citation precision, answer correctness, latency, and cost. Console table, JSON, or HTML report.

```
   stub_pipeline on eval
┏━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┓
┃ Metric             ┃   Value ┃
┡━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━┩
│ Items              │      10 │
│ Retrieval hit@1    │   90.0% │
│ Retrieval hit@3    │  100.0% │
│ Retrieval hit@5    │  100.0% │
│ Retrieval MRR      │   0.950 │
│ Faithfulness       │   95.0% │
│ Correctness        │   90.0% │
│ Citation precision │   88.9% │
│ Latency p50        │  843 ms │
│ Latency p95        │  1402 ms│
│ Judge cost         │ $0.0143 │
└────────────────────┴─────────┘
```

Built because every RAG demo I've read claims it works, and none of them say how they measured it. rageval is the missing measurement step: write a pipeline, write a small gold set, run rageval, see where it actually breaks.

## Install

```bash
pip install rageval
# or, with the bundled algorithms example
pip install 'rageval[example]'
```

Python 3.11+.

## Quickstart

Two inputs: a pipeline file and a JSONL eval set.

A pipeline is any Python file that exports either an `answer(query)` function or a class called `Pipeline` with an `answer` method. The return value must be a dict (or `PipelineAnswer`) of the shape:

```python
{
    "answer": "...",                                # the model's answer text
    "sources": [{"id": "...", "text": "..."}, ...], # retrieved sources
    "cited_ids": ["...", ...],                      # ids the answer cites (optional)
}
```

An eval set is JSONL with one item per line:

```jsonl
{"id": "q01", "query": "What's the time complexity of binary search?", "gold_answer": "O(log n).", "gold_doc_ids": ["binary_search"], "key_facts": ["Binary search runs in O(log n) time."]}
```

All four fields beyond `id` and `query` are optional. Retrieval metrics need `gold_doc_ids`. Faithfulness needs `key_facts`. Correctness needs `gold_answer`.

Items can also carry a `tags` list. When any item is tagged, the scorecard adds a "by tag" table so you can see whether a regression is global or concentrated in one cohort (e.g. multi-hop questions vs. lookups):

```jsonl
{"id": "q01", "query": "...", "tags": ["complexity", "easy"]}
{"id": "q02", "query": "...", "tags": ["edge-case", "hard"]}
```

Run it:

```bash
rageval my_pipeline.py my_eval.jsonl
# add --html report.html for a per-question HTML breakdown
# add --no-judge to skip the LLM-as-judge passes (retrieval metrics only)
```

The judge uses `claude-haiku-4-5` by default. Set `ANTHROPIC_API_KEY` in your env or pass `--no-judge`.

Need a floor to compare against? `rageval --baseline my_eval.jsonl` runs a no-op pipeline that returns no sources. If your real RAG only marginally beats those numbers, the headline metrics are mostly judge noise rather than retrieval signal.

## What it measures

| Metric | What it means | Needs |
|---|---|---|
| `hit@k` | Did any gold doc id appear in the top-k retrieved? | `gold_doc_ids` |
| `MRR` | 1 / (rank of first gold doc) | `gold_doc_ids` |
| `faithfulness` | Fraction of `key_facts` supported by the retrieved sources (LLM judge) | `key_facts` + judge |
| `correctness` | Pairwise judge: does the answer agree with `gold_answer`? (0/1) | `gold_answer` + judge |
| `citation precision` | Of cited sources, what fraction support the answer? | `cited_ids` + judge |
| `latency` | p50 + p95 of the pipeline call | always |
| `cost` | USD spent on judge calls | judge |

Pipeline-side cost (the cost of the actual RAG answer call) is up to the pipeline to track. rageval only bills the judge calls it makes.

## Why these metrics and not others

**hit@k vs nDCG.** I have small gold sets (10-100 questions) and no per-document relevance grades. With one gold doc per question, nDCG and MAP collapse to MRR / hit@k. Adding rank-weighting on a 10-question set is false precision.

**Faithfulness as supported-claims.** Asking a judge "is this answer faithful" is a single noisy bit. Asking "for each of these N claims, is it supported by these sources" is N coupled bits, which gives more signal per call and tracks the real failure mode (claim not in sources).

**Correctness as 0/1.** Continuous grades from a judge correlate poorly across runs. Binary judgments are stable and combine cleanly via averaging.

**No BLEU/ROUGE.** They measure surface overlap, not semantic agreement. Useless for "did the model get the same fact a different way?"

## Example: BM25 + Claude over a tiny algorithms corpus

The `examples/algorithms/` directory has a bundled pipeline and 10-question eval set so you can see the end-to-end output without writing a thing:

```bash
pip install 'rageval[example]'
export ANTHROPIC_API_KEY=sk-ant-...

rageval examples/algorithms/pipeline.py examples/algorithms/eval.jsonl --html /tmp/report.html
```

The pipeline does BM25 over 15 short docs on classic algorithms, hands the top-5 to Claude Haiku, parses out `[id]` citation markers. The gold set covers complexity, properties, constraints, and applications. BM25 baseline hits 90% recall@1 on the gold set; the algorithm name almost always appears in the question.

## Project layout

```
src/rageval/
  models.py       Public types (PipelineAnswer, EvalItem, ItemScore, RunSummary, Source)
  load.py         Load a pipeline module + a JSONL eval set
  metrics.py      hit@k, MRR, citation_precision, percentile (no LLM calls)
  judge.py        LLM-as-judge for faithfulness + correctness, robust to wandering format
  pricing.py      Per-token USD for the Claude judge models
  scorer.py       Drive the pipeline through items, aggregate metrics
  report.py       Console (rich), JSON, HTML reports
  cli.py          Typer entrypoint
examples/algorithms/
  corpus.json     15 short algorithm docs
  pipeline.py     BM25 + Claude pipeline
  eval.jsonl      10-question gold set
tests/            27 unit tests
```

## Tests

```bash
pip install 'rageval[dev]'
pytest
```

The judge module is tested at the parser layer (the part where the model can wander off format); the metric and scorer modules are covered with unit tests that don't need an API key.

## Programmatic use

```python
from rageval import score, Judge
from rageval.load import load_eval

items = load_eval("my_eval.jsonl")
judge = Judge(model="claude-haiku-4-5")

from my_pipeline import answer
summary = score(
    pipeline=answer,
    pipeline_name="my-rag-v3",
    items=items,
    eval_name="release-eval",
    judge=judge,
)

print(summary.retrieval_hit_at_5, summary.avg_faithfulness)
```

## What's next

- Per-source faithfulness (one judge call per source) instead of the v0.1 "any-support" shortcut.
- Cost tracking for the pipeline itself, not just the judge.
- Multi-pipeline comparison reports (run two pipelines on the same eval set, show side by side).
- Caching judge verdicts by (claim, sources_hash) so repeated runs don't re-pay.

## License

MIT.
