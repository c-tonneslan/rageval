# rageval

A practical RAG evaluation harness. Hand it a pipeline that exposes `answer(query)` and an eval set, get a scorecard: retrieval hit@k, MRR, faithfulness, context recall, citation precision, answer correctness, latency, and cost. Console table, JSON, or HTML report.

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
└────────────────────┴─────────┘
```

Retrieval metrics for the bundled BM25 example (`examples/algorithms/`). The
judge-scored rows (faithfulness, context recall, correctness, citation
precision) appear when you run with `ANTHROPIC_API_KEY` set; numbers for this
example will be added here once a run with the v0.2 judge is committed.

Built because every RAG demo I've read claims it works, and none of them say how they measured it. rageval is the missing measurement step: write a pipeline, write a small gold set, run rageval, see where it actually breaks.

## Install

```bash
git clone https://github.com/c-tonneslan/rageval
cd rageval
pip install -e .            # or -e '.[example]' for the bundled example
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

The judge uses `claude-haiku-5-5` by default (override with `--judge-model`). Set `ANTHROPIC_API_KEY` in your env or pass `--no-judge`.

Need a floor to compare against? `rageval --baseline my_eval.jsonl` runs a no-op pipeline that returns no sources. If your real RAG only marginally beats those numbers, the headline metrics are mostly judge noise rather than retrieval signal.

## What it measures

| Metric | What it means | Needs |
|---|---|---|
| `hit@k` | Did any gold doc id appear in the top-k retrieved? | `gold_doc_ids` |
| `MRR` | 1 / (rank of first gold doc) | `gold_doc_ids` |
| `faithfulness` | The judge splits the **answer** into claims; fraction the retrieved sources support | an answer + judge |
| `context recall` | Fraction of the gold `key_facts` present in the retrieved sources | `key_facts` + judge |
| `correctness` | Pairwise judge: does the answer agree with `gold_answer`? (0/1) | `gold_answer` + judge |
| `citation precision` | Of cited sources, fraction that state at least one supported claim | `cited_ids` + judge |
| `latency` | p50 + p95 of the pipeline call | always |
| `cost` | USD spent on judge calls (marked partial if the judge model has no price entry) | judge |
| `judge failures` | Judge calls with no usable verdict (refusal, truncation). Those metrics are left out, never scored 0 | judge |

Pipeline-side cost (the cost of the actual RAG answer call) is up to the pipeline to track. rageval only bills the judge calls it makes.

## Why these metrics and not others

**hit@k vs nDCG.** I have small gold sets (10-100 questions) and no per-document relevance grades. With one gold doc per question, nDCG and MAP collapse to MRR / hit@k. Adding rank-weighting on a 10-question set is false precision.

**Faithfulness as supported-claims.** Asking a judge "is this answer faithful" is a single noisy bit. Asking it to split the answer into claims and grade each against the sources gives N bits per call and tracks the real failure mode: the answer says something the sources don't.

**Faithfulness vs context recall.** They answer different questions. Faithfulness reads the answer (did it make things up?); context recall reads the gold facts (did retrieval surface what was needed?). Before v0.2, rageval reported context recall under the name faithfulness.

**Structured judge output.** Judge calls use structured outputs, so verdicts are validated objects instead of parsed text. A refusal or truncated response counts as a judge failure, never as a silent 0.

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
  judge.py        LLM-as-judge (faithfulness, context recall, correctness) via structured outputs
  pricing.py      Per-token USD for the Claude judge models
  scorer.py       Drive the pipeline through items, aggregate metrics
  report.py       Console (rich), JSON, HTML reports
  cli.py          Typer entrypoint
examples/algorithms/
  corpus.json     15 short algorithm docs
  pipeline.py     BM25 + Claude pipeline
  eval.jsonl      10-question gold set
tests/            unit tests (no API key needed)
```

## Tests

```bash
pip install 'rageval[dev]'
pytest
```

The judge is tested against a fake client (request shape, refusals, truncation, invented source ids), and the scorer end to end with a scripted judge, so nothing needs an API key.

## Programmatic use

```python
from rageval import score, Judge
from rageval.load import load_eval

items = load_eval("my_eval.jsonl")
judge = Judge()  # claude-haiku-5-5; Judge(model=...) to override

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

- Calibrate the judge against human labels and report agreement.
- Cost tracking for the pipeline itself, not just the judge.
- Multi-pipeline comparison reports (run two pipelines on the same eval set, show side by side).
- Caching judge verdicts by (claim, sources_hash) so repeated runs don't re-pay.

## License

MIT.
