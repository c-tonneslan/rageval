"""Console + HTML reporters for a RunSummary."""

from __future__ import annotations

import html
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .models import RunSummary


def to_console(summary: RunSummary, console: Console | None = None) -> None:
    console = console or Console()
    table = Table(title=f"{summary.pipeline} on {summary.eval_set}")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    def fmt(v: float | None, pct: bool = True, places: int = 1) -> str:
        if v is None:
            return "—"
        return f"{v * 100:.{places}f}%" if pct else f"{v:.{places}f}"

    table.add_row("Items", str(summary.n_items))
    if summary.n_errors:
        table.add_row("Errors", str(summary.n_errors))
    table.add_row("Retrieval hit@1", fmt(summary.retrieval_hit_at_1))
    table.add_row("Retrieval hit@3", fmt(summary.retrieval_hit_at_3))
    table.add_row("Retrieval hit@5", fmt(summary.retrieval_hit_at_5))
    table.add_row("Retrieval MRR", fmt(summary.retrieval_mrr, pct=False, places=3))
    table.add_row("Faithfulness", fmt(summary.avg_faithfulness))
    table.add_row("Context recall", fmt(summary.avg_context_recall))
    table.add_row("Correctness", fmt(summary.avg_correctness))
    table.add_row("Citation precision", fmt(summary.avg_citation_precision))
    table.add_row("Latency p50", f"{summary.p50_latency_ms:.0f} ms")
    table.add_row("Latency p95", f"{summary.p95_latency_ms:.0f} ms")
    cost = f"${summary.total_cost_usd:.4f}"
    if not summary.cost_complete:
        cost += " (partial: judge model not in price table)"
    table.add_row("Judge cost", cost)
    if summary.judge_failures:
        table.add_row("Judge failures", str(summary.judge_failures))
    console.print(table)

    if summary.by_tag:
        # Tag breakdown lives in a second table so the headline scorecard
        # stays a single eyeful. Only metrics that have data for at least
        # one tag appear as columns.
        cohort = Table(title="by tag")
        cohort.add_column("Tag", style="bold")
        cohort.add_column("n", justify="right")
        cols: list[tuple[str, str, bool, int]] = [
            ("hit@1", "hit_at_1", True, 1),
            ("hit@3", "hit_at_3", True, 1),
            ("hit@5", "hit_at_5", True, 1),
            ("MRR", "mrr", False, 3),
            ("faith", "faithfulness", True, 1),
            ("recall", "context_recall", True, 1),
            ("correct", "correctness", True, 1),
            ("cite", "citation_precision", True, 1),
        ]
        active = [
            (label, attr, pct, places)
            for label, attr, pct, places in cols
            if any(getattr(b, attr) is not None for b in summary.by_tag.values())
        ]
        for label, _, _, _ in active:
            cohort.add_column(label, justify="right")
        for tag, b in summary.by_tag.items():
            row = [tag, str(b.n_items)]
            for _, attr, pct, places in active:
                row.append(fmt(getattr(b, attr), pct=pct, places=places))
            cohort.add_row(*row)
        console.print(cohort)


def to_json(summary: RunSummary, path: str | Path) -> None:
    Path(path).write_text(summary.model_dump_json(indent=2))


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>rageval report — {pipeline}</title>
<style>
:root {{ --fg: #1a1a1a; --muted: #555; --line: #e5e5e5; --accent: #c1503a; --bg: #fbfaf7; }}
body {{ font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
       color: var(--fg); background: var(--bg); margin: 0; padding: 32px; line-height: 1.5; }}
h1, h2 {{ margin: 0 0 8px; }}
h1 {{ font-size: 24px; }}
h2 {{ font-size: 16px; color: var(--muted); margin-top: 32px; }}
.summary {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 8px; margin-top: 16px; }}
.stat {{ border: 1px solid var(--line); border-radius: 6px; padding: 12px; background: #fff; }}
.stat .label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
.stat .value {{ font-size: 20px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 16px; font-size: 13px; }}
th, td {{ padding: 6px 10px; text-align: left; border-bottom: 1px solid var(--line); vertical-align: top; }}
th {{ font-weight: 600; background: #f5f3ef; }}
.q {{ font-weight: 500; }}
.muted {{ color: var(--muted); }}
.ok {{ color: #2a7a2a; }}
.bad {{ color: var(--accent); }}
code {{ font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 12px; }}
.sources {{ font-size: 12px; color: var(--muted); }}
footer {{ margin-top: 32px; font-size: 12px; color: var(--muted); border-top: 1px solid var(--line); padding-top: 12px; }}
</style>
</head>
<body>
<h1>rageval — {pipeline}</h1>
<div class="muted">Eval set: {eval_set} · {n_items} items · {n_errors} errors</div>

<div class="summary">
{stats}
</div>

<h2>Per-question</h2>
<table>
<thead>
<tr><th>Q</th><th>Hit@5</th><th>MRR</th><th>Faith</th><th>Correct</th><th>Cite</th><th>Lat ms</th></tr>
</thead>
<tbody>
{rows}
</tbody>
</table>

<footer>
Generated by <a href="https://github.com/c-tonneslan/rageval">rageval</a>.
Judge model: {judge_model}. Total judge cost: {total_cost}.
</footer>
</body>
</html>
"""


def to_html(summary: RunSummary, path: str | Path) -> None:
    stats = []

    def add_stat(label: str, value: str) -> None:
        stats.append(
            f'<div class="stat"><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(value)}</div></div>'
        )

    def fmt_pct(v: float | None) -> str:
        return "—" if v is None else f"{v * 100:.1f}%"

    def fmt_float(v: float | None) -> str:
        return "—" if v is None else f"{v:.3f}"

    add_stat("hit@1", fmt_pct(summary.retrieval_hit_at_1))
    add_stat("hit@3", fmt_pct(summary.retrieval_hit_at_3))
    add_stat("hit@5", fmt_pct(summary.retrieval_hit_at_5))
    add_stat("MRR", fmt_float(summary.retrieval_mrr))
    add_stat("faithfulness", fmt_pct(summary.avg_faithfulness))
    add_stat("context recall", fmt_pct(summary.avg_context_recall))
    add_stat("correctness", fmt_pct(summary.avg_correctness))
    add_stat("citation prec.", fmt_pct(summary.avg_citation_precision))
    add_stat("p50 latency", f"{summary.p50_latency_ms:.0f} ms")
    add_stat("p95 latency", f"{summary.p95_latency_ms:.0f} ms")

    rows = []
    for s in summary.items:
        q = html.escape(s.query)
        hit5 = "✓" if s.hit_at_5 else ("✗" if s.hit_at_5 is False else "—")
        cls5 = "ok" if s.hit_at_5 else ("bad" if s.hit_at_5 is False else "muted")
        mrr = "—" if s.mrr is None else f"{s.mrr:.2f}"
        faith = "—" if s.faithfulness is None else f"{s.faithfulness * 100:.0f}%"
        corr = "—" if s.correctness is None else ("✓" if s.correctness >= 0.5 else "✗")
        corr_cls = "muted" if s.correctness is None else ("ok" if s.correctness >= 0.5 else "bad")
        cite = "—" if s.citation_precision is None else f"{s.citation_precision * 100:.0f}%"
        lat = f"{s.latency_ms:.0f}"
        ans = html.escape(s.answer[:240] + ("…" if len(s.answer) > 240 else ""))
        srcs = " · ".join(html.escape(src.id) for src in s.sources[:5])
        if s.error:
            ans = f'<span class="bad">{html.escape(s.error)}</span>'
        rows.append(
            f"<tr><td>"
            f'<div class="q">{q}</div>'
            f'<div class="muted" style="margin-top:4px">{ans}</div>'
            f'<div class="sources" style="margin-top:4px">sources: {srcs}</div>'
            f"</td>"
            f'<td class="{cls5}">{hit5}</td>'
            f"<td>{mrr}</td>"
            f"<td>{faith}</td>"
            f'<td class="{corr_cls}">{corr}</td>'
            f"<td>{cite}</td>"
            f"<td>{lat}</td></tr>"
        )

    Path(path).write_text(
        HTML_TEMPLATE.format(
            pipeline=html.escape(summary.pipeline),
            eval_set=html.escape(summary.eval_set),
            n_items=summary.n_items,
            n_errors=summary.n_errors,
            stats="\n".join(stats),
            rows="\n".join(rows),
            judge_model=html.escape(summary.model),
            total_cost=f"${summary.total_cost_usd:.4f}"
            + ("" if summary.cost_complete else " (partial: judge model not in price table)"),
        )
    )


def __repr_summary__(s: RunSummary) -> str:  # pragma: no cover
    return json.dumps(s.model_dump(), indent=2)
