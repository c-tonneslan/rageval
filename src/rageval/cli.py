"""rageval CLI."""

from __future__ import annotations

import os
from pathlib import Path

import typer
from rich.console import Console

from .judge import Judge
from .load import load_eval, load_pipeline
from .report import to_console, to_html, to_json
from .scorer import score

app = typer.Typer(no_args_is_help=True, add_completion=False, help="A practical RAG eval harness.")
console = Console()


@app.command()
def run(
    pipeline: str = typer.Argument(..., help="Path to a Python file with `answer(query)` or `Pipeline`."),
    eval_set: str = typer.Argument(..., help="Path to a JSONL eval set."),
    judge_model: str = typer.Option(
        "claude-haiku-4-5",
        "--judge-model",
        help="Claude model id used for faithfulness/correctness grading.",
    ),
    no_judge: bool = typer.Option(
        False, "--no-judge", help="Skip the LLM-as-judge passes; retrieval metrics only."
    ),
    html_out: str | None = typer.Option(
        None, "--html", help="Write an HTML report to this path."
    ),
    json_out: str | None = typer.Option(
        None, "--json", help="Write the full RunSummary JSON to this path."
    ),
):
    """Run a pipeline over an eval set and print a scorecard."""
    fn, name = load_pipeline(pipeline)
    items = load_eval(eval_set)
    if not items:
        console.print("[red]eval set is empty[/red]")
        raise typer.Exit(1)

    judge: Judge | None = None
    if not no_judge:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            console.print(
                "[yellow]ANTHROPIC_API_KEY not set; running with --no-judge[/yellow]"
            )
        else:
            judge = Judge(model=judge_model)

    summary = score(
        pipeline=fn,
        pipeline_name=name,
        items=items,
        eval_name=Path(eval_set).stem,
        judge=judge,
        console=console,
    )

    to_console(summary, console)
    if json_out:
        to_json(summary, json_out)
        console.print(f"[dim]json: {json_out}[/dim]")
    if html_out:
        to_html(summary, html_out)
        console.print(f"[dim]html: {html_out}[/dim]")


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
