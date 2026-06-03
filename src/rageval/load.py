"""Load a user pipeline module and an eval set."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path

from .models import EvalItem, PipelineAnswer, Source

PipelineFn = Callable[[str], PipelineAnswer]


def load_pipeline(path: str) -> tuple[PipelineFn, str]:
    """Import the file at path and return its `answer` callable + display name.

    The module must expose either:
      - a function called `answer(query: str) -> dict | PipelineAnswer`, or
      - a class called `Pipeline` whose instance has `answer(...)`.
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"pipeline file not found: {p}")
    name = p.stem
    spec = importlib.util.spec_from_file_location(name, p)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load module from {p}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

    if hasattr(module, "answer") and callable(module.answer):
        fn = module.answer
    elif hasattr(module, "Pipeline"):
        instance = module.Pipeline()
        if not callable(getattr(instance, "answer", None)):
            raise AttributeError(f"{name}.Pipeline must have an answer(query) method")
        fn = instance.answer
    else:
        raise AttributeError(f"{name} must define either `answer` or `Pipeline`")

    def adapter(q: str) -> PipelineAnswer:
        out = fn(q)
        if isinstance(out, PipelineAnswer):
            return out
        if not isinstance(out, dict):
            raise TypeError(
                f"{name}.answer must return a dict or PipelineAnswer, got {type(out).__name__}"
            )
        # Coerce dict sources to Source models
        srcs = out.get("sources") or []
        coerced_srcs = []
        for s in srcs:
            if isinstance(s, Source):
                coerced_srcs.append(s)
            elif isinstance(s, dict):
                coerced_srcs.append(Source(**s))
            else:
                raise TypeError("each source must be a dict or Source")
        return PipelineAnswer(
            answer=out.get("answer", ""),
            sources=coerced_srcs,
            cited_ids=out.get("cited_ids"),
        )

    return adapter, name


def load_eval(path: str) -> list[EvalItem]:
    """Load a JSONL eval set. One EvalItem per line."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"eval set not found: {p}")
    items: list[EvalItem] = []
    with p.open() as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"invalid JSON on line {lineno}: {e}") from e
            items.append(EvalItem(**obj))
    return items
