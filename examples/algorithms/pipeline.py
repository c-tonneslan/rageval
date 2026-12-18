"""Tiny BM25 + Claude pipeline over the algorithms corpus.

Used as the bundled example for rageval. The pipeline interface is the same
one user pipelines must implement: a callable `answer(query)` returning a
dict with `answer`, `sources`, and optionally `cited_ids`.

Install the example extra:
    pip install rageval[example]
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from anthropic import Anthropic
from rank_bm25 import BM25Okapi

CORPUS_PATH = Path(__file__).parent / "corpus.json"

with CORPUS_PATH.open() as _f:
    _docs = json.load(_f)["documents"]

_tokenized = [re.findall(r"\w+", d["text"].lower()) for d in _docs]
_bm25 = BM25Okapi(_tokenized)


def _retrieve(query: str, k: int = 5) -> list[dict]:
    tokens = re.findall(r"\w+", query.lower())
    scores = _bm25.get_scores(tokens)
    ranked = sorted(zip(scores, _docs, strict=True), key=lambda x: x[0], reverse=True)
    return [
        {"id": d["id"], "text": f"{d['title']}\n\n{d['text']}", "score": float(s)}
        for s, d in ranked[:k]
    ]


_CITATION_RE = re.compile(r"\[([a-z_]+)\]")


def answer(query: str) -> dict:
    """Retrieve top-5 with BM25, hand them to Claude, parse out the citations."""
    sources = _retrieve(query, k=5)

    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    sources_block = "\n\n".join(
        f"[{s['id']}]\n{s['text']}" for s in sources
    )
    user = (
        f"Sources:\n{sources_block}\n\n"
        f"Question: {query}\n\n"
        "Answer in one or two sentences. Cite each source you used by id "
        "in square brackets, e.g. [binary_search]. If the sources don't "
        "answer the question, say so plainly."
    )
    res = client.messages.create(
        model="claude-haiku-5-5",
        # Haiku 5.5 thinks by default and thinking counts toward max_tokens.
        max_tokens=4000,
        output_config={"effort": "low"},
        system=[
            {
                "type": "text",
                "text": "You answer questions about classic algorithms strictly from the provided sources, citing them by id.",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user}],
    )
    text = ""
    for b in res.content:
        if getattr(b, "type", None) == "text":
            text = b.text
            break

    cited = list(dict.fromkeys(_CITATION_RE.findall(text)))
    return {
        "answer": text,
        "sources": sources,
        "cited_ids": cited or None,
    }
