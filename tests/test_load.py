import json
import textwrap
from pathlib import Path

import pytest

from rageval.load import load_eval, load_pipeline
from rageval.models import PipelineAnswer, Source


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(textwrap.dedent(text))
    return p


def test_load_pipeline_function_form(tmp_path: Path):
    src = """
        def answer(query):
            return {
                "answer": "yes",
                "sources": [{"id": "a", "text": "hi"}],
                "cited_ids": ["a"],
            }
        """
    pf = _write(tmp_path, "p.py", src)
    fn, name = load_pipeline(str(pf))
    res = fn("anything")
    assert isinstance(res, PipelineAnswer)
    assert res.answer == "yes"
    assert res.sources == [Source(id="a", text="hi")]
    assert res.cited_ids == ["a"]
    assert name == "p"


def test_load_pipeline_class_form(tmp_path: Path):
    src = """
        class Pipeline:
            def answer(self, query):
                return {"answer": "ok", "sources": []}
        """
    pf = _write(tmp_path, "p2.py", src)
    fn, _ = load_pipeline(str(pf))
    res = fn("anything")
    assert res.answer == "ok"
    assert res.sources == []


def test_load_pipeline_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_pipeline(str(tmp_path / "no_such.py"))


def test_load_pipeline_missing_answer(tmp_path: Path):
    pf = _write(tmp_path, "p3.py", "x = 1\n")
    with pytest.raises(AttributeError):
        load_pipeline(str(pf))


def test_load_eval_round_trip(tmp_path: Path):
    items = [
        {"id": "q1", "query": "what?", "gold_doc_ids": ["a"]},
        {"id": "q2", "query": "huh?", "key_facts": ["sky is blue"]},
    ]
    p = tmp_path / "e.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in items) + "\n")
    loaded = load_eval(str(p))
    assert [i.id for i in loaded] == ["q1", "q2"]
    assert loaded[0].gold_doc_ids == ["a"]
    assert loaded[1].key_facts == ["sky is blue"]


def test_load_eval_invalid_json_names_the_line(tmp_path: Path):
    # When the user shipped a typo, the error needs to say which line
    # to fix, not just "invalid JSON".
    p = tmp_path / "broken.jsonl"
    p.write_text(
        '{"id": "q1", "query": "ok"}\n'
        '{"id": "q2", "query": "trailing comma",}\n'  # not valid JSON
    )
    with pytest.raises(ValueError) as exc:
        load_eval(str(p))
    assert "line 2" in str(exc.value)


def test_load_eval_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_eval(str(tmp_path / "no.jsonl"))


def test_load_pipeline_class_with_no_answer_method(tmp_path: Path):
    # A class called Pipeline but without an answer(query) method should
    # raise an informative AttributeError, not crash deep inside the
    # adapter call.
    src = """
        class Pipeline:
            pass
        """
    pf = _write(tmp_path, "p4.py", src)
    with pytest.raises(AttributeError):
        load_pipeline(str(pf))


def test_load_pipeline_answer_returning_garbage(tmp_path: Path):
    src = """
        def answer(query):
            return 42  # not a dict, not a PipelineAnswer
        """
    pf = _write(tmp_path, "p5.py", src)
    fn, _ = load_pipeline(str(pf))
    with pytest.raises(TypeError):
        fn("anything")


def test_load_eval_skips_blank_and_comments(tmp_path: Path):
    p = tmp_path / "e.jsonl"
    p.write_text(
        "# a comment\n"
        '{"id": "q1", "query": "what?"}\n'
        "\n"
        '{"id": "q2", "query": "huh?"}\n'
    )
    loaded = load_eval(str(p))
    assert len(loaded) == 2
