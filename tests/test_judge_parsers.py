"""The judge module talks to Anthropic; we only test the regex parsers here
since those are the parts where the model can wander off-format."""

from rageval.judge import _parse_int_array, _parse_verdict_obj


def test_int_array_clean_json():
    assert _parse_int_array("[1, 0, 1]", expected_len=3) == [1, 0, 1]


def test_int_array_fenced():
    assert _parse_int_array("```json\n[0, 1]\n```", expected_len=2) == [0, 1]


def test_int_array_loose_text_falls_back_to_digits():
    out = _parse_int_array("verdicts: 1, then 0, then 1", expected_len=3)
    assert out == [1, 0, 1]


def test_int_array_pads_when_short():
    assert _parse_int_array("[1]", expected_len=3) == [1, 0, 0]


def test_int_array_truncates_when_too_long():
    assert _parse_int_array("[1, 1, 1, 1, 1]", expected_len=3) == [1, 1, 1]


def test_verdict_obj_basic():
    assert _parse_verdict_obj('{"verdict": 1, "reason": "ok"}') == 1
    assert _parse_verdict_obj('{"verdict": 0, "reason": "no"}') == 0


def test_verdict_obj_fenced():
    assert _parse_verdict_obj('```json\n{"verdict": 1}\n```') == 1


def test_verdict_obj_loose_regex_fallback():
    assert _parse_verdict_obj("hmm... \"verdict\": 1, that's my call") == 1


def test_verdict_obj_unparseable_defaults_to_zero():
    assert _parse_verdict_obj("I think it's fine") == 0
