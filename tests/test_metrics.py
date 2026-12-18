from rageval.metrics import citation_precision, hit_at_k, percentile, reciprocal_rank
from rageval.models import Source


def _srcs(ids):
    return [Source(id=i, text=f"text for {i}", score=1.0) for i in ids]


def test_hit_at_k_finds_gold_within_top_k():
    retrieved = _srcs(["a", "b", "c", "d", "e"])
    assert hit_at_k(retrieved, ["c"], 3) is True
    assert hit_at_k(retrieved, ["c"], 1) is False
    assert hit_at_k(retrieved, ["c"], 5) is True


def test_hit_at_k_with_no_gold_is_false():
    retrieved = _srcs(["a", "b"])
    assert hit_at_k(retrieved, [], 3) is False


def test_hit_at_k_when_no_intersection():
    retrieved = _srcs(["a", "b"])
    assert hit_at_k(retrieved, ["x", "y"], 3) is False


def test_reciprocal_rank_picks_first_gold():
    retrieved = _srcs(["a", "b", "c"])
    # gold "b" at rank 2 -> 1/2
    assert reciprocal_rank(retrieved, ["b"]) == 0.5
    # gold "a" at rank 1 wins over "c" at rank 3
    assert reciprocal_rank(retrieved, ["a", "c"]) == 1.0


def test_reciprocal_rank_no_hit_is_zero():
    retrieved = _srcs(["a", "b"])
    assert reciprocal_rank(retrieved, ["x"]) == 0.0
    assert reciprocal_rank(retrieved, []) == 0.0


def test_citation_precision_basic():
    # cited 3 sources, 2 of them are in the supporting set
    assert citation_precision(["a", "b", "c"], {"a", "b"}) == 2 / 3


def test_citation_precision_no_citations_is_undefined():
    assert citation_precision(None, {"a"}) is None
    assert citation_precision([], {"a"}) is None


def test_citation_precision_nothing_supporting_is_zero():
    assert citation_precision(["a", "b"], set()) == 0.0


def test_percentile_interpolates():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(vals, 0) == 1.0
    assert percentile(vals, 100) == 5.0
    assert percentile(vals, 50) == 3.0
    # 25th percentile of 5 values is 2.0 with linear interpolation
    assert percentile(vals, 25) == 2.0


def test_percentile_empty_is_zero():
    assert percentile([], 50) == 0.0


def test_percentile_single_value():
    assert percentile([42.0], 50) == 42.0
