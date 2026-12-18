import math

import pytest

from rageval import metrics
from rageval.retrievers import chunk_tokens, rrf


def test_recall_at_k():
    ranked = ["a", "b", "c", "d"]
    rel = {"b", "d", "z"}
    assert metrics.recall_at_k(ranked, rel, 1) == 0.0
    assert metrics.recall_at_k(ranked, rel, 2) == pytest.approx(1 / 3)
    assert metrics.recall_at_k(ranked, rel, 4) == pytest.approx(2 / 3)
    assert metrics.recall_at_k(ranked, set(), 4) == 0.0


def test_mrr():
    assert metrics.mrr_at_k(["x", "a", "b"], {"b"}, 10) == pytest.approx(1 / 3)
    assert metrics.mrr_at_k(["a"], {"a"}, 10) == 1.0
    assert metrics.mrr_at_k(["x", "y"], {"a"}, 10) == 0.0
    # relevant doc outside the cut-off does not count
    assert metrics.mrr_at_k(["x", "y", "a"], {"a"}, 2) == 0.0


def test_ndcg_perfect_and_partial():
    assert metrics.ndcg_at_k(["a", "b", "c"], {"a", "b"}, 10) == pytest.approx(1.0)
    # one relevant doc at rank 2: DCG = 1/log2(3), ideal = 1
    assert metrics.ndcg_at_k(["x", "a"], {"a"}, 10) == pytest.approx(1 / math.log2(3))
    # two relevant, only one found at rank 1: DCG = 1, ideal = 1 + 1/log2(3)
    assert metrics.ndcg_at_k(["a", "x"], {"a", "b"}, 10) == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_percentile_matches_numpy_style():
    vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert metrics.percentile(vals, 50) == pytest.approx(5.5)
    assert metrics.percentile(vals, 95) == pytest.approx(9.55)
    assert metrics.percentile([7], 95) == 7


def test_evaluate_averages_over_queries():
    qrels = {"q1": {"a"}, "q2": {"b"}}
    runs = {"q1": ["a", "x"], "q2": ["x", "y"]}
    m = metrics.evaluate(runs, qrels)
    assert m["recall@1"] == pytest.approx(0.5)
    assert m["mrr@10"] == pytest.approx(0.5)


def test_rrf_prefers_docs_ranked_high_in_both():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]], k=4)
    assert set(fused[:2]) == {"a", "b"}
    assert fused[2:] == ["c", "d"]


def test_chunk_tokens_overlap():
    tiktoken = pytest.importorskip("tiktoken")
    enc = tiktoken.get_encoding("cl100k_base")
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_tokens(text, 128, 32, enc)
    assert len(chunks) > 1
    assert all(len(enc.encode(c)) <= 128 for c in chunks)
    assert chunk_tokens("short text", 128, 32, enc) == ["short text"]
