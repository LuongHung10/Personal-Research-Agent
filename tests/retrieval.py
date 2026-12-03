"""Hybrid retrieval (semantic + BM25 + RRF) and reranking, with the database faked out."""
from types import SimpleNamespace

import pytest

import src.rag.pipeline as p
from src.config import settings

DOCS = {
    "a": "The reranker is a cross encoder that scores query and passage together.",
    "b": "PostgreSQL stores vectors with the pgvector extension for similarity search.",
    "c": "Error code E4012 means the license server timed out.",
    "d": "Bananas are rich in potassium and grow in tropical climates.",
}


class FakeConn:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def store(monkeypatch):
    records = [{"id": k, "text": v, "title": k, "source": f"{k}.txt", "url": ""} for k, v in DOCS.items()]

    def semantic(conn, query, n):  # the embedding "finds" b, a, d but not the exact error-code doc c
        by_id = {r["id"]: r for r in records}
        found = [(i, s) for i, s in (("b", 0.8), ("a", 0.6), ("d", 0.2)) if i in by_id]
        return [{**by_id[i], "semantic": s} for i, s in found][:n]

    monkeypatch.setattr(p, "_connect", lambda: FakeConn())
    monkeypatch.setattr(p, "_fingerprint", lambda conn: (len(records), sum(len(r["text"]) for r in records)))
    monkeypatch.setattr(p, "_fetch_all_records", lambda conn: [dict(r) for r in records])
    monkeypatch.setattr(p, "_semantic_search", semantic)
    monkeypatch.setattr(p, "_bm25_state", {"fingerprint": None, "bm25": None, "records": []})
    monkeypatch.setattr(settings, "enable_hybrid", True)
    monkeypatch.setattr(settings, "enable_rerank", False)
    return SimpleNamespace(records=records)


def titles(results):
    return [r["title"] for r in results]


def test_tokenizer_lowercases_and_handles_vietnamese():
    assert p._tokenize("Mã lỗi E4012, Việt Nam!") == ["mã", "lỗi", "e4012", "việt", "nam"]


def test_rrf_rewards_items_that_both_rankings_like():
    fused = dict(p._rrf([["x", "y", "z"], ["z", "y"]], k=60))
    assert fused["y"] > fused["x"] and fused["z"] > fused["x"]
    assert pytest.approx(fused["y"]) == 1 / 62 + 1 / 62


def test_semantic_only_misses_the_exact_match(store, monkeypatch):
    monkeypatch.setattr(settings, "enable_hybrid", False)
    assert titles(p.retrieve("error E4012", k=3)) == ["b", "a", "d"]


def test_hybrid_pulls_in_the_exact_keyword_match(store):
    assert "c" in titles(p.retrieve("error E4012", k=3))


def test_rerank_puts_the_best_passage_first(store, monkeypatch):
    class FakeCrossEncoder:
        def rerank(self, query, docs, batch_size=16):
            return [5.0 if "license" in d else -3.0 for d in docs]

    monkeypatch.setattr(settings, "enable_rerank", True)
    monkeypatch.setattr(p, "_reranker", lambda: FakeCrossEncoder())
    results = p.retrieve("error E4012", k=2)
    assert results[0]["title"] == "c" and results[0]["score"] == 5.0 and len(results) == 2


def test_a_failing_reranker_falls_back_to_the_fused_order(store, monkeypatch):
    class Broken:
        def rerank(self, *args, **kwargs):
            raise RuntimeError("model missing")

    monkeypatch.setattr(settings, "enable_rerank", True)
    monkeypatch.setattr(p, "_reranker", lambda: Broken())
    assert set(titles(p.retrieve("error E4012", k=2))) <= {"a", "b", "c", "d"}


def test_bm25_index_rebuilds_when_the_table_changes(store):
    p.retrieve("error E4012", k=3)
    before = p._bm25_state["fingerprint"]
    store.records.append({"id": "e", "text": "New chunk about E4012 retry policy.", "title": "e",
                          "source": "e.txt", "url": ""})
    assert "e" in titles(p.retrieve("E4012 retry", k=3))
    assert p._bm25_state["fingerprint"] != before


def test_results_have_the_public_shape(store):
    result = p.retrieve("error E4012", k=1)[0]
    assert set(result) == {"text", "title", "source", "url", "score"}


def test_empty_store_returns_nothing(store, monkeypatch):
    store.records.clear()
    monkeypatch.setattr(p, "_semantic_search", lambda conn, q, n: [])
    assert p.retrieve("anything", k=3) == []