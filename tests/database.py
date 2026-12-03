import hashlib
import math

import psycopg
import pytest

import src.rag.pipeline as p
from src.config import settings

DOCS = {
    "a": "BERT cross encoder reranks passages for the MS MARCO passage ranking task.",
    "b": "Bananas are rich in potassium and grow in tropical climates.",
    "c": "Retrieval augmented generation combines a retriever with a language model.",
    "d": "Error code E4012 means the license server timed out.",
}


def fake_vector(text: str) -> list[float]:
    """Deterministic bag-of-words embedding with the real dimension."""
    v = [0.0] * settings.embedding_dim
    for word in text.lower().split():
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % settings.embedding_dim] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


@pytest.fixture
def db(monkeypatch):
    try:
        with psycopg.connect(**settings.pg_conninfo, connect_timeout=2):
            pass
    except psycopg.OperationalError as exc:
        pytest.skip(f"Postgres not reachable: {exc}".splitlines()[0])

    monkeypatch.setattr(settings, "table_name", "pytest_chunks")
    monkeypatch.setattr(settings, "enable_rerank", False)
    monkeypatch.setattr(p, "_schema_ready", False)
    monkeypatch.setattr(p, "_bm25_state", {"fingerprint": None, "bm25": None, "records": []})
    monkeypatch.setattr(p, "embed_passages", lambda texts: [fake_vector(t) for t in texts])
    monkeypatch.setattr(p, "embed_query", fake_vector)

    def drop():
        with psycopg.connect(**settings.pg_conninfo, autocommit=True) as conn:
            conn.execute("DROP TABLE IF EXISTS pytest_chunks")

    drop()
    yield
    drop()


def load(ids=None):
    ids = ids or list(DOCS)
    p.upsert_chunks(
        ids,
        [DOCS[i] for i in ids],
        [{"source": f"{i}.pdf", "title": f"doc {i}", "chunk": 0} for i in ids],
    )


def test_upsert_and_count(db):
    load()
    assert p.count() == 4


def test_upserting_the_same_chunks_again_does_not_duplicate_them(db):
    load()
    load()
    assert p.count() == 4


def test_semantic_search_returns_the_closest_chunk_first(db, monkeypatch):
    monkeypatch.setattr(settings, "enable_hybrid", False)
    load()
    results = p.retrieve("BERT passage reranking", k=2)
    assert results[0]["title"] == "doc a" and 0 < results[0]["score"] <= 1


def test_hybrid_search_finds_an_exact_keyword(db, monkeypatch):
    monkeypatch.setattr(settings, "enable_hybrid", True)
    load()
    assert p.retrieve("error E4012", k=1)[0]["title"] == "doc d"


def test_results_have_the_public_shape(db):
    load()
    assert set(p.retrieve("anything", k=1)[0]) == {"text", "title", "source", "url", "score"}


def test_delete_source_removes_only_that_files_chunks(db):
    load()
    assert p.delete_source("b.pdf") == 1 and p.count() == 3


def test_an_empty_table_returns_nothing(db):
    p.count()  # creates the table
    assert p.retrieve("anything", k=3) == []