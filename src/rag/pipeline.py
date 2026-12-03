from __future__ import annotations

import logging
import re
import threading
from functools import lru_cache
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from src.config import settings

logger = logging.getLogger(__name__)

_schema_ready = False


def _onnx_providers() -> list[str]:
    """CUDA if requested and available, otherwise CPU."""
    if settings.embedding_use_gpu:
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]
            logger.warning(
                "GPU requested but this onnxruntime build has no CUDA support "
                "(install fastembed-gpu). Using CPU."
            )
        except ImportError:
            logger.warning("onnxruntime not importable; using CPU")
    return ["CPUExecutionProvider"]


def _active_provider(fastembed_model) -> str:
    """The provider the ONNX session really runs on. onnxruntime silently falls back to
    CPU when the CUDA libraries cannot be loaded, so asking for CUDA proves nothing."""
    try:
        return fastembed_model.model.model.get_providers()[0]  
    except Exception: 
        return "unknown"


def _log_device(kind: str, name: str, model) -> None:
    active = _active_provider(model)
    if settings.embedding_use_gpu and active == "CPUExecutionProvider":
        logger.warning(
            "%s %s runs on the CPU: the CUDA libraries could not be loaded (your onnxruntime-gpu "
            "needs a matching CUDA toolkit and cuDNN 9). Everything still works. Set "
            "EMBEDDING_USE_GPU=false to silence this.", kind, name,
        )
    else:
        logger.info("%s %s runs on %s", kind, name, active)


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=settings.embedding_model, providers=_onnx_providers())
    _log_device("Embedding model", settings.embedding_model, model)
    return model


@lru_cache(maxsize=1)
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    model = TextCrossEncoder(model_name=settings.reranker_model, providers=_onnx_providers())
    _log_device("Reranker", settings.reranker_model, model)
    return model


def embed_passages(texts: list[str]) -> list[list[float]]:
    return [
        v.tolist()
        for v in _embedder().embed(texts, batch_size=settings.embedding_batch_size)
    ]


def embed_query(text: str) -> list[float]:
    return next(iter(_embedder().query_embed(text))).tolist()


def _table() -> sql.Identifier:
    return sql.Identifier(settings.table_name)


def _connect() -> psycopg.Connection:
    """Open a connection with the pgvector type registered, creating the
    extension/table/index on first use."""
    global _schema_ready
    if not _schema_ready:
        with psycopg.connect(**settings.pg_conninfo, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {t} (
                        id        TEXT PRIMARY KEY,
                        content   TEXT NOT NULL,
                        source    TEXT,
                        title     TEXT,
                        url       TEXT,
                        chunk     INTEGER,
                        embedding vector({dim}) NOT NULL
                    )
                    """
                ).format(t=_table(), dim=sql.Literal(settings.embedding_dim))
            )
            conn.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {idx} ON {t} "
                    "USING hnsw (embedding vector_cosine_ops)"
                ).format(
                    idx=sql.Identifier(f"{settings.table_name}_embedding_idx"),
                    t=_table(),
                )
            )
        _schema_ready = True
        logger.info("Postgres schema ready (table=%s)", settings.table_name)

    conn = psycopg.connect(**settings.pg_conninfo)
    register_vector(conn)
    return conn

def upsert_chunks(
    ids: list[str], texts: list[str], metadatas: list[dict[str, Any]]
) -> None:
    if not ids:
        return
    vectors = embed_passages(texts)
    rows = [
        (
            id_,
            text,
            meta.get("source"),
            meta.get("title"),
            meta.get("url"),
            meta.get("chunk"),
            vec,
        )
        for id_, text, meta, vec in zip(ids, texts, metadatas, vectors)
    ]
    query = sql.SQL(
        """
        INSERT INTO {t} (id, content, source, title, url, chunk, embedding)
        VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
        ON CONFLICT (id) DO UPDATE SET
            content = EXCLUDED.content,
            source = EXCLUDED.source,
            title = EXCLUDED.title,
            url = EXCLUDED.url,
            chunk = EXCLUDED.chunk,
            embedding = EXCLUDED.embedding
        """
    ).format(t=_table())
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(query, rows)


def delete_source(source: str) -> int:
    """Delete all chunks that came from one source file."""
    with _connect() as conn:
        cur = conn.execute(
            sql.SQL("DELETE FROM {t} WHERE source = %s").format(t=_table()), (source,)
        )
        return cur.rowcount


def count() -> int:
    with _connect() as conn:
        row = conn.execute(sql.SQL("SELECT count(*) FROM {t}").format(t=_table())).fetchone()
    return int(row[0])


# --------------------------------------------------------------------------- #
# Hybrid retrieval: semantic (pgvector) + BM25, fused with RRF, then reranked
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

_bm25_lock = threading.Lock()
_bm25_state: dict[str, Any] = {"fingerprint": None, "bm25": None, "records": []}


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _row_to_record(row: tuple) -> dict[str, Any]:
    id_, content, title, source, url = row[:5]
    return {
        "id": id_,
        "text": content,
        "title": title or source or "document",
        "source": source or "",
        "url": url or "",
    }


def _fingerprint(conn: psycopg.Connection) -> tuple[int, int]:
    row = conn.execute(
        sql.SQL("SELECT count(*), coalesce(sum(length(content)), 0) FROM {t}").format(t=_table())
    ).fetchone()
    return int(row[0]), int(row[1])


def _fetch_all_records(conn: psycopg.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        sql.SQL("SELECT id, content, title, source, url FROM {t} ORDER BY id").format(t=_table())
    ).fetchall()
    return [_row_to_record(r) for r in rows]


def _refresh_bm25(conn: psycopg.Connection) -> None:
    """(Re)build the in-memory BM25 index when the table has changed.

    The index lives in each process, so an ingest run in another process is
    picked up on the next query via the table fingerprint.
    """
    from rank_bm25 import BM25Okapi

    fp = _fingerprint(conn)
    with _bm25_lock:
        if _bm25_state["fingerprint"] == fp:
            return
        records = _fetch_all_records(conn)
        tokenized = [_tokenize(r["text"]) for r in records]
        _bm25_state.update(
            fingerprint=fp,
            records=records,
            bm25=BM25Okapi(tokenized) if any(tokenized) else None,
        )
        logger.info("BM25 index rebuilt (%d chunks)", len(records))


def _semantic_search(conn: psycopg.Connection, query: str, n: int) -> list[dict[str, Any]]:
    qvec = embed_query(query)
    rows = conn.execute(
        sql.SQL(
            """
            SELECT id, content, title, source, url, 1 - (embedding <=> %s::vector) AS score
            FROM {t}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """
        ).format(t=_table()),
        (qvec, qvec, n),
    ).fetchall()
    out = []
    for row in rows:
        rec = _row_to_record(row)
        rec["semantic"] = float(row[5])
        out.append(rec)
    return out


def _bm25_search(query: str, n: int) -> list[dict[str, Any]]:
    with _bm25_lock:
        bm25, records = _bm25_state["bm25"], _bm25_state["records"]
        tokens = _tokenize(query)
        if bm25 is None or not tokens:
            return []
        scores = bm25.get_scores(tokens)
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
    out = []
    for i in top:
        if scores[i] > 0:
            rec = dict(records[i])
            rec["bm25"] = float(scores[i])
            out.append(rec)
    return out


def _rrf(rankings: list[list[str]], k: int) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, start=1):
            fused[id_] = fused.get(id_, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


def _rerank(query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scores = list(
        _reranker().rerank(
            query,
            [c["text"] for c in candidates],
            batch_size=settings.reranker_batch_size,
        )
    )
    for cand, score in zip(candidates, scores):
        cand["rerank"] = float(score)
    return sorted(candidates, key=lambda c: c["rerank"], reverse=True)


def retrieve(query: str, k: int | None = None) -> list[dict[str, Any]]:
    """Return the top-k chunks for a query.

    Pipeline: semantic top-N + BM25 top-N -> Reciprocal Rank Fusion ->
    cross-encoder rerank -> top-k. Hybrid and reranking can each be turned off
    in settings.

    Each result: {"text", "title", "source", "url", "score"}. `score` is the
    reranker score when reranking is on (higher is better), otherwise the
    fusion score (hybrid) or cosine similarity (semantic only).
    """
    k = k or settings.top_k
    n = max(settings.candidate_k, k)

    with _connect() as conn:
        semantic = _semantic_search(conn, query, n)
        by_id = {r["id"]: r for r in semantic}
        rankings = [[r["id"] for r in semantic]]

        if settings.enable_hybrid:
            _refresh_bm25(conn)
            lexical = _bm25_search(query, n)
            for rec in lexical:
                if rec["id"] in by_id:
                    by_id[rec["id"]]["bm25"] = rec["bm25"]
                else:
                    by_id[rec["id"]] = rec
            rankings.append([r["id"] for r in lexical])

    if settings.enable_hybrid:
        fused = _rrf(rankings, settings.rrf_k)
        candidates = []
        for id_, score in fused[:n]:
            by_id[id_]["rrf"] = score
            candidates.append(by_id[id_])
    else:
        candidates = semantic

    if settings.enable_rerank and len(candidates) > 1:
        try:
            candidates = _rerank(query, candidates)
        except Exception:  # noqa: BLE001
            logger.exception("Reranking failed; using the un-reranked order")

    results = []
    for c in candidates[:k]:
        score = c.get("rerank", c.get("rrf", c.get("semantic", 0.0)))
        results.append(
            {
                "text": c["text"],
                "title": c["title"],
                "source": c["source"],
                "url": c["url"],
                "score": round(float(score), 4),
            }
        )
    return results