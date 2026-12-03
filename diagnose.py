from __future__ import annotations

import asyncio
import time

TIMEOUT = 900  # seconds per step (model downloads can be slow)


async def step(name: str, fn, *args):
    print(f"\n[{name}] ...", flush=True)
    start = time.perf_counter()
    try:
        if asyncio.iscoroutinefunction(fn):
            result = await asyncio.wait_for(fn(*args), TIMEOUT)
        else:
            result = await asyncio.wait_for(asyncio.to_thread(fn, *args), TIMEOUT)
    except asyncio.TimeoutError:
        print(f"[{name}] FAILED: no answer after {TIMEOUT}s")
        return None
    except Exception as exc:  # noqa: BLE001
        print(f"[{name}] FAILED after {time.perf_counter() - start:.1f}s: {type(exc).__name__}: {exc}")
        return None
    print(f"[{name}] OK in {time.perf_counter() - start:.1f}s  ->  {result}")
    return result


def check_config():
    from src.config import settings

    key = settings.anthropic_api_key
    return (f"model={settings.llm_model}, api_key={'set (' + key[:7] + '...)' if key else 'MISSING'}, "
            f"db={settings.postgres_host}:{settings.postgres_port}, data_dir={settings.data_dir}, "
            f"gpu_requested={settings.embedding_use_gpu}")


def check_postgres():
    import psycopg

    from src.config import settings

    with psycopg.connect(**settings.pg_conninfo, connect_timeout=5) as conn:
        tables = conn.execute("SELECT to_regclass(%s)", (settings.table_name,)).fetchone()[0]
        n = conn.execute(f'SELECT count(*) FROM "{settings.table_name}"').fetchone()[0] if tables else 0
    return f"connected, table={'yes' if tables else 'NO (run ingest)'}, chunks={n}"


def check_embedding():
    from src.rag.pipeline import embed_query

    return f"vector of {len(embed_query('hybrid search'))} dimensions"


def check_reranker():
    from src.rag.pipeline import _reranker

    scores = list(_reranker().rerank("what is bm25", ["BM25 is a ranking function.", "Bananas are yellow."]))
    return f"scores={[round(float(s), 2) for s in scores]} (the first should be higher)"


def check_retrieve():
    from src.rag.pipeline import retrieve

    results = retrieve("test question", k=3)
    return f"{len(results)} chunks" + (f", top: {results[0]['title']!r}" if results else " (nothing ingested yet?)")


def check_web_search():
    from ddgs import DDGS

    with DDGS() as ddgs:
        hits = list(ddgs.text("BM25 ranking function", max_results=3))
    return f"{len(hits)} results"


async def check_claude():
    from src.agent.llm import get_llm

    reply = await get_llm(max_tokens=20).ainvoke("Reply with the single word: OK")
    return repr(str(reply.content)[:40])


async def check_mcp():
    from src.agent.mcp_client import call_tool, mcp_session

    async with mcp_session() as tools:
        out = await call_tool("list_documents")
        return f"tools={sorted(t.name for t in tools)}, list_documents -> {str(out)[:80]}"


async def main():
    from src.observability import init

    init()
    await step("1 config", check_config)
    await step("2 postgres", check_postgres)
    await step("3 embedding model (downloads on first run)", check_embedding)
    await step("4 reranker model (downloads ~1 GB on first run)", check_reranker)
    await step("5 document retrieval", check_retrieve)
    await step("6 web search (DuckDuckGo)", check_web_search)
    await step("7 Claude API", check_claude)
    await step("8 MCP servers", check_mcp)
    print("\nDone. The first step marked FAILED, or taking minutes, is your problem.")


if __name__ == "__main__":
    asyncio.run(main())