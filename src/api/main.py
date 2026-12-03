from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.config import settings
from src.observability import init, run_config, shutdown_tracing, timed

init()
logger = logging.getLogger(__name__)

NODE_LABELS = {
    "plan": "Planning",
    "select_tools": "Choosing tools",
    "execute_tools": "Searching documents and the web",
    "check_evidence": "Checking the evidence",
    "answer": "Writing the answer",
    "check_citations": "Checking citations",
    "finalize": "Building the report",
}


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    session_id: str | None = Field(default=None, description="Groups runs into one Langfuse session")


class ResearchResponse(BaseModel):
    query: str
    report: str
    report_path: str
    sources: list[dict]
    warnings: list[str]
    tool_log: list[dict]  # every tool call that ran (name, args, ok, n_evidence, forced/auto flags)


class IngestResponse(BaseModel):
    chunks_written: int
    total_chunks: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Keep one MCP session per server for the life of the API, so the document
    # server loads its embedding and reranker models once, not on every call.
    from src.agent import mcp_client

    try:
        tools = await mcp_client.start()
        logger.info("Loaded %d MCP tools: %s", len(tools), [t.name for t in tools])
    except BaseException as exc:  # ExceptionGroup is not an Exception subclass
        if isinstance(exc, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
            raise
        logger.exception("Failed to start MCP servers; /research will not work until this is fixed")
    try:
        yield
    finally:
        await mcp_client.stop()
        shutdown_tracing()


app = FastAPI(title="Research Agent", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
    from src.agent import mcp_client
    from src.rag.pipeline import count

    return {
        "status": "ok",
        "model": settings.llm_model,
        "indexed_chunks": await asyncio.to_thread(count),
        "mcp_tools": sorted(t.name for t in await mcp_client.get_tools()),
    }


@app.post("/research", response_model=ResearchResponse)
@timed("api.research")
async def research(req: ResearchRequest) -> ResearchResponse:
    from src.agent.graph import graph

    try:
        result = await graph.ainvoke(
            {"query": req.query},
            config=run_config("research", session_id=req.session_id, query=req.query),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Research failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ResearchResponse(
        query=req.query,
        report=result["report"],
        report_path=result["report_path"],
        sources=result.get("sources", []),
        warnings=result.get("warnings", []),
        tool_log=result.get("tool_log", []),
    )


@app.post("/research/stream")
async def research_stream(req: ResearchRequest) -> StreamingResponse:
    """Server-Sent Events: progress per graph node, then the final report."""
    from src.agent.graph import graph

    async def events():
        try:
            async for update in graph.astream(
                {"query": req.query},
                config=run_config("research", session_id=req.session_id, query=req.query),
                stream_mode="updates",
            ):
                for node, delta in update.items():
                    yield _sse("progress", {"node": node, "label": NODE_LABELS.get(node, node)})
                    if node == "finalize":
                        yield _sse(
                            "report",
                            {
                                "report": delta["report"],
                                "report_path": delta["report_path"],
                                "sources": delta.get("sources", []),
                                "warnings": delta.get("warnings", []),
                                "tool_log": delta.get("tool_log", []),
                            },
                        )
            yield _sse("done", {})
        except Exception as exc:  # noqa: BLE001
            logger.exception("Streaming research failed")
            yield _sse("error", {"detail": str(exc)})

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/ingest", response_model=IngestResponse)
async def ingest() -> IngestResponse:
    """(Re)ingest everything in the configured documents directory."""
    from src.rag.ingest import ingest_directory
    from src.rag.pipeline import count

    written = await asyncio.to_thread(ingest_directory)
    return IngestResponse(chunks_written=written, total_chunks=await asyncio.to_thread(count))


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.main:app", host=settings.api_host, port=settings.api_port, reload=False)