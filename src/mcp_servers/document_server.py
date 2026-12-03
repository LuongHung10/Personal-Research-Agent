from __future__ import annotations

import json

from mcp.server.fastmcp import FastMCP

from src.config import settings
from src.observability import init
from src.rag.ingest import SUPPORTED, read_file
from src.rag.pipeline import retrieve

init()
mcp = FastMCP("documents")

MAX_READ_CHARS = 8_000


@mcp.tool()
def search_documents(query: str, k: int = 4) -> str:
    """Semantic search over the local document collection.

    Returns a JSON list of {title, url, snippet, score, source}.
    """
    results = retrieve(query, k=max(1, min(k, 10)))
    return json.dumps(
        [
            {
                "title": r["title"],
                "url": r["url"],
                "snippet": r["text"],
                "score": r["score"],
                "source": r["source"],
            }
            for r in results
        ],
        ensure_ascii=False,
    )


@mcp.tool()
def list_documents() -> str:
    """List the documents available in the local collection (JSON list of paths)."""
    root = settings.data_dir
    if not root.exists():
        return "[]"
    files = [
        str(p.relative_to(root))
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED
    ]
    return json.dumps(files)


@mcp.tool()
def read_document(name: str) -> str:
    """Read the full text of a document by its relative path (from list_documents).

    Output is truncated to a safe length.
    """
    root = settings.data_dir.resolve()
    path = (root / name).resolve()
    if root not in path.parents or not path.is_file():
        return f"Error: document '{name}' not found."
    if path.suffix.lower() not in SUPPORTED:
        return f"Error: unsupported file type '{path.suffix}'."
    text = read_file(path)
    if len(text) > MAX_READ_CHARS:
        text = text[:MAX_READ_CHARS] + "\n\n[truncated]"
    return text


if __name__ == "__main__":
    mcp.run(transport="stdio")