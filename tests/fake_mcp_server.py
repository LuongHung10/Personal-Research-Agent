import json
import os

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("fake")
PID = os.getpid()


@mcp.tool()
def search_documents(query: str, k: int = 4) -> str:
    return json.dumps([{
        "title": "Notes on RAG", "url": "", "source": "rag_notes.pdf", "score": 0.9,
        "snippet": f"[pid={PID}] Hybrid search combines BM25 keyword search with vector search "
                   "to improve recall in retrieval systems used for question answering.",
    }])


@mcp.tool()
def list_documents() -> str:
    return "[]"


@mcp.tool()
def read_document(name: str) -> str:
    return f"Full text of {name}"


@mcp.tool()
def web_search(query: str, max_results: int = 0) -> str:
    if "follow up" in query:
        return json.dumps([{
            "title": "Reranker paper", "url": "https://example.com/rerank",
            "snippet": f"[pid={PID}] Cross-encoder rerankers score query-passage pairs jointly, "
                       "which improves precision at the top of the ranking.",
        }])
    return json.dumps([
        {"title": "RAG overview", "url": "https://example.com/rag",
         "snippet": f"[pid={PID}] Retrieval-augmented generation grounds a language model in "
                    "retrieved documents so answers can cite sources."},
        {"title": "BM25 explained", "url": "https://example.com/bm25",
         "snippet": f"[pid={PID}] BM25 ranks documents by term frequency and inverse document "
                    "frequency with length normalisation."},
    ])


@mcp.tool()
def fetch_page(url: str) -> str:
    return f"[pid={PID}] Page body for {url}: " + "Some long page text. " * 20


if __name__ == "__main__":
    mcp.run(transport="stdio")