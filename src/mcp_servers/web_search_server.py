from __future__ import annotations

import json
import re

import httpx
from mcp.server.fastmcp import FastMCP

from src.config import settings
from src.observability import init

init()
mcp = FastMCP("web_search")

MAX_PAGE_CHARS = 6_000


@mcp.tool()
def web_search(query: str, max_results: int = 0) -> str:
    """Search the web. Returns a JSON list of {title, url, snippet}."""
    from ddgs import DDGS

    n = max_results or settings.web_max_results
    try:
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=n))
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": f"search failed: {exc}", "results": []})

    return json.dumps(
        [
            {
                "title": h.get("title", ""),
                "url": h.get("href", ""),
                "snippet": h.get("body", ""),
            }
            for h in hits
        ],
        ensure_ascii=False,
    )


@mcp.tool()
def fetch_page(url: str) -> str:
    """Fetch a web page and return its readable text (truncated)."""
    if not url.startswith(("http://", "https://")):
        return "Error: URL must start with http:// or https://"
    try:
        resp = httpx.get(
            url,
            timeout=20,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (research-agent)"},
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        return f"Error fetching {url}: {exc}"

    html = resp.text
    html = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_PAGE_CHARS] + ("…[truncated]" if len(text) > MAX_PAGE_CHARS else "")


if __name__ == "__main__":
    mcp.run(transport="stdio")