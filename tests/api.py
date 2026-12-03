import json
import re

import pytest
from fastapi.testclient import TestClient

import src.rag.pipeline as pipeline

pytestmark = pytest.mark.usefixtures("fake_mcp", "reports_dir")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(pipeline, "count", lambda: 42)  # no database in unit tests
    from src.api.main import app

    with TestClient(app) as c:  # runs the lifespan: starts and stops the MCP sessions
        yield c


def pids(payload) -> set[str]:
    return set(re.findall(r"pid=(\d+)", json.dumps(payload)))


def test_health_lists_the_loaded_tools(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["indexed_chunks"] == 42
    assert {"search_documents", "web_search", "fetch_page"} <= set(body["mcp_tools"])


def test_research_returns_report_sources_and_path(client, install_llms):
    install_llms()
    r = client.post("/research", json={"query": "How does hybrid search with reranking work?", "session_id": "s1"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["report"].startswith("# How does hybrid search")
    assert len(body["sources"]) == 3 and body["warnings"] == []
    assert body["report_path"].endswith(".md")
    assert {"search_documents", "web_search"} <= {c["name"] for c in body["tool_log"]}


def test_the_same_mcp_process_serves_every_request(client, install_llms):
    install_llms()
    first = client.post("/research", json={"query": "First question here"}).json()
    install_llms()
    second = client.post("/research", json={"query": "Second question here"}).json()
    assert len(pids(first["sources"])) == 1 and pids(first["sources"]) == pids(second["sources"])


def test_stream_sends_progress_then_report_then_done(client, install_llms):
    install_llms()
    events = []
    with client.stream("POST", "/research/stream", json={"query": "Streaming question here"}) as resp:
        for line in resp.iter_lines():
            if line.startswith("event:"):
                events.append(line.split(": ", 1)[1])
    assert events[0] == "progress" and "report" in events and events[-1] == "done"
    assert events.count("progress") >= 7


def test_short_questions_are_rejected(client):
    assert client.post("/research", json={"query": "hi"}).status_code == 422