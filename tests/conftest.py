from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

FAKE_SERVER = Path(__file__).parent / "fake_mcp_server.py"


class Scripted:
    """Stands in for a chat model: returns the scripted replies in order (the last one repeats)."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages, config=None):
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


def tool_call(name: str, **args) -> dict:
    return {"name": name, "args": args, "id": f"id_{name}_{abs(hash(str(args))) % 9999}"}


def msg(text: str) -> AIMessage:
    return AIMessage(content=text)


def json_msg(**payload) -> AIMessage:
    return AIMessage(content=json.dumps(payload))


ROUND1 = AIMessage(content="", tool_calls=[
    tool_call("search_documents", query="hybrid search"), tool_call("web_search", query="BM25 vs vectors")])
ROUND2 = AIMessage(content="", tool_calls=[tool_call("web_search", query="follow up cross-encoder rerankers")])

BAD_ANSWER = msg(
    "Hybrid retrieval combines keyword and vector search to improve recall in question answering "
    "systems [1][9].\n\nThis sentence is long enough to count as a claim line but it has no "
    "citation attached to it at all, so it should be flagged."
)
GOOD_ANSWER = msg(
    "## Overview\n\nBM25 ranks documents by term frequency and inverse document frequency with "
    "length normalisation, as described in [3].\n\nHybrid search combines BM25 keyword matching "
    "with vector search, which improves recall for question answering [1, 3].\n\nCross-encoder "
    "rerankers then score each query-passage pair jointly to improve precision at the top of the "
    "ranking [5]. A 2024 note [2024] says the same."
)


@pytest.fixture
def reports_dir(tmp_path, monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "reports_dir", tmp_path / "reports")
    return settings.reports_dir


@pytest.fixture
def fake_mcp(monkeypatch):
    """Point the MCP client at the fake server instead of the real ones."""
    from src.agent import mcp_client

    monkeypatch.setattr(mcp_client, "_client", None)
    monkeypatch.setattr(mcp_client, "_stateless_tools", None)
    monkeypatch.setattr(
        mcp_client,
        "_server_config",
        lambda: {"fake": {"command": sys.executable, "args": [str(FAKE_SERVER)], "transport": "stdio"}},
    )


@pytest.fixture
def install_llms(monkeypatch):
    """Install scripted models. Defaults reproduce the full scenario: one evidence retry,
    one answer retry. Returns the fakes so tests can inspect call counts."""
    from src.agent import nodes

    def install(planner=None, selector=None, judge=None, writer=None):
        fakes = SimpleNamespace(
            planner=Scripted(planner or [json_msg(plan=["How does hybrid search work?", "Why rerank?"])]),
            selector=Scripted(selector or [ROUND1, ROUND2]),
            judge=Scripted(judge or [
                json_msg(sufficient=False, missing="nothing on rerankers",
                         follow_up_queries=["follow up cross-encoder rerankers"]),
                json_msg(sufficient=True, missing="", follow_up_queries=[]),
            ]),
            writer=Scripted(writer or [BAD_ANSWER, GOOD_ANSWER]),
        )
        monkeypatch.setattr(nodes, "get_planner_llm", lambda: fakes.planner)
        monkeypatch.setattr(nodes, "get_selector_llm", lambda: fakes.selector)
        monkeypatch.setattr(nodes, "get_judge_llm", lambda: fakes.judge)
        monkeypatch.setattr(nodes, "get_writer_llm", lambda: fakes.writer)
        return fakes

    return install