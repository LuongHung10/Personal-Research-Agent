"""Smoke tests for the Streamlit app, using Streamlit's headless AppTest and a faked API."""
import json
from pathlib import Path

import httpx
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parent.parent / "ui" / "app.py")

REPORT = {
    "report": "# Q\n\nHybrid search combines BM25 with vectors [1].\n\n## Sources\n\n1. [BM25](https://example.com)\n",
    "report_path": "C:\\agent\\reports\\20261127-q.md",
    "sources": [{"id": 1}],
    "warnings": [],
}


def sse(event, data):
    return [f"event: {event}", f"data: {json.dumps(data)}", ""]


class FakeStream:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self):
        return iter(self.lines)


class FakeHealth:
    def raise_for_status(self):
        pass

    def json(self):
        return {"status": "ok", "model": "claude-haiku-5-5", "indexed_chunks": 12, "mcp_tools": ["web_search"]}


@pytest.fixture
def api_up(monkeypatch):
    lines = sse("progress", {"node": "plan", "label": "Planning"}) + sse("report", REPORT) + sse("done", {})
    monkeypatch.setattr(httpx, "get", lambda *a, **k: FakeHealth())
    monkeypatch.setattr(httpx, "stream", lambda *a, **k: FakeStream(lines))


def test_a_question_produces_a_rendered_report(api_up):
    at = AppTest.from_file(APP, default_timeout=15).run()
    assert not at.exception
    assert any("API online" in s.value for s in at.sidebar.success)

    at.chat_input[0].set_value("How does hybrid search work?").run()
    assert not at.exception
    assert any("Hybrid search combines BM25" in m.value for m in at.markdown)
    assert len(at.session_state["history"]) == 1
    assert at.session_state["history"][0]["result"]["report_path"].endswith("20261127-q.md")


def test_the_api_being_down_gives_a_friendly_error(monkeypatch):
    def down(*args, **kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", down)
    monkeypatch.setattr(httpx, "stream", down)
    at = AppTest.from_file(APP, default_timeout=15).run()
    assert at.sidebar.warning and not at.exception  # sidebar shows "API not reachable"

    at.chat_input[0].set_value("Will this work?").run()
    assert not at.exception
    assert any("Cannot reach the API" in e.value for e in at.error)


def test_an_error_event_from_the_api_is_shown(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: FakeHealth())
    monkeypatch.setattr(httpx, "stream", lambda *a, **k: FakeStream(sse("error", {"detail": "credit balance too low"})))
    at = AppTest.from_file(APP, default_timeout=15).run()
    at.chat_input[0].set_value("Any question").run()
    assert any("credit balance too low" in e.value for e in at.error)


def test_new_session_clears_the_history(api_up):
    at = AppTest.from_file(APP, default_timeout=15).run()
    at.chat_input[0].set_value("First question").run()
    first_session = at.session_state["session_id"]
    next(b for b in at.sidebar.button if b.label == "New session").click().run()
    assert at.session_state["history"] == [] and at.session_state["session_id"] != first_session