from __future__ import annotations

import json
import os
import uuid
from typing import Iterator

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT = httpx.Timeout(10.0, read=900.0)  # a run can take a few minutes
EXAMPLES = [
    "What is BM25 and how does it differ from vector search?",
    "Why does a cross-encoder reranker improve retrieval precision?",
    "Summarise what my documents say about the main topic",
]


def iter_sse(lines: Iterator[str]) -> Iterator[tuple[str, dict]]:
    """Parse server-sent events into (event, data) pairs."""
    event = None
    for line in lines:
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:") and event:
            yield event, json.loads(line[5:].strip())
            event = None


def stream_research(api_url: str, query: str, session_id: str) -> Iterator[tuple[str, dict]]:
    with httpx.stream(
        "POST",
        f"{api_url}/research/stream",
        json={"query": query, "session_id": session_id},
        timeout=TIMEOUT,
    ) as response:
        response.raise_for_status()
        yield from iter_sse(response.iter_lines())


def api_health(api_url: str) -> dict | None:
    try:
        response = httpx.get(f"{api_url}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError):
        return None


def describe_error(exc: Exception, api_url: str) -> str:
    if isinstance(exc, httpx.ConnectError):
        return f"Cannot reach the API at {api_url}. Start it with `uvicorn src.api.main:app`."
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return "The question is too short." if code == 422 else f"The API returned HTTP {code}."
    return f"Request failed: {exc}"


def render_result(result: dict, key: str) -> None:
    st.markdown(result["report"])
    path = (result.get("report_path") or "").replace("\\", "/")
    st.download_button(
        "Download report (.md)",
        data=result["report"],
        file_name=os.path.basename(path) or "report.md",
        mime="text/markdown",
        key=f"download-{key}",
    )
    if path:
        st.caption(f"Saved on the server: {result['report_path']}")


def main() -> None:
    st.set_page_config(page_title="Personal Research Agent", page_icon="🔎")
    state = st.session_state
    state.setdefault("history", [])
    state.setdefault("session_id", uuid.uuid4().hex[:8])

    # ---- sidebar -----------------------------------------------------------
    with st.sidebar:
        st.header("Settings")
        api_url = st.text_input("API URL", DEFAULT_API_URL).rstrip("/")
        health = api_health(api_url)
        if health:
            st.success(f"API online · {health['indexed_chunks']} chunks indexed")
            st.caption(f"Model: {health['model']}")
            st.caption("Tools: " + (", ".join(health.get("mcp_tools", [])) or "none loaded"))
        else:
            st.warning("API not reachable")
        st.caption(f"Session: {state.session_id}")
        if st.button("New session"):
            state.history = []
            state.session_id = uuid.uuid4().hex[:8]
            st.rerun()
        st.divider()
        st.caption("Examples")
        for i, example in enumerate(EXAMPLES):
            if st.button(example, key=f"example-{i}"):
                state.pending = example

    # ---- conversation ------------------------------------------------------
    st.title("Personal Research Agent")
    st.caption("Answers from your documents and the web, with numbered citations.")

    for i, item in enumerate(state.history):
        with st.chat_message("user"):
            st.markdown(item["query"])
        with st.chat_message("assistant"):
            if item.get("result"):
                render_result(item["result"], key=f"h{i}")
            else:
                st.error(item.get("error", "No report was returned."))

    prompt = st.chat_input("Ask a research question") or state.pop("pending", None)
    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        result, error = None, None
        with st.status("Working…", expanded=True) as status:
            try:
                for event, data in stream_research(api_url, prompt, state.session_id):
                    if event == "progress":
                        status.write(f"✓ {data['label']}")
                    elif event == "report":
                        result = data
                    elif event == "error":
                        error = data.get("detail", "Unknown error")
            except httpx.HTTPError as exc:
                error = describe_error(exc, api_url)
            done = result is not None
            status.update(label="Done" if done else "Failed", state="complete" if done else "error", expanded=False)
        if result:
            render_result(result, key=f"h{len(state.history)}")
        else:
            error = error or "No report was returned."
            st.error(error)
    state.history.append({"query": prompt, "result": result, "error": error})


main()