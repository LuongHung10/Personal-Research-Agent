from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agent.mcp_client import mcp_session
from src.agent.nodes import (
    answer_node,
    check_citations_node,
    check_evidence_node,
    execute_tools_node,
    plan_node,
    route_after_citations,
    route_after_evidence,
    select_tools_node,
)
from src.agent.report import finalize_node
from src.agent.state import AgentState
from src.observability import flush_tracing, run_config


def build_graph():
    g = StateGraph(AgentState)

    g.add_node("plan", plan_node)
    g.add_node("select_tools", select_tools_node)
    g.add_node("execute_tools", execute_tools_node)
    g.add_node("check_evidence", check_evidence_node)
    g.add_node("answer", answer_node)
    g.add_node("check_citations", check_citations_node)
    g.add_node("finalize", finalize_node)

    g.add_edge(START, "plan")
    g.add_edge("plan", "select_tools")
    g.add_edge("select_tools", "execute_tools")
    g.add_edge("execute_tools", "check_evidence")
    # Retry loop 1: not enough evidence -> gather more with follow-up queries.
    g.add_conditional_edges(
        "check_evidence", route_after_evidence, {"select_tools": "select_tools", "answer": "answer"}
    )
    g.add_edge("answer", "check_citations")
    # Retry loop 2: bad or missing citations -> rewrite the answer.
    g.add_conditional_edges(
        "check_citations", route_after_citations, {"answer": "answer", "finalize": "finalize"}
    )
    g.add_edge("finalize", END)

    return g.compile()


graph = build_graph()


async def run_state(query: str, **trace_metadata: Any) -> AgentState:
    """Run the agent end to end and return the final state (for scripts and evals).

    Opens its own MCP sessions unless the caller (e.g. the API) already did.
    """
    async with mcp_session():
        try:
            return await graph.ainvoke({"query": query}, config=run_config("research", query=query, **trace_metadata))
        finally:
            flush_tracing()


async def run(query: str) -> str:
    """Run the agent and return the markdown report."""
    return (await run_state(query))["report"]