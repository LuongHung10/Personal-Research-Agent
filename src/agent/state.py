from __future__ import annotations

from typing import Any, TypedDict


class Evidence(TypedDict, total=False):
    id: int  # 1-based; this is the number the answer cites as [id]
    title: str
    url: str
    source: str  # file name for local documents
    text: str
    origin: str  # "document" | "web"
    query: str  # the tool query that produced it


class AgentState(TypedDict, total=False):
    # Input
    query: str

    # Planning
    plan: list[str]  # sub-questions (or follow-up queries on a retry)

    # Tool selection / execution
    tool_calls: list[dict[str, Any]]  # calls chosen this round: {"id", "name", "args"}
    tool_log: list[dict[str, Any]]  # every executed call across rounds (used by evals)
    evidence: list[Evidence]

    # Evidence check
    evidence_ok: bool
    evidence_retries: int
    evidence_gap: str  # what the evidence check says is still missing

    # Answer + citation check
    answer: str
    citation: dict[str, Any]  # {"ok", "cited_ids", "invalid_ids", "uncited"}
    feedback: str  # instructions for the next answer attempt
    answer_retries: int

    # Output
    report: str
    report_path: str
    sources: list[Evidence]  # only the evidence actually cited, in citation order
    warnings: list[str]