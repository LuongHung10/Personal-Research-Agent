from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import date
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from src.agent.llm import (
    get_judge_llm,
    get_planner_llm,
    get_selector_llm,
    get_writer_llm,
)
from src.agent.mcp_client import get_tools, get_tools_by_name
from src.agent.state import AgentState, Evidence
from src.config import settings

logger = logging.getLogger(__name__)

# "[3]", "[1, 4]" or "[2; 5]" -> evidence ids. Up to 3 digits so years like [2024] are not citations.
CITE_RE = re.compile(r"\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\]")
MAX_STORED_CHARS = 3000  # per evidence item kept in state


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _text(msg: Any) -> str:
    content = getattr(msg, "content", msg)
    if isinstance(content, list):
        return "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in content
        )
    return str(content)


def _parse_json(raw: str, default: Any) -> Any:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
        raw = raw.rsplit("```", 1)[0]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Fall back to the first {...} or [...] block in the text.
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = raw.find(open_ch), raw.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                continue
    return default


def _format_evidence(evidence: list[Evidence], chars: int) -> str:
    blocks = []
    for e in evidence:
        head = f"[{e['id']}] ({e.get('origin', '?')}) {e.get('title', '')}"
        if e.get("url"):
            head += f" - {e['url']}"
        elif e.get("source"):
            head += f" - {e['source']}"
        blocks.append(f"{head}\n{e.get('text', '')[:chars]}")
    return "\n\n".join(blocks)


def _evidence_key(e: Evidence) -> tuple[str, str]:
    return (e.get("url") or e.get("source") or "", e.get("text", "")[:120])


# --------------------------------------------------------------------------- #
# 1. Planner
# --------------------------------------------------------------------------- #
async def plan_node(state: AgentState, config: RunnableConfig) -> dict:
    query = state["query"]
    resp = await get_planner_llm().ainvoke(
        [
            SystemMessage(
                content=(
                    "You are a research planner. Break the user's request into "
                    f"at most {settings.max_sub_questions} focused sub-questions "
                    "(use fewer for simple requests). Keep the user's language. "
                    'Reply with JSON only: {"plan": ["...", "..."]}'
                )
            ),
            HumanMessage(content=query),
        ],
        config=config,
    )
    plan = _parse_json(_text(resp), {})
    plan = plan.get("plan") if isinstance(plan, dict) else None
    plan = [str(q) for q in (plan or [query])][: settings.max_sub_questions]
    logger.info("Plan: %s", plan)
    return {
        "plan": plan,
        "tool_calls": [],
        "tool_log": [],
        "evidence": [],
        "evidence_ok": False,
        "evidence_retries": 0,
        "evidence_gap": "",
        "answer_retries": 0,
        "feedback": "",
        "warnings": [],
    }


# --------------------------------------------------------------------------- #
# 2. Tool selection: the model chooses which MCP tools to call
# --------------------------------------------------------------------------- #
SELECT_SYSTEM = """You gather evidence for a research request by calling tools.

Tools:
- search_documents: semantic search over the user's own local documents (PDFs, notes). Prefer it for anything that may be in their files.
- web_search: public or recent information from the web.
- list_documents / read_document / fetch_page: only when you already know the exact file name or URL.

Rules:
- Cover every sub-question, with at most {max_calls} tool calls in total.
- Write short, specific search queries (keywords, not full sentences).
- When a question may need both private and public information, call both search_documents and web_search.
Today's date: {today}."""


async def select_tools_node(state: AgentState, config: RunnableConfig) -> dict:
    tools = await get_tools()
    names = {t.name for t in tools}
    plan = state.get("plan") or [state["query"]]

    user = f"Request: {state['query']}\n\nSub-questions:\n" + "\n".join(
        f"{i}. {q}" for i, q in enumerate(plan, 1)
    )
    done = state.get("tool_log", [])
    if done:
        user += "\n\nCalls already made (do not repeat them; look for what is still missing):\n"
        user += "\n".join(f"- {c['name']}({json.dumps(c['args'], ensure_ascii=False)})" for c in done)

    llm = get_selector_llm().bind_tools(tools, tool_choice="any")
    resp = await llm.ainvoke(
        [
            SystemMessage(
                content=SELECT_SYSTEM.format(
                    max_calls=settings.max_tool_calls, today=date.today().isoformat()
                )
            ),
            HumanMessage(content=user),
        ],
        config=config,
    )

    calls = [
        {"id": c.get("id") or f"call_{i}", "name": c["name"], "args": c.get("args") or {}}
        for i, c in enumerate(getattr(resp, "tool_calls", []) or [])
        if c.get("name") in names
    ]
    if not calls:  # should not happen with tool_choice="any", but never get stuck
        logger.warning("Model returned no tool calls; falling back to searching every sub-question")
        for i, q in enumerate(plan):
            for name in ("search_documents", "web_search"):
                if name in names:
                    calls.append({"id": f"fallback_{name}_{i}", "name": name, "args": {"query": q}})
    calls = calls[: settings.max_tool_calls]

    # Your own documents are the point of this agent, so they are always searched once,
    # even when the model decides the web is enough. Local searches are cheap (no LLM call).
    if (
        settings.always_search_documents
        and "search_documents" in names
        and not any(c["name"] == "search_documents" for c in done)
    ):
        asked = {c["args"].get("query") for c in calls if c["name"] == "search_documents"}
        for i, q in enumerate(plan):
            if q not in asked:
                calls.append(
                    {"id": f"forced_docs_{i}", "name": "search_documents", "args": {"query": q}, "forced": True}
                )
    logger.info("Selected tools: %s", [(c["name"], c["args"]) for c in calls])
    return {"tool_calls": calls}


# --------------------------------------------------------------------------- #
# 3. Tool execution -> evidence
# --------------------------------------------------------------------------- #
async def _run_tool(
    tools: dict[str, Any], call: dict[str, Any], config: RunnableConfig
) -> tuple[bool, str]:
    tool = tools.get(call["name"])
    if tool is None:
        return False, f"Error: unknown tool {call['name']}"
    try:
        out = await tool.ainvoke(call.get("args") or {}, config=config)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Tool %s failed: %s", call["name"], exc)
        return False, f"Error: {exc}"
    text = _text(out)
    ok = not text.startswith("Error")
    if not ok:
        logger.warning("Tool %s returned an error: %s", call["name"], text[:500])
    return ok, text


def _parse_evidence(call: dict[str, Any], text: str) -> list[Evidence]:
    name, args = call["name"], call.get("args") or {}
    query = str(args.get("query") or args.get("url") or args.get("name") or "")
    items: list[Evidence] = []

    if name in ("search_documents", "web_search"):
        data = _parse_json(text, None)
        if isinstance(data, dict):
            data = data.get("results", [])
        if not isinstance(data, list):
            return []
        origin = "document" if name == "search_documents" else "web"
        for it in data:
            if not isinstance(it, dict):
                continue
            body = (it.get("snippet") or it.get("content") or "").strip()
            if not body:
                continue
            items.append(
                {
                    "title": it.get("title") or it.get("source") or it.get("url") or origin,
                    "url": it.get("url") or "",
                    "source": it.get("source") or "",
                    "text": body[:MAX_STORED_CHARS],
                    "origin": origin,
                    "query": query,
                }
            )
    elif name == "fetch_page" and text.strip():
        url = str(args.get("url", ""))
        items.append(
            {"title": url, "url": url, "source": "", "text": text[:MAX_STORED_CHARS],
             "origin": "web", "query": query}
        )
    elif name == "read_document" and text.strip():
        doc = str(args.get("name", ""))
        items.append(
            {"title": doc, "url": "", "source": doc, "text": text[:MAX_STORED_CHARS],
             "origin": "document", "query": query}
        )
    return items


async def execute_tools_node(state: AgentState, config: RunnableConfig) -> dict:
    tools = await get_tools_by_name()
    calls = state.get("tool_calls", [])
    round_no = state.get("evidence_retries", 0) + 1

    results = await asyncio.gather(*(_run_tool(tools, c, config) for c in calls))

    evidence: list[Evidence] = list(state.get("evidence", []))
    log: list[dict[str, Any]] = list(state.get("tool_log", []))
    seen = {_evidence_key(e) for e in evidence}

    def add(items: list[Evidence]) -> int:
        added = 0
        for item in items:
            key = _evidence_key(item)
            if key in seen:
                continue
            seen.add(key)
            item["id"] = len(evidence) + 1
            evidence.append(item)
            added += 1
        return added

    fetch_calls: list[dict[str, Any]] = []
    known_urls = {e.get("url") for e in evidence if e.get("url")}
    for call, (ok, text) in zip(calls, results):
        items = _parse_evidence(call, text) if ok else []
        n = add(items)
        log.append({"round": round_no, "name": call["name"], "args": call["args"], "ok": ok,
                    "error": None if ok else text[:300],
                    "n_evidence": n, "auto": False, "forced": bool(call.get("forced"))})
        if call["name"] == "web_search" and "fetch_page" in tools:
            for it in items[: settings.fetch_top_pages]:
                if it.get("url") and it["url"] not in known_urls:
                    known_urls.add(it["url"])
                    fetch_calls.append({"id": f"auto_fetch_{len(fetch_calls)}", "name": "fetch_page",
                                        "args": {"url": it["url"]}})

    # Snippets are thin: read the top web results in full.
    if fetch_calls:
        pages = await asyncio.gather(*(_run_tool(tools, c, config) for c in fetch_calls))
        for call, (ok, text) in zip(fetch_calls, pages):
            n = add(_parse_evidence(call, text)) if ok else 0
            log.append({"round": round_no, "name": call["name"], "args": call["args"], "ok": ok,
                        "error": None if ok else text[:300],
                        "n_evidence": n, "auto": True, "forced": False})

    logger.info("Evidence now has %d items", len(evidence))
    return {"evidence": evidence, "tool_log": log, "tool_calls": []}


# --------------------------------------------------------------------------- #
# 4. Evidence check
# --------------------------------------------------------------------------- #
EVIDENCE_SYSTEM = """You judge whether the gathered evidence is enough to answer a research request.
Reply with JSON only:
{"sufficient": true|false, "missing": "what is still missing", "follow_up_queries": ["short search query", "..."]}
Be pragmatic: "sufficient" means the main question can be answered with citations, not that every detail is covered.
Give at most 2 follow_up_queries, and only when sufficient is false."""


async def check_evidence_node(state: AgentState, config: RunnableConfig) -> dict:
    evidence = state.get("evidence", [])
    retries = state.get("evidence_retries", 0)
    query = state["query"]

    if not evidence:
        return {
            "evidence_ok": False,
            "evidence_retries": retries + 1,
            "evidence_gap": "no evidence was found",
            "plan": state.get("plan") or [query],
        }

    resp = await get_judge_llm().ainvoke(
        [
            SystemMessage(content=EVIDENCE_SYSTEM),
            HumanMessage(
                content=(
                    f"Request: {query}\n\nSub-questions:\n"
                    + "\n".join(f"- {q}" for q in state.get("plan", []))
                    + f"\n\nEvidence:\n{_format_evidence(evidence, 400)}"
                )
            ),
        ],
        config=config,
    )
    verdict = _parse_json(_text(resp), {})
    verdict = verdict if isinstance(verdict, dict) else {}
    if verdict.get("sufficient", True):
        return {"evidence_ok": True, "evidence_gap": ""}

    gap = str(verdict.get("missing", "")).strip() or "the evidence looks incomplete"
    follow_ups = [str(q) for q in (verdict.get("follow_up_queries") or []) if str(q).strip()][:2]
    if not follow_ups:  # nothing concrete to search for, so a retry would not help
        return {"evidence_ok": True, "evidence_gap": gap}
    return {
        "evidence_ok": False,
        "evidence_retries": retries + 1,
        "evidence_gap": gap,
        "plan": follow_ups,
    }


def route_after_evidence(state: AgentState) -> str:
    if state.get("evidence_ok") or state.get("evidence_retries", 0) > settings.max_evidence_retries:
        return "answer"
    return "select_tools"


# --------------------------------------------------------------------------- #
# 5. Answer
# --------------------------------------------------------------------------- #
ANSWER_SYSTEM = """You write research answers strictly from the numbered evidence provided.

Rules:
- Every factual sentence ends with a citation such as [1] or [1][3], using only the evidence numbers given.
- Do not state anything the evidence does not support. If the evidence does not cover part of the request, say so plainly.
- Make the answer easy to scan. Start with a one or two sentence direct answer. Then, if there is more to say, use short `##` sections and bullet points (`- `), one idea per bullet, with a bold label where it helps (for example `- **Evaluation:** ...`). Keep paragraphs to at most three sentences and leave a blank line between blocks.
- Never number items inline with "(1)", "(2)" or "1)": use bullets or words like "first" and "then". Square brackets are only for citations.
- Never start with a `#` title: the report title is added automatically.
- Do not add a reference list; it is added automatically.
- Answer in the same language as the user's request."""

NO_EVIDENCE_ANSWER = (
    "I could not find any evidence in the local documents or on the web to answer this request."
)


async def answer_node(state: AgentState, config: RunnableConfig) -> dict:
    evidence = state.get("evidence", [])
    if not evidence:
        return {"answer": NO_EVIDENCE_ANSWER}

    user = (
        f"Request: {state['query']}\n\n"
        f"Evidence:\n{_format_evidence(evidence, settings.evidence_chars)}"
    )
    if state.get("feedback"):
        user += (
            f"\n\nYour previous answer had problems: {state['feedback']}\n"
            f"Previous answer:\n{state.get('answer', '')}\n\nWrite a corrected answer."
        )
    resp = await get_writer_llm().ainvoke(
        [SystemMessage(content=ANSWER_SYSTEM), HumanMessage(content=user)], config=config
    )
    return {"answer": _text(resp)}


# --------------------------------------------------------------------------- #
# 6. Citation check (deterministic: no LLM call)
# --------------------------------------------------------------------------- #
MIN_CLAIM_CHARS = 80  # shorter lines (headings, labels, transitions) are not treated as claims


def parse_citation_ids(text: str) -> list[int]:
    """All cited evidence ids in order of appearance (with repeats)."""
    ids: list[int] = []
    for m in CITE_RE.finditer(text):
        ids.extend(int(x) for x in re.split(r"\s*[,;]\s*", m.group(1)))
    return ids


def check_citations(answer: str, valid_ids: set[int], max_uncited_ratio: float | None = None) -> dict:
    """Check that citations exist and that claim lines carry one.

    Returns {"ok", "cited_ids", "invalid_ids", "uncited", "claims"}.
    """
    if max_uncited_ratio is None:
        max_uncited_ratio = settings.max_uncited_ratio
    all_ids = parse_citation_ids(answer)
    cited = list(dict.fromkeys(all_ids))
    invalid = [i for i in cited if i not in valid_ids]

    claims, uncited = 0, []
    in_code = False
    for line in answer.splitlines():
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not s or s.startswith(("#", "|", ">", "---")):
            continue
        s = re.sub(r"^([-*+]|\d+[.)])\s+", "", s)
        if len(s) < MIN_CLAIM_CHARS:
            continue
        claims += 1
        if not CITE_RE.search(s):
            uncited.append(s[:100])

    ratio_ok = claims == 0 or len(uncited) / claims <= max_uncited_ratio
    return {
        "ok": not invalid and ratio_ok,
        "cited_ids": cited,
        "invalid_ids": invalid,
        "uncited": uncited,
        "claims": claims,
    }


async def check_citations_node(state: AgentState) -> dict:
    evidence = state.get("evidence", [])
    if not evidence:
        return {"citation": {"ok": True, "cited_ids": [], "invalid_ids": [], "uncited": [], "claims": 0}}

    result = check_citations(state.get("answer", ""), {e["id"] for e in evidence})
    if result["ok"]:
        return {"citation": result, "feedback": ""}

    problems = []
    if result["invalid_ids"]:
        problems.append(
            f"These citation numbers do not exist: {result['invalid_ids']}. "
            f"Cite only numbers 1-{len(evidence)}."
        )
    if result["uncited"]:
        shown = "; ".join(f'"{u}"' for u in result["uncited"][:5])
        problems.append(
            "These sentences have no citation (add one from the evidence, or remove the "
            f"sentence if it is unsupported): {shown}"
        )
    return {
        "citation": result,
        "feedback": " ".join(problems),
        "answer_retries": state.get("answer_retries", 0) + 1,
    }


def route_after_citations(state: AgentState) -> str:
    if state.get("citation", {}).get("ok") or state.get("answer_retries", 0) > settings.max_answer_retries:
        return "finalize"
    return "answer"