import asyncio
import re
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from conftest import BAD_ANSWER, GOOD_ANSWER, json_msg, msg, tool_call
from src.agent import nodes
from src.agent.graph import run_state
from src.config import settings

pytestmark = pytest.mark.usefixtures("fake_mcp", "reports_dir")

SUFFICIENT = json_msg(sufficient=True, missing="", follow_up_queries=[])
INSUFFICIENT = json_msg(sufficient=False, missing="more detail", follow_up_queries=["follow up cross-encoder rerankers"])
SIMPLE_ANSWER = msg(
    "Hybrid search combines BM25 keyword matching with vector search to improve recall in question "
    "answering systems [1][2]."
)


def run(query="How does hybrid search with reranking work?"):
    return asyncio.run(run_state(query))


def test_both_retry_loops_run_and_the_report_is_clean(install_llms):
    fakes = install_llms()
    st = run()

    assert len(st["evidence"]) == 6
    assert (st["evidence_retries"], st["answer_retries"]) == (1, 1)
    assert (fakes.selector.calls, fakes.judge.calls, fakes.writer.calls) == (2, 2, 2)
    assert sum(1 for c in st["tool_log"] if c["auto"]) == 2  # top web page read in full, per round
    assert [c["round"] for c in st["tool_log"]].count(2) == 2

    report = st["report"]
    assert "[9]" not in report and "[2024]" in report and "[4]" not in report
    assert [s["id"] for s in st["sources"]] == [1, 2, 3]
    assert "## Notes" not in report
    assert Path(st["report_path"]).read_text(encoding="utf-8") == report


def test_all_tool_calls_go_to_one_long_lived_server(install_llms):
    install_llms()
    st = run()
    pids = set(re.findall(r"pid=(\d+)", " ".join(e["text"] for e in st["evidence"])))
    assert len(pids) == 1


def test_the_graph_recovers_when_the_model_makes_no_tool_calls(install_llms):
    install_llms(selector=[msg("")], judge=[SUFFICIENT], writer=[SIMPLE_ANSWER])
    st = run()
    round1 = [c["name"] for c in st["tool_log"] if c["round"] == 1 and not c["auto"]]
    assert "search_documents" in round1 and "web_search" in round1
    assert len(st["evidence"]) >= 3 and st["citation"]["ok"]


WEB_ONLY = AIMessage(content="", tool_calls=[tool_call("web_search", query="BM25 vs vectors")])


def test_local_documents_are_searched_even_when_the_model_picks_only_the_web(install_llms):
    install_llms(selector=[WEB_ONLY], judge=[SUFFICIENT], writer=[SIMPLE_ANSWER])
    st = run()
    forced = [c for c in st["tool_log"] if c.get("forced")]
    assert [c["name"] for c in forced] == ["search_documents", "search_documents"]  # one per sub-question
    assert {e["origin"] for e in st["evidence"]} == {"document", "web"}


def test_the_documents_search_can_be_switched_off(install_llms, monkeypatch):
    monkeypatch.setattr(settings, "always_search_documents", False)
    install_llms(selector=[WEB_ONLY], judge=[SUFFICIENT], writer=[SIMPLE_ANSWER])
    st = run()
    assert not any(c["name"] == "search_documents" for c in st["tool_log"])
    assert {e["origin"] for e in st["evidence"]} == {"web"}


def test_a_document_search_the_model_already_made_is_not_repeated(install_llms):
    only_docs = AIMessage(content="", tool_calls=[
        tool_call("search_documents", query="How does hybrid search work?"),
        tool_call("search_documents", query="Why rerank?")])
    install_llms(selector=[only_docs], judge=[SUFFICIENT], writer=[SIMPLE_ANSWER])
    st = run()
    assert not any(c.get("forced") for c in st["tool_log"])


def test_evidence_retries_are_capped_and_the_gap_is_reported(install_llms):
    fakes = install_llms(judge=[INSUFFICIENT], writer=[GOOD_ANSWER])
    st = run()
    assert fakes.selector.calls == 1 + settings.max_evidence_retries
    assert st["evidence_retries"] == settings.max_evidence_retries + 1
    assert "evidence may be incomplete" in st["report"].lower()


def test_answer_retries_are_capped_and_problems_are_reported(install_llms):
    fakes = install_llms(judge=[SUFFICIENT], writer=[BAD_ANSWER])
    st = run()
    assert fakes.writer.calls == 1 + settings.max_answer_retries
    answer_part, notes_part = st["report"].split("## Notes")
    assert "[9]" not in answer_part  # the bad citation is stripped from the text...
    assert "Removed citations to unknown sources: [9]" in notes_part  # ...and mentioned in the notes
    assert "could not be linked to a source" in st["report"]


def test_no_evidence_gives_an_honest_answer_without_calling_the_writer(install_llms, monkeypatch):
    async def tools_are_down(tools, call, config):
        return False, "Error: network down"

    monkeypatch.setattr(nodes, "_run_tool", tools_are_down)
    fakes = install_llms()
    st = run()
    assert st["evidence"] == [] and fakes.writer.calls == 0 and fakes.judge.calls == 0
    assert nodes.NO_EVIDENCE_ANSWER in st["report"]
    assert "## Sources" not in st["report"] and "## Notes" in st["report"]


def test_planner_garbage_falls_back_to_the_original_question(install_llms):
    install_llms(planner=[msg("sorry, no JSON here")])
    out = asyncio.run(nodes.plan_node({"query": "A plain question about hybrid search"}, {}))
    assert out["plan"] == ["A plain question about hybrid search"]
    assert out["evidence"] == [] and out["evidence_retries"] == 0 and out["answer_retries"] == 0


def test_the_plan_is_capped(install_llms):
    install_llms(planner=[json_msg(plan=[f"question {i}" for i in range(10)])])
    out = asyncio.run(nodes.plan_node({"query": "big question"}, {}))
    assert len(out["plan"]) == settings.max_sub_questions