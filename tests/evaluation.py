import asyncio
import json

import pytest
from langchain_core.messages import AIMessage

import eval.judge as judge_module
from conftest import Scripted
from eval import run_agent_eval as ev


# ---- dataset ---------------------------------------------------------------
def test_load_dataset_skips_blank_lines_sets_ids_and_filters(tmp_path):
    f = tmp_path / "d.jsonl"
    f.write_text('{"question": "A", "tags": ["x"]}\n\n{"id": "keep", "question": "B", "tags": ["y"]}\n', encoding="utf-8")
    assert [i["id"] for i in ev.load_dataset(f)] == ["q001", "keep"]
    assert [i["id"] for i in ev.load_dataset(f, tags=["y"])] == ["keep"]
    assert len(ev.load_dataset(f, limit=1)) == 1


def test_load_dataset_reports_the_bad_line(tmp_path):
    f = tmp_path / "d.jsonl"
    f.write_text('{"question": "ok"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":2:"):
        ev.load_dataset(f)
    f.write_text('{"id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing 'question'"):
        ev.load_dataset(f)


def test_the_shipped_dataset_is_valid():
    assert len(ev.load_dataset()) >= 3


# ---- scoring ---------------------------------------------------------------
LOG = [
    {"round": 1, "name": "web_search", "args": {}, "auto": False},
    {"round": 1, "name": "fetch_page", "args": {}, "auto": True},   # automatic: not the model's choice
    {"round": 2, "name": "search_documents", "args": {}, "auto": False},  # later round: ignored
    {"round": 1, "name": "search_documents", "args": {}, "auto": False, "forced": True},  # always-on: not the model's choice
]


def test_tool_selection_uses_round_one_model_choices_only():
    r = ev.score_tool_selection(LOG, ["web_search", "search_documents"])
    assert r["used"] == ["web_search"] and r["recall"] == 0.5 and not r["exact"]
    assert ev.score_tool_selection(LOG, ["web_search"])["exact"]
    assert ev.score_tool_selection(LOG, ["search_documents"])["extra"] == ["web_search"]
    assert ev.score_tool_selection(LOG, None) is None


def test_citation_scoring():
    evidence = [{"id": 1}, {"id": 2}]
    claim = "word " * 25
    good = ev.score_citations(f"{claim}[1].", evidence)
    assert good["valid"] and good["ok"] and good["cited_any"]
    bad = ev.score_citations(f"{claim}[5].\n{claim}.", evidence)
    assert not bad["valid"] and bad["invalid_ids"] == [5] and bad["uncited_ratio"] == 0.5
    assert ev.score_citations("Nothing found.", [])["no_evidence"]


def test_keyword_and_source_recall():
    assert ev.keyword_recall("BM25 uses Term Frequency", ["bm25", "term frequency", "idf"]) == pytest.approx(2 / 3)
    assert ev.keyword_recall("anything", None) is None
    cited = [{"source": "Report_2024.pdf", "title": "x"}]
    assert ev.source_recall(cited, ["report_2024.pdf", "other.pdf"]) == 0.5
    assert ev.source_recall(cited, []) is None


def test_summary_ignores_errors_and_missing_values():
    ok = {"id": "a", "tools": {"recall": 1.0, "exact": True}, "citations": {"valid": True, "ok": True, "uncited_ratio": 0.0},
          "keyword_recall": 1.0, "source_recall": None, "evidence_retries": 1, "answer_retries": 0,
          "n_evidence": 4, "latency_s": 2.0, "judge": {"faithfulness": 0.5, "answers_question": True}}
    s = ev.summarize([ok, {"id": "b", "error": "boom"}])
    assert s["n_questions"] == 2 and s["n_errors"] == 1
    assert s["tool_recall"] == 1.0 and s["source_recall"] is None and s["faithfulness"] == 0.5
    assert s["evidence_retry_rate"] == 1.0 and s["answer_retry_rate"] == 0.0


# ---- web cache -------------------------------------------------------------
class CountingRunner:
    def __init__(self, ok=True):
        self.calls, self.ok = 0, ok

    async def __call__(self, tools, call, config):
        self.calls += 1
        return self.ok, f"result for {call['args']}"


def run_tool(wrapped, name, **args):
    return asyncio.run(wrapped({}, {"name": name, "args": args}, None))


def test_cache_mode_replays_after_the_first_call(tmp_path):
    original = CountingRunner()
    wrapped = ev.make_cached_run_tool(original, "cache", tmp_path)
    assert run_tool(wrapped, "web_search", query="q") == (True, "result for {'query': 'q'}")
    assert run_tool(wrapped, "web_search", query="q") == (True, "result for {'query': 'q'}")
    assert original.calls == 1 and len(list(tmp_path.glob("web_search-*.json"))) == 1
    run_tool(wrapped, "web_search", query="different")
    assert original.calls == 2


def test_only_network_tools_are_cached_and_failures_are_not_stored(tmp_path):
    original = CountingRunner()
    wrapped = ev.make_cached_run_tool(original, "cache", tmp_path)
    run_tool(wrapped, "search_documents", query="q")
    run_tool(wrapped, "search_documents", query="q")
    assert original.calls == 2 and not list(tmp_path.glob("*.json"))
    failing = ev.make_cached_run_tool(CountingRunner(ok=False), "cache", tmp_path)
    run_tool(failing, "web_search", query="q")
    assert not list(tmp_path.glob("*.json"))


def test_offline_mode_never_calls_out_and_live_mode_skips_the_cache(tmp_path):
    original = CountingRunner()
    offline = ev.make_cached_run_tool(original, "offline", tmp_path)
    ok, text = run_tool(offline, "web_search", query="q")
    assert not ok and "offline" in text and original.calls == 0
    assert ev.make_cached_run_tool(original, "live", tmp_path) is original


# ---- judge -----------------------------------------------------------------
def judge_with(monkeypatch, reply):
    fake = Scripted([reply])
    monkeypatch.setattr(judge_module, "get_llm", lambda **kw: fake)
    return asyncio.run(judge_module.judge_faithfulness("Q?", "A [1].", [{"id": 1, "text": "t", "origin": "web"}]))


def test_judge_computes_faithfulness_in_code(monkeypatch):
    claims = [{"claim": "a", "supported": True}, {"claim": "b", "supported": True}, {"claim": "c", "supported": False}]
    out = judge_with(monkeypatch, AIMessage(content="```json\n" + json.dumps({"claims": claims, "answers_question": True}) + "\n```"))
    assert out["faithfulness"] == pytest.approx(0.6667) and out["unsupported"] == ["c"] and out["n_claims"] == 3


def test_judge_survives_bad_output_and_empty_claims(monkeypatch):
    assert "unparseable" in judge_with(monkeypatch, AIMessage(content="I cannot do that"))["error"]
    assert judge_with(monkeypatch, AIMessage(content='{"claims": [], "answers_question": false}'))["faithfulness"] is None


def test_judge_survives_an_llm_error(monkeypatch):
    class Boom:
        async def ainvoke(self, *a, **k):
            raise RuntimeError("rate limited")

    monkeypatch.setattr(judge_module, "get_llm", lambda **kw: Boom())
    out = asyncio.run(judge_module.judge_faithfulness("Q?", "A", []))
    assert out["faithfulness"] is None and "rate limited" in out["error"]


# ---- a full evaluation run ---------------------------------------------------
@pytest.mark.usefixtures("fake_mcp", "reports_dir")
def test_full_run_writes_a_cache_and_results(tmp_path, install_llms, monkeypatch):
    from src.agent import nodes

    original = nodes._run_tool
    install_llms()
    items = [{"id": "t1", "question": "How does hybrid search with reranking work?", "expected_tools": ["search_documents", "web_search"],
              "expected_keywords": ["bm25"], "expected_sources": ["rag_notes.pdf"]}]
    cache = tmp_path / "cache"
    rows, meta = asyncio.run(ev.evaluate(items, web="cache", cache_dir=cache))
    assert nodes._run_tool is original  # the patch is undone afterwards

    row = rows[0]
    assert "error" not in row and row["tools"]["exact"] and row["citations"]["ok"]
    assert row["keyword_recall"] == 1.0 and row["evidence_retries"] == 1
    assert len(list(cache.glob("web_search-*.json"))) == 2 and list(cache.glob("fetch_page-*.json"))

    summary = ev.summarize(rows)
    jsonl, md = ev.save_results(rows, summary, meta, tmp_path / "results")
    assert json.loads(jsonl.read_text().splitlines()[0])["id"] == "t1"
    text = md.read_text()
    assert "| Tool selection: recall of expected tools | 1.00 |" in text and "## Per question" in text

    # second run, offline: everything comes from the cache
    install_llms()
    rows2, _ = asyncio.run(ev.evaluate(items, web="offline", cache_dir=cache))
    assert rows2[0]["n_evidence"] == row["n_evidence"]