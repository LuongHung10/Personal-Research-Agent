from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable

from src.agent.nodes import check_citations

logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "dataset.jsonl"
CACHE_DIR = EVAL_DIR / "cache"
RESULTS_DIR = EVAL_DIR / "results"
CACHED_TOOLS = {"web_search", "fetch_page"}  # the ones that hit the network


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def load_dataset(
    path: Path = DATASET_PATH, limit: int | None = None, tags: list[str] | None = None
) -> list[dict[str, Any]]:
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{n}: invalid JSON ({exc})") from exc
        if "question" not in item:
            raise ValueError(f"{path}:{n}: missing 'question'")
        item.setdefault("id", f"q{len(items) + 1:03d}")
        if tags and not set(tags) & set(item.get("tags", [])):
            continue
        items.append(item)
    return items[:limit] if limit else items


# --------------------------------------------------------------------------- #
# Scoring (pure functions)
# --------------------------------------------------------------------------- #
def score_tool_selection(tool_log: list[dict], expected_tools: list[str] | None) -> dict | None:
    """Compare the tools the model chose in round 1 (automatic page fetches and the
    always-on document search are not the model's choice, so they are excluded)."""
    if expected_tools is None:
        return None
    used = list(dict.fromkeys(
        c["name"] for c in tool_log
        if c.get("round") == 1 and not c.get("auto") and not c.get("forced")
    ))
    expected = list(dict.fromkeys(expected_tools))
    hit = [t for t in expected if t in used]
    return {
        "used": used,
        "expected": expected,
        "recall": len(hit) / len(expected) if expected else 1.0,
        "exact": set(used) == set(expected),
        "extra": [t for t in used if t not in expected],
    }


def score_citations(answer: str, evidence: list[dict]) -> dict:
    if not evidence:
        return {"valid": True, "ok": True, "invalid_ids": [], "uncited_ratio": 0.0,
                "n_claims": 0, "n_cited_ids": 0, "cited_any": False, "no_evidence": True}
    r = check_citations(answer, {e["id"] for e in evidence})
    return {
        "valid": not r["invalid_ids"],
        "ok": r["ok"],
        "invalid_ids": r["invalid_ids"],
        "uncited_ratio": round(len(r["uncited"]) / r["claims"], 4) if r["claims"] else 0.0,
        "n_claims": r["claims"],
        "n_cited_ids": len(r["cited_ids"]),
        "cited_any": bool(r["cited_ids"]),
    }


def keyword_recall(answer: str, keywords: list[str] | None) -> float | None:
    if not keywords:
        return None
    low = answer.lower()
    return sum(k.lower() in low for k in keywords) / len(keywords)


def source_recall(cited_sources: list[dict], expected_sources: list[str] | None) -> float | None:
    """Share of the expected source files that the answer actually cited."""
    if not expected_sources:
        return None
    haystack = [f"{s.get('source', '')} {s.get('title', '')}".lower() for s in cited_sources]
    return sum(any(e.lower() in h for h in haystack) for e in expected_sources) / len(expected_sources)


def score_state(item: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    evidence, answer = st.get("evidence", []), st.get("answer", "")
    return {
        "id": item["id"],
        "question": item["question"],
        "tools": score_tool_selection(st.get("tool_log", []), item.get("expected_tools")),
        "citations": score_citations(answer, evidence),
        "keyword_recall": keyword_recall(answer, item.get("expected_keywords")),
        "source_recall": source_recall(st.get("sources", []), item.get("expected_sources")),
        "n_evidence": len(evidence),
        "n_sources": len(st.get("sources", [])),
        "evidence_retries": st.get("evidence_retries", 0),
        "answer_retries": st.get("answer_retries", 0),
        "warnings": st.get("warnings", []),
        "report_path": st.get("report_path"),
        "answer": answer,
    }


def _mean(values: list[Any]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if "error" not in r]
    tools = [r["tools"] for r in ok if r.get("tools")]
    cites = [r["citations"] for r in ok if not r["citations"].get("no_evidence")]
    judged = [r["judge"] for r in ok if r.get("judge")]
    return {
        "n_questions": len(rows),
        "n_errors": len(rows) - len(ok),
        "tool_recall": _mean([t["recall"] for t in tools]),
        "tool_exact_rate": _mean([t["exact"] for t in tools]),
        "citation_valid_rate": _mean([c["valid"] for c in cites]),
        "citation_ok_rate": _mean([c["ok"] for c in cites]),
        "uncited_ratio": _mean([c["uncited_ratio"] for c in cites]),
        "keyword_recall": _mean([r["keyword_recall"] for r in ok]),
        "source_recall": _mean([r["source_recall"] for r in ok]),
        "faithfulness": _mean([j.get("faithfulness") for j in judged]),
        "answers_question_rate": _mean([j.get("answers_question") for j in judged]),
        "evidence_retry_rate": _mean([r["evidence_retries"] > 0 for r in ok]),
        "answer_retry_rate": _mean([r["answer_retries"] > 0 for r in ok]),
        "avg_evidence": _mean([r["n_evidence"] for r in ok]),
        "avg_latency_s": _mean([r.get("latency_s") for r in ok]),
    }


# --------------------------------------------------------------------------- #
# Web response cache (patches the tool runner used by the graph)
# --------------------------------------------------------------------------- #
RunTool = Callable[[dict, dict, Any], Awaitable[tuple[bool, str]]]


def cache_path(cache_dir: Path, name: str, args: dict) -> Path:
    key = hashlib.sha1(json.dumps({"name": name, "args": args}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return Path(cache_dir) / f"{name}-{key[:16]}.json"


def make_cached_run_tool(original: RunTool, mode: str, cache_dir: Path = CACHE_DIR) -> RunTool:
    """Wrap the graph's `_run_tool`. mode: "cache" (replay, else call and store), "offline", "live"."""
    if mode == "live":
        return original

    async def cached(tools: dict, call: dict, config: Any) -> tuple[bool, str]:
        name, args = call["name"], call.get("args") or {}
        if name not in CACHED_TOOLS:
            return await original(tools, call, config)
        path = cache_path(cache_dir, name, args)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data["ok"], data["text"]
        if mode == "offline":
            return False, "Error: response not in the eval cache (offline mode)"
        ok, text = await original(tools, call, config)
        if ok:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({"name": name, "args": args, "ok": ok, "text": text,
                            "cached_at": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
        return ok, text

    return cached


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
SUMMARY_LABELS = [
    ("tool_recall", "Tool selection: recall of expected tools"),
    ("tool_exact_rate", "Tool selection: exact match rate"),
    ("citation_valid_rate", "Citations: all cited numbers exist"),
    ("citation_ok_rate", "Citations: passed the full citation check"),
    ("uncited_ratio", "Citations: share of claim sentences without a citation"),
    ("keyword_recall", "Answer: expected keywords present"),
    ("source_recall", "Answer: expected source files cited"),
    ("faithfulness", "Judge: faithfulness (claims supported by evidence)"),
    ("answers_question_rate", "Judge: answers the question"),
    ("evidence_retry_rate", "Evidence retry rate"),
    ("answer_retry_rate", "Answer retry rate"),
    ("avg_evidence", "Average evidence items"),
    ("avg_latency_s", "Average latency (s)"),
]


def _fmt(v: Any) -> str:
    return "n/a" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))


def format_markdown(summary: dict, rows: list[dict], meta: dict) -> str:
    lines = [
        f"# Agent evaluation {meta['stamp']}",
        "",
        f"Model: `{meta['model']}` · web: `{meta['web']}` · questions: {summary['n_questions']} "
        f"(errors: {summary['n_errors']})" + (f" · judge: `{meta['judge_model']}`" if meta.get("judge") else ""),
        "",
        "| Metric | Value |", "|---|---|",
        *(f"| {label} | {_fmt(summary[key])} |" for key, label in SUMMARY_LABELS),
        "",
        "## Per question",
        "",
        "| id | tools (recall) | citations ok | keywords | faithfulness | retries (ev/ans) | latency s |",
        "|---|---|---|---|---|---|---|",
    ]
    problems = []
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['id']} | error | | | | | |")
            problems.append(f"- **{r['id']}**: error: {r['error']}")
            continue
        t, c, j = r.get("tools"), r["citations"], r.get("judge") or {}
        lines.append(
            f"| {r['id']} | {_fmt(t['recall']) if t else 'n/a'} | {'yes' if c['ok'] else 'NO'} | "
            f"{_fmt(r['keyword_recall'])} | {_fmt(j.get('faithfulness'))} | "
            f"{r['evidence_retries']}/{r['answer_retries']} | {_fmt(r.get('latency_s'))} |"
        )
        if t and t["recall"] < 1:
            problems.append(f"- **{r['id']}**: expected tools {t['expected']}, model used {t['used']}")
        if c["invalid_ids"]:
            problems.append(f"- **{r['id']}**: cited numbers that do not exist: {c['invalid_ids']}")
        for claim in j.get("unsupported", [])[:3]:
            problems.append(f"- **{r['id']}**: unsupported claim: {claim}")
    if problems:
        lines += ["", "## Problems to look at", "", *problems]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
async def evaluate(
    items: list[dict[str, Any]],
    web: str = "cache",
    judge: bool = False,
    judge_model: str | None = None,
    cache_dir: Path = CACHE_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from src.agent import nodes
    from src.agent.graph import run_state
    from src.agent.mcp_client import mcp_session
    from src.config import settings
    from src.observability import flush_tracing

    from eval.judge import judge_faithfulness

    original = nodes._run_tool
    nodes._run_tool = make_cached_run_tool(original, web, cache_dir)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    rows: list[dict[str, Any]] = []
    try:
        async with mcp_session():  # one set of MCP servers for the whole run
            for i, item in enumerate(items, 1):
                start = time.perf_counter()
                try:
                    st = await run_state(item["question"], session_id=f"eval-{stamp}", tags=["eval"])
                    row = score_state(item, st)
                    if judge:
                        row["judge"] = await judge_faithfulness(
                            item["question"], st.get("answer", ""), st.get("evidence", []), judge_model
                        )
                except Exception as exc:  # noqa: BLE001  (one bad question must not stop the run)
                    logger.exception("Question %s failed", item["id"])
                    row = {"id": item["id"], "question": item["question"], "error": str(exc)}
                row["latency_s"] = round(time.perf_counter() - start, 2)
                rows.append(row)
                status = "ERROR" if "error" in row else f"citations_ok={row['citations']['ok']}"
                print(f"[{i}/{len(items)}] {item['id']}  {row['latency_s']}s  {status}", flush=True)
    finally:
        nodes._run_tool = original
        flush_tracing()
    meta = {"stamp": stamp, "model": settings.llm_model, "web": web, "judge": judge,
            "judge_model": judge_model or settings.llm_model}
    return rows, meta


def save_results(rows: list[dict], summary: dict, meta: dict, out_dir: Path = RESULTS_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / f"{meta['stamp']}.jsonl"
    jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    md = out_dir / f"{meta['stamp']}.md"
    md.write_text(format_markdown(summary, rows, meta), encoding="utf-8")
    return jsonl, md


def main() -> None:
    from src.observability import init

    init()
    p = argparse.ArgumentParser(description="Evaluate the research agent")
    p.add_argument("--dataset", type=Path, default=DATASET_PATH)
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--tags", nargs="*", help="only questions with one of these tags")
    p.add_argument("--web", choices=["cache", "live", "offline"], default="cache",
                   help="cache: replay saved web responses, else call and save (default)")
    p.add_argument("--judge", action="store_true", help="LLM-as-judge faithfulness (extra LLM call per question)")
    p.add_argument("--judge-model", help="model for the judge (default: LLM_MODEL)")
    args = p.parse_args()

    items = load_dataset(args.dataset, args.limit, args.tags)
    if not items:
        raise SystemExit("No questions to run (check the dataset path, --tags and --limit).")
    print(f"Evaluating {len(items)} question(s), web={args.web}, judge={args.judge}")
    rows, meta = asyncio.run(evaluate(items, args.web, args.judge, args.judge_model))
    summary = summarize(rows)
    jsonl, md = save_results(rows, summary, meta)
    print("\n" + format_markdown(summary, rows, meta))
    print(f"Saved: {md}\n       {jsonl}")


if __name__ == "__main__":
    main()