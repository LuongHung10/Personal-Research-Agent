from __future__ import annotations

import logging
import re
import unicodedata
from datetime import datetime

from src.agent.nodes import CITE_RE
from src.agent.state import AgentState, Evidence
from src.config import settings

logger = logging.getLogger(__name__)


def renumber_citations(
    answer: str, evidence_by_id: dict[int, Evidence]
) -> tuple[str, list[Evidence], list[int]]:
    """Renumber citations 1..N in order of first use and drop unknown ones.

    Returns (new_text, sources_in_new_order, removed_invalid_ids).
    """
    mapping: dict[int, int] = {}  # evidence id -> source number
    by_key: dict[str, int] = {}  # source identity -> source number (chunks of one source share it)
    first: dict[int, Evidence] = {}
    removed: list[int] = []

    def ids_of(match: re.Match) -> list[int]:
        return [int(x) for x in re.split(r"\s*[,;]\s*", match.group(1))]

    def key_of(e: Evidence) -> str:
        if e.get("origin") == "document":
            return "doc:" + (e.get("source") or e.get("title") or str(e["id"]))
        return "web:" + (e.get("url") or e.get("title") or str(e["id"]))

    for m in CITE_RE.finditer(answer):
        for i in ids_of(m):
            if i in evidence_by_id:
                if i not in mapping:
                    num = by_key.setdefault(key_of(evidence_by_id[i]), len(by_key) + 1)
                    mapping[i] = num
                    first.setdefault(num, evidence_by_id[i])
            elif i not in removed:
                removed.append(i)

    def repl(m: re.Match) -> str:
        nums: list[int] = []
        for i in ids_of(m):
            if i in mapping and mapping[i] not in nums:  # [2][2] after merging becomes [2]
                nums.append(mapping[i])
        return "".join(f"[{n}]" for n in nums)

    text = CITE_RE.sub(repl, answer)
    text = re.sub(r"(\[\d{1,3}\])(?:\1)+", r"\1", text)  # same source cited twice in a row
    if removed:  # tidy the gaps left by dropped citations (indentation at line start is kept)
        text = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)  # no stray space left before punctuation
    sources = [{**first[n], "id": n} for n in sorted(first)]
    return text, sources, removed


_ENUM_RE = re.compile(r"(?<![\w)])\(\d{1,2}\)[ \t]+(?=[A-Za-z])")


def strip_enumerators(text: str) -> str:
    """Remove inline list markers like "(1) ... (2) ..." that look like citations next to [1]."""
    return _ENUM_RE.sub("", text)


def _slug(text: str, max_len: int = 50) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text[:max_len].strip("-") or "report"


def _source_line(s: Evidence) -> str:
    title = (s.get("title") or s.get("url") or "source").replace("\n", " ").strip()
    if s.get("origin") == "document":
        where = f" _(local document: {s['source']})_" if s.get("source") else " _(local document)_"
        return f"{s['id']}. {title}{where}"
    if s.get("url"):
        return f"{s['id']}. [{title}]({s['url']})"
    return f"{s['id']}. {title}"


def build_report(state: AgentState) -> tuple[str, list[Evidence], list[str]]:
    evidence_by_id = {e["id"]: e for e in state.get("evidence", [])}
    body, sources, removed = renumber_citations(state.get("answer", ""), evidence_by_id)
    body = re.sub(r"\A\s*# [^\n]*\n+", "", body)  # the report adds its own title; drop a duplicate H1
    body = strip_enumerators(body)

    notes = list(state.get("warnings", []))
    if not state.get("evidence_ok", True) or state.get("evidence_gap"):
        gap = " ".join((state.get("evidence_gap") or "").split()).rstrip(". ")
        if gap:
            notes.append(f"The evidence may be incomplete: {gap[:400]}.")
    failed: dict[str, str] = {}  # tool failures must not be silent: they change what the answer is based on
    for call in state.get("tool_log", []):
        if not call.get("ok", True) and not call.get("auto"):
            failed.setdefault(call["name"], " ".join((call.get("error") or "unknown error").split())[:200])
    for name, error in failed.items():
        notes.append(f"The tool `{name}` failed, so its results are missing: {error}")
    citation = state.get("citation", {})
    if removed:
        notes.append(f"Removed citations to unknown sources: {removed}.")
    if citation and not citation.get("ok", True) and citation.get("uncited"):
        notes.append(
            f"{len(citation['uncited'])} statement(s) could not be linked to a source after "
            f"{state.get('answer_retries', 0)} attempt(s); treat them with caution."
        )

    title = " ".join(state["query"].split())[:100].rstrip("?").strip()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [f"# {title}", f"_Generated {stamp} · model {settings.llm_model}_", "", body.strip()]
    if sources:
        parts += ["", "## Sources", "", *(_source_line(s) for s in sources)]
    if notes:
        parts += ["", "## Notes", "", *(f"- {n}" for n in notes)]
    return "\n".join(parts).strip() + "\n", sources, notes


def save_report(markdown: str, query: str) -> str:
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    name = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{_slug(query)}.md"
    path = settings.reports_dir / name
    path.write_text(markdown, encoding="utf-8")
    return str(path)


async def finalize_node(state: AgentState) -> dict:
    """Graph node: build the report, save it under reports/, and expose the cited sources."""
    markdown, sources, notes = build_report(state)
    path = save_report(markdown, state["query"])
    logger.info("Report saved to %s", path)
    return {
        "report": markdown,
        "report_path": path,
        "sources": sources,
        "warnings": notes,
        "tool_log": state.get("tool_log", []),  # repeated here so the API stream can send it
    }