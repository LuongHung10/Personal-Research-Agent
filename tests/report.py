from src.agent.report import _slug, build_report, save_report

EVIDENCE = [
    {"id": 1, "title": "BM25 explained", "url": "https://example.com/bm25", "origin": "web", "text": "x"},
    {"id": 2, "title": "Notes on RAG", "url": "", "source": "rag_notes.pdf", "origin": "document", "text": "y"},
]


def test_slug_handles_vietnamese_and_symbols():
    assert _slug("Tại sao bầu trời xanh?") == "tai-sao-bau-troi-xanh"
    assert _slug("Đường đi — RAG & BM25!") == "duong-di-rag-bm25"
    assert _slug("???") == "report"
    assert len(_slug("word " * 100)) <= 50


def test_report_lists_only_cited_sources_with_matching_numbers():
    state = {"query": "What is BM25?", "evidence": EVIDENCE, "evidence_ok": True,
             "answer": "It ranks documents [2]. It uses term frequency [1].", "warnings": []}
    markdown, sources, notes = build_report(state)
    assert "It ranks documents [1]. It uses term frequency [2]." in markdown
    assert "1. Notes on RAG _(local document: rag_notes.pdf)_" in markdown
    assert "2. [BM25 explained](https://example.com/bm25)" in markdown
    assert [s["title"] for s in sources] == ["Notes on RAG", "BM25 explained"] and notes == []


def test_report_adds_notes_for_gaps_and_unlinked_statements():
    state = {"query": "Q", "evidence": EVIDENCE, "evidence_ok": False, "evidence_gap": "no pricing data",
             "answer": "Claim [1] and bad [9].", "answer_retries": 2,
             "citation": {"ok": False, "uncited": ["some sentence"]}, "warnings": []}
    markdown, _, notes = build_report(state)
    assert "## Notes" in markdown
    assert any("no pricing data" in n for n in notes)
    assert any("[9]" in n for n in notes)
    assert any("1 statement(s)" in n for n in notes)


def test_a_title_written_by_the_model_is_not_repeated():
    state = {"query": "Passage re-ranking with BERT", "evidence": EVIDENCE, "evidence_ok": True,
             "answer": "# Passage Re-ranking with BERT\n\n## Overview\n\nIt ranks passages [1]."}
    markdown, _, _ = build_report(state)
    assert markdown.count("\n# ") == 0 and markdown.startswith("# Passage re-ranking with BERT\n")
    assert "## Overview" in markdown


def test_inline_enumerators_are_removed_but_math_is_kept():
    from src.agent.report import strip_enumerators
    text = "It is two-stage: (1) a retriever selects passages, and (2) a reader answers [1]. Use f(1) here."
    assert strip_enumerators(text) == "It is two-stage: a retriever selects passages, and a reader answers [1]. Use f(1) here."


def test_the_evidence_gap_note_has_a_single_full_stop():
    state = {"query": "Q", "evidence": EVIDENCE, "evidence_ok": False, "answer": "Claim [1].",
             "evidence_gap": "Nothing about latency or cost.  "}
    _, _, notes = build_report(state)
    assert notes == ["The evidence may be incomplete: Nothing about latency or cost."]


def test_failed_tools_are_reported_once_each():
    log = [
        {"name": "search_documents", "ok": False, "error": "Error: connection refused\n  (port 5432)", "auto": False},
        {"name": "search_documents", "ok": False, "error": "Error: connection refused", "auto": False, "forced": True},
        {"name": "fetch_page", "ok": False, "error": "Error: 404", "auto": True},  # automatic page reads are minor
        {"name": "web_search", "ok": True, "error": None, "auto": False},
    ]
    state = {"query": "Q", "evidence": EVIDENCE, "evidence_ok": True, "answer": "Claim [1].", "tool_log": log}
    _, _, notes = build_report(state)
    assert notes == ["The tool `search_documents` failed, so its results are missing: Error: connection refused (port 5432)"]


def test_save_report_writes_a_dated_slugged_file(reports_dir):
    path = save_report("# Hello\n", "Why is the sky blue?")
    assert path.endswith("why-is-the-sky-blue.md")
    assert open(path, encoding="utf-8").read() == "# Hello\n"