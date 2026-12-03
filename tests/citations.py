import pytest

from src.agent.nodes import check_citations, parse_citation_ids
from src.agent.report import renumber_citations

CLAIM = "word " * 25  # a claim-length line (over 80 characters)


def test_parse_handles_groups_lists_and_ignores_years():
    assert parse_citation_ids("a [1] b [2, 5] c [3;4] d [2024] e [12][7]") == [1, 2, 5, 3, 4, 12, 7]


def test_short_lines_and_headings_are_not_claims():
    r = check_citations("# Heading\n\nShort line.\n\n" + CLAIM + "[1].", {1, 2})
    assert r["ok"] and r["claims"] == 1 and r["uncited"] == []


def test_unknown_citation_numbers_fail_the_check():
    r = check_citations("- " + CLAIM + "[7]", {1, 2})
    assert not r["ok"] and r["invalid_ids"] == [7]


def test_code_blocks_and_tables_are_skipped():
    r = check_citations("```\n" + "code " * 40 + "\n```\n| " + "cell " * 40 + "|", {1})
    assert r["ok"] and r["claims"] == 0


def test_a_quarter_of_uncited_claims_is_tolerated():
    cited, uncited = CLAIM + "[1].\n", CLAIM + ".\n"
    assert check_citations(cited * 3 + uncited, {1}, max_uncited_ratio=0.25)["ok"]
    assert not check_citations(cited + uncited, {1}, max_uncited_ratio=0.25)["ok"]


def test_bullets_are_checked_individually():
    r = check_citations(f"- {CLAIM}[1].\n- {CLAIM}.\n", {1}, max_uncited_ratio=0.0)
    assert not r["ok"] and len(r["uncited"]) == 1


EVIDENCE = {i: {"id": i, "title": f"T{i}", "url": f"https://x/{i}", "origin": "web", "text": ""} for i in (1, 2, 3, 5)}


def test_renumber_follows_first_use_and_returns_sources_in_that_order():
    text, sources, removed = renumber_citations("A [3]. B [1, 3]. C [5].", EVIDENCE)
    assert text == "A [1]. B [2][1]. C [3]."
    assert [(s["id"], s["title"]) for s in sources] == [(1, "T3"), (2, "T1"), (3, "T5")]
    assert removed == []


def test_renumber_drops_unknown_ids_and_keeps_years():
    text, sources, removed = renumber_citations("Fact [9] and more [1][9]. Year [2024].", EVIDENCE)
    assert "[9]" not in text and "[2024]" in text and removed == [9]
    assert text.startswith("Fact and more [1].")  # no stray space before the full stop
    assert len(sources) == 1


def test_chunks_of_the_same_source_share_one_number():
    ev = {i: {"id": i, "title": "Paper", "source": "p.pdf", "origin": "document", "text": ""} for i in (1, 2, 3)}
    ev[4] = {"id": 4, "title": "Web", "url": "https://w/1", "origin": "web", "text": ""}
    text, sources, _ = renumber_citations("A [2]. B [1][3]. C [4]. D [1, 3].", ev)
    assert text == "A [1]. B [1]. C [2]. D [1]."
    assert [(s["id"], s["title"]) for s in sources] == [(1, "Paper"), (2, "Web")]


@pytest.mark.parametrize("answer", ["No citations at all.", ""])
def test_renumber_handles_answers_without_citations(answer):
    text, sources, removed = renumber_citations(answer, EVIDENCE)
    assert text == answer and sources == [] and removed == []