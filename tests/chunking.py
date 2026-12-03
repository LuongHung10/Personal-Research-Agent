import re

from src.rag.ingest import MAX_UNIT_CHARS, chunk_text

SENTENCES = [f"Sentence number {i} talks about retrieval and ranking in some detail." for i in range(40)]
TEXT = " ".join(SENTENCES)


def test_empty_and_whitespace_give_no_chunks():
    assert chunk_text("", size=200, overlap=50) == []
    assert chunk_text("  \n\n  ", size=200, overlap=50) == []


def test_a_sentence_is_never_cut():
    chunks = chunk_text(TEXT, size=300, overlap=0)
    assert len(chunks) > 1
    for c in chunks:
        assert c.startswith("Sentence number") and c.endswith(".")
    for s in SENTENCES:  # with no overlap every sentence lands intact in exactly one chunk
        assert sum(s in c for c in chunks) == 1


def test_chunks_respect_the_target_size():
    assert all(len(c) <= 300 for c in chunk_text(TEXT, size=300, overlap=100))


def test_overlap_repeats_whole_sentences():
    chunks = chunk_text(TEXT, size=300, overlap=150)
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:]):
        last_sentence = re.split(r"(?<=\.)\s+", a)[-1]
        assert last_sentence in b
        assert b.startswith("Sentence number")  # carried over from a whole-sentence boundary


def test_a_long_sentence_stays_whole():
    long_sentence = ("alpha " * 80).strip() + "."  # about 480 chars, more than the 300 target
    chunks = chunk_text(f"Short intro. {long_sentence} Short outro.", size=300, overlap=0)
    assert any(long_sentence in c for c in chunks)


def test_text_without_punctuation_is_wrapped_on_word_boundaries():
    chunks = chunk_text("word " * 1500, size=300, overlap=0)
    assert chunks and all(len(c) <= MAX_UNIT_CHARS for c in chunks)
    assert all(not c.startswith("or") and not c.endswith("wor") for c in chunks)


def test_paragraph_breaks_are_kept_inside_a_chunk():
    chunks = chunk_text("First paragraph, one sentence. Another one.\n\nSecond paragraph here.", size=500, overlap=0)
    assert len(chunks) == 1 and "\n\n" in chunks[0]


def test_lines_hard_wrapped_by_a_pdf_are_rejoined():
    chunks = chunk_text("This sentence was\nwrapped by a PDF. Next one.", size=500, overlap=0)
    assert "was wrapped by a PDF." in chunks[0]