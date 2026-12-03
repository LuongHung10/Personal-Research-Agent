from __future__ import annotations

import argparse
import hashlib
import logging
import re
from pathlib import Path

from src.config import settings
from src.rag.pipeline import count, delete_source, upsert_chunks

logger = logging.getLogger(__name__)

SUPPORTED = {".txt", ".md", ".pdf"}

_PARAGRAPH_RE = re.compile(r"\n\s*\n")
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")
# A single "sentence" longer than this (e.g. a table dump with no punctuation) is
# wrapped on word boundaries so it still fits the embedding model's input limit.
MAX_UNIT_CHARS = 2000


def read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _wrap_long(sentence: str) -> list[str]:
    if len(sentence) <= MAX_UNIT_CHARS:
        return [sentence]
    pieces: list[str] = []
    current = ""
    for word in sentence.split(" "):
        if current and len(current) + 1 + len(word) > MAX_UNIT_CHARS:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


def _split_units(text: str) -> list[tuple[str, bool]]:
    """Split text into sentences. Each unit is (sentence, starts_new_paragraph)."""
    units: list[tuple[str, bool]] = []
    for paragraph in _PARAGRAPH_RE.split(text):
        paragraph = " ".join(paragraph.split())  # re-join hard-wrapped lines
        if not paragraph:
            continue
        for i, sentence in enumerate(_SENTENCE_RE.split(paragraph)):
            for j, piece in enumerate(_wrap_long(sentence)):
                units.append((piece, i == 0 and j == 0))
    return units


def _render(units: list[tuple[str, bool]]) -> str:
    out = ""
    for idx, (sentence, new_paragraph) in enumerate(units):
        if idx:
            out += "\n\n" if new_paragraph else " "
        out += sentence
    return out


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """Pack whole sentences into chunks of roughly `size` characters.

    - Chunks never cut a sentence; a sentence longer than `size` stays whole
      (up to MAX_UNIT_CHARS).
    - Paragraph breaks are preserved inside chunks.
    - `overlap` carries the last few whole sentences into the next chunk.
    """
    size = size or settings.chunk_size
    overlap = overlap if overlap is not None else settings.chunk_overlap

    chunks: list[str] = []
    current: list[tuple[str, bool]] = []

    for unit in _split_units(text):
        if current and len(_render([*current, unit])) > size:
            chunks.append(_render(current))
            carry: list[tuple[str, bool]] = []
            carried = 0
            for u in reversed(current):
                if carried + len(u[0]) > overlap:
                    break
                carry.insert(0, u)
                carried += len(u[0])
            current = carry
        current.append(unit)

    if current:
        chunks.append(_render(current))
    return chunks


def ingest_file(path: Path) -> int:
    """Ingest one file. Returns the number of chunks written (idempotent)."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED:
        logger.warning("Skipping unsupported file: %s", path)
        return 0

    chunks = chunk_text(read_file(path))
    if not chunks:
        logger.warning("No text extracted from %s", path)
        return 0

    try:
        source = str(path.resolve().relative_to(settings.data_dir.resolve()))
    except ValueError:
        source = path.name

    # Remove old chunks first so a re-ingest with different chunking leaves no stale rows.
    delete_source(source)

    ids = [hashlib.sha1(f"{source}:{i}".encode()).hexdigest() for i in range(len(chunks))]
    metadatas = [
        {"source": source, "title": path.stem, "chunk": i} for i in range(len(chunks))
    ]
    upsert_chunks(ids, chunks, metadatas)
    logger.info("Ingested %s (%d chunks)", source, len(chunks))
    return len(chunks)


def ingest_directory(directory: Path | None = None) -> int:
    directory = Path(directory or settings.data_dir)
    if not directory.exists():
        logger.warning("Directory does not exist: %s", directory)
        return 0
    total = 0
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            total += ingest_file(path)
    return total


def main() -> None:
    from src.observability import init

    init()
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG store")
    parser.add_argument("paths", nargs="*", help="Files or directories (default: data_dir)")
    args = parser.parse_args()

    total = 0
    for p in map(Path, args.paths) if args.paths else [settings.data_dir]:
        if not p.exists():
            logger.error("Path does not exist: %s", p)
            continue
        total += ingest_directory(p) if p.is_dir() else ingest_file(p)
    logger.info("Done: %d chunks written, %d total in store", total, count())


if __name__ == "__main__":
    main()