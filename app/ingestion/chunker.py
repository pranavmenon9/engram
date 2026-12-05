"""Split sections into overlapping chunks of roughly `size` characters.

Why characters, not tokens: simple and model-independent. We split on paragraph
and sentence boundaries first so chunks rarely cut a sentence in half; the
overlap keeps context that sits on a boundary retrievable from both sides.
Chunk size is a tunable we compare in Phase 3.
"""
import re
from dataclasses import dataclass

from app.ingestion.loaders import Section

_SPLIT_ORDER = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    text: str
    page: int | None
    section: str | None
    index: int  # position within the document


def clean_text(text: str) -> str:
    """Normalise whitespace; PDFs in particular contain many stray newlines/spaces."""
    text = text.replace("\r\n", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split(text: str, size: int, level: int = 0) -> list[str]:
    """Recursively cut text at the coarsest separator that keeps pieces <= size."""
    if len(text) <= size:
        return [text]
    if level >= len(_SPLIT_ORDER):  # no separator left: hard cut
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep = _SPLIT_ORDER[level]
    pieces = [p for p in text.split(sep) if p]
    if len(pieces) == 1:
        return _split(text, size, level + 1)
    out: list[str] = []
    for p in pieces:
        out.extend(_split(p, size, level + 1) if len(p) > size else [p])
    # Re-join small neighbours so we don't create tiny fragments.
    merged: list[str] = []
    cur = ""
    for p in out:
        if cur and len(cur) + len(sep) + len(p) > size:
            merged.append(cur)
            cur = p
        else:
            cur = f"{cur}{sep}{p}" if cur else p
    if cur:
        merged.append(cur)
    return merged


def chunk_sections(sections: list[Section], size: int = 1000, overlap: int = 150) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    chunks: list[Chunk] = []
    for sec in sections:
        text = clean_text(sec.text)
        if not text:
            continue
        pieces = _split(text, size)
        for i, piece in enumerate(pieces):
            if i > 0 and overlap:
                tail = pieces[i - 1][-overlap:]
                # start the overlap at a word boundary
                tail = tail[tail.find(" ") + 1:] if " " in tail else tail
                piece = f"{tail} {piece}"
            chunks.append(Chunk(piece.strip(), sec.page, sec.section, len(chunks)))
    return chunks
