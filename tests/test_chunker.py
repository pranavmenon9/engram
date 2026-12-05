import pytest

from app.ingestion.chunker import chunk_sections, clean_text
from app.ingestion.loaders import Section


def test_clean_text_collapses_whitespace():
    assert clean_text("a   b\r\n\n\n\nc") == "a b\n\nc"


def test_short_section_is_one_chunk_with_metadata():
    chunks = chunk_sections([Section("hello world", page=3)], size=100, overlap=10)
    assert len(chunks) == 1 and chunks[0].page == 3 and chunks[0].index == 0


def test_long_text_split_within_size_plus_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_sections([Section(text, section="S")], size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 + 50 + 1 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(c.section == "S" for c in chunks)


def test_overlap_repeats_text_from_previous_chunk():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_sections([Section(text)], size=200, overlap=40)
    assert chunks[0].text.split()[-1] in chunks[1].text


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_sections([Section("x")], size=10, overlap=10)
