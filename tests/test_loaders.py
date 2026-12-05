import pymupdf
import pytest

from app.ingestion.loaders import LoadError, load_file, load_url


def test_markdown_sections_use_headings(tmp_path):
    p = tmp_path / "n.md"
    p.write_text("# A\nalpha text\n## B\nbeta text\n")
    secs = load_file(p)
    assert [(s.section, s.text) for s in secs] == [("A", "alpha text"), ("B", "beta text")]


def test_empty_markdown_fails_with_reason(tmp_path):
    p = tmp_path / "e.md"
    p.write_text("")
    with pytest.raises(LoadError, match="empty"):
        load_file(p)


def test_pdf_keeps_page_numbers(tmp_path):
    p = tmp_path / "d.pdf"
    doc = pymupdf.open()
    for t in ("first page text", "second page text"):
        doc.new_page().insert_text((72, 72), t)
    doc.save(p)
    secs = load_file(p)
    assert [s.page for s in secs] == [1, 2]


def test_corrupt_pdf_fails_with_reason(tmp_path):
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"not a pdf")
    with pytest.raises(LoadError):
        load_file(p)


def test_unsupported_extension(tmp_path):
    p = tmp_path / "x.exe"
    p.write_bytes(b"x")
    with pytest.raises(LoadError, match="Unsupported"):
        load_file(p)


@pytest.mark.parametrize("url", ["http://localhost/x", "http://127.0.0.1:6333", "ftp://example.com/a"])
def test_url_blocks_local_and_non_http(url):
    with pytest.raises(LoadError):
        load_url(url)
