"""Turn a PDF / Markdown file / web URL into plain-text 'sections'.

A Section keeps the location it came from (PDF page or Markdown heading) so
every chunk can later be cited as [file, page].
"""
import ipaddress
import re
import socket
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass
class Section:
    text: str
    page: int | None = None      # PDF page number (1-based)
    section: str | None = None   # Markdown heading / web page title


class LoadError(Exception):
    """Raised with a human-readable reason; it is stored as the file's failure reason."""


# PyMuPDF is not thread-safe: two uploads parsed at once (background tasks, thread pool)
# can crash with "SystemError: error return without exception set". Parsing is quick;
# the slow part (embedding) stays parallel, so we only serialise this step.
_PDF_LOCK = threading.Lock()


def load_pdf(path: Path) -> list[Section]:
    with _PDF_LOCK:
        return _load_pdf(path)


def _load_pdf(path: Path) -> list[Section]:
    import pymupdf  # PyMuPDF

    try:
        doc = pymupdf.open(path)
    except Exception as e:
        raise LoadError(f"Could not open PDF: {e}") from e
    sections = []
    with doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if text:
                sections.append(Section(text=text, page=i))
    if not sections:
        raise LoadError("PDF has no extractable text (scanned images need OCR, not supported yet)")
    return sections


_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def load_markdown(path: Path) -> list[Section]:
    """Split on headings so each chunk knows which section it belongs to."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise LoadError("File is not valid UTF-8 text") from e
    sections: list[Section] = []
    title, buf = None, []
    in_code = False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(text=body, section=title))

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m:
            flush()
            title, buf = m.group(2), []
        else:
            buf.append(line)
    flush()
    if not sections:
        raise LoadError("Markdown file is empty")
    return sections


def _check_public_url(url: str) -> None:
    """Block non-http(s) and private/loopback hosts so users can't make the server
    fetch internal addresses (SSRF)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise LoadError("URL must start with http:// or https://")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror as e:
        raise LoadError(f"Could not resolve host {parsed.hostname}") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise LoadError("URL points to a private or local address, which is not allowed")


def load_url(url: str) -> list[Section]:
    import trafilatura

    _check_public_url(url)
    html = trafilatura.fetch_url(url)
    if not html:
        raise LoadError("Could not download the page")
    text = trafilatura.extract(html, include_comments=False, include_tables=True)
    if not text:
        raise LoadError("No readable article text found on the page")
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta and meta.title else None) or url
    return [Section(text=text, section=title)]


def load_file(path: Path) -> list[Section]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext in (".md", ".markdown", ".txt"):
        return load_markdown(path)
    raise LoadError(f"Unsupported file type '{ext}' (supported: .pdf, .md, .txt, or a web URL)")
