"""Download the public evaluation corpus listed in eval/corpus_manifest.json.

    python scripts/build_corpus.py

Why a manifest + script instead of committing the files: papers are copyrighted and
large, but anyone can re-run this to get the same corpus. Files that already exist are
skipped, so it is safe to re-run. Be polite to servers: one request at a time, with a pause.
"""
import json
import re
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.loaders import _check_public_url  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "corpus"
HEADERS = {"User-Agent": "engram-eval-corpus-builder (student RAG project)"}


def get_arxiv(client: httpx.Client, arxiv_id: str) -> str:
    dest = OUT / f"arxiv_{arxiv_id}.pdf"
    if dest.exists():
        return "exists"
    r = client.get(f"https://arxiv.org/pdf/{arxiv_id}", follow_redirects=True, timeout=60)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError("response is not a PDF")
    dest.write_bytes(r.content)
    return f"{len(r.content) // 1024} KB"


def get_web(url: str) -> str:
    import trafilatura

    name = re.sub(r"[^A-Za-z0-9]+", "_", url.split("://", 1)[1]).strip("_")[:80]
    dest = OUT / f"web_{name}.md"
    if dest.exists():
        return "exists"
    _check_public_url(url)
    html = trafilatura.fetch_url(url)
    text = html and trafilatura.extract(html, include_tables=True)
    if not text:
        raise ValueError("no readable text")
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta and meta.title else url)
    dest.write_text(f"# {title}\n\nSource: {url}\n\n{text}\n", encoding="utf-8")
    return f"{len(text) // 1024} KB text"


def main() -> int:
    manifest = json.loads((ROOT / "eval" / "corpus_manifest.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    failures = 0
    with httpx.Client(headers=HEADERS) as client:
        jobs = [("arxiv " + i, lambda i=i: get_arxiv(client, i)) for i in manifest["arxiv"]]
        jobs += [(u, lambda u=u: get_web(u)) for u in manifest["web"]]
        for label, job in jobs:
            try:
                print(f"  ok   {label}  ({job()})")
            except Exception as e:
                failures += 1
                print(f"  FAIL {label}  ({type(e).__name__}: {e})")
            time.sleep(3)
    print(f"Done. {len(jobs) - failures}/{len(jobs)} available in {OUT}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
