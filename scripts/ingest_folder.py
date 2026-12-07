"""Ingest every supported file in a folder (plus optional URLs) with one command.

    python scripts/ingest_folder.py data/sample_docs
    python scripts/ingest_folder.py data/sample_docs --url https://example.com/article

Files are processed by a small background thread pool; the script polls the
status table and prints each file's status when finished.
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.embedder import get_embedder  # noqa: E402
from app.ingestion.pipeline import process_document, register_source  # noqa: E402
from app.ingestion.status import get_registry  # noqa: E402
from app.ingestion.store import get_store  # noqa: E402

SUPPORTED = {".pdf", ".md", ".markdown", ".txt"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--url", action="append", default=[], help="web page to ingest (repeatable)")
    ap.add_argument("--user", default="demo-user")
    ap.add_argument("--workspace", default="default")
    ap.add_argument("--skip-ready", action="store_true",
                    help="leave documents that are already 'ready' alone (retry only the failed ones)")
    a = ap.parse_args()

    files = sorted(p for p in a.folder.rglob("*") if p.suffix.lower() in SUPPORTED)
    sources = [str(p) for p in files] + a.url
    if not sources:
        print("Nothing to ingest.")
        return 1

    registry, embedder, store = get_registry(), get_embedder(), get_store()
    if a.skip_ready:
        def done(src: str) -> bool:
            name = src if src.startswith("http") else Path(src).name
            d = registry.get(registry.make_id(a.user, a.workspace, name), a.user)
            return bool(d and d["status"] == "ready")
        sources = [s for s in sources if not done(s)]
        if not sources:
            print("Everything is already ready.")
            return 0
    ids = [register_source(registry, user_id=a.user, workspace=a.workspace, source=s)
           for s in sources]
    print(f"Queued {len(ids)} documents (status: processing)...")

    with ThreadPoolExecutor(max_workers=2) as pool:
        for doc_id in ids:
            pool.submit(process_document, doc_id, user_id=a.user, workspace=a.workspace,
                        registry=registry, store=store, embedder=embedder)
        while any(registry.get(i, a.user)["status"] == "processing" for i in ids):
            time.sleep(0.5)

    failed = 0
    for i in ids:
        d = registry.get(i, a.user)
        extra = f"{d['num_chunks']} chunks" if d["status"] == "ready" else d["error"]
        print(f"  [{d['status']:<10}] {d['name']}  ({extra})")
        failed += d["status"] == "failed"
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
