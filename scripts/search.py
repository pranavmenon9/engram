"""Search ingested chunks from the command line.

    python scripts/search.py "what is overfitting?" --top-k 5
"""
import argparse
import textwrap
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.embedder import get_embedder  # noqa: E402
from app.ingestion.store import get_store  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--user", default="demo-user")
    ap.add_argument("--workspace", default="default")
    a = ap.parse_args()

    hits = get_store().search(user_id=a.user, workspace=a.workspace,
                              query_vector=get_embedder().embed_query(a.query), top_k=a.top_k)
    for h in hits:
        where = f"page {h['page']}" if h["page"] else (h["section"] or "-")
        print(f"{h['score']:.3f}  [{h['file_name']}, {where}]")
        print(textwrap.indent(h["text"][:300], "    ") + "\n")


if __name__ == "__main__":
    main()
