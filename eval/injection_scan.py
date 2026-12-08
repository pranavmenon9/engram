"""How often does the injection screening drop a legitimate passage?

    python eval/injection_scan.py

Runs the screening patterns over every chunk of the evaluation corpus (public papers and
articles, none of which is an attack) and lists what it would drop. Every hit is a false positive.
"""
import json

import common  # noqa: F401  (must come first: points at the evaluation store)

from app.agent.guardrails import INJECTION_PATTERNS, looks_like_injection
from app.ingestion.embedder import get_embedder
from app.ingestion.store import get_store

chunks = get_store().all_chunks(user_id=common.EVAL_USER, workspace=common.EVAL_WORKSPACE)
flagged = [c for c in chunks if looks_like_injection(c["text"])]
print(f"{len(flagged)} of {len(chunks)} chunks flagged ({100 * len(flagged) / len(chunks):.2f}%)")
for c in flagged[:15]:
    print("-", c["file_name"], "|", c["text"][:140].replace("\n", " "))
out = {"chunks": len(chunks), "flagged": len(flagged), "patterns": len(INJECTION_PATTERNS),
       "examples": [{"file": c["file_name"], "text": c["text"][:200]} for c in flagged[:15]]}
(common.ROOT / "eval" / "results" / "injection_scan.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
