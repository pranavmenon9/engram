"""Settings shared by every evaluation script.

Why a separate store: the evaluation corpus lives in its own Qdrant folder and SQLite file,
so evaluating never touches (or is polluted by) your demo documents, and the running API
and an evaluation script can't fight over the same embedded-Qdrant lock.
Import this module BEFORE anything from `app` so the environment overrides take effect.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("QDRANT_PATH", str(ROOT / "data" / "qdrant_eval"))
os.environ.setdefault("QDRANT_URL", "")
os.environ.setdefault("SQLITE_PATH", str(ROOT / "data" / "engram_eval.db"))

EVAL_USER = "eval-user"
EVAL_WORKSPACE = "corpus"
CORPUS_DIR = ROOT / "eval" / "corpus"
GOLDEN_SET = ROOT / "eval" / "golden_set.json"
