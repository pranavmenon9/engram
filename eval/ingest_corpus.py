"""Ingest eval/corpus/ into the separate evaluation store.

    python eval/ingest_corpus.py
"""
import sys

import common  # noqa: F401  (must come first: sets the evaluation store paths)

sys.path.insert(0, str(common.ROOT / "scripts"))
import ingest_folder  # noqa: E402

if __name__ == "__main__":
    sys.argv = ["ingest_folder.py", str(common.CORPUS_DIR),
                "--user", common.EVAL_USER, "--workspace", common.EVAL_WORKSPACE]
    sys.exit(ingest_folder.main())
