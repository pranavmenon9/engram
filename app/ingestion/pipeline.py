"""The ingestion pipeline: load -> clean -> chunk -> embed -> store, with status.

`process_document` never raises: any error is recorded as status=failed with a
reason, so a bad upload can't crash a background worker or hide silently.
"""
import logging
from pathlib import Path

from app.config import Settings, get_settings
from app.ingestion.chunker import chunk_sections
from app.ingestion.loaders import LoadError, load_file, load_url
from app.ingestion.status import DocumentRegistry

log = logging.getLogger(__name__)


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def register_source(registry: DocumentRegistry, *, user_id: str, workspace: str, source: str) -> str:
    """Create the status row (status=processing) and return its id immediately."""
    name = source if is_url(source) else Path(source).name
    return registry.create(user_id, workspace, name, source)


def process_document(doc_id: str, *, user_id: str, workspace: str, registry: DocumentRegistry,
                     store, embedder, settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    doc = registry.get(doc_id, user_id)
    if doc is None:
        return
    try:
        source = doc["source"]
        sections = load_url(source) if is_url(source) else load_file(Path(source))
        chunks = chunk_sections(sections, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            raise LoadError("No text left after cleaning")
        vectors = embedder.embed_documents([c.text for c in chunks])
        store.delete_document(doc_id)
        store.add_chunks(user_id=user_id, workspace=workspace, doc_id=doc_id,
                         file_name=doc["name"], chunks=chunks, vectors=vectors)
        registry.mark_ready(doc_id, len(chunks))
    except LoadError as e:
        registry.mark_failed(doc_id, str(e))
    except Exception as e:  # unexpected: keep a short reason, log the traceback
        log.exception("Ingestion failed for %s", doc_id)
        registry.mark_failed(doc_id, f"Unexpected error: {type(e).__name__}: {e}")
