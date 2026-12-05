from app.ingestion.pipeline import process_document, register_source


def _ingest(path, registry, store, embedder, user="alice", ws="w1"):
    doc_id = register_source(registry, user_id=user, workspace=ws, source=str(path))
    assert registry.get(doc_id, user)["status"] == "processing"
    process_document(doc_id, user_id=user, workspace=ws, registry=registry,
                     store=store, embedder=embedder)
    return doc_id


def test_markdown_becomes_ready_and_searchable(tmp_path, registry, store, embedder):
    p = tmp_path / "ml.md"
    p.write_text("# Overfitting\nOverfitting means memorizing noise in training data.\n"
                 "# Cooking\nBoil pasta in salted water for ten minutes.\n")
    doc_id = _ingest(p, registry, store, embedder)
    doc = registry.get(doc_id, "alice")
    assert doc["status"] == "ready" and doc["num_chunks"] == 2

    hits = store.search(user_id="alice", workspace="w1",
                        query_vector=embedder.embed_query("what is overfitting"), top_k=2)
    assert hits[0]["section"] == "Overfitting"
    assert hits[0]["file_name"] == "ml.md" and hits[0]["user_id"] == "alice"


def test_failed_file_reports_reason(tmp_path, registry, store, embedder):
    p = tmp_path / "empty.md"
    p.write_text("")
    doc_id = _ingest(p, registry, store, embedder)
    doc = registry.get(doc_id, "alice")
    assert doc["status"] == "failed" and "empty" in doc["error"]


def test_reingest_does_not_duplicate_chunks(tmp_path, registry, store, embedder):
    p = tmp_path / "a.md"
    p.write_text("# T\nsome searchable text here\n")
    doc_id = _ingest(p, registry, store, embedder)
    process_document(doc_id, user_id="alice", workspace="w1", registry=registry,
                     store=store, embedder=embedder)
    hits = store.search(user_id="alice", workspace="w1",
                        query_vector=embedder.embed_query("searchable"), top_k=10)
    assert len(hits) == 1


def test_data_isolation_between_users_and_workspaces(tmp_path, registry, store, embedder):
    p = tmp_path / "secret.md"
    p.write_text("# Secret\nAlice private launch plan for the product.\n")
    _ingest(p, registry, store, embedder, user="alice", ws="w1")
    q = embedder.embed_query("launch plan")
    assert store.search(user_id="alice", workspace="w1", query_vector=q)
    assert store.search(user_id="bob", workspace="w1", query_vector=q) == []
    assert store.search(user_id="alice", workspace="other", query_vector=q) == []


def test_status_is_private_to_owner(tmp_path, registry, store, embedder):
    p = tmp_path / "a.md"
    p.write_text("# T\ntext\n")
    doc_id = _ingest(p, registry, store, embedder, user="alice")
    assert registry.get(doc_id, "bob") is None
    assert registry.list("bob") == []


def test_fail_interrupted_marks_only_processing_docs(registry):
    stuck = register_source(registry, user_id="alice", workspace="w1", source="a.md")
    done = register_source(registry, user_id="alice", workspace="w1", source="b.md")
    registry.mark_ready(done, 3)
    assert registry.fail_interrupted() == 1
    d = registry.get(stuck, "alice")
    assert d["status"] == "failed" and d["error"] == "interrupted by restart"
    assert registry.get(done, "alice")["status"] == "ready"
