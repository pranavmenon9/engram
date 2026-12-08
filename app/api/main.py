"""FastAPI app: upload a file or URL, get status, list documents, ask questions (/ask).

Uploads return immediately with status=processing; the heavy work (parse,
embed) runs in a background task and the client polls GET /documents/{id}.
User identity is a placeholder X-User-Id header until JWT login in Phase 6.
"""
import shutil
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from app.config import get_settings
from app.ingestion.embedder import get_embedder
from app.ingestion.pipeline import process_document, register_source
from app.ingestion.status import get_registry
from app.ingestion.store import get_store
from app.agent.graph import STRATEGIES, run_agent
from app.agent.runtime import get_agent_deps

@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_registry().fail_interrupted()
    yield


app = FastAPI(title="Engram", lifespan=lifespan)


def _run(doc_id: str, user_id: str, workspace: str) -> None:
    process_document(doc_id, user_id=user_id, workspace=workspace, registry=get_registry(),
                     store=get_store(), embedder=get_embedder())


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/workspaces/{workspace}/documents", status_code=202)
async def upload(workspace: str, background: BackgroundTasks,
                 file: UploadFile | None = File(None), url: str | None = Form(None),
                 x_user_id: str = Header("demo-user")):
    if (file is None) == (url is None):
        raise HTTPException(400, "Send exactly one of: file, url")
    if file is not None:
        dest_dir = Path(get_settings().upload_dir) / x_user_id / workspace
        dest_dir.mkdir(parents=True, exist_ok=True)
        # uuid prefix + basename only: stops path traversal and name clashes
        dest = dest_dir / f"{uuid.uuid4().hex[:8]}_{Path(file.filename or 'upload').name}"
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        source, name = str(dest), Path(file.filename or "upload").name
    else:
        source, name = url, None
    doc_id = register_source(get_registry(), user_id=x_user_id, workspace=workspace,
                             source=source, name=name)
    background.add_task(_run, doc_id, x_user_id, workspace)
    return {"id": doc_id, "status": "processing"}


@app.get("/documents/{doc_id}")
def get_document(doc_id: str, x_user_id: str = Header("demo-user")):
    doc = get_registry().get(doc_id, x_user_id)
    if doc is None:
        raise HTTPException(404, "Document not found")
    return doc


@app.get("/workspaces/{workspace}/documents")
def list_documents(workspace: str, x_user_id: str = Header("demo-user")):
    return get_registry().list(x_user_id, workspace)


class AskRequest(BaseModel):
    question: str
    workspace: str = "default"
    top_k: int | None = None
    strategy: str | None = None  # basic | corrective | self_rag | adaptive | full


@app.post("/ask")
def ask(req: AskRequest, x_user_id: str = Header("demo-user")):
    """Answer from the caller's own documents only (user_id comes from the header)."""
    if not req.question.strip():
        raise HTTPException(400, "Question is empty")
    settings = get_settings()
    strategy = req.strategy or settings.agent_strategy
    if strategy not in STRATEGIES:
        raise HTTPException(400, f"Unknown strategy {strategy!r}; choose one of {sorted(STRATEGIES)}")
    try:
        deps = get_agent_deps()
    except RuntimeError as e:  # e.g. missing GROQ_API_KEY
        raise HTTPException(503, str(e))
    result = run_agent(req.question, user_id=x_user_id, workspace=req.workspace,
                       cfg=STRATEGIES[strategy], deps=deps, answer_size=settings.answer_model,
                       top_k=req.top_k or settings.top_k)
    return asdict(result)
