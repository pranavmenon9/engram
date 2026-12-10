"""FastAPI app: upload a file or URL, get status, list documents, ask questions (/ask).

Uploads return immediately with status=processing; the heavy work (parse,
embed) runs in a background task and the client polls GET /documents/{id}.
Every data route needs a login token (Authorization: Bearer ...); the user id comes from the
verified token only (see app/auth.py), so a client cannot name someone else's data.
"""
import re
import shutil
import uuid
from contextlib import asynccontextmanager
import threading
from dataclasses import asdict, replace
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.auth import create_token, current_user, get_users
from app.config import get_settings
from app.ingestion.embedder import get_embedder
from app.ingestion.pipeline import process_document, register_source
from app.ingestion.status import get_registry
from app.ingestion.store import get_store
from app.agent.graph import STRATEGIES, run_agent
from app.agent.runtime import get_agent_deps
from app.memory.client import MemoryUnavailable, get_memory_client
from app.memory.extract import remember_turn
from app.memory.history import get_history
from app.rag.llm import get_llm_for

@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_registry().fail_interrupted()
    _warm_memory()
    yield


app = FastAPI(title="Engram", lifespan=lifespan)


def _warm_memory() -> None:
    """Start the memory server in the background: its first start loads the embedding model
    (about a minute), and we would rather not make the first user question pay for that."""
    client = get_memory_client()
    if client is not None:
        def start():
            try:
                client.start()
            except MemoryUnavailable:
                pass  # the agent copes with missing memory; /ask just runs without it
        threading.Thread(target=start, daemon=True, name="memory-warmup").start()


def _run(doc_id: str, user_id: str, workspace: str) -> None:
    process_document(doc_id, user_id=user_id, workspace=workspace, registry=get_registry(),
                     store=get_store(), embedder=get_embedder())


@app.get("/health")
def health():
    return {"ok": True}


class Credentials(BaseModel):
    username: str
    password: str


@app.post("/auth/signup", status_code=201)
def signup(c: Credentials):
    try:
        user_id = get_users().create(c.username, c.password)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"access_token": create_token(user_id), "token_type": "bearer", "username": c.username.strip().lower()}


@app.post("/auth/login")
def login(c: Credentials):
    try:
        user_id = get_users().login(c.username, c.password)
    except PermissionError as e:
        raise HTTPException(429, str(e))
    if user_id is None:
        raise HTTPException(401, "Wrong username or password")
    return {"access_token": create_token(user_id), "token_type": "bearer", "username": c.username.strip().lower()}


@app.get("/me")
def me(x_user_id: str = Depends(current_user)):
    name = get_users().username_of(x_user_id)
    if name is None:  # a valid token for an account that no longer exists (e.g. the database was reset)
        raise HTTPException(401, "Account not found; log in again", headers={"WWW-Authenticate": "Bearer"})
    return {"username": name,
            "questions_left": get_users().questions_left(x_user_id, get_settings().daily_question_limit)}


@app.get("/workspaces")
def list_workspaces(x_user_id: str = Depends(current_user)):
    """The caller's workspaces (a workspace exists once it holds a document)."""
    return get_registry().workspaces(x_user_id)


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str, x_user_id: str = Depends(current_user)):
    if get_registry().get(doc_id, x_user_id) is None:  # also proves the document is the caller's
        raise HTTPException(404, "Document not found")
    get_store().delete_document(doc_id)
    get_registry().delete(doc_id, x_user_id)
    return {"deleted": True}


@app.post("/workspaces/{workspace}/documents", status_code=202)
async def upload(workspace: str, background: BackgroundTasks,
                 file: UploadFile | None = File(None), url: str | None = Form(None),
                 x_user_id: str = Depends(current_user)):
    if not re.fullmatch(r"[\w][\w .-]{0,63}", workspace) or ".." in workspace:
        raise HTTPException(400, "Workspace names: 1-64 letters, digits, spaces, _ . -")  # it becomes a folder name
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
def get_document(doc_id: str, x_user_id: str = Depends(current_user)):
    doc = get_registry().get(doc_id, x_user_id)
    if doc is None:
        raise HTTPException(404, "Document not found")
    return doc


@app.get("/workspaces/{workspace}/documents")
def list_documents(workspace: str, x_user_id: str = Depends(current_user)):
    return get_registry().list(x_user_id, workspace)


class AskRequest(BaseModel):
    question: str
    workspace: str = "default"
    top_k: int | None = None
    strategy: str | None = None  # basic | corrective | self_rag | adaptive | full
    session_id: str = "default"  # one chat conversation; the history is kept per (user, session)


@app.post("/ask")
def ask(req: AskRequest, background: BackgroundTasks, x_user_id: str = Depends(current_user)):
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
    if not get_users().use_question(x_user_id, settings.daily_question_limit):
        raise HTTPException(429, f"Daily limit reached ({settings.daily_question_limit} questions per day). "
                                 "This keeps the shared free AI quota fair for everyone; try again tomorrow (UTC).")
    memory = deps.memory if settings.memory_enabled else None
    cfg = replace(STRATEGIES[strategy], memory=memory is not None, history=True, followup=True)
    history = get_history()
    past = history.recent(x_user_id, req.session_id)
    try:
        result = run_agent(req.question, user_id=x_user_id, workspace=req.workspace, cfg=cfg, deps=deps,
                           answer_size=settings.answer_model, top_k=req.top_k or settings.top_k, history=past)
    except Exception as e:
        # The free Groq tier has a daily token cap shared by all users; say so instead of a bare 500.
        if "429" in str(e) or "rate limit" in str(e).lower():
            raise HTTPException(503, "The shared AI quota is used up for now. Please try again later.") from e
        raise
    history.add(x_user_id, req.session_id, "user", req.question)
    history.add(x_user_id, req.session_id, "assistant", result.answer)
    if memory is not None:  # after the response is sent, so learning never slows the answer
        background.add_task(_learn, memory, x_user_id, req.question)
    return asdict(result)


def _learn(memory, user_id: str, message: str) -> None:
    try:
        remember_turn(memory, get_llm_for("small"), user_id, message)
    except Exception:  # learning is best-effort: never let it crash the server
        pass


def _memory_or_503():
    client = get_memory_client()
    if client is None:
        raise HTTPException(404, "Memory is switched off (MEMORY_ENABLED=false)")
    return client


@app.get("/memories")
def list_memories(x_user_id: str = Depends(current_user)):
    """What Engram remembers about the caller - users can always see their own memories."""
    try:
        return _memory_or_503().list(x_user_id)
    except MemoryUnavailable as e:
        raise HTTPException(503, str(e))


@app.delete("/memories/{memory_id}")
def delete_memory(memory_id: str, x_user_id: str = Depends(current_user)):
    try:
        if not _memory_or_503().delete(x_user_id, memory_id):
            raise HTTPException(404, "Memory not found")
    except MemoryUnavailable as e:
        raise HTTPException(503, str(e))
    return {"deleted": True}


@app.delete("/memories")
def clear_memories(x_user_id: str = Depends(current_user)):
    try:
        return {"deleted": _memory_or_503().clear(x_user_id)}
    except MemoryUnavailable as e:
        raise HTTPException(503, str(e))
