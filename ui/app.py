"""Minimal Streamlit chat page. It only talks to the FastAPI backend over HTTP.

Run the backend first:  uvicorn app.api.main:app
Then:                   streamlit run ui/app.py
"""
import os
import time
import uuid

import httpx
import streamlit as st

API = os.environ.get("ENGRAM_API", "http://localhost:8000")

st.set_page_config(page_title="Engram", page_icon="🧠")
st.title("🧠 Engram")

with st.sidebar:
    user = st.text_input("User id (placeholder until login)", "demo-user")
    workspace = st.text_input("Workspace", "default")
    headers = {"X-User-Id": user}

    st.subheader("Add a document")
    upload = st.file_uploader("PDF / Markdown / text", type=["pdf", "md", "markdown", "txt"])
    url = st.text_input("...or a web URL")
    if st.button("Ingest") and (upload or url):
        if upload:
            r = httpx.post(f"{API}/workspaces/{workspace}/documents", headers=headers,
                           files={"file": (upload.name, upload.getvalue())}, timeout=60)
        else:
            r = httpx.post(f"{API}/workspaces/{workspace}/documents", headers=headers,
                           data={"url": url}, timeout=60)
        doc_id = r.json()["id"]
        with st.spinner("Processing..."):
            while (doc := httpx.get(f"{API}/documents/{doc_id}", headers=headers).json())[
                    "status"] == "processing":
                time.sleep(0.5)
        if doc["status"] == "ready":
            st.success(f"Ready: {doc['name']} ({doc['num_chunks']} chunks)")
        else:
            st.error(f"Failed: {doc['error']}")

    st.subheader("Documents")
    try:
        for d in httpx.get(f"{API}/workspaces/{workspace}/documents", headers=headers).json():
            icon = {"ready": "✅", "processing": "⏳", "failed": "❌"}[d["status"]]
            st.write(f"{icon} {d['name']}" + (f" - {d['error']}" if d["error"] else ""))
    except httpx.HTTPError:
        st.warning("Backend not reachable. Start it with: uvicorn app.api.main:app")

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.session_id = uuid.uuid4().hex[:8]  # a new chat = new short-term history

with st.sidebar:
    st.subheader("What Engram remembers about you")
    try:
        mems = httpx.get(f"{API}/memories", headers=headers, timeout=5)
        for m in (mems.json() if mems.status_code == 200 else []):
            a, b = st.columns([5, 1])
            a.caption(m["text"])
            if b.button("🗑", key=f"del-{m['id']}", help="Forget this"):
                httpx.delete(f"{API}/memories/{m['id']}", headers=headers, timeout=10)
                st.rerun()
        if mems.status_code == 200 and not mems.json():
            st.caption("Nothing yet. Tell it about yourself, e.g. \"I'm a data science student\".")
    except httpx.HTTPError:
        pass
    if st.button("New chat"):
        st.session_state.messages = []
        st.session_state.session_id = uuid.uuid4().hex[:8]
        st.rerun()

SOURCE_LABEL = {"documents": "📄 from your documents", "web": "🌐 from the web (not your documents)",
                "memory": "🧠 from what I remember about you"}


def show_sources(citations, source=None, memories=None):
    if source in SOURCE_LABEL:
        st.caption(SOURCE_LABEL[source])
    if memories:
        st.caption("Used memory: " + "; ".join(memories))
    if citations:
        with st.expander(f"Sources ({len(citations)})"):
            for c in citations:
                st.markdown(f"**{c['tag']}** (similarity {c['score']:.2f})")
                st.caption(c["text"])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_sources(m.get("citations"), m.get("source"), m.get("memories_used"))

if question := st.chat_input("Ask about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            r = httpx.post(f"{API}/ask", headers=headers, timeout=120,
                           json={"question": question, "workspace": workspace,
                                 "session_id": st.session_state.session_id})
            r.raise_for_status()
            data = r.json()
        except httpx.HTTPError as e:
            data = {"answer": f"Error talking to the backend: {e}", "citations": []}
        st.markdown(data["answer"])
        show_sources(data["citations"], data.get("source"), data.get("memories_used"))
    st.session_state.messages.append(
        {"role": "assistant", "content": data["answer"], "citations": data["citations"],
         "source": data.get("source"), "memories_used": data.get("memories_used")})
