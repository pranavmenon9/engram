"""Streamlit front end. It only talks to the FastAPI backend over HTTP. The login token is kept in
the session and also in a browser cookie, so a page refresh does not log you out.

Run the backend first:  uvicorn app.api.main:app
Then:                   streamlit run ui/app.py
"""
import json
import os
import time
import uuid

import httpx
import streamlit as st
import streamlit.components.v1 as components

COOKIE = "engram_token"
API = os.environ.get("ENGRAM_API", "http://localhost:8000")
SOURCE_LABEL = {"documents": ("📄", "From your documents"), "web": ("🌐", "From the web, not your documents"),
                "memory": ("🧠", "From what I remember about you"),
                "chat": ("💬", "Reworked from my previous answer, no new search")}

st.set_page_config(page_title="Engram", page_icon="🧠", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 980px;}
  h1 {letter-spacing: -0.5px;}
  .hero {text-align:center; padding: 2.5rem 0 1rem;}
  .hero h1 {font-size: 3rem; margin-bottom: .2rem;}
  .hero p {color:#9aa0b5; font-size:1.05rem;}
  .chip {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem;
         background:#232846; color:#b9bfff; margin:0 6px 6px 0;}
  .doc {display:flex; justify-content:space-between; font-size:.88rem; padding:2px 0;}
  [data-testid="stSidebar"] {border-right: 1px solid #232634;}
  div[data-testid="stChatMessage"] {background:#171A23; border-radius:14px; padding:.8rem 1rem;}
</style>""", unsafe_allow_html=True)


def set_cookie(token: str | None) -> None:
    """Store (or clear) the login token in a browser cookie. Streamlit can read cookies but not set
    them, so a tiny script in a zero-height frame does it. Why a cookie: session_state is lost on a
    page refresh. The cookie lives as long as the token (24 h) and is only sent to this site."""
    if token:
        js = (f'document.cookie = "{COOKIE}=" + {json.dumps(token)} + "; max-age=86400; path=/; SameSite=Lax"'
              ' + (location.protocol === "https:" ? "; Secure" : "");')
    else:
        js = f'document.cookie = "{COOKIE}=; max-age=0; path=/";'
    components.html(f"<script>{js}</script>", height=0)


def restore_login() -> None:
    """After a refresh, log in again from the cookie if the backend still accepts the token."""
    if st.session_state.get("token") or st.session_state.get("logged_out"):
        return
    token = st.context.cookies.get(COOKIE)
    if not token:
        return
    try:
        r = httpx.get(f"{API}/me", headers={"Authorization": f"Bearer {token}"}, timeout=10)
    except httpx.HTTPError:
        return
    if r.status_code == 200:
        st.session_state.update(token=token, username=r.json()["username"], messages=[],
                                session_id=uuid.uuid4().hex[:8])


def logout() -> None:
    """`logged_out` stops restore_login from using the old cookie, which this session still sees."""
    st.session_state.clear()
    st.session_state.update(logged_out=True, clear_cookie=True)
    st.rerun()


def call(method: str, path: str, **kw):
    """One place for HTTP: adds the token, and logs out cleanly when the token is rejected."""
    headers = {"Authorization": f"Bearer {st.session_state.token}"} if st.session_state.get("token") else {}
    r = httpx.request(method, f"{API}{path}", headers=headers, timeout=kw.pop("timeout", 30), **kw)
    if r.status_code == 401 and st.session_state.get("token"):
        logout()
    return r


def login_page():
    if st.session_state.pop("clear_cookie", False):
        set_cookie(None)
    st.markdown('<div class="hero"><h1>🧠 Engram</h1><p>Ask your documents. It cites its sources, '
                'searches the web when they fall short, and remembers you.</p></div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        if os.environ.get("ENGRAM_DEMO_NOTICE"):
            st.info(os.environ["ENGRAM_DEMO_NOTICE"])
        tab_in, tab_up = st.tabs(["Log in", "Create account"])
        for tab, path, label in ((tab_in, "/auth/login", "Log in"), (tab_up, "/auth/signup", "Create account")):
            with tab, st.form(path):
                name = st.text_input("Username", key=f"u{path}")
                pw = st.text_input("Password", type="password", key=f"p{path}",
                                   help="At least 8 characters" if "signup" in path else None)
                if st.form_submit_button(label, use_container_width=True, type="primary"):
                    try:
                        r = httpx.post(f"{API}{path}", json={"username": name, "password": pw}, timeout=30)
                    except httpx.HTTPError:
                        st.error("Backend not reachable. Start it with: uvicorn app.api.main:app")
                        return
                    if r.status_code in (200, 201):
                        st.session_state.pop("logged_out", None)
                        st.session_state.update(token=r.json()["access_token"], username=r.json()["username"],
                                                messages=[], session_id=uuid.uuid4().hex[:8], save_cookie=True)
                        st.rerun()
                    else:
                        st.error(r.json().get("detail", "Something went wrong"))


def show_questions_left() -> None:
    """Draw the daily-questions counter into its sidebar placeholder."""
    left = call("GET", "/me", timeout=10).json().get("questions_left")
    if left is not None:
        st.session_state.left_box.caption(f"Questions left today: {left}")


def sidebar() -> str:
    with st.sidebar:
        st.markdown(f"### 🧠 Engram\nSigned in as **{st.session_state.username}**")
        # A placeholder, so chat() can refresh the number right after an answer.
        st.session_state.left_box = st.empty()
        show_questions_left()
        if st.button("Log out", use_container_width=True):
            logout()

        st.divider()
        st.subheader("Workspace")
        existing = call("GET", "/workspaces").json()
        choice = st.selectbox("Choose", existing + ["+ New workspace"] if existing else ["+ New workspace"],
                              label_visibility="collapsed")
        workspace = (st.text_input("Name", "default") if choice == "+ New workspace" else choice).strip() or "default"

        st.subheader("Add a document")
        upload = st.file_uploader("PDF / Markdown / text", type=["pdf", "md", "markdown", "txt"],
                                  label_visibility="collapsed")
        url = st.text_input("...or a web URL", placeholder="https://")
        if st.button("Ingest", use_container_width=True) and (upload or url):
            if upload:
                r = call("POST", f"/workspaces/{workspace}/documents", files={"file": (upload.name, upload.getvalue())}, timeout=60)
            else:
                r = call("POST", f"/workspaces/{workspace}/documents", data={"url": url}, timeout=60)
            if r.status_code != 202:
                st.error(r.json().get("detail", "Upload failed"))
            else:
                doc_id = r.json()["id"]
                with st.spinner("Reading and indexing..."):
                    while (doc := call("GET", f"/documents/{doc_id}").json())["status"] == "processing":
                        time.sleep(0.5)
                # plain if/else statements: Streamlit's auto-display chokes on a bare multi-line "x if c else y"
                if doc["status"] == "ready":
                    st.toast(f"Ready: {doc['name']} ({doc['num_chunks']} chunks)", icon="✅")
                    st.rerun()
                else:
                    st.error(f"Failed: {doc['error']}")

        st.subheader("Documents")
        docs = call("GET", f"/workspaces/{workspace}/documents").json()
        if not docs:
            st.caption("No documents in this workspace yet.")
        for d in docs:
            icon = {"ready": "✅", "processing": "⏳", "failed": "❌"}[d["status"]]
            a, b = st.columns([6, 1])
            a.caption(f"{icon} {d['name']}" + (f" ({d['error']})" if d["error"] else ""))
            if b.button("🗑", key=f"doc-{d['id']}", help="Delete this document"):
                call("DELETE", f"/documents/{d['id']}")
                st.rerun()

        st.divider()
        st.subheader("What I remember about you")
        try:  # short timeout: the memory server takes about a minute to start, don't freeze the page
            mems = call("GET", "/memories", timeout=5)
        except httpx.HTTPError:
            mems = None
        items = mems.json() if mems is not None and mems.status_code == 200 else []
        if mems is None or mems.status_code == 503:
            st.caption("Memory is starting up, give it a minute and refresh.")
        elif not items and mems.status_code == 200:
            st.caption('Nothing yet. Try: "I\'m a data science student".')
        for m in items:
            a, b = st.columns([6, 1])
            a.caption(m["text"])
            if b.button("🗑", key=f"mem-{m['id']}", help="Forget this"):
                call("DELETE", f"/memories/{m['id']}")
                st.rerun()

        st.divider()
        if st.button("New chat", use_container_width=True):
            st.session_state.messages, st.session_state.session_id = [], uuid.uuid4().hex[:8]
            st.rerun()
    return workspace


def show_details(m: dict) -> None:
    icon, label = SOURCE_LABEL.get(m.get("source"), ("", ""))
    chips = ([f'<span class="chip">{icon} {label}</span>'] if label else [])
    chips += [f'<span class="chip">🧠 {t}</span>' for t in (m.get("memories_used") or [])]
    if chips:
        st.markdown("".join(chips), unsafe_allow_html=True)
    cites = m.get("citations") or []
    if cites:
        with st.expander(f"Sources ({len(cites)})"):
            for c in cites:
                st.markdown(f"**{c['tag']}**  ·  similarity {c['score']:.2f}")
                st.caption(c["text"])
    if m.get("trace"):
        with st.expander("What the agent did"):
            for step in m["trace"]:
                st.caption("• " + step)


def stream_text(text: str):
    """Show the finished answer word by word. The backend replies in one piece, so this is only
    for readability, not real token streaming (listed as a known limitation)."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.015)


def chat(workspace: str) -> None:
    st.title(f"{workspace}")
    st.caption("Ask about your documents, or tell me about yourself.")
    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🧠"):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                show_details(m)
    if question := st.chat_input("Ask a question..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🧠"):
            try:
                with st.spinner("Searching your documents..."):
                    r = call("POST", "/ask", timeout=180, json={
                        "question": question, "workspace": workspace, "session_id": st.session_state.session_id})
                data = r.json() if r.status_code == 200 else {
                    "answer": f"Sorry, something went wrong: {r.json().get('detail', r.status_code)}", "citations": []}
            except httpx.HTTPError as e:
                data = {"answer": f"Error talking to the backend: {e}", "citations": []}
            st.write_stream(stream_text(data["answer"]))
            show_details(data)
        st.session_state.messages.append({"role": "assistant", "content": data["answer"], **{
            k: data.get(k) for k in ("citations", "source", "memories_used", "trace")}})
        show_questions_left()


restore_login()
if not st.session_state.get("token"):
    login_page()
else:
    if st.session_state.pop("save_cookie", False):
        set_cookie(st.session_state.token)
    chat(sidebar())
