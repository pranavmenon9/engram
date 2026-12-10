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
  /* Look: near-black canvas, thin 1px lines, neon cyan + violet used sparingly for glow.
     System fonts only (no third-party font request); monospace for small technical labels. */
  :root {--bg:#06070B; --panel:#0B0D14; --line:#1B2030; --cyan:#00E5FF; --violet:#9D5CFF;
         --pink:#FF3DCB; --muted:#7C849C; --mono: ui-monospace, "Cascadia Code", "JetBrains Mono", Consolas, monospace;}
  html, body, [class*="css"] {font-family: -apple-system, "Segoe UI", Inter, Roboto, sans-serif;}
  .stApp {background: radial-gradient(900px 500px at 85% -10%, rgba(157,92,255,.13), transparent 60%),
                      radial-gradient(700px 400px at -5% 110%, rgba(0,229,255,.09), transparent 60%), var(--bg);}
  #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {visibility: hidden; height: 0;}
  .block-container {padding-top: 1.5rem; max-width: 880px;}
  h1, h2, h3 {letter-spacing: -0.5px; font-weight: 700;}

  /* login */
  .hero {text-align:center; padding: 3.2rem 0 1.2rem;}
  .hero h1 {font-size: 3.4rem; margin-bottom: .4rem; font-weight: 800; letter-spacing: -1.5px;
            background: linear-gradient(90deg, var(--cyan), var(--violet) 60%, var(--pink));
            -webkit-background-clip: text; background-clip: text; color: transparent;
            filter: drop-shadow(0 0 18px rgba(0,229,255,.35));}
  .hero p {color: var(--muted); font-size:1.02rem; max-width: 33rem; margin: 0 auto;}
  .feats {display:flex; gap:.5rem; justify-content:center; flex-wrap:wrap; margin: 1.3rem 0 .4rem;}
  [data-testid="stForm"] {background: var(--panel); border:1px solid var(--line); border-radius:14px; padding:1.4rem;
                          box-shadow: 0 0 0 1px rgba(0,229,255,.05), 0 20px 60px -20px rgba(0,229,255,.18);}
  [data-baseweb="tab-highlight"] {background: var(--cyan) !important; box-shadow: 0 0 10px var(--cyan);}

  /* controls */
  .stButton > button, [data-testid="stFormSubmitButton"] > button {
      background: transparent; border-radius: 10px; border: 1px solid var(--line); color:#D7DBE8;
      transition: all .18s ease;}
  .stButton > button:hover {border-color: var(--cyan); color: var(--cyan);
      box-shadow: 0 0 14px rgba(0,229,255,.25), inset 0 0 10px rgba(0,229,255,.06);}
  [data-testid="stFormSubmitButton"] > button[kind^="primary"] {
      background: linear-gradient(90deg, var(--cyan), #5B8CFF); color:#03121A; border:none; font-weight:700;
      box-shadow: 0 0 22px rgba(0,229,255,.35);}
  [data-testid="stFormSubmitButton"] > button[kind^="primary"] p {color:#03121A !important; font-weight:700;}
  [data-testid="stFormSubmitButton"] > button[kind^="primary"]:hover {box-shadow: 0 0 32px rgba(0,229,255,.55);}
  input, textarea, [data-baseweb="select"] > div {border-radius: 10px !important; background: #090B11 !important;
                                                  border-color: var(--line) !important;}
  input:focus, textarea:focus {box-shadow: 0 0 0 1px var(--cyan), 0 0 14px rgba(0,229,255,.25) !important;}
  [data-testid="stFileUploaderDropzone"] {border-radius: 12px; border: 1px dashed #2A3350; background: #080A10;}
  [data-testid="stFileUploaderDropzone"]:hover {border-color: var(--cyan);}

  /* sidebar */
  [data-testid="stSidebar"] {background: #080A10; border-right: 1px solid var(--line);}
  .brand {font-size: 1.35rem; font-weight: 800; letter-spacing: -0.5px; color:#fff;
          text-shadow: 0 0 16px rgba(0,229,255,.55);}
  .who {color: var(--muted); font-size:.82rem; margin: 0 0 .7rem; font-family: var(--mono);}
  .quota {display:inline-block; padding:3px 12px; border-radius:999px; font-size:.74rem; font-family: var(--mono);
          color: var(--cyan); border:1px solid rgba(0,229,255,.35); background: rgba(0,229,255,.06);
          box-shadow: 0 0 12px rgba(0,229,255,.15); margin-bottom:.6rem;}
  [data-testid="stSidebar"] h3 {font-size:.72rem; text-transform: uppercase; letter-spacing: .14em; color: var(--muted);
                                font-weight: 600; font-family: var(--mono); margin-top:.4rem;}
  [data-testid="stSidebar"] hr {border-color: var(--line);}

  /* chat */
  .chip {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.74rem; font-family: var(--mono);
         color:#C9B8FF; background: rgba(157,92,255,.08); border:1px solid rgba(157,92,255,.35); margin:0 6px 6px 0;}
  div[data-testid="stChatMessage"] {background: var(--panel); border:1px solid var(--line); border-radius: 14px;
                                    padding:.9rem 1.1rem; margin-bottom:.7rem; border-left: 2px solid var(--violet);}
  div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
      background: #090C13; border-left: 2px solid var(--cyan);}
  [data-testid="stChatInput"] {border-radius: 14px; border: 1px solid var(--line);}
  [data-testid="stChatInput"]:focus-within {border-color: var(--cyan); box-shadow: 0 0 20px rgba(0,229,255,.2);}
  [data-testid="stExpander"] {border:1px solid var(--line); border-radius:10px; background: #080A10;}
  .empty {text-align:center; padding: 3.5rem 0 1.2rem;}
  .empty h2 {font-size: 1.8rem; margin-bottom:.3rem; color:#fff;}
  .empty p {color: var(--muted); font-family: var(--mono); font-size:.85rem;}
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
                'searches the web when they fall short, and remembers you.</p>'
                '<div class="feats"><span class="chip">📄 Cited answers</span><span class="chip">🌐 Web fallback</span>'
                '<span class="chip">🧠 Remembers you</span><span class="chip">🔒 Private workspaces</span></div></div>', unsafe_allow_html=True)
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
        st.session_state.left_box.markdown(f'<span class="quota">⚡ {left} questions left today</span>',
                                           unsafe_allow_html=True)


def sidebar() -> str:
    with st.sidebar:
        st.markdown(f'<div class="brand">🧠 Engram</div><div class="who">Signed in as '
                    f'<b>{st.session_state.username}</b></div>', unsafe_allow_html=True)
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
    welcome = st.empty()  # the welcome block; cleared as soon as a question is sent
    if not st.session_state.messages:
        with welcome.container():
            st.markdown('<div class="empty"><h2>What would you like to know?</h2>'
                        '<p>Upload a document in the sidebar, then try one of these.</p></div>', unsafe_allow_html=True)
            starters = ["Summarize my documents", "What are the key points?", "Explain the main idea simply"]
            for col, text in zip(st.columns(len(starters)), starters):
                if col.button(text, use_container_width=True, key=f"starter-{text}"):
                    st.session_state.pending = text
                    st.rerun()
    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🧠"):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                show_details(m)
    # `pending` is a starter button that was clicked: ask it exactly as if it had been typed.
    if question := st.chat_input("Ask a question...") or st.session_state.pop("pending", None):
        welcome.empty()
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
