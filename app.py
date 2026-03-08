"""
RAG Document Q&A Chatbot — Streamlit UI
100% open-source: sentence-transformers + FAISS + Ollama (optional)
"""

import os
import time
import tempfile
from pathlib import Path

import streamlit as st
# from streamlit_extras.colored_header import colored_header    optional nicety
from rag_engine import RAGEngine

# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind · RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS — dark, refined, terminal-inspired
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Syne:wght@400;700;800&display=swap');

:root {
    --bg:       #0d0f14;
    --surface:  #161920;
    --border:   #2a2d38;
    --accent:   #7cffd4;
    --accent2:  #ff6b6b;
    --text:     #e2e8f0;
    --muted:    #6b7280;
    --user-bg:  #1a2035;
    --bot-bg:   #111827;
    --radius:   12px;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

/* Header */
.app-header {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 8px 0 24px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 24px;
}
.app-header .logo {
    font-family: 'Space Mono', monospace;
    font-size: 26px;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: -1px;
}
.app-header .tagline {
    font-size: 13px;
    color: var(--muted);
    font-family: 'Space Mono', monospace;
}

/* Chat bubbles */
.msg-user, .msg-bot {
    padding: 14px 18px;
    border-radius: var(--radius);
    margin: 10px 0;
    line-height: 1.7;
    font-size: 15px;
    position: relative;
    animation: fadeSlide 0.3s ease;
}
.msg-user {
    background: var(--user-bg);
    border-left: 3px solid var(--accent);
    margin-left: 40px;
}
.msg-bot {
    background: var(--bot-bg);
    border-left: 3px solid #444;
    margin-right: 40px;
}
.msg-label {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 6px;
    opacity: 0.5;
}

/* Source cards */
.source-card {
    background: #1a1d28;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    margin: 6px 0;
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    color: var(--muted);
    border-left: 3px solid var(--accent);
}
.source-card .excerpt {
    color: #9ca3af;
    margin-top: 4px;
    font-size: 11px;
    line-height: 1.5;
}

/* Stats pill */
.stat-pill {
    display: inline-block;
    background: #1e2230;
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 4px 12px;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: var(--accent);
    margin: 3px;
}

/* Upload zone */
.upload-zone {
    border: 2px dashed var(--border);
    border-radius: var(--radius);
    padding: 28px;
    text-align: center;
    background: var(--surface);
    transition: border-color 0.2s;
}
.upload-zone:hover { border-color: var(--accent); }

/* Spinner */
@keyframes fadeSlide {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* Streamlit overrides */
.stButton>button {
    background: var(--accent) !important;
    color: #000 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 20px !important;
    transition: opacity 0.2s !important;
}
.stButton>button:hover { opacity: 0.85 !important; }

.stTextInput>div>div>input {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 14px !important;
}

.stSelectbox>div>div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* Scrollbar */
::-webkit-scrollbar       { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Session State Init
# ──────────────────────────────────────────────
if "engine"        not in st.session_state: st.session_state.engine        = RAGEngine()
if "chat_history"  not in st.session_state: st.session_state.chat_history  = []
if "processed"     not in st.session_state: st.session_state.processed     = {}
if "use_ollama"    not in st.session_state: st.session_state.use_ollama    = True
if "ollama_model"  not in st.session_state: st.session_state.ollama_model  = "llama3.2"

engine: RAGEngine = st.session_state.engine


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:16px 0 8px;'>
      <span style='font-family:Space Mono,monospace;font-size:20px;color:#7cffd4;font-weight:700;'>🧠 DocMind</span><br>
      <span style='font-size:11px;color:#6b7280;font-family:Space Mono,monospace;'>RAG · FAISS · HuggingFace</span>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Upload ────────────────────────────────
    st.markdown("**📂 Upload Documents**")
    uploaded_files = st.file_uploader(
        "Drop PDFs here",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        new_files = [f for f in uploaded_files if f.name not in st.session_state.processed]
        if new_files:
            for uf in new_files:
                with st.spinner(f"Processing {uf.name}…"):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uf.read())
                        tmp_path = tmp.name
                    try:
                        meta = engine.process_pdf(tmp_path, uf.name)
                        st.session_state.processed[uf.name] = meta
                        st.success(f"✅ {uf.name} — {meta['pages']} pages, {meta['chunks']} chunks")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
                    finally:
                        os.unlink(tmp_path)

    # ── Indexed docs ──────────────────────────
    stats = engine.get_stats()
    if stats["documents"] > 0:
        st.divider()
        st.markdown("**📚 Indexed Documents**")
        for fname, meta in stats["docs_meta"].items():
            st.markdown(f"""
            <div class='source-card'>
              📄 {fname}<br>
              <span class='excerpt'>{meta['pages']} pages · {meta['chunks']} chunks · {meta['time']}s</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown(f"""
        <div style='margin-top:8px;'>
          <span class='stat-pill'>📦 {stats['total_chunks']} chunks</span>
          <span class='stat-pill'>📄 {stats['documents']} docs</span>
        </div>
        """, unsafe_allow_html=True)

    # ── LLM Config ────────────────────────────
    st.divider()
    st.markdown("**⚙️ LLM Settings**")
    st.session_state.use_ollama = st.toggle("Use Ollama (local LLM)", value=st.session_state.use_ollama)
    if st.session_state.use_ollama:
        st.session_state.ollama_model = st.selectbox(
            "Model",
            ["llama3.2", "llama3.1", "mistral", "phi3", "gemma2"],
            label_visibility="collapsed",
        )
        st.caption("💡 Run `ollama pull llama3.2` in your terminal")
    else:
        st.caption("🔍 Retrieval-only mode (no LLM needed)")

    # ── Clear ─────────────────────────────────
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear All"):
            engine.clear()
            st.session_state.chat_history  = []
            st.session_state.processed     = {}
            st.rerun()
    with col2:
        if st.button("💬 New Chat"):
            st.session_state.chat_history = []
            engine.chat_history = []
            st.rerun()


# ──────────────────────────────────────────────
# Main Area
# ──────────────────────────────────────────────
st.markdown("""
<div class='app-header'>
  <div>
    <div class='logo'>🧠 DocMind</div>
    <div class='tagline'>Retrieval-Augmented Generation · Open-source · Local</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Architecture diagram (collapsed) ──────────
with st.expander("🏗️ How it works", expanded=False):
    st.markdown("""
    ```
    PDF Upload
        │
        ▼
    PyPDFLoader  →  RecursiveTextSplitter (800 tokens, 150 overlap)
        │
        ▼
    HuggingFace Embeddings  (all-MiniLM-L6-v2, 384-dim, CPU)
        │
        ▼
    FAISS Vector Index  ←──── MMR Retrieval (top-5 diverse chunks)
        │
        ▼
    Prompt Template  +  Chat History  +  Retrieved Context
        │
        ▼
    Ollama LLM  (llama3.2 / mistral / phi3 — runs locally)
        │
        ▼
    Streamed Answer  +  Source Attribution
    ```
    """)

# ── Placeholder when no docs indexed ──────────
if stats["documents"] == 0:
    st.markdown("""
    <div class='upload-zone'>
      <div style='font-size:48px;margin-bottom:12px;'>📄</div>
      <div style='font-family:Space Mono,monospace;font-size:15px;color:#7cffd4;font-weight:700;'>Upload a PDF to begin</div>
      <div style='font-size:13px;color:#6b7280;margin-top:6px;'>Drop files in the sidebar → ask anything about them</div>
    </div>
    """, unsafe_allow_html=True)

# ── Chat history display ───────────────────────
chat_container = st.container()
with chat_container:
    for turn in st.session_state.chat_history:
        if turn["role"] == "user":
            st.markdown(f"""
            <div class='msg-user'>
              <div class='msg-label'>You</div>
              {turn["content"]}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='msg-bot'>
              <div class='msg-label'>DocMind · {turn.get("method","retrieval")} · {turn.get("latency","?")}s</div>
              {turn["content"]}
            </div>
            """, unsafe_allow_html=True)
            # Sources
            if turn.get("sources"):
                with st.expander(f"📎 {len(turn['sources'])} source chunks", expanded=False):
                    for i, src in enumerate(turn["sources"]):
                        page_num = src.metadata.get("page", 0) + 1
                        fname    = src.metadata.get("source_file", "document")
                        excerpt  = src.page_content[:180].replace("\n", " ") + "…"
                        st.markdown(f"""
                        <div class='source-card'>
                          [{i+1}] 📄 {fname} — page {page_num}
                          <div class='excerpt'>{excerpt}</div>
                        </div>
                        """, unsafe_allow_html=True)

# ── Input ──────────────────────────────────────
st.divider()
col_input, col_btn = st.columns([6, 1])
with col_input:
    query = st.text_input(
        "Ask anything about your documents…",
        placeholder="e.g. What are the main findings?  /  Summarise chapter 2",
        label_visibility="collapsed",
        key="query_input",
    )
with col_btn:
    send = st.button("Send →")

# Suggested questions
if stats["documents"] > 0 and not st.session_state.chat_history:
    st.markdown("<div style='margin-top:8px;'>", unsafe_allow_html=True)
    suggestions = [
        "Summarise the key points",
        "What are the main conclusions?",
        "List all technical terms defined",
        "What recommendations are made?",
    ]
    cols = st.columns(len(suggestions))
    for i, (col, sug) in enumerate(zip(cols, suggestions)):
        with col:
            if st.button(sug, key=f"sug_{i}"):
                query = sug
                send  = True
    st.markdown("</div>", unsafe_allow_html=True)


# ── Handle query ───────────────────────────────
if send and query and stats["documents"] > 0:
    st.session_state.chat_history.append({"role": "user", "content": query})

    with st.spinner("🔍 Searching & generating…"):
        result = engine.answer(
            query,
            llm_model=st.session_state.ollama_model,
            use_ollama=st.session_state.use_ollama,
        )

    # Format answer (basic markdown safety)
    answer_html = result["answer"].replace("\n", "<br>")

    st.session_state.chat_history.append({
        "role":    "assistant",
        "content": answer_html,
        "sources": result["sources"],
        "method":  result["method"],
        "latency": result["latency"],
    })
    st.rerun()

elif send and query and stats["documents"] == 0:
    st.warning("⚠️ Please upload at least one PDF before asking questions.")
