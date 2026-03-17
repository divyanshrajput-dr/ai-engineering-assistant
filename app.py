"""
app.py — AI Engineering Assistant (Ultra Futuristic Edition)
Engineered by Divyansh Rajput
"""

import os
import sys
import time
import logging
import tempfile
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    APP_TITLE, APP_SUBTITLE,
    CHUNK_SIZE, CHUNK_OVERLAP,
    TOP_K, SCORE_THRESHOLD,
    EMBEDDING_MODEL,
    LLM_PROVIDER,
    FAISS_INDEX_PATH, METADATA_PATH,
)
from src.ingestion import DocumentIngestion
from src.embeddings import EmbeddingGenerator
from src.vector_store import FAISSVectorStore
from src.retrieval import RetrievalSystem
from src.rag_pipeline import RAGPipeline, build_llm
from src.chatbot import EngineeringChatbot

logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="AI Engineering Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800;900&family=Exo+2:wght@300;400;500;600;700&family=Share+Tech+Mono&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"] {
    font-family: 'Exo 2', sans-serif;
    background-color: #00000f;
    color: #c0cfe8;
}

/* ── Sci-fi Background ── */
.stApp {
    background: #00000f;
    background-image:
        radial-gradient(ellipse 120% 60% at 10% -10%, rgba(0,255,255,0.07) 0%, transparent 55%),
        radial-gradient(ellipse 80% 50% at 90% 110%, rgba(120,0,255,0.09) 0%, transparent 55%),
        radial-gradient(ellipse 50% 30% at 50% 50%, rgba(0,180,255,0.03) 0%, transparent 70%),
        repeating-linear-gradient(0deg, transparent, transparent 80px, rgba(0,255,255,0.015) 80px, rgba(0,255,255,0.015) 81px),
        repeating-linear-gradient(90deg, transparent, transparent 80px, rgba(0,255,255,0.015) 80px, rgba(0,255,255,0.015) 81px);
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #000510 0%, #00020e 100%) !important;
    border-right: 1px solid rgba(0,255,255,0.15) !important;
    box-shadow: 4px 0 30px rgba(0,255,255,0.05) !important;
}

/* ── Sidebar Brand ── */
.sidebar-brand {
    text-align: center;
    padding: 1.5rem 0 1rem;
}
.brand-icon-wrap {
    position: relative;
    display: inline-block;
    margin-bottom: 0.8rem;
}
.brand-icon {
    font-size: 2.8rem;
    display: block;
    filter: drop-shadow(0 0 12px rgba(0,255,255,0.9)) drop-shadow(0 0 30px rgba(0,200,255,0.5));
    animation: float-icon 4s ease-in-out infinite;
}
@keyframes float-icon {
    0%, 100% { transform: translateY(0px); filter: drop-shadow(0 0 12px rgba(0,255,255,0.9)) drop-shadow(0 0 30px rgba(0,200,255,0.5)); }
    50% { transform: translateY(-6px); filter: drop-shadow(0 0 20px rgba(0,255,255,1)) drop-shadow(0 0 50px rgba(0,200,255,0.8)); }
}
.brand-name {
    font-family: 'Orbitron', monospace;
    font-size: 0.85rem;
    font-weight: 900;
    letter-spacing: 0.25em;
    background: linear-gradient(90deg, #00ffff, #0080ff, #8000ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-transform: uppercase;
}
.brand-tagline {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    color: rgba(0,255,255,0.35);
    letter-spacing: 0.12em;
    margin-top: 0.3rem;
}

/* ── Sidebar Section Labels ── */
.sidebar-section {
    font-family: 'Orbitron', monospace;
    font-size: 0.55rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    color: rgba(0,255,255,0.5);
    text-transform: uppercase;
    padding: 0.8rem 0 0.4rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.sidebar-section::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(0,255,255,0.3), transparent);
}

/* ── Inputs ── */
.stTextInput > div > div > input,
.stSelectbox > div > div {
    background: rgba(0,20,40,0.8) !important;
    border: 1px solid rgba(0,255,255,0.2) !important;
    border-radius: 6px !important;
    color: #00ffff !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.05em !important;
}
.stTextInput > div > div > input:focus {
    border-color: rgba(0,255,255,0.6) !important;
    box-shadow: 0 0 15px rgba(0,255,255,0.15), inset 0 0 10px rgba(0,255,255,0.03) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, rgba(0,255,255,0.05), rgba(0,100,255,0.1)) !important;
    border: 1px solid rgba(0,255,255,0.25) !important;
    color: rgba(0,255,255,0.8) !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 0.6rem !important;
    letter-spacing: 0.12em !important;
    border-radius: 4px !important;
    transition: all 0.25s !important;
    text-transform: uppercase !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0,255,255,0.15), rgba(0,100,255,0.25)) !important;
    border-color: rgba(0,255,255,0.7) !important;
    box-shadow: 0 0 25px rgba(0,255,255,0.25), inset 0 0 15px rgba(0,255,255,0.05) !important;
    transform: translateY(-1px) !important;
    color: #00ffff !important;
}

/* ── Sliders ── */
.stSlider > div > div > div > div {
    background: linear-gradient(90deg, #00ffff, #0080ff) !important;
}

/* ── CREDIT BADGE (top right) ── */
.credit-badge {
    position: fixed;
    top: 16px;
    right: 20px;
    z-index: 9999;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(0, 5, 20, 0.85);
    border: 1px solid rgba(0,255,255,0.25);
    border-radius: 30px;
    padding: 6px 16px 6px 10px;
    backdrop-filter: blur(10px);
    box-shadow: 0 0 20px rgba(0,255,255,0.1), inset 0 1px 0 rgba(255,255,255,0.05);
    animation: badge-glow 3s ease-in-out infinite;
}
@keyframes badge-glow {
    0%, 100% { box-shadow: 0 0 15px rgba(0,255,255,0.1), inset 0 1px 0 rgba(255,255,255,0.05); }
    50% { box-shadow: 0 0 30px rgba(0,255,255,0.25), inset 0 1px 0 rgba(255,255,255,0.05); }
}
.credit-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #00ffff;
    box-shadow: 0 0 8px #00ffff;
    animation: blink-dot 2s ease-in-out infinite;
}
@keyframes blink-dot {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
}
.credit-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    color: rgba(0,255,255,0.5);
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.credit-name {
    font-family: 'Orbitron', monospace;
    font-size: 0.7rem;
    font-weight: 700;
    background: linear-gradient(90deg, #00ffff, #0080ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: 0.08em;
}

/* ── Page Title ── */
.main-title {
    font-family: 'Orbitron', monospace;
    font-size: 2.4rem;
    font-weight: 900;
    letter-spacing: 0.06em;
    line-height: 1.15;
    background: linear-gradient(135deg, #ffffff 0%, #00ffff 40%, #0080ff 70%, #8040ff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.4rem;
    text-shadow: none;
    position: relative;
}
.main-title::after {
    content: 'AI ENGINEERING ASSISTANT';
    position: absolute;
    left: 0; top: 0;
    background: linear-gradient(135deg, #ffffff 0%, #00ffff 40%, #0080ff 70%, #8040ff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: blur(20px);
    opacity: 0.3;
    z-index: -1;
}
.main-subtitle {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: rgba(0,255,255,0.4);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 1.5rem;
}

/* ── Scanline divider ── */
.scan-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent 0%, rgba(0,255,255,0.5) 30%, rgba(0,100,255,0.5) 70%, transparent 100%);
    margin: 1rem 0;
    position: relative;
    overflow: hidden;
}
.scan-divider::after {
    content: '';
    position: absolute;
    top: 0; left: -100%;
    width: 40%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.6), transparent);
    animation: scan 3s linear infinite;
}
@keyframes scan {
    0% { left: -40%; }
    100% { left: 140%; }
}

/* ── Status Indicators ── */
.status-online {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(0,255,100,0.07);
    border: 1px solid rgba(0,255,100,0.25);
    border-radius: 4px;
    padding: 4px 10px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: #00ff88;
    letter-spacing: 0.1em;
    margin-top: 0.5rem;
}
.status-offline {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(255,100,0,0.07);
    border: 1px solid rgba(255,150,0,0.25);
    border-radius: 4px;
    padding: 4px 10px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: #ff9900;
    letter-spacing: 0.1em;
    margin-top: 0.5rem;
}

/* ── Metric Cards ── */
.metric-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    margin: 8px 0;
}
.metric-card {
    background: rgba(0,20,40,0.6);
    border: 1px solid rgba(0,255,255,0.1);
    border-radius: 6px;
    padding: 8px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,255,255,0.4), transparent);
}
.metric-val {
    font-family: 'Orbitron', monospace;
    font-size: 1.5rem;
    font-weight: 900;
    color: #00ffff;
    text-shadow: 0 0 15px rgba(0,255,255,0.7);
}
.metric-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    color: rgba(0,255,255,0.35);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 2px;
}

/* ── Upload Panel ── */
.panel-header {
    font-family: 'Orbitron', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    color: #00ffff;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.panel-header::before {
    content: '▶';
    font-size: 0.5rem;
    color: rgba(0,255,255,0.6);
}

/* ── Chat Container ── */
.chat-header {
    font-family: 'Orbitron', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    color: #00ffff;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    border-bottom: 1px solid rgba(0,255,255,0.1);
    padding-bottom: 0.7rem;
}
.chat-header::before {
    content: '▶';
    font-size: 0.5rem;
    color: rgba(0,255,255,0.6);
}

/* ── Chat Bubbles ── */
.user-wrap {
    display: flex;
    justify-content: flex-end;
    align-items: flex-end;
    gap: 8px;
    margin: 1rem 0;
    animation: fade-right 0.3s ease-out;
}
@keyframes fade-right {
    from { opacity: 0; transform: translateX(15px); }
    to { opacity: 1; transform: translateX(0); }
}
.user-bubble {
    background: linear-gradient(135deg, rgba(0,100,255,0.3), rgba(0,200,255,0.15));
    border: 1px solid rgba(0,200,255,0.4);
    border-radius: 12px 12px 2px 12px;
    padding: 12px 16px;
    max-width: 72%;
    color: #e0f4ff;
    font-size: 0.88rem;
    line-height: 1.6;
    box-shadow: 0 0 20px rgba(0,150,255,0.2), inset 0 1px 0 rgba(255,255,255,0.08);
    font-family: 'Exo 2', sans-serif;
}
.user-avatar {
    width: 30px; height: 30px;
    border-radius: 50%;
    background: linear-gradient(135deg, #0040ff, #00ccff);
    display: flex; align-items: center; justify-content: center;
    font-size: 0.8rem;
    box-shadow: 0 0 12px rgba(0,150,255,0.5);
    flex-shrink: 0;
}

.ai-wrap {
    display: flex;
    justify-content: flex-start;
    align-items: flex-end;
    gap: 8px;
    margin: 1rem 0;
    animation: fade-left 0.3s ease-out;
}
@keyframes fade-left {
    from { opacity: 0; transform: translateX(-15px); }
    to { opacity: 1; transform: translateX(0); }
}
.ai-bubble {
    background: rgba(0, 10, 25, 0.9);
    border: 1px solid rgba(0,255,255,0.18);
    border-radius: 12px 12px 12px 2px;
    padding: 14px 18px;
    max-width: 78%;
    color: #b8d4f0;
    font-size: 0.88rem;
    line-height: 1.75;
    box-shadow: 0 0 25px rgba(0,100,255,0.1), inset 0 1px 0 rgba(0,255,255,0.05);
    font-family: 'Exo 2', sans-serif;
    position: relative;
    overflow: hidden;
}
.ai-bubble::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,255,255,0.3), transparent);
}
.ai-avatar {
    width: 30px; height: 30px;
    border-radius: 50%;
    background: linear-gradient(135deg, #000510, #001a30);
    border: 1px solid rgba(0,255,255,0.3);
    display: flex; align-items: center; justify-content: center;
    font-size: 0.8rem;
    box-shadow: 0 0 12px rgba(0,255,255,0.3);
    flex-shrink: 0;
}

/* ── Latency ── */
.latency-row {
    display: flex;
    justify-content: flex-start;
    margin: -0.5rem 0 0.3rem 38px;
}
.latency-fast {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    color: #00ff88;
    background: rgba(0,255,136,0.07);
    border: 1px solid rgba(0,255,136,0.2);
    border-radius: 3px;
    padding: 1px 7px;
    letter-spacing: 0.08em;
}
.latency-slow {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    color: #ffaa00;
    background: rgba(255,170,0,0.07);
    border: 1px solid rgba(255,170,0,0.2);
    border-radius: 3px;
    padding: 1px 7px;
    letter-spacing: 0.08em;
}

/* ── Source Cards ── */
.src-card {
    display: flex;
    align-items: center;
    gap: 8px;
    background: rgba(0,10,25,0.8);
    border-left: 2px solid rgba(0,255,255,0.4);
    border-radius: 0 6px 6px 0;
    padding: 5px 10px;
    margin: 3px 0;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.68rem;
    color: rgba(0,200,255,0.8);
}
.src-score {
    margin-left: auto;
    background: rgba(0,255,255,0.08);
    border: 1px solid rgba(0,255,255,0.2);
    border-radius: 3px;
    padding: 1px 6px;
    color: #00ffff;
    font-size: 0.62rem;
}

/* ── Doc Tags ── */
.doc-tag {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: rgba(0,50,80,0.5);
    border: 1px solid rgba(0,200,255,0.2);
    border-radius: 4px;
    padding: 3px 8px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.62rem;
    color: rgba(0,200,255,0.7);
    margin: 2px;
}

/* ── Empty State ── */
.empty-wrap {
    text-align: center;
    padding: 4rem 2rem;
}
.empty-icon {
    font-size: 3.5rem;
    margin-bottom: 1rem;
    filter: drop-shadow(0 0 20px rgba(0,255,255,0.4));
    animation: float-icon 4s ease-in-out infinite;
}
.empty-text {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: rgba(0,255,255,0.25);
    letter-spacing: 0.1em;
    line-height: 2;
}

/* ── Streamlit overrides ── */
.stExpander {
    background: rgba(0,10,25,0.7) !important;
    border: 1px solid rgba(0,255,255,0.12) !important;
    border-radius: 6px !important;
}
.stProgress > div > div {
    background: linear-gradient(90deg, #00ffff, #0080ff, #8000ff) !important;
}
div[data-testid="stChatInput"] textarea {
    background: rgba(0,10,25,0.9) !important;
    border: 1px solid rgba(0,255,255,0.2) !important;
    border-radius: 8px !important;
    color: #c0e8ff !important;
    font-family: 'Exo 2', sans-serif !important;
    font-size: 0.9rem !important;
}
div[data-testid="stChatInput"] textarea:focus {
    border-color: rgba(0,255,255,0.5) !important;
    box-shadow: 0 0 20px rgba(0,255,255,0.1) !important;
}
div[data-testid="stFileUploader"] {
    background: rgba(0,10,25,0.6) !important;
    border: 1px dashed rgba(0,255,255,0.2) !important;
    border-radius: 8px !important;
}
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Credit Badge (fixed top-right) ────────────────────────────────────────────
st.markdown("""
<div class="credit-badge">
    <div class="credit-dot"></div>
    <span class="credit-label">Engineered by</span>
    <span class="credit-name">DIVYANSH RAJPUT</span>
</div>
""", unsafe_allow_html=True)


# ─── Session State ────────────────────────────────────────────────────────────

def init_session_state():
    if "embedding_gen" not in st.session_state:
        with st.spinner("Initialising neural encoder…"):
            st.session_state.embedding_gen = EmbeddingGenerator(EMBEDDING_MODEL)
    if "vector_store" not in st.session_state:
        vs = FAISSVectorStore()
        vs.load(FAISS_INDEX_PATH, METADATA_PATH)
        st.session_state.vector_store = vs
    if "retrieval" not in st.session_state:
        st.session_state.retrieval = RetrievalSystem(
            embedding_gen=st.session_state.embedding_gen,
            vector_store=st.session_state.vector_store,
            top_k=TOP_K,
            score_threshold=SCORE_THRESHOLD,
        )
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = RAGPipeline(
            retrieval_system=st.session_state.retrieval, llm=None)
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = EngineeringChatbot(st.session_state.rag_pipeline)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "ingested_docs" not in st.session_state:
        st.session_state.ingested_docs = list(st.session_state.vector_store.indexed_sources)

    if "llm_configured" not in st.session_state:
        st.session_state.llm_configured = False
        _provider = os.getenv("LLM_PROVIDER", "groq")
        if _provider == "groq":
            _key = os.getenv("GROQ_API_KEY", "")
            _model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            if _key:
                try:
                    from langchain_groq import ChatGroq
                    _llm = ChatGroq(api_key=_key, model_name=_model, temperature=0.2, max_tokens=512)
                    st.session_state.rag_pipeline.set_llm(_llm)
                    st.session_state.llm_configured = True
                except Exception:
                    pass
        elif _provider == "openai":
            _key = os.getenv("OPENAI_API_KEY", "")
            if _key:
                try:
                    from langchain_openai import ChatOpenAI
                    _llm = ChatOpenAI(model_name="gpt-3.5-turbo", openai_api_key=_key, temperature=0.2, max_tokens=512)
                    st.session_state.rag_pipeline.set_llm(_llm)
                    st.session_state.llm_configured = True
                except Exception:
                    pass
        else:
            _token = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
            _model = os.getenv("HF_MODEL_ID", "google/flan-t5-large")
            if _token:
                try:
                    from langchain_huggingface import HuggingFaceEndpoint
                    _llm = HuggingFaceEndpoint(repo_id=_model, huggingfacehub_api_token=_token, temperature=0.2, max_new_tokens=512)
                    st.session_state.rag_pipeline.set_llm(_llm)
                    st.session_state.llm_configured = True
                except Exception:
                    pass


# ─── Sidebar ──────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="sidebar-brand">
            <div class="brand-icon-wrap">
                <span class="brand-icon">⚡</span>
            </div>
            <div class="brand-name">RAG · CORE</div>
            <div class="brand-tagline">NEURAL DOCUMENT INTELLIGENCE</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="sidebar-section">LLM Backend</div>', unsafe_allow_html=True)

        _current = os.getenv("LLM_PROVIDER", "groq")
        _index = 0 if _current == "groq" else (1 if _current == "openai" else 2)
        provider = st.selectbox("PROVIDER", options=["groq", "openai", "huggingface"], index=_index, label_visibility="collapsed")

        if provider == "groq":
            groq_key = st.text_input("GROQ API KEY", type="password", placeholder="gsk_…", value=os.getenv("GROQ_API_KEY", ""))
            groq_model = st.text_input("MODEL ID", value=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"))
            if groq_key:
                try:
                    from langchain_groq import ChatGroq
                    _llm = ChatGroq(api_key=groq_key, model_name=groq_model, temperature=0.2, max_tokens=512)
                    st.session_state.rag_pipeline.set_llm(_llm)
                    st.session_state.llm_configured = True
                except Exception as e:
                    st.error(f"ERR: {e}")
        elif provider == "openai":
            api_key = st.text_input("OPENAI API KEY", type="password", placeholder="sk-…", value=os.getenv("OPENAI_API_KEY", ""))
            if api_key:
                try:
                    from langchain_openai import ChatOpenAI
                    _llm = ChatOpenAI(model_name="gpt-3.5-turbo", openai_api_key=api_key, temperature=0.2, max_tokens=512)
                    st.session_state.rag_pipeline.set_llm(_llm)
                    st.session_state.llm_configured = True
                except Exception as e:
                    st.error(f"ERR: {e}")
        else:
            hf_token = st.text_input("HF TOKEN", type="password", placeholder="hf_…", value=os.getenv("HUGGINGFACEHUB_API_TOKEN", ""))
            hf_model = st.text_input("MODEL ID", value=os.getenv("HF_MODEL_ID", "google/flan-t5-large"))
            if hf_token:
                try:
                    from langchain_huggingface import HuggingFaceEndpoint
                    _llm = HuggingFaceEndpoint(repo_id=hf_model, huggingfacehub_api_token=hf_token, temperature=0.2, max_new_tokens=512)
                    st.session_state.rag_pipeline.set_llm(_llm)
                    st.session_state.llm_configured = True
                except Exception as e:
                    st.error(f"ERR: {e}")

        if st.session_state.llm_configured:
            st.markdown('<div class="status-online">◉ SYSTEM ONLINE</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-offline">◎ AWAITING KEY</div>', unsafe_allow_html=True)

        st.markdown('<div class="sidebar-section">Retrieval Config</div>', unsafe_allow_html=True)
        new_top_k = st.slider("TOP-K CHUNKS", 1, 10, TOP_K)
        new_threshold = st.slider("SCORE THRESHOLD", 0.0, 1.0, SCORE_THRESHOLD, 0.05)
        if new_top_k != st.session_state.retrieval.top_k or new_threshold != st.session_state.retrieval.score_threshold:
            st.session_state.retrieval.top_k = new_top_k
            st.session_state.retrieval.score_threshold = new_threshold

        st.markdown('<div class="sidebar-section">Knowledge Base</div>', unsafe_allow_html=True)
        total = st.session_state.vector_store.total_chunks
        docs = st.session_state.ingested_docs
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card"><div class="metric-val">{total}</div><div class="metric-label">Vectors</div></div>
            <div class="metric-card"><div class="metric-val">{len(docs)}</div><div class="metric-label">Docs</div></div>
        </div>
        """, unsafe_allow_html=True)

        if docs:
            with st.expander("INDEXED FILES"):
                for d in docs:
                    st.markdown(f'<div class="doc-tag">◈ {d}</div>', unsafe_allow_html=True)

        if st.button("⬡ PURGE KNOWLEDGE BASE", use_container_width=True):
            st.session_state.vector_store.clear()
            st.session_state.ingested_docs = []
            st.session_state.chatbot.clear()
            st.session_state.messages = []
            for fp in [FAISS_INDEX_PATH, METADATA_PATH]:
                if Path(fp).exists():
                    Path(fp).unlink()
            st.rerun()

        st.markdown('<div class="sidebar-section">Session</div>', unsafe_allow_html=True)
        stats = st.session_state.chatbot.session_stats
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card"><div class="metric-val">{stats["turn_count"]}</div><div class="metric-label">Turns</div></div>
            <div class="metric-card"><div class="metric-val">{stats["avg_latency_ms"]}</div><div class="metric-label">ms avg</div></div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("⬡ CLEAR CHAT LOG", use_container_width=True):
            st.session_state.chatbot.clear()
            st.session_state.messages = []
            st.rerun()


# ─── Upload ───────────────────────────────────────────────────────────────────

def render_upload_panel():
    st.markdown('<div class="panel-header">Knowledge Upload</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "DROP PDF FILES HERE",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        new_files = [f for f in uploaded_files if f.name not in st.session_state.ingested_docs]
        if not new_files:
            st.info("◉ All files already indexed in vector store")
            return

        ingestor = DocumentIngestion(CHUNK_SIZE, CHUNK_OVERLAP)
        progress = st.progress(0, text="INITIALISING…")
        all_chunks = []

        for i, uf in enumerate(new_files):
            progress.progress((i + 1) / len(new_files), text=f"PARSING → {uf.name}")
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(uf.read())
                tmp_path = tmp.name
            try:
                chunks = ingestor.ingest(tmp_path)
                for c in chunks:
                    c["source"] = uf.name
                all_chunks.extend(chunks)
                st.session_state.ingested_docs.append(uf.name)
            except Exception as e:
                st.error(f"PARSE FAILED: {uf.name} → {e}")
            finally:
                Path(tmp_path).unlink(missing_ok=True)

        if all_chunks:
            with st.spinner("ENCODING VECTORS…"):
                texts = [c["text"] for c in all_chunks]
                embeddings = st.session_state.embedding_gen.generate(texts, show_progress=False)
                st.session_state.vector_store.add(embeddings, all_chunks)
                st.session_state.vector_store.save(FAISS_INDEX_PATH, METADATA_PATH)

            progress.empty()
            st.success(f"◉ {len(new_files)} FILE(S) INDEXED · {len(all_chunks)} VECTORS STORED")
            time.sleep(1)
            st.rerun()


# ─── Chat ─────────────────────────────────────────────────────────────────────

def render_chat():
    st.markdown('<div class="chat-header">Neural Chat Interface</div>', unsafe_allow_html=True)

    if not st.session_state.messages:
        st.markdown("""
        <div class="empty-wrap">
            <div class="empty-icon">🔮</div>
            <div class="empty-text">
                SYSTEM READY<br>
                Upload a document to initialise the knowledge base.<br>
                Then query anything — the neural engine will retrieve<br>
                and synthesise answers from your documents.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="user-wrap">
                    <div class="user-bubble">{msg["content"]}</div>
                    <div class="user-avatar">👤</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="ai-wrap">
                    <div class="ai-avatar">⚡</div>
                    <div class="ai-bubble">{msg["content"]}</div>
                </div>
                """, unsafe_allow_html=True)

                if msg.get("latency_ms"):
                    cls = "latency-fast" if msg["latency_ms"] < 2000 else "latency-slow"
                    icon = "⚡" if msg["latency_ms"] < 2000 else "◔"
                    st.markdown(f'<div class="latency-row"><span class="{cls}">{icon} {msg["latency_ms"]}ms</span></div>', unsafe_allow_html=True)

                if msg.get("sources"):
                    with st.expander(f"◈ {len(msg['sources'])} SOURCE(S) RETRIEVED"):
                        for src in msg["sources"]:
                            conf = int(src["score"] * 100)
                            st.markdown(f"""
                            <div class="src-card">
                                ◈ <strong>{src["source"]}</strong> · PAGE {src["page"]}
                                <span class="src-score">{conf}%</span>
                            </div>
                            """, unsafe_allow_html=True)

    if st.session_state.vector_store.total_chunks == 0:
        return

    question = st.chat_input("Enter query for neural retrieval…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question, "sources": [], "latency_ms": 0})
        with st.spinner("RETRIEVING · SYNTHESISING…"):
            result = st.session_state.chatbot.chat(question)
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "latency_ms": result["latency_ms"],
        })
        st.rerun()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    init_session_state()
    render_sidebar()

    st.markdown('<div class="main-title">AI ENGINEERING ASSISTANT</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-subtitle">▸ RAG-POWERED · DOCUMENT-AWARE · CONTEXT-GROUNDED · HALLUCINATION-RESISTANT</div>', unsafe_allow_html=True)
    st.markdown('<div class="scan-divider"></div>', unsafe_allow_html=True)

    col_upload, col_chat = st.columns([1, 2], gap="large")
    with col_upload:
        render_upload_panel()
    with col_chat:
        render_chat()


if __name__ == "__main__":
    main()
