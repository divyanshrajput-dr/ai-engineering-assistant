"""
config.py — Centralized configuration for the RAG Engineering Assistant.
All tunable parameters live here; no magic numbers elsewhere.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

# ─── Project Root ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent

# ─── Paths ───────────────────────────────────────────────────────────────────
DATA_DIR        = BASE_DIR / "data"
EMBEDDINGS_DIR  = BASE_DIR / "embeddings"
MODELS_DIR      = BASE_DIR / "models"
FAISS_INDEX_PATH    = EMBEDDINGS_DIR / "faiss.index"
METADATA_PATH       = EMBEDDINGS_DIR / "metadata.pkl"

# ─── Document Ingestion ───────────────────────────────────────────────────────
CHUNK_SIZE       = 500      # characters per chunk
CHUNK_OVERLAP    = 60       # overlap between consecutive chunks
MIN_CHUNK_LENGTH = 80       # discard chunks shorter than this

# ─── Embedding Model ─────────────────────────────────────────────────────────
EMBEDDING_MODEL   = "all-MiniLM-L6-v2"   # 384-dim, fast & accurate
EMBEDDING_DIM     = 384

# ─── Retrieval ───────────────────────────────────────────────────────────────
TOP_K             = 5       # number of chunks to retrieve
SCORE_THRESHOLD   = 0.25    # cosine-similarity cutoff (0–1)

# ─── LLM ─────────────────────────────────────────────────────────────────────
# Set via environment variable or .env file.
# Supported: "openai" | "huggingface"
LLM_PROVIDER      = os.getenv("LLM_PROVIDER", "huggingface")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL      = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
HF_API_TOKEN      = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
HF_MODEL_ID       = os.getenv("HF_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.2")
LLM_TEMPERATURE   = 0.2
LLM_MAX_TOKENS    = 512

# ─── Chat Memory ─────────────────────────────────────────────────────────────
MAX_CHAT_HISTORY  = 10      # turns to keep in sliding window

# ─── Cache ───────────────────────────────────────────────────────────────────
ENABLE_CACHE      = True
CACHE_MAX_SIZE    = 256     # LRU cache entries for embeddings

# ─── Streamlit UI ────────────────────────────────────────────────────────────
APP_TITLE         = "🤖 AI Engineering Assistant"
APP_SUBTITLE      = "RAG-powered Technical Q&A — grounded in your documents"
ALLOWED_EXTENSIONS = [".pdf"]

# ─── Ensure directories exist ────────────────────────────────────────────────
for _dir in [DATA_DIR, EMBEDDINGS_DIR, MODELS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)
