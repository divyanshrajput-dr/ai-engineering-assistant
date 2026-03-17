"""
api/main.py — FastAPI Backend for the AI Engineering Assistant.

Exposes REST endpoints for:
  POST /ingest     — Upload and ingest a PDF document.
  POST /chat       — Send a question and get a RAG-grounded answer.
  GET  /stats      — Knowledge-base and session statistics.
  DELETE /reset    — Clear the knowledge base.
  GET  /health     — Simple health check.

Run with:
    uvicorn api.main:app --reload --port 8000
"""

import os
import sys
import tempfile
import logging
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL,
    TOP_K, SCORE_THRESHOLD,
    FAISS_INDEX_PATH, METADATA_PATH,
    LLM_PROVIDER,
)
from src.ingestion import DocumentIngestion
from src.embeddings import EmbeddingGenerator
from src.vector_store import FAISSVectorStore
from src.retrieval import RetrievalSystem
from src.rag_pipeline import RAGPipeline, build_llm
from src.chatbot import EngineeringChatbot

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "AI Engineering Assistant API",
    description = "RAG-powered technical Q&A API for engineering students.",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)


# ─── Application State (singleton pattern) ────────────────────────────────────

class AppState:
    def __init__(self):
        logger.info("Initialising AI Engineering Assistant…")
        self.embedding_gen = EmbeddingGenerator(EMBEDDING_MODEL)
        self.vector_store  = FAISSVectorStore()
        self.vector_store.load(FAISS_INDEX_PATH, METADATA_PATH)
        self.retrieval     = RetrievalSystem(
            self.embedding_gen, self.vector_store,
            top_k=TOP_K, score_threshold=SCORE_THRESHOLD,
        )
        self.rag = RAGPipeline(self.retrieval, llm=build_llm(LLM_PROVIDER))
        self.bot = EngineeringChatbot(self.rag)
        logger.info("App state ready. %d chunks in index.", self.vector_store.total_chunks)


_state: Optional[AppState] = None


@app.on_event("startup")
async def startup():
    global _state
    _state = AppState()


def get_state() -> AppState:
    if _state is None:
        raise HTTPException(status_code=503, detail="Server is still initialising.")
    return _state


# ─── Pydantic Schemas ─────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question:    str = Field(..., min_length=1, max_length=2000)
    session_id:  Optional[str] = None

class SourceCitation(BaseModel):
    source: str
    page:   int
    score:  float

class ChatResponse(BaseModel):
    answer:        str
    sources:       List[SourceCitation]
    latency_ms:    int
    llm_available: bool
    turn_count:    int

class StatsResponse(BaseModel):
    total_chunks:     int
    indexed_sources:  List[str]
    session_turns:    int
    avg_latency_ms:   int
    llm_available:    bool


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Health"])
async def health():
    """Liveness probe."""
    return {"status": "ok"}


@app.post(
    "/ingest",
    tags=["Documents"],
    summary="Upload and ingest a PDF into the knowledge base.",
    status_code=status.HTTP_201_CREATED,
)
async def ingest_document(file: UploadFile = File(...)):
    """
    Accepts a PDF file, splits it into chunks, generates embeddings,
    and stores them in the FAISS index.
    """
    state = get_state()

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Already indexed?
    if file.filename in state.vector_store.indexed_sources:
        return {"message": f"'{file.filename}' is already indexed.", "chunks_added": 0}

    # Save to a temp file
    content = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        ingestor = DocumentIngestion(CHUNK_SIZE, CHUNK_OVERLAP)
        chunks   = ingestor.ingest(tmp_path)
        for c in chunks:
            c["source"] = file.filename  # use original name

        texts      = [c["text"] for c in chunks]
        embeddings = state.embedding_gen.generate(texts)
        state.vector_store.add(embeddings, chunks)
        state.vector_store.save(FAISS_INDEX_PATH, METADATA_PATH)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return {
        "message":     f"'{file.filename}' ingested successfully.",
        "chunks_added": len(chunks),
        "total_chunks": state.vector_store.total_chunks,
    }


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    Ask a question. The system retrieves relevant context and returns
    a grounded answer plus source citations.
    """
    state = get_state()

    if state.vector_store.total_chunks == 0:
        raise HTTPException(
            status_code=400,
            detail="Knowledge base is empty. Upload documents first via POST /ingest.",
        )

    result = state.bot.chat(request.question)

    return ChatResponse(
        answer        = result["answer"],
        sources       = [SourceCitation(**s) for s in result["sources"]],
        latency_ms    = result["latency_ms"],
        llm_available = result["llm_available"],
        turn_count    = result["turn_count"],
    )


@app.get("/stats", response_model=StatsResponse, tags=["Stats"])
async def stats():
    """Return knowledge-base and session statistics."""
    state    = get_state()
    kb_stats = state.vector_store.stats()
    sess     = state.bot.session_stats

    return StatsResponse(
        total_chunks     = kb_stats["total_chunks"],
        indexed_sources  = kb_stats["sources"],
        session_turns    = sess["turn_count"],
        avg_latency_ms   = sess["avg_latency_ms"],
        llm_available    = state.rag._llm is not None,
    )


@app.delete("/reset", tags=["Admin"], status_code=status.HTTP_200_OK)
async def reset():
    """Clear the knowledge base and conversation history."""
    state = get_state()
    state.vector_store.clear()
    state.bot.clear()
    for fp in [FAISS_INDEX_PATH, METADATA_PATH]:
        if Path(fp).exists():
            Path(fp).unlink()
    return {"message": "Knowledge base and chat history cleared."}
