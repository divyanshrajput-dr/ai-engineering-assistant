"""
ingestion.py — Document Ingestion Pipeline.

Responsibilities:
  1. Load PDF files using PyPDF.
  2. Clean and normalize raw text.
  3. Split text into semantic chunks with overlap.
  4. Attach metadata (source filename, page number, chunk ID).
"""

import re
import logging
from pathlib import Path
from typing import List, Dict, Any

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_LENGTH

logger = logging.getLogger(__name__)


# ─── Text Cleaning ────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Normalize raw PDF text:
    - Collapse multiple whitespace / newlines into single space.
    - Remove non-ASCII characters (ligatures, OCR artefacts).
    - Strip leading / trailing whitespace.
    """
    text = re.sub(r'\s+', ' ', text)                  # collapse whitespace
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)         # drop non-ASCII
    text = re.sub(r'\s([?.!,])', r'\1', text)           # fix space before punct
    return text.strip()


# ─── PDF Loader ───────────────────────────────────────────────────────────────

def load_pdf(file_path: str | Path) -> List[Dict[str, Any]]:
    """
    Extract text from every page of a PDF.

    Returns:
        List of dicts with keys: text, page, source.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

    reader = PdfReader(str(path))
    pages: List[Dict[str, Any]] = []

    for i, page in enumerate(reader.pages):
        raw = page.extract_text() or ""
        cleaned = clean_text(raw)
        if len(cleaned) > MIN_CHUNK_LENGTH:
            pages.append({
                "text":   cleaned,
                "page":   i + 1,
                "source": path.name,
            })

    logger.info("Loaded %d usable pages from '%s'.", len(pages), path.name)
    return pages


# ─── Text Chunker ─────────────────────────────────────────────────────────────

class DocumentIngestion:
    """
    Full ingestion pipeline: load → clean → chunk → metadata.

    Parameters
    ----------
    chunk_size    : Target character length per chunk.
    chunk_overlap : Character overlap between consecutive chunks.
    """

    def __init__(
        self,
        chunk_size: int    = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap

        # RecursiveCharacterTextSplitter provides semantic-aware splitting:
        # It tries paragraph → sentence → word boundaries in order.
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size        = chunk_size,
            chunk_overlap     = chunk_overlap,
            separators        = ["\n\n", "\n", ". ", "? ", "! ", " ", ""],
            length_function   = len,
            is_separator_regex= False,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def ingest(self, file_path: str | Path) -> List[Dict[str, Any]]:
        """
        Full pipeline for a single PDF.

        Returns:
            List of chunk dicts with: text, page, source, chunk_id, char_count.
        """
        pages  = load_pdf(file_path)
        chunks = self._chunk_pages(pages)
        logger.info(
            "Ingested '%s' → %d chunks (size=%d, overlap=%d).",
            Path(file_path).name, len(chunks), self.chunk_size, self.chunk_overlap,
        )
        return chunks

    def ingest_multiple(self, file_paths: List[str | Path]) -> List[Dict[str, Any]]:
        """Ingest multiple PDFs and return a merged chunk list."""
        all_chunks: List[Dict[str, Any]] = []
        for fp in file_paths:
            try:
                all_chunks.extend(self.ingest(fp))
            except Exception as exc:
                logger.error("Failed to ingest '%s': %s", fp, exc)
        return all_chunks

    # ── Internal ──────────────────────────────────────────────────────────────

    def _chunk_pages(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        for page_data in pages:
            splits = self.splitter.split_text(page_data["text"])
            for j, chunk_text in enumerate(splits):
                if len(chunk_text) < MIN_CHUNK_LENGTH:
                    continue  # skip trivially short fragments
                chunks.append({
                    "text":       chunk_text,
                    "page":       page_data["page"],
                    "source":     page_data["source"],
                    "chunk_id":   f"{page_data['source']}_p{page_data['page']}_c{j}",
                    "char_count": len(chunk_text),
                })
        return chunks
