"""
vector_store.py — FAISS Vector Database.

Responsibilities:
  1. Maintain a FAISS index (IndexFlatIP for cosine search on normalised vectors).
  2. Add, search, save, and load embeddings with associated metadata.
  3. Support incremental ingestion (add new documents without full rebuild).
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional

import faiss
import numpy as np

from src.config import (
    EMBEDDING_DIM,
    FAISS_INDEX_PATH,
    METADATA_PATH,
    TOP_K,
)

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """
    FAISS-backed vector store with metadata tracking.

    We use IndexFlatIP (inner-product) because embeddings are L2-normalised,
    making inner-product equivalent to cosine similarity — no extra overhead.

    Parameters
    ----------
    dimension : Embedding dimensionality (must match the encoder).
    """

    def __init__(self, dimension: int = EMBEDDING_DIM) -> None:
        self.dimension = dimension
        self._index    = faiss.IndexFlatIP(dimension)
        self._metadata: List[Dict[str, Any]] = []

    # ── Mutation ──────────────────────────────────────────────────────────────

    def add(
        self,
        embeddings: np.ndarray,
        metadata_list: List[Dict[str, Any]],
    ) -> None:
        """
        Add embeddings and their associated metadata.

        Parameters
        ----------
        embeddings    : Float32 array of shape (N, dimension).
        metadata_list : List of N dicts (text, source, page, chunk_id, …).
        """
        if len(embeddings) != len(metadata_list):
            raise ValueError(
                f"Embedding count ({len(embeddings)}) ≠ "
                f"metadata count ({len(metadata_list)})."
            )
        embeddings = np.array(embeddings, dtype=np.float32)
        self._index.add(embeddings)
        self._metadata.extend(metadata_list)
        logger.info("Added %d vectors. Total: %d.", len(embeddings), self.total_chunks)

    def clear(self) -> None:
        """Reset index and metadata (e.g. to rebuild from scratch)."""
        self._index    = faiss.IndexFlatIP(self.dimension)
        self._metadata = []
        logger.info("Vector store cleared.")

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = TOP_K,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most similar chunks.

        Returns:
            List of metadata dicts enriched with a 'score' key (cosine similarity).
        """
        if self.total_chunks == 0:
            logger.warning("Search called on an empty index.")
            return []

        query = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
        k     = min(top_k, self.total_chunks)

        scores, indices = self._index.search(query, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._metadata):
                continue
            entry = {**self._metadata[idx], "score": round(float(score), 4)}
            results.append(entry)

        return results

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(
        self,
        index_path: str | Path    = FAISS_INDEX_PATH,
        metadata_path: str | Path = METADATA_PATH,
    ) -> None:
        """Persist index and metadata to disk."""
        index_path    = Path(index_path)
        metadata_path = Path(metadata_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(index_path))
        with open(metadata_path, "wb") as fh:
            pickle.dump(self._metadata, fh, protocol=pickle.HIGHEST_PROTOCOL)

        logger.info(
            "Saved FAISS index (%d vectors) → %s",
            self.total_chunks, index_path,
        )

    def load(
        self,
        index_path: str | Path    = FAISS_INDEX_PATH,
        metadata_path: str | Path = METADATA_PATH,
    ) -> bool:
        """
        Load a previously saved index from disk.

        Returns:
            True if successful, False if files not found.
        """
        index_path    = Path(index_path)
        metadata_path = Path(metadata_path)

        if not index_path.exists() or not metadata_path.exists():
            logger.info("No existing index found at %s.", index_path)
            return False

        self._index = faiss.read_index(str(index_path))
        with open(metadata_path, "rb") as fh:
            self._metadata = pickle.load(fh)

        logger.info(
            "Loaded FAISS index with %d vectors from %s.",
            self.total_chunks, index_path,
        )
        return True

    # ── Introspection ─────────────────────────────────────────────────────────

    @property
    def total_chunks(self) -> int:
        return len(self._metadata)

    @property
    def indexed_sources(self) -> List[str]:
        """Return unique document names currently in the store."""
        return sorted({m["source"] for m in self._metadata})

    def stats(self) -> Dict[str, Any]:
        return {
            "total_chunks":  self.total_chunks,
            "dimension":     self.dimension,
            "sources":       self.indexed_sources,
        }
