"""
embeddings.py — Embedding Generation Module.

Responsibilities:
  1. Load a Sentence-Transformer model (default: all-MiniLM-L6-v2).
  2. Generate L2-normalised float32 embeddings for text chunks.
  3. Provide an LRU cache to avoid re-encoding identical strings.
  4. Batch-encode large corpora efficiently.
"""

import logging
import hashlib
from functools import lru_cache
from typing import List, Union

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL, EMBEDDING_DIM, CACHE_MAX_SIZE

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Thin wrapper around Sentence-Transformers with caching.

    Parameters
    ----------
    model_name : HuggingFace model ID or local path.
    cache_size : Maximum number of cached (text → embedding) entries.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        cache_size: int = CACHE_MAX_SIZE,
    ) -> None:
        self.model_name = model_name
        self.dim        = EMBEDDING_DIM

        logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)

        # LRU cache keyed on SHA-256 hash of the text to keep memory bounded.
        self._cache: dict = {}
        self._cache_size  = cache_size

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode one or many texts.

        Returns:
            Float32 ndarray of shape (N, dim), L2-normalised.
        """
        if isinstance(texts, str):
            texts = [texts]

        # Split into cached vs. uncached
        results     = [None] * len(texts)
        to_encode   = []
        to_encode_idx = []

        for i, text in enumerate(texts):
            key = self._hash(text)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                to_encode.append(text)
                to_encode_idx.append(i)

        # Batch-encode the uncached texts
        if to_encode:
            new_embeddings = self._model.encode(
                to_encode,
                batch_size        = batch_size,
                show_progress_bar = show_progress,
                normalize_embeddings = True,          # cosine ≡ inner-product
                convert_to_numpy  = True,
            ).astype(np.float32)

            for local_i, global_i in enumerate(to_encode_idx):
                emb = new_embeddings[local_i]
                results[global_i] = emb
                # Store in cache (evict oldest if full)
                self._put_cache(self._hash(to_encode[local_i]), emb)

        return np.vstack(results)

    def generate_query(self, query: str) -> np.ndarray:
        """Convenience method: encode a single query string → (1, dim)."""
        return self.generate(query)

    @property
    def cache_stats(self) -> dict:
        return {"cached_entries": len(self._cache), "max_size": self._cache_size}

    # ── Internals ─────────────────────────────────────────────────────────────

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _put_cache(self, key: str, value: np.ndarray) -> None:
        if len(self._cache) >= self._cache_size:
            # Evict the oldest entry (insertion-order in Python 3.7+)
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        self._cache[key] = value
