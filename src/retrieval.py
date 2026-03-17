"""
retrieval.py — Semantic Retrieval System.

Responsibilities:
  1. Encode a user query into an embedding.
  2. Perform similarity search against the FAISS index.
  3. Filter results below a confidence threshold.
  4. De-duplicate overlapping chunks from the same source.
  5. Format retrieved context for the LLM prompt.
"""

import logging
from typing import List, Dict, Any, Optional

from src.embeddings import EmbeddingGenerator
from src.vector_store import FAISSVectorStore
from src.config import TOP_K, SCORE_THRESHOLD

logger = logging.getLogger(__name__)


class RetrievalSystem:
    """
    Combines embedding lookup with FAISS search and post-processing.

    Parameters
    ----------
    embedding_gen    : Pre-initialised EmbeddingGenerator.
    vector_store     : Pre-initialised FAISSVectorStore.
    top_k            : Number of candidate chunks to fetch.
    score_threshold  : Minimum cosine similarity (0–1) to keep a chunk.
    """

    def __init__(
        self,
        embedding_gen:   EmbeddingGenerator,
        vector_store:    FAISSVectorStore,
        top_k:           int   = TOP_K,
        score_threshold: float = SCORE_THRESHOLD,
    ) -> None:
        self.embedding_gen   = embedding_gen
        self.vector_store    = vector_store
        self.top_k           = top_k
        self.score_threshold = score_threshold

    # ── Main Retrieval ────────────────────────────────────────────────────────

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """
        Full retrieval pipeline for a single query string.

        Returns:
            Ranked list of chunk dicts (text, source, page, score).
        """
        if self.vector_store.total_chunks == 0:
            logger.warning("Retrieval attempted on an empty knowledge base.")
            return []

        query_emb = self.embedding_gen.generate_query(query)
        raw       = self.vector_store.search(query_emb, top_k=self.top_k)

        # 1. Score threshold filtering
        filtered = [r for r in raw if r["score"] >= self.score_threshold]

        # 2. Fallback: keep top-2 even if below threshold (avoids empty context)
        if not filtered:
            logger.info(
                "No chunks above threshold %.2f; using top-2 as fallback.",
                self.score_threshold,
            )
            filtered = raw[:2]

        # 3. De-duplicate near-identical chunks
        filtered = self._deduplicate(filtered)

        logger.info(
            "Retrieved %d chunks for query: '%.60s…'",
            len(filtered), query,
        )
        return filtered

    # ── Context Formatting ────────────────────────────────────────────────────

    @staticmethod
    def format_context(results: List[Dict[str, Any]]) -> str:
        """
        Build the context string injected into the LLM prompt.

        Each block is labelled with its source and page so the LLM can cite.
        """
        if not results:
            return "No relevant context found in the uploaded documents."

        parts = []
        for i, r in enumerate(results, start=1):
            header = f"[Context {i} | Source: {r['source']} | Page: {r['page']} | Score: {r['score']:.2f}]"
            parts.append(f"{header}\n{r['text']}")
        return "\n\n".join(parts)

    @staticmethod
    def get_sources(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return a clean source-citation list for the UI."""
        seen = set()
        sources = []
        for r in results:
            key = (r["source"], r["page"])
            if key not in seen:
                seen.add(key)
                sources.append({
                    "source": r["source"],
                    "page":   r["page"],
                    "score":  r["score"],
                })
        return sources

    # ── Internals ─────────────────────────────────────────────────────────────

    @staticmethod
    def _deduplicate(
        results: List[Dict[str, Any]],
        overlap_ratio: float = 0.85,
    ) -> List[Dict[str, Any]]:
        """
        Remove chunks whose text is >overlap_ratio similar to a higher-ranked chunk.
        Uses a simple character n-gram Jaccard approximation for speed.
        """
        kept: List[Dict[str, Any]] = []
        for candidate in results:
            if not any(
                RetrievalSystem._jaccard(candidate["text"], k["text"]) > overlap_ratio
                for k in kept
            ):
                kept.append(candidate)
        return kept

    @staticmethod
    def _jaccard(a: str, b: str, n: int = 3) -> float:
        """Approximate Jaccard similarity via character n-grams."""
        def ngrams(s: str) -> set:
            s = s.lower()
            return {s[i:i+n] for i in range(len(s) - n + 1)}

        set_a, set_b = ngrams(a), ngrams(b)
        if not set_a and not set_b:
            return 1.0
        inter = len(set_a & set_b)
        union = len(set_a | set_b)
        return inter / union if union else 0.0
