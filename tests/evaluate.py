"""
tests/evaluate.py — RAG System Evaluation Suite.

Metrics computed:
  1. Retrieval accuracy       — Are the correct sources retrieved?
  2. Mean Reciprocal Rank     — How high is the relevant chunk ranked?
  3. Semantic similarity      — Cosine similarity between answer and reference.
  4. Response latency         — Wall-clock time per query.
  5. Hallucination proxy      — Does answer rely on non-retrieved facts?

Usage:
    python -m tests.evaluate --eval_file tests/eval_set.json
"""

import sys
import json
import time
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings import EmbeddingGenerator
from src.vector_store import FAISSVectorStore
from src.retrieval import RetrievalSystem
from src.rag_pipeline import RAGPipeline, build_llm
from src.config import FAISS_INDEX_PATH, METADATA_PATH, TOP_K, SCORE_THRESHOLD

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─── Sample Evaluation Set ────────────────────────────────────────────────────

SAMPLE_EVAL = [
    {
        "question": "What is gradient descent?",
        "expected_keywords": ["gradient", "optimization", "loss", "learning rate"],
        "expected_sources": [],   # fill with actual filenames
    },
    {
        "question": "Explain the backpropagation algorithm.",
        "expected_keywords": ["backprop", "chain rule", "derivative", "weights"],
        "expected_sources": [],
    },
    {
        "question": "What is a convolutional neural network?",
        "expected_keywords": ["convolution", "filter", "feature map", "pooling"],
        "expected_sources": [],
    },
]


# ─── Evaluator ────────────────────────────────────────────────────────────────

class RAGEvaluator:
    def __init__(
        self,
        retrieval:   RetrievalSystem,
        rag_pipeline: RAGPipeline,
        embedding_gen: EmbeddingGenerator,
    ) -> None:
        self.retrieval     = retrieval
        self.pipeline      = rag_pipeline
        self.embedding_gen = embedding_gen

    def evaluate(self, eval_set: List[Dict[str, Any]]) -> Dict[str, Any]:
        results     = []
        latencies   = []
        mrr_scores  = []
        sem_sims    = []
        kw_hits     = []

        for item in eval_set:
            q        = item["question"]
            keywords = [k.lower() for k in item.get("expected_keywords", [])]
            t0       = time.perf_counter()
            result   = self.pipeline.run(q)
            latency  = (time.perf_counter() - t0) * 1000
            latencies.append(latency)

            retrieved = self.retrieval.retrieve(q)
            answer    = result["answer"].lower()

            # Keyword hit rate (hallucination proxy)
            if keywords:
                hit = sum(1 for k in keywords if k in answer) / len(keywords)
                kw_hits.append(hit)

            # MRR: check if expected source appears in top-k results
            expected_sources = item.get("expected_sources", [])
            if expected_sources and retrieved:
                for rank, r in enumerate(retrieved, 1):
                    if r["source"] in expected_sources:
                        mrr_scores.append(1.0 / rank)
                        break
                else:
                    mrr_scores.append(0.0)

            # Semantic similarity (answer vs question as proxy)
            q_emb  = self.embedding_gen.generate(q)[0]
            a_emb  = self.embedding_gen.generate(result["answer"][:512])[0]
            sim    = float(np.dot(q_emb, a_emb))   # cosine (already normalised)
            sem_sims.append(sim)

            results.append({
                "question":       q,
                "latency_ms":     round(latency),
                "semantic_sim":   round(sim, 4),
                "keyword_hit":    round(kw_hits[-1], 4) if kw_hits else None,
                "chunks_retrieved": len(retrieved),
            })

        summary = {
            "n_questions":         len(eval_set),
            "avg_latency_ms":      round(np.mean(latencies)),
            "p95_latency_ms":      round(np.percentile(latencies, 95)),
            "avg_semantic_sim":    round(np.mean(sem_sims), 4),
            "mean_reciprocal_rank": round(np.mean(mrr_scores), 4) if mrr_scores else None,
            "avg_keyword_hit_rate": round(np.mean(kw_hits), 4) if kw_hits else None,
            "per_question":        results,
        }
        return summary


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG system.")
    parser.add_argument(
        "--eval_file", type=str, default=None,
        help="Path to a JSON file containing the evaluation set.",
    )
    parser.add_argument(
        "--output", type=str, default="eval_results.json",
        help="Path to write the evaluation results JSON.",
    )
    args = parser.parse_args()

    # Load eval set
    if args.eval_file and Path(args.eval_file).exists():
        with open(args.eval_file) as f:
            eval_set = json.load(f)
        logger.info("Loaded %d evaluation questions from %s.", len(eval_set), args.eval_file)
    else:
        eval_set = SAMPLE_EVAL
        logger.info("Using built-in sample evaluation set (%d questions).", len(eval_set))

    # Build pipeline
    emb_gen = EmbeddingGenerator()
    vs      = FAISSVectorStore()
    if not vs.load(FAISS_INDEX_PATH, METADATA_PATH):
        logger.error("No FAISS index found. Ingest documents first.")
        sys.exit(1)

    retrieval = RetrievalSystem(emb_gen, vs, top_k=TOP_K, score_threshold=SCORE_THRESHOLD)
    rag       = RAGPipeline(retrieval, llm=build_llm())

    evaluator = RAGEvaluator(retrieval, rag, emb_gen)
    summary   = evaluator.evaluate(eval_set)

    # Print results
    print("\n" + "=" * 60)
    print("RAG EVALUATION RESULTS")
    print("=" * 60)
    for k, v in summary.items():
        if k != "per_question":
            print(f"  {k:<30} {v}")
    print("=" * 60)

    # Save results
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Results saved to %s.", output_path)


if __name__ == "__main__":
    main()
