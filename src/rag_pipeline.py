"""
rag_pipeline.py — Retrieval-Augmented Generation Pipeline.
"""

import logging
import time
from typing import Dict, Any, Optional

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.language_models import BaseLLM

from src.retrieval import RetrievalSystem
from src.config import (
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    HF_API_TOKEN,
    HF_MODEL_ID,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
)

logger = logging.getLogger(__name__)


# ─── Prompt Template ─────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an expert AI Engineering Assistant helping engineering students understand technical and programming concepts.

INSTRUCTIONS:
- Answer ONLY using information from the Context provided below.
- If the context does not contain enough information to answer fully, clearly say: "The uploaded documents do not cover this topic in sufficient detail."
- Be precise, structured, and educational in your response.
- When referencing information, cite the source and page number from the context headers.
- Do NOT hallucinate facts, formulas, or code that are not in the context.

───────────────────────────────────────────────────────
CONTEXT FROM DOCUMENTS:
{context}
───────────────────────────────────────────────────────

CONVERSATION HISTORY (last few turns):
{history}

STUDENT QUESTION:
{question}

ANSWER:"""

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "history", "question"],
    template=_SYSTEM_PROMPT,
)


# ─── LLM Factory ─────────────────────────────────────────────────────────────

def build_llm(provider: str = LLM_PROVIDER) -> Optional[BaseLLM]:
    """
    Instantiate an LLM based on the configured provider.
    Supports: "openai" | "huggingface"
    """
    import os
    provider = provider.lower()

    if provider == "openai":
        key = os.getenv("OPENAI_API_KEY", OPENAI_API_KEY)
        if not key:
            logger.warning("OPENAI_API_KEY not set — LLM unavailable.")
            return None
        try:
            from langchain_openai import ChatOpenAI
            logger.info("Using OpenAI model: %s", OPENAI_MODEL)
            return ChatOpenAI(
                model_name=OPENAI_MODEL,
                openai_api_key=key,
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
            )
        except Exception as e:
            logger.error("OpenAI init failed: %s", e)
            return None

    elif provider == "huggingface":
        token = os.getenv("HUGGINGFACEHUB_API_TOKEN", HF_API_TOKEN)
        model = os.getenv("HF_MODEL_ID", HF_MODEL_ID) or "google/flan-t5-large"

        if not token:
            logger.warning("HUGGINGFACEHUB_API_TOKEN not set — LLM unavailable.")
            return None

        # Try langchain_huggingface first (modern package)
        try:
            from langchain_huggingface import HuggingFaceEndpoint
            logger.info("Using HuggingFaceEndpoint model: %s", model)
            return HuggingFaceEndpoint(
                repo_id=model,
                huggingfacehub_api_token=token,
                temperature=LLM_TEMPERATURE,
                max_new_tokens=LLM_MAX_TOKENS,
            )
        except ImportError:
            pass

        # Fallback to langchain_community
        try:
            from langchain_community.llms import HuggingFaceEndpoint
            logger.info("Using langchain_community HuggingFaceEndpoint: %s", model)
            return HuggingFaceEndpoint(
                repo_id=model,
                huggingfacehub_api_token=token,
                temperature=LLM_TEMPERATURE,
                max_new_tokens=LLM_MAX_TOKENS,
            )
        except Exception as e:
            logger.error("HuggingFace init failed: %s", e)
            return None

    else:
        logger.error("Unknown LLM_PROVIDER: '%s'.", provider)
        return None


# ─── RAG Pipeline ─────────────────────────────────────────────────────────────

class RAGPipeline:
    """End-to-end RAG pipeline."""

    def __init__(
        self,
        retrieval_system: RetrievalSystem,
        llm: Optional[BaseLLM] = None,
    ) -> None:
        self.retrieval = retrieval_system
        self._llm      = llm
        self._chain    = self._build_chain(llm)

    def set_llm(self, llm: BaseLLM) -> None:
        """Hot-swap the LLM without recreating the pipeline."""
        self._llm   = llm
        self._chain = self._build_chain(llm)
        logger.info("LLM updated: %s", type(llm).__name__)

    def run(
        self,
        question:    str,
        history_str: str = "",
    ) -> Dict[str, Any]:
        """Execute the full RAG cycle."""
        t0 = time.perf_counter()

        # 1. Retrieve relevant chunks
        results = self.retrieval.retrieve(question)
        context = self.retrieval.format_context(results)
        sources = self.retrieval.get_sources(results)

        # 2. Generate answer
        if self._chain is not None:
            try:
                answer = self._chain.invoke({
                    "context":  context,
                    "history":  history_str or "No prior conversation.",
                    "question": question,
                })
                # Handle both string and dict responses
                if isinstance(answer, dict):
                    answer = answer.get("text", str(answer))
                answer = str(answer).strip()
            except Exception as e:
                logger.error("LLM call failed: %s", e)
                answer = (
                    f"⚠️ LLM error: {str(e)[:200]}\n\n"
                    "**Retrieved context (raw):**\n\n" + context
                )
            llm_available = True
        else:
            answer = (
                "⚠️ No LLM configured. Configure an API key in the sidebar.\n\n"
                "**Retrieved context (raw):**\n\n" + context
            )
            llm_available = False

        latency_ms = int((time.perf_counter() - t0) * 1000)
        logger.info("RAG completed in %d ms (LLM=%s).", latency_ms, llm_available)

        return {
            "answer":        answer,
            "sources":       sources,
            "context":       context,
            "latency_ms":    latency_ms,
            "llm_available": llm_available,
        }

    @staticmethod
    def _build_chain(llm: Optional[BaseLLM]):
        if llm is None:
            return None
        return RAG_PROMPT | llm | StrOutputParser()
