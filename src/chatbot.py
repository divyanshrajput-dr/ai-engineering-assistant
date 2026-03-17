"""
chatbot.py — Stateful Multi-Turn Chatbot.

Responsibilities:
  1. Maintain a sliding-window conversation history.
  2. Inject history into each RAG call for contextual multi-turn dialogue.
  3. Expose a clean `chat()` interface used by the Streamlit app.
  4. Provide session-level metrics (turn count, avg latency).
"""

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import List, Dict, Any, Deque

from src.rag_pipeline import RAGPipeline
from src.config import MAX_CHAT_HISTORY

logger = logging.getLogger(__name__)


# ─── Data Classes ─────────────────────────────────────────────────────────────

@dataclass
class ChatTurn:
    """A single user–assistant exchange."""
    role:    str          # "user" | "assistant"
    content: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    latency_ms: int = 0


# ─── Conversation Memory ──────────────────────────────────────────────────────

class ConversationMemory:
    """
    Sliding-window memory: keeps the last `max_turns` exchanges.

    Only user/assistant text is serialised into the history string;
    metadata (sources, latency) is preserved separately.
    """

    def __init__(self, max_turns: int = MAX_CHAT_HISTORY) -> None:
        self._turns: Deque[ChatTurn] = deque(maxlen=max_turns * 2)  # user + assistant

    def add(self, turn: ChatTurn) -> None:
        self._turns.append(turn)

    def clear(self) -> None:
        self._turns.clear()

    def as_string(self) -> str:
        """Format history as a plain-text block for the prompt."""
        lines = []
        for t in self._turns:
            prefix = "Student" if t.role == "user" else "Assistant"
            lines.append(f"{prefix}: {t.content}")
        return "\n".join(lines) if lines else ""

    def as_list(self) -> List[Dict[str, Any]]:
        """Return history as a list of dicts for the Streamlit UI."""
        return [
            {
                "role":       t.role,
                "content":    t.content,
                "sources":    t.sources,
                "latency_ms": t.latency_ms,
            }
            for t in self._turns
        ]

    @property
    def turn_count(self) -> int:
        """Number of user turns so far."""
        return sum(1 for t in self._turns if t.role == "user")


# ─── Chatbot ──────────────────────────────────────────────────────────────────

class EngineeringChatbot:
    """
    Stateful chatbot wrapping the RAGPipeline with conversation memory.

    Usage
    -----
    ```python
    bot    = EngineeringChatbot(rag_pipeline)
    result = bot.chat("What is gradient descent?")
    print(result["answer"])
    ```
    """

    def __init__(
        self,
        rag_pipeline: RAGPipeline,
        max_history:  int = MAX_CHAT_HISTORY,
    ) -> None:
        self.rag    = rag_pipeline
        self.memory = ConversationMemory(max_turns=max_history)
        self._total_latency_ms: int = 0

    # ── Main Interface ────────────────────────────────────────────────────────

    def chat(self, user_message: str) -> Dict[str, Any]:
        """
        Process one user turn and return the assistant response.

        Parameters
        ----------
        user_message : Raw text from the user.

        Returns
        -------
        dict with keys:
          answer, sources, latency_ms, history, llm_available,
          avg_latency_ms, turn_count.
        """
        if not user_message.strip():
            return {"answer": "Please enter a question.", "sources": []}

        # Record user turn
        self.memory.add(ChatTurn(role="user", content=user_message))

        # Run RAG pipeline
        result = self.rag.run(
            question    = user_message,
            history_str = self.memory.as_string(),
        )

        # Record assistant turn
        self.memory.add(ChatTurn(
            role       = "assistant",
            content    = result["answer"],
            sources    = result["sources"],
            latency_ms = result["latency_ms"],
        ))
        self._total_latency_ms += result["latency_ms"]

        logger.info(
            "Turn %d | latency=%dms | sources=%d",
            self.memory.turn_count,
            result["latency_ms"],
            len(result["sources"]),
        )

        return {
            **result,
            "history":        self.memory.as_list(),
            "avg_latency_ms": self._avg_latency,
            "turn_count":     self.memory.turn_count,
        }

    def clear(self) -> None:
        """Reset conversation history and metrics."""
        self.memory.clear()
        self._total_latency_ms = 0
        logger.info("Chat session cleared.")

    # ── Metrics ───────────────────────────────────────────────────────────────

    @property
    def _avg_latency(self) -> int:
        turns = self.memory.turn_count
        return int(self._total_latency_ms / turns) if turns > 0 else 0

    @property
    def session_stats(self) -> Dict[str, Any]:
        return {
            "turn_count":     self.memory.turn_count,
            "avg_latency_ms": self._avg_latency,
            "total_latency_ms": self._total_latency_ms,
        }
