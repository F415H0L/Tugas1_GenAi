from __future__ import annotations

import os
import re
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
MODELS_DIR = Path(__file__).resolve().parent / "19.4"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from models import (  # noqa: E402
    ApiChatResponse as ChatResponse,
    ApiRagAnswerResponse as RagAnswerResponse,
    ChatMessage,
    ChatRequest,
    DocumentRequest,
    EmbeddingRequest,
    EmbeddingResponse,
    RetrievalRequest,
    RetrievedChunk,
    SessionMessage,
    SessionResponse,
)


@dataclass(frozen=True)
class StoredChunk:
    doc_id: str
    chunk_index: int
    text: str
    terms: frozenset[str]


def split_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1.")
    cleaned = text.strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = end - overlap
    return chunks


def _terms(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.casefold()))


class DocumentIndex:
    """Small in-memory lexical index for local API and RAG demonstrations."""

    def __init__(self) -> None:
        self._documents: dict[str, list[StoredChunk]] = {}

    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return sum(len(chunks) for chunks in self._documents.values())

    def add(self, doc_id: str, text: str) -> int:
        chunks = split_text(text)
        if not chunks:
            raise ValueError("Document contains no indexable text.")
        stored = [
            StoredChunk(doc_id, index, chunk, _terms(chunk))
            for index, chunk in enumerate(chunks)
        ]
        self._documents[doc_id] = stored
        return len(stored)

    def search(self, query: str, limit: int = 5) -> list[RetrievedChunk]:
        if limit <= 0:
            raise ValueError("limit must be greater than zero.")
        query_terms = _terms(query)
        if not query_terms:
            return []
        ranked: list[tuple[float, StoredChunk]] = []
        for chunks in self._documents.values():
            for chunk in chunks:
                score = len(query_terms & chunk.terms) / len(query_terms)
                if score > 0:
                    ranked.append((score, chunk))
        ranked.sort(key=lambda item: (-item[0], item[1].doc_id, item[1].chunk_index))
        return [
            RetrievedChunk(
                doc_id=chunk.doc_id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=score,
            )
            for score, chunk in ranked[:limit]
        ]


class SlidingWindowRateLimiter:
    def __init__(self, limit: int = 60, window_seconds: int = 60) -> None:
        if limit <= 0 or window_seconds <= 0:
            raise ValueError("limit and window_seconds must be greater than zero.")
        self.limit = limit
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        events = self._events[key]
        cutoff = current - self.window_seconds
        while events and events[0] <= cutoff:
            events.popleft()
        if len(events) >= self.limit:
            return False
        events.append(current)
        return True


def create_ai_client() -> Any | None:
    api_key = os.getenv("SUMOPOD_API_KEY")
    if not api_key:
        return None
    try:
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise RuntimeError("Install API dependencies with the Module_19 requirements.") from exc
    return AsyncOpenAI(
        api_key=api_key,
        base_url=os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1"),
    )


def configured_model() -> str:
    return os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
