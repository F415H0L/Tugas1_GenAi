from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def create_client() -> tuple[Any, str]:
    api_key = os.getenv("SUMOPOD_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set SUMOPOD_API_KEY in Tugas1_GenAi/.env or the environment."
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install dependencies with: pip install openai") from exc

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1"),
    )
    return client, os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")


def text_chunks(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    if size <= 0:
        raise ValueError("size must be greater than zero.")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be between zero and size - 1.")
    cleaned = text.strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + size, len(cleaned))
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = end - overlap
    return chunks


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding vectors must have the same dimensions.")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def rank_documents(
    query_embedding: list[float],
    documents: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    if limit <= 0:
        raise ValueError("limit must be greater than zero.")
    ranked = [
        {
            **document,
            "score": cosine_similarity(query_embedding, document["embedding"]),
        }
        for document in documents
    ]
    return sorted(ranked, key=lambda item: item["score"], reverse=True)[:limit]


def embed_texts(client: Any, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    response = client.embeddings.create(
        model=os.getenv("SUMOPOD_EMBED_MODEL", "text-embedding-3-small"),
        input=texts,
    )
    if len(response.data) != len(texts):
        raise RuntimeError("The embedding service returned an unexpected result count.")
    ordered = sorted(response.data, key=lambda item: item.index)
    embeddings = [list(item.embedding) for item in ordered]
    if any(not vector for vector in embeddings):
        raise RuntimeError("The embedding service returned an empty vector.")
    return embeddings


def stream_completion(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    system_prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> Iterable[str]:
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt}, *messages],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for event in stream:
        if not event.choices:
            continue
        content = event.choices[0].delta.content
        if isinstance(content, str) and content:
            yield content


def serialize_messages(messages: list[dict[str, str]]) -> str:
    validated = []
    for message in messages:
        role, content = message.get("role"), message.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            raise ValueError("Each message must have a valid role and string content.")
        validated.append({"role": role, "content": content})
    return json.dumps(validated, ensure_ascii=False, indent=2)


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split())) if text.strip() else 0


@dataclass
class SessionAnalytics:
    total_queries: int = 0
    estimated_tokens: int = 0
    retrieval_seconds: float = 0.0

    def record(self, question: str, answer: str, retrieval_seconds: float) -> None:
        if retrieval_seconds < 0:
            raise ValueError("retrieval_seconds cannot be negative.")
        self.total_queries += 1
        self.estimated_tokens += estimate_tokens(question) + estimate_tokens(answer)
        self.retrieval_seconds += retrieval_seconds

    @property
    def average_retrieval_seconds(self) -> float:
        if not self.total_queries:
            return 0.0
        return self.retrieval_seconds / self.total_queries
