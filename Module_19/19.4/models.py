from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


__all__ = [
    "ApiChatResponse",
    "ApiRagAnswerResponse",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "ChromaDocument",
    "ChromaIndexRequest",
    "DocumentRequest",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "EmbedRequest",
    "HealthResponse",
    "Message",
    "RAGRequest",
    "RAGResponse",
    "RagAnswerResponse",
    "RetrievalRequest",
    "RetrievedChunk",
    "SessionMessage",
    "SessionResponse",
]


ALLOWED_MODELS = {
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
    "claude-opus-4-5",
    "gpt-4o",
    "gpt-4o-mini",
}


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=100_000)


ChatMessage = Message


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)
    model: str = Field(default="claude-sonnet-4-5")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    system_prompt: Optional[str] = Field(default=None, max_length=10_000)
    stream: bool = False
    session_id: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        if value not in ALLOWED_MODELS:
            allowed = ", ".join(sorted(ALLOWED_MODELS))
            raise ValueError(f"Model must be one of: {allowed}.")
        return value


class ChatResponse(BaseModel):
    response: str
    session_id: Optional[str] = None
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class ApiChatResponse(BaseModel):
    answer: str
    request_id: str
    session_id: str | None = None
    response: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class EmbeddingRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=100)
    model: str = Field(default="text-embedding-3-small")

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        if any(not value.strip() or len(value) > 20_000 for value in values):
            raise ValueError("Each text must contain 1 to 20000 characters.")
        return values


class EmbeddingResponse(BaseModel):
    embeddings: list[list[float]]
    model: str


EmbedRequest = EmbeddingRequest


class SessionMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class SessionResponse(BaseModel):
    session_id: str
    messages: list[SessionMessage]


class DocumentRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=1_000_000)


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    limit: int = Field(default=5, ge=1, le=20)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


class RAGRequest(BaseModel):
    query: str = Field(min_length=1, max_length=5_000)
    collection_name: str = Field(default="default")
    k: int = Field(default=5, ge=1, le=20)
    limit: int | None = Field(default=None, ge=1, le=20)
    use_reranking: bool = False
    metadata_filter: Optional[dict[str, Any]] = None
    model: str = Field(default="claude-sonnet-4-5")
    session_id: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        if value not in ALLOWED_MODELS:
            allowed = ", ".join(sorted(ALLOWED_MODELS))
            raise ValueError(f"Model must be one of: {allowed}.")
        return value


class ChromaDocument(BaseModel):
    text: str = Field(min_length=1, max_length=1_000_000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChromaIndexRequest(BaseModel):
    collection_name: str = Field(default="default", min_length=3, max_length=63)
    documents: list[ChromaDocument] = Field(min_length=1, max_length=1_000)


class RetrievedChunk(BaseModel):
    doc_id: str
    chunk_index: int
    text: str
    score: float


class RagAnswerResponse(BaseModel):
    answer: str
    request_id: str
    sources: list[RetrievedChunk]
    session_id: str | None = None


ApiRagAnswerResponse = RagAnswerResponse


class RAGResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    chunks_used: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str
    checks: dict[str, str]
