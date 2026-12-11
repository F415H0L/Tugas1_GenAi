from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class RAGPromptBuilder:
    system_template: str = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the provided context. If the context does not contain enough information "
        'to answer, say "I don\'t have enough information to answer that." '
        "Do not make up facts. Do not use knowledge outside the provided context."
    )
    max_context_chars: int = 8000

    def __post_init__(self) -> None:
        if self.max_context_chars <= 0:
            raise ValueError("max_context_chars must be greater than zero.")

    def build(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        min_score: float = 0.3,
    ) -> tuple[str, str]:
        """Return the system prompt and user message with bounded context."""
        system, user, _ = self.build_with_context(
            query,
            chunks,
            min_score=min_score,
        )
        return system, user

    def build_with_context(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        min_score: float = 0.3,
    ) -> tuple[str, str, str]:
        """Return prompts and the exact bounded context included in the user message."""
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1.")

        relevant = [chunk for chunk in chunks if chunk.score >= min_score]
        context_parts = []
        total_chars = 0

        for index, chunk in enumerate(relevant):
            source_label = (
                f"[Source{index + 1}:{chunk.doc_id}, chunk{chunk.chunk_index}]"
            )
            block = f"{source_label}\n{chunk.text}"
            separator = "\n\n---\n\n" if context_parts else ""
            if total_chars + len(separator) + len(block) > self.max_context_chars:
                break
            context_parts.append(block)
            total_chars += len(separator) + len(block)

        context = "\n\n---\n\n".join(context_parts)
        if not context:
            context = "No relevant context found."
        user_message = f"Context:\n{context}\n\n--\nQuestion: {query}"
        return self.system_template, user_message, context


if __name__ == "__main__":
    builder = RAGPromptBuilder()
    chunks = [
        RetrievedChunk(
            "RAG retrieves documents at inference time.",
            "guide",
            0,
            0.92,
        ),
        RetrievedChunk(
            "Chunking splits documents into embeddable pieces.",
            "guide",
            1,
            0.78,
        ),
    ]
    system, user = builder.build(
        "How does RAG handle long documents?",
        chunks,
    )
    print("System:", system[:80], "...")
    print("\nUser:", user[:200], "...")
