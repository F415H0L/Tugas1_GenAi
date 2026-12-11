"""RAG prompt builder and streaming answer generation (Sumopod or Anthropic Claude)."""

import os
from typing import Generator

import anthropic
from dotenv import load_dotenv
from openai import OpenAI

from src.retriever import RetrievedChunk

load_dotenv()

SYSTEM_PROMPT = """You are an AI Research Assistant answering questions strictly from the provided source excerpts.

Rules:
1. Only state facts supported by the provided sources.
2. Cite sources inline using [Source N] immediately after the claim they support (for example: [Source 1] or [Source 1][Source 2]).
3. If the provided sources do not contain enough information to answer the question, clearly state what is missing instead of guessing.
4. Keep answers clear, well-structured, and accurate."""


def get_available_models() -> list[str]:
    """Return available chat models prioritizing Sumopod if configured."""
    models: list[str] = []
    if os.getenv("SUMOPOD_API_KEY"):
        models.append(os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash"))
    if os.getenv("ANTHROPIC_API_KEY"):
        models.extend(["claude-sonnet-4-5", "claude-haiku-4-5"])
    return models or ["claude-sonnet-4-5", "claude-haiku-4-5"]


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into numbered [Source N] blocks for the prompt."""
    sections: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        loc = f", page {chunk.page}" if chunk.page else ""
        header = f"[Source {i}] {chunk.source}{loc} (score: {chunk.score:.2f})"
        sections.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(sections)


def _stream_openai_compat(
    messages: list[dict],
    model: str,
    max_tokens: int,
    temperature: float,
) -> Generator[str, None, None]:
    sumopod_key = os.getenv("SUMOPOD_API_KEY")
    if sumopod_key:
        client = OpenAI(
            api_key=sumopod_key,
            base_url=os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1"),
        )
    else:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
    stream = client.chat.completions.create(
        model=model,
        messages=full_messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


def _stream_anthropic(
    messages: list[dict],
    model: str,
    max_tokens: int,
    temperature: float,
) -> Generator[str, None, None]:
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    with client.messages.stream(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=SYSTEM_PROMPT,
        messages=messages,
    ) as stream:
        for text in stream.text_stream:
            yield text


def stream_answer(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict],
    model: str | None = None,
    max_tokens: int = 1536,
    temperature: float = 0.3,
) -> Generator[str, None, None]:
    """Stream a cited answer given retrieved chunks and chat history."""
    selected_model = model or get_available_models()[0]
    context = build_context(chunks)

    user_message = (
        f"Sources:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer the question using only the sources above and cite with [Source N]."
    )

    messages: list[dict] = []
    for msg in history:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    if selected_model.startswith("claude-") and not os.getenv("SUMOPOD_API_KEY"):
        yield from _stream_anthropic(messages, selected_model, max_tokens, temperature)
    elif selected_model.startswith("claude-") and os.getenv("ANTHROPIC_API_KEY"):
        yield from _stream_anthropic(messages, selected_model, max_tokens, temperature)
    else:
        yield from _stream_openai_compat(messages, selected_model, max_tokens, temperature)
