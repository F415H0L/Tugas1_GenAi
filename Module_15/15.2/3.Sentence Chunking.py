import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def sentence_chunk(
    text: str,
    doc_id: str,
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """
    Group a fixed number of sentences per chunk.
    Best for prose and narrative documents.
    """
    if sentences_per_chunk <= 0:
        raise ValueError("sentences_per_chunk must be greater than zero.")
    if overlap_sentences < 0 or overlap_sentences >= sentences_per_chunk:
        raise ValueError(
            "overlap_sentences must be non-negative and smaller "
            "than sentences_per_chunk."
        )

    # Split on sentence endings - handles abbreviations imperfectly
    # but is sufficient for most technical text.
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [sentence.strip() for sentence in sentences if sentence.strip()]
    if not sentences:
        return []

    chunks = []
    step = max(1, sentences_per_chunk - overlap_sentences)
    for i in range(0, len(sentences), step):
        batch = sentences[i:i + sentences_per_chunk]
        text_chunk = " ".join(batch)
        chunks.append(
            Chunk(
                text=text_chunk,
                doc_id=doc_id,
                chunk_index=len(chunks),
                char_start=0,
                char_end=len(text_chunk),
            )
        )
    return chunks


if __name__ == "__main__":
    doc = """RAG is a powerful technique for grounding LLM answers.
It retrieves documents at inference time. Those documents are injected
into the context window. The model generates an answer from the context.
This avoids hallucination on factual questions. It also allows the model
to answer about recent events or private data it was not trained on."""
    chunks = sentence_chunk(
        doc,
        "rag_intro",
        sentences_per_chunk=3,
        overlap_sentences=1,
    )
    for chunk in chunks:
        print(f"  Chunk {chunk.chunk_index}: {chunk.text[:80]}...")
