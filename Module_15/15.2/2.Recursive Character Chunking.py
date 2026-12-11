from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
    separators: Sequence[str] | None = None,
) -> list[Chunk]:
    """
    Split on natural boundaries (paragraphs -> sentences -> words).
    Preserves semantic units better than fixed-size splitting.
    This is the same logic as LangChain's RecursiveCharacterTextSplitter.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")
    if not text.strip():
        return []

    if separators is None:
        separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    def _split(source: str, seps: Sequence[str]) -> list[str]:
        if not seps or len(source) <= chunk_size:
            return [source]

        sep = seps[0]
        parts = source.split(sep) if sep else list(source)
        result: list[str] = []
        current = ""

        for part in parts:
            candidate = (current + sep + part) if current else part
            if len(candidate) > chunk_size and current:
                result.append(current)
                current = part
            else:
                current = candidate
        if current:
            result.append(current)

        final: list[str] = []
        for chunk in result:
            if len(chunk) > chunk_size:
                final.extend(_split(chunk, seps[1:]))
            else:
                final.append(chunk)
        return final

    raw_chunks = _split(text, separators)

    chunks_with_overlap: list[str] = []
    for i, chunk in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            previous = raw_chunks[i - 1]
            suffix = previous[-overlap:] if len(previous) > overlap else previous
            chunk = suffix + chunk
        chunks_with_overlap.append(chunk)

    return [
        Chunk(
            text=chunk,
            doc_id=doc_id,
            chunk_index=i,
            char_start=0,
            char_end=len(chunk),
        )
        for i, chunk in enumerate(chunks_with_overlap)
    ]


if __name__ == "__main__":
    text = """
RAG stands for Retrieval-Augmented Generation.
It combines a retriever and a generator. The retriever finds relevant
documents from a knowledge base. The generator uses those documents
to produce a grounded answer.
There are three main variants of RAG: naive RAG, advanced RAG, and
modular RAG. Each offers different trade-offs in complexity and quality.
"""
    chunks = recursive_split(
        text.strip(), "rag_doc", chunk_size=150, overlap=20
    )
    for chunk in chunks:
        print(
            f"  Chunk {chunk.chunk_index} "
            f"({len(chunk.text)} chars): {chunk.text[:60]}..."
        )
