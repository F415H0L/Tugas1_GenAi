import argparse
import os
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


_sumopod_client: Any | None = None


def _sumopod_settings() -> tuple[str, str, str]:
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc

    load_dotenv()
    api_key = os.getenv("SUMOPOD_API_KEY")
    if not api_key:
        raise RuntimeError("Set SUMOPOD_API_KEY in the environment or .env file.")
    base_url = os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
    model = os.getenv("SUMOPOD_EMBED_MODEL", "text-embedding-3-large")
    return api_key, base_url, model


def embed_texts(
    texts: list[str],
    model: str | None = None,
) -> list[list[float]]:
    """Create embeddings using the configured Sumopod embedding model."""
    global _sumopod_client
    if not texts:
        return []

    api_key, base_url, default_model = _sumopod_settings()
    if _sumopod_client is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Install dependencies with: pip install openai"
            ) from exc
        _sumopod_client = OpenAI(api_key=api_key, base_url=base_url)

    batch_size = 100
    embeddings: list[list[float] | None] = [None] * len(texts)
    for start in range(0, len(texts), batch_size):
        response = _sumopod_client.embeddings.create(
            model=model or default_model,
            input=texts[start : start + batch_size],
        )
        for item in response.data:
            position = start + item.index
            if not start <= position < min(start + batch_size, len(texts)):
                raise ValueError("Embedding response contained an invalid item index.")
            embeddings[position] = list(item.embedding)

    if any(embedding is None for embedding in embeddings):
        raise RuntimeError("Embedding response did not contain every requested text.")
    return [embedding for embedding in embeddings if embedding is not None]


class RAGRetriever:
    """Retrieve relevant chunks with optional metadata pre-filtering."""

    def __init__(self, collection: Any) -> None:
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if k <= 0:
            raise ValueError("k must be greater than zero.")
        if not query.strip():
            raise ValueError("query must not be empty.")

        result_count = self._collection.count()
        if result_count == 0:
            return []

        query_embedding = embed_texts([query])[0]
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(k, result_count),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)
        documents = results.get("documents") or [[]]
        distances = results.get("distances") or [[]]
        metadatas = results.get("metadatas") or [[]]

        chunks = []
        for index, (text, distance, metadata) in enumerate(
            zip(documents[0], distances[0], metadatas[0])
        ):
            metadata = metadata or {}
            similarity = max(0.0, min(1.0, 1.0 - float(distance) / 2))
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=str(metadata.get("doc_id", "")),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    score=round(similarity, 4),
                    metadata=dict(metadata),
                )
            )
        return sorted(chunks, key=lambda chunk: chunk.score, reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search the Module 15 Chroma collection."
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Question to search for; prompted interactively when omitted.",
    )
    parser.add_argument("--db-path", default="./chroma_db")
    parser.add_argument("--collection", default="module_15_rag")
    parser.add_argument("--category", help="Optional metadata category filter")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    query = args.query or input("Masukkan pertanyaan: ").strip()
    if not query:
        parser.error("query must not be empty.")

    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install chromadb"
        ) from exc

    client = chromadb.PersistentClient(path=args.db_path)
    try:
        collection = client.get_collection(name=args.collection)
    except chromadb.errors.NotFoundError as exc:
        raise RuntimeError(
            f"Collection {args.collection!r} was not found. "
            "Run Module_15/15.3/1.RAG Indexer.py first to index documents."
        ) from exc
    retriever = RAGRetriever(collection)
    metadata_filter = {"category": args.category} if args.category else None
    for item in retriever.retrieve(
        query,
        k=args.top_k,
        metadata_filter=metadata_filter,
    ):
        print(f"[{item.score:.3f}] {item.doc_id} / chunk {item.chunk_index}")
        print(item.text)
        print()


if __name__ == "__main__":
    main()
