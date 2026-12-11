import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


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
    """Embed a list of texts in batches."""
    global _sumopod_client
    batch_size = 100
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


class RAGIndexer:
    """Build and manage a ChromaDB collection for RAG retrieval."""

    def __init__(
        self,
        collection_name: str,
        persist_dir: str = "./chroma_db",
        embedding_model: str | None = None,
    ) -> None:
        _, _, default_model = _sumopod_settings()
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "Install dependencies with: pip install chromadb"
            ) from exc

        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedding_model = embedding_model or default_model

    def index_chunks(
        self,
        chunks: list[Chunk],
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Embed and store chunks, skipping IDs already in the collection."""
        new_chunks = []
        for chunk in chunks:
            chunk_id = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            existing = self._collection.get(ids=[chunk_id], include=[])
            if not existing["ids"]:
                new_chunks.append((chunk_id, chunk))

        if not new_chunks:
            print("All chunks already indexed.")
            return

        texts = [chunk.text for _, chunk in new_chunks]
        embeddings = embed_texts(texts, model=self._embedding_model)
        ids = [chunk_id for chunk_id, _ in new_chunks]
        metadatas = [
            {
                "doc_id": chunk.doc_id,
                "chunk_index": chunk.chunk_index,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                **(extra_metadata or {}),
            }
            for _, chunk in new_chunks
        ]
        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(
            f"Indexed {len(new_chunks)} new chunks. "
            f"Total: {self._collection.count()}"
        )

    def delete_document(self, doc_id: str) -> None:
        """Remove all chunks belonging to a document."""
        results = self._collection.get(where={"doc_id": {"$eq": doc_id}})
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
            print(f"Deleted {len(results['ids'])} chunks for doc '{doc_id}'")

    @property
    def count(self) -> int:
        return self._collection.count()


if __name__ == "__main__":
    sample = (
        "RAG retrieves relevant documents before an LLM generates an answer. "
        "The documents are stored as chunks with embeddings."
    )
    indexer = RAGIndexer(
        collection_name="module_15_rag",
        persist_dir="./chroma_db",
    )
    indexer.index_chunks(
        [
            Chunk(
                text=sample,
                doc_id="rag-demo",
                chunk_index=0,
                char_start=0,
                char_end=len(sample),
            )
        ],
        extra_metadata={"category": "demo"},
    )
