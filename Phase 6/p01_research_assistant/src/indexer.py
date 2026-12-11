"""ChromaDB persistent vector store management using Sumopod or OpenAI embeddings."""

import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from src.ingestion import DocumentChunk, ingest_file

load_dotenv()

CHROMA_DIR = "data/chroma_db"
COLLECTION_NAME = "research_docs"


def _uses_sumopod() -> bool:
    return bool(os.getenv("SUMOPOD_API_KEY"))


def get_embed_model() -> str:
    """Return the configured embedding model (Sumopod preferred over OpenAI)."""
    if _uses_sumopod():
        return os.getenv("SUMOPOD_EMBED_MODEL", "text-embedding-3-large")
    return os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")


EMBED_MODEL = get_embed_model()


def get_embed_client() -> OpenAI:
    """Create an OpenAI-compatible client configured for Sumopod or OpenAI."""
    sumopod_key = os.getenv("SUMOPOD_API_KEY")
    if sumopod_key:
        base_url = os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
        return OpenAI(api_key=sumopod_key, base_url=base_url)
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def embed_texts(texts: list[str], client: OpenAI) -> list[list[float]]:
    """Embed texts in batches of 100."""
    model = get_embed_model()
    all_embeddings: list[list[float]] = []
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(model=model, input=batch)
        all_embeddings.extend(item.embedding for item in response.data)
    return all_embeddings


class ResearchIndex:
    """Persistent ChromaDB vector index for research document chunks."""

    def __init__(self, persist_dir: str = CHROMA_DIR) -> None:
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._embed_client = get_embed_client()

    def indexed_sources(self) -> list[str]:
        """Return sorted unique source filenames currently in the index."""
        if self._collection.count() == 0:
            return []
        meta = self._collection.get(include=["metadatas"])
        metadatas = meta.get("metadatas") or []
        sources = {m["source"] for m in metadatas if m and "source" in m}
        return sorted(sources)

    def is_indexed(self, filename: str) -> bool:
        """Check whether a filename already exists in the index."""
        return filename in self.indexed_sources()

    def add_file(
        self,
        path: str | Path,
        chunk_size: int = 800,
        overlap: int = 100,
    ) -> int:
        """Ingest, deduplicate, embed, and upsert all chunks of a file."""
        chunks: list[DocumentChunk] = ingest_file(
            path, chunk_size=chunk_size, overlap=overlap
        )
        if not chunks:
            return 0

        existing_ids = set(self._collection.get(include=[])["ids"])
        new_chunks = [c for c in chunks if c.doc_id not in existing_ids]
        if not new_chunks:
            return 0

        embeddings = embed_texts(
            [c.text for c in new_chunks],
            self._embed_client,
        )
        self._collection.upsert(
            ids=[c.doc_id for c in new_chunks],
            embeddings=embeddings,
            documents=[c.text for c in new_chunks],
            metadatas=[
                {
                    "source": c.source,
                    "page": c.page or 0,
                    "chunk_index": c.chunk_index,
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                }
                for c in new_chunks
            ],
        )
        return len(new_chunks)

    def remove_file(self, filename: str) -> int:
        """Delete all chunks belonging to filename and return deleted count."""
        results = self._collection.get(
            where={"source": filename},
            include=[],
        )
        ids = results.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    @property
    def total_chunks(self) -> int:
        """Total number of indexed chunks in the collection."""
        return self._collection.count()
