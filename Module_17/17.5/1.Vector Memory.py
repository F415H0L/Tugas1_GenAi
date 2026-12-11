from __future__ import annotations

import argparse
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memory_common import get_sumopod_embedder


@dataclass(frozen=True)
class MemorySearchResult:
    id: str
    text: str
    score: float
    metadata: dict[str, Any]


class VectorMemory:
    """Store conversation snippets in Chroma and retrieve them by embedding."""

    def __init__(
        self,
        collection: Any,
        embed: Callable[[str], list[float]],
    ) -> None:
        if not callable(embed):
            raise TypeError("embed must be callable.")
        self.collection = collection
        self.embed = embed

    @classmethod
    def from_persist_directory(
        cls,
        persist_directory: str | Path,
        collection_name: str,
        embed: Callable[[str], list[float]],
    ) -> "VectorMemory":
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("Install dependencies with: pip install chromadb") from exc
        client = chromadb.PersistentClient(path=str(persist_directory))
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return cls(collection, embed)

    def add(
        self,
        text: str,
        session_id: str,
        role: str = "assistant",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if not text.strip():
            raise ValueError("text must not be empty.")
        if not session_id.strip():
            raise ValueError("session_id must not be empty.")
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'.")
        vector = self.embed(text)
        if not vector:
            raise ValueError("The embedder returned an empty vector.")
        item_id = str(uuid.uuid4())
        item_metadata = dict(metadata or {})
        item_metadata.update({"session_id": session_id, "role": role})
        self.collection.add(
            ids=[item_id],
            documents=[text],
            embeddings=[vector],
            metadatas=[item_metadata],
        )
        return item_id

    def search(
        self,
        query: str,
        top_k: int = 5,
        session_id: str | None = None,
    ) -> list[MemorySearchResult]:
        if not query.strip():
            raise ValueError("query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        count = self.collection.count()
        if count == 0:
            return []
        query_vector = self.embed(query)
        if not query_vector:
            raise ValueError("The embedder returned an empty query vector.")
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_vector],
            "n_results": min(top_k, count),
            "include": ["documents", "metadatas", "distances"],
        }
        if session_id is not None:
            kwargs["where"] = {"session_id": session_id}
        result = self.collection.query(**kwargs)
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        matches = []
        for index, item_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) else {}
            distance = float(distances[index]) if index < len(distances) else 2.0
            matches.append(
                MemorySearchResult(
                    id=str(item_id),
                    text=documents[index] if index < len(documents) else "",
                    score=max(0.0, min(1.0, 1.0 - distance / 2.0)),
                    metadata=dict(metadata or {}),
                )
            )
        return matches


def main() -> None:
    parser = argparse.ArgumentParser(description="Search persistent conversation memory.")
    parser.add_argument("query", nargs="?", help="Search text; prompted if omitted.")
    parser.add_argument("--db-path", default="./memory_chroma_db")
    parser.add_argument("--collection", default="module_17_memory")
    parser.add_argument("--session", default="demo-session")
    args = parser.parse_args()
    query = args.query or input("Search memory: ").strip()
    if not query:
        parser.error("query must not be empty.")
    memory = VectorMemory.from_persist_directory(
        args.db_path,
        args.collection,
        get_sumopod_embedder(),
    )
    for item in memory.search(query, session_id=args.session):
        print(f"[{item.score:.3f}] {item.text}")


if __name__ == "__main__":
    main()
