from dataclasses import dataclass

import chromadb
from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class SearchResult:
    collection: str
    document_id: str
    document: str
    distance: float
    metadata: dict


class MultiCollectionSearch:
    """Search multiple ChromaDB collections and return one ranked result list."""

    def __init__(
        self,
        collection_names: list[str],
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        if not collection_names:
            raise ValueError("collection_names must not be empty")

        self.client = chromadb.Client()
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.collections = {
            name: self.client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )
            for name in collection_names
        }

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def add_documents(
        self,
        collection_name: str,
        documents: list[str],
        metadata: list[dict] | None = None,
    ) -> None:
        if collection_name not in self.collections:
            raise KeyError(f"Unknown collection: {collection_name}")
        if not documents:
            raise ValueError("documents must not be empty")
        if metadata is not None and len(metadata) != len(documents):
            raise ValueError("metadata and documents must have the same length")

        collection = self.collections[collection_name]
        collection.upsert(
            ids=[
                f"{collection_name}_doc_{index}"
                for index in range(len(documents))
            ],
            documents=documents,
            embeddings=self._embed(documents),
            metadatas=metadata
            or [{"collection": collection_name} for _ in documents],
        )

    def search(
        self,
        query: str,
        per_collection_k: int = 3,
        limit: int = 10,
    ) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query must contain at least one non-whitespace character")
        if per_collection_k < 1 or limit < 1:
            raise ValueError("per_collection_k and limit must be at least 1")

        query_embedding = self._embed([query])[0]
        merged_results: list[SearchResult] = []

        for collection_name, collection in self.collections.items():
            if collection.count() == 0:
                continue
            result = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(per_collection_k, collection.count()),
                include=["documents", "distances", "metadatas"],
            )
            merged_results.extend(
                SearchResult(
                    collection=collection_name,
                    document_id=document_id,
                    document=document,
                    distance=distance,
                    metadata=metadata or {},
                )
                for document_id, document, distance, metadata in zip(
                    result["ids"][0],
                    result["documents"][0],
                    result["distances"][0],
                    result["metadatas"][0],
                )
            )

        return sorted(merged_results, key=lambda item: item.distance)[:limit]


if __name__ == "__main__":
    searcher = MultiCollectionSearch(["technical_docs", "product_docs"])
    searcher.add_documents(
        "technical_docs",
        [
            "RAG retrieves external knowledge and supplies it to an LLM.",
            "Vector databases store embeddings for semantic search.",
        ],
        [{"type": "technical"} for _ in range(2)],
    )
    searcher.add_documents(
        "product_docs",
        [
            "The product includes semantic document search.",
            "The product supports question answering over uploaded files.",
        ],
        [{"type": "product"} for _ in range(2)],
    )

    results = searcher.search(
        "How can I search documents using external knowledge?",
        per_collection_k=2,
        limit=3,
    )
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. [{result.distance:.4f}] "
            f"{result.collection}: {result.document}"
        )