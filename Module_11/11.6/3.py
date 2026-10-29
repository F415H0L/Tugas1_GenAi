import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


class TenantVectorStore:
    """Keep every tenant's vectors in a separate ChromaDB collection."""

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        if persist_directory is None:
            self.client = chromadb.Client()
        else:
            self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self._collections: dict[str, chromadb.Collection] = {}

    @staticmethod
    def _validate_tenant_id(tenant_id: str) -> str:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        tenant_id = tenant_id.strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", tenant_id):
            raise ValueError(
                "tenant_id may contain only lowercase letters, numbers, "
                "underscores, and hyphens, with a maximum length of 63"
            )
        return tenant_id

    def _get_collection(self, tenant_id: str) -> chromadb.Collection:
        tenant_id = self._validate_tenant_id(tenant_id)
        if tenant_id not in self._collections:
            self._collections[tenant_id] = self.client.get_or_create_collection(
                name=f"tenant_{tenant_id}",
                metadata={"hnsw:space": "cosine", "tenant_id": tenant_id},
            )
        return self._collections[tenant_id]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def add(
        self,
        tenant_id: str,
        documents: list[str],
        ids: list[str] | None = None,
        metadatas: list[dict] | None = None,
    ) -> None:
        collection = self._get_collection(tenant_id)
        if not documents:
            raise ValueError("documents must not be empty")
        if ids is None:
            ids = [f"doc_{index}" for index in range(len(documents))]
        if len(ids) != len(documents):
            raise ValueError("ids and documents must have the same length")
        if metadatas is not None and len(metadatas) != len(documents):
            raise ValueError("metadatas and documents must have the same length")

        # IDs are scoped by the tenant collection, so the same document ID can
        # safely exist for different tenants.
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=self._embed(documents),
            metadatas=metadatas
            or [{"tenant_id": tenant_id} for _ in documents],
        )

    def search(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        collection = self._get_collection(tenant_id)
        if not query.strip():
            raise ValueError("query must contain at least one non-whitespace character")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if collection.count() == 0:
            return []

        results = collection.query(
            query_embeddings=[self._embed([query])[0]],
            n_results=min(top_k, collection.count()),
            include=["documents", "distances", "metadatas"],
        )
        return [
            {
                "id": document_id,
                "document": document,
                "distance": distance,
                "metadata": metadata or {},
                "tenant_id": self._validate_tenant_id(tenant_id),
            }
            for document_id, document, distance, metadata in zip(
                results["ids"][0],
                results["documents"][0],
                results["distances"][0],
                results["metadatas"][0],
            )
        ]

    def count(self, tenant_id: str) -> int:
        """Return only the selected tenant's document count."""
        return self._get_collection(tenant_id).count()


if __name__ == "__main__":
    store = TenantVectorStore(
        persist_directory=Path(__file__).parent / "tenant_chroma_db"
    )
    store.add(
        "tenant-acme",
        [
            "Acme uses RAG to answer questions from its internal documentation.",
            "Acme stores embeddings in a tenant-isolated vector collection.",
        ],
        ids=["acme-1", "acme-2"],
    )
    store.add(
        "tenant-beta",
        [
            "Beta uses vector search for product documentation.",
            "Beta keeps customer data separate from other tenants.",
        ],
        ids=["beta-1", "beta-2"],
    )

    print("Acme count:", store.count("tenant-acme"))
    print("Beta count:", store.count("tenant-beta"))
    print("\nAcme search:")
    for result in store.search("tenant-acme", "How does Acme use internal documents?"):
        print(f"  [{result['distance']:.4f}] {result['document']}")

    print("\nBeta search:")
    for result in store.search("tenant-beta", "How does Beta use documentation?"):
        print(f"  [{result['distance']:.4f}] {result['document']}")