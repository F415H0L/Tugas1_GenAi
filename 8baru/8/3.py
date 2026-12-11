import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import voyageai
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "voyage-3"


@dataclass
class Document:
    id: str
    text: str
    embedding: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class SearchResult:
    document: Document
    score: float
    rank: int


class VectorStore:
    """In-memory semantic store with aligned embeddings and CRUD operations."""

    def __init__(
        self,
        documents: Optional[list[Document]] = None,
        model: str = MODEL_NAME,
        client: Optional[voyageai.Client] = None,
    ):
        self._model = model
        self._client = client
        self._documents: list[Document] = []
        self._matrix = np.empty((0, 0), dtype=np.float32)

        if documents:
            self.add_documents(documents)

    def __len__(self) -> int:
        return len(self._documents)

    def _voyage_client(self) -> voyageai.Client:
        if self._client is None:
            api_key = os.environ.get("VOYAGE_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Set VOYAGE_API_KEY in .env before using the vector store."
                )
            self._client = voyageai.Client(api_key=api_key)
        return self._client

    def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        response = self._voyage_client().embed(
            texts, model=self._model, input_type="document"
        )
        vectors = np.asarray(response.embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Voyage returned an unexpected number of embeddings.")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return (vectors / np.where(norms == 0, 1, norms)).astype(np.float32)

    def add_documents(self, documents: list[Document]) -> None:
        if not documents:
            return

        existing_ids = {document.id for document in self._documents}
        new_ids = [document.id for document in documents]
        if len(set(new_ids)) != len(new_ids) or existing_ids.intersection(new_ids):
            raise ValueError("Document IDs must be unique in the vector store.")

        vectors = self._embed([document.text for document in documents])
        updated_matrix = (
            np.vstack((self._matrix, vectors))
            if self._documents
            else vectors.copy()
        )
        for document, vector in zip(documents, vectors):
            document.embedding = vector
        self._documents.extend(documents)
        self._matrix = updated_matrix

    def delete(self, doc_id: str) -> Document:
        for index, document in enumerate(self._documents):
            if document.id == doc_id:
                deleted = self._documents.pop(index)
                self._matrix = np.delete(self._matrix, index, axis=0)
                return deleted
        raise KeyError(f"Document not found: {doc_id}")

    def update(self, doc_id: str, new_text: str) -> Document:
        for index, document in enumerate(self._documents):
            if document.id == doc_id:
                vector = self._embed([new_text])[0]
                document.text = new_text
                document.embedding = vector
                self._matrix[index] = vector
                return document
        raise KeyError(f"Document not found: {doc_id}")

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        if k <= 0:
            return []
        if not self._documents:
            raise RuntimeError("No documents indexed yet.")

        response = self._voyage_client().embed(
            [query], model=self._model, input_type="query"
        )
        query_vector = np.asarray(response.embeddings[0], dtype=np.float32)
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            return []

        scores = self._matrix @ (query_vector / query_norm)
        top_indices = np.argsort(scores)[::-1][: min(k, len(self._documents))]
        return [
            SearchResult(
                document=self._documents[int(index)],
                score=float(scores[index]),
                rank=rank + 1,
            )
            for rank, index in enumerate(top_indices)
        ]


if __name__ == "__main__":
    documents = [
        Document("d01", "RAG retrieves relevant documents to ground a language model's answer."),
        Document("d02", "Vector databases index embeddings for fast similarity search."),
        Document("d03", "Fine-tuning adapts a pretrained model to a specific task."),
    ]
    store = VectorStore(documents)

    updated = store.update(
        "d02", "Vector databases store embeddings and enable semantic search."
    )
    deleted = store.delete("d03")

    assert store._matrix.shape[0] == len(store)
    assert all(
        np.array_equal(document.embedding, store._matrix[index])
        for index, document in enumerate(store._documents)
    )
    print(f"Updated: {updated.id}; deleted: {deleted.id}")
    print(f"Matrix shape after update/delete: {store._matrix.shape}")

    for result in store.search("How does RAG retrieve documents?", k=2):
        print(f"[{result.rank}] {result.score:.4f} | {result.document.id}: {result.document.text}")