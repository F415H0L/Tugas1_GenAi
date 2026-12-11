# 8.4 In-Memory VectorStore with Semantic Search
from dataclasses import dataclass, field
import json
from pathlib import Path
import sqlite3
from typing import Optional
import os

import numpy as np
import voyageai
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "voyage-3"


def embed_batch(
    texts: list[str], model: str = MODEL_NAME, input_type: str = "document"
) -> np.ndarray:
    """Embed texts with Voyage and return an (n, dim) float32 array."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise RuntimeError("Set VOYAGE_API_KEY in .env before using semantic search.")

    response = voyageai.Client(api_key=api_key).embed(
        texts, model=model, input_type=input_type
    )
    return np.asarray(response.embeddings, dtype=np.float32)


@dataclass
class Document:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)
    embedding: Optional[np.ndarray] = field(default=None, repr=False)

@dataclass
class SearchResult:
    document: Document
    score: float
    rank: int

class VectorStore:
    """Semantic index backed by Voyage embeddings and a local SQLite store."""

    def __init__(
        self,
        embed_model: str = MODEL_NAME,
        db_path: str | Path = Path(__file__).with_name("vector_store.sqlite3"),
    ):
        self._model = embed_model
        self._documents: list[Document] = []
        self._matrix: Optional[np.ndarray] = None
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS documents ("
                "id TEXT PRIMARY KEY, "
                "text TEXT NOT NULL, "
                "metadata TEXT NOT NULL, "
                "embedding BLOB NOT NULL)"
            )
            rows = connection.execute(
                "SELECT id, text, metadata, embedding FROM documents ORDER BY rowid"
            ).fetchall()

        for doc_id, text, metadata, embedding in rows:
            vector = np.frombuffer(embedding, dtype=np.float32).copy()
            self._documents.append(
                Document(
                    id=doc_id,
                    text=text,
                    metadata=json.loads(metadata),
                    embedding=vector,
                )
            )
        self._rebuild_matrix()

    def __len__(self) -> int:
        return len(self._documents)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _rebuild_matrix(self) -> None:
        if not self._documents:
            self._matrix = None
            return
        self._matrix = np.array([document.embedding for document in self._documents], dtype=np.float32)

    def add_documents(self, documents: list[Document]) -> None:
        if not documents:
            return

        existing_ids = {document.id for document in self._documents}
        new_ids = [document.id for document in documents]
        if len(set(new_ids)) != len(new_ids) or existing_ids.intersection(new_ids):
            raise ValueError("Document IDs must be unique in the vector store.")

        vectors = embed_batch(
            [document.text for document in documents],
            self._model,
            input_type="document",
        )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normed = (vectors / norms).astype(np.float32)

        with self._connect() as connection:
            connection.executemany(
                "INSERT INTO documents (id, text, metadata, embedding) VALUES (?, ?, ?, ?)",
                [
                    (
                        doc.id,
                        doc.text,
                        json.dumps(doc.metadata, ensure_ascii=False),
                        vector.tobytes(),
                    )
                    for doc, vector in zip(documents, normed)
                ],
            )

        for doc, vec in zip(documents, normed):
            doc.embedding = vec
            self._documents.append(doc)

        self._rebuild_matrix()

    def delete(self, doc_id: str) -> Document:
        """Delete a document by ID and rebuild the aligned embedding matrix."""
        for index, document in enumerate(self._documents):
            if document.id == doc_id:
                with self._connect() as connection:
                    cursor = connection.execute(
                        "DELETE FROM documents WHERE id = ?", (doc_id,)
                    )
                    if cursor.rowcount == 0:
                        raise KeyError(f"Document not found: {doc_id}")
                deleted = self._documents.pop(index)
                self._rebuild_matrix()
                return deleted
        raise KeyError(f"Document not found: {doc_id}")

    def update(self, doc_id: str, new_text: str) -> Document:
        """Update a document's text and embedding without changing its position."""
        for index, document in enumerate(self._documents):
            if document.id == doc_id:
                vector = embed_batch(
                    [new_text], self._model, input_type="document"
                )[0]
                norm = np.linalg.norm(vector)
                normalized = (vector / norm if norm else vector).astype(np.float32)
                with self._connect() as connection:
                    cursor = connection.execute(
                        "UPDATE documents SET text = ?, embedding = ? WHERE id = ?",
                        (new_text, normalized.tobytes(), doc_id),
                    )
                    if cursor.rowcount == 0:
                        raise KeyError(f"Document not found: {doc_id}")
                document.text = new_text
                document.embedding = normalized
                if self._matrix is not None:
                    self._matrix[index] = normalized
                return document
        raise KeyError(f"Document not found: {doc_id}")

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        return self.search_many([query], k=k)[0]

    def search_many(self, queries: list[str], k: int = 5) -> list[list[SearchResult]]:
        if not queries:
            return []
        if self._matrix is None or len(self._documents) == 0:
            raise RuntimeError("No documents indexed yet.")
        if k <= 0:
            return [[] for _ in queries]

        query_vectors = embed_batch(
            queries, self._model, input_type="query"
        )
        results = []
        result_count = min(k, len(self._documents))
        for query_vector in query_vectors:
            q_norm = np.linalg.norm(query_vector)
            if q_norm == 0:
                results.append([])
                continue

            scores = self._matrix @ (query_vector / q_norm).astype(np.float32)
            top_idx = np.argsort(scores)[::-1][:result_count]
            results.append(
                [
                    SearchResult(
                        document=self._documents[int(index)],
                        score=float(scores[index]),
                        rank=rank + 1,
                    )
                    for rank, index in enumerate(top_idx)
                ]
            )
        return results


CORPUS = [
    Document("d01", "Retrieval-Augmented Generation (RAG) combines information retrieval with language model generation to answer questions using external knowledge."),
    Document("d02", "Vector databases store high-dimensional embeddings and enable fast approximate nearest-neighbour search using algorithms like HNSW and IVF."),
    Document("d03", "Fine-tuning adapts a pre-trained language model to a specific task by continuing training on a curated dataset with task-specific examples."),
    Document("d04", "Prompt engineering involves designing and optimising input prompts to guide language models toward producing the desired output."),
    Document("d05", "LangChain is a Python framework that provides abstractions for building applications with large language models, including chains, agents, and memory."),
    Document("d06", "Cosine similarity measures the angle between two vectors and is the standard metric for comparing text embeddings in semantic search."),
    Document("d07", "RLHF (Reinforcement Learning from Human Feedback) aligns language models with human preferences by training a reward model on human rankings."),
    Document("d08", "Chunking strategies for RAG include fixed-size chunks, sentence-aware splits, and recursive character splitting with configurable overlap."),
    Document("d09", "The transformer architecture uses self-attention mechanisms to model relationships between all tokens in a sequence simultaneously."),
    Document("d10", "Agents use language models as a reasoning engine, enabling them to plan multi-step tasks, call tools, and take actions based on observations."),
]

QUERIES = [
    "How does RAG work?",
    "What algorithms do vector databases use?",
    "How do I split documents for embedding?",
]


if __name__ == "__main__":
    store = VectorStore()
    if len(store) == 0:
        store.add_documents(CORPUS)

    for query, results in zip(QUERIES, store.search_many(QUERIES, k=3)):
        print(f"\nQuery: {query!r}")
        for result in results:
            print(f"  [{result.rank}] score={result.score:.4f} | {result.document.text[:80]}...")
