from collections import Counter
from dataclasses import dataclass, field
import math
import os
import re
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


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b[\w'-]+\b", text.lower())


class HybridSearch:
    """Combine Voyage cosine similarity and normalized BM25-style scores."""

    def __init__(
        self,
        documents: list[Document],
        model: str = MODEL_NAME,
        k1: float = 1.5,
        b: float = 0.75,
        client: Optional[voyageai.Client] = None,
    ):
        if k1 <= 0:
            raise ValueError("k1 must be positive.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1.")

        self.documents = documents
        self.model = model
        self.k1 = k1
        self.b = b
        self._client = client
        self._tokens = [_tokenize(document.text) for document in documents]
        self._lengths = [len(tokens) for tokens in self._tokens]
        self._average_length = (
            sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        )
        self._document_frequency = Counter(
            token for tokens in self._tokens for token in set(tokens)
        )
        self._matrix = np.empty((0, 0), dtype=np.float32)

        if documents:
            response = self._voyage_client().embed(
                [document.text for document in documents],
                model=self.model,
                input_type="document",
            )
            vectors = np.asarray(response.embeddings, dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(documents):
                raise ValueError("Voyage returned an unexpected number of embeddings.")

            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            self._matrix = vectors / np.where(norms == 0, 1, norms)
            for document, vector in zip(self.documents, self._matrix):
                document.embedding = vector

    def _voyage_client(self) -> voyageai.Client:
        if self._client is None:
            api_key = os.environ.get("VOYAGE_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Set VOYAGE_API_KEY in .env before using hybrid search."
                )
            self._client = voyageai.Client(api_key=api_key)
        return self._client

    def _keyword_scores(self, query: str) -> np.ndarray:
        query_terms = set(_tokenize(query))
        count = len(self.documents)
        scores = np.zeros(count, dtype=np.float32)
        if not query_terms or count == 0 or self._average_length == 0:
            return scores

        for index, tokens in enumerate(self._tokens):
            term_counts = Counter(tokens)
            doc_length = self._lengths[index]
            for term in query_terms:
                frequency = term_counts[term]
                if not frequency:
                    continue
                doc_frequency = self._document_frequency[term]
                inverse_frequency = math.log(
                    1 + (count - doc_frequency + 0.5) / (doc_frequency + 0.5)
                )
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * doc_length / self._average_length
                )
                scores[index] += (
                    inverse_frequency * frequency * (self.k1 + 1) / denominator
                )

        highest = float(scores.max(initial=0.0))
        if highest > 0:
            scores /= highest
        return scores

    def search(
        self, query: str, k: int = 5, alpha: float = 0.5
    ) -> list[tuple[Document, float]]:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")
        if k <= 0 or not self.documents:
            return []

        response = self._voyage_client().embed(
            [query], model=self.model, input_type="query"
        )
        query_vector = np.asarray(response.embeddings[0], dtype=np.float32)
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            return []

        semantic_scores = self._matrix @ (query_vector / query_norm)
        keyword_scores = self._keyword_scores(query)
        final_scores = alpha * semantic_scores + (1.0 - alpha) * keyword_scores
        top_indices = np.argsort(final_scores)[::-1][: min(k, len(self.documents))]
        return [
            (self.documents[int(index)], float(final_scores[index]))
            for index in top_indices
        ]


if __name__ == "__main__":
    documents = [
        Document("d1", "RAG retrieves relevant documents to ground a language model's answer."),
        Document("d2", "Vector databases index embeddings for fast similarity search."),
        Document("d3", "Fine-tuning adapts a pretrained model to a specific task."),
        Document("d4", "Chunking splits long documents into passages for retrieval."),
        Document("d5", "BM25 ranks documents by query-term frequency and rarity."),
    ]
    search = HybridSearch(documents)
    query = "How does retrieval find relevant documents for RAG?"
    for document, score in search.search(query, k=3, alpha=0.65):
        print(f"{score:.4f} | {document.id}: {document.text}")