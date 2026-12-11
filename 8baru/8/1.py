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


class DuplicateDetector:
    def __init__(
        self,
        documents: list[Document],
        threshold: float = 0.95,
        model: str = MODEL_NAME,
        client: Optional[voyageai.Client] = None,
    ):
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between -1 and 1.")

        self.documents = documents
        self.threshold = threshold
        self._matrix = np.empty((0, 0), dtype=np.float32)

        if not documents:
            return

        if client is None:
            api_key = os.environ.get("VOYAGE_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Set VOYAGE_API_KEY in .env before detecting duplicates."
                )
            client = voyageai.Client(api_key=api_key)

        response = client.embed(
            [document.text for document in documents],
            model=model,
            input_type="document",
        )
        vectors = np.asarray(response.embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(documents):
            raise ValueError("Voyage returned an unexpected number of embeddings.")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self._matrix = vectors / np.where(norms == 0, 1, norms)
        for document, vector in zip(self.documents, self._matrix):
            document.embedding = vector

    def find_duplicates(self) -> list[tuple[Document, Document, float]]:
        pairs = []
        similarities = self._matrix @ self._matrix.T
        for left_index in range(len(self.documents)):
            for right_index in range(left_index + 1, len(self.documents)):
                score = float(similarities[left_index, right_index])
                if score >= self.threshold:
                    pairs.append(
                        (
                            self.documents[left_index],
                            self.documents[right_index],
                            score,
                        )
                    )
        return pairs


CORPUS_TOPICS = [
    "RAG retrieves relevant documents and uses them to ground a language model's answer.",
    "Vector databases index embeddings and support fast nearest-neighbour search.",
    "Fine-tuning adapts a pretrained model using examples for a target task.",
    "Prompt engineering shapes model behavior through carefully written instructions.",
    "Transformers use self-attention to model relationships between tokens.",
    "Chunking divides long documents into smaller passages for retrieval.",
    "Agents use tools and observations to complete multi-step tasks.",
    "Embeddings represent text as numeric vectors for similarity comparisons.",
    "Evaluation measures retrieval quality with precision, recall, and ranking metrics.",
    "Metadata filters restrict search results by attributes such as date or category.",
]


def make_fifty_document_corpus() -> list[Document]:
    return [
        Document(id=f"doc-{topic_index:02d}-copy-{copy_index}", text=topic)
        for topic_index, topic in enumerate(CORPUS_TOPICS, start=1)
        for copy_index in range(1, 6)
    ]


if __name__ == "__main__":
    corpus = make_fifty_document_corpus()
    detector = DuplicateDetector(corpus, threshold=0.95)
    duplicates = detector.find_duplicates()

    print(f"Documents checked: {len(corpus)}")
    print(f"Near-duplicate pairs (cosine similarity >= 0.95): {len(duplicates)}")
    for first, second, score in duplicates[:10]:
        print(f"  {first.id} <-> {second.id}: {score:.4f}")