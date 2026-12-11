"""Semantic retrieval over indexed research document chunks."""

from dataclasses import dataclass

from src.indexer import EMBED_MODEL, ResearchIndex, get_embed_client


@dataclass
class RetrievedChunk:
    """A retrieved document chunk paired with similarity score."""

    text: str
    source: str
    page: int
    chunk_index: int
    score: float


class Retriever:
    """Queries ResearchIndex using OpenAI query embeddings and cosine similarity."""

    def __init__(self, index: ResearchIndex) -> None:
        self._index = index
        self._embed_client = get_embed_client()

    def _embed(self, text: str) -> list[float]:
        response = self._embed_client.embeddings.create(
            model=EMBED_MODEL,
            input=[text],
        )
        return response.data[0].embedding

    def retrieve(
        self,
        query: str,
        k: int = 6,
        source_filter: list[str] | None = None,
        min_score: float = 0.25,
    ) -> list[RetrievedChunk]:
        """Return up to k chunks scoring >= min_score sorted by similarity descending."""
        total = self._index.total_chunks
        if total == 0:
            return []

        query_embedding = self._embed(query)
        n_results = min(max(k * 2, k), total)
        where = {"source": {"$in": source_filter}} if source_filter else None

        results = self._index._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for doc, meta, dist in zip(docs, metas, dists):
            score = round(1.0 - dist / 2.0, 4)
            if score < min_score:
                continue
            retrieved.append(
                RetrievedChunk(
                    text=doc,
                    source=meta["source"],
                    page=int(meta.get("page", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=score,
                )
            )

        retrieved.sort(key=lambda c: c.score, reverse=True)
        return retrieved[:k]
