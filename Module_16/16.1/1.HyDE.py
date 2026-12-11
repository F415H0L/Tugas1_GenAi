import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict[str, Any]


_sumopod_client: Any | None = None


def _sumopod_settings() -> tuple[str, str, str, str]:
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
    llm_model = os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
    embedding_model = os.getenv(
        "SUMOPOD_EMBED_MODEL", "text-embedding-3-large"
    )
    return api_key, base_url, llm_model, embedding_model


def _get_sumopod_client() -> tuple[Any, str, str]:
    global _sumopod_client
    api_key, base_url, llm_model, embedding_model = _sumopod_settings()
    if _sumopod_client is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Install dependencies with: pip install openai"
            ) from exc
        _sumopod_client = OpenAI(api_key=api_key, base_url=base_url)
    return _sumopod_client, llm_model, embedding_model


def generate_hypothetical_document(
    query: str,
    client: Any | None = None,
    model: str | None = None,
) -> str:
    """Generate a hypothetical passage to improve semantic retrieval."""
    if not query.strip():
        raise ValueError("query must not be empty.")
    if client is None:
        client, configured_model, _ = _get_sumopod_client()
        model = model or configured_model
    else:
        model = model or os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")

    last_finish_reason = "unknown"
    for attempt in range(2):
        response = client.chat.completions.create(
            model=model,
            max_tokens=512,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Write a short, factual-sounding passage of 3-5 "
                        "sentences that would directly answer the user's "
                        "question. Write it as the ideal document to retrieve. "
                        "Be specific and informative. Do not mention that it "
                        "is hypothetical. Return only the passage."
                    ),
                },
                {"role": "user", "content": f"Question: {query}"},
            ],
        )
        if not response.choices:
            raise RuntimeError("The LLM response contained no choices.")

        choice = response.choices[0]
        message = choice.message
        refusal = getattr(message, "refusal", None)
        if refusal:
            raise RuntimeError(f"The LLM refused to generate a hypothesis: {refusal}")

        content = message.content
        if isinstance(content, list):
            passage = "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else getattr(item, "text", "")
                for item in content
            )
        else:
            passage = content if isinstance(content, str) else ""
        if passage.strip():
            return passage.strip()

        last_finish_reason = getattr(choice, "finish_reason", "unknown")
        if attempt == 0:
            continue

    raise RuntimeError(
        "The LLM returned an empty hypothetical document after 2 attempts "
        f"(finish_reason={last_finish_reason!r})."
    )


def embed_texts(
    texts: list[str],
    client: Any | None = None,
    model: str | None = None,
) -> list[list[float]]:
    if not texts:
        return []
    if client is None:
        client, _, configured_model = _get_sumopod_client()
        model = model or configured_model
    else:
        model = model or os.getenv(
            "SUMOPOD_EMBED_MODEL", "text-embedding-3-large"
        )

    vectors: list[list[float] | None] = [None] * len(texts)
    batch_size = 100
    for start in range(0, len(texts), batch_size):
        response = client.embeddings.create(
            model=model,
            input=texts[start : start + batch_size],
        )
        for item in response.data:
            position = start + item.index
            if not start <= position < min(start + batch_size, len(texts)):
                raise ValueError("Embedding response contained an invalid item index.")
            vectors[position] = list(item.embedding)
    if any(vector is None for vector in vectors):
        raise RuntimeError("Embedding response omitted one or more inputs.")
    return [vector for vector in vectors if vector is not None]


def hyde_retrieve(
    query: str,
    retriever: Any,
    k: int = 5,
    use_both: bool = True,
    metadata_filter: dict[str, Any] | None = None,
    client: Any | None = None,
    llm_model: str | None = None,
    embedding_model: str | None = None,
) -> list[RetrievedChunk]:
    """Retrieve with a hypothetical document and optionally the original query."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if not query.strip():
        raise ValueError("query must not be empty.")

    collection = getattr(retriever, "_collection", retriever)
    if not hasattr(collection, "query") or not hasattr(collection, "count"):
        raise TypeError("retriever must expose a Chroma collection.")
    result_count = collection.count()
    if result_count == 0:
        return []

    if client is None:
        client, configured_llm, configured_embedding = _get_sumopod_client()
        llm_model = llm_model or configured_llm
        embedding_model = embedding_model or configured_embedding
    else:
        llm_model = llm_model or os.getenv(
            "SUMOPOD_LLM_MODEL", "deepseek-v4-flash"
        )
        embedding_model = embedding_model or os.getenv(
            "SUMOPOD_EMBED_MODEL", "text-embedding-3-large"
        )

    hypothesis = generate_hypothetical_document(
        query,
        client=client,
        model=llm_model,
    )
    search_texts = [hypothesis, query] if use_both else [hypothesis]
    vectors = embed_texts(
        search_texts,
        client=client,
        model=embedding_model,
    )
    query_kwargs: dict[str, Any] = {
        "n_results": min(k, result_count),
        "include": ["documents", "distances", "metadatas"],
    }
    if metadata_filter:
        query_kwargs["where"] = metadata_filter

    best_by_id: dict[str, RetrievedChunk] = {}
    for vector in vectors:
        result = collection.query(
            query_embeddings=[vector],
            **query_kwargs,
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]

        for index, item_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) else {}
            metadata = metadata or {}
            distance = float(distances[index]) if index < len(distances) else 2.0
            similarity = max(0.0, min(1.0, 1.0 - distance / 2.0))
            chunk = RetrievedChunk(
                text=documents[index] if index < len(documents) else "",
                doc_id=str(metadata.get("doc_id", "")),
                chunk_index=int(metadata.get("chunk_index", index)),
                score=round(similarity, 4),
                metadata=dict(metadata),
            )
            previous = best_by_id.get(str(item_id))
            if previous is None or chunk.score > previous.score:
                best_by_id[str(item_id)] = chunk

    return sorted(
        best_by_id.values(),
        key=lambda chunk: (-chunk.score, chunk.doc_id, chunk.chunk_index),
    )[:k]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Use HyDE to retrieve documents from a Chroma collection."
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Question to search; prompted interactively when omitted.",
    )
    parser.add_argument("--db-path", default="./chroma_db")
    parser.add_argument("--collection", default="module_15_rag")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--category")
    parser.add_argument(
        "--hypothesis-only",
        action="store_true",
        help="Search with the hypothetical document only.",
    )
    args = parser.parse_args()
    query = args.query or input("Masukkan pertanyaan: ").strip()
    if not query:
        parser.error("query must not be empty.")

    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install chromadb"
        ) from exc

    chroma_client = chromadb.PersistentClient(path=args.db_path)
    try:
        collection = chroma_client.get_collection(name=args.collection)
    except chromadb.errors.NotFoundError as exc:
        raise RuntimeError(
            f"Collection {args.collection!r} was not found. "
            "Index documents before running HyDE retrieval."
        ) from exc

    chunks = hyde_retrieve(
        query,
        collection,
        k=args.top_k,
        use_both=not args.hypothesis_only,
        metadata_filter={"category": args.category} if args.category else None,
    )
    for chunk in chunks:
        print(
            f"[{chunk.score:.3f}] {chunk.doc_id} / chunk {chunk.chunk_index}"
        )
        print(chunk.text)
        print()


if __name__ == "__main__":
    main()
