import argparse
import json
import math
import os
from pathlib import Path
from typing import Any


DEFAULT_SIZES = (256, 512, 1024)
DEFAULT_DATASET = Path(__file__).with_name("chunk_size_eval_dataset.json")


def split_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size.")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        value = text[start:end].strip()
        if value:
            chunks.append(value)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding vectors must have matching dimensions.")
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def embed_texts(client: Any, texts: list[str], model: str) -> list[list[float]]:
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


def validate_dataset(
    documents: dict[str, str],
    queries: list[dict[str, Any]],
) -> None:
    if len(documents) != 5:
        raise ValueError(f"Expected exactly 5 documents, found {len(documents)}.")
    if len(queries) != 10:
        raise ValueError(f"Expected exactly 10 query-answer pairs, found {len(queries)}.")
    if any(not isinstance(text, str) or not text.strip() for text in documents.values()):
        raise ValueError("Every document must contain non-empty text.")

    document_ids = set(documents)
    for index, item in enumerate(queries):
        if not item.get("query") or not item.get("answer"):
            raise ValueError(f"Query pair {index + 1} needs a query and answer.")
        relevant = item.get("relevant_doc_ids")
        if not isinstance(relevant, list) or not relevant:
            raise ValueError(
                f"Query pair {index + 1} needs at least one relevant_doc_id."
            )
        unknown_ids = set(relevant) - document_ids
        if unknown_ids:
            raise ValueError(
                f"Query pair {index + 1} references unknown documents: "
                f"{sorted(unknown_ids)}."
            )


def compare_chunk_sizes(
    documents: dict[str, str],
    queries: list[dict[str, Any]],
    sizes: list[int],
    client: Any,
    embedding_model: str = "text-embedding-3-large",
    k: int = 3,
) -> dict[int, dict[str, Any]]:
    validate_dataset(documents, queries)
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError("sizes must contain positive chunk sizes.")
    if len(documents) < k:
        raise ValueError("The corpus must contain at least k documents.")

    query_vectors = embed_texts(
        client,
        [item["query"] for item in queries],
        embedding_model,
    )
    results: dict[int, dict[str, Any]] = {}
    for size in sizes:
        chunks = [
            (doc_id, chunk)
            for doc_id, text in documents.items()
            for chunk in split_text(text, size, size // 10)
        ]
        chunk_vectors = embed_texts(
            client,
            [chunk for _, chunk in chunks],
            embedding_model,
        )
        per_query = []
        for item, query_vector in zip(queries, query_vectors):
            doc_scores: dict[str, float] = {}
            for (doc_id, _), vector in zip(chunks, chunk_vectors):
                score = cosine_similarity(query_vector, vector)
                doc_scores[doc_id] = max(doc_scores.get(doc_id, -1.0), score)

            top_docs = sorted(
                doc_scores,
                key=lambda doc_id: (-doc_scores[doc_id], doc_id),
            )[:k]
            relevant = set(item["relevant_doc_ids"])
            precision = sum(doc_id in relevant for doc_id in top_docs) / k
            per_query.append(
                {
                    "query": item["query"],
                    "answer": item["answer"],
                    "relevant_doc_ids": item["relevant_doc_ids"],
                    "retrieved_doc_ids": top_docs,
                    "precision_at_3": round(precision, 4),
                }
            )

        mean_precision = (
            sum(item["precision_at_3"] for item in per_query) / len(per_query)
        )
        results[size] = {
            "mean_precision_at_3": round(mean_precision, 4),
            "queries": per_query,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare chunk sizes using Precision@3 on a labelled corpus."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=DEFAULT_DATASET,
        help="JSON dataset (defaults to the bundled 5-document, 10-query corpus).",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=list(DEFAULT_SIZES),
        help="Chunk sizes to compare; default: 256 512 1024.",
    )
    parser.add_argument("--embedding-model")
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc

    api_key = os.getenv("SUMOPOD_API_KEY")
    if not api_key:
        raise RuntimeError("Set SUMOPOD_API_KEY before evaluating chunk sizes.")
    base_url = os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
    embedding_model = args.embedding_model or os.getenv(
        "SUMOPOD_EMBED_MODEL", "text-embedding-3-large"
    )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the OpenAI SDK with: pip install openai") from exc

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    scores = compare_chunk_sizes(
        dataset["documents"],
        dataset["queries"],
        args.sizes,
        OpenAI(api_key=api_key, base_url=base_url),
        embedding_model,
    )
    report = {
        "dataset": str(args.dataset),
        "document_count": len(dataset["documents"]),
        "query_count": len(dataset["queries"]),
        "embedding_model": embedding_model,
        "results": scores,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
