import argparse
import json
import os
from typing import Any, Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[dict[str, Any]]],
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero.")

    scores: dict[str, float] = {}
    results: dict[str, dict[str, Any]] = {}
    for ranking in rankings:
        seen_in_ranking = set()
        for rank, item in enumerate(ranking, start=1):
            item_id = str(item["id"])
            if item_id in seen_in_ranking:
                continue
            seen_in_ranking.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + 1 / (rrf_k + rank)
            results.setdefault(item_id, item)

    return [
        {**results[item_id], "rrf_score": scores[item_id]}
        for item_id in sorted(results, key=lambda key: (-scores[key], key))
    ]


def expand_query(
    client: Any,
    question: str,
    model: str,
    count: int = 3,
) -> list[str]:
    if count <= 0:
        raise ValueError("count must be greater than zero.")
    if not question.strip():
        raise ValueError("question must not be empty.")

    prompt = (
        f"Create exactly {count} semantically distinct search paraphrases of "
        "the user's query. Preserve its intent, but vary the wording and useful "
        "search terms. Do not answer the query. Return only a JSON object with "
        "a 'queries' array of strings.\n"
        f"User query: {question}"
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Return only valid JSON with a queries array.",
            },
            {"role": "user", "content": prompt},
        ],
        max_tokens=256,
        temperature=0.4,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("Query expansion returned an empty response.")

    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Query expansion did not return valid JSON.") from exc
    queries = payload.get("queries") if isinstance(payload, dict) else None
    if not isinstance(queries, list) or len(queries) != count:
        raise ValueError(f"Query expansion must return exactly {count} queries.")

    normalized = []
    seen = {question.strip().casefold()}
    for query in queries:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Every expanded query must be a non-empty string.")
        value = query.strip()
        if value.casefold() in seen:
            raise ValueError("Query expansion returned a duplicate query.")
        seen.add(value.casefold())
        normalized.append(value)
    return normalized


def embed_texts(
    client: Any,
    texts: list[str],
    model: str,
) -> list[list[float]]:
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


def retrieve_with_query_expansion(
    collection: Any,
    client: Any,
    question: str,
    llm_model: str,
    embedding_model: str,
    top_k: int = 5,
    rrf_k: int = 60,
    metadata_filter: dict[str, Any] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not question.strip():
        raise ValueError("question must not be empty.")
    if collection.count() == 0:
        return [question], []

    expansions = expand_query(client, question, llm_model, count=3)
    queries = [question.strip(), *expansions]
    vectors = embed_texts(client, queries, embedding_model)
    query_kwargs: dict[str, Any] = {
        "n_results": min(top_k, collection.count()),
        "include": ["documents", "metadatas", "distances"],
    }
    if metadata_filter:
        query_kwargs["where"] = metadata_filter

    rankings = []
    for vector in vectors:
        result = collection.query(
            query_embeddings=[vector],
            **query_kwargs,
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        ranking = []
        for index, item_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) else {}
            distance = distances[index] if index < len(distances) else None
            ranking.append(
                {
                    "id": item_id,
                    "text": documents[index] if index < len(documents) else "",
                    "metadata": metadata or {},
                    "distance": distance,
                }
            )
        rankings.append(ranking)

    return queries, reciprocal_rank_fusion(rankings, rrf_k)[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expand a query, retrieve with all variants, then fuse with RRF."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to search; prompted interactively when omitted.",
    )
    parser.add_argument("--db-path", default="./chroma_db")
    parser.add_argument("--collection", default="module_15_rag")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--category")
    args = parser.parse_args()
    question = args.question or input("Masukkan pertanyaan: ").strip()
    if not question:
        parser.error("question must not be empty.")

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc

    api_key = os.getenv("SUMOPOD_API_KEY")
    if not api_key:
        raise RuntimeError("Set SUMOPOD_API_KEY before running query expansion.")
    base_url = os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
    llm_model = os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
    embedding_model = os.getenv(
        "SUMOPOD_EMBED_MODEL", "text-embedding-3-large"
    )
    try:
        import chromadb
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install chromadb openai"
        ) from exc

    client = OpenAI(api_key=api_key, base_url=base_url)
    chroma_client = chromadb.PersistentClient(path=args.db_path)
    try:
        collection = chroma_client.get_collection(name=args.collection)
    except chromadb.errors.NotFoundError as exc:
        raise RuntimeError(
            f"Collection {args.collection!r} was not found. "
            "Index documents before running query expansion."
        ) from exc

    metadata_filter = {"category": args.category} if args.category else None
    queries, results = retrieve_with_query_expansion(
        collection,
        client,
        question,
        llm_model,
        embedding_model,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
        metadata_filter=metadata_filter,
    )
    print("Queries:")
    for query in queries:
        print(f"- {query}")
    print("\nFused results:")
    for result in results:
        metadata = result["metadata"]
        print(
            f"{result['id']} | {metadata.get('doc_id', 'unknown')} | "
            f"RRF={result['rrf_score']:.4f} | {result['text'][:250]}"
        )


if __name__ == "__main__":
    main()
