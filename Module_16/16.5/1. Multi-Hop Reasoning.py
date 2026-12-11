import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any


_llm_client: Any | None = None


def _get_llm_client() -> tuple[Any, str]:
    global _llm_client
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc

    load_dotenv()
    sumopod_key = os.getenv("SUMOPOD_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    api_key = sumopod_key or openai_key
    if not api_key:
        raise RuntimeError(
            "Set SUMOPOD_API_KEY or OPENAI_API_KEY in the environment or .env file."
        )

    if _llm_client is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install dependencies with: pip install openai") from exc
        base_url = (
            os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
            if sumopod_key
            else None
        )
        _llm_client = OpenAI(api_key=api_key, base_url=base_url)

    model = (
        os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
        if sumopod_key
        else "gpt-4o"
    )
    return _llm_client, model


def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
    client: Any | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Ask the LLM whether another retrieval round is needed."""
    if not original_question.strip():
        raise ValueError("original_question must not be empty.")
    if client is None:
        client, configured_model = _get_llm_client()
        model = model or configured_model
    else:
        model = model or os.getenv("SUMOPOD_LLM_MODEL", "gpt-4o")

    response = client.chat.completions.create(
        model=model,
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Analyze whether the retrieved context fully answers the "
                    "question. If additional information is needed, return "
                    "follow-up search queries. Return JSON with this shape: "
                    '{"needs_more": true, "follow_up_queries": ["query1"]}. '
                    "When no more information is needed, set needs_more to "
                    "false and return an empty follow_up_queries array."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original question: {original_question}\n"
                    f"Retrieved context:\n{retrieved_context}\n"
                    f"Partial answer: {answer_so_far}\n"
                    "Does the context fully answer the question? If not, "
                    "what else needs to be retrieved?"
                ),
            },
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("The model returned an empty follow-up response.")
    try:
        result = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("The model returned invalid JSON for follow-up queries.") from exc

    needs_more = result.get("needs_more") if isinstance(result, dict) else None
    follow_up_queries = (
        result.get("follow_up_queries") if isinstance(result, dict) else None
    )
    if not isinstance(needs_more, bool):
        raise ValueError("Follow-up response must include a boolean needs_more.")
    if not isinstance(follow_up_queries, list) or any(
        not isinstance(query, str) or not query.strip()
        for query in follow_up_queries
    ):
        raise ValueError(
            "follow_up_queries must be a list of non-empty strings."
        )
    return {
        "needs_more": needs_more,
        "follow_up_queries": follow_up_queries,
    }


def multi_hop_rag(
    question: str,
    retriever: Any,
    max_hops: int = 3,
    k_per_hop: int = 3,
    client: Any | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Retrieve context iteratively, generating follow-up queries as needed."""
    if not question.strip():
        raise ValueError("question must not be empty.")
    if max_hops <= 0:
        raise ValueError("max_hops must be greater than zero.")
    if k_per_hop <= 0:
        raise ValueError("k_per_hop must be greater than zero.")
    if not callable(getattr(retriever, "retrieve", None)):
        raise TypeError("retriever must provide a retrieve(query, k=...) method.")

    all_chunks: list[Any] = []
    seen_ids: set[tuple[str, int]] = set()
    queries_used = [question.strip()]

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)
        for chunk in new_chunks:
            try:
                chunk_id = (str(chunk.doc_id), int(chunk.chunk_index))
                chunk_text = chunk.text
            except AttributeError as exc:
                raise TypeError(
                    "Retrieved chunks must have doc_id, chunk_index, and text."
                ) from exc
            if not isinstance(chunk_text, str):
                raise TypeError("Retrieved chunk text must be a string.")
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break

        context_so_far = "\n\n".join(chunk.text for chunk in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],
            answer_so_far="[not yet generated]",
            client=client,
            model=model,
        )
        follow_up_queries = check["follow_up_queries"]
        if not check["needs_more"] or not follow_up_queries:
            break
        queries_used.append(follow_up_queries[0].strip())

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


def _load_retriever_module() -> Any:
    module_path = (
        Path(__file__).resolve().parents[2]
        / "Module_15"
        / "15.4"
        / "1.Retrieval with Metadata Filtering.py"
    )
    spec = importlib.util.spec_from_file_location(
        "module_15_rag_retriever_for_multi_hop",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load retriever module from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run iterative multi-hop retrieval on a Module 15 Chroma collection."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to retrieve context for; prompted when omitted.",
    )
    parser.add_argument("--db-path", default="./chroma_db")
    parser.add_argument("--collection", default="module_15_rag")
    parser.add_argument("--max-hops", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    question = args.question or input("Masukkan pertanyaan: ").strip()
    if not question:
        parser.error("question must not be empty.")
    if args.max_hops <= 0 or args.top_k <= 0:
        parser.error("--max-hops and --top-k must be greater than zero.")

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
            "Index documents before running multi-hop retrieval."
        ) from exc

    retriever_module = _load_retriever_module()
    retriever = retriever_module.RAGRetriever(collection)
    result = multi_hop_rag(
        question,
        retriever,
        max_hops=args.max_hops,
        k_per_hop=args.top_k,
    )
    for hop, query in enumerate(result["queries_used"], start=1):
        print(f"Hop {hop}: {query}")
    print(f"\nRetrieved {len(result['chunks'])} unique chunks:")
    for chunk in result["chunks"]:
        print(f"[{chunk.score:.3f}] {chunk.doc_id} / chunk {chunk.chunk_index}")
        print(chunk.text)
        print()


if __name__ == "__main__":
    main()