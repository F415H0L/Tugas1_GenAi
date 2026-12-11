import argparse
import json
import math
import os
from dataclasses import dataclass, field, replace
from typing import Any, Mapping


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: Mapping[str, Any] = field(default_factory=dict)


_sumopod_client: Any | None = None


def _sumopod_settings() -> tuple[str, str, str]:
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
    model = os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
    return api_key, base_url, model


def _get_sumopod_client() -> tuple[Any, str]:
    global _sumopod_client
    api_key, base_url, model = _sumopod_settings()
    if _sumopod_client is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Install dependencies with: pip install openai"
            ) from exc
        _sumopod_client = OpenAI(api_key=api_key, base_url=base_url)
    return _sumopod_client, model


def _parse_scores(content: str, expected_count: int) -> list[float]:
    try:
        result = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Reranker response was not valid JSON.") from exc

    scores = result.get("scores") if isinstance(result, dict) else result
    if not isinstance(scores, list) or len(scores) != expected_count:
        raise ValueError(
            f"Reranker must return exactly {expected_count} scores."
        )

    parsed = []
    for score in scores:
        if isinstance(score, bool):
            raise ValueError("Reranker scores must be numbers from 0 to 10.")
        try:
            value = float(score)
        except (TypeError, ValueError) as exc:
            raise ValueError("Reranker scores must be numbers from 0 to 10.") from exc
        if not math.isfinite(value) or not 0 <= value <= 10:
            raise ValueError("Reranker scores must be numbers from 0 to 10.")
        parsed.append(value)
    return parsed


def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
    *,
    client: Any | None = None,
    model: str | None = None,
) -> list[RetrievedChunk]:
    """Score candidates with an LLM and return the most relevant chunks."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not chunks:
        return []
    if not query.strip():
        raise ValueError("query must not be empty.")

    if client is None:
        client, configured_model = _get_sumopod_client()
        model = model or configured_model
    elif model is None:
        model = os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")

    candidate_texts = "\n\n".join(
        f"[Candidate {index + 1}]\n{chunk.text}"
        for index, chunk in enumerate(chunks)
    )
    prompt = (
        "Score each candidate's relevance to the query from 0 to 10. "
        "Return a JSON object with a 'scores' array containing exactly one "
        "number per candidate, in the same order.\n"
        f"Query: {query}\nCandidates:\n{candidate_texts}"
    )
    response = client.chat.completions.create(
        model=model,
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "Evaluate relevance and return only valid JSON.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("Reranker returned an empty response.")

    scores = _parse_scores(content, len(chunks))
    ranked = sorted(
        (
            (score, position, replace(chunk, score=round(score / 10, 4)))
            for position, (chunk, score) in enumerate(zip(chunks, scores))
        ),
        key=lambda item: (-item[0], item[1]),
    )
    return [chunk for _, _, chunk in ranked[:top_k]]


def retrieve_and_rerank(
    query: str,
    retriever: Any,
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    """Retrieve a wider candidate set, then return its reranked top-k."""
    if first_pass_k <= 0 or final_k <= 0:
        raise ValueError("first_pass_k and final_k must be greater than zero.")
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rerank candidate chunks with the configured Sumopod LLM."
    )
    parser.add_argument(
        "--query",
        default="How does RAG access external knowledge?",
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    chunks = [
        RetrievedChunk(
            "RAG retrieves relevant source documents at inference time.",
            "rag.md",
            0,
            0.76,
        ),
        RetrievedChunk(
            "Fine-tuning updates a model's weights with task-specific examples.",
            "fine-tuning.md",
            0,
            0.69,
        ),
    ]
    for item in llm_rerank(args.query, chunks, top_k=args.top_k):
        print(f"{item.doc_id} [{item.score:.2f}]: {item.text}")


if __name__ == "__main__":
    main()
