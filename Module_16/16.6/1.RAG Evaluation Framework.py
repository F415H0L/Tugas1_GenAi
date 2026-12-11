import json
import math
import os
from dataclasses import dataclass
from typing import Any


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float
    answer_relevance: float
    context_recall: float


_evaluation_client: Any | None = None


def _get_evaluation_client() -> tuple[Any, str]:
    global _evaluation_client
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

    if _evaluation_client is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install dependencies with: pip install openai") from exc
        base_url = (
            os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
            if sumopod_key
            else None
        )
        _evaluation_client = OpenAI(api_key=api_key, base_url=base_url)

    model = (
        os.getenv("SUMOPOD_EVAL_MODEL")
        or os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
        if sumopod_key
        else os.getenv("OPENAI_EVAL_MODEL", "gpt-4o-mini")
    )
    return _evaluation_client, model


def _score_with_judge(
    system_prompt: str,
    user_prompt: str,
    client: Any | None,
    model: str | None,
) -> float:
    if client is None:
        client, configured_model = _get_evaluation_client()
        model = model or configured_model
    else:
        model = (
            model
            or os.getenv("SUMOPOD_EVAL_MODEL")
            or os.getenv("OPENAI_EVAL_MODEL")
            or os.getenv("SUMOPOD_LLM_MODEL")
            or "gpt-4o-mini"
        )

    last_error: ValueError | None = None
    for attempt in range(2):
        response = client.chat.completions.create(
            model=model,
            max_tokens=256,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"{system_prompt} Output exactly one compact JSON object, "
                        "with no markdown. Keep reason to at most 15 words."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
        )
        if not response.choices:
            last_error = ValueError("The evaluation model returned no choices.")
            continue

        message = response.choices[0].message
        refusal = getattr(message, "refusal", None)
        if refusal:
            raise RuntimeError(f"The evaluation model refused to score: {refusal}")
        content = message.content
        if isinstance(content, list):
            content = "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else getattr(item, "text", "")
                for item in content
            )
        if not isinstance(content, str) or not content.strip():
            last_error = ValueError("The evaluation model returned an empty response.")
            continue

        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue

        score = data.get("score") if isinstance(data, dict) else None
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0.0 <= score <= 1.0
        ):
            last_error = ValueError(
                "The evaluation score must be a number between 0 and 1."
            )
            continue
        return float(score)

    raise ValueError(
        "The evaluation model returned an invalid score response after 2 attempts."
    ) from last_error


def evaluate_faithfulness(
    answer: str,
    context: str,
    client: Any | None = None,
    model: str | None = None,
) -> float:
    """Score whether the answer's claims are grounded in the context."""
    return _score_with_judge(
        (
            "Score how faithfully the answer is grounded in the context. "
            "Return JSON with score (a number from 0.0 to 1.0) and reason "
            "(one sentence)."
        ),
        f"Context:\n{context}\n\nAnswer:\n{answer}",
        client,
        model,
    )


def evaluate_answer_relevance(
    question: str,
    answer: str,
    client: Any | None = None,
    model: str | None = None,
) -> float:
    """Score how well the answer addresses the question."""
    return _score_with_judge(
        (
            "Score how well the answer addresses the question. Return JSON "
            "with score (a number from 0.0 to 1.0) and reason (one sentence)."
        ),
        f"Question: {question}\n\nAnswer: {answer}",
        client,
        model,
    )


def evaluate_context_recall(
    context: str,
    ground_truth: str,
    client: Any | None = None,
    model: str | None = None,
) -> float:
    """Score how much of the ground-truth information is in the context."""
    return _score_with_judge(
        (
            "Score how much of the ground-truth information is present in the "
            "context. Return JSON with score (a number from 0.0 to 1.0) and "
            "reason (one sentence)."
        ),
        f"Ground truth:\n{ground_truth}\n\nContext:\n{context}",
        client,
        model,
    )


def _context_from_output(output: dict[str, Any]) -> str:
    context = output.get("context")
    if isinstance(context, str):
        return context

    sources = output.get("sources")
    source_texts = [
        source["text"]
        for source in sources or []
        if isinstance(source, dict) and isinstance(source.get("text"), str)
    ]
    if source_texts:
        return "\n\n".join(source_texts)
    raise ValueError(
        "Pipeline output must include the retrieved context text; document IDs "
        "alone cannot be used for RAG evaluation."
    )


def run_rag_eval(
    test_cases: list[dict[str, str]],
    pipeline: Any,
    client: Any | None = None,
    model: str | None = None,
) -> list[RAGEvalResult]:
    """Evaluate a pipeline on cases with question and ground_truth fields."""
    if not test_cases:
        raise ValueError("test_cases must not be empty.")
    if not callable(getattr(pipeline, "query", None)):
        raise TypeError("pipeline must provide a query(question) method.")

    results = []
    for index, case in enumerate(test_cases):
        question = case.get("question")
        ground_truth = case.get("ground_truth")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Test case {index} must have a non-empty question.")
        if not isinstance(ground_truth, str) or not ground_truth.strip():
            raise ValueError(f"Test case {index} must have a non-empty ground_truth.")

        output = pipeline.query(question)
        if not isinstance(output, dict):
            raise TypeError("pipeline.query must return a dictionary.")
        answer = output.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Pipeline returned no answer for test case {index}.")
        context = _context_from_output(output)

        results.append(
            RAGEvalResult(
                question=question,
                answer=answer,
                context=context,
                ground_truth=ground_truth,
                faithfulness=evaluate_faithfulness(
                    answer,
                    context,
                    client=client,
                    model=model,
                ),
                answer_relevance=evaluate_answer_relevance(
                    question,
                    answer,
                    client=client,
                    model=model,
                ),
                context_recall=evaluate_context_recall(
                    context,
                    ground_truth,
                    client=client,
                    model=model,
                ),
            )
        )
    return results


def print_eval_report(results: list[RAGEvalResult]) -> None:
    if not results:
        raise ValueError("results must not be empty.")

    print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ("faithfulness", "answer_relevance", "context_recall"):
        scores = [getattr(result, metric) for result in results]
        print(
            f"{metric:<22}{sum(scores) / len(scores):>8.3f}"
            f"{min(scores):>8.3f}{max(scores):>8.3f}"
        )
    print(f"\nTotal evaluated: {len(results)} questions")