from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODULE_20_ROOT = Path(__file__).resolve().parents[1]
JUDGE_MODEL = os.getenv("MODULE20_JUDGE_MODEL", "gpt-4o")
PASSING_SCORE = 0.7
_client: OpenAI | None = None


@dataclass(frozen=True)
class EvalScore:
    score: float
    reasoning: str
    passed: bool
    hallucinated_claims: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not math.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be a finite value between 0 and 1.")


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("SUMOPOD_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set SUMOPOD_API_KEY or OPENAI_API_KEY to run LLM evaluations."
            )
        client_options: dict[str, Any] = {"api_key": api_key}
        base_url = os.getenv("SUMOPOD_BASE_URL")
        if base_url:
            client_options["base_url"] = base_url
        _client = OpenAI(**client_options)
    return _client


def judge(system: str, user: str, client: Any | None = None) -> EvalScore:
    """Call the judge model and validate its structured score response."""
    judge_client = client if client is not None else _get_client()
    response = judge_client.chat.completions.create(
        model=JUDGE_MODEL,
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    content = response.choices[0].message.content
    if not isinstance(content, str):
        raise ValueError("Judge returned no JSON content.")
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Judge returned invalid JSON.") from exc
    if not isinstance(data, dict):
        raise ValueError("Judge response must be a JSON object.")

    raw_score = data.get("score")
    if isinstance(raw_score, bool):
        raise ValueError("Judge response must contain a numeric score.")
    try:
        score = float(raw_score)
    except (TypeError, ValueError) as exc:
        raise ValueError("Judge response must contain a numeric score.") from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("Judge score must be between 0 and 1.")

    reasoning = data.get("reasoning", "")
    if not isinstance(reasoning, str):
        raise ValueError("Judge reasoning must be a string.")
    claims = data.get("hallucinated_claims", [])
    if not isinstance(claims, list) or not all(
        isinstance(claim, str) for claim in claims
    ):
        raise ValueError("hallucinated_claims must be a list of strings.")

    return EvalScore(
        score=score,
        reasoning=reasoning,
        passed=score >= PASSING_SCORE,
        hallucinated_claims=claims,
    )


def eval_faithfulness(
    answer: str,
    context: str,
    client: Any | None = None,
) -> EvalScore:
    """Check that every answer claim is supported by the context."""
    return judge(
        system=(
            "Score whether the answer is fully grounded in the context. "
            "1.0 means every claim is supported. 0.0 means it contradicts "
            "or ignores the context. Return JSON with numeric score and a "
            "one-sentence reasoning."
        ),
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
        client=client,
    )


def eval_answer_relevance(
    question: str,
    answer: str,
    client: Any | None = None,
) -> EvalScore:
    """Check whether the answer directly and completely addresses the question."""
    return judge(
        system=(
            "Score how well the answer addresses the question. "
            "1.0 means it completely and directly answers. 0.0 means it is "
            "irrelevant or evasive. Return JSON with numeric score and a "
            "one-sentence reasoning."
        ),
        user=f"Question:\n{question}\n\nAnswer:\n{answer}",
        client=client,
    )


def eval_hallucination(
    answer: str,
    context: str,
    client: Any | None = None,
) -> EvalScore:
    """Score unsupported claims; 1.0 means no hallucination was detected."""
    return judge(
        system=(
            "Check whether the answer introduces facts not present in the context. "
            "1.0 means no hallucination was detected. 0.0 means clear "
            "hallucinations were found. Return JSON with numeric score, "
            "one-sentence reasoning, and hallucinated_claims as a list of strings."
        ),
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
        client=client,
    )


def eval_conciseness(
    question: str,
    answer: str,
    ideal_words: int = 100,
    client: Any | None = None,
) -> EvalScore:
    """Blend the judge's conciseness score with an answer-length heuristic."""
    if ideal_words <= 0:
        raise ValueError("ideal_words must be greater than zero.")
    word_count = len(answer.split())
    ratio = min(ideal_words / max(word_count, 1), 1.0)
    llm_score = judge(
        system=(
            f"Score the answer's conciseness for the question. "
            f"Ideal length is around {ideal_words} words. "
            "1.0 means perfectly concise. 0.0 means extremely verbose or padded. "
            "Return JSON with numeric score and a one-sentence reasoning."
        ),
        user=f"Question:\n{question}\n\nAnswer ({word_count} words):\n{answer}",
        client=client,
    )
    combined = 0.5 * llm_score.score + 0.5 * ratio
    return EvalScore(
        score=round(combined, 3),
        reasoning=llm_score.reasoning,
        passed=combined >= PASSING_SCORE,
    )


@dataclass(frozen=True)
class RAGEvalCase:
    question: str
    context: str
    answer: str
    ground_truth: str
    case_id: str | None = None


def run_eval_suite(
    cases: list[RAGEvalCase],
    client: Any | None = None,
) -> dict[str, Any]:
    if not cases:
        raise ValueError("At least one evaluation case is required.")

    results: list[dict[str, Any]] = []
    for case in cases:
        faithfulness = eval_faithfulness(case.answer, case.context, client)
        relevance = eval_answer_relevance(case.question, case.answer, client)
        hallucination = eval_hallucination(case.answer, case.context, client)
        results.append(
            {
                "id": case.case_id,
                "question": case.question,
                "faithfulness": faithfulness.score,
                "answer_relevance": relevance.score,
                "hallucination": hallucination.score,
            }
        )

    metric_names = ("faithfulness", "answer_relevance", "hallucination")
    summary = {
        metric: round(
            sum(result[metric] for result in results) / len(results),
            4,
        )
        for metric in metric_names
    }
    summary["n"] = len(results)
    return {"summary": summary, "results": results}


def load_eval_cases(path: Path) -> list[RAGEvalCase]:
    cases: list[RAGEvalCase] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("Each evaluation case must be a JSON object.")
                if not all(
                    isinstance(row.get(name), str)
                    for name in ("question", "context", "answer")
                ):
                    raise TypeError(
                        "Each evaluation case needs question, context, and answer text."
                    )
                case_id = row.get("id")
                if case_id is not None and not isinstance(case_id, str):
                    raise TypeError("Evaluation case id must be a string.")
                cases.append(
                    RAGEvalCase(
                        case_id=case_id,
                        question=row["question"],
                        context=row["context"],
                        answer=row["answer"],
                        ground_truth=row.get("ground_truth", ""),
                    )
                )
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"Invalid evaluation case on line {line_number}."
                ) from exc
    if not cases:
        raise ValueError(f"No evaluation cases found in {path}.")
    return cases


def main() -> None:
    cases_path = MODULE_20_ROOT / "20.3" / "evaluation_cases.jsonl"
    output_path = Path(
        os.getenv("MODULE20_EVALUATIONS", MODULE_20_ROOT / "evaluations.jsonl")
    )
    result = run_eval_suite(load_eval_cases(cases_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for case_result in result["results"]:
            file.write(json.dumps(case_result, ensure_ascii=False) + "\n")
        file.write(
            json.dumps({"summary": result["summary"]}, ensure_ascii=False) + "\n"
        )
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
