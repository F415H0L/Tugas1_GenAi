from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

MODULE_20_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_PATH = MODULE_20_ROOT / "20.4" / "1. LLM-as-Judge Evaluation.py"
_evaluator_spec = importlib.util.spec_from_file_location(
    "module20_llm_judge_evaluator",
    EVALUATOR_PATH,
)
if _evaluator_spec is None or _evaluator_spec.loader is None:
    raise ImportError(f"Unable to load evaluation module from {EVALUATOR_PATH}.")
_evaluator = importlib.util.module_from_spec(_evaluator_spec)
sys.modules[_evaluator_spec.name] = _evaluator
_evaluator_spec.loader.exec_module(_evaluator)
RAGEvalCase = _evaluator.RAGEvalCase
run_eval_suite = _evaluator.run_eval_suite


@dataclass(frozen=True)
class RegressionTestCase:
    id: str
    input: dict[str, Any]
    expected: dict[str, Any]
    eval_fns: list[str]


class RegressionSuite:
    """Compare evaluation scores with a saved baseline."""

    def __init__(self, baseline_path: str | Path | None = None) -> None:
        self.baseline_path = (
            Path(baseline_path)
            if baseline_path is not None
            else MODULE_20_ROOT / "20.4" / "baseline.json"
        )
        self._baseline = self._load_baseline()

    def _load_baseline(self) -> dict[str, Any]:
        if not self.baseline_path.exists():
            return {}
        try:
            data = json.loads(self.baseline_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid baseline JSON: {self.baseline_path}.") from exc
        if not isinstance(data, dict):
            raise ValueError("Baseline must be a JSON object.")
        if isinstance(data.get("summary"), dict):
            baseline = data
            summary = baseline["summary"]
        elif all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in data.values()
        ):
            baseline = {"summary": data}
            summary = baseline["summary"]
        else:
            raise ValueError(
                "Baseline must contain numeric scores or a summary object."
            )
        if "relevance" in summary and "answer_relevance" not in summary:
            summary["answer_relevance"] = summary["relevance"]
        return baseline

    def save_baseline(self, results: dict[str, Any]) -> None:
        summary = results.get("summary", results)
        if not isinstance(summary, dict):
            raise ValueError("Evaluation results must contain a numeric summary.")
        normalized: dict[str, float] = {}
        for metric, value in summary.items():
            if metric == "n":
                continue
            _validate_score(metric, value)
            normalized[metric] = float(value)
        if "relevance" in normalized:
            normalized.setdefault("answer_relevance", normalized.pop("relevance"))
        if not normalized:
            raise ValueError("Cannot save an empty evaluation baseline.")

        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline = {"summary": normalized}
        self.baseline_path.write_text(
            json.dumps(baseline, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self._baseline = baseline

    def compare_to_baseline(
        self,
        current: dict[str, Any],
        threshold: float = 0.05,
    ) -> list[dict[str, float | str]]:
        """Return metrics that fell more than threshold below their baseline."""
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between zero and one.")
        baseline_summary = self._baseline.get("summary", {})
        current_summary = current.get("summary", {})
        if not baseline_summary:
            raise ValueError(
                f"No baseline scores found in {self.baseline_path}; save a baseline first."
            )
        if not isinstance(current_summary, dict):
            raise ValueError("Current evaluation results must contain a summary object.")

        regressions: list[dict[str, float | str]] = []
        compared = 0
        for metric, current_score in current_summary.items():
            if metric == "n":
                continue
            baseline_score = baseline_summary.get(metric)
            if baseline_score is None:
                continue
            _validate_score(metric, baseline_score)
            _validate_score(metric, current_score)
            compared += 1
            drop = baseline_score - current_score
            if drop > threshold:
                regressions.append(
                    {
                        "metric": metric,
                        "baseline": float(baseline_score),
                        "current": float(current_score),
                        "drop": round(drop, 4),
                    }
                )
        if compared == 0:
            raise ValueError("No matching metrics were found in the baseline.")
        return regressions


def _validate_score(metric: str, score: Any) -> None:
    if (
        not isinstance(score, (int, float))
        or isinstance(score, bool)
        or not math.isfinite(score)
        or not 0.0 <= score <= 1.0
    ):
        raise ValueError(f"Score for {metric} must be between 0 and 1.")


def _case_fields(
    test_case: dict[str, Any] | RegressionTestCase,
) -> tuple[str, str, str, str | None]:
    if isinstance(test_case, RegressionTestCase):
        question = test_case.input.get("question")
        context = test_case.input.get("context", "")
        ground_truth = test_case.expected.get("ground_truth", "")
        case_id = test_case.id
    else:
        question = test_case.get("question")
        context = test_case.get("context", "")
        ground_truth = test_case.get("ground_truth", "")
        case_id = test_case.get("id")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Each regression case needs a non-empty question.")
    if not isinstance(context, str) or not isinstance(ground_truth, str):
        raise ValueError("Regression context and ground_truth must be strings.")
    if case_id is not None and not isinstance(case_id, str):
        raise ValueError("Regression case id must be a string.")
    return question, context, ground_truth, case_id


def run_regression_check(
    pipeline_fn: Callable[[str], dict[str, Any]],
    test_cases: list[dict[str, Any] | RegressionTestCase],
    suite: RegressionSuite,
    threshold: float = 0.05,
    client: Any | None = None,
) -> bool:
    """Run the pipeline, evaluate its answers, and compare them to the baseline."""
    if not test_cases:
        raise ValueError("At least one regression test case is required.")

    eval_cases = []
    for test_case in test_cases:
        question, fallback_context, ground_truth, case_id = _case_fields(test_case)
        result = pipeline_fn(question)
        if not isinstance(result, dict):
            raise ValueError("Pipeline must return a response object.")
        answer = result.get("answer")
        if not isinstance(answer, str):
            raise ValueError("Pipeline response must contain an answer string.")
        sources = result.get("sources", [])
        if not isinstance(sources, list):
            raise ValueError("Pipeline response sources must be a list.")
        source_texts = []
        for source in sources:
            if not isinstance(source, dict) or not isinstance(source.get("text"), str):
                raise ValueError("Each pipeline source must contain text.")
            source_texts.append(source["text"])
        context = "\n\n".join(source_texts) or fallback_context
        eval_cases.append(
            RAGEvalCase(
                case_id=case_id,
                question=question,
                context=context,
                answer=answer,
                ground_truth=ground_truth,
            )
        )

    current_results = run_eval_suite(eval_cases, client=client)
    regressions = suite.compare_to_baseline(current_results, threshold=threshold)
    if regressions:
        print("REGRESSIONS DETECTED:")
        for regression in regressions:
            print(
                f"{regression['metric']}: "
                f"{regression['baseline']:.3f} -> {regression['current']:.3f} "
                f"(drop: {regression['drop']:.3f})"
            )
        return False

    print(f"No regressions. Scores: {current_results['summary']}")
    return True
