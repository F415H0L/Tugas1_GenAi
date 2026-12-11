from __future__ import annotations

import contextvars
import json
import logging
import math
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Iterator, Mapping


@dataclass(frozen=True)
class TraceContext:
    trace_id: str
    span_id: str
    parent_span_id: str | None = None


_current_trace: contextvars.ContextVar[TraceContext | None] = contextvars.ContextVar(
    "module20_trace_context", default=None
)


def current_trace() -> TraceContext | None:
    return _current_trace.get()


@contextmanager
def trace_span(name: str, logger: logging.Logger | None = None) -> Iterator[TraceContext]:
    parent = current_trace()
    trace = TraceContext(
        trace_id=parent.trace_id if parent else uuid.uuid4().hex,
        span_id=uuid.uuid4().hex[:16],
        parent_span_id=parent.span_id if parent else None,
    )
    token = _current_trace.set(trace)
    started = time.perf_counter()
    if logger:
        logger.info("span_started", extra={"span_name": name})
    try:
        yield trace
    except Exception:
        if logger:
            logger.exception(
                "span_failed",
                extra={
                    "span_name": name,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                },
            )
        raise
    else:
        if logger:
            logger.info(
                "span_finished",
                extra={
                    "span_name": name,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                },
            )
    finally:
        _current_trace.reset(token)


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        trace = current_trace()
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": trace.trace_id if trace else None,
            "span_id": trace.span_id if trace else None,
            "parent_span_id": trace.parent_span_id if trace else None,
        }
        for key in ("span_name", "duration_ms", "evaluation_id", "scores"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


SCORE_NAMES = ("faithfulness", "relevance", "hallucination", "conciseness")
HIGHER_IS_BETTER = {"faithfulness", "relevance", "conciseness"}


@dataclass(frozen=True)
class EvaluationScores:
    faithfulness: float
    relevance: float
    hallucination: float
    conciseness: float

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a finite score between 0 and 1.")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def parse_judge_scores(payload: str | Mapping[str, Any]) -> EvaluationScores:
    try:
        data = json.loads(payload) if isinstance(payload, str) else dict(payload)
        scores = {name: float(data[name]) for name in SCORE_NAMES}
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Judge response must contain four numeric score fields.") from exc
    return EvaluationScores(**scores)


def evaluate_with_judge(
    client: Any,
    model: str,
    question: str,
    answer: str,
    context: str,
) -> EvaluationScores:
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Evaluate the answer against the context and question. "
                    "Return JSON with numeric scores from 0 to 1 for faithfulness "
                    "(supported by context), relevance (answers question), "
                    "hallucination (unsupported claims), and conciseness "
                    "(appropriately brief)."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\nContext:\n{context}\n\n"
                    f"Answer:\n{answer}"
                ),
            },
        ],
    )
    content = response.choices[0].message.content
    if not isinstance(content, str):
        raise ValueError("Judge returned no JSON content.")
    return parse_judge_scores(content)


def compare_to_baseline(
    baseline: Mapping[str, float],
    current: Mapping[str, float],
    max_regression: float = 0.05,
) -> dict[str, float]:
    if not 0.0 <= max_regression <= 1.0:
        raise ValueError("max_regression must be between zero and one.")
    if set(baseline) != set(current) or not baseline:
        raise ValueError("Baseline and current metrics must have matching, non-empty keys.")
    regressions: dict[str, float] = {}
    for metric, old_score in baseline.items():
        new_score = current[metric]
        if (
            not math.isfinite(old_score)
            or not math.isfinite(new_score)
            or not 0.0 <= old_score <= 1.0
            or not 0.0 <= new_score <= 1.0
        ):
            raise ValueError(f"Scores for {metric} must be finite values between 0 and 1.")
        drop = (
            old_score - new_score
            if metric in HIGHER_IS_BETTER
            else new_score - old_score
        )
        if drop > max_regression:
            regressions[metric] = round(drop, 12)
    return regressions
