from __future__ import annotations

import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

log = logging.getLogger("tracer")


@dataclass
class Span:
    name: str
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id: Optional[str] = None
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)

    def set(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def event(self, name: str, **attributes: Any) -> None:
        self.events.append(
            {"name": name, "ts": time.perf_counter(), **attributes}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "name": self.name,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events,
        }


class Tracer:
    def __init__(self) -> None:
        self._spans: list[Span] = []

    @contextmanager
    def span(
        self,
        name: str,
        trace_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        **attributes: Any,
    ) -> Iterator[Span]:
        span = Span(
            name=name,
            trace_id=trace_id or str(uuid.uuid4())[:8],
            parent_id=parent_id,
            attributes=dict(attributes),
        )
        try:
            yield span
        except Exception as exc:
            span.status = "error"
            span.set("error.message", str(exc))
            raise
        finally:
            span.end_time = time.perf_counter()
            self._spans.append(span)
            # "name" is reserved by LogRecord and cannot be passed in extra.
            log.info(
                "Span completed",
                extra={
                    "trace_id": span.trace_id,
                    "span_id": span.span_id,
                    "parent_id": span.parent_id,
                    "span_name": span.name,
                    "duration_ms": span.duration_ms,
                    "status": span.status,
                    "attributes": span.attributes,
                    "events": span.events,
                },
            )

    def get_trace(self, trace_id: str) -> list[Span]:
        return sorted(
            (span for span in self._spans if span.trace_id == trace_id),
            key=lambda span: span.start_time,
        )


tracer = Tracer()


def traced_rag_query(
    question: str,
    retriever: Any,
    generator: Callable[[str, list[Any]], str],
) -> dict[str, str]:
    trace_id = str(uuid.uuid4())[:8]
    with tracer.span(
        "rag_request",
        trace_id=trace_id,
        question=question[:80],
    ) as root:
        with tracer.span(
            "retrieve",
            trace_id=trace_id,
            parent_id=root.span_id,
        ) as retrieval:
            chunks = retriever.retrieve(question, k=5)
            retrieval.set("chunks_returned", len(chunks))
            top_score = (
                chunks[0].get("score", 0.0)
                if isinstance(chunks[0], dict)
                else getattr(chunks[0], "score", 0.0)
            ) if chunks else 0.0
            retrieval.set("top_score", top_score)

        with tracer.span(
            "generate",
            trace_id=trace_id,
            parent_id=root.span_id,
        ) as generation:
            answer = generator(question, chunks)
            generation.set("answer_chars", len(answer))

        root.set("total_chunks", len(chunks))
    return {"answer": answer, "trace_id": trace_id}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    class ExampleRetriever:
        def retrieve(self, question: str, k: int) -> list[dict[str, Any]]:
            return [{"text": "Sample context", "score": 0.95}]

    result = traced_rag_query(
        "What is RAG?",
        ExampleRetriever(),
        lambda question, chunks: f"Answer based on {len(chunks)} chunk(s).",
    )
    print(result)