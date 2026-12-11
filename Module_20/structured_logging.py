from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from fastapi import Request, Response

from observability_common import current_trace, trace_span

logger = logging.getLogger("ai_backend")

_STANDARD_FIELDS = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        trace = current_trace()
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "trace_id": trace.trace_id if trace else None,
            "span_id": trace.span_id if trace else None,
            "parent_span_id": trace.parent_span_id if trace else None,
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_FIELDS and key not in payload:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str | None = None) -> None:
    root = logging.getLogger()
    configured_level = getattr(logging, (level or os.getenv("LOG_LEVEL", "INFO")).upper(), None)
    if not isinstance(configured_level, int):
        raise ValueError(f"Unknown logging level: {level!r}.")

    handler = next(
        (
            candidate
            for candidate in root.handlers
            if isinstance(candidate.formatter, JSONFormatter)
        ),
        None,
    )
    if handler is None:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
        root.handlers.clear()
        root.addHandler(handler)
    root.setLevel(configured_level)


async def log_requests(
    request: Request,
    call_next: Callable[[Request], Any],
) -> Response:
    request_id = (
        request.headers.get("X-Request-ID")
        or getattr(request.state, "request_id", None)
        or uuid.uuid4().hex[:8]
    )
    request.state.request_id = request_id
    started = time.perf_counter()
    extra = {
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
    }

    with trace_span("http.request", logger):
        logger.info("Request started", extra=extra)
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "Request failed",
                extra={
                    **extra,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            raise

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "Request completed",
            extra={
                **extra,
                "status_code": response.status_code,
                "latency_ms": elapsed_ms,
            },
        )
    response.headers.setdefault("X-Request-ID", request_id)
    return response
