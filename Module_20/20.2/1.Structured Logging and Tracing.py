from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from fastapi import Request, Response

MODULE_20_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_20_ROOT))

from observability_common import current_trace, trace_span  # noqa: E402

log = logging.getLogger("ai_backend")
_STANDARD_FIELDS = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JSONFormatter(logging.Formatter):
    """Format each log record as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        trace = current_trace()
        base: dict[str, Any] = {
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
            if key not in _STANDARD_FIELDS and key not in base:
                base[key] = value
        if record.exc_info:
            base["exception"] = self.formatException(record.exc_info)
        return json.dumps(base, ensure_ascii=False, default=str)


def configure_logging(level: str | None = None) -> None:
    root = logging.getLogger()
    level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    configured_level = getattr(logging, level_name, None)
    if not isinstance(configured_level, int):
        raise ValueError(f"Unknown logging level: {level_name!r}.")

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
        or str(uuid.uuid4())[:8]
    )
    request.state.request_id = request_id
    started = time.perf_counter()
    request_fields = {
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
    }

    with trace_span("http.request", log):
        log.info("Request started", extra=request_fields)
        try:
            response = await call_next(request)
        except Exception:
            log.exception(
                "Request failed",
                extra={
                    **request_fields,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            raise

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        log.info(
            "Request completed",
            extra={
                **request_fields,
                "status_code": response.status_code,
                "latency_ms": elapsed_ms,
            },
        )
    response.headers.setdefault("X-Request-ID", request_id)
    return response


if __name__ == "__main__":
    configure_logging(os.getenv("LOG_LEVEL", "INFO"))
    with trace_span("structured_logging_demo", log):
        log.info(
            "Structured logging is ready",
            extra={"request_id": "demo-001"},
        )
