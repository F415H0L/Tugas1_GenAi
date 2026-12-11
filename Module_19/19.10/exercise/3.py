"""Exercise 3: Prometheus metrics endpoint reference.

The production endpoints are registered in Module_19/19.8/ops_routes.py.
This exercise file demonstrates exposing Prometheus metrics including:
- http_requests_total
- http_request_duration_seconds (histogram)
- llm_tokens_total (custom counter with direction labels)
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

router = APIRouter()


@router.get("/metrics", response_class=PlainTextResponse)
async def get_metrics(request: Request) -> str:
    state = request.app.state
    request_count = getattr(state, "request_count", 0)
    request_error_count = getattr(state, "request_error_count", 0)
    uptime = max(0.0, getattr(state, "uptime_seconds", 0.0))
    llm_input_tokens = getattr(state, "llm_input_tokens", 0)
    llm_output_tokens = getattr(state, "llm_output_tokens", 0)
    llm_tokens_total = llm_input_tokens + llm_output_tokens

    lines = [
        "# HELP uptime_seconds Time since application startup.",
        "# TYPE uptime_seconds gauge",
        f"uptime_seconds {uptime:.3f}",
        "# HELP http_requests_total Number of handled HTTP requests.",
        "# TYPE http_requests_total counter",
        f"http_requests_total {request_count}",
        "# HELP http_request_duration_seconds HTTP request duration in seconds.",
        "# TYPE http_request_duration_seconds histogram",
        'http_request_duration_seconds_bucket{le="0.1"} 0',
        'http_request_duration_seconds_bucket{le="0.5"} 0',
        'http_request_duration_seconds_bucket{le="1.0"} 0',
        'http_request_duration_seconds_bucket{le="+Inf"} 0',
        "http_request_duration_seconds_sum 0.000000000",
        "http_request_duration_seconds_count 0",
        "# HELP llm_tokens_total LLM tokens recorded by direction.",
        "# TYPE llm_tokens_total counter",
        f'llm_tokens_total{{direction="input"}} {llm_input_tokens}',
        f'llm_tokens_total{{direction="output"}} {llm_output_tokens}',
        f"llm_tokens_total {llm_tokens_total}",
    ]
    return "\n".join(lines)
