from __future__ import annotations

import logging
import os
import time

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse

from api_common import SessionResponse
from background_tasks import rate_limit_dep
from models import HealthResponse

router = APIRouter()
logger = logging.getLogger("ai_backend.health")


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    providers = {
        name: client
        for name, client in (
            ("anthropic", getattr(request.app.state, "anthropic", None)),
            ("llm", getattr(request.app.state, "ai_client", None)),
        )
        if client is not None
    }
    checks: dict[str, str] = {}
    if not providers:
        checks["llm"] = "not_configured"
    else:
        for name, client in providers.items():
            list_models = getattr(getattr(client, "models", None), "list", None)
            if not callable(list_models):
                checks[name] = "not_checked"
                continue
            try:
                await list_models()
            except Exception:
                logger.exception("Health check failed for provider %s", name)
                checks[name] = "error"
            else:
                checks[name] = "ok"

    return HealthResponse(
        status="ok" if all(value == "ok" for value in checks.values()) else "degraded",
        uptime_s=round(time.time() - request.app.state.start_time, 1),
        version=os.getenv("APP_VERSION", request.app.version),
        checks=checks,
    )


@router.get("/metrics", response_class=PlainTextResponse)
async def metrics(request: Request) -> str:
    state = request.app.state
    request_count = state.request_count
    request_error_count = state.request_error_count
    average_latency = (
        sum(state.latencies_ms) / len(state.latencies_ms)
        if state.latencies_ms
        else 0.0
    )
    uptime = max(0.0, time.time() - state.start_time)
    tokens_total = state.llm_input_tokens + state.llm_output_tokens

    lines = [
        "# HELP uptime_seconds Time since application startup.",
        "# TYPE uptime_seconds gauge",
        f"uptime_seconds {uptime:.3f}",
        "# HELP requests_total Total handled HTTP requests.",
        "# TYPE requests_total counter",
        f"requests_total {request_count}",
        "# HELP requests_errored Total HTTP requests with error status codes.",
        "# TYPE requests_errored counter",
        f"requests_errored {request_error_count}",
        "# HELP tokens_total Total LLM input and output tokens.",
        "# TYPE tokens_total counter",
        f"tokens_total {tokens_total}",
        "# HELP http_requests_total Number of handled HTTP requests.",
        "# TYPE http_requests_total counter",
        f"http_requests_total {request_count}",
        "# HELP http_request_duration_seconds HTTP request duration in seconds.",
        "# TYPE http_request_duration_seconds histogram",
    ]
    lines.extend(
        f'http_request_duration_seconds_bucket{{le="{bound:g}"}} {count}'
        for bound, count in sorted(state.latency_buckets.items())
    )
    lines.extend(
        [
            f'http_request_duration_seconds_bucket{{le="+Inf"}} {request_count}',
            f"http_request_duration_seconds_sum {state.latency_sum_seconds:.9f}",
            f"http_request_duration_seconds_count {request_count}",
            "# HELP llm_tokens_total LLM tokens recorded by direction.",
            "# TYPE llm_tokens_total counter",
            f'llm_tokens_total{{direction="input"}} {state.llm_input_tokens}',
            f'llm_tokens_total{{direction="output"}} {state.llm_output_tokens}',
            "# HELP module19_documents Indexed documents.",
            "# TYPE module19_documents gauge",
            f"module19_documents {state.documents.document_count}",
            "# HELP module19_chunks Indexed document chunks.",
            "# TYPE module19_chunks gauge",
            f"module19_chunks {state.documents.chunk_count}",
            "# HELP module19_request_latency_ms_average Average request latency in milliseconds.",
            "# TYPE module19_request_latency_ms_average gauge",
            f"module19_request_latency_ms_average {average_latency:.6f}",
            "",
        ]
    )
    return "\n".join(lines)


@router.get(
    "/v1/sessions/{session_id}",
    response_model=SessionResponse,
    dependencies=[Depends(rate_limit_dep)],
)
async def get_session(session_id: str, request: Request) -> SessionResponse:
    if not session_id or len(session_id) > 128:
        raise HTTPException(status_code=422, detail="Invalid session ID.")
    return SessionResponse(
        session_id=session_id,
        messages=request.app.state.conversations.get_messages(session_id),
    )