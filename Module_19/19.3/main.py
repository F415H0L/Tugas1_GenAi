from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger("ai_backend")

MODULE_ROOT = Path(__file__).resolve().parents[1]
MODULE_20_ROOT = MODULE_ROOT.parent / "Module_20"
for section_path in (
    *(MODULE_ROOT / section for section in ("19.4", "19.5", "19.6", "19.7", "19.8")),
    MODULE_20_ROOT,
    MODULE_20_ROOT / "20.2",
):
    section_path = str(section_path)
    if section_path not in sys.path:
        sys.path.insert(0, section_path)
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from chat import router as chat_router  # noqa: E402
from ops_routes import router as ops_router  # noqa: E402
from rag import router as rag_router  # noqa: E402
from api_common import DocumentIndex, create_ai_client  # noqa: E402
from background_tasks import RateLimiter  # noqa: E402
from conversation_store import ConversationStore  # noqa: E402
from structured_logging import configure_logging, log_requests  # noqa: E402

configure_logging()

def create_app(client_factory: Callable[[], Any | None] = create_ai_client) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ai_client = client_factory()
        app.state.openai = app.state.ai_client
        app.state.anthropic = None
        use_configured_providers = client_factory is create_ai_client
        if (
            use_configured_providers
            and app.state.ai_client is None
            and os.getenv("OPENAI_API_KEY")
        ):
            from openai import AsyncOpenAI

            app.state.openai = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
            app.state.ai_client = app.state.openai
        if use_configured_providers and os.getenv("ANTHROPIC_API_KEY"):
            try:
                from anthropic import AsyncAnthropic
            except ImportError as exc:
                raise RuntimeError(
                    "Install Module 19 dependencies to enable the Anthropic client."
                ) from exc
            app.state.anthropic = AsyncAnthropic(
                api_key=os.environ["ANTHROPIC_API_KEY"]
            )
        app.state.start_time = time.time()
        log.info("Application started")
        app.state.documents = DocumentIndex()
        app.state.limiter = RateLimiter(
            requests_per_minute=int(os.getenv("MODULE19_RATE_LIMIT", "60")),
        )
        app.state.request_count = 0
        app.state.request_error_count = 0
        app.state.latencies_ms = []
        app.state.latency_sum_seconds = 0.0
        bounds = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
        app.state.latency_buckets = {bound: 0 for bound in bounds}
        app.state.llm_input_tokens = 0
        app.state.llm_output_tokens = 0
        app.state.conversations = ConversationStore(
            Path(
                os.getenv(
                    "MODULE19_CONVERSATION_DB",
                    MODULE_ROOT / "conversations.sqlite3",
                )
            )
        )
        yield
        closed_clients: set[int] = set()
        for client in (app.state.anthropic, app.state.openai):
            if client is None or id(client) in closed_clients:
                continue
            closed_clients.add(id(client))
            close = getattr(client, "close", None)
            if close is not None:
                result = close()
                if asyncio.iscoroutine(result):
                    await result
        log.info("Application shut down cleanly")

    app = FastAPI(
        title="GenAI Backend API",
        version="1.0.0",
        description="Production API for LLM-powered features",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )
    origins = [
        origin.strip()
        for origin in os.getenv(
            "ALLOWED_ORIGINS",
            os.getenv("MODULE19_ALLOWED_ORIGINS", "http://localhost:8501"),
        ).split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-API-Key",
            "X-Request-ID",
        ],
    )

    @app.middleware("http")
    async def trace_request(request: Request, call_next: Callable[..., Any]) -> Any:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if hasattr(request.app.state, "request_count"):
            request.app.state.request_count += 1
            if response.status_code >= 400:
                request.app.state.request_error_count += 1
            elapsed_seconds = elapsed_ms / 1000
            request.app.state.latency_sum_seconds += elapsed_seconds
            for bound in request.app.state.latency_buckets:
                if elapsed_seconds <= bound:
                    request.app.state.latency_buckets[bound] += 1
            request.app.state.latencies_ms.append(elapsed_ms)
            request.app.state.latencies_ms[:] = request.app.state.latencies_ms[-1000:]
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = f"{elapsed_ms / 1000:.6f}"
        response.headers["X-Process-Time-Ms"] = str(round(elapsed_ms, 2))
        return response

    app.middleware("http")(log_requests)

    @app.exception_handler(Exception)
    async def global_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        log.error(
            "Unhandled exception",
            exc_info=(type(exc), exc, exc.__traceback__),
            extra={"path": request.url.path},
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "detail": "An unexpected error occurred.",
            },
        )

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs", status_code=307)

    app.include_router(chat_router, prefix="/v1", tags=["chat"])
    app.include_router(rag_router, prefix="/v1", tags=["rag"])
    app.include_router(ops_router, tags=["ops"])
    return app


app = create_app()
