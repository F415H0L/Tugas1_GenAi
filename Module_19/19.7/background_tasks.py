from __future__ import annotations

import asyncio
import hmac
import os
import sqlite3
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

MODULE_ROOT = Path(__file__).resolve().parents[1]
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _database_path() -> Path:
    return Path(os.getenv("MODULE19_USAGE_DB", MODULE_ROOT / "usage.sqlite3"))


def log_to_db(
    session_id: str | None,
    query: str,
    response: str,
    tokens: int,
    latency_ms: float,
) -> None:
    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS logs (
                session_id TEXT,
                query TEXT NOT NULL,
                response TEXT NOT NULL,
                tokens INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                ts REAL NOT NULL
            )"""
        )
        connection.execute(
            "INSERT INTO logs VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, query, response[:500], tokens, latency_ms, time.time()),
        )


def save_usage(
    request_id: str,
    endpoint: str,
    elapsed_ms: float,
    session_id: str | None = None,
    query: str = "",
    response: str = "",
    tokens: int = 0,
) -> None:
    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS api_usage (
                request_id TEXT PRIMARY KEY,
                endpoint TEXT NOT NULL,
                elapsed_ms REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        connection.execute(
            "INSERT INTO api_usage (request_id, endpoint, elapsed_ms) VALUES (?, ?, ?)",
            (request_id, endpoint, elapsed_ms),
        )
    if query or response:
        log_to_db(session_id or request_id, query, response, tokens, elapsed_ms)


def token_counts(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    return (
        max(0, int(getattr(usage, "prompt_tokens", 0) or 0)),
        max(0, int(getattr(usage, "completion_tokens", 0) or 0)),
    )


def record_tokens(request: Request, input_tokens: int, output_tokens: int) -> None:
    request.app.state.llm_input_tokens += input_tokens
    request.app.state.llm_output_tokens += output_tokens


class RateLimiter:
    def __init__(self, requests_per_minute: int = 60) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be greater than zero.")
        self.rpm = requests_per_minute
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> None:
        async with self._lock:
            now = time.monotonic()
            cutoff = now - 60.0
            events = self._buckets[key]
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.rpm:
                retry_in = max(0.1, round(60.0 - (now - events[0]), 1))
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded. Retry after {retry_in}s.",
                    headers={"Retry-After": str(retry_in)},
                )
            events.append(now)


async def authenticate_request(
    request: Request,
    api_key: str | None = Security(api_key_header),
) -> str | None:
    valid_keys = {
        key.strip()
        for key in os.getenv("API_KEYS", "").split(",")
        if key.strip()
    }
    configured_key = os.getenv("MODULE19_API_KEY")
    if configured_key:
        valid_keys.add(configured_key)

    authorization = request.headers.get("Authorization", "")
    scheme, _, bearer_token = authorization.partition(" ")
    supplied_key = api_key or (bearer_token if scheme.lower() == "bearer" else "")
    if valid_keys and not any(
        hmac.compare_digest(supplied_key, key) for key in valid_keys
    ):
        raise HTTPException(status_code=401, detail="A valid API key is required.")
    return supplied_key if valid_keys else None


async def rate_limit_dep(
    request: Request,
    api_key: str | None = Depends(authenticate_request),
) -> str | None:
    limiter = getattr(request.app.state, "limiter", None)
    if limiter is not None:
        client_key = api_key or (
            request.client.host if request.client else "unknown"
        )
        await limiter.check(client_key)
    return api_key


def get_client(request: Request) -> Any:
    client = getattr(request.app.state, "ai_client", None)
    if client is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model access is not configured. Set SUMOPOD_API_KEY "
                "or OPENAI_API_KEY to enable chat."
            ),
        )
    return client
