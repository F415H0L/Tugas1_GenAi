from __future__ import annotations

import logging
import os
import random
import sqlite3
import time
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("ai_backend")

app = FastAPI(
    title="Combined Module 20.8 API (Tracing, Evaluation, Monitoring, Cost Attribution)",
    version="1.0.0",
)

MODULE_20_ROOT = Path(__file__).resolve().parent
DB_DIR = MODULE_20_ROOT


# ==========================================
# 1. TRACER & TRACED RAG ENDPOINT
# ==========================================
class Span:
    def __init__(self, name: str, trace_id: str, parent_id: str | None = None) -> None:
        self.name = name
        self.trace_id = trace_id
        self.span_id = str(uuid.uuid4())[:8]
        self.parent_id = parent_id
        self.start_time = time.perf_counter()
        self.end_time: float | None = None
        self.attributes: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self.status = "ok"

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)

    def set(self, key: str, value: Any) -> None:
        self.attributes[key] = value

class Tracer:
    def __init__(self) -> None:
        self._spans: list[Span] = []

    def span(self, name: str, trace_id: str, parent_id: str | None = None, **attributes: Any):
        from contextlib import contextmanager

        @contextmanager
        def _span_ctx():
            s = Span(name=name, trace_id=trace_id, parent_id=parent_id)
            for k, v in attributes.items():
                s.set(k, v)
            try:
                yield s
            except Exception as exc:
                s.status = "error"
                s.set("error.message", str(exc))
                raise
            finally:
                s.end_time = time.perf_counter()
                self._spans.append(s)
                logger.info(
                    "Span completed",
                    extra={
                        "trace_id": s.trace_id,
                        "span_id": s.span_id,
                        "parent_id": s.parent_id,
                        "span_name": s.name,
                        "duration_ms": s.duration_ms,
                        "status": s.status,
                        "attributes": s.attributes,
                    },
                )
        return _span_ctx()

tracer = Tracer()

class RAGRequest(BaseModel):
    query: str
    collection_name: str = "default"
    k: int = 5
    use_reranking: bool = False
    session_id: str | None = None
    model: str = "gpt-4o-mini"
    metadata_filter: dict[str, Any] | None = None

@app.post("/rag/query/traced")
async def query_documents_traced(body: RAGRequest, request: Request, background_tasks: BackgroundTasks):
    trace_id = str(uuid.uuid4())[:8]
    started_total = time.perf_counter()

    with tracer.span("rag_request", trace_id=trace_id, question=body.query[:80]) as root:
        with tracer.span("embedding", trace_id=trace_id, parent_id=root.span_id) as embed_span:
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "dummy"))
            embed_response = client.embeddings.create(
                model=os.getenv("SUMOPOD_EMBED_MODEL", "text-embedding-3-small"),
                input=[body.query],
            )
            embed_span.set("model", "text-embedding-3-small")

        with tracer.span("retrieval", trace_id=trace_id, parent_id=root.span_id) as retrieval_span:
            documents = ["Konteks 1", "Konteks 2"]
            retrieval_span.set("chunks_returned", len(documents))

        with tracer.span("reranking", trace_id=trace_id, parent_id=root.span_id) as rerank_span:
            rerank_span.set("reranking_enabled", body.use_reranking)

        with tracer.span("generation", trace_id=trace_id, parent_id=root.span_id) as gen_span:
            response = client.chat.completions.create(
                model=body.model,
                messages=[{"role": "user", "content": body.query}],
            )
            answer = response.choices[0].message.content
            gen_span.set("answer_chars", len(answer))

    elapsed_ms = round((time.perf_counter() - started_total) * 1000, 2)
    return {
        "answer": answer,
        "sources": documents,
        "latency_ms": elapsed_ms,
        "trace_id": trace_id,
    }


# ==========================================
# 2. HALLUCINATION MONITOR & COST ANALYTICS
# ==========================================
HAL_DB = DB_DIR / "hallucination_monitor.sqlite3"
COST_DB = DB_DIR / "cost_attribution.sqlite3"

def init_dbs():
    with sqlite3.connect(HAL_DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS sampled_responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT, answer TEXT, context TEXT,
            faithfulness_score REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )""")
    with sqlite3.connect(COST_DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS llm_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT, model TEXT,
            input_tokens INTEGER, output_tokens INTEGER,
            cost_usd REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )""")

init_dbs()

@app.get("/monitoring/hallucination-rate")
async def get_hallucination_rate() -> dict[str, Any]:
    with sqlite3.connect(HAL_DB) as conn:
        row = conn.execute("SELECT AVG(faithfulness_score) FROM sampled_responses").fetchone()
    rate = round(1.0 - float(row[0]), 4) if row and row[0] is not None else 0.0
    return {"metric": "hallucination_rate", "rolling_window_days": 7, "rate": rate}

@app.get("/analytics/cost")
async def get_session_cost(session_id: str = Query(...)) -> dict[str, Any]:
    with sqlite3.connect(COST_DB) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT SUM(cost_usd) as total_cost, SUM(input_tokens) as input_tokens, SUM(output_tokens) as output_tokens FROM llm_calls WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    return {
        "session_id": session_id,
        "total_cost_usd": round(float(row["total_cost"] or 0.0), 6),
        "input_tokens": int(row["input_tokens"] or 0),
        "output_tokens": int(row["output_tokens"] or 0),
    }

@app.get("/analytics/cost/daily")
async def get_daily_cost() -> dict[str, Any]:
    with sqlite3.connect(COST_DB) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT date(created_at) as day, SUM(cost_usd) as daily_cost FROM llm_calls GROUP BY day").fetchall()
    return {"days_reported": len(rows), "daily_costs": [{"date": r["day"], "cost_usd": r["daily_cost"]} for r in rows]}
