from __future__ import annotations

import sqlite3
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request, HTTPException, Query

MODULE_20_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_20_ROOT))

router = APIRouter()
DB_PATH = MODULE_20_ROOT / "cost_attribution.sqlite3"

# Pricing per 1K tokens (approximate standard rates)
MODEL_PRICING = {
    "gpt-4o": {"input": 0.0025, "output": 0.01},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "claude-3-5-sonnet": {"input": 0.003, "output": 0.015},
    "text-embedding-3-small": {"input": 0.00002, "output": 0.0},
}


def init_cost_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS llm_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )


def record_llm_cost(model: str, input_tokens: int, output_tokens: int, session_id: str | None = None, db_path: Path = DB_PATH) -> float:
    init_cost_db(db_path)
    pricing = MODEL_PRICING.get(model, {"input": 0.001, "output": 0.002})
    cost = (input_tokens / 1000.0) * pricing["input"] + (output_tokens / 1000.0) * pricing["output"]
    
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO llm_calls (session_id, model, input_tokens, output_tokens, cost_usd) VALUES (?, ?, ?, ?, ?)",
            (session_id, model, input_tokens, output_tokens, cost),
        )
    return cost


@router.get("/analytics/cost")
async def get_session_cost(session_id: str = Query(..., alias="session_id")) -> dict[str, Any]:
    init_cost_db(DB_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT SUM(cost_usd) as total_cost, SUM(input_tokens) as input_tokens, SUM(output_tokens) as output_tokens, COUNT(*) as call_count FROM llm_calls WHERE session_id = ?",
            (session_id,),
        ).fetchone()

    if not row or row["total_cost"] is None:
        return {"session_id": session_id, "total_cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "call_count": 0}

    return {
        "session_id": session_id,
        "total_cost_usd": round(float(row["total_cost"]), 6),
        "input_tokens": int(row["input_tokens"]),
        "output_tokens": int(row["output_tokens"]),
        "call_count": int(row["call_count"]),
    }


@router.get("/analytics/cost/daily")
async def get_daily_cost() -> dict[str, Any]:
    init_cost_db(DB_PATH)
    thirty_days_ago = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT date(created_at) as day, SUM(cost_usd) as daily_cost, SUM(input_tokens) as input_tokens, SUM(output_tokens) as output_tokens
               FROM llm_calls WHERE created_at >= ? GROUP BY date(created_at) ORDER BY day DESC""",
            (thirty_days_ago,),
        ).fetchall()

    daily_totals = [
        {
            "date": row["day"],
            "cost_usd": round(float(row["daily_cost"]), 6),
            "input_tokens": int(row["input_tokens"]),
            "output_tokens": int(row["output_tokens"]),
        }
        for row in rows
    ]
    return {"days_reported": len(daily_totals), "daily_costs": daily_totals}

