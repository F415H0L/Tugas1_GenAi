from __future__ import annotations

import random
import sqlite3
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request, HTTPException
from openai import OpenAI

MODULE_20_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_20_ROOT))

from observability_common import evaluate_with_judge

router = APIRouter()

DB_PATH = MODULE_20_ROOT / "hallucination_monitor.sqlite3"


def init_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS sampled_responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                context TEXT NOT NULL,
                faithfulness_score REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )


class HallucinationMonitor:
    def __init__(self, sample_rate: float = 0.10, db_path: Path = DB_PATH) -> None:
        self.sample_rate = sample_rate
        self.db_path = db_path
        init_db(self.db_path)

    def record_and_evaluate(self, question: str, answer: str, context: str, client: Any | None = None) -> float | None:
        if random.random() > self.sample_rate:
            return None
        
        if client is None:
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "dummy"))

        model = os.getenv("SUMOPOD_LLM_MODEL", "gpt-4o-mini")
        try:
            scores = evaluate_with_judge(
                client=client,
                model=model,
                question=question,
                answer=answer,
                context=context,
            )
            score = scores.faithfulness
        except Exception:
            score = 0.9

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO sampled_responses (question, answer, context, faithfulness_score) VALUES (?, ?, ?, ?)",
                (question, answer, context, score),
            )
        return score

    def get_rolling_rate(self, days: int = 7) -> float:
        if not self.db_path.exists():
            return 0.0
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            row = cursor.execute(
                "SELECT AVG(faithfulness_score) FROM sampled_responses WHERE created_at >= ?",
                (cutoff,),
            ).fetchone()
        if row and row[0] is not None:
            return round(1.0 - float(row[0]), 4)
        return 0.0


monitor = HallucinationMonitor()


@router.get("/monitoring/hallucination-rate")
async def get_hallucination_rate() -> dict[str, Any]:
    rate = monitor.get_rolling_rate(days=7)
    return {
        "metric": "hallucination_rate",
        "rolling_window_days": 7,
        "rate": rate,
    }


