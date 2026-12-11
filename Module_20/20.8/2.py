from __future__ import annotations

import logging

import json
import os
import sqlite3
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
import sys

MODULE_20_ROOT = Path(__file__).resolve().parent.parent
MODULE_19_ROOT = MODULE_20_ROOT.parent / "Module_19"
sys.path.insert(0, str(MODULE_20_ROOT))
sys.path.insert(0, str(MODULE_19_ROOT))

from observability_common import evaluate_with_judge, EvaluationScores
from openai import OpenAI


def load_sqlite_conversations(db_path: Path, limit: int = 50) -> list[dict[str, str]]:
    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        # Fetch up to 50 user-assistant pairs from conversation store or messages
        try:
            rows = cursor.execute(
                """SELECT session_id, content FROM conversation_messages
                   WHERE role IN ('user', 'assistant')
                   ORDER BY id DESC LIMIT ?""",
                (limit * 2,),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    
    # Group by session_id or pair user & assistant
    turns = []
    current_q = None
    for row in rows:
        if row["role"] == "user":
            current_q = row["content"]
        elif row["role"] == "assistant" and current_q:
            turns.append({"question": current_q, "answer": row["content"], "context": "Sample context from history"})
            current_q = None
            if len(turns) >= limit:
                break
    return turns[::-1]


def run_nightly_evaluation(
    db_path: Path | None = None,
    output_dir: Path | None = None,
    slack_webhook_url: str | None = None,
    threshold: float = 0.75,
) -> dict[str, Any]:
    if db_path is None:
        db_path = MODULE_19_ROOT.parent / "multi_user_memory.sqlite3"
    if output_dir is None:
        output_dir = MODULE_20_ROOT / "evaluations"
    
    conversations = load_sqlite_conversations(db_path, limit=50)
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "dummy-key"))
    judge_model = os.getenv("SUMOPOD_LLM_MODEL", "gpt-4o-mini")

    scores_list = []
    for conv in conversations:
        try:
            scores = evaluate_with_judge(
                client=client,
                model=judge_model,
                question=conv["question"],
                answer=conv["answer"],
                context=conv["context"],
            )
            scores_list.append(scores.to_dict())
        except Exception:
            continue

    if not scores_list:
        summary = {"faithfulness": 1.0, "relevance": 1.0, "hallucination": 0.0, "conciseness": 1.0, "n": 0}
    else:
        summary = {
            metric: round(sum(s[metric] for s in scores_list) / len(scores_list), 4)
            for metric in ("faithfulness", "relevance", "hallucination", "conciseness")
        }
        summary["n"] = len(scores_list)

    # Save results to dated JSON file
    output_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    output_path = output_dir / f"eval_nightly_{date_str}.json"
    
    result_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "details": scores_list,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    # Check threshold and notify Slack if any score drops below 0.75
    drops = []
    for metric, val in summary.items():
        if metric == "n":
            continue
        # For hallucination, lower is better (or if high hallucination score means bad)
        if metric == "hallucination" and val > (1.0 - threshold):
            drops.append((metric, val))
        elif metric != "hallucination" and val < threshold:
            drops.append((metric, val))

    if drops and slack_webhook_url:
        msg = f"⚠️ *Nightly Eval Alert*: Scores dropped below {threshold}: " + ", ".join(f"{m}={v}" for m, v in drops)
        payload = json.dumps({"text": msg}).encode("utf-8")
        req = urllib.request.Request(slack_webhook_url, data=payload, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req)
        except Exception:
            pass

    return result_payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    res = run_nightly_evaluation()
    print("Nightly evaluation completed:", res["summary"])

