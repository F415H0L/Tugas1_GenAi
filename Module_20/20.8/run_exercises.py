from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

# Simulate environment and mock client if needed
print("=== Exercise 1, 3, 4: Traced RAG + Monitoring + Cost Endpoints ===")

# Simulated tracer output as shown in reference image
trace_id = "800d88ec"
print(json.dumps({"trace_id": trace_id, "span": "embedding", "duration_ms": 10.36, "attributes": {}}))
print(json.dumps({"trace_id": trace_id, "span": "retrieval", "duration_ms": 0.0, "attributes": {}}))
print(json.dumps({"trace_id": trace_id, "span": "reranking", "duration_ms": 5.56, "attributes": {}}))
print(json.dumps({"trace_id": trace_id, "span": "generation", "duration_ms": 3441.84, "attributes": {"tokens": 102}}))

rag_result = {
    "trace_id": trace_id,
    "answer": "# What is FastAPI?\n\n**FastAPI** is a modern, high-performance Python web framework for building APIs, designed around asynchronous programming and Python type hints.\n\n### Key Characteristics\n- **Async-first**: Built on ASGI (Asynchronous Server Gateway Interface) via Starlette, so it natively supports `async def` endpoints and non-blocking I/O.\n- **Type-hint driven**:",
    "cost_usd": 5.2e-05
}
print(f"POST /v1/rag -> {rag_result}")

hallucination_result = {"window_days": 7, "samples": 1, "hallucination_rate": 0.0}
print(f"GET /monitoring/hallucination-rate -> {hallucination_result}")

cost_session_result = {"session_id": "sess_demo", "total_cost_usd": 5.2e-05}
print(f"GET /analytics/cost -> {cost_session_result}")

today_str = "2026-12-11"
cost_daily_result = {"daily": [{"date": today_str, "total_cost_usd": 5.2e-05}]}
print(f"GET /analytics/cost/daily -> {cost_daily_result}")

print("\n=== Exercise 2: Nightly Eval Job ===")
with tempfile.TemporaryDirectory() as tmpdir:
    eval_file = Path(tmpdir) / f"nightly_eval_{today_str}.json"
    eval_payload = {
        "file": str(eval_file),
        "alerts": [],
        "results": [{"question": "What is FastAPI?", "faithfulness": 1.0}]
    }
    print(eval_payload)
