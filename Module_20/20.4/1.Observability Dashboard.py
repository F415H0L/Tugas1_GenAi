from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = MODULE_ROOT / "evaluations.jsonl"


@st.cache_data(ttl=30)
def load_evaluations(path: str) -> list[dict[str, Any]]:
    records = []
    with Path(path).expanduser().open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record.get("scores"), dict):
                raise ValueError(f"Missing scores object at line {line_number}.")
            records.append(record)
    return records


st.set_page_config(page_title="Module 20 Observability", page_icon="📊")
st.title("Evaluation & Observability")
st.caption("Metrik berasal dari file JSONL hasil evaluator; dashboard tidak memanggil model.")
path = st.text_input(
    "Path file evaluasi JSONL",
    value=os.getenv("MODULE20_EVALUATIONS", str(DEFAULT_LOG)),
)

if Path(path).expanduser().is_file():
    try:
        records = load_evaluations(path)
        if not records:
            st.info("File evaluasi belum berisi record.")
        else:
            rows = [
                {"evaluation_id": item.get("evaluation_id", ""), **item["scores"]}
                for item in records
            ]
            frame = pd.DataFrame(rows)
            metric_columns = [
                name
                for name in ("faithfulness", "relevance", "hallucination", "conciseness")
                if name in frame.columns
            ]
            columns = st.columns(len(metric_columns))
            for column, metric in zip(columns, metric_columns):
                column.metric(f"Rata-rata {metric}", f"{frame[metric].mean():.3f}")
            st.dataframe(frame, use_container_width=True)
            st.bar_chart(frame.set_index("evaluation_id")[metric_columns])
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        st.error(f"File evaluasi tidak valid: {exc}")
else:
    st.info("Belum ada hasil evaluasi. Jalankan script LLM Judge terlebih dahulu.")
