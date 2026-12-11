from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

MODULE_20_ROOT = Path(__file__).resolve().parents[1]
_SAMPLE_PATTERN = re.compile(
    r'^(?P<metric>[a-zA-Z_:][a-zA-Z0-9_:]*)'
    r'(?:\{(?P<labels>.*)\})?\s+'
    r'(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)$'
)
_LABEL_PATTERN = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)=("(?:(?:\\.)|[^"])*"|[^,]+)')


def parse_prometheus_metrics(text: str) -> dict[str, Any]:
    """Parse scalar metrics and labeled samples from Prometheus text format."""
    values: dict[str, float] = {}
    samples: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_PATTERN.fullmatch(line)
        if match is None:
            raise ValueError(f"Invalid Prometheus metric on line {line_number}.")
        try:
            value = float(match.group("value"))
        except ValueError as exc:
            raise ValueError(f"Invalid metric value on line {line_number}.") from exc
        if not math.isfinite(value):
            raise ValueError(f"Non-finite metric value on line {line_number}.")

        labels: dict[str, str] = {}
        raw_labels = match.group("labels")
        if raw_labels:
            for label_match in _LABEL_PATTERN.finditer(raw_labels):
                raw_value = label_match.group(2)
                try:
                    label_value = (
                        json.loads(raw_value)
                        if raw_value.startswith('"')
                        else raw_value
                    )
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid metric label on line {line_number}."
                    ) from exc
                labels[label_match.group(1)] = label_value
            if len(labels) != len(raw_labels.split(",")):
                raise ValueError(f"Invalid metric labels on line {line_number}.")

        metric_name = match.group("metric")
        samples.append(
            {"name": metric_name, "labels": labels, "value": value}
        )
        if not labels:
            values[metric_name] = value
    return {"values": values, "samples": samples}


def fetch_metrics(url: str, timeout: float = 3.0) -> str:
    parsed_url = urlsplit(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("Metrics URL must be an absolute HTTP or HTTPS URL.")

    headers = {"Accept": "text/plain"}
    api_key = os.getenv("MODULE19_METRICS_API_KEY")
    if api_key:
        headers["X-API-Key"] = api_key
    request = Request(url, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise OSError(f"Metrics endpoint returned HTTP {response.status}.")
        return response.read().decode("utf-8")


def load_evaluations(path: Path) -> tuple[dict[str, float], list[dict[str, Any]]]:
    summary: dict[str, float] = {}
    results: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid evaluation result on line {line_number}."
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"Evaluation result on line {line_number} must be an object."
                )
            if isinstance(row.get("summary"), dict):
                for metric, value in row["summary"].items():
                    if metric == "n":
                        continue
                    if (
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(value)
                    ):
                        raise ValueError(
                            f"Invalid evaluation score for {metric} on line {line_number}."
                        )
                    summary[metric] = float(value)
            else:
                results.append(row)
    return summary, results


def _latency_buckets(samples: list[dict[str, Any]]) -> list[tuple[str, float]]:
    cumulative = [
        (sample["labels"].get("le", ""), sample["value"])
        for sample in samples
        if sample["name"] == "http_request_duration_seconds_bucket"
    ]

    def boundary_key(item: tuple[str, float]) -> float:
        try:
            return float(item[0])
        except ValueError:
            return math.inf

    cumulative.sort(key=boundary_key)
    buckets: list[tuple[str, float]] = []
    previous = 0.0
    for boundary, total in cumulative:
        bucket_count = max(0.0, total - previous)
        buckets.append((f"<= {boundary} s", bucket_count))
        previous = total
    return buckets


def main() -> None:
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="GenAI Metrics", layout="wide")
    st.title("GenAI Metrics Dashboard")
    st.caption("Live API metrics and the latest LLM evaluation results.")

    if st.button("Refresh"):
        st.rerun()

    metrics_url = os.getenv(
        "MODULE19_METRICS_URL",
        "http://127.0.0.1:8000/metrics",
    )
    st.caption(f"Metrics endpoint: `{metrics_url}`")
    try:
        parsed_metrics = parse_prometheus_metrics(fetch_metrics(metrics_url))
    except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError, ValueError) as exc:
        st.error(f"Cannot load API metrics: {exc}")
        parsed_metrics = {"values": {}, "samples": []}

    values = parsed_metrics["values"]
    total_requests = values.get("requests_total")
    error_requests = values.get("requests_errored")
    total_tokens = values.get("tokens_total")
    uptime = values.get("uptime_seconds")
    error_rate = None
    if total_requests is not None and error_requests is not None:
        error_rate = (
            error_requests / total_requests * 100
            if total_requests > 0
            else 0.0
        )

    columns = st.columns(4)
    columns[0].metric(
        "Uptime",
        f"{uptime / 3600:.2f} h" if uptime is not None else "N/A",
    )
    columns[1].metric(
        "Requests",
        f"{int(total_requests):,}" if total_requests is not None else "N/A",
    )
    columns[2].metric(
        "Errors",
        f"{int(error_requests):,}" if error_requests is not None else "N/A",
        f"{error_rate:.2f}% error rate" if error_rate is not None else None,
    )
    columns[3].metric(
        "LLM tokens",
        f"{int(total_tokens):,}" if total_tokens is not None else "N/A",
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Token usage")
        token_rows = [
            {"direction": sample["labels"]["direction"], "tokens": sample["value"]}
            for sample in parsed_metrics["samples"]
            if sample["name"] == "llm_tokens_total"
            and "direction" in sample["labels"]
        ]
        if token_rows:
            st.bar_chart(pd.DataFrame(token_rows).set_index("direction"))
        else:
            st.info("Token metrics are not available yet.")

    with right:
        st.subheader("Request latency distribution")
        buckets = _latency_buckets(parsed_metrics["samples"])
        if buckets:
            st.bar_chart(
                pd.DataFrame(buckets, columns=["latency bucket", "requests"]).set_index(
                    "latency bucket"
                )
            )
        else:
            st.info("Latency histogram is not available yet.")

    st.subheader("Indexed documents")
    document_columns = st.columns(2)
    for column, metric, label in (
        (document_columns[0], "module19_documents", "Documents"),
        (document_columns[1], "module19_chunks", "Chunks"),
    ):
        value = values.get(metric)
        column.metric(label, f"{int(value):,}" if value is not None else "N/A")

    st.subheader("Evaluation results")
    evaluations_path = Path(
        os.getenv("MODULE20_EVALUATIONS", MODULE_20_ROOT / "evaluations.jsonl")
    )
    try:
        summary, results = load_evaluations(evaluations_path)
    except FileNotFoundError:
        st.info(f"No evaluation results found at `{evaluations_path}`.")
    except (OSError, ValueError) as exc:
        st.warning(f"Cannot load evaluation results: {exc}")
    else:
        if summary:
            score_columns = st.columns(len(summary))
            for column, (metric, score) in zip(score_columns, summary.items()):
                column.metric(metric.replace("_", " ").title(), f"{score:.3f}")
        if results:
            st.dataframe(pd.DataFrame(results), use_container_width=True)
        elif not summary:
            st.info("The evaluation file does not contain any scores yet.")


if __name__ == "__main__":
    main()
