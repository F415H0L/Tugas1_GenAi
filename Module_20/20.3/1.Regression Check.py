from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from statistics import mean
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from observability_common import SCORE_NAMES, compare_to_baseline

BASELINE = Path(__file__).with_name("baseline.json")
EVALUATIONS = Path(
    os.getenv("MODULE20_EVALUATIONS", MODULE_ROOT / "evaluations.jsonl")
)


def _average_scores(path: Path) -> dict[str, float]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            scores = record.get("scores")
            if not isinstance(scores, dict) or set(scores) != set(SCORE_NAMES):
                raise ValueError(f"Invalid scores object at line {line_number}.")
            records.append(scores)
    if not records:
        raise ValueError("Evaluation file contains no scored records.")
    return {
        metric: mean(float(record[metric]) for record in records)
        for metric in SCORE_NAMES
    }


def main() -> int:
    with BASELINE.open(encoding="utf-8") as file:
        baseline = json.load(file)
    current = _average_scores(EVALUATIONS)
    regressions = compare_to_baseline(baseline, current)
    print("Baseline :", json.dumps(baseline, ensure_ascii=False))
    print("Current  :", json.dumps(current, ensure_ascii=False))
    if regressions:
        for metric, drop in regressions.items():
            print(f"REGRESSION {metric}: {drop:.3f}")
        return 1
    print("Tidak ada regresi di atas ambang 0.05.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
