from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MODULE_ROOT.parent
sys.path.insert(0, str(MODULE_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from observability_common import (  # noqa: E402
    JsonLogFormatter,
    evaluate_with_judge,
    trace_span,
)

SOURCE = Path(__file__).with_name("evaluation_cases.jsonl")
OUTPUT = Path(os.getenv("MODULE20_EVALUATIONS", MODULE_ROOT / "evaluations.jsonl"))
MODEL = os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")


def _client() -> Any:
    key = os.getenv("SUMOPOD_API_KEY")
    if not key:
        raise RuntimeError("Set SUMOPOD_API_KEY in Tugas1_GenAi/.env or the environment.")
    return OpenAI(
        api_key=key,
        base_url=os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1"),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    handler = logging.getLogger().handlers[0]
    handler.setFormatter(JsonLogFormatter())
    logger = logging.getLogger("module20.evaluation")
    client = _client()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with SOURCE.open(encoding="utf-8") as source, OUTPUT.open(
        "w", encoding="utf-8"
    ) as output:
        for line in source:
            case = json.loads(line)
            evaluation_id = case.get("id") or uuid.uuid4().hex
            with trace_span("evaluate_case", logger):
                scores = evaluate_with_judge(
                    client,
                    MODEL,
                    case["question"],
                    case["answer"],
                    case["context"],
                )
            record = {
                "evaluation_id": evaluation_id,
                "question": case["question"],
                "scores": scores.to_dict(),
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info(
                "evaluation_completed",
                extra={
                    "evaluation_id": evaluation_id,
                    "scores": scores.to_dict(),
                },
            )
    client.close()
    print(f"Evaluasi disimpan di: {OUTPUT}")


if __name__ == "__main__":
    main()
