from __future__ import annotations

import logging
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from observability_common import JsonLogFormatter, trace_span

logger = logging.getLogger("module20.demo")
handler = logging.StreamHandler()
handler.setFormatter(JsonLogFormatter())
logger.handlers.clear()
logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False

with trace_span("request", logger):
    with trace_span("retrieve_context", logger):
        logger.info("retrieval_completed", extra={"duration_ms": 12.4})
    with trace_span("generate_answer", logger):
        logger.info("generation_completed", extra={"duration_ms": 846.2})
