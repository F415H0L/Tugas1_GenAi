from __future__ import annotations

import json
import logging
import sys
import unittest
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from observability_common import (  # noqa: E402
    EvaluationScores,
    JsonLogFormatter,
    compare_to_baseline,
    parse_judge_scores,
    trace_span,
)


class EvaluationTests(unittest.TestCase):
    def test_parses_valid_scores_and_rejects_out_of_range(self):
        scores = parse_judge_scores(
            '{"faithfulness":0.9,"relevance":0.8,"hallucination":0.1,"conciseness":0.7}'
        )
        self.assertIsInstance(scores, EvaluationScores)
        self.assertEqual(scores.faithfulness, 0.9)
        with self.assertRaises(ValueError):
            parse_judge_scores(
                '{"faithfulness":1.1,"relevance":0.8,"hallucination":0.1,"conciseness":0.7}'
            )

    def test_detects_directional_regressions(self):
        baseline = {
            "faithfulness": 0.9,
            "relevance": 0.8,
            "hallucination": 0.1,
            "conciseness": 0.8,
        }
        current = {
            "faithfulness": 0.82,
            "relevance": 0.79,
            "hallucination": 0.19,
            "conciseness": 0.79,
        }
        self.assertEqual(
            compare_to_baseline(baseline, current, max_regression=0.05),
            {"faithfulness": 0.08, "hallucination": 0.09},
        )
        with self.assertRaises(ValueError):
            compare_to_baseline({"quality": 0.8}, {"other": 0.8})


class TracingTests(unittest.TestCase):
    def test_json_logs_include_nested_span_relationship(self):
        logger = logging.getLogger("trace-test")
        with trace_span("request", logger):
            with trace_span("model", logger):
                record = logger.makeRecord(
                    logger.name, logging.INFO, __file__, 1, "done", (), None
                )
                payload = json.loads(JsonLogFormatter().format(record))
        self.assertTrue(payload["trace_id"])
        self.assertTrue(payload["span_id"])
        self.assertTrue(payload["parent_span_id"])


if __name__ == "__main__":
    unittest.main()
