from __future__ import annotations

import json
import io
import importlib.util
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from observability_common import (  # noqa: E402
    EvaluationScores,
    JsonLogFormatter,
    compare_to_baseline,
    parse_judge_scores,
    trace_span,
)
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from structured_logging import JSONFormatter, log_requests  # noqa: E402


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

    def load_judge_example(self):
        source_path = MODULE_ROOT / "20.4" / "1. LLM-as-Judge Evaluation.py"
        spec = importlib.util.spec_from_file_location("module20_judge_example", source_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def test_judge_parses_and_validates_structured_scores(self):
        example = self.load_judge_example()

        class FakeCompletions:
            def create(self, **kwargs):
                self.request = kwargs
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"score":0.8,"reasoning":"Supported."}'
                            )
                        )
                    ]
                )

        completions = FakeCompletions()
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )
        score = example.judge("system", "user", client=client)
        self.assertEqual(score.score, 0.8)
        self.assertTrue(score.passed)
        self.assertEqual(score.reasoning, "Supported.")
        self.assertEqual(completions.request["response_format"], {"type": "json_object"})

        class InvalidCompletions:
            def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"score":1.1,"reasoning":"Out of range."}'
                            )
                        )
                    ]
                )

        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            example.judge(
                "system",
                "user",
                client=SimpleNamespace(
                    chat=SimpleNamespace(completions=InvalidCompletions())
                ),
            )

    def test_conciseness_blends_judge_and_length_scores(self):
        example = self.load_judge_example()

        class FakeCompletions:
            def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"score":0.8,"reasoning":"Clear."}'
                            )
                        )
                    ]
                )

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        result = example.eval_conciseness(
            "question",
            "short",
            ideal_words=1,
            client=client,
        )
        self.assertEqual(result.score, 0.9)
        self.assertTrue(result.passed)
        with self.assertRaises(ValueError):
            example.eval_conciseness("question", "answer", ideal_words=0, client=client)

    def test_eval_suite_averages_case_scores_and_rejects_empty_input(self):
        example = self.load_judge_example()

        class FakeCompletions:
            def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"score":0.8,"reasoning":"Good."}'
                            )
                        )
                    ]
                )

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        case = example.RAGEvalCase(
            question="question",
            context="context",
            answer="answer",
            ground_truth="answer",
            case_id="case-1",
        )
        result = example.run_eval_suite([case], client=client)
        self.assertEqual(result["summary"]["n"], 1)
        self.assertEqual(result["summary"]["faithfulness"], 0.8)
        self.assertEqual(result["results"][0]["id"], "case-1")
        with self.assertRaisesRegex(ValueError, "At least one"):
            example.run_eval_suite([], client=client)

    def load_regression_example(self):
        source_path = MODULE_ROOT / "20.5" / "1. Automated Regression Testing.py"
        spec = importlib.util.spec_from_file_location("module20_regression_example", source_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def test_regression_suite_loads_flat_baseline_and_saves_summary(self):
        example = self.load_regression_example()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "baseline.json"
            path.write_text(
                json.dumps({"faithfulness": 0.9, "relevance": 0.8}),
                encoding="utf-8",
            )
            suite = example.RegressionSuite(path)
            regressions = suite.compare_to_baseline(
                {
                    "summary": {
                        "faithfulness": 0.8,
                        "answer_relevance": 0.7,
                        "n": 2,
                    }
                },
                threshold=0.05,
            )
            self.assertEqual(
                regressions,
                [
                    {
                        "metric": "faithfulness",
                        "baseline": 0.9,
                        "current": 0.8,
                        "drop": 0.1,
                    },
                    {
                        "metric": "answer_relevance",
                        "baseline": 0.8,
                        "current": 0.7,
                        "drop": 0.1,
                    },
                ],
            )

            suite.save_baseline(
                {"summary": {"faithfulness": 0.85, "relevance": 0.81, "n": 2}}
            )
            reopened = example.RegressionSuite(path)
            self.assertEqual(
                reopened._baseline["summary"],
                {
                    "faithfulness": 0.85,
                    "answer_relevance": 0.81,
                },
            )

    def test_run_regression_check_uses_pipeline_results_without_live_judge(self):
        example = self.load_regression_example()
        case = example.RegressionTestCase(
            id="case-1",
            input={"question": "What is RAG?", "context": "Retrieval provides context."},
            expected={"ground_truth": "Retrieval provides context."},
            eval_fns=["faithfulness"],
        )
        pipeline = lambda question: {
            "answer": "Retrieval provides context.",
            "sources": [{"text": "Retrieval provides context."}],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            suite = example.RegressionSuite(Path(temp_dir) / "baseline.json")
            suite.save_baseline(
                {"summary": {"faithfulness": 0.95, "answer_relevance": 0.9}}
            )
            current = {
                "summary": {
                    "faithfulness": 0.8,
                    "answer_relevance": 0.9,
                    "hallucination": 0.9,
                    "n": 1,
                },
                "results": [],
            }
            output = io.StringIO()
            with patch.object(example, "run_eval_suite", return_value=current):
                with patch("sys.stdout", output):
                    passed = example.run_regression_check(
                        pipeline,
                        [case],
                        suite,
                    )

        self.assertFalse(passed)
        self.assertIn("REGRESSIONS DETECTED", output.getvalue())


class DashboardTests(unittest.TestCase):
    def load_dashboard_example(self):
        source_path = MODULE_ROOT / "20.6" / "1. Metrics Dashboard.py"
        spec = importlib.util.spec_from_file_location("module20_dashboard", source_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def test_parses_prometheus_scalars_labels_and_histogram_samples(self):
        dashboard = self.load_dashboard_example()
        parsed = dashboard.parse_prometheus_metrics(
            '# HELP requests_total Total requests.\n'
            'requests_total 12\n'
            'llm_tokens_total{direction="input"} 30\n'
            'http_request_duration_seconds_bucket{le="0.5"} 8\n'
        )
        self.assertEqual(parsed["values"]["requests_total"], 12)
        self.assertEqual(
            parsed["samples"][1],
            {
                "name": "llm_tokens_total",
                "labels": {"direction": "input"},
                "value": 30,
            },
        )
        self.assertEqual(
            dashboard._latency_buckets(parsed["samples"]),
            [("<= 0.5 s", 8)],
        )

        with self.assertRaisesRegex(ValueError, "line 1"):
            dashboard.parse_prometheus_metrics("not-a-metric")

    def test_loads_evaluation_summary_from_jsonl(self):
        dashboard = self.load_dashboard_example()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "evaluations.jsonl"
            path.write_text(
                '{"summary":{"faithfulness":0.9,"n":2}}\n',
                encoding="utf-8",
            )
            summary, results = dashboard.load_evaluations(path)

        self.assertEqual(summary, {"faithfulness": 0.9})
        self.assertEqual(results, [])


class ProductionChecklistTests(unittest.TestCase):
    def test_prints_all_checklist_items(self):
        source_path = MODULE_ROOT / "20.7" / "1. Production Checklist.py"
        spec = importlib.util.spec_from_file_location(
            "module20_production_checklist",
            source_path,
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        output = io.StringIO()
        with patch("sys.stdout", output):
            module.print_checklist()

        self.assertEqual(len(module.CHECKLIST), 21)
        self.assertIn("PRODUCTION READINESS CHECKLIST", output.getvalue())
        self.assertIn("Total checks:21", output.getvalue())
        self.assertIn("Response streaming enabled", output.getvalue())


class TracingTests(unittest.TestCase):
    def load_request_tracer(self):
        source_path = MODULE_ROOT / "20.3" / "1. Request Tracing.py"
        spec = importlib.util.spec_from_file_location("module20_request_tracing", source_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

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

    def test_request_tracer_records_nested_rag_spans(self):
        example = self.load_request_tracer()
        tracer = example.Tracer()
        logger = logging.getLogger("tracer")
        previous_level = logger.level
        logger.setLevel(logging.INFO)
        try:
            with self.assertLogs("tracer", level="INFO") as captured:
                with tracer.span("rag_request", trace_id="trace-1") as root:
                    with tracer.span(
                        "retrieve",
                        trace_id=root.trace_id,
                        parent_id=root.span_id,
                    ) as child:
                        child.set("chunks_returned", 2)
                        child.event("documents_retrieved", count=2)
            spans = tracer.get_trace("trace-1")
        finally:
            logger.setLevel(previous_level)

        self.assertEqual([span.name for span in spans], ["rag_request", "retrieve"])
        self.assertEqual(spans[1].parent_id, spans[0].span_id)
        self.assertEqual(spans[1].attributes["chunks_returned"], 2)
        log_entry = next(
            record for record in captured.records if record.span_name == "retrieve"
        )
        self.assertEqual(log_entry.getMessage(), "Span completed")
        self.assertEqual(log_entry.span_name, "retrieve")

    def test_traced_rag_query_returns_trace_and_marks_errors(self):
        example = self.load_request_tracer()

        class FakeRetriever:
            def retrieve(self, question, k):
                return [{"text": "context", "score": 0.9}]

        result = example.traced_rag_query(
            "question",
            FakeRetriever(),
            lambda question, chunks: "answer",
        )
        self.assertEqual(result["answer"], "answer")
        spans = example.tracer.get_trace(result["trace_id"])
        self.assertEqual(
            [span.name for span in spans],
            ["rag_request", "retrieve", "generate"],
        )
        self.assertEqual(spans[0].attributes["total_chunks"], 1)
        self.assertEqual(spans[2].attributes["answer_chars"], 6)

        tracer = example.Tracer()
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            with tracer.span("generate", trace_id="failed-trace"):
                raise RuntimeError("generation failed")
        failed_span = tracer.get_trace("failed-trace")[0]
        self.assertEqual(failed_span.status, "error")
        self.assertEqual(failed_span.attributes["error.message"], "generation failed")

    def test_json_request_middleware_logs_correlated_request_fields(self):
        logger = logging.getLogger("ai_backend")
        previous_handlers = logger.handlers[:]
        previous_level = logger.level
        previous_propagate = logger.propagate
        output = io.StringIO()
        handler = logging.StreamHandler(output)
        handler.setFormatter(JSONFormatter())
        logger.handlers = [handler]
        logger.setLevel(logging.INFO)
        logger.propagate = False

        app = FastAPI()
        app.middleware("http")(log_requests)

        @app.get("/health")
        async def health():
            return {"status": "ok"}

        try:
            with TestClient(app) as client:
                response = client.get(
                    "/health",
                    headers={"X-Request-ID": "request-123"},
                )
            events = [json.loads(line) for line in output.getvalue().splitlines()]
        finally:
            logger.handlers = previous_handlers
            logger.setLevel(previous_level)
            logger.propagate = previous_propagate

        self.assertEqual(response.headers["X-Request-ID"], "request-123")
        started = next(event for event in events if event["msg"] == "Request started")
        completed = next(event for event in events if event["msg"] == "Request completed")
        self.assertEqual(started["request_id"], "request-123")
        self.assertEqual(started["method"], "GET")
        self.assertTrue(started["trace_id"])
        self.assertEqual(completed["request_id"], started["request_id"])
        self.assertEqual(completed["status_code"], 200)
        self.assertGreaterEqual(completed["latency_ms"], 0)

    def test_book_section_source_formats_json_with_trace_fields(self):
        source_path = MODULE_ROOT / "20.2" / "1.Structured Logging and Tracing.py"
        spec = importlib.util.spec_from_file_location("module20_logging_example", source_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)

        with example.trace_span("test", example.log):
            record = example.log.makeRecord(
                example.log.name,
                logging.INFO,
                __file__,
                1,
                "request_complete",
                (),
                None,
                extra={"request_id": "request-1", "status_code": 200},
            )
            payload = json.loads(example.JSONFormatter().format(record))
        self.assertEqual(payload["request_id"], "request-1")
        self.assertEqual(payload["status_code"], 200)
        self.assertTrue(payload["trace_id"])
        self.assertTrue(payload["span_id"])


if __name__ == "__main__":
    unittest.main()
