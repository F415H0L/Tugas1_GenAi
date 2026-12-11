from __future__ import annotations

import asyncio
import importlib.util
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))
sys.path.insert(0, str(MODULE_ROOT / "19.1"))

from api_common import DocumentIndex, SlidingWindowRateLimiter, split_text
from app import create_app
from background_tasks import RateLimiter, save_usage
from conversation_store import ConversationStore


class ApiTests(unittest.TestCase):
    def test_root_redirects_to_api_docs(self):
        with TestClient(create_app(lambda: None)) as client:
            response = client.get("/", follow_redirects=False)
            self.assertEqual(response.status_code, 307)
            self.assertEqual(response.headers["location"], "/docs")

    def test_health_index_retrieval_and_request_headers(self):
        with TestClient(create_app(lambda: None)) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["status"], "degraded")
            self.assertIn("uptime_s", response.json())
            self.assertIn("version", response.json())
            self.assertEqual(response.json()["checks"], {"llm": "not_configured"})
            self.assertTrue(response.headers["x-request-id"])
            self.assertIn("x-process-time", response.headers)
            self.assertIn("x-process-time-ms", response.headers)

            indexed = client.post(
                "/v1/rag/index",
                json={
                    "doc_id": "guide",
                    "text": "FastAPI asynchronous endpoints serve AI applications.",
                },
            )
            self.assertEqual(indexed.status_code, 200)
            self.assertEqual(indexed.json()["chunks_indexed"], 1)

            found = client.post(
                "/v1/rag/query",
                json={
                    "query": "asynchronous endpoints",
                    "session_id": "search-session",
                },
            )
            self.assertEqual(found.status_code, 200)
            self.assertEqual(found.json()["results"][0]["doc_id"], "guide")
            self.assertGreater(found.json()["results"][0]["score"], 0)
            session = client.get("/v1/sessions/search-session")
            self.assertEqual(
                session.json()["messages"][0]["content"],
                "asynchronous endpoints",
            )
            self.assertIn(
                '"doc_id": "guide"',
                session.json()["messages"][1]["content"],
            )

            metrics = client.get("/metrics")
            self.assertEqual(metrics.status_code, 200)
            self.assertIn("http_requests_total", metrics.text)
            self.assertIn("http_request_duration_seconds_bucket", metrics.text)
            self.assertIn("llm_tokens_total", metrics.text)
            self.assertIn("requests_errored", metrics.text)
            self.assertIn("tokens_total", metrics.text)

    def test_health_checks_provider_and_counts_http_errors(self):
        class FakeModels:
            async def list(self):
                return []

        fake_client = SimpleNamespace(models=FakeModels())
        with TestClient(create_app(lambda: fake_client)) as client:
            health = client.get("/health")
            self.assertEqual(health.json()["status"], "ok")
            self.assertEqual(health.json()["checks"], {"llm": "ok"})

            invalid_request = client.post("/v1/chat", json={"messages": []})
            self.assertEqual(invalid_request.status_code, 422)

            metrics = client.get("/metrics")
            self.assertIn("requests_errored 1", metrics.text)

    def test_health_reports_provider_failure_without_exposing_error_details(self):
        class FakeModels:
            async def list(self):
                raise RuntimeError("private provider detail")

        fake_client = SimpleNamespace(models=FakeModels())
        with TestClient(create_app(lambda: fake_client)) as client:
            with self.assertLogs("ai_backend.health", level="ERROR"):
                response = client.get("/health")
            self.assertEqual(response.json()["status"], "degraded")
            self.assertEqual(response.json()["checks"], {"llm": "error"})
            self.assertNotIn("private provider detail", response.text)

    def test_embedding_endpoint_limits_input_and_returns_vectors(self):
        class FakeEmbeddings:
            async def create(self, **kwargs):
                self.request = kwargs
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(index=1, embedding=[0.3, 0.4]),
                        SimpleNamespace(index=0, embedding=[0.1, 0.2]),
                    ]
                )

        embeddings = FakeEmbeddings()
        fake_client = SimpleNamespace(embeddings=embeddings)
        with TestClient(create_app(lambda: fake_client)) as client:
            response = client.post("/v1/embed", json={"texts": ["first", "second"]})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json()["embeddings"],
                [[0.1, 0.2], [0.3, 0.4]],
            )
            self.assertEqual(embeddings.request["input"], ["first", "second"])

            too_many = client.post("/v1/embed", json={"texts": ["text"] * 101})
            self.assertEqual(too_many.status_code, 422)
            blank_text = client.post("/v1/embed", json={"texts": [" "]})
            self.assertEqual(blank_text.status_code, 422)

    def test_embedding_exercise_source_returns_float_vectors_and_limits_items(self):
        source_path = MODULE_ROOT / "19.10" / "exercise" / "1.py"
        spec = importlib.util.spec_from_file_location("embedding_exercise", source_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        exercise = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(exercise)

        class FakeEmbeddings:
            async def create(self, **kwargs):
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(index=1, embedding=[3, 4]),
                        SimpleNamespace(index=0, embedding=[1, 2]),
                    ]
                )

        app = FastAPI()
        app.state.ai_client = SimpleNamespace(embeddings=FakeEmbeddings())
        app.include_router(exercise.router)
        with TestClient(app) as client:
            response = client.post(
                "/v1/embed",
                json={"texts": ["first", "second"]},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json()["embeddings"],
                [[1.0, 2.0], [3.0, 4.0]],
            )
            self.assertIsInstance(response.json()["embeddings"][0][0], float)

            too_many = client.post(
                "/v1/embed",
                json={"texts": ["text"] * 101},
            )
            self.assertEqual(too_many.status_code, 422)

    def test_chroma_rag_index_and_query(self):
        class FakeCollection:
            def __init__(self):
                self.documents = []
                self.metadatas = []

            def add(self, ids, documents, embeddings, metadatas):
                self.documents.extend(documents)
                self.metadatas.extend(metadatas)

            def count(self):
                return len(self.documents)

            def query(self, **kwargs):
                return {
                    "documents": [[self.documents[0]]],
                    "metadatas": [[self.metadatas[0]]],
                    "distances": [[0.2]],
                }

        class FakeChromaClient:
            def __init__(self):
                self.collection = FakeCollection()

            def get_or_create_collection(self, name, metadata):
                return self.collection

        class FakeEmbeddings:
            async def create(self, **kwargs):
                vectors = [
                    SimpleNamespace(index=index, embedding=[0.1, 0.2])
                    for index, _ in enumerate(kwargs["input"])
                ]
                return SimpleNamespace(data=vectors)

        class FakeCompletions:
            async def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="Jawaban dari konteks")
                        )
                    ]
                )

        chroma_client = FakeChromaClient()
        chromadb_module = ModuleType("chromadb")
        chromadb_module.Client = lambda: chroma_client
        fake_provider = SimpleNamespace(
            embeddings=FakeEmbeddings(),
            chat=SimpleNamespace(completions=FakeCompletions()),
        )
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            "os.environ",
            {
                "MODULE19_USAGE_DB": str(Path(temp_dir) / "usage.sqlite3"),
                "MODULE19_CONVERSATION_DB": str(
                    Path(temp_dir) / "conversations.sqlite3"
                ),
            },
        ), patch.dict("sys.modules", {"chromadb": chromadb_module}):
            with TestClient(create_app(lambda: fake_provider)) as client:
                indexed = client.post(
                    "/v1/rag/index/documents",
                    json={
                        "collection_name": "guide",
                        "documents": [
                            {
                                "text": "FastAPI supports asynchronous requests.",
                                "metadata": {"source": "guide.pdf"},
                            }
                        ],
                    },
                )
                self.assertEqual(indexed.status_code, 200)
                self.assertEqual(indexed.json()["total"], 1)

                answer = client.post(
                    "/v1/rag/query",
                    json={
                        "query": "async requests",
                        "collection_name": "guide",
                        "session_id": "chroma-session",
                    },
                )
                self.assertEqual(answer.status_code, 200)
                self.assertEqual(answer.json()["answer"], "Jawaban dari konteks")
                self.assertEqual(answer.json()["chunks_used"], 1)
                self.assertEqual(
                    answer.json()["sources"][0]["source"],
                    "guide.pdf",
                )
                session = client.get("/v1/sessions/chroma-session")
                self.assertEqual(
                    session.json()["messages"],
                    [
                        {"role": "user", "content": "async requests"},
                        {"role": "assistant", "content": "Jawaban dari konteks"},
                    ],
                )

    def test_chat_reports_missing_provider_configuration(self):
        with TestClient(create_app(lambda: None)) as client:
            response = client.post(
                "/v1/chat",
                json={"messages": [{"role": "user", "content": "Halo"}]},
            )
            self.assertEqual(response.status_code, 503)
            self.assertIn("SUMOPOD_API_KEY", response.json()["detail"])

    def test_invalid_chat_message_is_rejected_by_schema(self):
        with TestClient(create_app(lambda: None)) as client:
            response = client.post(
                "/v1/chat",
                json={"messages": [{"role": "system", "content": "invalid"}]},
            )
            self.assertEqual(response.status_code, 422)

            unsupported_model = client.post(
                "/v1/chat",
                json={
                    "messages": [{"role": "user", "content": "Halo"}],
                    "model": "not-a-supported-model",
                },
            )
            self.assertEqual(unsupported_model.status_code, 422)

    def test_unhandled_exception_returns_generic_error_and_is_logged(self):
        app = create_app(lambda: None)

        @app.get("/test-error")
        async def fail_request():
            raise RuntimeError("private internal detail")

        with TestClient(app, raise_server_exceptions=False) as client:
            with self.assertLogs("ai_backend", level="ERROR") as captured:
                response = client.get("/test-error")

        self.assertEqual(response.status_code, 500)
        self.assertNotIn("private internal detail", response.text)
        self.assertIn("private internal detail", "\n".join(captured.output))

    def test_api_key_protects_versioned_endpoints_when_configured(self):
        with patch.dict("os.environ", {"MODULE19_API_KEY": "test-key"}):
            with TestClient(create_app(lambda: None)) as client:
                body = {"doc_id": "doc", "text": "A test document"}
                denied = client.post("/v1/rag/index", json=body)
                self.assertEqual(denied.status_code, 401)
                accepted = client.post(
                    "/v1/rag/index",
                    json=body,
                    headers={"Authorization": "Bearer test-key"},
                )
                self.assertEqual(accepted.status_code, 200)

    def test_api_keys_accepts_x_api_key_header(self):
        with patch.dict("os.environ", {"API_KEYS": "first-key,second-key"}, clear=True):
            with TestClient(create_app(lambda: None)) as client:
                body = {"doc_id": "doc", "text": "A test document"}
                denied = client.post("/v1/rag/index", json=body)
                self.assertEqual(denied.status_code, 401)
                accepted = client.post(
                    "/v1/rag/index",
                    json=body,
                    headers={"X-API-Key": "second-key"},
                )
                self.assertEqual(accepted.status_code, 200)

    def test_chat_and_sse_use_async_provider_and_log_usage(self):
        class FakeCompletions:
            async def create(self, **kwargs):
                if kwargs.get("stream"):
                    async def events():
                        yield SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    delta=SimpleNamespace(content="Halo!")
                                )
                            ]
                        )
                    return events()
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="Jawaban mock")
                        )
                    ]
                )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            "os.environ",
            {
                "MODULE19_USAGE_DB": str(Path(temp_dir) / "usage.sqlite3"),
                "MODULE19_CONVERSATION_DB": str(Path(temp_dir) / "conversations.sqlite3"),
            },
        ):
            with TestClient(create_app(lambda: fake_client)) as client:
                body = {
                    "messages": [{"role": "user", "content": "Halo"}],
                    "session_id": "session-1",
                }
                response = client.post("/v1/chat", json=body)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["answer"], "Jawaban mock")
                self.assertEqual(response.json()["response"], "Jawaban mock")
                self.assertGreaterEqual(response.json()["latency_ms"], 0)
                self.assertIn("input_tokens", response.json())
                self.assertEqual(response.json()["session_id"], "session-1")

                streamed = client.post("/v1/chat/stream", json=body)
                self.assertEqual(streamed.status_code, 200)
                self.assertIn('data: {"content": "Halo!"}', streamed.text)
                done_data = next(
                    line.removeprefix("data: ")
                    for line in streamed.text.splitlines()
                    if line.startswith("data: {") and '"token_count"' in line
                )
                self.assertGreater(json.loads(done_data)["token_count"], 0)
                self.assertIn("data: [DONE]", streamed.text)

                streamed_by_flag = client.post(
                    "/v1/chat", json={**body, "stream": True}
                )
                self.assertEqual(streamed_by_flag.status_code, 200)
                self.assertEqual(
                    streamed_by_flag.headers["content-type"].split(";")[0],
                    "text/event-stream",
                )

                session = client.get("/v1/sessions/session-1")
                self.assertEqual(session.status_code, 200)
                self.assertEqual(
                    session.json()["messages"],
                    [
                        {"role": "user", "content": "Halo"},
                        {"role": "assistant", "content": "Jawaban mock"},
                        {"role": "user", "content": "Halo"},
                        {"role": "assistant", "content": "Halo!"},
                        {"role": "user", "content": "Halo"},
                        {"role": "assistant", "content": "Halo!"},
                    ],
                )

                indexed = client.post(
                    "/v1/rag/index",
                    json={"doc_id": "guide", "text": "FastAPI provides async APIs."},
                )
                self.assertEqual(indexed.status_code, 200)
                rag_answer = client.post(
                    "/v1/rag/answer",
                    json={"query": "async APIs", "session_id": "rag-session"},
                )
                self.assertEqual(rag_answer.status_code, 200)
                self.assertEqual(rag_answer.json()["answer"], "Jawaban mock")
                self.assertEqual(rag_answer.json()["sources"][0]["doc_id"], "guide")
                rag_session = client.get("/v1/sessions/rag-session")
                self.assertEqual(
                    rag_session.json()["messages"],
                    [
                        {"role": "user", "content": "async APIs"},
                        {"role": "assistant", "content": "Jawaban mock"},
                    ],
                )

            self.assertTrue((Path(temp_dir) / "usage.sqlite3").is_file())


class HelperTests(unittest.TestCase):
    def test_conversation_store_persists_full_history_across_instances(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Path(temp_dir) / "conversations.sqlite3"
            first_store = ConversationStore(database)
            first_store.append_turn("session-1", "question 1", "answer 1")
            first_store.append_turn("session-1", "question 2", "answer 2")

            reopened_store = ConversationStore(database)
            self.assertEqual(
                reopened_store.get_messages("session-1"),
                [
                    {"role": "user", "content": "question 1"},
                    {"role": "assistant", "content": "answer 1"},
                    {"role": "user", "content": "question 2"},
                    {"role": "assistant", "content": "answer 2"},
                ],
            )
            self.assertEqual(reopened_store.get_messages("unknown"), [])

    def test_split_text_and_invalid_overlap(self):
        self.assertEqual(split_text("abcdefghij", 6, 2), ["abcdef", "efghij"])
        with self.assertRaises(ValueError):
            split_text("text", 5, 5)

    def test_document_index_replaces_same_document_id(self):
        index = DocumentIndex()
        index.add("doc", "cats are friendly")
        index.add("doc", "dogs are loyal")
        self.assertEqual(index.document_count, 1)
        self.assertEqual(index.search("cats"), [])
        self.assertEqual(index.search("dogs")[0].doc_id, "doc")

    def test_sliding_window_rate_limit_expires_old_events(self):
        limiter = SlidingWindowRateLimiter(limit=2, window_seconds=10)
        self.assertTrue(limiter.allow("client", now=1))
        self.assertTrue(limiter.allow("client", now=2))
        self.assertFalse(limiter.allow("client", now=3))
        self.assertTrue(limiter.allow("client", now=12))

    def test_async_rate_limiter_rejects_and_expires_requests(self):
        from fastapi import HTTPException

        limiter = RateLimiter(requests_per_minute=1)

        async def check_requests():
            await limiter.check("client")
            with self.assertRaises(HTTPException) as raised:
                await limiter.check("client")
            self.assertEqual(raised.exception.status_code, 429)
            self.assertIn("Retry-After", raised.exception.headers)
            await limiter.check("client")

        clock = SimpleNamespace(monotonic=iter([100, 101, 161]).__next__)
        with patch("background_tasks.time", clock):
            asyncio.run(check_requests())

    def test_save_usage_persists_api_usage_and_truncated_interaction(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            "os.environ",
            {"MODULE19_USAGE_DB": str(Path(temp_dir) / "usage.sqlite3")},
        ):
            save_usage(
                "request-1",
                "/v1/chat",
                12.5,
                "session-1",
                "question",
                "x" * 600,
                9,
            )

            with closing(sqlite3.connect(Path(temp_dir) / "usage.sqlite3")) as connection:
                usage = connection.execute(
                    "SELECT endpoint, elapsed_ms FROM api_usage WHERE request_id = ?",
                    ("request-1",),
                ).fetchone()
                interaction = connection.execute(
                    "SELECT session_id, query, length(response), tokens FROM logs"
                ).fetchone()
            self.assertEqual(usage, ("/v1/chat", 12.5))
            self.assertEqual(interaction, ("session-1", "question", 500, 9))


if __name__ == "__main__":
    unittest.main()
