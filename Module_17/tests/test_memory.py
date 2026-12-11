from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))


def load_module(alias: str, relative_path: str):
    path = MODULE_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


window_module = load_module("test_window_memory", "17.1/1.Window Memory.py")
summary_module = load_module("test_summary_memory", "17.2/1.Summary Memory.py")
entity_module = load_module("test_entity_memory", "17.3/1.Entity Memory.py")
session_module = load_module("test_persistent_session", "17.4/1.Persistent Session.py")
vector_module = load_module("test_vector_memory", "17.5/1.Vector Memory.py")
manager_module = load_module(
    "test_memory_manager", "17.7/exercise/4.Multi-user Memory Manager.py"
)


class WindowMemoryTests(unittest.TestCase):
    def test_keeps_only_recent_complete_turns_and_returns_copies(self):
        memory = window_module.WindowMemory(max_turns=2, chars_per_token=2)
        memory.add_turn("old", "response")
        memory.add_turn("new", "answer")
        memory.add_turn("latest", "done")

        messages = memory.get_messages()
        self.assertEqual(
            [message["content"] for message in messages],
            ["new", "answer", "latest", "done"],
        )
        messages[0]["content"] = "mutated"
        self.assertEqual(memory.get_messages()[0]["content"], "new")
        self.assertEqual(memory.estimate_tokens(), 9)


class SummaryMemoryTests(unittest.TestCase):
    def test_compresses_overflow_and_keeps_recent_turns(self):
        calls = []

        def summarize(previous, messages):
            calls.append((previous, messages))
            return f"{previous} remembered".strip()

        memory = summary_module.SummaryMemory(max_recent_turns=1, summarizer=summarize)
        memory.add_turn("first question", "first answer")
        memory.add_turn("second question", "second answer")
        memory.add_turn("third question", "third answer")

        self.assertEqual(len(calls), 2)
        self.assertEqual(memory.summary, "remembered remembered")
        self.assertEqual(
            [message["content"] for message in memory.get_messages()[1:]],
            ["third question", "third answer"],
        )

    def test_failed_compression_does_not_mutate_memory(self):
        memory = summary_module.SummaryMemory(
            max_recent_turns=1,
            summarizer=lambda _previous, _messages: (_ for _ in ()).throw(
                RuntimeError("summary failed")
            ),
        )
        memory.add_turn("first question", "first answer")

        with self.assertRaisesRegex(RuntimeError, "summary failed"):
            memory.add_turn("second question", "second answer")

        self.assertEqual(
            [message["content"] for message in memory.get_messages()],
            ["first question", "first answer"],
        )


class EntityMemoryTests(unittest.TestCase):
    def test_extracts_and_merges_structured_facts(self):
        payloads = [
            {"entities": {"Ari": {"language": "Python"}}},
            {"entities": {"Ari": {"editor": "VS Code"}}},
        ]

        class FakeClient:
            def __init__(self):
                self.index = 0

            class Chat:
                pass

            @property
            def chat(self):
                outer = self

                class Completions:
                    def create(self, **kwargs):
                        payload = payloads[outer.index]
                        outer.index += 1
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content=json.dumps(payload),
                                        refusal=None,
                                    )
                                )
                            ]
                        )

                return SimpleNamespace(completions=Completions())

        memory = entity_module.EntityMemory(client=FakeClient(), model="test")
        memory.extract("I use Python.")
        memory.extract("I use VS Code.")

        self.assertEqual(
            memory.entities,
            {"Ari": {"language": "Python", "editor": "VS Code"}},
        )

    def test_retries_an_empty_model_response(self):
        responses = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=None, refusal=None),
                        finish_reason="stop",
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"entities": {}}',
                            refusal=None,
                        ),
                        finish_reason="stop",
                    )
                ]
            ),
        ]

        class FakeCompletions:
            def __init__(self):
                self.calls = 0

            def create(self, **kwargs):
                response = responses[self.calls]
                self.calls += 1
                return response

        completions = FakeCompletions()
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )
        memory = entity_module.EntityMemory(client=client, model="test")

        self.assertEqual(memory.extract("What is RAG?"), {})
        self.assertEqual(completions.calls, 2)

    def test_reports_empty_model_response_after_retry(self):
        class FakeCompletions:
            def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=None, refusal=None),
                            finish_reason="stop",
                        )
                    ]
                )

        client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        memory = entity_module.EntityMemory(client=client, model="test")

        with self.assertRaisesRegex(ValueError, "after 2 attempts"):
            memory.extract("What is RAG?")


class PersistentSessionTests(unittest.TestCase):
    def test_session_isolation_and_semantic_search(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "history.sqlite3"
            first = session_module.PersistentSession(database, "one")
            second = session_module.PersistentSession(database, "two")
            try:
                first.add_turn("cats sleep", "cats like warm places")
                second.add_turn("meeting notes", "budget is approved")
                self.assertEqual(len(first.get_history()), 2)
                self.assertEqual(len(second.get_history()), 2)

                vectors = {
                    "cats sleep": [1.0, 0.0],
                    "cats like warm places": [0.8, 0.2],
                    "meeting notes": [0.0, 1.0],
                    "budget is approved": [0.0, 0.9],
                    "cat nap": [1.0, 0.0],
                }
                results = first.semantic_search("cat nap", vectors.__getitem__, top_k=1)
                self.assertEqual(results[0][0].content, "cats sleep")
                self.assertGreater(results[0][1], 0.99)
            finally:
                first.close()
                second.close()


class VectorMemoryTests(unittest.TestCase):
    def test_add_and_search_limits_results_to_session(self):
        class FakeCollection:
            def __init__(self):
                self.rows = []

            def count(self):
                return len(self.rows)

            def add(self, ids, documents, embeddings, metadatas):
                self.rows.append((ids[0], documents[0], embeddings[0], metadatas[0]))

            def query(self, **kwargs):
                matching = [
                    row
                    for row in self.rows
                    if "where" not in kwargs
                    or row[3]["session_id"] == kwargs["where"]["session_id"]
                ]
                matching = matching[: kwargs["n_results"]]
                return {
                    "ids": [[row[0] for row in matching]],
                    "documents": [[row[1] for row in matching]],
                    "metadatas": [[row[3] for row in matching]],
                    "distances": [[0.2 for _ in matching]],
                }

        collection = FakeCollection()
        memory = vector_module.VectorMemory(collection, lambda text: [1.0, 0.0])
        memory.add("private note", "session-a")
        memory.add("other note", "session-b")

        results = memory.search("note", session_id="session-a")
        self.assertEqual([result.text for result in results], ["private note"])
        self.assertEqual(results[0].metadata["session_id"], "session-a")


class MemoryManagerTests(unittest.TestCase):
    def test_manages_separate_user_sessions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            manager = manager_module.MemoryManager(
                Path(temporary_directory) / "users.sqlite3"
            )
            try:
                manager.for_user("alice").add_message("user", "Alice's private note")
                manager.for_user("bob").add_message("user", "Bob's private note")
                alice = manager.for_user("alice").get_history()
                bob = manager.for_user("bob").get_history()
                self.assertEqual([message.content for message in alice], ["Alice's private note"])
                self.assertEqual([message.content for message in bob], ["Bob's private note"])
            finally:
                manager.close()


if __name__ == "__main__":
    unittest.main()
