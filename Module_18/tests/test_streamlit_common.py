from __future__ import annotations

import sys
import unittest
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from streamlit_common import (
    SessionAnalytics,
    cosine_similarity,
    rank_documents,
    serialize_messages,
    text_chunks,
)


class ChunkingTests(unittest.TestCase):
    def test_chunks_cover_text_with_overlap(self):
        chunks = text_chunks("abcdefghij", size=6, overlap=2)
        self.assertEqual(chunks, ["abcdef", "efghij"])

    def test_rejects_invalid_overlap(self):
        with self.assertRaises(ValueError):
            text_chunks("some text", size=5, overlap=5)


class RetrievalTests(unittest.TestCase):
    def test_cosine_similarity_handles_zero_vectors_and_dimensions(self):
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)
        with self.assertRaises(ValueError):
            cosine_similarity([1.0], [1.0, 2.0])

    def test_rank_documents_orders_by_similarity(self):
        docs = [
            {"text": "orthogonal", "embedding": [0.0, 1.0]},
            {"text": "matching", "embedding": [1.0, 0.0]},
        ]
        result = rank_documents([1.0, 0.0], docs, 1)
        self.assertEqual(result[0]["text"], "matching")
        self.assertEqual(result[0]["score"], 1.0)


class UtilityTests(unittest.TestCase):
    def test_serializes_only_chat_fields(self):
        result = serialize_messages(
            [{"role": "user", "content": "Halo", "ignored": "field"}]
        )
        self.assertIn('"Halo"', result)
        self.assertNotIn("ignored", result)
        with self.assertRaises(ValueError):
            serialize_messages([{"role": "system", "content": "not allowed"}])

    def test_analytics_calculates_average_latency_and_tokens(self):
        analytics = SessionAnalytics()
        self.assertEqual(analytics.average_retrieval_seconds, 0.0)
        analytics.record("Halo teman", "Jawaban singkat", 0.2)
        analytics.record("Pertanyaan kedua", "Jawaban", 0.4)
        self.assertEqual(analytics.total_queries, 2)
        self.assertEqual(analytics.estimated_tokens, 7)
        self.assertAlmostEqual(analytics.average_retrieval_seconds, 0.3)


if __name__ == "__main__":
    unittest.main()
