import time
from dataclasses import dataclass
from statistics import mean

import chromadb
from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class BenchmarkResult:
    document_count: int
    query_count: int
    average_latency_ms: float
    p95_latency_ms: float
    throughput_results_per_second: float


class VectorDBBenchmark:
    def __init__(
        self,
        document_count: int = 1_000,
        query_count: int = 100,
        results_per_query: int = 5,
    ) -> None:
        if document_count < 1:
            raise ValueError("document_count must be at least 1")
        if query_count < 1:
            raise ValueError("query_count must be at least 1")
        if results_per_query < 1 or results_per_query > document_count:
            raise ValueError(
                "results_per_query must be between 1 and document_count"
            )

        self.document_count = document_count
        self.query_count = query_count
        self.results_per_query = results_per_query
        self.embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(
            name="benchmark_documents",
            metadata={"hnsw:space": "cosine"},
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def insert_documents(self) -> None:
        documents = [
            (
                f"Mock document {index}: This document discusses topic "
                f"{index % 20}, category {index % 5}, and benchmark item "
                f"{index}."
            )
            for index in range(self.document_count)
        ]
        self.collection.add(
            ids=[f"doc_{index}" for index in range(self.document_count)],
            documents=documents,
            embeddings=self._embed(documents),
            metadatas=[
                {"topic": index % 20, "category": index % 5}
                for index in range(self.document_count)
            ],
        )

    def run_queries(self) -> BenchmarkResult:
        query_texts = [
            f"Find documents about topic {index % 20} in category {index % 5}."
            for index in range(self.query_count)
        ]
        query_vectors = self._embed(query_texts)
        latencies_seconds: list[float] = []
        total_results = 0

        for query_vector in query_vectors:
            started_at = time.perf_counter()
            results = self.collection.query(
                query_embeddings=[query_vector],
                n_results=self.results_per_query,
                include=["documents"],
            )
            elapsed = time.perf_counter() - started_at
            latencies_seconds.append(elapsed)
            total_results += len(results["documents"][0])

        sorted_latencies = sorted(latencies_seconds)
        percentile_position = 0.95 * (len(sorted_latencies) - 1)
        lower_index = int(percentile_position)
        upper_index = min(lower_index + 1, len(sorted_latencies) - 1)
        fraction = percentile_position - lower_index
        p95_seconds = sorted_latencies[lower_index] + fraction * (
            sorted_latencies[upper_index] - sorted_latencies[lower_index]
        )

        total_query_time = sum(latencies_seconds)
        return BenchmarkResult(
            document_count=self.document_count,
            query_count=self.query_count,
            average_latency_ms=mean(latencies_seconds) * 1_000,
            p95_latency_ms=p95_seconds * 1_000,
            throughput_results_per_second=(
                total_results / total_query_time
                if total_query_time > 0
                else 0.0
            ),
        )

    def run(self) -> BenchmarkResult:
        self.insert_documents()
        return self.run_queries()


if __name__ == "__main__":
    benchmark = VectorDBBenchmark()
    result = benchmark.run()
    print("VectorDBBenchmark")
    print(f"Documents inserted: {result.document_count}")
    print(f"Queries executed: {result.query_count}")
    print(f"Average query latency: {result.average_latency_ms:.3f} ms")
    print(f"95th percentile latency: {result.p95_latency_ms:.3f} ms")
    print(
        "Throughput: "
        f"{result.throughput_results_per_second:.2f} results/second"
    )