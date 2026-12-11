import argparse
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


TOP_K = 3
QUERY_TYPES = (
    "process_or_method",
    "purpose_or_reason",
    "definition_or_fact",
    "process_or_method",
    "definition_or_fact",
    "process_or_method",
    "process_or_method",
    "purpose_or_reason",
    "purpose_or_reason",
    "purpose_or_reason",
)


@dataclass(frozen=True)
class QueryComparison:
    query: str
    query_type: str
    relevant_doc_ids: frozenset[str]
    baseline_doc_ids: tuple[str, ...]
    hyde_doc_ids: tuple[str, ...]
    baseline_precision: float
    hyde_precision: float

    @property
    def delta(self) -> float:
        return self.hyde_precision - self.baseline_precision


def _result_doc_id(result: Any) -> str:
    if isinstance(result, dict):
        doc_id = result.get("doc_id")
        if not doc_id:
            metadata = result.get("metadata") or {}
            doc_id = metadata.get("doc_id")
    else:
        doc_id = getattr(result, "doc_id", None)
        if not doc_id:
            metadata = getattr(result, "metadata", {}) or {}
            doc_id = metadata.get("doc_id")
    if not isinstance(doc_id, str) or not doc_id:
        raise ValueError("Every retrieved result must include a non-empty doc_id.")
    return doc_id


def _ranked_unique_doc_ids(results: list[Any], k: int) -> tuple[str, ...]:
    unique_ids = []
    seen = set()
    for result in results:
        doc_id = _result_doc_id(result)
        if doc_id not in seen:
            seen.add(doc_id)
            unique_ids.append(doc_id)
        if len(unique_ids) == k:
            break
    return tuple(unique_ids)


def precision_at_k(
    results: list[Any],
    relevant_doc_ids: set[str] | frozenset[str],
    k: int = TOP_K,
) -> float:
    """Calculate document-level Precision@k, counting each doc once."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    ranked_doc_ids = _ranked_unique_doc_ids(results, k)
    relevant_hits = sum(doc_id in relevant_doc_ids for doc_id in ranked_doc_ids)
    return relevant_hits / k


def run_hyde_comparison(
    dataset: dict[str, Any],
    retriever: Any,
    hyde_function: Callable[..., list[Any]],
    k: int = TOP_K,
) -> list[QueryComparison]:
    """Compare direct retrieval with HyDE for the dataset's ten queries."""
    if k != TOP_K:
        raise ValueError("This exercise compares Precision@3, so k must be 3.")
    queries = dataset.get("queries")
    documents = dataset.get("documents")
    if not isinstance(queries, list) or len(queries) != 10:
        raise ValueError("The evaluation dataset must contain exactly 10 queries.")
    if not isinstance(documents, dict) or not documents:
        raise ValueError("The evaluation dataset must include its document corpus.")
    if not callable(getattr(retriever, "retrieve", None)):
        raise TypeError("retriever must provide a retrieve(query, k=...) method.")

    known_doc_ids = set(documents)
    comparisons = []
    for index, case in enumerate(queries):
        if not isinstance(case, dict):
            raise ValueError(f"Query case {index} must be a JSON object.")
        query = case.get("query")
        relevant = case.get("relevant_doc_ids")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Query case {index} must have a non-empty query.")
        if (
            not isinstance(relevant, list)
            or not relevant
            or any(not isinstance(doc_id, str) for doc_id in relevant)
        ):
            raise ValueError(
                f"Query case {index} must have a non-empty relevant_doc_ids list."
            )
        relevant_doc_ids = frozenset(relevant)
        unknown_ids = relevant_doc_ids - known_doc_ids
        if unknown_ids:
            raise ValueError(
                f"Query case {index} references unknown documents: "
                f"{', '.join(sorted(unknown_ids))}."
            )

        baseline_results = retriever.retrieve(query, k=TOP_K)
        hyde_results = hyde_function(
            query,
            retriever,
            k=TOP_K,
            use_both=True,
        )
        baseline_ids = _ranked_unique_doc_ids(baseline_results, TOP_K)
        hyde_ids = _ranked_unique_doc_ids(hyde_results, TOP_K)
        query_type = case.get("query_type", QUERY_TYPES[index])
        if not isinstance(query_type, str) or not query_type.strip():
            raise ValueError(f"Query case {index} has an invalid query_type.")

        comparisons.append(
            QueryComparison(
                query=query,
                query_type=query_type,
                relevant_doc_ids=relevant_doc_ids,
                baseline_doc_ids=baseline_ids,
                hyde_doc_ids=hyde_ids,
                baseline_precision=precision_at_k(
                    baseline_results,
                    relevant_doc_ids,
                    TOP_K,
                ),
                hyde_precision=precision_at_k(
                    hyde_results,
                    relevant_doc_ids,
                    TOP_K,
                ),
            )
        )
    return comparisons


def print_comparison_report(comparisons: list[QueryComparison]) -> None:
    if not comparisons:
        raise ValueError("comparisons must not be empty.")

    baseline_mean = sum(
        result.baseline_precision for result in comparisons
    ) / len(comparisons)
    hyde_mean = sum(
        result.hyde_precision for result in comparisons
    ) / len(comparisons)

    print(f"Precision@{TOP_K} by query:")
    print(f"{'Query type':<24}{'Baseline':>10}{'HyDE':>10}{'Delta':>10}")
    print("-" * 54)
    for result in comparisons:
        print(
            f"{result.query_type:<24}"
            f"{result.baseline_precision:>10.3f}"
            f"{result.hyde_precision:>10.3f}"
            f"{result.delta:>10.3f}"
        )

    print("\nOverall:")
    print(f"  Without HyDE: {baseline_mean:.3f}")
    print(f"  With HyDE:    {hyde_mean:.3f}")
    print(f"  Delta:        {hyde_mean - baseline_mean:+.3f}")

    grouped: dict[str, list[QueryComparison]] = {}
    for result in comparisons:
        grouped.setdefault(result.query_type, []).append(result)
    type_deltas = {
        query_type: sum(result.delta for result in results) / len(results)
        for query_type, results in grouped.items()
    }

    print("\nAverage Precision@3 delta by query type:")
    for query_type, delta in sorted(
        type_deltas.items(),
        key=lambda item: (-item[1], item[0]),
    ):
        print(f"  {query_type:<22} {delta:+.3f} (n={len(grouped[query_type])})")

    best_type = max(type_deltas, key=type_deltas.get)
    if type_deltas[best_type] > 0:
        print(f"\nMost benefit in this test set: {best_type}")
    else:
        print("\nNo query type improved on average in this test set.")


def _load_module(alias: str, module_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(alias, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def _load_and_validate_dataset(path: Path) -> dict[str, Any]:
    try:
        dataset = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Evaluation dataset not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Evaluation dataset is not valid JSON: {path}") from exc
    if not isinstance(dataset, dict):
        raise ValueError("Evaluation dataset root must be a JSON object.")
    return dataset


def _index_eval_corpus(
    dataset: dict[str, Any],
    db_path: str,
    collection_name: str,
    chunk_size: int,
    overlap: int,
    indexer_module: Any,
    chunker_module: Any,
) -> Any:
    documents = dataset["documents"]
    chunks = []
    expected_records: dict[str, tuple[str, int, str]] = {}
    for doc_id, text in documents.items():
        if not isinstance(doc_id, str) or not isinstance(text, str) or not text:
            raise ValueError("Corpus documents must map non-empty IDs to text.")
        doc_chunks = chunker_module.fixed_char_chunk(
            text,
            doc_id,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        for chunk in doc_chunks:
            chunk_id = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            expected_records[chunk_id] = (
                chunk.doc_id,
                chunk.chunk_index,
                chunk.text,
            )
            chunks.append(chunk)

    indexer = indexer_module.RAGIndexer(
        collection_name=collection_name,
        persist_dir=db_path,
    )
    collection = indexer._collection
    stored = collection.get(include=["documents", "metadatas"])
    actual_records = {
        item_id: (
            str(metadata.get("doc_id", "")),
            int(metadata.get("chunk_index", -1)),
            text,
        )
        for item_id, metadata, text in zip(
            stored["ids"],
            stored["metadatas"],
            stored["documents"],
        )
    }

    if actual_records and actual_records != expected_records:
        raise RuntimeError(
            f"Collection {collection_name!r} contains a different corpus. "
            "Choose a new --collection name for this experiment."
        )
    if not actual_records:
        indexer.index_chunks(chunks)
        stored = collection.get(include=["documents", "metadatas"])
        actual_records = {
            item_id: (
                str(metadata.get("doc_id", "")),
                int(metadata.get("chunk_index", -1)),
                text,
            )
            for item_id, metadata, text in zip(
                stored["ids"],
                stored["metadatas"],
                stored["documents"],
            )
        }
    if actual_records != expected_records:
        raise RuntimeError("The evaluation corpus was not indexed as expected.")
    return collection


def main() -> None:
    module_root = Path(__file__).resolve().parents[3]
    default_dataset = (
        module_root / "Module_15" / "15.8" / "chunk_size_eval_dataset.json"
    )
    parser = argparse.ArgumentParser(
        description="Compare Module 15 retrieval with and without HyDE."
    )
    parser.add_argument("--dataset", default=str(default_dataset))
    parser.add_argument("--db-path", default="./chroma_db")
    parser.add_argument(
        "--collection",
        default="module_16_7_hyde_eval",
        help="Dedicated collection used for this evaluation corpus.",
    )
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    args = parser.parse_args()
    if args.chunk_size <= 0 or args.overlap < 0 or args.overlap >= args.chunk_size:
        parser.error("--chunk-size must be positive and overlap must be smaller.")

    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc
    load_dotenv()
    if not os.getenv("SUMOPOD_API_KEY"):
        raise RuntimeError(
            "Set SUMOPOD_API_KEY in .env to index the corpus and run retrieval."
        )

    try:
        import chromadb  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install chromadb"
        ) from exc

    dataset = _load_and_validate_dataset(Path(args.dataset))
    indexer_module = _load_module(
        "module_15_rag_indexer_for_hyde_eval",
        module_root / "Module_15" / "15.3" / "1.RAG Indexer.py",
    )
    chunker_module = _load_module(
        "module_15_fixed_chunking_for_hyde_eval",
        module_root / "Module_15" / "15.2" / "1.Fixed Character Chunking.py",
    )
    retriever_module = _load_module(
        "module_15_retriever_for_hyde_eval",
        module_root
        / "Module_15"
        / "15.4"
        / "1.Retrieval with Metadata Filtering.py",
    )
    hyde_module = _load_module(
        "module_16_hyde_for_eval",
        module_root / "Module_16" / "16.1" / "1.HyDE.py",
    )

    collection = _index_eval_corpus(
        dataset,
        args.db_path,
        args.collection,
        args.chunk_size,
        args.overlap,
        indexer_module,
        chunker_module,
    )
    retriever = retriever_module.RAGRetriever(collection)
    comparisons = run_hyde_comparison(
        dataset,
        retriever,
        hyde_module.hyde_retrieve,
    )
    print_comparison_report(comparisons)


if __name__ == "__main__":
    main()