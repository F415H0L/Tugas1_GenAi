import argparse
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from rank_bm25 import BM25Okapi


TOP_K = 3
EMBEDDING_MODEL = "text-embedding-3-small"


@dataclass(frozen=True)
class QueryMethodScores:
    query: str
    relevant_doc_ids: frozenset[str]
    bm25_precision: float
    dense_precision: float
    hyde_precision: float
    rrf_precision: float


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _doc_level_rank(
    results: list[Any],
    score_getter: Callable[[Any], float],
) -> list[Any]:
    best_by_doc: dict[str, Any] = {}
    best_scores: dict[str, float] = {}
    for result in results:
        doc_id = getattr(result, "doc_id", None) or getattr(result, "id", None)
        if not doc_id and isinstance(result, dict):
            doc_id = result.get("doc_id")
            if not doc_id:
                doc_id = result.get("id")
            if not doc_id:
                doc_id = (result.get("metadata") or {}).get("doc_id")
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("Retrieved results must include a non-empty doc_id.")
        score = float(score_getter(result))
        if doc_id not in best_scores or score > best_scores[doc_id]:
            best_by_doc[doc_id] = result
            best_scores[doc_id] = score

    return sorted(
        best_by_doc.values(),
        key=lambda result: (
            -best_scores[_result_doc_id(result)],
            _result_doc_id(result),
        ),
    )


def _ranked_result_doc_id(result: Any) -> str:
    doc_id = getattr(result, "id", None) or getattr(result, "doc_id", None)
    if not doc_id and isinstance(result, dict):
        doc_id = result.get("id") or result.get("doc_id")
    if not isinstance(doc_id, str) or not doc_id:
        raise ValueError("Ranked results must include a non-empty document ID.")
    return doc_id


def _result_doc_id(result: Any) -> str:
    return _ranked_result_doc_id(result)


def precision_at_3(results: list[Any], relevant_doc_ids: set[str]) -> float:
    if TOP_K <= 0:
        raise ValueError("TOP_K must be greater than zero.")
    top_doc_ids = [_ranked_result_doc_id(result) for result in results[:TOP_K]]
    return sum(doc_id in relevant_doc_ids for doc_id in top_doc_ids) / TOP_K


def _rank_bm25(
    query: str,
    documents: dict[str, str],
    result_type: type,
) -> list[Any]:
    doc_ids = list(documents)
    corpus = [tokenize(documents[doc_id]) for doc_id in doc_ids]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tokenize(query))
    ranked_indices = sorted(
        range(len(doc_ids)),
        key=lambda index: (-float(scores[index]), doc_ids[index]),
    )
    return [
        result_type(
            id=doc_ids[index],
            text=documents[doc_ids[index]],
            score=float(scores[index]),
        )
        for index in ranked_indices
    ]


def _embed_query(
    query: str,
    client: Any,
    embedding_model: str = EMBEDDING_MODEL,
) -> list[float]:
    response = client.embeddings.create(
        model=embedding_model,
        input=[query],
    )
    if not response.data or not response.data[0].embedding:
        raise RuntimeError("The embedding service returned an empty query vector.")
    return list(response.data[0].embedding)


def _rank_dense(
    query: str,
    collection: Any,
    client: Any,
    result_type: type,
    embedding_model: str = EMBEDDING_MODEL,
) -> list[Any]:
    count = collection.count()
    if count == 0:
        return []
    query_embedding = _embed_query(query, client, embedding_model)
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=count,
        include=["documents", "distances", "metadatas"],
    )
    documents = (result.get("documents") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    chunks = []
    for index, text in enumerate(documents):
        metadata = metadatas[index] if index < len(metadatas) else {}
        distance = float(distances[index]) if index < len(distances) else 2.0
        chunks.append(
            result_type(
                id=str(metadata.get("doc_id", "")),
                text=text,
                score=max(0.0, min(1.0, 1.0 - distance / 2.0)),
            )
        )
    return _doc_level_rank(chunks, lambda item: item.score)


def compare_retrieval_methods(
    dataset: dict[str, Any],
    collection: Any,
    client: Any,
    hyde_function: Callable[..., list[Any]],
    result_type: type,
    rrf_function: Callable[..., list[Any]],
    llm_model: str,
    embedding_model: str = EMBEDDING_MODEL,
) -> list[QueryMethodScores]:
    documents = dataset.get("documents")
    queries = dataset.get("queries")
    if not isinstance(documents, dict) or not documents:
        raise ValueError("Dataset must include a non-empty documents object.")
    if not isinstance(queries, list) or len(queries) != 10:
        raise ValueError("Dataset must include exactly 10 test queries.")

    known_doc_ids = set(documents)
    comparisons = []
    for index, case in enumerate(queries):
        query = case.get("query") if isinstance(case, dict) else None
        relevant = case.get("relevant_doc_ids") if isinstance(case, dict) else None
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Query case {index} must have a non-empty query.")
        if not isinstance(relevant, list) or not relevant:
            raise ValueError(
                f"Query case {index} must include relevant_doc_ids."
            )
        relevant_doc_ids = set(relevant)
        unknown = relevant_doc_ids - known_doc_ids
        if unknown:
            raise ValueError(
                f"Query case {index} references unknown documents: "
                f"{', '.join(sorted(unknown))}."
            )

        bm25_results = _rank_bm25(query, documents, result_type)
        dense_results = _rank_dense(
            query,
            collection,
            client,
            result_type,
            embedding_model,
        )
        hyde_chunks = hyde_function(
            query,
            collection,
            k=collection.count(),
            use_both=True,
            client=client,
            llm_model=llm_model,
            embedding_model=embedding_model,
        )
        hyde_results = _doc_level_rank(
            hyde_chunks,
            lambda item: item.score,
        )
        hyde_rrf_results = [
            result_type(
                id=_ranked_result_doc_id(item),
                text=item.text,
                score=float(item.score),
            )
            for item in hyde_results
        ]
        fused_results = rrf_function(
            [bm25_results, dense_results, hyde_rrf_results],
            k=60,
            top_n=TOP_K,
        )

        comparisons.append(
            QueryMethodScores(
                query=query,
                relevant_doc_ids=frozenset(relevant_doc_ids),
                bm25_precision=precision_at_3(bm25_results, relevant_doc_ids),
                dense_precision=precision_at_3(dense_results, relevant_doc_ids),
                hyde_precision=precision_at_3(hyde_results, relevant_doc_ids),
                rrf_precision=precision_at_3(fused_results, relevant_doc_ids),
            )
        )
        print(
            f"[{index + 1:02d}/10] completed: "
            f"BM25={comparisons[-1].bm25_precision:.3f}, "
            f"dense={comparisons[-1].dense_precision:.3f}, "
            f"HyDE={comparisons[-1].hyde_precision:.3f}, "
            f"RRF={comparisons[-1].rrf_precision:.3f}",
            flush=True,
        )
    return comparisons


def print_report(comparisons: list[QueryMethodScores]) -> None:
    if not comparisons:
        raise ValueError("comparisons must not be empty.")

    methods = (
        ("BM25", "bm25_precision"),
        ("Dense (text-embedding-3-small)", "dense_precision"),
        ("HyDE", "hyde_precision"),
        ("RRF (BM25 + dense + HyDE)", "rrf_precision"),
    )
    print("\nPrecision@3 comparison:")
    print(f"{'Method':<32}{'Mean':>8}{'Queries':>10}")
    print("-" * 50)
    means = {}
    for label, attribute in methods:
        mean = sum(getattr(item, attribute) for item in comparisons) / len(
            comparisons
        )
        means[label] = mean
        print(f"{label:<32}{mean:>8.3f}{len(comparisons):>10}")

    best_individual = max(
        means,
        key=lambda label: means[label] if label != "RRF (BM25 + dense + HyDE)" else -1,
    )
    rrf_mean = means["RRF (BM25 + dense + HyDE)"]
    print(
        f"\nRRF vs best individual method ({best_individual}): "
        f"{rrf_mean - means[best_individual]:+.3f}"
    )


def _load_module(alias: str, module_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(alias, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def _load_dataset(path: Path) -> dict[str, Any]:
    try:
        dataset = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Evaluation dataset not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Evaluation dataset is invalid JSON: {path}") from exc
    if not isinstance(dataset, dict):
        raise ValueError("Dataset root must be a JSON object.")
    return dataset


def _prepare_collection(
    dataset: dict[str, Any],
    db_path: str,
    collection_name: str,
    chunk_size: int,
    overlap: int,
    indexer_module: Any,
    chunker_module: Any,
) -> Any:
    chunks = []
    expected_records: dict[str, tuple[str, int, str, str]] = {}
    for doc_id, text in dataset["documents"].items():
        if not isinstance(doc_id, str) or not isinstance(text, str) or not text:
            raise ValueError("Corpus documents must map non-empty IDs to text.")
        for chunk in chunker_module.fixed_char_chunk(
            text,
            doc_id,
            chunk_size=chunk_size,
            overlap=overlap,
        ):
            chunk_id = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            expected_records[chunk_id] = (
                chunk.doc_id,
                chunk.chunk_index,
                chunk.text,
                EMBEDDING_MODEL,
            )
            chunks.append(chunk)

    indexer = indexer_module.RAGIndexer(
        collection_name=collection_name,
        persist_dir=db_path,
        embedding_model=EMBEDDING_MODEL,
    )
    collection = indexer._collection

    def read_records() -> dict[str, tuple[str, int, str, str]]:
        stored = collection.get(include=["documents", "metadatas"])
        return {
            item_id: (
                str(metadata.get("doc_id", "")),
                int(metadata.get("chunk_index", -1)),
                text,
                str(metadata.get("embedding_model", "")),
            )
            for item_id, metadata, text in zip(
                stored["ids"],
                stored["metadatas"],
                stored["documents"],
            )
        }

    actual_records = read_records()
    if actual_records and actual_records != expected_records:
        raise RuntimeError(
            f"Collection {collection_name!r} contains a different corpus or "
            f"embedding model. Choose a new --collection name."
        )
    if not actual_records:
        indexer.index_chunks(
            chunks,
            extra_metadata={"embedding_model": EMBEDDING_MODEL},
        )
        actual_records = read_records()
    if actual_records != expected_records:
        raise RuntimeError("The evaluation corpus was not indexed as expected.")
    return collection


def main() -> None:
    module_root = Path(__file__).resolve().parents[3]
    default_dataset = (
        module_root / "Module_15" / "15.8" / "chunk_size_eval_dataset.json"
    )
    parser = argparse.ArgumentParser(
        description=(
            "Compare BM25, text-embedding-3-small, HyDE, and their RRF fusion "
            "using Precision@3."
        )
    )
    parser.add_argument("--dataset", default=str(default_dataset))
    parser.add_argument("--db-path", default="./chroma_db")
    parser.add_argument(
        "--collection",
        default="module_16_7_rrf_small_eval",
        help="Dedicated collection indexed with text-embedding-3-small.",
    )
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--llm-model")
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
    api_key = os.getenv("SUMOPOD_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set SUMOPOD_API_KEY in .env to index and query the evaluation corpus."
        )

    try:
        import chromadb
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install chromadb openai"
        ) from exc

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1"),
    )
    llm_model = args.llm_model or os.getenv(
        "SUMOPOD_LLM_MODEL", "deepseek-v4-flash"
    )
    dataset = _load_dataset(Path(args.dataset))

    indexer_module = _load_module(
        "module_15_indexer_for_rrf_eval",
        module_root / "Module_15" / "15.3" / "1.RAG Indexer.py",
    )
    chunker_module = _load_module(
        "module_15_chunker_for_rrf_eval",
        module_root / "Module_15" / "15.2" / "1.Fixed Character Chunking.py",
    )
    hyde_module = _load_module(
        "module_16_hyde_for_rrf_eval",
        module_root / "Module_16" / "16.1" / "1.HyDE.py",
    )
    rrf_module = _load_module(
        "module_16_rrf_for_eval",
        module_root
        / "Module_16"
        / "16.3"
        / "1.Reciprocal Rank Fusion.py",
    )

    collection = _prepare_collection(
        dataset,
        args.db_path,
        args.collection,
        args.chunk_size,
        args.overlap,
        indexer_module,
        chunker_module,
    )
    comparisons = compare_retrieval_methods(
        dataset,
        collection,
        client,
        hyde_module.hyde_retrieve,
        rrf_module.RankedResult,
        rrf_module.reciprocal_rank_fusion,
        llm_model,
    )
    print_report(comparisons)


if __name__ == "__main__":
    main()