import argparse
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


METADATA_SCHEMA = {
    "category": (
        "Document category. Use one canonical value: tutorial, reference, "
        "case_study, or benchmark."
    ),
    "year": "Publication year as an integer.",
    "language": (
        "Programming language. Use canonical lowercase names such as "
        "python, javascript, or rust."
    ),
    "difficulty": (
        "Content difficulty. Use one canonical lowercase value: beginner, "
        "intermediate, or advanced."
    ),
    "source": (
        "Source or publisher. Use canonical lowercase values such as arxiv, "
        "official_docs, or engineering_blog."
    ),
}

TEST_CASES = [
    {
        "query": "Find a beginner Python tutorial about RAG published in 2024.",
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "tutorial"},
            {"field": "difficulty", "operator": "eq", "value": "beginner"},
            {"field": "language", "operator": "eq", "value": "python"},
            {"field": "year", "operator": "eq", "value": 2024},
        ],
    },
    {
        "query": "Find advanced Rust benchmarks on vector database retrieval from 2023.",
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "benchmark"},
            {"field": "difficulty", "operator": "eq", "value": "advanced"},
            {"field": "language", "operator": "eq", "value": "rust"},
            {"field": "year", "operator": "eq", "value": 2023},
        ],
    },
    {
        "query": "Show tutorials about recursive chunking in JavaScript published since 2022.",
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "tutorial"},
            {"field": "language", "operator": "eq", "value": "javascript"},
            {"field": "year", "operator": "gte", "value": 2022},
        ],
    },
    {
        "query": "Find Python reference material about embeddings published after 2021.",
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "reference"},
            {"field": "language", "operator": "eq", "value": "python"},
            {"field": "year", "operator": "gt", "value": 2021},
        ],
    },
    {
        "query": "Find a case study on hybrid search from arXiv published in 2024.",
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "case_study"},
            {"field": "source", "operator": "eq", "value": "arxiv"},
            {"field": "year", "operator": "eq", "value": 2024},
        ],
    },
    {
        "query": "Find a beginner tutorial about ChromaDB from official docs.",
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "tutorial"},
            {"field": "difficulty", "operator": "eq", "value": "beginner"},
            {"field": "source", "operator": "eq", "value": "official_docs"},
        ],
    },
    {
        "query": (
            "Find advanced Python tutorials about reranking from an "
            "engineering blog."
        ),
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "tutorial"},
            {"field": "difficulty", "operator": "eq", "value": "advanced"},
            {"field": "language", "operator": "eq", "value": "python"},
            {"field": "source", "operator": "eq", "value": "engineering_blog"},
        ],
    },
    {
        "query": "Find advanced Rust benchmarks on RAG evaluation published before 2025.",
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "benchmark"},
            {"field": "difficulty", "operator": "eq", "value": "advanced"},
            {"field": "language", "operator": "eq", "value": "rust"},
            {"field": "year", "operator": "lt", "value": 2025},
        ],
    },
    {
        "query": (
            "Find intermediate JavaScript tutorials about metadata filtering "
            "from 2023."
        ),
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "tutorial"},
            {"field": "difficulty", "operator": "eq", "value": "intermediate"},
            {"field": "language", "operator": "eq", "value": "javascript"},
            {"field": "year", "operator": "eq", "value": 2023},
        ],
    },
    {
        "query": (
            "Find reference documentation for reciprocal rank fusion from "
            "official docs since 2020."
        ),
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "reference"},
            {"field": "source", "operator": "eq", "value": "official_docs"},
            {"field": "year", "operator": "gte", "value": 2020},
        ],
    },
    {
        "query": "Find a beginner case study on multi-hop retrieval using Python.",
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "case_study"},
            {"field": "difficulty", "operator": "eq", "value": "beginner"},
            {"field": "language", "operator": "eq", "value": "python"},
        ],
    },
    {
        "query": "Find advanced arXiv benchmarks on LLM retrieval after 2022.",
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "benchmark"},
            {"field": "difficulty", "operator": "eq", "value": "advanced"},
            {"field": "source", "operator": "eq", "value": "arxiv"},
            {"field": "year", "operator": "gt", "value": 2022},
        ],
    },
    {
        "query": (
            "Find JavaScript tutorials about query expansion from an "
            "engineering blog before 2024."
        ),
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "tutorial"},
            {"field": "language", "operator": "eq", "value": "javascript"},
            {"field": "source", "operator": "eq", "value": "engineering_blog"},
            {"field": "year", "operator": "lt", "value": 2024},
        ],
    },
    {
        "query": (
            "Find intermediate Python reference material about prompt "
            "grounding from official docs."
        ),
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "reference"},
            {"field": "difficulty", "operator": "eq", "value": "intermediate"},
            {"field": "language", "operator": "eq", "value": "python"},
            {"field": "source", "operator": "eq", "value": "official_docs"},
        ],
    },
    {
        "query": (
            "Find a Rust case study about hybrid RAG from arXiv published "
            "in 2025."
        ),
        "expected_filters": [
            {"field": "category", "operator": "eq", "value": "case_study"},
            {"field": "language", "operator": "eq", "value": "rust"},
            {"field": "source", "operator": "eq", "value": "arxiv"},
            {"field": "year", "operator": "eq", "value": 2025},
        ],
    },
]


@dataclass(frozen=True)
class QueryVerification:
    query: str
    semantic_query: str
    expected_filters: list[dict[str, Any]]
    actual_filters: list[dict[str, Any]]
    passed: bool
    message: str


def _normalize_value(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().casefold().replace("-", "_").replace(" ", "_")
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return sorted(_normalize_value(item) for item in value)
    return value


def _canonical_filters(
    filters: list[dict[str, Any]],
) -> list[tuple[str, str, str]]:
    return sorted(
        (
            str(item["field"]),
            str(item["operator"]),
            json.dumps(_normalize_value(item["value"]), sort_keys=True),
        )
        for item in filters
    )


def verify_parsed_query(
    case: dict[str, Any],
    parsed: Any,
) -> QueryVerification:
    semantic_query = getattr(parsed, "semantic_query", "")
    parsed_filters = getattr(parsed, "filters", None)
    if not isinstance(semantic_query, str) or not semantic_query.strip():
        return QueryVerification(
            query=case["query"],
            semantic_query=str(semantic_query),
            expected_filters=case["expected_filters"],
            actual_filters=[],
            passed=False,
            message="Semantic query is empty.",
        )
    if not isinstance(parsed_filters, list):
        return QueryVerification(
            query=case["query"],
            semantic_query=semantic_query,
            expected_filters=case["expected_filters"],
            actual_filters=[],
            passed=False,
            message="Parsed filters are not a list.",
        )

    actual_filters = [
        {
            "field": item.field,
            "operator": item.operator,
            "value": item.value,
        }
        for item in parsed_filters
    ]
    passed = _canonical_filters(actual_filters) == _canonical_filters(
        case["expected_filters"]
    )
    return QueryVerification(
        query=case["query"],
        semantic_query=semantic_query,
        expected_filters=case["expected_filters"],
        actual_filters=actual_filters,
        passed=passed,
        message="Filters match." if passed else "Extracted filters differ from expected.",
    )


def run_self_query_tests(
    parser_function: Callable[..., Any],
    client: Any | None = None,
    model: str | None = None,
) -> list[QueryVerification]:
    if len(TEST_CASES) != 15:
        raise RuntimeError("The self-query exercise must contain exactly 15 cases.")

    verifications = []
    for index, case in enumerate(TEST_CASES, start=1):
        try:
            parsed = parser_function(
                case["query"],
                METADATA_SCHEMA,
                client=client,
                model=model,
            )
        except ValueError as exc:
            verification = QueryVerification(
                query=case["query"],
                semantic_query="",
                expected_filters=case["expected_filters"],
                actual_filters=[],
                passed=False,
                message=f"Query parsing failed: {exc}",
            )
            verifications.append(verification)
            print(f"[{index:02d}/15] FAIL {case['query']}")
            print(f"  {verification.message}")
            continue

        verification = verify_parsed_query(case, parsed)
        verifications.append(verification)
        print(
            f"[{index:02d}/15] "
            f"{'PASS' if verification.passed else 'FAIL'} "
            f"{case['query']}"
        )
        print(f"  Semantic: {verification.semantic_query}")
        print(f"  Filters:  {verification.actual_filters}")
        if not verification.passed:
            print(f"  Expected: {verification.expected_filters}")
    return verifications


def _load_self_query_module() -> Any:
    module_path = (
        Path(__file__).resolve().parents[2]
        / "16.2"
        / "1.Self-Query Retrieval.py"
    )
    spec = importlib.util.spec_from_file_location(
        "module_16_self_query_for_exercise",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load self-query module from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse and verify 15 self-query cases using an LLM."
    )
    parser.add_argument("--model", help="Optional LLM model override.")
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc
    load_dotenv()
    if not (os.getenv("SUMOPOD_API_KEY") or os.getenv("OPENAI_API_KEY")):
        raise RuntimeError(
            "Set SUMOPOD_API_KEY or OPENAI_API_KEY in .env before running."
        )

    self_query_module = _load_self_query_module()
    results = run_self_query_tests(
        self_query_module.self_query_parse,
        model=args.model,
    )
    passed = sum(result.passed for result in results)
    print(f"\nFilter verification: {passed}/{len(results)} passed.")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()