import argparse
import json
import os
from typing import Any

from pydantic import BaseModel, Field


class MetadataFilter(BaseModel):
    field: str = Field(description="Metadata field name to filter on")
    operator: str = Field(
        description="Comparison operator: eq, ne, gt, gte, lt, lte, or in"
    )
    value: Any = Field(description="Value to compare against")


class ParsedQuery(BaseModel):
    semantic_query: str = Field(
        description="The core semantic search query, stripped of filter conditions"
    )
    filters: list[MetadataFilter] = Field(
        description="Metadata filters to apply before semantic search"
    )
    explanation: str = Field(
        description="Brief explanation of what was extracted"
    )


_client: Any | None = None


def _get_client() -> tuple[Any, str]:
    global _client
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc

    load_dotenv()
    sumopod_key = os.getenv("SUMOPOD_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    api_key = sumopod_key or openai_key
    if not api_key:
        raise RuntimeError(
            "Set SUMOPOD_API_KEY or OPENAI_API_KEY in the environment or .env file."
        )

    if _client is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install dependencies with: pip install openai") from exc

        base_url = (
            os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
            if sumopod_key
            else None
        )
        _client = OpenAI(api_key=api_key, base_url=base_url)

    default_model = (
        os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
        if sumopod_key
        else "gpt-4o"
    )
    return _client, default_model


def self_query_parse(
    natural_language_query: str,
    available_metadata_fields: dict[str, str],
    client: Any | None = None,
    model: str | None = None,
) -> ParsedQuery:
    """Parse a natural-language query into semantic text and metadata filters."""
    if not natural_language_query.strip():
        raise ValueError("natural_language_query must not be empty.")
    if not available_metadata_fields:
        raise ValueError("available_metadata_fields must not be empty.")

    if client is None:
        client, configured_model = _get_client()
        model = model or configured_model
    else:
        model = model or os.getenv("SUMOPOD_LLM_MODEL", "gpt-4o")

    fields_desc = "\n".join(
        f"  - {name}: {description}"
        for name, description in available_metadata_fields.items()
    )
    response = client.chat.completions.create(
        model=model,
        max_tokens=512,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You parse natural-language queries into structured search "
                    "queries. Extract the core semantic intent and any metadata "
                    "filters. Use only the available metadata fields and the "
                    "operators eq, ne, gt, gte, lt, lte, and in.\n"
                    f"Available metadata fields:\n{fields_desc}\n"
                    "Return JSON with semantic_query (string), filters (array "
                    "of field/operator/value objects), and explanation (string)."
                ),
            },
            {"role": "user", "content": natural_language_query},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("The model returned an empty parsed query.")
    try:
        payload = json.loads(content)
        parsed = ParsedQuery(**payload)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError("The model returned an invalid parsed query.") from exc

    allowed_fields = set(available_metadata_fields)
    supported_operators = {"eq", "ne", "gt", "gte", "lt", "lte", "in"}
    for metadata_filter in parsed.filters:
        if metadata_filter.field not in allowed_fields:
            raise ValueError(
                f"The model returned an unavailable metadata field: "
                f"{metadata_filter.field!r}."
            )
        if metadata_filter.operator not in supported_operators:
            raise ValueError(
                f"The model returned an unsupported operator: "
                f"{metadata_filter.operator!r}."
            )
    return parsed


def apply_filters_to_chroma(
    filters: list[MetadataFilter],
) -> dict[str, Any] | None:
    """Convert parsed filters into a ChromaDB where clause."""
    if not filters:
        return None

    operator_map = {
        "eq": "$eq",
        "ne": "$ne",
        "gt": "$gt",
        "gte": "$gte",
        "lt": "$lt",
        "lte": "$lte",
        "in": "$in",
    }
    clauses = []
    for metadata_filter in filters:
        if metadata_filter.operator not in operator_map:
            raise ValueError(
                f"Unsupported metadata operator: {metadata_filter.operator!r}."
            )
        if not metadata_filter.field:
            raise ValueError("Metadata filter field must not be empty.")
        if metadata_filter.operator == "in" and not isinstance(
            metadata_filter.value, list
        ):
            raise ValueError("The 'in' operator requires a list value.")
        clauses.append(
            {
                metadata_filter.field: {
                    operator_map[metadata_filter.operator]: metadata_filter.value
                }
            }
        )

    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


METADATA_FIELDS = {
    "category": "Document category: tutorial, reference, case_study, benchmark",
    "year": "Publication year as integer (e.g. 2024)",
    "language": "Programming language: python, javascript, rust, etc.",
    "difficulty": "Content difficulty: beginner, intermediate, advanced",
}

EXAMPLE_QUERIES = [
    "Find Python tutorials about RAG from 2024",
    "Advanced benchmarks comparing LLM retrieval methods",
    "Beginner-friendly introduction to vector databases",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse natural-language queries into ChromaDB metadata filters."
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Natural-language search query; prompted when omitted.",
    )
    parser.add_argument(
        "--examples",
        action="store_true",
        help="Run the three example queries from the guide.",
    )
    args = parser.parse_args()
    if args.examples and args.query:
        parser.error("query cannot be combined with --examples.")
    queries = EXAMPLE_QUERIES if args.examples else [
        args.query or input("Masukkan query: ").strip()
    ]
    if any(not query for query in queries):
        parser.error("query must not be empty.")

    for query in queries:
        parsed = self_query_parse(query, METADATA_FIELDS)
        chroma_filter = apply_filters_to_chroma(parsed.filters)
        print(f"Query: {query}")
        print(f"Semantic query: {parsed.semantic_query}")
        print(f"Chroma filter: {json.dumps(chroma_filter, ensure_ascii=False)}")
        print(f"Explanation: {parsed.explanation}\n")


if __name__ == "__main__":
    main()