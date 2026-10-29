from dataclasses import dataclass


@dataclass(frozen=True)
class VectorDatabaseChoice:
    requirement: str
    best_choice: str
    reason: str


choices = [
    VectorDatabaseChoice(
        requirement="Local development, simple setup",
        best_choice="ChromaDB",
        reason="Runs locally with minimal configuration.",
    ),
    VectorDatabaseChoice(
        requirement="Production, managed, no operations",
        best_choice="Pinecone",
        reason="Managed service with no vector infrastructure to operate.",
    ),
    VectorDatabaseChoice(
        requirement="Hybrid BM25 + vector search",
        best_choice="Weaviate",
        reason="Supports keyword and vector search in one database.",
    ),
    VectorDatabaseChoice(
        requirement="Already using PostgreSQL",
        best_choice="pgvector",
        reason="Adds vector similarity search directly to PostgreSQL.",
    ),
    VectorDatabaseChoice(
        requirement="Maximum scale, self-hosted",
        best_choice="Qdrant or Weaviate",
        reason="Suitable choices when operating the infrastructure yourself.",
    ),
]


def choose_vector_database(requirement: str) -> VectorDatabaseChoice:
    """Return the recommended database for a requirement."""
    normalized_requirement = requirement.strip().lower()
    for choice in choices:
        if choice.requirement.lower() == normalized_requirement:
            return choice
    raise ValueError(
        "Unknown requirement. Choose one of: "
        + ", ".join(choice.requirement for choice in choices)
    )


def print_decision_guide() -> None:
    print(f"{'Requirement':<38}Best choice")
    print("-" * 60)
    for choice in choices:
        print(f"{choice.requirement:<38}{choice.best_choice}")

    print(
        "\nDecision rule: Start with ChromaDB in development. "
        "When moving to production, choose Pinecone for zero infrastructure "
        "operations, or Weaviate/Qdrant for hybrid search or self-hosting."
    )


if __name__ == "__main__":
    print_decision_guide()

    recommendation = choose_vector_database("Production, managed, no operations")
    print(f"\nExample recommendation: {recommendation.best_choice}")
    print(f"Reason: {recommendation.reason}")