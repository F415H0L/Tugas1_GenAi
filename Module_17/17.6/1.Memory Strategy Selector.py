from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryRecommendation:
    strategy: str
    reason: str


def recommend_memory_strategies(
    needs_recent_context: bool = False,
    needs_long_conversation: bool = False,
    needs_entity_facts: bool = False,
    needs_cross_session_history: bool = False,
    needs_semantic_recall: bool = False,
) -> list[MemoryRecommendation]:
    """Recommend memory patterns from the product's stated requirements."""
    requirements = [
        (
            needs_recent_context,
            "WindowMemory",
            "Keeps a bounded window of the latest conversation turns.",
        ),
        (
            needs_long_conversation,
            "SummaryMemory",
            "Compresses older turns while preserving a short running summary.",
        ),
        (
            needs_entity_facts,
            "EntityMemory",
            "Retains structured facts about people, projects, and preferences.",
        ),
        (
            needs_cross_session_history,
            "PersistentSession",
            "Stores conversation history beyond the current process.",
        ),
        (
            needs_semantic_recall,
            "VectorMemory",
            "Finds relevant past messages by semantic similarity.",
        ),
    ]
    recommendations = [
        MemoryRecommendation(strategy, reason)
        for needed, strategy, reason in requirements
        if needed
    ]
    if not recommendations:
        recommendations.append(
            MemoryRecommendation(
                "WindowMemory",
                "A small recent-turn window is a practical default for chat.",
            )
        )
    return recommendations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recommend memory strategies from chat requirements."
    )
    parser.add_argument("--long-conversation", action="store_true")
    parser.add_argument("--entity-facts", action="store_true")
    parser.add_argument("--cross-session", action="store_true")
    parser.add_argument("--semantic-recall", action="store_true")
    args = parser.parse_args()
    for recommendation in recommend_memory_strategies(
        needs_recent_context=True,
        needs_long_conversation=args.long_conversation,
        needs_entity_facts=args.entity_facts,
        needs_cross_session_history=args.cross_session,
        needs_semantic_recall=args.semantic_recall,
    ):
        print(f"{recommendation.strategy}: {recommendation.reason}")


if __name__ == "__main__":
    main()
