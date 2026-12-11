from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memory_common import get_sumopod_client


class SummaryMemory:
    """Compress older turns into a running summary and keep recent turns intact."""

    def __init__(
        self,
        max_recent_turns: int = 6,
        summarizer: Callable[[str, list[dict[str, str]]], str] | None = None,
    ) -> None:
        if max_recent_turns <= 0:
            raise ValueError("max_recent_turns must be greater than zero.")
        self.max_recent_turns = max_recent_turns
        self.summarizer = summarizer
        self.summary = ""
        self._turns: list[tuple[str, str]] = []

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        if not user_message.strip() or not assistant_message.strip():
            raise ValueError("Both messages in a turn must not be empty.")
        updated_turns = self._turns + [(user_message, assistant_message)]
        if len(updated_turns) > self.max_recent_turns:
            overflow = updated_turns[: -self.max_recent_turns]
            updated_summary = self._summarize(overflow)
            self.summary = updated_summary
            updated_turns = updated_turns[-self.max_recent_turns :]
        self._turns = updated_turns

    def _summarize(self, turns: list[tuple[str, str]]) -> str:
        messages = [
            {"role": role, "content": text}
            for user_text, assistant_text in turns
            for role, text in (("user", user_text), ("assistant", assistant_text))
        ]
        if self.summarizer is not None:
            result = self.summarizer(self.summary, messages)
        else:
            result = self._llm_summary(self.summary, messages)
        if not isinstance(result, str) or not result.strip():
            raise RuntimeError("The summarizer returned an empty summary.")
        return result.strip()

    def _llm_summary(
        self, previous_summary: str, messages: list[dict[str, str]]
    ) -> str:
        client, model = get_sumopod_client()
        conversation = "\n".join(
            f"{message['role']}: {message['content']}" for message in messages
        )
        response = client.chat.completions.create(
            model=model,
            max_tokens=512,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Update the conversation memory. Preserve user preferences, "
                        "decisions, facts, and unresolved tasks. Be concise and do "
                        "not invent details."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Previous summary:\n{previous_summary or '(none)'}\n\n"
                        f"New conversation:\n{conversation}"
                    ),
                },
            ],
        )
        if not response.choices or not response.choices[0].message.content:
            raise RuntimeError("The model returned an empty summary.")
        return response.choices[0].message.content

    def get_messages(self) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self.summary:
            messages.append(
                {"role": "system", "content": f"Conversation summary: {self.summary}"}
            )
        for user_text, assistant_text in self._turns:
            messages.extend(
                [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": assistant_text},
                ]
            )
        return messages


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demonstrate rolling conversation-summary memory."
    )
    parser.add_argument("--max-recent-turns", type=int, default=2)
    args = parser.parse_args()
    memory = SummaryMemory(max_recent_turns=args.max_recent_turns)
    memory.add_turn("I am building a RAG assistant.", "I can help with its design.")
    memory.add_turn("Use SQLite for local session history.", "I will remember that.")
    memory.add_turn("Keep the recent turns too.", "The summary and recent turns are kept.")
    for message in memory.get_messages():
        print(f"{message['role']}: {message['content']}")


if __name__ == "__main__":
    main()
