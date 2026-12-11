from __future__ import annotations

import argparse
from typing import Any


class WindowMemory:
    """Keep the most recent conversation messages within a turn window."""

    def __init__(self, max_turns: int = 10, chars_per_token: int = 4) -> None:
        if max_turns <= 0:
            raise ValueError("max_turns must be greater than zero.")
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be greater than zero.")
        self.max_turns = max_turns
        self.chars_per_token = chars_per_token
        self._messages: list[dict[str, str]] = []

    def add_message(self, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'.")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must not be empty.")
        self._messages.append({"role": role, "content": content})
        self._messages = self._messages[-self.max_turns * 2 :]

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        if not user_message.strip() or not assistant_message.strip():
            raise ValueError("Both messages in a turn must not be empty.")
        self._messages.extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ]
        )
        self._messages = self._messages[-self.max_turns * 2 :]

    def get_messages(self) -> list[dict[str, str]]:
        return [message.copy() for message in self._messages]

    def estimate_tokens(self) -> int:
        return sum(
            len(message["content"]) for message in self._messages
        ) // self.chars_per_token

    def clear(self) -> None:
        self._messages.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="Demonstrate recent-turn memory.")
    parser.add_argument("--max-turns", type=int, default=2)
    args = parser.parse_args()
    memory = WindowMemory(max_turns=args.max_turns)
    memory.add_turn("What is RAG?", "RAG combines retrieval and generation.")
    memory.add_turn("Why use it?", "It grounds answers in retrieved context.")
    memory.add_turn("What is a retriever?", "It finds relevant source material.")
    print(f"Messages retained: {len(memory.get_messages())}")
    print(f"Estimated tokens: {memory.estimate_tokens()}")
    for message in memory.get_messages():
        print(f"{message['role']}: {message['content']}")


if __name__ == "__main__":
    main()
