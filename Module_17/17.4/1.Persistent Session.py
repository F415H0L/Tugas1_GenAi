from __future__ import annotations

import argparse
import math
import sqlite3
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memory_common import MemoryMessage


class PersistentSession:
    """Store and search one conversation session in a local SQLite database."""

    def __init__(self, database_path: str | Path, session_id: str) -> None:
        if not session_id.strip():
            raise ValueError("session_id must not be empty.")
        self.session_id = session_id
        self._connection = sqlite3.connect(str(database_path))
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_session "
            "ON conversation_messages(session_id, id)"
        )
        self._connection.commit()

    def add_message(self, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'.")
        if not content.strip():
            raise ValueError("content must not be empty.")
        message = MemoryMessage.create(role, content)
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO conversation_messages(session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (self.session_id, message.role, message.content, message.created_at),
            )

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        if not user_message.strip() or not assistant_message.strip():
            raise ValueError("Both messages in a turn must not be empty.")
        messages = [
            MemoryMessage.create("user", user_message),
            MemoryMessage.create("assistant", assistant_message),
        ]
        with self._connection:
            self._connection.executemany(
                """
                INSERT INTO conversation_messages(session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (self.session_id, item.role, item.content, item.created_at)
                    for item in messages
                ],
            )

    def get_history(self, limit: int | None = None) -> list[MemoryMessage]:
        if limit is not None and limit <= 0:
            raise ValueError("limit must be greater than zero.")
        query = (
            "SELECT role, content, created_at FROM conversation_messages "
            "WHERE session_id = ? ORDER BY id"
        )
        parameters: tuple[object, ...] = (self.session_id,)
        if limit is not None:
            query = (
                "SELECT role, content, created_at FROM ("
                "SELECT id, role, content, created_at FROM conversation_messages "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?"
                ") ORDER BY id"
            )
            parameters = (self.session_id, limit)
        rows = self._connection.execute(query, parameters).fetchall()
        return [MemoryMessage(role, content, created_at) for role, content, created_at in rows]

    def semantic_search(
        self,
        query: str,
        embed: Callable[[str], list[float]],
        top_k: int = 5,
    ) -> list[tuple[MemoryMessage, float]]:
        if not query.strip():
            raise ValueError("query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        messages = self.get_history()
        if not messages:
            return []
        query_vector = embed(query)
        if not query_vector:
            raise ValueError("The query embedder returned an empty vector.")
        query_norm = math.sqrt(sum(value * value for value in query_vector))
        if query_norm == 0:
            raise ValueError("The query embedding must not be a zero vector.")
        scored: list[tuple[MemoryMessage, float]] = []
        for message in messages:
            vector = embed(message.content)
            if len(vector) != len(query_vector):
                raise ValueError("Embedding dimensions do not match.")
            norm = math.sqrt(sum(value * value for value in vector))
            score = (
                sum(left * right for left, right in zip(query_vector, vector))
                / (query_norm * norm)
                if norm
                else 0.0
            )
            scored.append((message, score))
        return sorted(scored, key=lambda item: (-item[1], item[0].created_at))[:top_k]

    def clear(self) -> None:
        with self._connection:
            self._connection.execute(
                "DELETE FROM conversation_messages WHERE session_id = ?",
                (self.session_id,),
            )

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "PersistentSession":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Save and reload a SQLite session.")
    parser.add_argument("--db", default="memory_sessions.sqlite3")
    parser.add_argument("--session", default="demo-session")
    args = parser.parse_args()
    with PersistentSession(args.db, args.session) as memory:
        memory.add_turn(
            "Remember that I prefer concise answers.",
            "I will keep answers concise in this session.",
        )
        for message in memory.get_history(limit=4):
            print(f"{message.role}: {message.content}")


if __name__ == "__main__":
    main()
