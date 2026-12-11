from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODULE_ROOT))


def _load_session() -> Any:
    path = MODULE_ROOT / "17.4" / "1.Persistent Session.py"
    spec = importlib.util.spec_from_file_location("module_17_managed_session", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.PersistentSession


PersistentSession = _load_session()


class MemoryManager:
    """Manage separate persistent session histories for multiple users."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = database_path
        self._sessions: dict[str, Any] = {}

    def for_user(self, user_id: str) -> Any:
        if not user_id.strip():
            raise ValueError("user_id must not be empty.")
        if user_id not in self._sessions:
            self._sessions[user_id] = PersistentSession(
                self.database_path,
                session_id=user_id,
            )
        return self._sessions[user_id]

    def close(self) -> None:
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()

    def __enter__(self) -> "MemoryManager":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Store isolated histories for multiple users."
    )
    parser.add_argument("--db", default="multi_user_memory.sqlite3")
    args = parser.parse_args()
    with MemoryManager(args.db) as manager:
        manager.for_user("alice").add_turn(
            "My favorite language is Python.",
            "I will remember that for your session.",
        )
        manager.for_user("bob").add_turn(
            "I prefer JavaScript examples.",
            "I will remember that for your session.",
        )
        for user_id in ("alice", "bob"):
            history = manager.for_user(user_id).get_history()
            print(f"{user_id}: {len(history)} messages")


if __name__ == "__main__":
    main()
