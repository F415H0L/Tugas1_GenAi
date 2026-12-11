from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODULE_ROOT))


def _load(alias: str, relative_path: str) -> Any:
    path = MODULE_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


WindowMemory = _load("module_17_window", "17.1/1.Window Memory.py").WindowMemory
VectorMemory = _load("module_17_vector", "17.5/1.Vector Memory.py").VectorMemory


class HybridMemory:
    """Combine exact recent turns with semantically retrieved older memories."""

    def __init__(self, vector_memory: Any, session_id: str, max_turns: int = 5) -> None:
        self.vector_memory = vector_memory
        self.session_id = session_id
        self.window = WindowMemory(max_turns=max_turns)

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        self.window.add_turn(user_message, assistant_message)
        self.vector_memory.add(user_message, self.session_id, role="user")
        self.vector_memory.add(assistant_message, self.session_id, role="assistant")

    def retrieve_context(self, query: str, top_k: int = 3) -> list[str]:
        recent = [
            f"{message['role']}: {message['content']}"
            for message in self.window.get_messages()
        ]
        recent_content = {
            message["content"] for message in self.window.get_messages()
        }
        recalled = self.vector_memory.search(
            query,
            top_k=top_k,
            session_id=self.session_id,
        )
        recalled_text = [item.text for item in recalled]
        return recent + [text for text in recalled_text if text not in recent_content]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demonstrate a recent window plus semantic recall."
    )
    parser.add_argument("query", nargs="?", default="What did I decide about the project?")
    parser.add_argument("--db-path", default="./memory_chroma_db")
    parser.add_argument("--collection", default="module_17_hybrid")
    parser.add_argument("--session", default="hybrid-demo")
    args = parser.parse_args()
    from memory_common import get_sumopod_embedder

    vector_memory = VectorMemory.from_persist_directory(
        args.db_path, args.collection, get_sumopod_embedder()
    )
    memory = HybridMemory(vector_memory, args.session)
    memory.add_turn(
        "The project is a RAG assistant for course notes.",
        "We should keep a searchable history of earlier decisions.",
    )
    for entry in memory.retrieve_context(args.query):
        print(entry)


if __name__ == "__main__":
    main()
