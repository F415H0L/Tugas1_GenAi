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
    spec = importlib.util.spec_from_file_location("module_17_session", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.PersistentSession


PersistentSession = _load_session()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find semantically related messages in a SQLite session."
    )
    parser.add_argument("query", nargs="?", help="Search query; prompted if omitted.")
    parser.add_argument("--db", default="memory_sessions.sqlite3")
    parser.add_argument("--session", default="demo-session")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    query = args.query or input("Search history: ").strip()
    if not query:
        parser.error("query must not be empty.")
    from memory_common import get_sumopod_embedder

    with PersistentSession(args.db, args.session) as memory:
        results = memory.semantic_search(
            query,
            embed=get_sumopod_embedder(),
            top_k=args.top_k,
        )
    for message, score in results:
        print(f"[{score:.3f}] {message.role}: {message.content}")


if __name__ == "__main__":
    main()
