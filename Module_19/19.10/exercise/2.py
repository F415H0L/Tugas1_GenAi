"""Exercise example for the SQLite-backed conversation history store.

The shared implementation lives in Module_19/conversation_store.py and is
used by the chat, RAG, and session retrieval endpoints.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODULE_ROOT))

from conversation_store import ConversationStore  # noqa: E402


def main() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        store = ConversationStore(Path(temp_dir) / "conversations.sqlite3")
        store.append_turn(
            session_id="demo-session",
            user_message="Apa itu RAG?",
            assistant_message="RAG mengambil konteks dokumen sebelum menjawab.",
        )
        store.append_turn(
            session_id="demo-session",
            user_message="Dari mana konteksnya?",
            assistant_message="Konteks diambil dari dokumen yang diindeks.",
        )
        print(json.dumps(store.get_messages("demo-session"), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()