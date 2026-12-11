"""Session checkpointer and per-session note storage."""

from collections import defaultdict
from datetime import datetime, timezone

from langgraph.checkpoint.memory import MemorySaver

_NOTES_STORE: dict[str, list[dict[str, str]]] = defaultdict(list)


def create_checkpointer() -> MemorySaver:
    """Return a LangGraph in-memory checkpointer for multi-turn state."""
    return MemorySaver()


def append_note(session_id: str, title: str, content: str) -> dict[str, str]:
    """Save a note under session_id and return the stored entry."""
    entry = {
        "title": title,
        "content": content,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _NOTES_STORE[session_id].append(entry)
    return entry


def list_notes(session_id: str) -> list[dict[str, str]]:
    """Return all saved notes for session_id."""
    return list(_NOTES_STORE.get(session_id, []))
