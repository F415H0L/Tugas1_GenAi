from __future__ import annotations

from collections.abc import Mapping, Sequence

import streamlit as st


def render_messages(messages: Sequence[Mapping[str, str]]) -> None:
    """Render validated user and assistant messages."""
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            raise ValueError("Messages need a user/assistant role and string content.")
        with st.chat_message(role):
            st.markdown(content)


def init_session(key: str = "messages") -> None:
    """Create an empty message list in Streamlit session state when needed."""
    if key not in st.session_state:
        st.session_state[key] = []
