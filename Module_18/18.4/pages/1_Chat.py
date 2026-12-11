from pathlib import Path
import sys

import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = Path(__file__).resolve().parents[1]
for import_root in (MODULE_ROOT, APP_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from components.chat import init_session, render_messages
from streamlit_common import stream_completion
from utils.clients import get_sumopod_client

st.title("Chat")

init_session("multipage_chat")
render_messages(st.session_state.multipage_chat)

if prompt := st.chat_input("Tulis pesan..."):
    st.session_state.multipage_chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    try:
        client, model = get_sumopod_client()
        with st.chat_message("assistant"):
            answer = st.write_stream(
                stream_completion(
                    client,
                    model,
                    st.session_state.multipage_chat,
                    "Jawab secara jelas dan ringkas.",
                )
            )
        st.session_state.multipage_chat.append(
            {"role": "assistant", "content": answer}
        )
    except Exception as exc:
        st.error(f"Gagal mendapatkan respons: {exc}")
