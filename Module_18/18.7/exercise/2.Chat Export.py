from pathlib import Path
import sys

import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from streamlit_common import create_client, serialize_messages, stream_completion

st.set_page_config(page_title="Chat dengan Export", page_icon="💾")
st.title("Chat dengan Export JSON")


@st.cache_resource
def get_model():
    return create_client()


if "export_messages" not in st.session_state:
    st.session_state.export_messages = []

with st.sidebar:
    if st.session_state.export_messages:
        st.download_button(
            "Unduh riwayat JSON",
            serialize_messages(st.session_state.export_messages),
            file_name="chat_history.json",
            mime="application/json",
        )
    if st.button("Hapus riwayat"):
        st.session_state.export_messages = []
        st.rerun()

for message in st.session_state.export_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Tulis pesan..."):
    st.session_state.export_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    try:
        client, model = get_model()
        with st.chat_message("assistant"):
            answer = st.write_stream(
                stream_completion(
                    client,
                    model,
                    st.session_state.export_messages,
                    "Jawab dengan jelas dan ringkas.",
                )
            )
        st.session_state.export_messages.append(
            {"role": "assistant", "content": answer}
        )
    except Exception as exc:
        st.error(f"Gagal mendapatkan respons: {exc}")
