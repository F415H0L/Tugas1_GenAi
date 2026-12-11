from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from streamlit_common import create_client, serialize_messages, stream_completion

st.set_page_config(page_title="AI Chat", page_icon="💬")
st.title("AI Chat")
st.caption("Percakapan sederhana dengan riwayat sesi dan respons streaming.")


@st.cache_resource
def get_model():
    return create_client()


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Pengaturan")
    system_prompt = st.text_area(
        "System prompt",
        "Kamu adalah asisten yang membantu dan menjawab dengan jelas.",
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.1)
    max_tokens = st.number_input("Batas token", min_value=64, max_value=4096, value=1024)
    if st.button("Hapus percakapan"):
        st.session_state.messages = []
        st.rerun()
    if st.session_state.messages:
        st.download_button(
            "Unduh percakapan (JSON)",
            data=serialize_messages(st.session_state.messages),
            file_name="conversation.json",
            mime="application/json",
        )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Tulis pesan..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            client, model = get_model()
            answer = st.write_stream(
                stream_completion(
                    client,
                    model,
                    st.session_state.messages,
                    system_prompt,
                    temperature,
                    int(max_tokens),
                )
            )
        except Exception as exc:
            st.error(f"Gagal mendapatkan respons: {exc}")
        else:
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
