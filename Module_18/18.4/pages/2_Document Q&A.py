from pathlib import Path
import sys

import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = Path(__file__).resolve().parents[1]
for import_root in (MODULE_ROOT, APP_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from components.chat import init_session, render_messages
from streamlit_common import stream_completion, text_chunks
from utils.clients import get_sumopod_client

st.title("Tanya Satu Dokumen")
st.caption("Contoh halaman upload sederhana untuk berkas teks.")

init_session("document_chat")
render_messages(st.session_state.document_chat)

upload = st.file_uploader("Pilih file .txt atau .md", type=["txt", "md"])
if upload:
    text = upload.getvalue().decode("utf-8", errors="replace")
    chunks = text_chunks(text)
    st.success(f"{upload.name}: {len(chunks)} potongan teks.")
    question = st.chat_input("Apa isi dokumen ini?")
    if question:
        context = "\n\n".join(chunks[:4])
        try:
            st.session_state.document_chat.append(
                {"role": "user", "content": question}
            )
            with st.chat_message("user"):
                st.markdown(question)
            client, model = get_sumopod_client()
            with st.chat_message("assistant"):
                answer = st.write_stream(
                    stream_completion(
                        client,
                        model,
                        st.session_state.document_chat,
                        f"Gunakan dokumen berikut untuk menjawab:\n{context}",
                    )
                )
            st.session_state.document_chat.append(
                {"role": "assistant", "content": answer}
            )
        except Exception as exc:
            st.error(f"Gagal memproses pertanyaan: {exc}")
