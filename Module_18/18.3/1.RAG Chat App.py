from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import time

import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from streamlit_common import (
    SessionAnalytics,
    create_client,
    embed_texts,
    rank_documents,
    stream_completion,
    text_chunks,
)

st.set_page_config(page_title="Tanya Dokumen", page_icon="📚", layout="wide")
st.title("Tanya Dokumen")
st.caption("Unggah berkas teks/Markdown, cari potongan relevan, lalu ajukan pertanyaan.")


@st.cache_resource
def get_model():
    return create_client()


if "rag_messages" not in st.session_state:
    st.session_state.rag_messages = []
if "rag_documents" not in st.session_state:
    st.session_state.rag_documents = []
if "rag_file_hashes" not in st.session_state:
    st.session_state.rag_file_hashes = set()
if "rag_analytics" not in st.session_state:
    st.session_state.rag_analytics = SessionAnalytics()

with st.sidebar:
    st.header("Dokumen")
    uploads = st.file_uploader(
        "Pilih file .txt atau .md",
        type=["txt", "md"],
        accept_multiple_files=True,
    )
    if uploads:
        new_uploads = []
        for upload in uploads:
            content = upload.getvalue().decode("utf-8", errors="replace")
            fingerprint = hashlib.sha256(
                upload.name.encode("utf-8") + b"\0" + content.encode("utf-8")
            ).hexdigest()
            if fingerprint not in st.session_state.rag_file_hashes:
                new_uploads.append((upload.name, fingerprint, content))

        if new_uploads:
            try:
                client, _ = get_model()
                progress = st.progress(0, text="Menyiapkan dokumen...")
                for index, (filename, fingerprint, content) in enumerate(new_uploads):
                    pieces = text_chunks(content)
                    vectors = embed_texts(client, pieces)
                    st.session_state.rag_documents.extend(
                        {
                            "filename": filename,
                            "text": piece,
                            "embedding": vector,
                        }
                        for piece, vector in zip(pieces, vectors)
                    )
                    st.session_state.rag_file_hashes.add(fingerprint)
                    progress.progress(
                        (index + 1) / len(new_uploads),
                        text=f"Memproses {filename} ({index + 1}/{len(new_uploads)})",
                    )
                progress.empty()
                st.success(f"{len(new_uploads)} file selesai diproses.")
            except Exception as exc:
                st.error(f"Gagal mengindeks dokumen: {exc}")

    st.caption(f"Potongan terindeks: {len(st.session_state.rag_documents)}")
    top_k = st.slider("Potongan konteks", 1, 8, 4)
    show_context = st.checkbox("Tampilkan konteks", value=False)
    analytics_placeholder = st.empty()
    if st.button("Hapus riwayat dan dokumen"):
        st.session_state.rag_messages = []
        st.session_state.rag_documents = []
        st.session_state.rag_file_hashes = set()
        st.session_state.rag_analytics = SessionAnalytics()
        st.rerun()

for message in st.session_state.rag_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Tanyakan sesuatu tentang dokumen..."):
    st.session_state.rag_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    try:
        client, model = get_model()
        started = time.perf_counter()
        matches = []
        if st.session_state.rag_documents:
            query_vector = embed_texts(client, [question])[0]
            matches = rank_documents(
                query_vector, st.session_state.rag_documents, top_k
            )
        retrieval_seconds = time.perf_counter() - started
        context = "\n\n---\n\n".join(
            f"Sumber: {item['filename']}\n{item['text']}" for item in matches
        )
        system_prompt = (
            "Jawab hanya menggunakan konteks yang diberikan. Jika konteks tidak "
            "memuat jawabannya, katakan bahwa informasi tersebut tidak ditemukan.\n\n"
            f"KONTEKS:\n{context or '(Belum ada dokumen yang diindeks.)'}"
        )
        with st.chat_message("assistant"):
            if show_context and matches:
                with st.expander("Konteks yang ditemukan"):
                    for item in matches:
                        st.caption(f"{item['filename']} · skor {item['score']:.3f}")
                        st.write(item["text"])
            answer = st.write_stream(
                stream_completion(
                    client, model, st.session_state.rag_messages, system_prompt
                )
            )
        st.session_state.rag_messages.append(
            {"role": "assistant", "content": answer}
        )
        st.session_state.rag_analytics.record(
            question, answer, retrieval_seconds
        )
    except Exception as exc:
        st.error(f"Pemrosesan pertanyaan gagal: {exc}")

with analytics_placeholder.container():
    metrics = st.session_state.rag_analytics
    st.subheader("Statistik sesi")
    st.metric("Pertanyaan", metrics.total_queries)
    st.metric("Perkiraan token", metrics.estimated_tokens)
    st.metric("Rata-rata retrieval", f"{metrics.average_retrieval_seconds:.3f} dtk")
