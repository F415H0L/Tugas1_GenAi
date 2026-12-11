from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any
import uuid

import chromadb
import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from streamlit_common import create_client, embed_texts, text_chunks

st.set_page_config(page_title="Cache dan Progress", page_icon="⚡")
st.title("Caching dan Progress")
st.write(
    "Contoh resource cache untuk vector store, data cache untuk JSON, dan "
    "progress saat mengindeks berkas."
)


@st.cache_resource
def get_vector_store(persist_dir: str, collection_name: str) -> Any:
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection(
        collection_name,
        metadata={"hnsw:space": "cosine"},
    )


@st.cache_resource
def get_model_client() -> Any:
    client, _ = create_client()
    return client


@st.cache_data(ttl=3600)
def load_benchmark_results(filepath: str) -> list[dict[str, Any]]:
    path = Path(filepath).expanduser()
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list) or not all(
        isinstance(item, dict) for item in payload
    ):
        raise ValueError("Benchmark harus berupa JSON array berisi object.")
    return payload


def index_with_progress(
    texts: list[str],
    filenames: list[str],
    collection: Any,
    client: Any,
    session_id: str,
    indexed_hashes: set[str],
) -> int:
    if len(texts) != len(filenames):
        raise ValueError("texts and filenames must have the same number of items.")
    if not texts:
        return 0

    progress = st.progress(0, text="Mengindeks dokumen...")
    status = st.empty()
    indexed_chunks = 0
    for index, (text, filename) in enumerate(zip(texts, filenames)):
        fingerprint = hashlib.sha256(
            filename.encode("utf-8") + b"\0" + text.encode("utf-8")
        ).hexdigest()
        if fingerprint not in indexed_hashes:
            chunks = text_chunks(text)
            if chunks:
                embeddings = embed_texts(client, chunks)
                collection.add(
                    ids=[
                        f"{fingerprint}_{chunk_index}"
                        for chunk_index in range(len(chunks))
                    ],
                    documents=chunks,
                    embeddings=embeddings,
                    metadatas=[
                        {
                            "filename": filename,
                            "session_id": session_id,
                            "chunk_index": chunk_index,
                        }
                        for chunk_index in range(len(chunks))
                    ],
                )
                indexed_chunks += len(chunks)
            indexed_hashes.add(fingerprint)
        status.caption(f"Memproses {filename} ({index + 1}/{len(texts)})...")
        progress.progress(
            (index + 1) / len(texts),
            text=f"Terindeks {index + 1}/{len(texts)} file",
        )
    progress.empty()
    status.empty()
    return indexed_chunks


if "cache_demo_session" not in st.session_state:
    st.session_state.cache_demo_session = uuid.uuid4().hex[:20]
if "cache_demo_hashes" not in st.session_state:
    st.session_state.cache_demo_hashes = set()

default_persist_dir = str(Path(tempfile.gettempdir()) / "module18_chroma")
persist_dir = os.getenv("MODULE18_CHROMA_PATH", default_persist_dir)
collection_name = f"docs_{st.session_state.cache_demo_session}"
vector_store = get_vector_store(persist_dir, collection_name)
st.caption(f"Vector store aktif · {vector_store.count()} potongan tersimpan.")

uploads = st.file_uploader(
    "Pilih file .txt atau .md untuk diindeks",
    type=["txt", "md"],
    accept_multiple_files=True,
)
if uploads:
    pending = []
    for upload in uploads:
        text = upload.getvalue().decode("utf-8", errors="replace")
        fingerprint = hashlib.sha256(
            upload.name.encode("utf-8") + b"\0" + text.encode("utf-8")
        ).hexdigest()
        if fingerprint not in st.session_state.cache_demo_hashes:
            pending.append((upload.name, text))

    if pending:
        try:
            added = index_with_progress(
                [text for _, text in pending],
                [filename for filename, _ in pending],
                vector_store,
                get_model_client(),
                st.session_state.cache_demo_session,
                st.session_state.cache_demo_hashes,
            )
            st.success(f"Selesai. {added} potongan baru diindeks.")
        except Exception as exc:
            st.error(f"Gagal mengindeks dokumen: {exc}")

query = st.text_input("Cari dokumen", placeholder="Masukkan pertanyaan atau kata kunci")
if st.button("Cari", disabled=not query.strip()):
    try:
        if vector_store.count() == 0:
            st.info("Unggah dan indeks dokumen terlebih dahulu.")
        else:
            query_embedding = embed_texts(get_model_client(), [query])[0]
            results = vector_store.query(
                query_embeddings=[query_embedding],
                n_results=min(5, vector_store.count()),
                where={"session_id": st.session_state.cache_demo_session},
                include=["documents", "metadatas", "distances"],
            )
            for text, metadata, distance in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                with st.expander(
                    f"{metadata['filename']} · skor {1 - distance:.3f}"
                ):
                    st.write(text)
    except Exception as exc:
        st.error(f"Pencarian gagal: {exc}")

st.subheader("Benchmark JSON (cache 1 jam)")
benchmark_path = st.text_input(
    "Path ke file JSON benchmark",
    value=str(Path(__file__).with_name("benchmark_sample.json")),
)
if st.button("Muat benchmark", disabled=not benchmark_path.strip()):
    try:
        results = load_benchmark_results(benchmark_path)
        st.dataframe(results, width="stretch")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        st.error(f"Benchmark tidak dapat dimuat: {exc}")
