"""Streamlit UI entry point for Project 01 - AI Research Assistant."""

import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.citations import extract_cited_sources, format_sources_for_display
from src.generator import get_available_models, stream_answer
from src.indexer import ResearchIndex, get_embed_model
from src.retriever import Retriever

load_dotenv()

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def get_index() -> ResearchIndex:
    """Initialize and cache the persistent ChromaDB index."""
    return ResearchIndex()


@st.cache_resource
def get_retriever(_index: ResearchIndex) -> Retriever:
    """Initialize and cache the semantic retriever."""
    return Retriever(_index)


index = get_index()
retriever = get_retriever(index)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "source_filter" not in st.session_state:
    st.session_state.source_filter = []

with st.sidebar:
    st.title("📚 Research Library")
    st.caption(f"Total indexed chunks: **{index.total_chunks}**")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for file in uploaded_files:
            if index.is_indexed(file.name):
                continue
            with st.spinner(f"Indexing {file.name}..."):
                # Preserve exact upload filename so metadata matches file.name
                with tempfile.TemporaryDirectory() as tmpdir:
                    target = Path(tmpdir) / file.name
                    target.write_bytes(file.getvalue())
                    added = index.add_file(target)
                st.success(f"Indexed {file.name} ({added} chunks)")
                st.rerun()

    sources = index.indexed_sources()
    if sources:
        st.subheader("Indexed Documents")
        for src in sources:
            col_name, col_del = st.columns([4, 1])
            col_name.write(f"📄 `{src}`")
            if col_del.button("✕", key=f"del_{src}", help=f"Remove {src}"):
                index.remove_file(src)
                st.session_state.source_filter = [
                    s for s in st.session_state.source_filter if s != src
                ]
                st.rerun()

        st.session_state.source_filter = st.multiselect(
            "Filter search by document",
            options=sources,
            default=[s for s in st.session_state.source_filter if s in sources],
        )

    with st.expander("Settings", expanded=False):
        st.caption(f"Embedding model: `{get_embed_model()}`")
        model = st.selectbox(
            "Model",
            options=get_available_models(),
            index=0,
        )
        k = st.slider("Top-K chunks", min_value=3, max_value=10, value=6)
        min_score = st.slider(
            "Minimum similarity score",
            min_value=0.1,
            max_value=0.9,
            value=0.25,
            step=0.05,
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.1,
        )
        show_chunks = st.checkbox("Show retrieved chunks", value=False)

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("AI Research Assistant")
st.caption("Ask questions across your uploaded PDF, TXT, and Markdown documents.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources_md"):
            with st.expander("Sources Cited", expanded=False):
                st.markdown(msg["sources_md"])

if prompt := st.chat_input("Ask a question about your documents..."):
    if index.total_chunks == 0:
        st.warning("Upload and index at least one document in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            active_filter = st.session_state.source_filter or None
            with st.spinner("Searching documents..."):
                chunks = retriever.retrieve(
                    query=prompt,
                    k=k,
                    source_filter=active_filter,
                    min_score=min_score,
                )

            if not chunks:
                answer = (
                    "I could not find any relevant passages above the similarity "
                    "threshold in the selected documents."
                )
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )
            else:
                if show_chunks:
                    with st.expander(f"Retrieved {len(chunks)} chunks", expanded=False):
                        for i, chunk in enumerate(chunks, start=1):
                            loc = f"p.{chunk.page}" if chunk.page else "text"
                            st.markdown(
                                f"**[Source {i}]** `{chunk.source}` ({loc}, score {chunk.score:.2f})"
                            )
                            st.caption(chunk.text)

                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                answer = st.write_stream(
                    stream_answer(
                        question=prompt,
                        chunks=chunks,
                        history=history,
                        model=model,
                        temperature=temperature,
                    )
                )
                cited = extract_cited_sources(answer, chunks)
                sources_md = format_sources_for_display(cited)
                if sources_md:
                    with st.expander("Sources Cited", expanded=True):
                        st.markdown(sources_md)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources_md": sources_md,
                    }
                )
