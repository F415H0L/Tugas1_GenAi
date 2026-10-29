import os
from typing import Any

from dotenv import load_dotenv
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.base.llms.types import LLMMetadata
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI


load_dotenv()


class XKiroOpenAI(OpenAI):
    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=32768,
            num_output=self.max_tokens or -1,
            is_chat_model=True,
            is_function_calling_model=False,
            model_name=self.model,
        )


def configure_settings() -> None:
    api_key = os.environ.get("XKIRO_API_KEY") or os.environ.get(
        "ANTHROPIC_API_KEY"
    )
    if not api_key:
        raise RuntimeError("Set XKIRO_API_KEY in .env before running this script.")

    Settings.llm = XKiroOpenAI(
        model="qwen/qwen3.8-max:free",
        api_key=api_key,
        api_base="https://api.xkiro.com/v1",
    )
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
    )


documents = [
    Document(
        text="Embeddings convert text into vectors for semantic similarity search.",
        metadata={"year": 2024, "topic": "embeddings"},
    ),
    Document(
        text="Embedding models can represent documents and queries in vector space.",
        metadata={"year": 2024, "topic": "embeddings"},
    ),
    Document(
        text="Retrievers select relevant nodes from an indexed document collection.",
        metadata={"year": 2024, "topic": "retrieval"},
    ),
    Document(
        text="Vector databases store embeddings and support fast similarity search.",
        metadata={"year": 2023, "topic": "embeddings"},
    ),
    Document(
        text="Prompt templates provide structured instructions to language models.",
        metadata={"year": 2024, "topic": "prompting"},
    ),
]


def retrieve_with_metadata(
    index: VectorStoreIndex,
    query: str,
    query_metadata: dict[str, Any],
    top_k: int = 3,
):
    """Filter by both topic and year, then retrieve semantically similar nodes."""
    topic = query_metadata.get("topic")
    year = query_metadata.get("year")
    if not isinstance(topic, str) or not topic:
        raise ValueError("query_metadata['topic'] must be a non-empty string")
    if not isinstance(year, int):
        raise ValueError("query_metadata['year'] must be an integer")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    matching_documents = [
        document
        for document in documents
        if document.metadata.get("topic") == topic
        and document.metadata.get("year") == year
    ]
    if not matching_documents:
        return []

    filtered_index = VectorStoreIndex.from_documents(matching_documents)
    retriever = VectorIndexRetriever(index=filtered_index, similarity_top_k=top_k)
    return retriever.retrieve(query)


def main() -> None:
    configure_settings()
    index = VectorStoreIndex.from_documents(documents)
    query_metadata = {"year": 2024, "topic": "embeddings"}
    nodes = retrieve_with_metadata(
        index,
        "How are embeddings used for semantic search?",
        query_metadata,
    )

    print(f"Filters: {query_metadata}")
    print("Matching nodes:")
    for node in nodes:
        print(f"  [{node.score:.4f}] {node.text}")
        print(f"          metadata: {node.metadata}")


if __name__ == "__main__":
    main()