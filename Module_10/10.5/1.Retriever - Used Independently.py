import os

from dotenv import load_dotenv
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.base.llms.types import LLMMetadata
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI


load_dotenv()

api_key = os.environ.get("XKIRO_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("Set XKIRO_API_KEY in .env before running this script.")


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
        text="ChromaDB is an open-source embedding database with a simple "
        "Python API.",
        metadata={"tag": "vector-db"},
    ),
    Document(
        text="Pinecone is a managed vector database designed for production "
        "workloads.",
        metadata={"tag": "vector-db"},
    ),
    Document(
        text="FAISS is a library by Meta for efficient similarity search on "
        "dense vectors.",
        metadata={"tag": "vector-search"},
    ),
    Document(
        text="pgvector adds vector similarity search to PostgreSQL.",
        metadata={"tag": "vector-db"},
    ),
    Document(
        text="Weaviate is an open-source vector database with a GraphQL API.",
        metadata={"tag": "vector-db"},
    ),
]

index = VectorStoreIndex.from_documents(documents)
retriever = VectorIndexRetriever(index=index, similarity_top_k=3)

# Retrieve nodes directly without synthesising an answer.
nodes = retriever.retrieve("open source vector databases")
print("Retrieved nodes:")
for node in nodes:
    print(f"  [{node.score:.4f}] {node.text}")
    print(f"          tag: {node.metadata.get('tag')}")