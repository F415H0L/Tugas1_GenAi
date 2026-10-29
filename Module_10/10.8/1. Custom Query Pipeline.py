import os

from dotenv import load_dotenv
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.base.llms.types import LLMMetadata
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import (
    ResponseMode,
    get_response_synthesizer,
)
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
        text="HNSW (Hierarchical Navigable Small World) is the graph "
        "algorithm powering most modern vector search."
    ),
    Document(
        text="IVF (Inverted File Index) partitions vectors into clusters for "
        "fast approximate search."
    ),
    Document(
        text="PQ (Product Quantisation) compresses vectors to reduce memory "
        "usage at the cost of recall."
    ),
    Document(
        text="Exact nearest-neighbour search guarantees correctness but is "
        "O(n), which is unusable at scale."
    ),
]

index = VectorStoreIndex.from_documents(documents)
retriever = VectorIndexRetriever(index=index, similarity_top_k=2)

# Compare response synthesizers while using the same retrieved nodes.
for mode in [ResponseMode.COMPACT, ResponseMode.TREE_SUMMARIZE]:
    synthesizer = get_response_synthesizer(response_mode=mode)
    engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=synthesizer,
    )
    response = engine.query("What algorithms are used in vector search?")
    print(f"[{mode}] {str(response)[:120]}\n")