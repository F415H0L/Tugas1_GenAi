import os

from dotenv import load_dotenv
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.base.llms.types import LLMMetadata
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
        text="RAG combines retrieval with generation to answer questions "
        "from external knowledge."
    ),
    Document(
        text="Fine-tuning trains a model on new data to improve performance "
        "on a specific task."
    ),
    Document(
        text="Prompt engineering optimises the input to an LLM to get better "
        "outputs without any training."
    ),
    Document(
        text="Vector databases store high-dimensional embeddings and support "
        "fast approximate nearest-neighbour search."
    ),
    Document(
        text="LangChain provides abstractions for building chains, agents, "
        "and memory-enabled LLM applications."
    ),
]

# Build the index; the configured embedding model embeds all documents.
index = VectorStoreIndex.from_documents(documents)

# The query engine retrieves relevant nodes and synthesises an answer.
query_engine = index.as_query_engine(similarity_top_k=3)
response = query_engine.query("What is the difference between RAG and fine-tuning?")

print("Answer:", response)
print("\nSource nodes:")
for node in response.source_nodes:
    print(f"  Score {node.score:.4f}: {node.text[:60]}...")