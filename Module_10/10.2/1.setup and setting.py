import os

from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI


load_dotenv()

api_key = os.environ.get("XKIRO_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("Set XKIRO_API_KEY in .env before running this script.")

# Configure global settings used by indexes and query engines.
Settings.llm = OpenAI(
    model="qwen/qwen3.8-max:free",
    api_key=api_key,
    api_base="https://api.xkiro.com/v1",
    temperature=0.1,
    max_tokens=1024,
)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)
Settings.chunk_size = 512
Settings.chunk_overlap = 64

print("LlamaIndex settings configured.")
print(f"LLM: {Settings.llm.model}")
print(f"Embedding model: {Settings.embed_model.model_name}")
print(f"Chunk size: {Settings.chunk_size}")
print(f"Chunk overlap: {Settings.chunk_overlap}")