import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    VectorStoreIndex,
)
from llama_index.core.base.llms.types import LLMMetadata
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


def build_qa_system(folder: str | Path) :
    """Load .txt files from a folder and return a query engine."""
    folder_path = Path(folder)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"Text folder does not exist: {folder_path}")
    if not list(folder_path.glob("*.txt")):
        raise FileNotFoundError(f"No .txt files found in: {folder_path}")

    documents = SimpleDirectoryReader(
        input_dir=str(folder_path),
        required_exts=[".txt"],
        recursive=False,
    ).load_data()
    for document in documents:
        document.metadata["source_filename"] = Path(
            document.metadata.get("file_name", "unknown.txt")
        ).name

    return VectorStoreIndex.from_documents(documents).as_query_engine(
        similarity_top_k=3
    )


configure_settings()
DEFAULT_DATA_FOLDER = Path(__file__).parents[2] / "data"
query_engine = build_qa_system(DEFAULT_DATA_FOLDER)


def ask(question: str) -> dict[str, object]:
    """Answer a question and return the answer with source filenames."""
    if not question.strip():
        raise ValueError("question must contain at least one non-whitespace character")

    response = query_engine.query(question)
    source_filenames = sorted(
        {
            node.metadata.get("source_filename", "unknown.txt")
            for node in response.source_nodes
        }
    )
    return {
        "answer": str(response),
        "source_filenames": source_filenames,
    }


if __name__ == "__main__":
    result = ask("What is discussed in the text files?")
    print("Answer:", result["answer"])
    print("Sources:", ", ".join(result["source_filenames"]))