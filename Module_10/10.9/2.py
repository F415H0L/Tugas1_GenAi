import os
from dataclasses import dataclass

from dotenv import load_dotenv
from llama_index.core import Document, Settings, SummaryIndex, VectorStoreIndex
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


@dataclass(frozen=True)
class EvaluationQuestion:
    question: str
    question_type: str
    expected_terms: tuple[str, ...]


paragraphs = [
    "LlamaIndex is a framework for connecting large language models to external data.",
    "VectorStoreIndex uses embeddings to retrieve the nodes most similar to a query.",
    "SummaryIndex reads all nodes and is useful for questions requiring document-wide context.",
    "Chunking splits long documents into smaller pieces that fit within a model context window.",
    "Embeddings represent text as numerical vectors so semantic similarity can be measured.",
    "A retriever selects relevant nodes, while a response synthesizer turns them into an answer.",
    "RAG combines retrieval and generation to ground model answers in external knowledge.",
    "Metadata such as filename, topic, and date can be attached to nodes for filtering and citations.",
    "Persisting an index saves its data to disk so it can be loaded again without re-embedding.",
    "A query engine combines retrieval, prompting, and LLM response synthesis.",
]

questions = [
    EvaluationQuestion(
        "What does VectorStoreIndex use to find nodes similar to a query?",
        "specific fact retrieval",
        ("embeddings",),
    ),
    EvaluationQuestion(
        "What information can be attached to nodes as metadata?",
        "specific fact retrieval",
        ("filename", "topic", "date"),
    ),
    EvaluationQuestion(
        "Why is chunking used for long documents?",
        "specific fact retrieval",
        ("smaller pieces", "context window"),
    ),
    EvaluationQuestion(
        "How do retrieval and generation work together in RAG?",
        "document-wide synthesis",
        ("retrieval", "generation", "external knowledge"),
    ),
    EvaluationQuestion(
        "Describe how a query engine produces an answer from a user question.",
        "document-wide synthesis",
        ("retrieval", "prompting", "synthesis"),
    ),
]


def keyword_quality(answer: str, expected_terms: tuple[str, ...]) -> str:
    normalized_answer = answer.lower()
    matched = [term for term in expected_terms if term.lower() in normalized_answer]
    return f"{len(matched)}/{len(expected_terms)} expected terms"


def run_comparison() -> None:
    configure_settings()
    documents = [Document(text=paragraph) for paragraph in paragraphs]

    vector_engine = VectorStoreIndex.from_documents(documents).as_query_engine(
        similarity_top_k=3
    )
    summary_engine = SummaryIndex.from_documents(documents).as_query_engine()

    print("Comparison: VectorStoreIndex vs SummaryIndex")
    print("=" * 72)
    print(
        "VectorStoreIndex retrieves the most similar nodes; "
        "SummaryIndex reads all nodes.\n"
    )

    for item in questions:
        vector_answer = str(vector_engine.query(item.question))
        summary_answer = str(summary_engine.query(item.question))
        print(f"Question ({item.question_type}): {item.question}")
        print(f"VectorStoreIndex [{keyword_quality(vector_answer, item.expected_terms)}]:")
        print(f"  {vector_answer}")
        print(f"SummaryIndex [{keyword_quality(summary_answer, item.expected_terms)}]:")
        print(f"  {summary_answer}")
        print("-" * 72)


if __name__ == "__main__":
    run_comparison()