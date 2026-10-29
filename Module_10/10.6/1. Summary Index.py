import os

from dotenv import load_dotenv
from llama_index.core import Document, Settings, SummaryIndex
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

# Simulate a long document split into multiple sections.
sections = [
    Document(
        text="Introduction: This report analyses the performance of five LLMs "
        "on coding, reasoning, and language tasks."
    ),
    Document(
        text="Section 1 - Coding: Claude Sonnet 4.5 scored highest on HumanEval "
        "with 94.2%. GPT-4o followed at 90.1%."
    ),
    Document(
        text="Section 2 - Reasoning: GPT-4o led on GSM8K with 97.1%. Claude "
        "Sonnet 4.5 achieved 96.8%."
    ),
    Document(
        text="Section 3 - Language: Both models performed similarly on MMLU, "
        "within 1% of each other."
    ),
    Document(
        text="Conclusion: For coding tasks, prefer Claude Sonnet 4.5. For "
        "balanced performance, GPT-4o is the safer choice."
    ),
]

index = SummaryIndex.from_documents(sections)
query_engine = index.as_query_engine()

# SummaryIndex reads every node, which is useful for document-wide questions.
response = query_engine.query("Which model should I use for a coding project?")
print(response)