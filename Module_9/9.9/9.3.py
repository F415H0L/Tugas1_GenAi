import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

api_key = os.environ.get("XKIRO_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("Set XKIRO_API_KEY in .env before running this script.")

llm = ChatOpenAI(
    model="qwen/qwen3.8-max:free",
    api_key=api_key,
    base_url="https://api.xkiro.com/v1",
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""],
)

map_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Summarize the provided document chunk in a few concise sentences. "
            "Preserve important facts, names, figures, and relationships. Do not "
            "add information that is not present in the chunk.",
        ),
        ("human", "Document chunk:\n{chunk}"),
    ]
)

reduce_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Create one coherent, concise summary from the partial summaries "
            "below. Remove repetition, preserve the most important facts, and "
            "do not add information that is not supported by the summaries.",
        ),
        ("human", "Partial summaries:\n{summaries}"),
    ]
)

map_chain = map_prompt | llm | StrOutputParser()
reduce_chain = reduce_prompt | llm | StrOutputParser()


def summarize_document(document: str) -> str:
    """Summarize a document with a map-reduce chain."""
    if not document.strip():
        raise ValueError("document must contain at least one non-whitespace character")

    chunks = splitter.split_text(document)
    partial_summaries = [map_chain.invoke({"chunk": chunk}) for chunk in chunks]

    # Reduce in bounded batches so the reduction itself also fits the context window.
    while len(partial_summaries) > 1:
        batches = [
            partial_summaries[index : index + 8]
            for index in range(0, len(partial_summaries), 8)
        ]
        partial_summaries = [
            reduce_chain.invoke({"summaries": "\n\n".join(batch)})
            for batch in batches
        ]

    return partial_summaries[0]


summarize_chain = RunnableLambda(summarize_document)


if __name__ == "__main__":
    document = """
    LangChain is a framework for building applications powered by large
    language models. It provides components for prompts, model integrations,
    output parsers, document loaders, text splitters, embeddings, vector stores,
    and retrieval. These components can be composed with LangChain Expression
    Language into pipelines that pass data from one step to the next.

    Retrieval-augmented generation combines document retrieval with language
    model generation. Documents are split into manageable chunks, converted into
    embeddings, and stored in a vector database. At query time, the most relevant
    chunks are retrieved and supplied to the model as context. This allows an
    application to use external or updated knowledge without retraining the
    model.
    """

    print(summarize_chain.invoke(document))