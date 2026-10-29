import hashlib
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


load_dotenv()

api_key = os.environ.get("XKIRO_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("Set XKIRO_API_KEY in .env before running this script.")


class QueryVariants(BaseModel):
    queries: list[str] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three distinct paraphrases of the original query.",
    )


llm = ChatOpenAI(
    model="qwen/qwen3.8-max:free",
    api_key=api_key,
    base_url="https://api.xkiro.com/v1",
)

paraphrase_chain = (
    ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Generate exactly three distinct search-query paraphrases. "
                "Keep the meaning unchanged and return only the queries.",
            ),
            ("human", "Original query: {query}"),
        ]
    )
    | llm.with_structured_output(QueryVariants)
)


def content_hash(document: Document) -> str:
    """Return a stable identity based on document content."""
    return hashlib.sha256(document.page_content.encode("utf-8")).hexdigest()


def multi_query_retrieve(
    query: str, retriever, query_generator=paraphrase_chain
) -> list[Document]:
    """Retrieve the union of results for three generated query paraphrases."""
    variants = query_generator.invoke({"query": query}).queries
    unique_documents: dict[str, Document] = {}

    for variant in variants:
        for document in retriever.invoke(variant):
            unique_documents.setdefault(content_hash(document), document)

    return list(unique_documents.values())


def build_retriever():
    documents = [
        Document(
            page_content=(
                "RAG combines retrieval with generation so language models can "
                "answer using current information from external sources."
            )
        ),
        Document(
            page_content=(
                "A vector database stores document embeddings and finds content "
                "that is semantically similar to a user's query."
            )
        ),
        Document(
            page_content=(
                "The retrieval stage selects relevant context before the language "
                "model generates a grounded answer."
            )
        ),
        Document(
            page_content=(
                "Fine-tuning changes model weights, while retrieval augmented "
                "generation supplies knowledge at inference time."
            )
        ),
    ]
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = Chroma.from_documents(documents, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 2})


if __name__ == "__main__":
    retriever = build_retriever()
    query = "How does RAG use external information to answer questions?"
    results = multi_query_retrieve(query, retriever)

    print(f"Query: {query}")
    print(f"Unique documents returned: {len(results)}")
    for index, document in enumerate(results, start=1):
        print(f"{index}. {document.page_content}")