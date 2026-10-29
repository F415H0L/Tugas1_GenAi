import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field


load_dotenv()

api_key = os.environ.get("XKIRO_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("Set XKIRO_API_KEY in .env before running this script.")


class GroundednessScore(BaseModel):
    score: int = Field(
        ge=0,
        le=10,
        description="Groundedness score from 0 (unsupported) to 10 (fully supported).",
    )


llm = ChatOpenAI(
    model="qwen/qwen3.8-max:free",
    api_key=api_key,
    base_url="https://api.xkiro.com/v1",
)

documents = [
    Document(
        page_content=(
            "RAG stands for Retrieval-Augmented Generation. "
            "It connects LLMs to external knowledge bases."
        )
    ),
    Document(
        page_content=(
            "The retrieval step uses embeddings and vector search "
            "to find relevant documents for a given query."
        )
    ),
    Document(
        page_content=(
            "The generation step takes the retrieved context and "
            "the user question to produce a grounded answer."
        )
    ),
    Document(
        page_content=(
            "Fine-tuning bakes knowledge into model weights. RAG "
            "retrieves knowledge at inference time. Both have trade-offs."
        )
    ),
]

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
chunks = splitter.split_documents(documents)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(document.page_content for document in docs)


answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Answer the question using ONLY the provided context. If the
context does not contain the answer, say "I don't have that information."

Context:
{context}""",
        ),
        ("human", "{question}"),
    ]
)
answer_chain = answer_prompt | llm | StrOutputParser()

quality_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Score how well the answer is grounded in the provided context.
Use 0 for completely unsupported claims and 10 for an answer fully supported
by the context. Consider the question as well. Return only the numeric score
through the supplied schema.""",
        ),
        (
            "human",
            "Question:\n{question}\n\nContext:\n{context}\n\nAnswer:\n{answer}",
        ),
    ]
)
quality_chain = quality_prompt | llm.with_structured_output(GroundednessScore)

retrieval_chain = RunnableParallel(
    context=retriever | format_docs,
    question=RunnablePassthrough(),
)

# Generate the answer first, then evaluate it in a separate LLM call.
rag_quality_chain = (
    retrieval_chain
    | RunnablePassthrough.assign(answer=answer_chain)
    | RunnableLambda(
        lambda value: {
            "answer": value["answer"],
            "groundedness_score": quality_chain.invoke(value).score,
        }
    )
)


if __name__ == "__main__":
    questions = [
        "What does RAG stand for?",
        "What is the capital of France?",
    ]

    for question in questions:
        result = rag_quality_chain.invoke(question)
        print(f"Q: {question}")
        print(f"A: {result['answer']}")
        print(f"Groundedness score: {result['groundedness_score']}/10\n")