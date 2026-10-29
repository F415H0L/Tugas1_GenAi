import os
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from pydantic import BaseModel, Field


load_dotenv()


class RelevanceScores(BaseModel):
    scores: list[float] = Field(
        min_length=10,
        max_length=10,
        description=(
            "Exactly ten relevance scores, in the same order as the supplied "
            "candidate nodes. Every score must be between 0 and 10."
        ),
    )


@dataclass(frozen=True)
class RerankedNode:
    node: object
    llm_score: float


def configure_settings() -> str:
    api_key = os.environ.get("XKIRO_API_KEY") or os.environ.get(
        "ANTHROPIC_API_KEY"
    )
    if not api_key:
        raise RuntimeError("Set XKIRO_API_KEY in .env before running this script.")

    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
    )
    return api_key


documents = [
    Document(text="HNSW is a graph algorithm used for approximate vector search."),
    Document(text="IVF partitions vectors into clusters for faster retrieval."),
    Document(text="Product Quantisation compresses vectors and may reduce recall."),
    Document(text="Embeddings represent text as numerical vectors."),
    Document(text="A vector database stores embeddings for similarity search."),
    Document(text="A retriever selects nodes relevant to a user question."),
    Document(text="RAG combines retrieved context with language model generation."),
    Document(text="Metadata can describe a document's topic, date, and source."),
    Document(text="Chunking splits long documents into smaller retrieval units."),
    Document(text="A query engine combines retrieval and response synthesis."),
    Document(text="Fine-tuning changes model weights using task-specific examples."),
    Document(text="Prompt engineering improves model instructions without training."),
]


rerank_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a relevance judge. Score every candidate node from 0 to 10 "
            "for how directly and usefully it answers the question. Use 0 for "
            "irrelevant and 10 for directly answering. Return scores in candidate "
            "order using the supplied schema.",
        ),
        ("human", "Question:\n{question}\n\nCandidates:\n{candidates}"),
    ]
)


def retrieve_and_rerank(
    query: str,
    retriever: VectorIndexRetriever,
    reranker,
) -> list[RerankedNode]:
    candidates = retriever.retrieve(query)
    if len(candidates) < 10:
        raise RuntimeError(
            f"Expected 10 retrieved candidates, but received {len(candidates)}."
        )

    candidate_text = "\n\n".join(
        f"[{index}] {node.text}" for index, node in enumerate(candidates)
    )
    scores = reranker.invoke(
        {"question": query, "candidates": candidate_text}
    ).scores
    if len(scores) != len(candidates):
        raise RuntimeError("The reranker returned an unexpected number of scores.")
    if any(not 0 <= score <= 10 for score in scores):
        raise RuntimeError("The reranker returned a score outside the 0-10 range.")

    ranked = [
        RerankedNode(node=node, llm_score=score)
        for node, score in zip(candidates, scores)
    ]
    return sorted(ranked, key=lambda item: item.llm_score, reverse=True)[:3]


def main() -> None:
    api_key = configure_settings()
    llm = ChatOpenAI(
        model="qwen/qwen3.8-max:free",
        api_key=api_key,
        base_url="https://api.xkiro.com/v1",
    )
    reranker = rerank_prompt | llm.with_structured_output(RelevanceScores)

    index = VectorStoreIndex.from_documents(documents)
    retriever = VectorIndexRetriever(index=index, similarity_top_k=10)
    query = "Which methods improve the speed or efficiency of vector search?"
    top_nodes = retrieve_and_rerank(query, retriever, reranker)

    print(f"Query: {query}")
    print("Top 3 after LLM reranking:")
    for rank, item in enumerate(top_nodes, start=1):
        print(f"{rank}. LLM score: {item.llm_score:.1f}/10")
        print(f"   {item.node.text}")


if __name__ == "__main__":
    main()