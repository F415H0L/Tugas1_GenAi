import os
import time

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer


load_dotenv()

pinecone_api_key = os.environ.get("PINECONE_API_KEY")
if not pinecone_api_key:
    raise RuntimeError("Set PINECONE_API_KEY in .env before running this script.")

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed(texts: list[str]) -> list[list[float]]:
    vectors = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vectors.tolist()


pinecone = Pinecone(api_key=pinecone_api_key)
index_name = "ai-knowledge-base"

if not pinecone.has_index(index_name):
    pinecone.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not pinecone.describe_index(index_name).status["ready"]:
        time.sleep(1)

index = pinecone.Index(index_name)

documents = [
    {"id": "d1", "text": "RAG connects LLMs to external knowledge bases."},
    {"id": "d2", "text": "Fine-tuning updates model weights on task-specific data."},
    {"id": "d3", "text": "ChromaDB is an open-source local vector database."},
]

vectors = [
    {
        "id": document["id"],
        "values": embed([document["text"]])[0],
        "metadata": {"text": document["text"], "source": "guide"},
    }
    for document in documents
]
index.upsert(vectors=vectors)
print("Index stats:", index.describe_index_stats())

query = "How do I add external knowledge to an LLM?"
query_vector = embed([query])[0]
results = index.query(
    vector=query_vector,
    top_k=3,
    include_metadata=True,
)

print("\nTop results:")
for match in results.matches:
    print(f"[{match.score:.4f}] {match.metadata['text']}")

filtered = index.query(
    vector=query_vector,
    top_k=3,
    filter={"source": {"$eq": "guide"}},
    include_metadata=True,
)

print("\nFiltered results (source=guide):")
for match in filtered.matches:
    print(f"[{match.score:.4f}] {match.metadata['text']}")