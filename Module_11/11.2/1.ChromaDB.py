from pathlib import Path

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


load_dotenv()

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed(texts: list[str]) -> list[list[float]]:
    vectors = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vectors.tolist()


# Persistent client saves the collection to disk.
db_path = Path(__file__).parent / "chroma_db"
client = chromadb.PersistentClient(path=str(db_path))
collection = client.get_or_create_collection(
    name="ai_knowledge_base",
    metadata={"hnsw:space": "cosine"},
)

documents = [
    "RAG connects LLMs to external knowledge bases at inference time.",
    "Fine-tuning adapts model weights using task-specific training data.",
    "Prompt engineering guides LLM outputs without any model training.",
    "Vector databases index embeddings for fast similarity search.",
    "Agents use LLMs to plan and execute multi-step tasks with tools.",
]
ids = [f"doc_{index}" for index in range(len(documents))]
metadatas = [{"category": "technique", "index": index} for index in range(len(documents))]

# Upsert makes repeated runs deterministic instead of duplicating documents.
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embed(documents),
    metadatas=metadatas,
)
print(f"Collection size: {collection.count()}")

query = "How do I add knowledge to an LLM without retraining?"
query_embedding = embed([query])[0]
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    include=["documents", "distances", "metadatas"],
)

print("\nTop results:")
for document, distance, metadata in zip(
    results["documents"][0],
    results["distances"][0],
    results["metadatas"][0],
):
    print(f"  [{distance:.4f}] {document}")
    print(f"          category: {metadata['category']}")