from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed(texts: list[str]) -> list[list[float]]:
    vectors = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vectors.tolist()


db_path = Path(__file__).parent / "chroma_db"
client = chromadb.PersistentClient(path=str(db_path))
collection = client.get_or_create_collection(
    name="metadata_filter_demo",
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

# Upsert keeps this example safe to run repeatedly.
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embed(documents),
    metadatas=metadatas,
)

query = "How do I add knowledge to an LLM without retraining?"
query_embedding = embed([query])[0]

# Metadata is filtered before similarity ranking.
results_filtered = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    where={"category": {"$eq": "technique"}},
    include=["documents", "distances", "metadatas"],
)

print("Filtered results:")
for document, distance, metadata in zip(
    results_filtered["documents"][0],
    results_filtered["distances"][0],
    results_filtered["metadatas"][0],
):
    print(f"  [{distance:.4f}] {document}")
    print(f"          metadata: {metadata}")

updated_document = "RAG retrieves external documents and injects them into the LLM context."
collection.update(
    ids=["doc_0"],
    documents=[updated_document],
    embeddings=embed([updated_document]),
)

collection.delete(ids=["doc_4"])
print(f"\nAfter delete, count: {collection.count()}")