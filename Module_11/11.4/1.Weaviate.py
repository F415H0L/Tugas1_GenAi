import os

import weaviate
import weaviate.classes as wvc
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


def connect_client():
    if os.environ.get("WEAVIATE_URL") and os.environ.get("WEAVIATE_API_KEY"):
        return weaviate.connect_to_weaviate_cloud(
            cluster_url=os.environ["WEAVIATE_URL"],
            auth_credentials=weaviate.auth.AuthApiKey(
                os.environ["WEAVIATE_API_KEY"]
            ),
        )
    return weaviate.connect_to_local()


documents = [
    {"text": "RAG connects LLMs to external knowledge bases.", "category": "ai"},
    {"text": "Fine-tuning updates model weights on task-specific data.", "category": "ai"},
    {"text": "ChromaDB is an open-source local vector database.", "category": "database"},
]


def main() -> None:
    client = connect_client()
    try:
        collection_name = "AIDocument"
        if not client.collections.exists(collection_name):
            client.collections.create(
                name=collection_name,
                properties=[
                    wvc.config.Property(
                        name="text",
                        data_type=wvc.config.DataType.TEXT,
                    ),
                    wvc.config.Property(
                        name="source",
                        data_type=wvc.config.DataType.TEXT,
                    ),
                    wvc.config.Property(
                        name="category",
                        data_type=wvc.config.DataType.TEXT,
                    ),
                ],
                vectorizer_config=wvc.config.Configure.Vectorizer.none(),
            )

        collection = client.collections.get(collection_name)
        with collection.batch.dynamic() as batch:
            for document in documents:
                batch.add_object(
                    properties={
                        "text": document["text"],
                        "source": "guide",
                        "category": document["category"],
                    },
                    vector=embed([document["text"]])[0],
                )

        query_vector = embed(["external knowledge for LLMs"])[0]
        results = collection.query.near_vector(
            near_vector=query_vector,
            limit=3,
            return_properties=["text", "source", "category"],
        )

        print("Vector search:")
        for result in results.objects:
            print(f"  {result.properties}")

        hybrid_results = collection.query.hybrid(
            query="external knowledge LLM",
            vector=query_vector,
            alpha=0.5,
            limit=3,
            return_properties=["text", "source", "category"],
        )

        print("\nHybrid search:")
        for result in hybrid_results.objects:
            print(f"  {result.properties}")

        filtered_results = collection.query.near_vector(
            near_vector=embed(["vector database"])[0],
            limit=3,
            filters=wvc.query.Filter.by_property("category").equal("ai"),
            return_properties=["text", "source", "category"],
        )

        print("\nFiltered vector search (category=ai):")
        for result in filtered_results.objects:
            print(f"  {result.properties}")
    finally:
        client.close()


if __name__ == "__main__":
    main()