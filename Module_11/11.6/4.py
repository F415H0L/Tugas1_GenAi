import argparse
import json
from pathlib import Path
from typing import Any

import chromadb


def export_collection(
    collection: chromadb.Collection,
    export_path: str | Path,
) -> int:
    """Export a Chroma collection as a JSON list of document dictionaries."""
    records: list[dict[str, Any]] = []
    batch_size = 500

    for offset in range(0, collection.count(), batch_size):
        batch = collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "embeddings", "metadatas"],
        )
        for document_id, text, embedding, metadata in zip(
            batch["ids"],
            batch["documents"],
            batch["embeddings"],
            batch["metadatas"],
        ):
            records.append(
                {
                    "id": document_id,
                    "text": text,
                    "embedding": embedding.tolist()
                    if hasattr(embedding, "tolist")
                    else embedding,
                    "metadata": metadata or {},
                }
            )

    output_path = Path(export_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return len(records)


def import_collection(
    client: chromadb.ClientAPI,
    collection_name: str,
    import_path: str | Path,
    batch_size: int = 500,
) -> int:
    """Import JSON records into a Chroma collection, preserving embeddings."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    input_path = Path(import_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Export file does not exist: {input_path}")

    records = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Export JSON must contain a list of records")

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    imported = 0

    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        if any(
            not isinstance(record, dict)
            or not all(key in record for key in ("id", "text", "embedding", "metadata"))
            for record in batch
        ):
            raise ValueError(
                "Each record must contain id, text, embedding, and metadata."
            )

        collection.upsert(
            ids=[record["id"] for record in batch],
            documents=[record["text"] for record in batch],
            embeddings=[record["embedding"] for record in batch],
            metadatas=[record["metadata"] for record in batch],
        )
        imported += len(batch)

    return imported


def create_demo_source() -> chromadb.Collection:
    client = chromadb.Client()
    collection = client.get_or_create_collection(
        name="migration_source",
        metadata={"hnsw:space": "cosine"},
    )
    collection.upsert(
        ids=["doc_1", "doc_2"],
        documents=[
            "RAG retrieves external knowledge for language models.",
            "Vector databases store embeddings for similarity search.",
        ],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        metadatas=[
            {"source": "guide", "topic": "rag"},
            {"source": "guide", "topic": "vectors"},
        ],
    )
    return collection


def main() -> None:
    parser = argparse.ArgumentParser(description="Export or import a Chroma collection.")
    parser.add_argument("operation", choices=("export", "import", "demo"))
    parser.add_argument("--path", default="chroma_export.json")
    parser.add_argument("--collection", default="migration_collection")
    args = parser.parse_args()

    if args.operation == "demo":
        source = create_demo_source()
        export_path = Path(args.path)
        exported = export_collection(source, export_path)
        target_client = chromadb.Client()
        imported = import_collection(target_client, args.collection, export_path)
        print(f"Exported: {exported} records")
        print(f"Imported: {imported} records")
        print(
            f"Target collection count: "
            f"{target_client.get_collection(args.collection).count()}"
        )
        return

    client = chromadb.PersistentClient(path=str(Path(__file__).parent / "chroma_db"))
    if args.operation == "export":
        collection = client.get_collection(args.collection)
        print(f"Exported: {export_collection(collection, args.path)} records")
    else:
        print(
            f"Imported: "
            f"{import_collection(client, args.collection, args.path)} records"
        )


if __name__ == "__main__":
    main()