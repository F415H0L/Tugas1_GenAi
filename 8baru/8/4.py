import hashlib
import os
from pathlib import Path
import sqlite3
from typing import Optional

import numpy as np
from dotenv import load_dotenv
import voyageai

load_dotenv()

MODEL_NAME = "voyage-3"
DEFAULT_CACHE_PATH = Path(__file__).with_name("embeddings_cache.sqlite3")


def _cache_key(text: str, model: str) -> str:
    """Create a stable cache key that includes both model and exact input text."""
    return hashlib.sha256(f"{model}\0{text}".encode("utf-8")).hexdigest()


def embed_with_cache(
    texts: list[str],
    model: str = MODEL_NAME,
    db_path: str | Path = DEFAULT_CACHE_PATH,
    client: Optional[voyageai.Client] = None,
) -> np.ndarray:
    """Embed texts with Voyage, caching vectors in SQLite by text and model."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    if client is None:
        api_key = os.environ.get("VOYAGE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set VOYAGE_API_KEY in .env before creating uncached embeddings."
            )
        client = voyageai.Client(api_key=api_key)

    cache_path = Path(db_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    keys_by_text = {text: _cache_key(text, model) for text in texts}
    vectors_by_key: dict[str, np.ndarray] = {}
    missing: dict[str, str] = {}

    with sqlite3.connect(cache_path) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS embeddings ("
            "cache_key TEXT PRIMARY KEY, "
            "model TEXT NOT NULL, "
            "vector BLOB NOT NULL)"
        )

        for text in texts:
            key = keys_by_text[text]
            if key in vectors_by_key or key in missing:
                continue

            row = connection.execute(
                "SELECT vector FROM embeddings WHERE cache_key = ?", (key,)
            ).fetchone()
            if row is None:
                missing[key] = text
            else:
                vectors_by_key[key] = np.frombuffer(
                    row[0], dtype=np.float32
                ).copy()

        if missing:
            response = client.embed(
                list(missing.values()), model=model, input_type="document"
            )
            embeddings = response.embeddings
            if len(embeddings) != len(missing):
                raise ValueError(
                    "Voyage returned an unexpected number of embeddings."
                )

            pending_rows = []
            for (key, _text), embedding in zip(missing.items(), embeddings):
                vector = np.asarray(embedding, dtype=np.float32)
                vectors_by_key[key] = vector
                pending_rows.append((key, model, vector.tobytes()))

            with connection:
                connection.executemany(
                    "INSERT OR REPLACE INTO embeddings "
                    "(cache_key, model, vector) VALUES (?, ?, ?)",
                    pending_rows,
                )

    return np.stack(
        [vectors_by_key[keys_by_text[text]] for text in texts]
    ).astype(np.float32, copy=False)


if __name__ == "__main__":
    sample_texts = [
        "Retrieval-Augmented Generation combines search with LLMs.",
        "RAG retrieves documents then generates an answer from them.",
        "The Eiffel Tower is in Paris.",
    ]
    embeddings = embed_with_cache(sample_texts)
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Cache database: {DEFAULT_CACHE_PATH}")