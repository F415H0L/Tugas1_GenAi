import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable, Mapping


def _load_module(alias: str, folder: str, filename: str) -> Any:
    module_path = Path(__file__).resolve().parents[1] / folder / filename
    spec = importlib.util.spec_from_file_location(alias, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def ingest_documents(
    input_dir: Path,
    indexer: Any,
    chunkers: Mapping[str, Callable[..., list[Any]]],
    chunk_strategy: str = "recursive",
    chunk_size: int = 400,
    overlap: int = 50,
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> tuple[int, int]:
    """Chunk and index every .txt and .md file under input_dir."""
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    if chunk_strategy not in chunkers:
        supported = ", ".join(sorted(chunkers))
        raise ValueError(
            f"Unknown chunk strategy {chunk_strategy!r}. Choose from: {supported}."
        )
    if chunk_strategy in {"fixed", "recursive"} and (
        chunk_size <= 0 or overlap < 0 or overlap >= chunk_size
    ):
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size.")
    if chunk_strategy == "sentence" and (
        sentences_per_chunk <= 0
        or overlap_sentences < 0
        or overlap_sentences >= sentences_per_chunk
    ):
        raise ValueError(
            "Require sentences_per_chunk > 0 and "
            "0 <= overlap_sentences < sentences_per_chunk."
        )

    paths = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.casefold() in {".txt", ".md"}
    )
    if not paths:
        raise ValueError(f"No .txt or .md files found under {input_dir}.")

    chunker = chunkers[chunk_strategy]
    added = 0
    processed_files = 0
    for path in paths:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            continue
        doc_id = path.relative_to(input_dir).as_posix()
        if chunk_strategy == "sentence":
            chunks = chunker(
                text,
                doc_id,
                sentences_per_chunk=sentences_per_chunk,
                overlap_sentences=overlap_sentences,
            )
        else:
            chunks = chunker(
                text,
                doc_id,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        if not chunks:
            continue

        before = indexer.count
        indexer.index_chunks(
            chunks,
            extra_metadata={"source_path": doc_id},
        )
        added += indexer.count - before
        processed_files += 1

    return added, processed_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest .txt and .md files into a ChromaDB collection."
    )
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--db-path", type=Path, default=Path("./chroma_db"))
    parser.add_argument("--collection", default="module_15_rag")
    parser.add_argument(
        "--chunk-strategy",
        choices=("fixed", "recursive", "sentence"),
        default="recursive",
    )
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--sentences-per-chunk", type=int, default=5)
    parser.add_argument("--overlap-sentences", type=int, default=1)
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc

    indexer_module = _load_module(
        "module_15_cli_rag_indexer", "15.3", "1.RAG Indexer.py"
    )
    fixed_module = _load_module(
        "module_15_cli_fixed_chunking",
        "15.2",
        "1.Fixed Character Chunking.py",
    )
    recursive_module = _load_module(
        "module_15_cli_recursive_chunking",
        "15.2",
        "2.Recursive Character Chunking.py",
    )
    sentence_module = _load_module(
        "module_15_cli_sentence_chunking",
        "15.2",
        "3.Sentence Chunking.py",
    )

    indexer = indexer_module.RAGIndexer(
        collection_name=args.collection,
        persist_dir=str(args.db_path),
    )
    chunkers = {
        "fixed": fixed_module.fixed_char_chunk,
        "recursive": recursive_module.recursive_split,
        "sentence": sentence_module.sentence_chunk,
    }
    added, processed_files = ingest_documents(
        args.input_dir,
        indexer,
        chunkers,
        chunk_strategy=args.chunk_strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        sentences_per_chunk=args.sentences_per_chunk,
        overlap_sentences=args.overlap_sentences,
    )
    print(
        f"Ingested {added} new chunks from {processed_files} files "
        f"into collection '{args.collection}'. Total: {indexer.count}"
    )


if __name__ == "__main__":
    main()
