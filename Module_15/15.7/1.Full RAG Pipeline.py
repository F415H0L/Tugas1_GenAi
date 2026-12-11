import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Callable, Mapping


class RAGPipeline:
    """Orchestrate document indexing, retrieval, reranking, and generation."""

    def __init__(
        self,
        indexer: Any,
        retriever: Any,
        prompt_builder: Any,
        chunkers: Mapping[str, Callable[..., list[Any]]],
        generation_client: Any,
        generation_provider: str,
        generation_model: str,
        reranker: Callable[..., list[Any]],
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ) -> None:
        if first_pass_k <= 0 or final_k <= 0:
            raise ValueError("first_pass_k and final_k must be greater than zero.")
        if generation_provider not in {"sumopod", "openai", "anthropic"}:
            raise ValueError(
                "generation_provider must be 'sumopod', 'openai', or 'anthropic'."
            )
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = prompt_builder
        self.chunkers = dict(chunkers)
        self.generation_client = generation_client
        self.generation_provider = generation_provider
        self.generation_model = generation_model
        self.reranker = reranker
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs: Any,
    ) -> None:
        """Chunk, embed, and index a batch of documents."""
        if len(texts) != len(doc_ids):
            raise ValueError("texts and doc_ids must have the same length.")
        try:
            chunker = self.chunkers[strategy]
        except KeyError as exc:
            supported = ", ".join(sorted(self.chunkers))
            raise ValueError(
                f"Unknown chunking strategy {strategy!r}. Choose from: {supported}."
            ) from exc

        chunks = []
        for text, doc_id in zip(texts, doc_ids):
            chunks.extend(chunker(text, doc_id, **chunk_kwargs))
        self.indexer.index_chunks(chunks)

    def _retrieve(
        self,
        query: str,
        metadata_filter: dict[str, Any] | None,
    ) -> list[Any]:
        if self.use_reranking:
            candidates = self.retriever.retrieve(
                query,
                k=self.first_pass_k,
                metadata_filter=metadata_filter,
            )
            if len(candidates) <= self.final_k:
                return candidates
            return self.reranker(query, candidates, top_k=self.final_k)
        return self.retriever.retrieve(
            query,
            k=self.final_k,
            metadata_filter=metadata_filter,
        )

    def _generate(self, system: str, user: str) -> str:
        if self.generation_provider == "anthropic":
            response = self.generation_client.messages.create(
                model=self.generation_model,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return "".join(
                block.text
                for block in response.content
                if getattr(block, "type", None) == "text"
            )

        response = self.generation_client.chat.completions.create(
            model=self.generation_model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        answer = response.choices[0].message.content
        if answer is None:
            raise RuntimeError("The generation model returned an empty answer.")
        return answer

    def query(
        self,
        question: str,
        metadata_filter: dict[str, Any] | None = None,
        min_score: float = 0.3,
    ) -> dict[str, Any]:
        """Retrieve context, optionally rerank it, and generate an answer."""
        chunks = self._retrieve(question, metadata_filter)
        build_with_context = getattr(
            self.prompt_builder,
            "build_with_context",
            None,
        )
        if callable(build_with_context):
            system, user, context = build_with_context(
                question,
                chunks,
                min_score=min_score,
            )
        else:
            system, user = self.prompt_builder.build(
                question,
                chunks,
                min_score=min_score,
            )
            context = "\n\n".join(chunk.text for chunk in chunks)
        answer = self._generate(system, user)
        return {
            "question": question,
            "answer": answer,
            "context": context,
            "sources": [
                {
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                    "score": chunk.score,
                }
                for chunk in chunks
            ],
            "chunks_used": len(chunks),
        }


def _load_module(alias: str, folder: str, filename: str) -> Any:
    module_path = Path(__file__).resolve().parents[1] / folder / filename
    spec = importlib.util.spec_from_file_location(alias, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Module 15 retrieval-augmented generation pipeline."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to answer; prompted interactively when omitted.",
    )
    parser.add_argument("--db-path", default="./chroma_db")
    parser.add_argument("--collection", default="module_15_rag")
    parser.add_argument(
        "--provider",
        choices=("sumopod", "openai", "anthropic"),
        default="sumopod",
    )
    parser.add_argument("--model")
    parser.add_argument("--first-pass-k", type=int, default=10)
    parser.add_argument("--final-k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=0.3)
    parser.add_argument("--category")
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    question = args.question or input("Masukkan pertanyaan: ").strip()
    if not question:
        parser.error("question must not be empty.")

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc

    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install chromadb"
        ) from exc

    indexer_module = _load_module(
        "module_15_rag_indexer", "15.3", "1.RAG Indexer.py"
    )
    retriever_module = _load_module(
        "module_15_rag_retriever",
        "15.4",
        "1.Retrieval with Metadata Filtering.py",
    )
    prompt_module = _load_module(
        "module_15_rag_prompt", "15.5", "1.RAG Prompt Builder.py"
    )
    reranker_module = _load_module(
        "module_15_reranker", "15.6", "1.Reranking.py"
    )
    fixed_module = _load_module(
        "module_15_fixed_chunking", "15.2", "1.Fixed Character Chunking.py"
    )
    recursive_module = _load_module(
        "module_15_recursive_chunking",
        "15.2",
        "2.Recursive Character Chunking.py",
    )
    sentence_module = _load_module(
        "module_15_sentence_chunking", "15.2", "3.Sentence Chunking.py"
    )

    api_key = os.getenv("SUMOPOD_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set SUMOPOD_API_KEY for document and query embeddings."
        )

    embedding_model = os.getenv(
        "SUMOPOD_EMBED_MODEL", "text-embedding-3-large"
    )

    if args.provider == "sumopod":
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Install dependencies with: pip install openai"
            ) from exc
        generation_client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1"),
        )
        generation_model = args.model or os.getenv(
            "SUMOPOD_LLM_MODEL", "deepseek-v4-flash"
        )
    elif args.provider == "openai":
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise RuntimeError("Set OPENAI_API_KEY before generating with OpenAI.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Install dependencies with: pip install openai"
            ) from exc
        generation_client = OpenAI(api_key=openai_api_key)
        generation_model = args.model or "gpt-4o-mini"
    else:
        anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        if not anthropic_api_key:
            raise RuntimeError(
                "Set ANTHROPIC_API_KEY before generating with Anthropic."
            )
        if not args.model:
            raise ValueError("Provide --model when using --provider anthropic.")
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError(
                "Install dependencies with: pip install anthropic"
            ) from exc
        generation_client = Anthropic(api_key=anthropic_api_key)
        generation_model = args.model

    database_path = str(args.db_path)
    indexer = indexer_module.RAGIndexer(
        args.collection,
        persist_dir=database_path,
        embedding_model=embedding_model,
    )
    collection = chromadb.PersistentClient(path=database_path).get_collection(
        name=args.collection
    )
    retriever = retriever_module.RAGRetriever(collection)
    chunkers = {
        "fixed": fixed_module.fixed_char_chunk,
        "recursive": recursive_module.recursive_split,
        "sentence": sentence_module.sentence_chunk,
    }
    pipeline = RAGPipeline(
        indexer=indexer,
        retriever=retriever,
        prompt_builder=prompt_module.RAGPromptBuilder(),
        chunkers=chunkers,
        generation_client=generation_client,
        generation_provider=args.provider,
        generation_model=generation_model,
        reranker=reranker_module.llm_rerank,
        use_reranking=args.rerank,
        first_pass_k=args.first_pass_k,
        final_k=args.final_k,
    )
    metadata_filter = {"category": args.category} if args.category else None
    result = pipeline.query(
        question,
        metadata_filter=metadata_filter,
        min_score=args.min_score,
    )
    print(result["answer"])
    print("\nSources:")
    for source in result["sources"]:
        print(
            f"- {source['doc_id']} / chunk {source['chunk_index']} "
            f"({source['score']:.3f})"
        )


if __name__ == "__main__":
    main()
