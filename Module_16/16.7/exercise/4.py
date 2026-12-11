import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path
from statistics import fmean
from typing import Any


TEST_CASES = [
    {
        "question": "Apa yang dilakukan recursive chunking saat membagi teks?",
        "ground_truth": (
            "Recursive chunking mencoba memakai batas alami seperti paragraf, "
            "kalimat, lalu kata."
        ),
    },
    {
        "question": "Mengapa chunk menggunakan overlap?",
        "ground_truth": (
            "Overlap mengulang sebagian teks sebelumnya agar konteks penting "
            "tidak hilang di batas chunk."
        ),
    },
    {
        "question": "Bagaimana fixed-size chunking membagi dokumen?",
        "ground_truth": (
            "Fixed-size chunking memotong teks berdasarkan jumlah karakter "
            "yang ditentukan."
        ),
    },
    {
        "question": "Apa trade-off antara chunk kecil dan chunk besar?",
        "ground_truth": (
            "Chunk kecil memberi hasil pencarian yang lebih spesifik, "
            "sedangkan chunk besar mempertahankan lebih banyak konteks."
        ),
    },
    {
        "question": "Apa itu embedding dalam pencarian semantik?",
        "ground_truth": (
            "Embedding adalah representasi numerik teks dalam bentuk vektor "
            "yang membantu pencarian berdasarkan makna."
        ),
    },
    {
        "question": "Bagaimana hubungan embedding teks yang maknanya mirip?",
        "ground_truth": (
            "Teks dengan makna serupa diharapkan memiliki vektor yang "
            "berdekatan meskipun kata-katanya berbeda."
        ),
    },
    {
        "question": "Mengapa embedding query dan dokumen harus memakai model kompatibel?",
        "ground_truth": (
            "Keduanya harus memakai model kompatibel agar dimensinya cocok "
            "dan vektornya dapat dibandingkan."
        ),
    },
    {
        "question": "Apa yang dibandingkan cosine similarity?",
        "ground_truth": (
            "Cosine similarity membandingkan arah vektor untuk memperkirakan "
            "kemiripan semantik."
        ),
    },
    {
        "question": "Informasi apa yang disimpan pada record ChromaDB?",
        "ground_truth": (
            "Record menyimpan ID, teks, vektor, dan metadata seperti doc_id, "
            "nomor chunk, kategori, atau source_path."
        ),
    },
    {
        "question": "Apa manfaat penyimpanan persisten ChromaDB?",
        "ground_truth": (
            "Collection persisten menyimpan data agar tetap ada setelah "
            "program berhenti."
        ),
    },
    {
        "question": "Bagaimana metadata filter memengaruhi retrieval?",
        "ground_truth": (
            "Metadata filter membatasi pencarian ke record yang memenuhi "
            "kondisi metadata tertentu."
        ),
    },
    {
        "question": "Metrik jarak apa yang dapat digunakan collection Chroma?",
        "ground_truth": "Collection Chroma dapat menggunakan cosine distance.",
    },
    {
        "question": "Bagaimana retrieval memilih dokumen untuk sebuah query?",
        "ground_truth": (
            "Retrieval membuat embedding query, mencari vektor dokumen "
            "terdekat, lalu mengambil hasil top-k."
        ),
    },
    {
        "question": "Bagaimana Precision@3 dihitung?",
        "ground_truth": (
            "Precision@3 adalah jumlah hasil relevan pada tiga posisi teratas "
            "dibagi tiga."
        ),
    },
    {
        "question": "Apa tujuan mengambil hasil top-k?",
        "ground_truth": (
            "Top-k memilih sejumlah hasil dengan skor tertinggi untuk "
            "diberikan ke tahap berikutnya."
        ),
    },
    {
        "question": "Apa yang harus dilakukan model RAG saat konteks tidak cukup?",
        "ground_truth": (
            "Model harus menyatakan bahwa informasi tidak cukup dan tidak "
            "mengarang fakta."
        ),
    },
    {
        "question": "Mengapa prompt perlu menyertakan label sumber?",
        "ground_truth": (
            "Label sumber membantu model mengutip dokumen asal informasi."
        ),
    },
    {
        "question": "Apa yang dilakukan reranking sebelum generation?",
        "ground_truth": (
            "Reranking menyusun chunk kandidat berdasarkan relevansinya "
            "sebelum konteks dikirim ke model."
        ),
    },
    {
        "question": "Apa yang menentukan kualitas jawaban dalam pipeline RAG?",
        "ground_truth": (
            "Kualitas jawaban bergantung pada mutu sumber yang ditemukan dan "
            "kejelasan instruksi prompt."
        ),
    },
    {
        "question": "Apakah embedding langsung memberikan jawaban?",
        "ground_truth": (
            "Tidak. Embedding adalah representasi teks untuk membantu "
            "pencarian, bukan jawaban itu sendiri."
        ),
    },
]

METRICS = ("faithfulness", "answer_relevance", "context_recall")


class RAGEvalDashboard:
    """Run RAG evaluations, persist per-case scores, and print summaries."""

    def __init__(
        self,
        test_cases: list[dict[str, str]],
        pipeline: Any,
        evaluation_module: Any,
        csv_path: Path,
        client: Any,
        model: str,
    ) -> None:
        if len(test_cases) != 20:
            raise ValueError("RAGEvalDashboard requires exactly 20 test cases.")
        self.test_cases = test_cases
        self.pipeline = pipeline
        self.evaluation_module = evaluation_module
        self.csv_path = csv_path
        self.client = client
        self.model = model

    def run(self) -> list[Any]:
        results = []
        for index, case in enumerate(self.test_cases, start=1):
            case_results = self.evaluation_module.run_rag_eval(
                [case],
                self.pipeline,
                client=self.client,
                model=self.model,
            )
            if len(case_results) != 1:
                raise RuntimeError(
                    f"Evaluation returned an unexpected result count for case {index}."
                )
            results.extend(case_results)
            self.save_csv(results)
            result = case_results[0]
            print(
                f"[{index:02d}/20] "
                f"faithfulness={result.faithfulness:.3f}, "
                f"answer_relevance={result.answer_relevance:.3f}, "
                f"context_recall={result.context_recall:.3f}",
                flush=True,
            )

        self.print_report(results)
        return results

    def save_csv(self, results: list[Any]) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "question",
            "answer",
            "context",
            "ground_truth",
            *METRICS,
        ]
        with self.csv_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for result in results:
                writer.writerow(
                    {
                        field: getattr(result, field)
                        for field in fieldnames
                    }
                )

    @staticmethod
    def print_report(results: list[Any]) -> None:
        if not results:
            raise ValueError("Cannot report an empty evaluation.")

        print("\nPer-question RAG evaluation:")
        print(
            f"{'#':>2}  {'Question':<62}"
            f"{'Faith.':>8}{'Answer rel.':>12}{'Context rec.':>13}"
        )
        print("-" * 99)
        for index, result in enumerate(results, start=1):
            question = result.question
            if len(question) > 59:
                question = question[:56] + "..."
            print(
                f"{index:>2}  {question:<62}"
                f"{result.faithfulness:>8.3f}"
                f"{result.answer_relevance:>12.3f}"
                f"{result.context_recall:>13.3f}"
            )

        print("\nAggregate statistics:")
        print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
        print("-" * 46)
        for metric in METRICS:
            scores = [float(getattr(result, metric)) for result in results]
            print(
                f"{metric:<22}{fmean(scores):>8.3f}"
                f"{min(scores):>8.3f}{max(scores):>8.3f}"
            )
        print(f"\nTotal evaluated: {len(results)} questions")


def _load_module(alias: str, module_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(alias, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def _load_corpus(path: Path) -> dict[str, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"RAG evaluation corpus not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"RAG evaluation corpus is invalid JSON: {path}") from exc

    documents = payload.get("documents") if isinstance(payload, dict) else None
    if not isinstance(documents, dict) or not documents:
        raise ValueError("RAG evaluation corpus must contain a documents object.")
    if any(
        not isinstance(doc_id, str)
        or not doc_id
        or not isinstance(text, str)
        or not text
        for doc_id, text in documents.items()
    ):
        raise ValueError("Corpus documents must map non-empty IDs to text.")
    return documents


def _chunk_corpus(
    documents: dict[str, str],
    chunkers: dict[str, Any],
    chunking: str,
    chunk_size: int,
    overlap: int,
    sentences_per_chunk: int,
    sentence_overlap: int,
) -> list[Any]:
    chunks = []
    for doc_id, text in documents.items():
        if chunking == "sentence":
            document_chunks = chunkers[chunking](
                text,
                doc_id,
                sentences_per_chunk=sentences_per_chunk,
                overlap_sentences=sentence_overlap,
            )
        else:
            document_chunks = chunkers[chunking](
                text,
                doc_id,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        chunks.extend(document_chunks)
    return chunks


def _build_pipeline(
    args: argparse.Namespace,
    module_root: Path,
    documents: dict[str, str],
    client: Any,
    llm_model: str,
    chromadb: Any,
) -> Any:
    indexer_module = _load_module(
        "module_15_indexer_for_eval_dashboard",
        module_root / "Module_15" / "15.3" / "1.RAG Indexer.py",
    )
    retriever_module = _load_module(
        "module_15_retriever_for_eval_dashboard",
        module_root
        / "Module_15"
        / "15.4"
        / "1.Retrieval with Metadata Filtering.py",
    )
    prompt_module = _load_module(
        "module_15_prompt_for_eval_dashboard",
        module_root / "Module_15" / "15.5" / "1.RAG Prompt Builder.py",
    )
    reranker_module = _load_module(
        "module_15_reranker_for_eval_dashboard",
        module_root / "Module_15" / "15.6" / "1.Reranking.py",
    )
    fixed_module = _load_module(
        "module_15_fixed_chunking_for_eval_dashboard",
        module_root / "Module_15" / "15.2" / "1.Fixed Character Chunking.py",
    )
    recursive_module = _load_module(
        "module_15_recursive_chunking_for_eval_dashboard",
        module_root
        / "Module_15"
        / "15.2"
        / "2.Recursive Character Chunking.py",
    )
    sentence_module = _load_module(
        "module_15_sentence_chunking_for_eval_dashboard",
        module_root / "Module_15" / "15.2" / "3.Sentence Chunking.py",
    )
    pipeline_module = _load_module(
        "module_15_pipeline_for_eval_dashboard",
        module_root / "Module_15" / "15.7" / "1.Full RAG Pipeline.py",
    )

    indexer = indexer_module.RAGIndexer(
        collection_name=args.collection,
        persist_dir=args.db_path,
    )
    chunkers = {
        "fixed": fixed_module.fixed_char_chunk,
        "recursive": recursive_module.recursive_split,
        "sentence": sentence_module.sentence_chunk,
    }
    indexed_chunks = _chunk_corpus(
        documents,
        chunkers,
        args.chunking,
        args.chunk_size,
        args.overlap,
        args.sentences_per_chunk,
        args.sentence_overlap,
    )

    collection = chromadb.PersistentClient(path=args.db_path).get_collection(
        name=args.collection
    )
    stored = collection.get(include=["documents", "metadatas"])
    expected_records = {
        f"{chunk.doc_id}_chunk_{chunk.chunk_index}": (
            chunk.doc_id,
            chunk.chunk_index,
            chunk.text,
        )
        for chunk in indexed_chunks
    }
    actual_records = {
        item_id: (
            str(metadata.get("doc_id", "")),
            int(metadata.get("chunk_index", -1)),
            text,
        )
        for item_id, metadata, text in zip(
            stored["ids"],
            stored["metadatas"],
            stored["documents"],
        )
    }
    if actual_records and actual_records != expected_records:
        raise RuntimeError(
            f"Collection {args.collection!r} contains a different corpus. "
            "Choose a new --collection name."
        )
    if not actual_records:
        indexer.index_chunks(indexed_chunks)
        stored = collection.get(include=["documents", "metadatas"])
        actual_records = {
            item_id: (
                str(metadata.get("doc_id", "")),
                int(metadata.get("chunk_index", -1)),
                text,
            )
            for item_id, metadata, text in zip(
                stored["ids"],
                stored["metadatas"],
                stored["documents"],
            )
        }
    if actual_records != expected_records:
        raise RuntimeError("The evaluation corpus was not indexed as expected.")

    retriever = retriever_module.RAGRetriever(collection)
    return pipeline_module.RAGPipeline(
        indexer=indexer,
        retriever=retriever,
        prompt_builder=prompt_module.RAGPromptBuilder(),
        chunkers=chunkers,
        generation_client=client,
        generation_provider="sumopod",
        generation_model=llm_model,
        reranker=reranker_module.llm_rerank,
        use_reranking=args.rerank,
        first_pass_k=args.first_pass_k,
        final_k=args.final_k,
    )


def main() -> None:
    module_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the Module 15 RAG pipeline on 20 test cases, "
            "save a CSV, and print per-question and aggregate metrics."
        )
    )
    parser.add_argument("--db-path", default="./chroma_db")
    parser.add_argument(
        "--collection",
        default="module_16_7_eval_dashboard",
        help="Dedicated collection for the evaluation corpus.",
    )
    parser.add_argument(
        "--csv",
        default=str(Path(__file__).with_name("rag_eval_results.csv")),
        help="Path for the results CSV.",
    )
    parser.add_argument(
        "--chunking",
        choices=("fixed", "recursive", "sentence"),
        default="recursive",
    )
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--sentences-per-chunk", type=int, default=5)
    parser.add_argument("--sentence-overlap", type=int, default=1)
    parser.add_argument("--first-pass-k", type=int, default=10)
    parser.add_argument("--final-k", type=int, default=3)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--llm-model")
    parser.add_argument("--eval-model")
    args = parser.parse_args()
    if args.chunk_size <= 0 or args.overlap < 0 or args.overlap >= args.chunk_size:
        parser.error("--chunk-size must be positive and overlap must be smaller.")
    if args.first_pass_k <= 0 or args.final_k <= 0:
        parser.error("--first-pass-k and --final-k must be greater than zero.")
    if args.sentences_per_chunk <= 0:
        parser.error("--sentences-per-chunk must be greater than zero.")
    if not 0 <= args.sentence_overlap < args.sentences_per_chunk:
        parser.error(
            "--sentence-overlap must be non-negative and smaller than "
            "--sentences-per-chunk."
        )

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc

    api_key = os.getenv("SUMOPOD_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set SUMOPOD_API_KEY in .env to run generation and evaluation."
        )
    try:
        import chromadb
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install chromadb openai"
        ) from exc

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1"),
    )
    llm_model = args.llm_model or os.getenv(
        "SUMOPOD_LLM_MODEL", "deepseek-v4-flash"
    )
    eval_model = args.eval_model or os.getenv(
        "SUMOPOD_EVAL_MODEL", llm_model
    )
    corpus = _load_corpus(
        module_root / "Module_15" / "15.8" / "chunk_size_eval_dataset.json"
    )
    pipeline = _build_pipeline(
        args,
        module_root,
        corpus,
        client,
        llm_model,
        chromadb,
    )
    evaluation_module = _load_module(
        "module_16_rag_eval_for_dashboard",
        module_root
        / "Module_16"
        / "16.6"
        / "1.RAG Evaluation Framework.py",
    )
    dashboard = RAGEvalDashboard(
        test_cases=TEST_CASES,
        pipeline=pipeline,
        evaluation_module=evaluation_module,
        csv_path=Path(args.csv),
        client=client,
        model=eval_model,
    )
    results = dashboard.run()
    print(f"\nCSV saved to: {Path(args.csv).resolve()}")
    print(f"Dashboard finished with {len(results)} evaluated cases.")


if __name__ == "__main__":
    main()