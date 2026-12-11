import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ChunkQuality:
    text: str
    average_sentence_length: float
    vocabulary_richness: float
    ends_mid_sentence: bool
    score: float


class ChunkQualityScorer:
    """Score sentence length, vocabulary diversity, and sentence boundaries."""

    def score(self, chunk: str) -> ChunkQuality:
        text = chunk.strip()
        words = re.findall(r"\b[\w'-]+\b", text.casefold())
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.strip()
        ]
        sentence_lengths = [
            len(re.findall(r"\b[\w'-]+\b", sentence))
            for sentence in sentences
        ]
        average_sentence_length = (
            sum(sentence_lengths) / len(sentence_lengths)
            if sentence_lengths
            else 0.0
        )
        vocabulary_richness = len(set(words)) / len(words) if words else 0.0
        ends_mid_sentence = bool(
            text and not re.search(r"[.!?][\"'”’)\]]*\s*$", text)
        )

        if average_sentence_length < 8:
            sentence_length_score = average_sentence_length / 8
        elif average_sentence_length <= 30:
            sentence_length_score = 1.0
        else:
            sentence_length_score = max(
                0.0,
                1.0 - (average_sentence_length - 30) / 30,
            )
        boundary_score = 0.0 if ends_mid_sentence or not text else 1.0
        total_score = (
            0.4 * sentence_length_score
            + 0.35 * vocabulary_richness
            + 0.25 * boundary_score
        )

        return ChunkQuality(
            text=text,
            average_sentence_length=round(average_sentence_length, 2),
            vocabulary_richness=round(vocabulary_richness, 4),
            ends_mid_sentence=ends_mid_sentence,
            score=round(total_score, 4),
        )

    def filter_chunks(
        self,
        chunks: list[str],
        threshold: float,
    ) -> list[str]:
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        return [
            chunk
            for chunk in chunks
            if self.score(chunk).score >= threshold
        ]


def chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if max_chars <= 0 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("Require max_chars > 0 and 0 <= overlap_chars < max_chars.")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        value = text[start:end].strip()
        if value:
            chunks.append(value)
        if end == len(text):
            break
        start = end - overlap_chars
    return chunks


def score_chunks(
    chunks: list[str],
    max_chars: int,
    threshold: float,
) -> dict[str, object]:
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    scorer = ChunkQualityScorer()
    scored = [scorer.score(chunk) for chunk in chunks]
    lengths = [len(chunk) for chunk in chunks]
    return {
        "chunk_count": len(chunks),
        "average_chars": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "short_chunks": sum(length < max_chars * 0.1 for length in lengths),
        "oversized_chunks": sum(length > max_chars for length in lengths),
        "empty_chunks": sum(not chunk.strip() for chunk in chunks),
        "threshold": threshold,
        "passed_count": sum(item.score >= threshold for item in scored),
        "filtered_count": sum(item.score < threshold for item in scored),
        "chunks": [
            {
                "index": index,
                "characters": len(item.text),
                "average_sentence_length": item.average_sentence_length,
                "vocabulary_richness": item.vocabulary_richness,
                "ends_mid_sentence": item.ends_mid_sentence,
                "score": item.score,
                "passed": item.score >= threshold,
            }
            for index, item in enumerate(scored)
        ],
        "passed_chunks": [
            item.text for item in scored if item.score >= threshold
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score chunk quality and filter chunks below a threshold."
    )
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="Text file to score; prompted interactively when omitted.",
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")

    if args.file is not None:
        file_path = args.file
    else:
        default_file = (
            Path(__file__).resolve().parents[3] / "docs" / "contoh-rag.txt"
        )
        if default_file.is_file():
            file_path = default_file
            print(f"Menggunakan file contoh: {file_path}")
        else:
            file_path = Path(
                input("Masukkan path file .txt/.md: ").strip().strip('"')
            )
    if not file_path.is_file():
        parser.error(f"file does not exist: {file_path}")
    text = file_path.read_text(encoding="utf-8")
    chunks = chunk_text(text, args.chunk_size, args.overlap)
    result = score_chunks(chunks, args.chunk_size, args.threshold)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
