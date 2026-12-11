"""Inline citation extraction and formatting for retrieved chunks."""

import re

from src.retriever import RetrievedChunk


def extract_cited_sources(answer: str, chunks: list[RetrievedChunk]) -> list[dict]:
    """Extract unique cited [Source N] entries in order of first appearance."""
    cited: list[dict] = []
    seen: set[int] = set()

    for match in re.finditer(r"\[Source\s*(\d+)\]", answer, flags=re.IGNORECASE):
        num = int(match.group(1))
        if num in seen or num < 1 or num > len(chunks):
            continue
        seen.add(num)
        chunk = chunks[num - 1]
        excerpt = chunk.text[:220].replace("\n", " ").strip()
        if len(chunk.text) > 220:
            excerpt += "..."
        cited.append(
            {
                "number": num,
                "source": chunk.source,
                "page": chunk.page,
                "score": chunk.score,
                "excerpt": excerpt,
            }
        )
    return cited


def format_sources_for_display(cited: list[dict]) -> str:
    """Format extracted citation metadata into readable markdown."""
    if not cited:
        return ""
    lines = ["**Sources Cited:**"]
    for item in cited:
        page_str = f", p.{item['page']}" if item.get("page") else ""
        lines.append(
            f"- **[Source {item['number']}]** `{item['source']}`{page_str} "
            f"(relevance: {item['score']:.2f}) — _{item['excerpt']}_"
        )
    return "\n".join(lines)
