"""Custom CrewAI tools for word counting, SEO analysis, and research structuring."""

import re
from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class WordCountInput(BaseModel):
    """Input schema for WordCountTool."""

    text: str = Field(..., description="Markdown or plain text to analyze")


class WordCountTool(BaseTool):
    """Count words, headings, paragraphs, and estimated reading time."""

    name: str = "word_counter"
    description: str = (
        "Count words, paragraphs, headings, and reading time in draft content."
    )
    args_schema: Type[BaseModel] = WordCountInput

    def _run(self, text: str) -> str:
        words = re.findall(r"\b\w+\b", text)
        paragraphs = [p for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
        headings = [line for line in text.splitlines() if line.strip().startswith("#")]
        read_minutes = max(1, round(len(words) / 200))
        return (
            f"Word count: {len(words)}\n"
            f"Paragraphs: {len(paragraphs)}\n"
            f"Headings: {len(headings)}\n"
            f"Estimated reading time: ~{read_minutes} min"
        )


class SEOAnalyserInput(BaseModel):
    """Input schema for SEOAnalyserTool."""

    text: str = Field(..., description="Draft markdown article")
    keyword: str = Field(..., description="Primary SEO target keyword or phrase")


class SEOAnalyserTool(BaseTool):
    """Analyze keyword density, heading usage, and opening paragraph placement."""

    name: str = "seo_analyser"
    description: str = (
        "Analyze markdown article SEO metrics for a given target keyword."
    )
    args_schema: Type[BaseModel] = SEOAnalyserInput

    def _run(self, text: str, keyword: str) -> str:
        words = re.findall(r"\b\w+\b", text.lower())
        total_words = max(1, len(words))
        kw = keyword.strip().lower()
        kw_count = len(re.findall(re.escape(kw), text.lower())) if kw else 0
        density = (kw_count / total_words) * 100

        headings = [line.lower() for line in text.splitlines() if line.strip().startswith("#")]
        in_headings = any(kw in h for h in headings) if kw else False
        first_para = text.strip().split("\n\n")[0].lower() if text.strip() else ""
        in_intro = kw in first_para if kw else False

        suggestions: list[str] = []
        if not in_headings:
            suggestions.append("Include the target keyword in at least one H1/H2 heading.")
        if not in_intro:
            suggestions.append("Mention the target keyword in the opening paragraph.")
        if density < 0.5:
            suggestions.append("Keyword density is low (<0.5%); reinforce naturally.")
        elif density > 2.5:
            suggestions.append("Keyword density is high (>2.5%); avoid over-optimization.")

        status = "Good" if not suggestions else "; ".join(suggestions)
        return (
            f"Target keyword: '{keyword}'\n"
            f"Occurrences: {kw_count} / {total_words} words ({density:.2f}% density)\n"
            f"In headings: {in_headings}\n"
            f"In opening paragraph: {in_intro}\n"
            f"Recommendations: {status}"
        )


class ResearchSummaryInput(BaseModel):
    """Input schema for ResearchSummaryTool."""

    topic: str = Field(..., description="Article topic")
    audience: str = Field(..., description="Intended reader persona")


class ResearchSummaryTool(BaseTool):
    """Generate a structured research outline and angle checklist for a topic."""

    name: str = "research_outline_builder"
    description: str = (
        "Build a structured research outline and audience-aligned questions for a topic."
    )
    args_schema: Type[BaseModel] = ResearchSummaryInput

    def _run(self, topic: str, audience: str) -> str:
        return (
            f"Research Framework for '{topic}' (Audience: {audience})\n"
            "1. Core Problem & Why It Matters Now\n"
            "2. Key Technical Concepts & Architecture\n"
            "3. Concrete Practical Example / Implementation Walkthrough\n"
            "4. Common Pitfalls & Trade-offs\n"
            "5. Actionable Next Steps & Summary Takeaways"
        )
