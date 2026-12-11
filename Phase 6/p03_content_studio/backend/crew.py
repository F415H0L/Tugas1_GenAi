"""CrewAI 4-agent sequential content production pipeline."""

from dataclasses import dataclass
import os
from typing import Any, Callable

from crewai import Agent, Crew, LLM, Process, Task
from dotenv import load_dotenv

from backend.tools import ResearchSummaryTool, SEOAnalyserTool, WordCountTool

load_dotenv()


@dataclass
class ContentBrief:
    """Parameters defining a multi-agent content generation job."""

    topic: str
    audience: str = "Software Engineers & AI Builders"
    tone: str = "Informative, practical, and clear"
    target_words: int = 900
    seo_keyword: str = ""


def default_crew_model() -> str:
    """Return default CrewAI model prioritizing Sumopod when configured."""
    if os.getenv("SUMOPOD_API_KEY"):
        return os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
    return "gpt-4o"


def _build_llm(model: str) -> LLM:
    sumopod_key = os.getenv("SUMOPOD_API_KEY")
    if sumopod_key and not model.startswith("anthropic/"):
        qualified = model if "/" in model else f"openai/{model}"
        base_url = os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
        return LLM(
            model=qualified,
            api_key=sumopod_key,
            base_url=base_url,
            temperature=0.5,
        )
    return LLM(model=model, temperature=0.5)


def build_crew(
    brief: ContentBrief,
    model: str | None = None,
    task_callback: Callable[[Any], None] | None = None,
) -> Crew:
    """Construct the 4-agent sequential Crew (Researcher -> Writer -> Editor -> SEO)."""
    selected_model = model or default_crew_model()
    llm = _build_llm(selected_model)
    keyword = brief.seo_keyword.strip() or brief.topic

    research_tool = ResearchSummaryTool()
    word_tool = WordCountTool()
    seo_tool = SEOAnalyserTool()

    researcher = Agent(
        role="Senior Research Analyst",
        goal=f"Compile accurate technical insights and a clear outline on '{brief.topic}'.",
        backstory=(
            "You dissect complex Generative AI and software engineering topics into "
            "factual, audience-ready talking points with zero fluff."
        ),
        tools=[research_tool],
        llm=llm,
        verbose=False,
    )

    writer = Agent(
        role="Technical Content Writer",
        goal=f"Draft an engaging ~{brief.target_words}-word markdown article for {brief.audience}.",
        backstory=(
            "You transform research briefs into well-structured markdown articles "
            "with crisp headings, concrete examples, and smooth flow."
        ),
        tools=[word_tool],
        llm=llm,
        verbose=False,
    )

    editor = Agent(
        role="Managing Technical Editor",
        goal="Refine clarity, technical precision, tone consistency, and pacing.",
        backstory=(
            "You tighten prose, eliminate repetition, verify heading hierarchy, "
            "and ensure the target word budget is respected."
        ),
        tools=[word_tool, seo_tool],
        llm=llm,
        verbose=False,
    )

    seo_specialist = Agent(
        role="SEO Content Specialist",
        goal=f"Optimize the final article for '{keyword}' without sacrificing readability.",
        backstory=(
            "You polish titles, meta descriptions, keyword placement, and markdown "
            "formatting so articles rank well and read naturally."
        ),
        tools=[seo_tool, word_tool],
        llm=llm,
        verbose=False,
    )

    research_task = Task(
        description=(
            f"Research the topic '{brief.topic}' for audience '{brief.audience}'. "
            f"Use research_outline_builder and produce structured key points, examples, "
            f"and section recommendations in a '{brief.tone}' tone."
        ),
        expected_output="A detailed markdown research brief with section outline and key takeaways.",
        agent=researcher,
    )

    writing_task = Task(
        description=(
            f"Using the research brief, write a full markdown article about '{brief.topic}' "
            f"targeting ~{brief.target_words} words in a '{brief.tone}' tone for '{brief.audience}'. "
            f"Include clear H1/H2 headings and verify length with word_counter."
        ),
        expected_output=f"A complete markdown draft of roughly {brief.target_words} words.",
        agent=writer,
        context=[research_task],
    )

    editing_task = Task(
        description=(
            f"Edit the draft for clarity, strong transitions, accuracy, and '{brief.tone}' tone. "
            f"Check length with word_counter and verify SEO baseline for '{keyword}' with seo_analyser."
        ),
        expected_output="An edited, publication-quality markdown article.",
        agent=editor,
        context=[writing_task],
    )

    seo_task = Task(
        description=(
            f"Audit the edited article with seo_analyser for target keyword '{keyword}'. "
            "Ensure natural keyword placement in H1/H2 and opening paragraph, add a concise "
            "SEO Meta Description block at the top (quoted or HTML comment/callout), and output "
            "ONLY the final polished markdown article."
        ),
        expected_output="Final SEO-optimized markdown article ready for publication.",
        agent=seo_specialist,
        context=[editing_task],
    )

    return Crew(
        agents=[researcher, writer, editor, seo_specialist],
        tasks=[research_task, writing_task, editing_task, seo_task],
        process=Process.sequential,
        task_callback=task_callback,
        verbose=False,
    )
