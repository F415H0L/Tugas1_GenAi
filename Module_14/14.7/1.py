"""Three-agent technical blog content pipeline."""

import os

from crewai import Agent, Crew, LLM, Process, Task
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("ANTHROPIC_API_KEY is not set in the .env file.")

llm = LLM(
    model="openai/qwen/qwen3.8-max:free",
    api_key=api_key,
    base_url="https://api.xkiro.com/v1",
)

researcher = Agent(
    role="Technical Researcher",
    goal="Find accurate, practical key points for technical blog posts.",
    backstory=(
        "You research machine learning concepts for software developers. "
        "You distinguish fine-tuning from RAG precisely and avoid unsupported claims."
    ),
    llm=llm,
    allow_delegation=False,
    verbose=False,
)

outline_writer = Agent(
    role="Outline Writer",
    goal="Turn research findings into a clear, useful blog-post structure.",
    backstory=(
        "You are an experienced technical editor. You organize complex topics "
        "into logical sections with a strong progression for readers."
    ),
    llm=llm,
    allow_delegation=False,
    verbose=False,
)

full_writer = Agent(
    role="Full Technical Writer",
    goal="Expand an approved outline into a practical and accurate technical post.",
    backstory=(
        "You write publication-ready developer content with concrete examples, "
        "trade-offs, and actionable recommendations."
    ),
    llm=llm,
    allow_delegation=False,
    verbose=False,
)

topic = "The practical guide to fine-tuning vs RAG"

research_task = Task(
    description=f"""Research the topic: "{topic}".

Cover:
- What fine-tuning and RAG are
- How each approach works
- Strengths, limitations, cost, maintenance, and data requirements
- When to choose one, the other, or both
- Practical examples for developers

Use accurate, concrete technical points. Return structured research notes.""",
    expected_output="A factual research brief with key points and a comparison.",
    agent=researcher,
)

outline_task = Task(
    description=f"""Create a detailed outline for a technical blog post titled
"{topic}" using the research provided by the researcher.

Include an introduction, core concepts, comparison, decision guide, examples,
and conclusion. Make the structure suitable for developers who need to choose
between fine-tuning and RAG.""",
expected_output="A numbered Markdown outline with section goals and key points.",
    agent=outline_writer,
    context=[research_task],
)

writing_task = Task(
    description=f"""Write the final technical blog post titled "{topic}".

Use the research and outline from the previous tasks. Explain concepts clearly,
include practical decision criteria and code-oriented examples where useful,
and discuss hybrid approaches. Use Markdown headings, active voice, and avoid
making unsupported claims.""",
    expected_output="A complete, publication-ready Markdown blog post.",
    agent=full_writer,
    context=[research_task, outline_task],
)

crew = Crew(
    agents=[researcher, outline_writer, full_writer],
    tasks=[research_task, outline_task, writing_task],
    process=Process.sequential,
    verbose=False,
    memory=False,
)

result = crew.kickoff()
print("=== FINAL BLOG POST ===")
print(result)