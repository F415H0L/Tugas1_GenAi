"""CrewAI researcher using a custom mock web-search tool."""

import os
from typing import Type

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import BaseTool
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


SEARCH_CALLS: list[str] = []


class WebSearchInput(BaseModel):
    query: str = Field(description="The topic or question to search for.")


class WebSearchTool(BaseTool):
    name: str = "Web Search"
    description: str = (
        "Search a predefined knowledge base for research facts about RAG "
        "and fine-tuning."
    )
    args_schema: Type[BaseModel] = WebSearchInput

    def _run(self, query: str) -> str:
        SEARCH_CALLS.append(query)
        results = {
            "rag": (
                "RAG retrieves relevant document chunks and supplies them to "
                "an LLM at inference time. It can ground answers in current "
                "private data without retraining model weights."
            ),
            "fine-tuning": (
                "Fine-tuning updates model parameters using task-specific "
                "examples. It is useful for adapting behavior, style, or "
                "structured outputs, but requires training data and compute."
            ),
            "vector database": (
                "A vector database stores embeddings and supports similarity "
                "search to retrieve semantically related content."
            ),
        }
        query_lower = query.lower()
        matches = [
            fact for keyword, fact in results.items() if keyword in query_lower
        ]
        if not matches:
            return (
                f"No predefined results found for '{query}'. "
                "Search only covers RAG, fine-tuning, and vector databases."
            )
        return "\n".join(matches)


api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("ANTHROPIC_API_KEY is not set in the .env file.")

llm = LLM(
    model="openai/qwen/qwen3.8-max:free",
    api_key=api_key,
    base_url="https://api.xkiro.com/v1",
)
web_search = WebSearchTool()

researcher = Agent(
    role="Researcher",
    goal="Answer research questions using the web search tool and cite its findings.",
    backstory=(
        "You are a careful research analyst. For questions requiring factual "
        "research, you always use Web Search before writing an answer."
    ),
    llm=llm,
    tools=[web_search],
    allow_delegation=False,
    verbose=False,
)

question = "Research how RAG differs from fine-tuning and explain when to use each."
research_task = Task(
    description=question,
    expected_output="A concise research answer grounded in the search results.",
    agent=researcher,
)

crew = Crew(
    agents=[researcher],
    tasks=[research_task],
    process=Process.sequential,
    verbose=False,
    memory=False,
)

result = crew.kickoff()
if not SEARCH_CALLS:
    raise RuntimeError("The Researcher did not call WebSearchTool.")

print("=== RESEARCH ANSWER ===")
print(str(result).encode("ascii", errors="replace").decode("ascii"))
print("\n=== TOOL VERIFICATION ===")
print(f"WebSearchTool calls: {len(SEARCH_CALLS)}")
print(f"First query: {SEARCH_CALLS[0]}")