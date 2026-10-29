"""A small LangGraph research agent with mocked search and note storage."""

import operator
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

load_dotenv()


SAVED_NOTES: list[str] = []


def web_search(topic: str) -> str:
    """Return fixed search results for the requested topic."""
    return (
        f"Search results for {topic}:\n"
        "1. Retrieval-augmented generation combines retrieval with "
        "language-model generation to ground answers in external data.\n"
        "2. A typical RAG system chunks documents, creates embeddings, "
        "retrieves relevant chunks, and supplies them to an LLM.\n"
        "3. Evaluation should measure retrieval quality, answer faithfulness, "
        "and usefulness for the intended task."
    )


def summarise(text: str) -> str:
    """Summarise findings with an Anthropic chat model."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to the .env file."
        )

    llm = ChatAnthropic(
        model="qwen/qwen3.8-max:free",
        max_tokens=1024,
        api_key=api_key,
        base_url="https://api.xkiro.com",
    )
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Summarise research findings as a structured note with "
                    "these headings: Topic, Key findings, and Evaluation."
                )
            ),
            HumanMessage(content=text),
        ]
    )
    return str(response.content)


def save_note(content: str) -> str:
    """Append a note to the in-memory note store."""
    SAVED_NOTES.append(content)
    return f"Saved note {len(SAVED_NOTES)}."


class ResearchState(TypedDict):
    topic: str
    findings: str
    summary: str
    saved_message: str
    messages: Annotated[list[str], operator.add]


def search_node(state: ResearchState) -> dict:
    findings = web_search(state["topic"])
    return {
        "findings": findings,
        "messages": [f"Search completed for: {state['topic']}"],
    }


def summarise_node(state: ResearchState) -> dict:
    summary = summarise(state["findings"])
    return {
        "summary": summary,
        "messages": ["Research findings summarised."],
    }


def save_node(state: ResearchState) -> dict:
    note = (
        f"Topic: {state['topic']}\n\n"
        f"{state['summary']}\n\n"
        f"Sources:\n{state['findings']}"
    )
    saved_message = save_note(note)
    return {
        "saved_message": saved_message,
        "messages": [saved_message],
    }


graph = StateGraph(ResearchState)
graph.add_node("search", search_node)
graph.add_node("summarise", summarise_node)
graph.add_node("save", save_node)
graph.add_edge(START, "search")
graph.add_edge("search", "summarise")
graph.add_edge("summarise", "save")
graph.add_edge("save", END)
research_agent = graph.compile()


if __name__ == "__main__":
    topic = "retrieval-augmented generation"
    result = research_agent.invoke(
        {
            "topic": topic,
            "findings": "",
            "summary": "",
            "saved_message": "",
            "messages": [],
        }
    )
    print(result["messages"])
    print("\nSaved note:\n", SAVED_NOTES[-1])