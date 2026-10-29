"""Multi-turn LangGraph agent with checkpointed conversation memory."""

import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

load_dotenv()


class ConversationState(TypedDict):
    messages: Annotated[list[BaseMessage], lambda left, right: left + right]


api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("ANTHROPIC_API_KEY is not set in the .env file.")

llm = ChatOpenAI(
    model="qwen/qwen3.8-max:free",
    api_key=api_key,
    base_url="https://api.xkiro.com/v1",
)


def agent_node(state: ConversationState) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


graph = StateGraph(ConversationState)
graph.add_node("agent", agent_node)
graph.add_edge(START, "agent")
graph.add_edge("agent", END)

memory = MemorySaver()
agent = graph.compile(checkpointer=memory)
config = {"configurable": {"thread_id": "multi-turn-demo-1"}}


def ask(question: str) -> str:
    result = agent.invoke(
        {"messages": [HumanMessage(content=question)]},
        config=config,
    )
    return str(result["messages"][-1].content)


if __name__ == "__main__":
    first_answer = ask(
        "My name is Faishol and I am studying Generative AI. "
        "Please remember this."
    )
    print("Turn 1:", first_answer)

    second_answer = ask("What is my name and what am I studying?")
    print("Turn 2:", second_answer)

    history = memory.get(config)
    if history is None:
        raise RuntimeError("Conversation checkpoint was not saved.")
    print(f"Remembered messages: {len(history['channel_values']['messages'])}")