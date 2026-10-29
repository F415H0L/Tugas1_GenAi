"""ReAct agent with a maximum number of tool calls."""

import operator
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

load_dotenv()

MAX_TOOL_CALLS = 8


def calculator(expression: str) -> str:
    """Evaluate a simple expression through the model-provided calculator."""
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as error:
        return f"Error: {error}"


TOOLS = {"calculator": calculator}
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                },
                "required": ["expression"],
            },
        },
    }
]


class ReActState(TypedDict):
    messages: Annotated[list, operator.add]
    tool_call_count: int
    final_answer: str


api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("ANTHROPIC_API_KEY is not set.")


llm = ChatOpenAI(
    model="qwen/qwen3.8-max:free",
    api_key=api_key,
    base_url="https://api.xkiro.com/v1",
).bind_tools(TOOL_SCHEMAS)
system_message = SystemMessage(
    content="Use the calculator when a calculation is needed, then answer clearly."
)

def agent_node(state: ReActState) -> dict:
    response = llm.invoke([system_message, *state["messages"]])
    return {"messages": [response]}


def tool_node(state: ReActState) -> dict:
    last_message = state["messages"][-1]
    results = []
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        if tool_name not in TOOLS:
            raise ValueError(f"Unknown tool requested: {tool_name}")
        results.append(
            ToolMessage(
                content=TOOLS[tool_name](**tool_call["args"]),
                tool_call_id=tool_call["id"],
            )
        )
    return {
        "messages": results,
        "tool_call_count": state["tool_call_count"] + len(results),
    }


def limit_node(state: ReActState) -> dict:
    return {
        "final_answer": "Reached step limit.",
        "messages": [AIMessage(content="Reached step limit.")],
    }


def route_after_agent(state: ReActState) -> str:
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return "done"
    requested_calls = len(last_message.tool_calls)
    if state["tool_call_count"] + requested_calls > MAX_TOOL_CALLS:
        return "limit"
    return "tools"


graph = StateGraph(ReActState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_node("limit", limit_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges(
    "agent",
    route_after_agent,
    {"tools": "tools", "limit": "limit", "done": END},
)
graph.add_edge("tools", "agent")
graph.add_edge("limit", END)
agent = graph.compile()


if __name__ == "__main__":
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(content="What is 125 multiplied by 8?")
            ],
            "tool_call_count": 0,
            "final_answer": "",
        }
    )
    print(result["final_answer"] or result["messages"][-1].content)