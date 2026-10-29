import json
import math
import operator
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

load_dotenv()


# Tools
def calculator(expression: str) -> str:
    """Evaluate a safe mathematical expression."""
    try:
        allowed = {
            key: value
            for key, value in math.__dict__.items()
            if not key.startswith("_")
        }
        allowed.update({"abs": abs, "round": round})
        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)
    except Exception as error:
        return f"Error: {error}"


def token_cost_lookup(model: str) -> str:
    """Return cost per 1M tokens for a given model."""
    costs = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
        "claude-haiku-4-5": {"input": 0.80, "output": 4.00},
    }

    if model not in costs:
        return f"Unknown model: {model}. Known: {list(costs.keys())}"

    cost = costs[model]
    return json.dumps(
        {
            "model": model,
            "input_per_1M": cost["input"],
            "output_per_1M": cost["output"],
        }
    )


TOOLS = {
    "calculator": calculator,
    "token_cost_lookup": token_cost_lookup,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a mathematical expression. Use Python math syntax.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "token_cost_lookup",
            "description": "Look up the cost per 1M tokens for a given LLM model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "description": "Model identifier.",
                    }
                },
                "required": ["model"],
            },
        },
    },
]


# State
class ReActState(TypedDict):
    messages: Annotated[list, operator.add]


# LLM
api_key = os.environ["OPENAI_API_KEY"]
llm = ChatOpenAI(
    api_key=os.environ["ANTHROPIC_API_KEY"],
    model="qwen/qwen3.8-max:free",
    base_url="https://api.xkiro.com/v1",
).bind_tools(TOOL_SCHEMAS)

system_message = SystemMessage(
    content=(
        "You are a helpful AI assistant with access to two tools: "
        "calculator for math calculations and token_cost_lookup for LLM "
        "pricing information. Always use tools when calculations or pricing "
        "lookups are needed. Think step by step."
    )
)


# Nodes
def agent_node(state: ReActState) -> dict:
    """Call the LLM; it may request tool use or give a final answer."""
    response = llm.invoke([system_message, *state["messages"]])
    return {"messages": [response]}


def tool_node(state: ReActState) -> dict:
    """Execute all requested tool calls and return their results."""
    last_message = state["messages"][-1]
    results = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        output = TOOLS[tool_name](**tool_call["args"])
        results.append(
            ToolMessage(
                content=output,
                tool_call_id=tool_call["id"],
            )
        )

    return {"messages": results}


def should_use_tools(state: ReActState) -> str:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END


# Graph
graph = StateGraph(ReActState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges(
    "agent",
    should_use_tools,
    {"tools": "tools", END: END},
)
graph.add_edge("tools", "agent")
agent = graph.compile()


# Run
question = """I'm running a pipeline that processes 10,000 requests per day.
Each request uses 800 input tokens and 300 output tokens with gpt-4o.
What is my daily cost in USD?"""

result = agent.invoke(
    {"messages": [HumanMessage(content=question)]}
)

for message in result["messages"]:
    if isinstance(message, AIMessage) and not message.tool_calls:
        print("Final answer:\n", message.content)
