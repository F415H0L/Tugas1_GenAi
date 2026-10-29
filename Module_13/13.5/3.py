"""Plan-and-execute agent with explicit step tracking."""

import os
import re
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

load_dotenv()


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression."""
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as error:
        return f"Error: {error}"


def execute_step_tool(step: str) -> str:
    """Run one planned step through the available tool."""
    step_text = re.sub(r"^\s*\d+[.)]\s*", "", step)
    numbers = re.findall(r"\d+(?:\.\d+)?", step_text)
    lower_step = step_text.lower()
    is_calculation = any(
        marker in lower_step
        for marker in ("calculate", "perform", "compute")
    )
    if len(numbers) >= 2 and is_calculation:
        first, second = numbers[:2]
        if "subtract" in lower_step or "minus" in lower_step:
            expression = f"{first} - {second}"
        elif "add" in lower_step or "plus" in lower_step:
            expression = f"{first} + {second}"
        else:
            expression = f"{first} * {second}"
        return calculator(expression)
    return step


class PlanAndExecuteState(TypedDict):
    question: str
    steps: list[str]
    current_step: int
    results: list[str]
    final_answer: str


api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("ANTHROPIC_API_KEY is not set.")

llm = ChatOpenAI(
    model="qwen/qwen3.8-max:free",
    api_key=api_key,
    base_url="https://api.xkiro.com/v1",
)


def planner_node(state: PlanAndExecuteState) -> dict:
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Create a concise numbered plan for the user's question. "
                    "Return only one step per line, in the form '1. ...'."
                )
            ),
            HumanMessage(content=state["question"]),
        ]
    )
    steps = [
        line.strip()
        for line in str(response.content).splitlines()
        if line.strip()
    ]
    return {
        "steps": steps,
        "current_step": 0,
        "results": [],
    }


def executor_node(state: PlanAndExecuteState) -> dict:
    step = state["steps"][state["current_step"]]
    result = execute_step_tool(step)
    results = [*state["results"], f"Step {state['current_step'] + 1}: {result}"]
    next_step = state["current_step"] + 1
    final_answer = "\n".join(results) if next_step >= len(state["steps"]) else ""
    return {
        "current_step": next_step,
        "results": results,
        "final_answer": final_answer,
    }


def route_after_planner(state: PlanAndExecuteState) -> str:
    return "executor" if state["steps"] else END


def route_after_executor(state: PlanAndExecuteState) -> str:
    if state["current_step"] < len(state["steps"]):
        return "executor"
    return END


graph = StateGraph(PlanAndExecuteState)
graph.add_node("planner", planner_node)
graph.add_node("executor", executor_node)
graph.add_edge(START, "planner")
graph.add_conditional_edges(
    "planner",
    route_after_planner,
    {"executor": "executor", END: END},
)
graph.add_conditional_edges(
    "executor",
    route_after_executor,
    {"executor": "executor", END: END},
)
plan_and_execute = graph.compile()


if __name__ == "__main__":
    question = "Calculate 125 multiplied by 8 and explain the result."
    result = plan_and_execute.invoke(
        {
            "question": question,
            "steps": [],
            "current_step": 0,
            "results": [],
            "final_answer": "",
        }
    )
    print("Plan:")
    for index, step in enumerate(result["steps"], start=1):
        print(f"{index}. {step}")
    print("\nResults:")
    print(result["final_answer"])