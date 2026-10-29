import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


class ReviewState(TypedDict):
    plan: str
    approved: bool
    result: str
    messages: Annotated[list[str], operator.add]


def plan_node(state: ReviewState) -> dict:
    plan = (
        "Step 1: Query vector DB. "
        "Step 2: Summarise results. "
        "Step 3: Format response."
    )
    return {
        "plan": plan,
        "messages": [f"Plan created: {plan}"],
    }


def execute_node(state: ReviewState) -> dict:
    if not state["approved"]:
        return {
            "result": "Execution skipped - plan not approved.",
            "messages": ["Skipped."],
        }
    return {
        "result": "Pipeline executed successfully.",
        "messages": ["Executed."],
    }


# MemorySaver enables checkpointing (in-memory for development).
checkpointer = MemorySaver()
graph = StateGraph(ReviewState)
graph.add_node("plan", plan_node)
graph.add_node("execute", execute_node)
graph.add_edge(START, "plan")
graph.add_edge("plan", "execute")
graph.add_edge("execute", END)

# Pause before execution so a human can review the plan.
app = graph.compile(
    checkpointer=checkpointer,
    interrupt_before=["execute"],
)

config = {"configurable": {"thread_id": "review-session-1"}}

# Run until the human-review interrupt.
state = app.invoke(
    {
        "plan": "",
        "approved": False,
        "result": "",
        "messages": [],
    },
    config=config,
)
print("Plan:", state["plan"])
print("Waiting for human approval...")

# Human approves the checkpoint and resumes from the interrupted node.
app.update_state(config, {"approved": True})
final = app.invoke(None, config=config)
print("Result:", final["result"])