"""LangGraph ReAct StateGraph agent supporting Sumopod (OpenAI-compatible) and Claude."""

import json
import operator
import os
from typing import Annotated, Any, TypedDict

import anthropic
from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from openai import OpenAI

from backend.memory import create_checkpointer
from backend.tools import TOOL_FUNCTIONS, TOOL_SCHEMAS, get_openai_tool_schemas

load_dotenv()

MAX_ITERATIONS = 15

SYSTEM_PROMPT = """You are an Autonomous AI Research & Computation Agent.
You have access to tools for math calculations, running Python code, searching reference info, checking current date/time, and saving notes for the user's session.

Guidelines:
1. Think step by step and call tools whenever calculation, code execution, time lookup, or persistence is helpful.
2. Verify computational results with calculator or python_repl rather than doing mental arithmetic.
3. Provide a clear, concise final answer once you have gathered enough evidence."""


class AgentState(TypedDict):
    """Graph state persisted per conversation thread."""

    messages: Annotated[list[dict[str, Any]], operator.add]
    iteration: int
    session_id: str


def _default_model() -> str:
    if os.getenv("SUMOPOD_API_KEY"):
        return os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
    return "claude-sonnet-4-5"


def _serialize_anthropic_blocks(blocks: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for block in blocks:
        if block.type == "text":
            serialized.append({"type": "text", "text": block.text})
        elif block.type == "tool_use":
            serialized.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": dict(block.input),
                }
            )
    return serialized


def _to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert normalized AgentState messages into OpenAI Chat Completions format."""
    converted: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            if isinstance(content, str):
                converted.append({"role": "user", "content": content})
            elif isinstance(content, list):
                for block in content:
                    if block.get("type") == "tool_result":
                        converted.append(
                            {
                                "role": "tool",
                                "tool_call_id": block["tool_use_id"],
                                "content": str(block.get("content", "")),
                            }
                        )
        elif role == "assistant":
            if isinstance(content, str):
                converted.append({"role": "assistant", "content": content})
            elif isinstance(content, list):
                text_parts = [
                    b["text"]
                    for b in content
                    if b.get("type") == "text" and b.get("text")
                ]
                tool_calls = [
                    {
                        "id": b["id"],
                        "type": "function",
                        "function": {
                            "name": b["name"],
                            "arguments": json.dumps(b.get("input", {})),
                        },
                    }
                    for b in content
                    if b.get("type") == "tool_use"
                ]
                assistant_entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": "\n".join(text_parts) if text_parts else None,
                }
                if tool_calls:
                    assistant_entry["tool_calls"] = tool_calls
                converted.append(assistant_entry)
    return converted


def _serialize_openai_message(message: Any) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    if getattr(message, "content", None):
        blocks.append({"type": "text", "text": message.content})
    for tc in getattr(message, "tool_calls", None) or []:
        raw_args = tc.function.arguments or "{}"
        try:
            parsed_args = json.loads(raw_args)
        except json.JSONDecodeError:
            parsed_args = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.id,
                "name": tc.function.name,
                "input": parsed_args,
            }
        )
    return blocks


def make_agent(model: str | None = None) -> tuple[Any, str]:
    """Build and compile the LangGraph StateGraph ReAct agent."""
    selected_model = model or _default_model()
    use_anthropic = selected_model.startswith("claude-") and bool(
        os.getenv("ANTHROPIC_API_KEY")
    ) and not os.getenv("SUMOPOD_API_KEY")

    if use_anthropic:
        anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        openai_client = None
        openai_tools = []
    else:
        anthropic_client = None
        api_key = os.getenv("SUMOPOD_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = (
            os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
            if os.getenv("SUMOPOD_API_KEY")
            else None
        )
        openai_client = OpenAI(api_key=api_key, base_url=base_url)
        openai_tools = get_openai_tool_schemas()

    def llm_node(state: AgentState) -> dict[str, Any]:
        if use_anthropic and anthropic_client is not None:
            response = anthropic_client.messages.create(
                model=selected_model,
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=state["messages"],
            )
            blocks = _serialize_anthropic_blocks(response.content)
        else:
            response = openai_client.chat.completions.create(
                model=selected_model,
                messages=_to_openai_messages(state["messages"]),
                tools=openai_tools,
                max_tokens=2048,
            )
            blocks = _serialize_openai_message(response.choices[0].message)

        return {
            "messages": [{"role": "assistant", "content": blocks}],
            "iteration": state.get("iteration", 0) + 1,
        }

    def tool_node(state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_results: list[dict[str, Any]] = []
        session_id = state.get("session_id", "default")

        for block in last_msg.get("content", []):
            if block.get("type") != "tool_use":
                continue
            name = block["name"]
            args = dict(block.get("input") or {})
            fn = TOOL_FUNCTIONS.get(name)
            if fn is None:
                result_text = f"Unknown tool: {name}"
            else:
                try:
                    if name == "save_note":
                        args["session_id"] = session_id
                    result_text = str(fn(**args))
                except Exception as exc:
                    result_text = f"Tool '{name}' failed: {exc}"

            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": result_text,
                }
            )

        return {"messages": [{"role": "user", "content": tool_results}]}

    def route(state: AgentState) -> str:
        if state.get("iteration", 0) >= MAX_ITERATIONS:
            return END
        last_msg = state["messages"][-1]
        content = last_msg.get("content", [])
        if isinstance(content, list) and any(
            b.get("type") == "tool_use" for b in content
        ):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("llm")
    graph.add_conditional_edges("llm", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")

    compiled = graph.compile(checkpointer=create_checkpointer())
    return compiled, selected_model


def extract_final_answer(messages: list[dict[str, Any]]) -> str:
    """Return the last assistant text response from a message history."""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [b["text"] for b in content if b.get("type") == "text" and b.get("text")]
            if parts:
                return "\n".join(parts)
    return ""


def extract_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair tool_use blocks with their matching tool_result outputs."""
    results_by_id: dict[str, str] = {}
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") == "tool_result":
                results_by_id[block["tool_use_id"]] = str(block.get("content", ""))

    records: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") == "tool_use":
                records.append(
                    {
                        "name": block["name"],
                        "input": block.get("input", {}),
                        "output": results_by_id.get(block["id"], ""),
                    }
                )
    return records
