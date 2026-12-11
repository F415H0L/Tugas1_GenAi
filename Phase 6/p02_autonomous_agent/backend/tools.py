"""Tool definitions (Anthropic tool_use schema) and implementations for the agent."""

import ast
import math
import operator
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from backend.memory import append_note, list_notes

_SAFE_OPS: dict[type[ast.AST], Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None or node.keywords:
            raise ValueError(f"Unsupported function: {node.func.id}")
        return fn(*[_eval_ast(arg) for arg in node.args])
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely using an AST whitelist."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_ast(tree)
        return str(result)
    except Exception as exc:
        return f"Calculation error: {exc}"


def python_repl(code: str) -> str:
    """Execute a short Python snippet in a subprocess and return stdout/stderr."""
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "snippet.py"
            script_path.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=10,
            )
        output = proc.stdout.strip()
        err = proc.stderr.strip()
        if proc.returncode != 0:
            return f"Exit code {proc.returncode}\nStderr: {err or '(empty)'}"
        return output or "(no stdout)"
    except subprocess.TimeoutExpired:
        return "Execution timed out after 10 seconds."
    except Exception as exc:
        return f"Execution error: {exc}"


_MOCK_KNOWLEDGE = [
    {
        "title": "LangGraph Stateful Multi-Actor Workflows",
        "snippet": (
            "LangGraph models agent loops as StateGraph nodes and conditional edges, "
            "using checkpointers such as MemorySaver to persist conversation threads."
        ),
        "url": "https://example.local/langgraph-overview",
    },
    {
        "title": "Anthropic Claude Tool Use Guide",
        "snippet": (
            "Claude uses JSON Schema input_schema definitions to emit tool_use blocks "
            "and consumes tool_result blocks on the subsequent turn."
        ),
        "url": "https://example.local/claude-tool-use",
    },
    {
        "title": "FastAPI Server-Sent Events (SSE) Streaming",
        "snippet": (
            "FastAPI StreamingResponse with media_type='text/event-stream' delivers "
            "incremental agent thinking and tool-call updates to web frontends."
        ),
        "url": "https://example.local/fastapi-sse",
    },
    {
        "title": "Retrieval-Augmented Generation Best Practices",
        "snippet": (
            "Chunk documents with paragraph overlap, store cosine-indexed embeddings "
            "in ChromaDB, and ground generation with explicit inline citations."
        ),
        "url": "https://example.local/rag-best-practices",
    },
]


def web_search(query: str, max_results: int = 3) -> str:
    """Mock web search returning relevant snippets from a built-in knowledge base."""
    terms = {t.lower() for t in query.split() if len(t) > 2}
    scored: list[tuple[int, dict[str, str]]] = []
    for item in _MOCK_KNOWLEDGE:
        haystack = f"{item['title']} {item['snippet']}".lower()
        hits = sum(1 for term in terms if term in haystack)
        scored.append((hits, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top = [item for _, item in scored[: max(1, min(max_results, 5))]]
    lines = [f"[Mock Web Search Results for: {query}]"]
    for i, item in enumerate(top, start=1):
        lines.append(f"{i}. {item['title']}\n   {item['snippet']}\n   Source: {item['url']}")
    return "\n".join(lines)


def get_datetime(tz: str = "UTC") -> str:
    """Return current date and time in the requested IANA timezone."""
    try:
        zone = ZoneInfo(tz)
        now = datetime.now(zone)
    except ZoneInfoNotFoundError:
        now = datetime.now(timezone.utc)
        tz = "UTC (fallback)"
    return f"{now.strftime('%Y-%m-%d %H:%M:%S')} ({tz})"


def save_note(title: str, content: str, session_id: str = "default") -> str:
    """Persist a note in session memory."""
    entry = append_note(session_id=session_id, title=title, content=content)
    return f"Saved note '{entry['title']}' for session '{session_id}'."


def get_notes(session_id: str = "default") -> list[dict[str, str]]:
    """Retrieve all notes saved for session_id."""
    return list_notes(session_id)


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "calculator",
        "description": "Evaluate arithmetic and scientific math expressions (e.g. 'sqrt(144) * 3.5').",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression to evaluate",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "python_repl",
        "description": "Run Python code in an isolated subprocess and capture stdout.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Valid Python 3 source code to execute",
                }
            },
            "required": ["code"],
        },
    },
    {
        "name": "web_search",
        "description": "Search reference knowledge for a topic (simulated web search).",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string"},
                "max_results": {
                    "type": "integer",
                    "description": "Maximum results to return (1-5)",
                    "default": 3,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_datetime",
        "description": "Get the current date and time for a timezone such as UTC or Asia/Jakarta.",
        "input_schema": {
            "type": "object",
            "properties": {
                "tz": {
                    "type": "string",
                    "description": "IANA timezone name (default UTC)",
                    "default": "UTC",
                }
            },
            "required": [],
        },
    },
    {
        "name": "save_note",
        "description": "Save an important note or finding into the user's current session memory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short title for the note"},
                "content": {"type": "string", "description": "Note body text"},
            },
            "required": ["title", "content"],
        },
    },
]

TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {
    "calculator": calculator,
    "python_repl": python_repl,
    "web_search": web_search,
    "get_datetime": get_datetime,
    "save_note": save_note,
}


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    """Convert Anthropic input_schema definitions into OpenAI function tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema["description"],
                "parameters": schema["input_schema"],
            },
        }
        for schema in TOOL_SCHEMAS
    ]
