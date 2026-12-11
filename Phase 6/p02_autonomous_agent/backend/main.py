"""FastAPI backend exposing synchronous and SSE-streaming Autonomous AI Agent endpoints."""

import json
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.agent import extract_final_answer, extract_tool_calls, make_agent
from backend.models import HealthResponse, NotesResponse, QueryRequest, QueryResponse
from backend.tools import get_notes


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the LangGraph agent once on startup."""
    agent, model = make_agent()
    app.state.agent = agent
    app.state.model = model
    yield


app = FastAPI(
    title="Autonomous AI Agent API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and configured model name."""
    model = getattr(app.state, "model", "claude-sonnet-4-5")
    return HealthResponse(status="ok", model=model)


@app.post("/agent/query", response_model=QueryResponse)
def query_agent(req: QueryRequest) -> QueryResponse:
    """Run the agent synchronously and return the final answer plus tool trace."""
    config = {"configurable": {"thread_id": req.session_id}}
    inputs = {
        "messages": [{"role": "user", "content": req.message}],
        "iteration": 0,
        "session_id": req.session_id,
    }
    state = app.state.agent.invoke(inputs, config=config)
    messages = state["messages"]
    return QueryResponse(
        session_id=req.session_id,
        answer=extract_final_answer(messages),
        tool_calls=extract_tool_calls(messages),
        iterations=state.get("iteration", 0),
    )


@app.post("/agent/query/stream")
async def stream_query(req: QueryRequest) -> StreamingResponse:
    """Stream step-by-step agent execution events over Server-Sent Events."""
    config = {"configurable": {"thread_id": req.session_id}}
    inputs = {
        "messages": [{"role": "user", "content": req.message}],
        "iteration": 0,
        "session_id": req.session_id,
    }

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            for update in app.state.agent.stream(inputs, config=config, stream_mode="updates"):
                if "llm" in update:
                    new_msgs = update["llm"].get("messages", [])
                    for msg in new_msgs:
                        for block in msg.get("content", []):
                            if block.get("type") == "text" and block.get("text"):
                                yield _sse_event("thinking", {"text": block["text"]})
                            elif block.get("type") == "tool_use":
                                yield _sse_event(
                                    "tool_call",
                                    {"name": block["name"], "input": block.get("input", {})},
                                )
                if "tools" in update:
                    new_msgs = update["tools"].get("messages", [])
                    for msg in new_msgs:
                        for block in msg.get("content", []):
                            if block.get("type") == "tool_result":
                                yield _sse_event(
                                    "tool_result",
                                    {"output": str(block.get("content", ""))},
                                )

            final_state = app.state.agent.get_state(config).values
            answer = extract_final_answer(final_state.get("messages", []))
            yield _sse_event(
                "done",
                {"session_id": req.session_id, "answer": answer},
            )
        except Exception as exc:
            yield _sse_event("error", {"detail": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/agent/sessions/{session_id}/notes", response_model=NotesResponse)
def session_notes(session_id: str) -> NotesResponse:
    """Return saved notes for the given session ID."""
    return NotesResponse(session_id=session_id, notes=get_notes(session_id))
