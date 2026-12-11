"""Pydantic request and response models for the Autonomous AI Agent API."""

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Payload to query the autonomous agent."""

    message: str = Field(..., min_length=1, description="User instruction or question")
    session_id: str = Field(default="default", min_length=1)


class ToolCallRecord(BaseModel):
    """Summary of a single tool invocation made during an agent run."""

    name: str
    input: dict[str, Any] = Field(default_factory=dict)
    output: str = ""


class QueryResponse(BaseModel):
    """Synchronous response returned by POST /agent/query."""

    session_id: str
    answer: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    iterations: int


class NotesResponse(BaseModel):
    """Saved notes stored for a given session."""

    session_id: str
    notes: list[dict[str, str]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """API health status."""

    status: str
    model: str
