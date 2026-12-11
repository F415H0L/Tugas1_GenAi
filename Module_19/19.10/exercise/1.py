"""Exercise reference for the embedding endpoint.

The running application registers the same endpoint in Module_19/19.5/chat.py.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter()


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=100)
    model: str = "text-embedding-3-small"


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    model: str


@router.post("/v1/embed", response_model=EmbedResponse)
async def embed(body: EmbedRequest, request: Request) -> EmbedResponse:
    client: Any = getattr(request.app.state, "ai_client", None)
    if client is None:
        raise HTTPException(
            status_code=503,
            detail="Embedding provider is not configured.",
        )

    response = await client.embeddings.create(
        model=body.model,
        input=body.texts,
    )
    data = getattr(response, "data", None)
    if not isinstance(data, list) or len(data) != len(body.texts):
        raise HTTPException(
            status_code=502,
            detail="Model returned an invalid embedding response.",
        )

    embeddings: list[list[float]] = []
    for item in sorted(data, key=lambda value: getattr(value, "index", 0)):
        vector = getattr(item, "embedding", None)
        if not isinstance(vector, list) or not all(
            isinstance(value, (int, float)) for value in vector
        ):
            raise HTTPException(
                status_code=502,
                detail="Model returned an invalid embedding vector.",
            )
        embeddings.append([float(value) for value in vector])

    return EmbedResponse(embeddings=embeddings, model=body.model)