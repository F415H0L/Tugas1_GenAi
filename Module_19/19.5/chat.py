from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, AsyncIterator

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from api_common import ChatRequest, ChatResponse, EmbeddingRequest, EmbeddingResponse
from background_tasks import (
    get_client,
    rate_limit_dep,
    record_tokens,
    save_usage,
    token_counts,
)

router = APIRouter()
logger = logging.getLogger("ai_backend.chat")


def _messages(body: ChatRequest) -> list[dict[str, str]]:
    messages = [message.model_dump() for message in body.messages]
    if body.system_prompt:
        messages.insert(0, {"role": "system", "content": body.system_prompt})
    return messages


def _anthropic_messages(body: ChatRequest) -> list[dict[str, str]]:
    return [message.model_dump() for message in body.messages]


def _selected_model(body: ChatRequest) -> str:
    return os.getenv("SUMOPOD_LLM_MODEL", body.model)


def _get_chat_provider(request: Request, model: str) -> tuple[Any, str]:
    anthropic_client = getattr(request.app.state, "anthropic", None)
    if model.startswith("claude-") and anthropic_client is not None:
        return anthropic_client, "anthropic"
    return get_client(request), "openai"


@router.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(rate_limit_dep)],
)
async def chat(
    body: ChatRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> ChatResponse | StreamingResponse:
    model = _selected_model(body)
    client, provider = _get_chat_provider(request, model)
    if body.stream:
        return _stream_response(
            body, request, client, provider, model, background_tasks
        )

    started = time.perf_counter()
    if provider == "anthropic":
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": body.max_tokens,
            "messages": _anthropic_messages(body),
            "temperature": body.temperature,
        }
        if body.system_prompt:
            kwargs["system"] = body.system_prompt
        response = await client.messages.create(**kwargs)
        content = "".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        )
        input_tokens = int(response.usage.input_tokens)
        output_tokens = int(response.usage.output_tokens)
        record_tokens(request, input_tokens, output_tokens)
    else:
        response = await client.chat.completions.create(
            model=model,
            messages=_messages(body),
            temperature=body.temperature,
            max_tokens=body.max_tokens,
        )
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise HTTPException(status_code=502, detail="Model returned an empty response.")
        input_tokens, output_tokens = token_counts(response)
        record_tokens(request, input_tokens, output_tokens)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    background_tasks.add_task(
        save_usage,
        request.state.request_id,
        "/v1/chat",
        elapsed_ms,
        body.session_id,
        body.messages[-1].content,
        content,
        input_tokens + output_tokens,
    )
    if body.session_id:
        background_tasks.add_task(
            request.app.state.conversations.append_turn,
            body.session_id,
            body.messages[-1].content,
            content,
        )
    return ChatResponse(
        answer=content,
        response=content,
        request_id=request.state.request_id,
        session_id=body.session_id,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=elapsed_ms,
    )


@router.post(
    "/embed",
    response_model=EmbeddingResponse,
    dependencies=[Depends(rate_limit_dep)],
)
async def embed(body: EmbeddingRequest, request: Request) -> EmbeddingResponse:
    client = get_client(request)
    model = os.getenv("SUMOPOD_EMBED_MODEL", body.model)
    response = await client.embeddings.create(model=model, input=body.texts)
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
    record_tokens(request, *token_counts(response))
    return EmbeddingResponse(embeddings=embeddings, model=model)


@router.post(
    "/chat/stream",
    dependencies=[Depends(rate_limit_dep)],
)
async def chat_stream(
    body: ChatRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> StreamingResponse:
    model = _selected_model(body)
    client, provider = _get_chat_provider(request, model)
    return _stream_response(
        body, request, client, provider, model, background_tasks
    )


def _stream_response(
    body: ChatRequest,
    request: Request,
    client: Any,
    provider: str,
    model: str,
    background_tasks: BackgroundTasks,
) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        started = time.perf_counter()
        if provider == "anthropic":
            try:
                generated_text: list[str] = []
                kwargs: dict[str, Any] = {
                    "model": model,
                    "max_tokens": body.max_tokens,
                    "messages": _anthropic_messages(body),
                    "temperature": body.temperature,
                }
                if body.system_prompt:
                    kwargs["system"] = body.system_prompt
                async with client.messages.stream(**kwargs) as stream:
                    async for text in stream.text_stream:
                        generated_text.append(text)
                        event = json.dumps(
                            {"type": "token", "content": text},
                            ensure_ascii=False,
                        )
                        yield f"data:{event}\n\n"
                    final = await stream.get_final_message()
                record_tokens(
                    request,
                    int(final.usage.input_tokens),
                    int(final.usage.output_tokens),
                )
                background_tasks.add_task(
                    save_usage,
                    request.state.request_id,
                    "/v1/chat/stream",
                    round((time.perf_counter() - started) * 1000, 2),
                    body.session_id,
                    body.messages[-1].content,
                    "".join(generated_text),
                    int(final.usage.input_tokens) + int(final.usage.output_tokens),
                )
                if body.session_id:
                    background_tasks.add_task(
                        request.app.state.conversations.append_turn,
                        body.session_id,
                        body.messages[-1].content,
                        "".join(generated_text),
                    )
                done_event = json.dumps(
                    {
                        "type": "done",
                        "input_tokens": final.usage.input_tokens,
                        "output_tokens": final.usage.output_tokens,
                    }
                )
                yield f"data:{done_event}\n\n"
            except Exception:
                logger.exception("Anthropic chat stream failed")
                error_event = json.dumps(
                    {"type": "error", "detail": "The model stream failed."}
                )
                yield f"data:{error_event}\n\n"
            return

        generated_text: list[str] = []
        provider_prompt_tokens = 0
        provider_completion_tokens: int | None = None
        stream = await client.chat.completions.create(
            model=model,
            messages=_messages(body),
            temperature=body.temperature,
            max_tokens=body.max_tokens,
            stream=True,
        )
        async for event in stream:
            if not event.choices:
                continue
            content = event.choices[0].delta.content
            if content:
                generated_text.append(content)
                yield f"data: {json.dumps({'content': content}, ensure_ascii=False)}\n\n"
            usage = getattr(event, "usage", None)
            if usage is not None:
                provider_prompt_tokens, completion_tokens = token_counts(event)
                record_tokens(
                    request,
                    provider_prompt_tokens,
                    completion_tokens,
                )
                provider_completion_tokens = completion_tokens
        estimated_tokens = len(re.findall(r"\w+", "".join(generated_text)))
        token_count = (
            provider_completion_tokens
            if provider_completion_tokens is not None
            else estimated_tokens
        )
        if provider_completion_tokens is None:
            record_tokens(request, 0, estimated_tokens)
        background_tasks.add_task(
            save_usage,
            request.state.request_id,
            "/v1/chat/stream",
            round((time.perf_counter() - started) * 1000, 2),
            body.session_id,
            body.messages[-1].content,
            "".join(generated_text),
            provider_prompt_tokens + token_count,
        )
        if body.session_id:
            background_tasks.add_task(
                request.app.state.conversations.append_turn,
                body.session_id,
                body.messages[-1].content,
                "".join(generated_text),
            )
        done_event = json.dumps(
            {
                "token_count": token_count,
                "token_count_is_estimate": provider_completion_tokens is None,
            }
        )
        yield f"event: done\ndata: {done_event}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=background_tasks,
    )
