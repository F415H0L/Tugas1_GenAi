from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request

from api_common import (
    DocumentRequest,
    RetrievalRequest,
    configured_model,
)
from models import ChromaIndexRequest, RAGRequest, RAGResponse
from background_tasks import (
    get_client,
    rate_limit_dep,
    record_tokens,
    save_usage,
    token_counts,
)

router = APIRouter()


def _persist_session_turn(
    request: Request,
    background_tasks: BackgroundTasks,
    session_id: str | None,
    user_message: str,
    assistant_message: str,
) -> None:
    if session_id:
        background_tasks.add_task(
            request.app.state.conversations.append_turn,
            session_id,
            user_message,
            assistant_message,
        )


@router.post(
    "/rag/index",
    dependencies=[Depends(rate_limit_dep)],
)
async def index_document(body: DocumentRequest, request: Request) -> dict[str, Any]:
    try:
        chunk_count = request.app.state.documents.add(body.doc_id, body.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"doc_id": body.doc_id, "chunks_indexed": chunk_count}


@router.post(
    "/rag/index/documents",
    dependencies=[Depends(rate_limit_dep)],
)
async def index_documents(
    body: ChromaIndexRequest,
    request: Request,
) -> dict[str, Any]:
    try:
        import chromadb
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Install the Module 19 requirements to enable ChromaDB indexing.",
        ) from exc

    client = get_client(request)
    texts = [document.text for document in body.documents]
    metadatas = [document.metadata for document in body.documents]
    for metadata in metadatas:
        if any(
            not isinstance(value, (str, int, float, bool))
            for value in metadata.values()
        ):
            raise HTTPException(
                status_code=422,
                detail="Chroma metadata values must be strings, numbers, or booleans.",
            )

    embedding_model = os.getenv("SUMOPOD_EMBED_MODEL", "text-embedding-3-small")
    embedding_response = await client.embeddings.create(
        model=embedding_model,
        input=texts,
    )
    embedding_data = getattr(embedding_response, "data", None)
    if not isinstance(embedding_data, list) or len(embedding_data) != len(texts):
        raise HTTPException(
            status_code=502,
            detail="Model returned an invalid embedding response.",
        )
    embeddings = [
        item.embedding
        for item in sorted(embedding_data, key=lambda item: item.index)
    ]
    if any(not isinstance(vector, list) for vector in embeddings):
        raise HTTPException(
            status_code=502,
            detail="Model returned an invalid embedding vector.",
        )
    record_tokens(request, *token_counts(embedding_response))

    if not hasattr(request.app.state, "chroma_client"):
        request.app.state.chroma_client = chromadb.Client()
        request.app.state.chroma_collections = {}
    collection = request.app.state.chroma_collections.get(body.collection_name)
    if collection is None:
        collection = request.app.state.chroma_client.get_or_create_collection(
            body.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        request.app.state.chroma_collections[body.collection_name] = collection

    ids = [
        f"{body.collection_name}_{uuid.uuid4().hex}_{hashlib.sha256(text.encode()).hexdigest()[:12]}"
        for text in texts
    ]
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return {
        "indexed": len(texts),
        "collection": body.collection_name,
        "total": collection.count(),
    }


@router.post(
    "/rag/query",
    response_model=None,
    dependencies=[Depends(rate_limit_dep)],
)
async def query_documents(
    body: RAGRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> dict[str, Any] | RAGResponse:
    if "collection_name" in body.model_fields_set:
        return await query_collection(body, request, background_tasks)

    chunks = request.app.state.documents.search(body.query, body.limit or body.k)
    results = [chunk.model_dump() for chunk in chunks]
    _persist_session_turn(
        request,
        background_tasks,
        body.session_id,
        body.query,
        json.dumps(results, ensure_ascii=False),
    )
    return {
        "query": body.query,
        "results": results,
    }


async def query_collection(
    body: RAGRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> RAGResponse:
    if body.use_reranking:
        raise HTTPException(
            status_code=501,
            detail="Reranking is not implemented in this RAG example.",
        )
    collections = getattr(request.app.state, "chroma_collections", {})
    collection = collections.get(body.collection_name)
    if collection is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{body.collection_name}' not found.",
        )

    count = collection.count()
    if count == 0:
        _persist_session_turn(
            request,
            background_tasks,
            body.session_id,
            body.query,
            "No relevant documents found.",
        )
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[],
            chunks_used=0,
            latency_ms=0.0,
        )

    started = time.perf_counter()
    client = get_client(request)
    embedding_model = os.getenv("SUMOPOD_EMBED_MODEL", "text-embedding-3-small")
    embedding_response = await client.embeddings.create(
        model=embedding_model,
        input=[body.query],
    )
    record_tokens(request, *token_counts(embedding_response))
    query_vector = embedding_response.data[0].embedding

    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_vector],
        "n_results": min(body.k, count),
        "include": ["documents", "distances", "metadatas"],
    }
    if body.metadata_filter:
        query_kwargs["where"] = body.metadata_filter
    results = collection.query(**query_kwargs)
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    if not documents:
        _persist_session_turn(
            request,
            background_tasks,
            body.session_id,
            body.query,
            "No relevant documents found.",
        )
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[],
            chunks_used=0,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    context = "\n\n---\n\n".join(
        f"[Source:{metadata.get('source', 'unknown')}]\n{document}"
        for document, metadata in zip(documents, metadatas)
    )
    prompt = (
        "Answer the question using only the supplied context. "
        "If the context is insufficient, say so clearly."
    )
    model = os.getenv("SUMOPOD_LLM_MODEL", body.model)
    anthropic_client = getattr(request.app.state, "anthropic", None)
    if model.startswith("claude-") and anthropic_client is not None:
        response = await anthropic_client.messages.create(
            model=model,
            max_tokens=1024,
            system=prompt,
            messages=[
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion:\n{body.query}",
                }
            ],
        )
        answer = "".join(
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
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion:\n{body.query}",
                },
            ],
            temperature=0.2,
            max_tokens=1024,
        )
        answer = response.choices[0].message.content
        if not isinstance(answer, str):
            raise HTTPException(
                status_code=502,
                detail="Model returned an empty response.",
            )
        input_tokens, output_tokens = token_counts(response)
        record_tokens(request, input_tokens, output_tokens)

    sources = [
        {
            **(metadata or {}),
            "text": document[:100],
            "score": round(1 - distance / 2, 4),
        }
        for document, distance, metadata in zip(documents, distances, metadatas)
    ]
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    background_tasks.add_task(
        save_usage,
        request.state.request_id,
        "/v1/rag/query",
        elapsed_ms,
        body.session_id,
        body.query,
        answer,
        input_tokens + output_tokens,
    )
    _persist_session_turn(
        request,
        background_tasks,
        body.session_id,
        body.query,
        answer,
    )
    return RAGResponse(
        answer=answer,
        sources=sources,
        chunks_used=len(documents),
        latency_ms=elapsed_ms,
    )


@router.post(
    "/rag/answer",
    response_model=RAGResponse,
    dependencies=[Depends(rate_limit_dep)],
)
@router.post(
    "/rag/query/answer",
    response_model=RAGResponse,
    dependencies=[Depends(rate_limit_dep)],
)
async def answer_from_documents(
    body: RetrievalRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> RAGResponse:
    chunks = request.app.state.documents.search(body.query, body.limit)
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No relevant document chunks found. Index documents first.",
        )
    client = get_client(request)
    started = time.perf_counter()
    context = "\n\n".join(
        f"[{chunk.doc_id}, chunk {chunk.chunk_index}]\n{chunk.text}"
        for chunk in chunks
    )
    response = await client.chat.completions.create(
        model=configured_model(),
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user using only the supplied document context. "
                    "If the context does not contain the answer, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{body.query}",
            },
        ],
        temperature=0.2,
        max_tokens=1024,
    )
    answer = response.choices[0].message.content
    if not isinstance(answer, str):
        raise HTTPException(status_code=502, detail="Model returned an empty response.")
    record_tokens(request, *token_counts(response))
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    background_tasks.add_task(
        save_usage,
        request.state.request_id,
        "/v1/rag/query/answer",
        elapsed_ms,
        body.session_id,
        body.query,
        answer,
        sum(token_counts(response)),
    )
    _persist_session_turn(
        request,
        background_tasks,
        body.session_id,
        body.query,
        answer,
    )
    return RAGResponse(
        answer=answer,
        sources=[
            {
                "text": chunk.text[:100],
                "score": chunk.score,
                "doc_id": chunk.doc_id,
            }
            for chunk in chunks
        ],
        chunks_used=len(chunks),
        latency_ms=elapsed_ms,
    )
