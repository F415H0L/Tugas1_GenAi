from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request

from api_common import configured_model
from models import RAGRequest, RAGResponse
from background_tasks import get_client, rate_limit_dep, record_tokens, token_counts, save_usage

router = APIRouter()
logger = logging.getLogger("ai_backend.rag_traced")


class Span:
    def __init__(self, name: str, trace_id: str, parent_id: str | None = None) -> None:
        self.name = name
        self.trace_id = trace_id
        self.span_id = str(uuid.uuid4())[:8]
        self.parent_id = parent_id
        self.start_time = time.perf_counter()
        self.end_time: float | None = None
        self.attributes: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self.status = "ok"

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)

    def set(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def event(self, name: str, **attributes: Any) -> None:
        self.events.append({"name": name, "ts": time.perf_counter(), **attributes})

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events,
        }


class Tracer:
    def __init__(self) -> None:
        self._spans: list[Span] = []

    def span(self, name: str, trace_id: str, parent_id: str | None = None, **attributes: Any):
        from contextlib import contextmanager

        @contextmanager
        def _span_ctx():
            s = Span(name=name, trace_id=trace_id, parent_id=parent_id)
            for k, v in attributes.items():
                s.set(k, v)
            try:
                yield s
            except Exception as exc:
                s.status = "error"
                s.set("error.message", str(exc))
                raise
            finally:
                s.end_time = time.perf_counter()
                self._spans.append(s)
                logger.info(
                    "Span completed",
                    extra={
                        "trace_id": s.trace_id,
                        "span_id": s.span_id,
                        "parent_id": s.parent_id,
                        "span_name": s.name,
                        "duration_ms": s.duration_ms,
                        "status": s.status,
                        "attributes": s.attributes,
                        "events": s.events,
                    },
                )
        return _span_ctx()




@router.post(
    "/rag/query/traced",
    response_model=None,
    dependencies=[Depends(rate_limit_dep)],
)
async def query_documents_traced(
    body: RAGRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> dict[str, Any] | RAGResponse:
    trace_id = str(uuid.uuid4())[:8]
    started_total = time.perf_counter()

    with tracer.span("rag_request", trace_id=trace_id, question=body.query[:80]) as root:
        # 1. Embedding span
        with tracer.span("embedding", trace_id=trace_id, parent_id=root.span_id) as embed_span:
            client = get_client(request)
            embedding_model = os.getenv("SUMOPOD_EMBED_MODEL", "text-embedding-3-small")
            embedding_response = await client.embeddings.create(
                model=embedding_model,
                input=[body.query],
            )
            record_tokens(request, *token_counts(embedding_response))
            query_vector = embedding_response.data[0].embedding
            embed_span.set("model", embedding_model)

        # 2. Retrieval span
        with tracer.span("retrieval", trace_id=trace_id, parent_id=root.span_id) as retrieval_span:
            collections = getattr(request.app.state, "chroma_collections", {})
            collection = collections.get(body.collection_name)
            if collection is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Collection '{body.collection_name}' not found.",
                )
            count = collection.count()
            if count == 0:
                retrieval_span.set("chunks_returned", 0)
                return RAGResponse(
                    answer="No relevant documents found.",
                    sources=[],
                    chunks_used=0,
                    latency_ms=round((time.perf_counter() - started_total) * 1000, 2),
                )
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
            retrieval_span.set("chunks_returned", len(documents))
            top_score = round(1 - distances[0] / 2, 4) if distances else 0.0
            retrieval_span.set("top_score", top_score)

        # 3. Reranking span
        with tracer.span("reranking", trace_id=trace_id, parent_id=root.span_id) as rerank_span:
            use_rerank = body.use_reranking
            rerank_span.set("reranking_enabled", use_rerank)
            scored_docs = list(zip(documents, distances, metadatas))
            if use_rerank:
                scored_docs.sort(key=lambda x: x[1])
            rerank_span.set("reranked_count", len(scored_docs))

        # 4. Generation span
        with tracer.span("generation", trace_id=trace_id, parent_id=root.span_id) as gen_span:
            context = "\n\n---\n\n".join(
                f"[Source:{metadata.get('source', 'unknown')}]\n{doc}"
                for doc, _, metadata in scored_docs
            )
            prompt = (
                "Answer the question using only the supplied context. "
                "If the context is insufficient, say so clearly."
            )
            model = os.getenv("SUMOPOD_LLM_MODEL", body.model)
            gen_span.set("model", model)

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
            gen_span.set("answer_chars", len(answer))
            gen_span.set("input_tokens", input_tokens)
            gen_span.set("output_tokens", output_tokens)

        root.set("total_chunks_used", len(scored_docs))

    sources = [
        {
            **(metadata or {}),
            "text": doc[:100],
            "score": round(1 - dist / 2, 4),
        }
        for doc, dist, metadata in scored_docs
    ]
    elapsed_ms = round((time.perf_counter() - started_total) * 1000, 2)
    background_tasks.add_task(
        save_usage,
        request.state.request_id,
        "/v1/rag/query/traced",
        elapsed_ms,
        body.session_id,
        input_tokens,
        output_tokens,
    )

    return {
        "answer": answer,
        "sources": sources,
        "chunks_used": len(sources),
        "latency_ms": elapsed_ms,
        "trace_id": trace_id,
    }

tracer = Tracer()

