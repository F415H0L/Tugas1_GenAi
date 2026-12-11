"""FastAPI server managing async CrewAI content jobs and SSE progress streams."""

import asyncio
import json
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.crew import default_crew_model
from backend.jobs import JobManager, JobStatus


class ContentRequest(BaseModel):
    """Request schema to launch a multi-agent content generation job."""

    topic: str = Field(..., min_length=3)
    audience: str = Field(default="Software Engineers & AI Builders")
    tone: str = Field(default="Informative, practical, and clear")
    target_words: int = Field(default=900, ge=250, le=4000)
    seo_keyword: str = Field(default="")
    model: str = Field(default_factory=default_crew_model)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize JobManager on startup."""
    app.state.job_manager = JobManager()
    yield


app = FastAPI(
    title="Multi-Agent Content Studio API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/jobs", status_code=202)
async def create_job(req: ContentRequest) -> dict[str, str]:
    """Create a background CrewAI job and return its ID immediately."""
    manager: JobManager = app.state.job_manager
    job = manager.create_job(req.model_dump())
    asyncio.create_task(manager.run_job(job.job_id))
    return {"job_id": job.job_id, "status": job.status.value}


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> dict:
    """Fetch current job status, progress, and output if complete."""
    manager: JobManager = app.state.job_manager
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job.to_dict()


@app.get("/jobs/{job_id}/stream")
async def stream_job(job_id: str) -> StreamingResponse:
    """Stream Server-Sent Events tracking job progress until completion."""
    manager: JobManager = app.state.job_manager
    if manager.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    async def event_generator() -> AsyncGenerator[str, None]:
        last_payload = None
        while True:
            job = manager.get_job(job_id)
            if job is None:
                yield f"event: error\ndata: {json.dumps({'detail': 'Job disappeared'})}\n\n"
                break

            payload = job.to_dict()
            serialized = json.dumps(payload)
            if serialized != last_payload:
                event_name = (
                    "done"
                    if job.status in (JobStatus.COMPLETED, JobStatus.FAILED)
                    else "progress"
                )
                yield f"event: {event_name}\ndata: {serialized}\n\n"
                last_payload = serialized

            if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                break
            await asyncio.sleep(0.8)

    return StreamingResponse(event_generator(), media_type="text/event-stream")
