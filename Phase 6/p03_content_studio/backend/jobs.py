"""In-memory async job queue and progress tracker for CrewAI runs."""

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from backend.crew import ContentBrief, build_crew, default_crew_model

PIPELINE_STAGES = ["Researcher", "Writer", "Editor", "SEO Specialist"]


class JobStatus(str, Enum):
    """Lifecycle states for an asynchronous content generation job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    """State container for a single content generation request."""

    job_id: str
    request_data: dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    progress: int = 0
    current_step: str = "Queued"
    completed_steps: list[str] = field(default_factory=list)
    result: str | None = None
    error: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    completed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize job status for JSON API and SSE responses."""
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "progress": self.progress,
            "current_step": self.current_step,
            "completed_steps": list(self.completed_steps),
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }


class JobManager:
    """Creates, tracks, and runs CrewAI content jobs asynchronously."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}

    def create_job(self, request_data: dict[str, Any]) -> Job:
        """Create and register a pending job."""
        job_id = uuid.uuid4().hex[:10]
        job = Job(job_id=job_id, request_data=request_data)
        self._jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> Job | None:
        """Return a job by ID if it exists."""
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        """List all tracked jobs."""
        return [job.to_dict() for job in self._jobs.values()]

    async def run_job(self, job_id: str) -> None:
        """Execute a registered CrewAI job in a background worker thread."""
        job = self._jobs[job_id]
        job.status = JobStatus.RUNNING
        job.progress = 10
        job.current_step = PIPELINE_STAGES[0]
        step_counter = {"count": 0}

        def on_task_complete(_task_output: Any) -> None:
            idx = step_counter["count"]
            if idx < len(PIPELINE_STAGES):
                job.completed_steps.append(PIPELINE_STAGES[idx])
            step_counter["count"] += 1
            next_idx = step_counter["count"]
            if next_idx < len(PIPELINE_STAGES):
                job.current_step = PIPELINE_STAGES[next_idx]
                job.progress = min(90, 10 + next_idx * 22)
            else:
                job.current_step = "Finalizing"
                job.progress = 95

        try:
            data = job.request_data
            brief = ContentBrief(
                topic=data["topic"],
                audience=data.get("audience", "Software Engineers & AI Builders"),
                tone=data.get("tone", "Informative, practical, and clear"),
                target_words=int(data.get("target_words", 900)),
                seo_keyword=data.get("seo_keyword", ""),
            )
            model = data.get("model") or default_crew_model()
            crew = build_crew(brief=brief, model=model, task_callback=on_task_complete)
            output = await asyncio.to_thread(crew.kickoff)

            job.result = getattr(output, "raw", None) or str(output)
            job.status = JobStatus.COMPLETED
            job.progress = 100
            job.current_step = "Completed"
            job.completed_at = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            job.status = JobStatus.FAILED
            job.error = str(exc)
            job.current_step = "Failed"
            job.completed_at = datetime.now(timezone.utc).isoformat()
