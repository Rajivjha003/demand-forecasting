"""Thread-safe Job Tracker for asynchronous ML tasks.

Uses a threading lock to protect concurrent access from BackgroundTasks
workers, guaranteeing safe state transitions.
"""

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class JobState:
    """Represents the lifecycle state of an async ML job."""

    job_id: str
    status: str  # PENDING → RUNNING → SUCCESS | ERROR
    job_type: str
    start_time: float
    end_time: float | None = None
    result: Any = None
    error: str | None = None


class JobTracker:
    """Thread-safe in-memory tracker for async Machine Learning jobs.

    In production, this would back onto Redis + Celery. The in-memory
    implementation uses a threading lock to handle concurrent
    BackgroundTasks workers correctly.
    """

    def __init__(self) -> None:
        self._jobs: Dict[str, JobState] = {}
        self._lock = threading.Lock()

    def create_job(self, job_type: str) -> str:
        """Create a new job in PENDING state and return its ID."""
        job_id = str(uuid.uuid4())
        with self._lock:
            self._jobs[job_id] = JobState(
                job_id=job_id,
                status="PENDING",
                job_type=job_type,
                start_time=time.time(),
            )
        return job_id

    def update_status(
        self,
        job_id: str,
        status: str,
        result: Any = None,
        error: str | None = None,
    ) -> None:
        """Atomically update job status, result, and error fields."""
        with self._lock:
            if job_id not in self._jobs:
                return
            job = self._jobs[job_id]
            job.status = status
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            if status in ("SUCCESS", "ERROR"):
                job.end_time = time.time()

    def get_job(self, job_id: str) -> JobState | None:
        """Retrieve a snapshot of job state (thread-safe read)."""
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[JobState]:
        """Return all tracked jobs."""
        with self._lock:
            return list(self._jobs.values())


# Global singleton
job_tracker = JobTracker()
