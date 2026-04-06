"""Controller for generalized tracking and health validation."""

import time
from fastapi import APIRouter, HTTPException

from src.api.job_tracker import job_tracker
from src.api.schemas import JobStatusResponse

router = APIRouter(tags=["System Health & Tracking"])


@router.get("/api/v1/system/health")
def liveness_probe():
    """Returns K8s standard 200 payload if the Uvicorn worker is processing REST streams."""
    return {"status": "ok", "timestamp": time.time()}


@router.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
def poll_job_status(job_id: str):
    """Retrieve exactly where an ML pipeline currently sits and retrieve results."""
    state = job_tracker.get_job(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Job ID not recognized by tracker runtime.")
        
    calc_end = state.end_time if state.end_time else time.time()
    
    return JobStatusResponse(
        job_id=state.job_id,
        job_type=state.job_type,
        status=state.status,
        duration_seconds=round(calc_end - state.start_time, 2),
        result=state.result,
        error=state.error
    )
