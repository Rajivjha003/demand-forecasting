"""Controller for async heavy machine learning processes.

Uses app-level config from the startup lifecycle rather than
reloading from disk on each request.
"""

import logging
import os

from fastapi import APIRouter, BackgroundTasks
from pydantic import BaseModel

from src.api.job_tracker import job_tracker
from src.api.schemas import JobResponse
from src.core.config import load_config
from src.pipeline.train_pipeline import TrainingPipeline
from src.pipeline.backtest import BacktestEngine

router = APIRouter(prefix="/api/v1/jobs", tags=["Model Lifecycle Jobs"])
logger = logging.getLogger("api_jobs")


def _load_config():
    """Load config from app state or fall back to disk."""
    try:
        from src.api.server import get_app_config
        return get_app_config()
    except (KeyError, RuntimeError):
        config_dir = os.environ.get("CONFIG_DIR", "config")
        return load_config(config_dir)


def async_run_training(job_id: str) -> None:
    """Executes training pipeline in a background thread."""
    try:
        job_tracker.update_status(job_id, "RUNNING")
        config = _load_config()
        pipeline = TrainingPipeline(config)
        pipeline.run()
        job_tracker.update_status(
            job_id, "SUCCESS",
            result="Training pipeline completed — model artifacts saved",
        )
    except Exception as exc:
        logger.exception("Training job failed")
        job_tracker.update_status(job_id, "ERROR", error=str(exc))


def async_run_backtest(job_id: str) -> None:
    """Runs walk-forward backtesting in a background thread."""
    try:
        job_tracker.update_status(job_id, "RUNNING")
        config = _load_config()
        pipeline = BacktestEngine(config)
        pipeline.run()
        job_tracker.update_status(
            job_id, "SUCCESS",
            result="Walk-forward backtesting complete — check logs for metrics",
        )
    except Exception as exc:
        logger.exception("Backtest job failed")
        job_tracker.update_status(job_id, "ERROR", error=str(exc))


@router.post("/train", response_model=JobResponse, status_code=202)
def schedule_training(background_tasks: BackgroundTasks):
    """Schedule end-to-end model training as a background job."""
    job_id = job_tracker.create_job("TRAINING_PIPELINE")
    background_tasks.add_task(async_run_training, job_id)
    return JobResponse(
        job_id=job_id,
        status="PENDING",
        message="Model training scheduled successfully",
    )


@router.post("/backtest", response_model=JobResponse, status_code=202)
def schedule_backtest(background_tasks: BackgroundTasks):
    """Schedule walk-forward backtesting as a background job."""
    job_id = job_tracker.create_job("BACKTEST_ENGINE")
    background_tasks.add_task(async_run_backtest, job_id)
    return JobResponse(
        job_id=job_id,
        status="PENDING",
        message="Walk-forward backtesting scheduled successfully",
    )
