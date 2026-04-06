"""Custom exception hierarchy for the forecasting system.

Every exception carries an optional ``context`` dict for structured logging.
Lower-level exceptions are caught and re-raised as higher-level ones with
full chain (`raise … from …`) so the root cause is never lost.
"""

from __future__ import annotations


class ForecastError(Exception):
    """Base exception for all forecasting system errors."""

    def __init__(self, message: str, *, context: dict | None = None) -> None:
        self.context: dict = context or {}
        super().__init__(message)

    def __str__(self) -> str:
        base = super().__str__()
        if self.context:
            ctx = ", ".join(f"{k}={v}" for k, v in self.context.items())
            return f"{base} [{ctx}]"
        return base


class DataValidationError(ForecastError):
    """Raised when data fails schema or quality validation."""


class FeatureGatingError(ForecastError):
    """Raised when a forbidden feature is used in the wrong model context."""


class ConfigError(ForecastError):
    """Raised for invalid configuration (missing keys, bad YAML, type errors)."""


class ModelTrainingError(ForecastError):
    """Raised when model training fails (divergence, NaN loss, crash)."""


class ModelNotFittedError(ForecastError):
    """Raised when inference is attempted on a model that hasn't been trained."""


class InsufficientHistoryError(ForecastError):
    """Raised when a series has too few weeks for the requested operation."""


class PipelineStageError(ForecastError):
    """Raised when a pipeline stage fails — always includes stage name.

    Parameters
    ----------
    message : str
        Human-readable error description.
    stage : str
        Name of the pipeline stage that failed (e.g. ``"data_load"``,
        ``"lgbm_train"``).
    context : dict, optional
        Additional structured context for logging.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        context: dict | None = None,
    ) -> None:
        ctx = context or {}
        ctx["stage"] = stage
        super().__init__(message, context=ctx)
        self.stage = stage
