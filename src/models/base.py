"""Base interface for all forecasting models."""

from __future__ import annotations

import typing
from pathlib import Path

import polars as pl

from src.core.types import ModelArtifact, PredictionResult

if typing.TYPE_CHECKING:
    from src.core.config import MasterConfig


class ForecastModel(typing.Protocol):
    """Protocol that all forecasting models must implement."""

    def fit(self, train_df: pl.DataFrame, val_df: pl.DataFrame, config: MasterConfig) -> ModelArtifact:
        """Train the model, evaluate on validation set, and return artifact."""
        ...

    def predict(self, df: pl.DataFrame, quantiles: list[str]) -> PredictionResult:
        """Generate predictions for the requested quantiles (e.g. ['P10', 'P50', 'P90'])."""
        ...

    def get_feature_importance(self) -> dict[str, float]:
        """Return feature importances if applicable."""
        ...

    def save(self, path: str | Path) -> None:
        """Serialize the model to disk."""
        ...

    def load(self, path: str | Path) -> None:
        """Load the model from disk."""
        ...
