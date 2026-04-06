"""Domain types, enums, and type aliases for the forecasting system.

All domain concepts are encoded here so that the rest of the codebase
references these canonical types rather than raw strings or magic numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum, auto
from typing import Any, TypeAlias

import polars as pl


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class DemandType(StrEnum):
    """Four-class demand taxonomy (zero-ratio × CV matrix)."""

    SMOOTH = auto()        # zero_ratio < threshold, CV < threshold
    ERRATIC = auto()       # zero_ratio < threshold, CV >= threshold
    INTERMITTENT = auto()  # zero_ratio >= threshold, CV < threshold
    LUMPY = auto()         # zero_ratio >= threshold, CV >= threshold


class ModelType(StrEnum):
    """Available model types in the forecasting system."""

    LIGHTGBM = auto()
    TFT = auto()
    COLD_START = auto()
    NAIVE = auto()


class QuantileLevel(StrEnum):
    """Probabilistic forecast quantile levels."""

    P10 = "0.1"
    P50 = "0.5"
    P90 = "0.9"

    @property
    def as_float(self) -> float:
        """Return the quantile value as a float."""
        return float(self.value)


class LossFunction(StrEnum):
    """Loss functions used by the forecasting models."""

    QUANTILE = auto()
    TWEEDIE = auto()


class LifeCycleStage(StrEnum):
    """Product life cycle stages."""

    LAUNCH = auto()
    GROWTH = auto()
    MATURITY = auto()
    DECLINE = auto()


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

FeatureList: TypeAlias = list[str]
SeriesKey: TypeAlias = tuple[str, str]  # (sku_id, store_id)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class TrainValSplit:
    """A single train/validation split with temporal boundaries."""

    fold_id: int
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    train_df: pl.DataFrame
    val_df: pl.DataFrame


@dataclass(slots=True)
class PredictionResult:
    """Container for model predictions across quantiles."""

    predictions: dict[str, pl.DataFrame]  # quantile_name → predictions DF
    model_type: ModelType
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ModelArtifact:
    """Container for a trained model and its metadata."""

    model: Any
    model_type: ModelType
    demand_type: DemandType
    feature_names: list[str]
    training_metrics: dict[str, float] = field(default_factory=dict)
    feature_importance: dict[str, float] = field(default_factory=dict)
    config_snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """Result of demand-type classification for a single series."""

    sku_id: str
    store_id: str
    demand_type: DemandType
    zero_ratio: float
    cv: float
    history_weeks: int
