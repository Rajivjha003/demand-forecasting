"""Pydantic config models mapping to YAML structures.

Ensures config values are typed and validated at pipeline load.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from src.core.exceptions import ConfigError


class ProjectConfig(BaseModel):
    name: str = Field(..., description="Project name")
    version: str = Field(..., description="Project version")
    random_seed: int = Field(42, description="Global random seed")


class PathsConfig(BaseModel):
    raw_data: Path
    cleansed_data: Path
    features_data: Path
    inference_data: Path
    model_artifacts: Path
    reports: Path
    logs: Path


class RuntimeConfig(BaseModel):
    n_jobs: int = Field(-1, description="Number of parallel jobs")
    verbose: bool = Field(True, description="Enable verbose output")
    device: str = Field("cpu", description="Compute device: cpu or cuda")


class LoggingConfig(BaseModel):
    log_dir: Path = Field(Path("logs"), description="Log directory")
    log_level: str = Field("INFO", description="Loguru log level")
    rotation: str = Field("50 MB", description="Log rotation size")
    retention: str = Field("30 days", description="Log retention period")
    serialize_json: bool = Field(True, description="Emit .jsonl logs")
    console_enabled: bool = Field(True, description="Emit to sys.stderr")


class FeaturesConfig(BaseModel):
    identity_columns: list[str]
    target_columns: list[str]
    auxiliary_model_features: list[str]
    forbidden_from_main: list[str]
    sensing_only: list[str]
    raw_string_columns: list[str]
    categorical_features: list[str]
    static_covariates_tft: list[str] = Field(default_factory=list)
    known_covariates_tft: list[str] = Field(default_factory=list)

    def validate_no_forbidden(self, columns: list[str]) -> bool:
        forbidden = set(self.forbidden_from_main)
        intersect = set(columns).intersection(forbidden)
        if intersect:
            from src.core.exceptions import FeatureGatingError
            raise FeatureGatingError(f"Forbidden columns found: {intersect}")
        return True


class LGBMTrainingParams(BaseModel):
    objective: str
    quantiles: list[float] | None = None
    tweedie_variance_power: float | None = None
    n_estimators: int
    learning_rate: float
    max_depth: int
    num_leaves: int
    min_child_samples: int
    subsample: float
    colsample_bytree: float
    early_stopping_rounds: int


class TFTHyperParams(BaseModel):
    hidden_size: int
    attention_head_size: int
    dropout: float
    hidden_continuous_size: int
    learning_rate: float
    max_epochs: int
    batch_size: int
    max_encoder_length: int
    max_prediction_length: int
    early_stopping_patience: int


class EnsembleConfig(BaseModel):
    meta_learner: dict[str, Any]
    champion_challenger_enabled: bool


class ModelConfig(BaseModel):
    lightgbm: dict[str, LGBMTrainingParams]
    tft: TFTHyperParams
    ensemble: EnsembleConfig


class CostAwareQuantiles(BaseModel):
    high_margin_peak_season: float
    clearance_end_of_season: float
    replenishment_basics: float
    neutral_default: float


class DemandSensingConfig(BaseModel):
    alpha_smooth: float
    alpha_volatile: float
    alpha_promo_override: float
    max_correction_pct: float
    spike_zscore_threshold: float


class IntraWeekConfig(BaseModel):
    min_days_data: int
    max_correction_pct: float


class PhaseSchedule(BaseModel):
    phase_0_week: int
    phase_0_val: float
    phase_1_week: int
    phase_1_val: float
    phase_2_week: int
    phase_2_val: float
    phase_3_week: int
    phase_3_val: float


class ColdStartConfig(BaseModel):
    top_k_similar_skus: int
    blend_schedule: PhaseSchedule


class DemandTypeThresholds(BaseModel):
    zero_ratio: float
    cv: float
    min_history_weeks_smooth_erratic: int
    min_history_weeks_regular: int


class BusinessRulesConfig(BaseModel):
    cost_aware_quantiles: CostAwareQuantiles
    demand_sensing: DemandSensingConfig
    intra_week_adaptation: IntraWeekConfig
    cold_start: ColdStartConfig
    demand_type_thresholds: DemandTypeThresholds


class ForecastingConfig(BaseModel):
    horizon_weeks: int = Field(8, description="Number of weeks to forecast ahead")
    sensing_max_horizon: int = Field(2, description="Apply demand sensing only to first N horizons")


class MasterConfig(BaseModel):
    """Aggregate of all configurations."""

    project: ProjectConfig
    paths: PathsConfig
    runtime: RuntimeConfig
    logging: LoggingConfig
    features: FeaturesConfig
    model: ModelConfig
    business_rules: BusinessRulesConfig
    forecasting: ForecastingConfig = Field(default_factory=ForecastingConfig)


def load_config(config_dir: str | Path = "config") -> MasterConfig:
    """Load and merge all config YAMLs into typed Pydantic models."""
    base_dir = Path(config_dir)

    def _read_yaml(filename: str) -> dict[str, Any]:
        path = base_dir / filename
        if not path.exists():
            raise ConfigError(f"Config file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            try:
                # Can be empty string, handle standard None
                parsed = yaml.safe_load(f)
                return parsed or {}
            except yaml.YAMLError as exc:
                raise ConfigError(f"Error parsing {filename}: {exc}") from exc

    base_yaml = _read_yaml("base.yaml")
    logging_yaml = _read_yaml("logging.yaml")
    features_yaml = _read_yaml("features.yaml")
    model_yaml = _read_yaml("model.yaml")
    brules_yaml = _read_yaml("business_rules.yaml")

    payload = {
        **base_yaml,  # Has project, paths, runtime
        "logging": logging_yaml.get("logging", logging_yaml),
        "features": features_yaml,
        "model": model_yaml,
        "business_rules": brules_yaml
    }

    try:
        return MasterConfig.model_validate(payload)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed: {exc}") from exc
