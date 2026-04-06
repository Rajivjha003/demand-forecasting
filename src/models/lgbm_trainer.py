"""LightGBM Multi-Objective Forecaster."""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import poisson

from src.core.config import LGBMTrainingParams, MasterConfig
from src.core.exceptions import ModelTrainingError
from src.core.logger import get_logger, log_duration
from src.core.types import DemandType, ModelArtifact, ModelType, PredictionResult

logger = get_logger("lgbm_trainer")


class LightGBMForecaster:
    """LightGBM forecaster supporting Quantile and Tweedie loss."""

    def __init__(self, demand_type: DemandType) -> None:
        self.demand_type = demand_type
        # If quantile, we train multiple isolated models
        self.models: dict[str, lgb.Booster] = {}
        self.feature_names: list[str] = []
        self.objective: str = "regression"
        self._is_tweedie = False

    @log_duration("lgbm_fit")
    def fit(self, train_df: pl.DataFrame, val_df: pl.DataFrame, config: MasterConfig) -> ModelArtifact:
        """Train LightGBM based on demand type configuration."""
        # Get hyperparameters dynamically
        params_cfg: LGBMTrainingParams = config.model.lightgbm[self.demand_type.value]
        self.objective = params_cfg.objective
        
        # Prepare datasets
        # We need the features + categorical features
        from src.data.column_registry import ColumnRegistry
        registry = ColumnRegistry(config.features)
        
        target = "corrected_demand_units"
        self.feature_names = registry.get_main_model_features(train_df.columns)
        cat_features = registry.get_categorical_features(train_df.columns)

        logger.info(
            "Training LGBM [{}] with {} features, {} categorical",
            self.demand_type, len(self.feature_names), len(cat_features)
        )

        X_train = train_df.select(self.feature_names).to_pandas()
        y_train = train_df[target].to_numpy()

        X_val = val_df.select(self.feature_names).to_pandas()
        y_val = val_df[target].to_numpy()

        # Disable LightGBM warnings about converting categorical
        warnings.filterwarnings("ignore", category=UserWarning)

        train_set = lgb.Dataset(X_train, label=y_train, categorical_feature=cat_features)
        val_set = lgb.Dataset(X_val, label=y_val, reference=train_set, categorical_feature=cat_features)

        base_params = {
            "learning_rate": params_cfg.learning_rate,
            "max_depth": params_cfg.max_depth,
            "num_leaves": params_cfg.num_leaves,
            "min_child_samples": params_cfg.min_child_samples,
            "subsample": params_cfg.subsample,
            "colsample_bytree": params_cfg.colsample_bytree,
            "verbosity": -1,
            "n_jobs": config.runtime.n_jobs,
        }

        try:
            if self.objective == "quantile":
                self._is_tweedie = False
                quantiles = params_cfg.quantiles or [0.1, 0.5, 0.9]
                
                for q in quantiles:
                    q_label = f"P{int(q*100)}"
                    lgb_params = base_params.copy()
                    lgb_params.update({"objective": "quantile", "alpha": q})

                    logger.info("Training {} for {}", q_label, self.demand_type)
                    
                    callbacks = [lgb.early_stopping(params_cfg.early_stopping_rounds, verbose=False)]
                    
                    booster = lgb.train(
                        lgb_params,
                        train_set,
                        num_boost_round=params_cfg.n_estimators,
                        valid_sets=[val_set],
                        callbacks=callbacks
                    )
                    self.models[q_label] = booster
                    
            elif self.objective == "tweedie":
                self._is_tweedie = True
                lgb_params = base_params.copy()
                lgb_params.update({
                    "objective": "tweedie",
                    "tweedie_variance_power": params_cfg.tweedie_variance_power
                })

                logger.info("Training Tweedie model for {}", self.demand_type)
                
                callbacks = [lgb.early_stopping(params_cfg.early_stopping_rounds, verbose=False)]
                
                booster = lgb.train(
                    lgb_params,
                    train_set,
                    num_boost_round=params_cfg.n_estimators,
                    valid_sets=[val_set],
                    callbacks=callbacks
                )
                self.models["TWEEDIE"] = booster
            else:
                raise ModelTrainingError(f"Unknown objective: {self.objective}")

        except Exception as exc:
            raise ModelTrainingError(f"LGBM training failed: {exc}") from exc

        return ModelArtifact(
            model=self,
            model_type=ModelType.LIGHTGBM,
            demand_type=self.demand_type,
            feature_names=self.feature_names,
            feature_importance=self.get_feature_importance(),
            config_snapshot=params_cfg.model_dump()
        )

    def predict(self, df: pl.DataFrame, quantiles: list[str]) -> PredictionResult:
        """Infer using the trained models."""
        X = df.select(self.feature_names).to_pandas()
        predictions = {}

        if not self._is_tweedie:
            for q in quantiles:
                if q in self.models:
                    pred = self.models[q].predict(X)
                    # Quantile outputs shouldn't be negative for physical goods
                    pred = np.maximum(pred, 0.0)
                    predictions[q] = pl.Series(q, pred)
        else:
            # Tweedie gives expected value (mean). To simulate quantiles for the bridge,
            # we use Poisson approximation as a fast proxy, given expected values are usually small.
            mean_pred = self.models["TWEEDIE"].predict(X)
            mean_pred = np.maximum(mean_pred, 0.0)
            
            for q in quantiles:
                q_val = float(q.replace("P", "")) / 100.0
                # Use scipy poisson ppf to get discrete percentiles
                quantile_pred = poisson.ppf(q_val, mean_pred)
                predictions[q] = pl.Series(q, quantile_pred)

        result_df = pl.DataFrame(predictions)
        return PredictionResult(
            predictions=predictions,
            model_type=ModelType.LIGHTGBM,
            metadata={"is_tweedie": self._is_tweedie}
        )

    def get_feature_importance(self) -> dict[str, float]:
        """Aggregate gain-based importance across quantiles."""
        agg_importance = np.zeros(len(self.feature_names))
        for booster in self.models.values():
            agg_importance += booster.feature_importance(importance_type="gain")
            
        # Normalize
        total = agg_importance.sum()
        if total > 0:
            agg_importance = agg_importance / total
            
        return {feat: float(imp) for feat, imp in zip(self.feature_names, agg_importance)}

    def save(self, path: str | Path) -> None:
        """Save this forecaster using joblib."""
        d_path = Path(path)
        d_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, d_path)

    def load(self, path: str | Path) -> None:
        """Load from disk."""
        loaded = joblib.load(path)
        self.__dict__.update(loaded.__dict__)
