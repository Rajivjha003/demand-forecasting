"""Evaluation Metrics.

Calculates WAPE, MASE, and Quantile Calibration metrics for backtesting.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from pydantic import BaseModel

from src.core.exceptions import ForecastError
from src.core.logger import get_logger

logger = get_logger("metrics")


class MetricsReport(BaseModel):
    wape: float
    mase: float | None
    p10_coverage: float
    p50_coverage: float
    p90_coverage: float
    bias: float


class ForecastMetrics:
    """Calculates forecasting metrics."""

    @staticmethod
    def calculate_wape(actuals: np.ndarray, preds: np.ndarray) -> float:
        """Weighted Absolute Percentage Error."""
        sum_actuals = np.sum(actuals)
        if sum_actuals == 0:
            return 0.0
        return float(np.sum(np.abs(actuals - preds)) / sum_actuals)

    @staticmethod
    def calculate_mase(
        actuals: np.ndarray, 
        preds: np.ndarray, 
        history_actuals: np.ndarray | None = None,
        seasonality: int = 52
    ) -> float | None:
        """Mean Absolute Scaled Error (simplified proxy if history not matching)."""
        if history_actuals is None or len(history_actuals) <= seasonality:
            # Fallback naive MAE if no history available
            naive_mae = np.mean(np.abs(np.diff(actuals)))
            if naive_mae == 0:
                naive_mae = 1.0 # Epsilon fallback
        else:
            naive_mae = np.mean(np.abs(history_actuals[seasonality:] - history_actuals[:-seasonality]))
            if naive_mae == 0:
                naive_mae = 1.0

        mae = np.mean(np.abs(actuals - preds))
        return float(mae / naive_mae)

    @staticmethod
    def calculate_calibration(
        actuals: np.ndarray, 
        p10_preds: np.ndarray, 
        p50_preds: np.ndarray, 
        p90_preds: np.ndarray
    ) -> tuple[float, float, float]:
        """Coverage % of actuals falling below thresholds."""
        n = len(actuals)
        if n == 0:
            return 0.0, 0.0, 0.0
            
        p10_cov = np.sum(actuals <= p10_preds) / n
        p50_cov = np.sum(actuals <= p50_preds) / n
        p90_cov = np.sum(actuals <= p90_preds) / n
        
        return float(p10_cov), float(p50_cov), float(p90_cov)

    @classmethod
    def evaluate(cls, df: pl.DataFrame, target_col: str = "corrected_demand_units") -> MetricsReport:
        """Evaluate a dataframe containing actuals and P10/P50/P90 columns."""
        for col in [target_col, "P10", "P50", "P90"]:
            if col not in df.columns:
                raise ForecastError(f"Missing required column for metrics: {col}")
                
        actuals = df[target_col].to_numpy()
        p50 = df["P50"].to_numpy()
        
        wape = cls.calculate_wape(actuals, p50)
        mase = cls.calculate_mase(actuals, p50) # Approx without explicit long history
        cov_10, cov_50, cov_90 = cls.calculate_calibration(
            actuals, df["P10"].to_numpy(), p50, df["P90"].to_numpy()
        )
        
        bias = float(np.sum(p50 - actuals) / max(np.sum(actuals), 1.0))
        
        report = MetricsReport(
            wape=wape,
            mase=mase,
            p10_coverage=cov_10,
            p50_coverage=cov_50,
            p90_coverage=cov_90,
            bias=bias
        )
        logger.info("Metrics calculated: WAPE={:.3f}, Bias={:.3f}", wape, bias)
        return report
