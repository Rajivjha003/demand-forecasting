"""Model Router.

Directs traffic to specific model combinations based on demand classification
and constraints from the master plan.
"""

from __future__ import annotations

import polars as pl

from src.core.config import MasterConfig
from src.core.exceptions import DataValidationError
from src.core.logger import get_logger
from src.core.types import DemandType, ModelType

logger = get_logger("model_router")


class ModelRouter:
    """Routes time-series data to correct model architecture."""

    def __init__(self, config: MasterConfig) -> None:
        self.config = config
        self.rules = config.business_rules.demand_type_thresholds

    def route(self, demand_type: DemandType, history_weeks: int) -> tuple[list[ModelType], str]:
        """Determine model path based on history depth and demand type.
        
        Returns
        -------
        Tuple[List[ModelType], str]
            List of models to train/use, and the loss function.
        """
        # Cold start
        if history_weeks < self.rules.min_history_weeks_regular:
            return ([ModelType.COLD_START], "transfer")

        # Dense history
        loss = "quantile" if demand_type in (DemandType.SMOOTH, DemandType.ERRATIC) else "tweedie"

        if history_weeks >= self.rules.min_history_weeks_smooth_erratic:
            # We are putting TFT on hold, so we just use LightGBM for now
            # Later we'd return [ModelType.LIGHTGBM, ModelType.TFT] and an ensemble
            return ([ModelType.LIGHTGBM], loss)
        
        # 8-25 weeks (regular history)
        return ([ModelType.LIGHTGBM], loss)

    def split_by_routing(self, df: pl.DataFrame) -> dict[DemandType, pl.DataFrame]:
        """Split a full dataset into sub-frames by their classified demand type."""
        if "demand_type_classified" not in df.columns:
            raise DataValidationError("Dataframe must contain 'demand_type_classified' column routing.")
            
        segments = {}
        for d_type in DemandType:
            sub_df = df.filter(pl.col("demand_type_classified") == d_type.value)
            if sub_df.height > 0:
                segments[d_type] = sub_df
                
        return segments
