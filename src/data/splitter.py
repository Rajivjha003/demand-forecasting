"""Walk-forward time-series CV splitter.

Ensures proper temporal splits without future leakage.
"""

from __future__ import annotations

from typing import Iterator

import polars as pl

from src.core.exceptions import DataValidationError
from src.core.logger import get_logger
from src.core.types import TrainValSplit

logger = get_logger("data_split")


class WalkForwardSplitter:
    """Rolling origin walk-forward cross validation."""

    def __init__(
        self,
        min_train_weeks: int = 52,
        val_weeks: int = 8,
        test_weeks: int = 13,
        step_weeks: int = 4,
        date_col: str = "week_start_date",
    ) -> None:
        self.min_train_weeks = min_train_weeks
        self.val_weeks = val_weeks
        self.test_weeks = test_weeks
        self.step_weeks = step_weeks
        self.date_col = date_col

    def split(self, df: pl.DataFrame) -> Iterator[TrainValSplit]:
        """Generate walk-forward train/val splits. Uses unique dates."""
        dates = sorted(df[self.date_col].unique().to_list())
        n_weeks = len(dates)

        if n_weeks < self.min_train_weeks + self.val_weeks + self.test_weeks:
            raise DataValidationError(
                f"Insufficient history ({n_weeks}w) for min_train={self.min_train_weeks}, "
                f"val={self.val_weeks}, test={self.test_weeks}"
            )

        # Walk backward from (end - test_weeks)
        max_val_end_idx = n_weeks - self.test_weeks
        
        # Determine number of folds that fit
        fold_id = 0
        
        # Iterate forwards: start from minimum train size to before test set
        for end_train_idx in range(self.min_train_weeks, max_val_end_idx - self.val_weeks + 1, self.step_weeks):
            fold_id += 1
            
            val_end_idx = end_train_idx + self.val_weeks
            
            # Get split boundary dates
            train_start_dt = dates[0]
            train_end_dt = dates[end_train_idx - 1]
            val_start_dt = dates[end_train_idx]
            val_end_dt = dates[val_end_idx - 1]
            
            # Split dataframe
            train_df = df.filter(pl.col(self.date_col) <= train_end_dt)
            val_df = df.filter(
                (pl.col(self.date_col) >= val_start_dt) & 
                (pl.col(self.date_col) <= val_end_dt)
            )
            
            logger.debug(
                "Fold {}: train={}-{} ({} rows), val={}-{} ({} rows)",
                fold_id,
                train_start_dt, train_end_dt, train_df.height,
                val_start_dt, val_end_dt, val_df.height
            )
            
            yield TrainValSplit(
                fold_id=fold_id,
                train_start=str(train_start_dt),
                train_end=str(train_end_dt),
                val_start=str(val_start_dt),
                val_end=str(val_end_dt),
                train_df=train_df,
                val_df=val_df,
            )
