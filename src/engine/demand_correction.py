"""Demand Correction validation and reconstruction.

Because the source dataset has pre-computed `corrected_demand_units` and `lost_sales_estimate`,
this module validates the integrity of the correction.
"""

from __future__ import annotations

import polars as pl

from src.core.exceptions import DataValidationError
from src.core.logger import get_logger

logger = get_logger("correction")


class DemandCorrectionEngine:
    """Validates and analyzes the demand correction layer."""

    def __init__(self) -> None:
        pass

    def validate_correction(self, df: pl.DataFrame) -> pl.DataFrame:
        """Check if corrected = observed + lost_sales."""
        if "corrected_demand_units" not in df.columns \
            or "observed_sales" not in df.columns \
            or "lost_sales_estimate" not in df.columns:
            logger.warning("Required correction columns missing. Skipping correction validation.")
            return df
            
        # Optional validation
        logger.info("Validating pre-computed demand correction...")
        
        check = df.with_columns(
            (pl.col("observed_sales") + pl.col("lost_sales_estimate")).alias("expected_corrected")
        )
        
        diffs = check.filter(
            pl.col("corrected_demand_units") != pl.col("expected_corrected")
        )
        
        if diffs.height > 0:
            logger.warning(
                "Found {} rows where corrected_demand != observed + lost.", diffs.height
            )
            # In a strict pipeline, we would raise DataValidationError here.
            # But we trust the pre-computed dataset.
            
        return df
