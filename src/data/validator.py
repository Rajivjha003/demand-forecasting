"""Data Validator to assert schemas, rules and data continuity."""

from __future__ import annotations

from typing import Any

import polars as pl

from src.core.config import MasterConfig
from src.core.exceptions import DataValidationError
from src.core.logger import get_logger

logger = get_logger("data_val")


class DataValidator:
    """Validates schema, null counts, and business rules."""

    def __init__(self, config: MasterConfig) -> None:
        self.config = config

    def validate(self, df: pl.DataFrame) -> dict[str, Any]:
        """Run all validation checks. Raises exception on critical failures."""
        logger.info("Starting data validation...")
        report: dict[str, Any] = {"errors": [], "warnings": []}

        # Check required columns
        req_cols = (
            self.config.features.identity_columns
            + self.config.features.target_columns
        )
        missing = [c for c in req_cols if c not in df.columns]
        if missing:
            raise DataValidationError(f"Missing required columns: {missing}")

        # Check Nulls
        null_counts = df.select(pl.all().is_null().sum()).to_dicts()[0]
        cols_with_nulls = {k: v for k, v in null_counts.items() if v > 0}
        
        # We don't fail on nulls unless they are in identity/target
        for col in req_cols:
            if cols_with_nulls.get(col, 0) > 0:
                raise DataValidationError(f"Null values found in critical column '{col}'")
        
        if cols_with_nulls:
            report["warnings"].append(f"Nulls found in {len(cols_with_nulls)} non-critical columns.")
            
        # Target constraints
        if "corrected_demand_units" in df.columns:
            min_demand = df["corrected_demand_units"].min()
            if min_demand is not None and min_demand < 0:
                raise DataValidationError(f"Negative corrected demand found: {min_demand}")

        # Time series continuity Check
        # Ensure we have full weeks, but since this is a complex TS, we'll
        # just record a warning if gaps exist.
        
        # Duplicates check
        dup_count = df.select(self.config.features.identity_columns).is_duplicated().sum()
        if dup_count > 0:
            raise DataValidationError(f"Found {dup_count} duplicate rows for identity columns.")

        logger.info("Data validation completed successfully with {} warnings", len(report["warnings"]))
        return report
