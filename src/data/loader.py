"""Data Loader for the dataset."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.core.exceptions import DataValidationError
from src.core.logger import get_logger, log_duration

logger = get_logger("data_load")


class DataLoader:
    """Loads and preprocesses data via Polars."""

    def __init__(self, raw_path: Path, cleansed_path: Path) -> None:
        self.raw_path = raw_path
        self.cleansed_path = cleansed_path

    @log_duration("data_load")
    def load_dataset(self, filename: str = "dataset.csv", force_rebuild: bool = False) -> pl.DataFrame:
        """Load dataset, preferring materialized parquet if available.
        
        Parses dates and sorts by [sku_id, store_id, week_start_date].
        """
        raw_file = self.raw_path / filename
        parquet_file = self.cleansed_path / f"{Path(filename).stem}.parquet"

        if parquet_file.exists() and not force_rebuild:
            logger.info("Loading cleansed parquet dataset from {}", parquet_file)
            try:
                df = pl.read_parquet(parquet_file)
                logger.info("Loaded {} rows, {} columns.", df.height, df.width)
                return df
            except Exception as exc:
                logger.warning("Failed to load parquet, falling back to raw: {}", exc)

        logger.info("Loading raw dataset from {}", raw_file)
        if not raw_file.exists():
            raise DataValidationError(f"Dataset file not found: {raw_file}")

        try:
            # We use try_parse_dates for dates, but let's be explicit
            df = pl.read_csv(raw_file)
        except Exception as exc:
            raise DataValidationError(f"Failed to read raw CSV: {exc}") from exc

        # Cast or parse date
        if "week_start_date" in df.columns:
            if df["week_start_date"].dtype == pl.String:
                df = df.with_columns(
                    pl.col("week_start_date").str.to_date("%Y-%m-%d").alias("week_start_date")
                )

        # Sort values
        sort_cols = ["sku_id", "store_id", "week_start_date"]
        missing_sort = [c for c in sort_cols if c not in df.columns]
        if missing_sort:
            raise DataValidationError(f"Missing sort columns: {missing_sort}")

        df = df.sort(sort_cols)
        
        # Save to parquet for next time
        self.cleansed_path.mkdir(parents=True, exist_ok=True)
        df.write_parquet(parquet_file)
        logger.info("Materialized cleansed parquet to {}", parquet_file)
        logger.info("Loaded {} rows, {} columns.", df.height, df.width)
        return df
