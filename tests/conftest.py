"""Shared test fixtures."""

import polars as pl
import pytest


@pytest.fixture
def sample_features_df() -> pl.DataFrame:
    """Mock dataframe with structure expected by models."""
    return pl.DataFrame({
        "sku_id": ["SKU1", "SKU1", "SKU2", "SKU2"],
        "store_id": ["ST1", "ST1", "ST1", "ST1"],
        "week_start_date": ["2026-01-01", "2026-01-08", "2026-01-01", "2026-01-08"],
        "corrected_demand_units": [10, 15, 0, 5],
        "is_on_promotion": [0, 1, 0, 0],
        "lag_1w": [5.0, 10.0, 0.0, 0.0],
        "demand_type_classified": ["smooth", "smooth", "smooth", "smooth"]
    })
