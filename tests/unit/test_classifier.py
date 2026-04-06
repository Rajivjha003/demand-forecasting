"""Test the DemandType Classifier."""

import polars as pl
from src.core.types import DemandType
from src.engine.classifier import DemandTypeClassifier
from src.core.config import DemandTypeThresholds


def test_classifier_smooth() -> None:
    thresholds = DemandTypeThresholds(
        zero_ratio=0.2, cv=0.5, 
        min_history_weeks_smooth_erratic=26, min_history_weeks_regular=8
    )
    clf = DemandTypeClassifier(thresholds)
    
    # Needs to be a low-zero, low-cv signal
    df = pl.DataFrame({
        "sku_id": ["A"] * 10,
        "store_id": ["1"] * 10,
        "corrected_demand_units": [10, 11, 10, 12, 11, 10, 11, 10, 11, 10]
    })
    
    results = clf.classify(df)
    key = ("A", "1")
    assert key in results
    assert results[key].demand_type == DemandType.SMOOTH
