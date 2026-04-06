"""Demand Type Classifier.

Classifies SKU×Store series into four demand types based on Zero-Ratio
and Coefficient of Variation computed on **non-zero** demand weeks only,
in strict alignment with the Master Plan Part 2.

Classification Matrix
─────────────────────
              │ CV < threshold │ CV ≥ threshold
──────────────┼────────────────┼────────────────
ZR < threshold│    SMOOTH      │    ERRATIC
ZR ≥ threshold│  INTERMITTENT  │    LUMPY
"""

from __future__ import annotations

import polars as pl

from src.core.config import DemandTypeThresholds
from src.core.logger import get_logger
from src.core.types import ClassificationResult, DemandType

logger = get_logger("classifier")

# Minimum epsilon used in division guards
_EPSILON = 1.0


class DemandTypeClassifier:
    """Classifies demand time-series into 4 distinct types.

    The CV (Coefficient of Variation) is computed strictly on **non-zero**
    demand weeks as specified:

        CV = std(non-zero demand weeks) / mean(non-zero demand weeks)

    This prevents SKUs with many genuine zero-demand weeks from inflating
    the CV simply because of structural zeros.
    """

    def __init__(self, thresholds: DemandTypeThresholds) -> None:
        self.thresholds = thresholds
        logger.info(
            "Classifier initialised — ZR threshold: {}, CV threshold: {}",
            self.thresholds.zero_ratio,
            self.thresholds.cv,
        )

    def classify(self, df: pl.DataFrame) -> dict[tuple[str, str], ClassificationResult]:
        """Classify each (sku_id, store_id) series.

        Parameters
        ----------
        df : pl.DataFrame
            Must contain columns ``sku_id``, ``store_id``, and
            ``corrected_demand_units``.

        Returns
        -------
        dict[(sku_id, store_id) → ClassificationResult]
        """
        logger.info("Starting demand type classification on {} rows …", df.height)

        required_cols = {"sku_id", "store_id", "corrected_demand_units"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Classification requires columns: {missing}")

        # ── Step 1: Per-series aggregate metrics ────────────────────────
        agg = df.group_by(["sku_id", "store_id"]).agg([
            # Total history length
            pl.count().alias("history_weeks"),
            # Count of zero-demand weeks
            (pl.col("corrected_demand_units") == 0).sum().alias("zero_weeks"),
            # Non-zero demand stats — CV must be computed on non-zero weeks ONLY
            pl.col("corrected_demand_units")
              .filter(pl.col("corrected_demand_units") > 0)
              .mean()
              .alias("mean_demand_nonzero"),
            pl.col("corrected_demand_units")
              .filter(pl.col("corrected_demand_units") > 0)
              .std()
              .alias("std_demand_nonzero"),
        ])

        # ── Step 2: Compute derived metrics with safety guards ──────────
        agg = agg.with_columns([
            # Zero-Ratio
            (pl.col("zero_weeks") / pl.col("history_weeks")).alias("zero_ratio"),
            # CV = std(non-zero) / max(mean(non-zero), epsilon)
            (
                pl.col("std_demand_nonzero")
                / pl.max_horizontal(pl.col("mean_demand_nonzero"), _EPSILON)
            ).alias("cv"),
        ])

        # ── Step 3: Classify row-by-row ─────────────────────────────────
        results: dict[tuple[str, str], ClassificationResult] = {}

        for row in agg.iter_rows(named=True):
            sku_id: str = row["sku_id"]
            store_id: str = row["store_id"]
            zero_ratio: float = row["zero_ratio"]
            cv: float = row["cv"] if row["cv"] is not None else 0.0
            history_weeks: int = row["history_weeks"]

            # Decision matrix
            if zero_ratio < self.thresholds.zero_ratio:
                demand_type = (
                    DemandType.SMOOTH if cv < self.thresholds.cv else DemandType.ERRATIC
                )
            else:
                demand_type = (
                    DemandType.INTERMITTENT if cv < self.thresholds.cv else DemandType.LUMPY
                )

            results[(sku_id, store_id)] = ClassificationResult(
                sku_id=sku_id,
                store_id=store_id,
                demand_type=demand_type,
                zero_ratio=round(zero_ratio, 4),
                cv=round(cv, 4),
                history_weeks=history_weeks,
            )

        # ── Step 4: Log distribution summary ────────────────────────────
        counts = {d: 0 for d in DemandType}
        for res in results.values():
            counts[res.demand_type] += 1

        logger.info(
            "Classification complete — {} series classified: {}",
            len(results),
            {d.value: c for d, c in counts.items()},
        )
        return results

    def add_classification_to_df(
        self,
        df: pl.DataFrame,
        results: dict[tuple[str, str], ClassificationResult],
    ) -> pl.DataFrame:
        """Join classification labels back to the main DataFrame."""
        records = [
            {
                "sku_id": r.sku_id,
                "store_id": r.store_id,
                "computed_demand_type": r.demand_type.value,
            }
            for r in results.values()
        ]
        classes_df = pl.DataFrame(records)

        # Drop existing column if present (avoids duplicate column on re-run)
        if "computed_demand_type" in df.columns:
            df = df.drop("computed_demand_type")

        joined = df.join(classes_df, on=["sku_id", "store_id"], how="left")
        logger.debug("Classification column 'computed_demand_type' attached to DataFrame.")
        return joined
