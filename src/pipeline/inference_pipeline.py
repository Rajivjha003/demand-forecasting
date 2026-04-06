"""Automated Inference Pipeline — The Weekly Engine.

This is the core automation that runs every Monday morning:
    1. Loads latest sales data from ``data/01_raw/dataset.csv``
    2. Loads store inventory from ``data/01_raw/store_inventory.csv``
    3. Runs demand-type classification
    4. Loads trained model artifacts (``.pkl``)
    5. Runs multi-quantile inference (P10/P50/P90) for 4-week horizon
    6. Applies demand sensing (T+1, T+2)
    7. Computes inventory decisions (safety stock, reorder, order qty)
    8. Generates UI-ready structured responses for ALL SKU x Store combinations

Usage:
    pipeline = InferencePipeline(config)
    results = pipeline.run()                  # All 15 combos
    result  = pipeline.run_single("SKU-...", "STORE-...")  # One combo
"""

from __future__ import annotations

import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.core.config import MasterConfig
from src.core.logger import get_logger
from src.core.types import DemandType
from src.engine.classifier import DemandTypeClassifier
from src.ops.inventory import InventoryInputs, InventoryOptimizer
from src.ops.response_builder import FullResponseBuilder
from src.ops.sensing import DemandSensingLayer

logger = get_logger("inference_pipeline")


# --------------------------------------------------------------------------- #
# JSON Sanitizer — converts numpy types to native Python for FastAPI
# --------------------------------------------------------------------------- #

def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy/polars types to JSON-safe Python natives.

    FastAPI's jsonable_encoder cannot handle numpy.bool_, numpy.int64,
    numpy.float64, etc. This function walks the entire response tree
    and converts everything to native Python types.
    """
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(item) for item in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# --------------------------------------------------------------------------- #
# DC Mapping (store_region -> distribution centre)
# --------------------------------------------------------------------------- #
REGION_DC_MAP = {
    "West": "DC-WEST-BHIWANDI",
    "North": "DC-NORTH-GURGAON",
    "South": "DC-SOUTH-CHENNAI",
    "East": "DC-EAST-KOLKATA",
}


class InferencePipeline:
    """Production-grade inference orchestrator for weekly scoring.

    Call ``run()`` for batch mode (all SKU x Store) or
    ``run_single(sku_id, store_id)`` for single-item lookup.
    """

    def __init__(self, config: MasterConfig) -> None:
        self.config = config
        self.response_builder = FullResponseBuilder(config)
        self.classifier = DemandTypeClassifier(config.business_rules.demand_type_thresholds)
        logger.info("InferencePipeline initialised")

    # ------------------------------------------------------------------ #
    # Data loaders
    # ------------------------------------------------------------------ #

    def _load_sales_data(self) -> pl.DataFrame:
        """Load the main sales dataset."""
        path = self.config.paths.raw_data / "dataset.csv"
        if not path.exists():
            raise FileNotFoundError(f"Sales dataset not found: {path}")
        df = pl.read_csv(str(path))
        logger.info("Loaded sales data: {} rows", df.height)
        return df

    def _load_inventory(self) -> pl.DataFrame:
        """Load current store inventory snapshot."""
        path = self.config.paths.raw_data / "store_inventory.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Store inventory not found: {path}. "
                "Run: python scripts/_gen_inventory.py"
            )
        df = pl.read_csv(str(path))
        logger.info("Loaded store inventory: {} rows", df.height)
        return df

    def _get_recent_demand(
        self, sales_df: pl.DataFrame, sku_id: str, store_id: str, n_weeks: int = 8
    ) -> list[float]:
        """Extract the last N weeks of corrected demand for a SKU x Store."""
        series = (
            sales_df
            .filter((pl.col("sku_id") == sku_id) & (pl.col("store_id") == store_id))
            .sort("week_start_date")
            .tail(n_weeks)
            .select("corrected_demand_units")
            .to_series()
            .to_list()
        )
        return [float(v) for v in series]

    def _compute_demand_std(
        self, sales_df: pl.DataFrame, sku_id: str, store_id: str, n_weeks: int = 13
    ) -> float:
        """Compute rolling standard deviation of demand over last N weeks."""
        series = (
            sales_df
            .filter((pl.col("sku_id") == sku_id) & (pl.col("store_id") == store_id))
            .sort("week_start_date")
            .tail(n_weeks)
            .select("corrected_demand_units")
            .to_series()
            .to_list()
        )
        if len(series) < 3:
            return 5.0  # Safe fallback
        return float(np.std(series, ddof=1))

    def _estimate_forecasts(
        self, sales_df: pl.DataFrame, sku_id: str, store_id: str
    ) -> list[dict[str, Any]]:
        """Generate 4-week forecasts.

        Strategy:
        1. If trained model artifacts exist -> load and predict (production mode)
        2. Fallback -> use recent demand statistics with trend adjustment

        In production, step 1 uses the .pkl model. The fallback ensures
        the pipeline works even before training completes.
        """
        # Check for trained model
        model_path = self.config.paths.model_artifacts / "lgbm_smooth.pkl"

        if model_path.exists():
            try:
                return self._predict_with_model(sales_df, sku_id, store_id)
            except Exception as exc:
                logger.warning(
                    "Model prediction failed for {} @ {}, using statistical fallback: {}",
                    sku_id, store_id, exc,
                )

        # Statistical fallback: use recent history
        return self._predict_statistical(sales_df, sku_id, store_id)

    def _predict_statistical(
        self, sales_df: pl.DataFrame, sku_id: str, store_id: str
    ) -> list[dict[str, Any]]:
        """Statistical fallback forecaster using recent demand distribution."""
        recent = self._get_recent_demand(sales_df, sku_id, store_id, n_weeks=13)
        if not recent:
            return [{"week_start": "", "P10": 0, "P50": 0, "P90": 0}]

        arr = np.array(recent)
        mean_demand = float(np.mean(arr))
        std_demand = float(np.std(arr, ddof=1)) if len(arr) > 2 else mean_demand * 0.2

        # Detect trend via simple linear regression
        if len(arr) >= 4:
            x = np.arange(len(arr))
            slope = float(np.polyfit(x, arr, 1)[0])
        else:
            slope = 0.0

        # Get the last week date and project forward
        last_row = (
            sales_df
            .filter((pl.col("sku_id") == sku_id) & (pl.col("store_id") == store_id))
            .sort("week_start_date")
            .tail(1)
        )
        try:
            last_date = datetime.strptime(last_row["week_start_date"][0], "%Y-%m-%d")
        except Exception:
            last_date = datetime.now(timezone.utc)

        forecasts = []
        horizon = getattr(self.config, 'forecasting', None)
        n_weeks = horizon.horizon_weeks if horizon else 8
        for w in range(1, n_weeks + 1):  # Configurable horizon
            projected = max(0, mean_demand + slope * w)
            p50 = round(projected, 1)
            p10 = round(max(0, projected - 1.28 * std_demand), 1)
            p90 = round(max(0, projected + 1.28 * std_demand), 1)
            week_start = (last_date + timedelta(weeks=w)).strftime("%Y-%m-%d")
            forecasts.append({"week_start": week_start, "P10": p10, "P50": p50, "P90": p90})

        return forecasts

    def _predict_with_model(
        self, sales_df: pl.DataFrame, sku_id: str, store_id: str
    ) -> list[dict[str, Any]]:
        """Load trained LightGBM model and generate predictions.

        In production, this loads the .pkl, constructs the feature vector
        from the latest data, and generates multi-quantile predictions.
        """
        from src.models.lgbm_trainer import LightGBMForecaster
        from src.core.types import DemandType

        # Classify demand type to pick the right model
        series_df = sales_df.filter(
            (pl.col("sku_id") == sku_id) & (pl.col("store_id") == store_id)
        )
        results = self.classifier.classify(series_df)
        key = (sku_id, store_id)
        demand_type = results[key].demand_type if key in results else DemandType.SMOOTH

        model_path = self.config.paths.model_artifacts / f"lgbm_{demand_type.value}.pkl"
        if not model_path.exists():
            logger.warning("Model not found for {}, using statistical fallback", demand_type.value)
            return self._predict_statistical(sales_df, sku_id, store_id)

        model = LightGBMForecaster(demand_type=demand_type)
        model.load(model_path)

        # Get the latest feature row
        latest_row = series_df.sort("week_start_date").tail(1)

        # Back-fill missing features
        missing_cols = [c for c in model.feature_names if c not in latest_row.columns]
        if missing_cols:
            latest_row = latest_row.with_columns(
                [pl.lit(None, dtype=pl.Float32).alias(c) for c in missing_cols]
            )

        pred_res = model.predict(latest_row, quantiles=["P10", "P50", "P90"])

        last_date = datetime.strptime(latest_row["week_start_date"][0], "%Y-%m-%d")
        p10 = max(0, round(float(pred_res.predictions["P10"][0]), 1))
        p50 = max(0, round(float(pred_res.predictions["P50"][0]), 1))
        p90 = max(0, round(float(pred_res.predictions["P90"][0]), 1))

        # Project across full configurable horizon
        horizon = getattr(self.config, 'forecasting', None)
        n_weeks = horizon.horizon_weeks if horizon else 8
        forecasts = []
        for w in range(1, n_weeks + 1):
            decay = 1.0 - 0.02 * (w - 1)
            week_start = (last_date + timedelta(weeks=w)).strftime("%Y-%m-%d")
            forecasts.append({
                "week_start": week_start,
                "P10": round(p10 * decay, 1),
                "P50": round(p50 * decay, 1),
                "P90": round(p90 * decay, 1),
            })
        return forecasts

    # ------------------------------------------------------------------ #
    # Single SKU x Store inference
    # ------------------------------------------------------------------ #

    def run_single(self, sku_id: str, store_id: str) -> dict[str, Any]:
        """Run the full pipeline for a single SKU at a single store.

        This is the core automation: the planner provides ONLY sku_id + store_id.
        Everything else is loaded from data and computed by the system.

        Returns the full UI-ready response dict.
        """
        logger.info("=== Single inference: {} @ {} ===", sku_id, store_id)

        # Step 1: Load data
        sales_df = self._load_sales_data()
        inv_df = self._load_inventory()

        # Step 2: Look up inventory for this SKU x Store
        inv_row = inv_df.filter(
            (pl.col("sku_id") == sku_id) & (pl.col("store_id") == store_id)
        )
        if inv_row.height == 0:
            raise ValueError(
                f"No inventory record for {sku_id} @ {store_id}. "
                f"Available: {inv_df.select(['sku_id','store_id']).unique().to_dicts()}"
            )
        inv = inv_row.to_dicts()[0]

        # Step 3: Classify demand type
        series_df = sales_df.filter(
            (pl.col("sku_id") == sku_id) & (pl.col("store_id") == store_id)
        )
        classifications = self.classifier.classify(series_df)
        key = (sku_id, store_id)
        classification = classifications.get(key)

        demand_classification = classification.demand_type.value if classification else "smooth"
        zero_ratio = classification.zero_ratio if classification else 0.0
        cv_val = classification.cv if classification else 0.3

        # Step 4: Get recent demand history
        recent_demand = self._get_recent_demand(sales_df, sku_id, store_id, n_weeks=8)
        demand_std = self._compute_demand_std(sales_df, sku_id, store_id, n_weeks=13)

        # Step 5: Generate forecasts (model or statistical)
        forecasts = self._estimate_forecasts(sales_df, sku_id, store_id)

        # Step 6: Compute stockout probability from recent data
        recent_stockouts = (
            series_df.sort("week_start_date").tail(13)
            .select("is_stockout").to_series().to_list()
        )
        stockout_prob = sum(1 for s in recent_stockouts if s) / max(len(recent_stockouts), 1)

        # Step 7: Determine the DC for this store's region
        from_location = REGION_DC_MAP.get(inv.get("store_region", ""), "DC-CENTRAL")

        # Step 8: Determine next week date and fiscal week
        try:
            last_data_date = datetime.strptime(inv["week_start_date"], "%Y-%m-%d")
            next_week = last_data_date + timedelta(weeks=1)
        except Exception:
            next_week = datetime.now(timezone.utc) + timedelta(weeks=1)
        week_start_date = next_week.strftime("%Y-%m-%d")
        iso_week = next_week.isocalendar()
        fiscal_week = f"FW{iso_week[0]}-{iso_week[1]:02d}"

        # Step 9: Build the full response via the response builder
        response = self.response_builder.build(
            sku_id=sku_id,
            style_code=inv.get("style_code", ""),
            store_id=store_id,
            store_name=inv.get("store_name", ""),
            store_tier=inv.get("store_tier", ""),
            store_region=inv.get("store_region", ""),
            week_start_date=week_start_date,
            fiscal_week=fiscal_week,
            demand_classification=demand_classification,
            zero_ratio=zero_ratio,
            cv=cv_val,
            model_route="LightGBM_primary",
            forecasts=forecasts,
            recent_demand_history=recent_demand,
            is_on_promotion=bool(inv.get("is_on_promotion", 0)),
            current_stock=int(inv.get("stock_on_hand", 0)),
            in_transit=int(inv.get("in_transit_units", 0)),
            lead_time_days=int(inv.get("lead_time_days", 10)),
            service_level=0.95,
            cost_context="neutral",
            stockout_probability=round(stockout_prob, 3),
            demand_std=round(demand_std, 2),
            season=inv.get("season", "Spring"),
            weeks_since_launch=int(inv.get("weeks_since_launch", 0)),
            life_cycle_stage=inv.get("life_cycle_stage", "Maturity"),
            sell_through_rate=float(inv.get("sell_through_rate", 0)),
            from_location=from_location,
        )

        # Step 10: Augment with UI-ready summary and risk indicators
        ui_response = self._build_ui_response(response, inv, forecasts)

        # Step 11: Inject hierarchy metadata for aggregator
        meta_row = series_df.select(
            [c for c in ["category", "subcategory"] if c in series_df.columns]
        ).unique()
        ui_response["_meta"] = {
            "category": meta_row["category"][0] if "category" in meta_row.columns and meta_row.height > 0 else "",
            "subcategory": meta_row["subcategory"][0] if "subcategory" in meta_row.columns and meta_row.height > 0 else "",
        }

        logger.info(
            "Single inference complete: {} @ {} -> reorder={}, qty={}",
            sku_id, store_id,
            response["inventory_decision"]["decision"]["reorder_required"],
            response["inventory_decision"]["decision"]["recommended_order_qty"],
        )
        return _sanitize_for_json(ui_response)

    # ------------------------------------------------------------------ #
    # Batch inference (weekly run)
    # ------------------------------------------------------------------ #

    def run(self) -> dict[str, Any]:
        """Run the full pipeline for ALL SKU x Store combinations.

        This is the Monday morning batch job. Returns a summary with
        all individual results.
        """
        logger.info("=== Weekly Batch Inference Started ===")
        start_time = datetime.now(timezone.utc)

        inv_df = self._load_inventory()
        combos = inv_df.select(["sku_id", "store_id"]).to_dicts()

        results = []
        errors = []

        for combo in combos:
            sku_id = combo["sku_id"]
            store_id = combo["store_id"]
            try:
                result = self.run_single(sku_id, store_id)
                results.append(result)
            except Exception as exc:
                logger.error("Failed: {} @ {}: {}", sku_id, store_id, exc)
                errors.append({
                    "sku_id": sku_id,
                    "store_id": store_id,
                    "error": str(exc),
                })

        elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()

        # Compute batch summary
        total_reorders = sum(
            1 for r in results
            if r["inventory"]["reorder_required"]
        )
        total_units = sum(
            r["allocation"]["quantity"] for r in results
            if r["allocation"]["quantity"] > 0
        )
        urgent_count = sum(
            1 for r in results
            if r["allocation"]["urgency"] == "URGENT"
        )

        batch_response = {
            "batch_summary": {
                "run_id": f"BATCH-{start_time.strftime('%Y%m%d-%H%M')}",
                "generated_at": start_time.isoformat(),
                "duration_seconds": round(elapsed, 2),
                "total_combinations": len(combos),
                "successful": len(results),
                "failed": len(errors),
                "total_reorders": total_reorders,
                "total_units_to_dispatch": total_units,
                "urgent_actions": urgent_count,
            },
            "results": results,
            "errors": errors,
        }

        logger.info(
            "=== Weekly Batch Complete: {}/{} successful, {} reorders, {} units ===",
            len(results), len(combos), total_reorders, total_units,
        )
        return batch_response

    # ------------------------------------------------------------------ #
    # UI-ready response builder
    # ------------------------------------------------------------------ #

    def _build_ui_response(
        self,
        raw_response: dict[str, Any],
        inv_data: dict[str, Any],
        forecasts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Transform the raw response into a UI-ready structured format.

        Adds:
        - ``inventory``: Flat inventory status for dashboard cards
        - ``allocation``: Structured allocation with urgency/confidence
        - ``risk``: Risk indicators for visual gauges
        - ``summary``: Pre-formatted headline, detail, notification text
        - ``raw_response``: The full detailed response for advanced view
        """
        inv_decision = raw_response["inventory_decision"]
        alloc_action = raw_response["allocation_action"]
        forecast_rec = raw_response["forecast_record"]

        current_stock = inv_decision["inputs"]["current_stock"]
        in_transit = inv_decision["inputs"]["in_transit"]
        safety_stock = inv_decision["calculations"]["safety_stock"]
        reorder_point = inv_decision["calculations"]["reorder_point"]
        reorder_required = inv_decision["decision"]["reorder_required"]
        order_qty = inv_decision["decision"]["recommended_order_qty"]
        coverage_weeks = inv_decision["calculations"]["coverage_weeks"]
        p50_w1 = inv_decision["model_outputs"]["predicted_demand_p50_week_1"]

        sku_id = forecast_rec["identity"]["sku_id"]
        store_id = forecast_rec["identity"]["store_id"]
        store_name = forecast_rec["identity"]["store_name"]
        style_code = forecast_rec["identity"]["style_code"]

        # Determine urgency
        if current_stock == 0 and reorder_required:
            urgency = "URGENT"
        elif coverage_weeks < 1.0 and reorder_required:
            urgency = "URGENT"
        elif reorder_required:
            urgency = "NORMAL"
        else:
            urgency = "LOW"

        # Determine confidence based on demand classification
        demand_class = forecast_rec["demand_type"]["classification"]
        confidence_map = {
            "smooth": "HIGH", "erratic": "MEDIUM",
            "intermittent": "LOW", "lumpy": "LOW",
        }
        confidence = confidence_map.get(demand_class, "MEDIUM")

        # Action type
        if not reorder_required:
            action = "HOLD"
        elif order_qty > p50_w1 * 2:
            action = "BULK_REPLENISH"
        else:
            action = "REPLENISH"

        # Risk indicators
        if coverage_weeks < 1.0:
            stockout_risk = "HIGH"
        elif coverage_weeks < 2.0:
            stockout_risk = "MEDIUM"
        else:
            stockout_risk = "LOW"

        if coverage_weeks > 6.0:
            overstock_risk = "HIGH"
        elif coverage_weeks > 4.0:
            overstock_risk = "MEDIUM"
        else:
            overstock_risk = "LOW"

        # Demand trend from recent history
        sensing = forecast_rec.get("sensing_adjustment", {})
        pre = sensing.get("pre_sensing_p50_week_1", 0)
        post = sensing.get("post_sensing_p50_week_1", 0)
        if post > pre * 1.05:
            demand_trend = "RISING"
        elif post < pre * 0.95:
            demand_trend = "FALLING"
        else:
            demand_trend = "STABLE"

        # Summary text
        if reorder_required:
            headline = (
                f"Reorder {order_qty} units of {style_code} "
                f"for {store_name}"
            )
            detail = (
                f"Current stock ({current_stock}) plus in-transit ({in_transit}) "
                f"is below the reorder point ({reorder_point}). "
                f"Forecast demand is {p50_w1} units/week (P50). "
                f"Safety stock target is {safety_stock} units. "
                f"Current coverage: {coverage_weeks:.1f} weeks."
            )
            notification = (
                f"{order_qty} units of {style_code} allocated to "
                f"{store_name} ({store_id}) from {alloc_action['from_location']}. "
                f"Priority: {urgency}."
            )
        else:
            headline = (
                f"No action needed for {style_code} at {store_name}"
            )
            detail = (
                f"Current stock ({current_stock}) plus in-transit ({in_transit}) "
                f"provides {coverage_weeks:.1f} weeks of coverage. "
                f"Forecast demand: {p50_w1} units/week."
            )
            notification = (
                f"{style_code} at {store_name}: Stock sufficient. "
                f"Coverage: {coverage_weeks:.1f} weeks."
            )

        return {
            "forecast": {
                "sku_id": sku_id,
                "style_code": style_code,
                "store_id": store_id,
                "store_name": store_name,
                "demand_type": demand_class,
                "model_route": forecast_rec["demand_type"]["model_route"],
                "horizons": [
                    {
                        "week": i + 1,
                        "week_start": fc.get("week_start", ""),
                        "p10": min(fc.get("P10", 0), fc.get("P50", 0)),
                        "p50": fc.get("P50", 0),
                        "p90": max(fc.get("P90", 0), fc.get("P50", 0)),
                    }
                    for i, fc in enumerate(forecasts)
                ],
            },
            "inventory": {
                "current_stock": current_stock,
                "in_transit": in_transit,
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "reorder_required": reorder_required,
                "coverage_weeks": round(coverage_weeks, 1),
                "target_stock": inv_decision["decision"]["target_stock_level"],
            },
            "allocation": {
                "action": action,
                "quantity": order_qty,
                "min_quantity": max(0, order_qty - int(p50_w1 * 0.2)),
                "max_quantity": order_qty + int(p50_w1 * 0.3),
                "urgency": urgency,
                "confidence": confidence,
                "from_location": alloc_action["from_location"],
                "to_store": store_id,
            },
            "risk": {
                "stockout_risk": stockout_risk,
                "overstock_risk": overstock_risk,
                "demand_trend": demand_trend,
                "coverage_weeks": round(coverage_weeks, 1),
                "sensing_applied": sensing.get("applied", False),
                "spike_detected": sensing.get("spike_guard_triggered", False),
            },
            "summary": {
                "headline": headline,
                "detail": detail,
                "notification": notification,
            },
            "raw_response": raw_response,
        }
