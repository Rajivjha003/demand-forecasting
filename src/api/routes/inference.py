"""Controller for real-time model scoring and automated forecasting.

Endpoints:
    POST /api/v1/forecast/generate     -- Automated: planner sends {sku_id, store_id} only
    POST /api/v1/forecast/weekly-run   -- Batch: runs all SKU x Store combinations
    POST /api/v1/forecast/full         -- Manual: all fields provided (what-if analysis)
    POST /api/v1/forecast/predict      -- Quick P10/P50/P90 quantile inference
    POST /api/v1/forecast/allocate     -- LLM-assisted allocation (legacy)
"""

import json
import logging
import os

import numpy as np
import polars as pl
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.api.schemas import (
    DemandPrediction,
    FullForecastRequest,
    FullForecastResponse,
    InferenceRequest,
    InferenceResponse,
    LLMAllocateRequest,
)
from src.agents.planner_agent import get_planner_allocation
from src.core.config import load_config
from src.core.types import DemandType
from src.models.lgbm_trainer import LightGBMForecaster
from src.ops.response_builder import FullResponseBuilder
from src.pipeline.inference_pipeline import InferencePipeline

router = APIRouter(prefix="/api/v1/forecast", tags=["Forecasting API"])
logger = logging.getLogger("api_inference")

# --------------------------------------------------------------------------- #
# JSON Encoder for numpy types
# --------------------------------------------------------------------------- #

def _numpy_default(obj):
    """Custom JSON default handler for numpy types."""
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# --------------------------------------------------------------------------- #
# Caches
# --------------------------------------------------------------------------- #

MODEL_CACHE: dict[str, LightGBMForecaster] = {}
_CONFIG_CACHE = None
_RESPONSE_BUILDER_CACHE: FullResponseBuilder | None = None
_PIPELINE_CACHE: InferencePipeline | None = None


def _get_config():
    """Lazily load and cache config."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is None:
        try:
            from src.api.server import get_app_config
            _CONFIG_CACHE = get_app_config()
        except (KeyError, RuntimeError):
            config_dir = os.environ.get("CONFIG_DIR", "config")
            _CONFIG_CACHE = load_config(config_dir)
    return _CONFIG_CACHE


def _get_pipeline() -> InferencePipeline:
    """Lazily initialise the inference pipeline singleton."""
    global _PIPELINE_CACHE
    if _PIPELINE_CACHE is None:
        _PIPELINE_CACHE = InferencePipeline(_get_config())
    return _PIPELINE_CACHE


def _get_response_builder() -> FullResponseBuilder:
    """Lazily initialise the response builder singleton."""
    global _RESPONSE_BUILDER_CACHE
    if _RESPONSE_BUILDER_CACHE is None:
        _RESPONSE_BUILDER_CACHE = FullResponseBuilder(_get_config())
    return _RESPONSE_BUILDER_CACHE


def get_loaded_model(demand_type: DemandType) -> LightGBMForecaster:
    """Singleton pattern -- keep heavy LGBM boosters in memory after first load."""
    config = _get_config()
    if demand_type.value not in MODEL_CACHE:
        try:
            model = LightGBMForecaster(demand_type=demand_type)
            save_path = config.paths.model_artifacts / f"lgbm_{demand_type.value}.pkl"
            if not save_path.exists():
                raise HTTPException(
                    status_code=500,
                    detail=f"Model artifact {save_path.name} not found. Run training first.",
                )
            model.load(save_path)
            MODEL_CACHE[demand_type.value] = model
            logger.info(f"Loaded LGBM model for {demand_type.value} from {save_path}")
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Failed to load model booster")
            raise HTTPException(
                status_code=500, detail="Internal error while loading model"
            ) from exc
    return MODEL_CACHE[demand_type.value]


# --------------------------------------------------------------------------- #
# Request / Response models for new automated endpoints
# --------------------------------------------------------------------------- #


class ForecastGenerateRequest(BaseModel):
    """Planner sends ONLY these. System computes everything else."""
    sku_id: str = Field(..., example="SKU-MEN-JEANS-DK-BL-32W30L")
    store_id: str = Field(..., example="STORE-MUM-0042")


class WeeklyRunRequest(BaseModel):
    """Optional filters for the weekly batch run."""
    store_ids: list[str] | None = Field(
        default=None,
        description="Filter to specific stores. If empty, all stores are processed.",
    )
    sku_ids: list[str] | None = Field(
        default=None,
        description="Filter to specific SKUs. If empty, all SKUs are processed.",
    )


# --------------------------------------------------------------------------- #
# POST /generate -- Automated single-SKU forecast (THE KEY ENDPOINT)
# --------------------------------------------------------------------------- #


@router.post("/generate")
def generate_forecast(payload: ForecastGenerateRequest):
    """Generate complete forecast + allocation for ONE SKU at ONE store.

    The planner sends ONLY ``sku_id`` and ``store_id``. Everything else
    is loaded from data and computed by the system:
    - Predictions from trained model (or statistical fallback)
    - Inventory from store_inventory.csv
    - Safety stock, reorder point, order qty from formulas
    - Risk indicators, summary text, notification text
    """
    try:
        pipeline = _get_pipeline()
        result = pipeline.run_single(payload.sku_id, payload.store_id)
        return JSONResponse(content=json.loads(json.dumps(result, default=_numpy_default)))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Forecast generation failed")
        raise HTTPException(
            status_code=500, detail=f"Forecast generation failed: {exc}"
        ) from exc


# --------------------------------------------------------------------------- #
# POST /weekly-run -- Batch all SKU x Store combinations
# --------------------------------------------------------------------------- #


@router.post("/weekly-run")
def weekly_run(payload: WeeklyRunRequest | None = None):
    """Run the full weekly inference pipeline for ALL SKU x Store combinations.

    This is the Monday morning batch job. Returns results for every combination
    with a batch summary including total reorders, units to dispatch, etc.
    """
    try:
        pipeline = _get_pipeline()

        if payload and (payload.store_ids or payload.sku_ids):
            # Filtered run: only specific combos
            inv_df = pipeline._load_inventory()
            if payload.store_ids:
                inv_df = inv_df.filter(pl.col("store_id").is_in(payload.store_ids))
            if payload.sku_ids:
                inv_df = inv_df.filter(pl.col("sku_id").is_in(payload.sku_ids))

            results = []
            errors = []
            for combo in inv_df.select(["sku_id", "store_id"]).to_dicts():
                try:
                    result = pipeline.run_single(combo["sku_id"], combo["store_id"])
                    results.append(result)
                except Exception as exc:
                    errors.append({"sku_id": combo["sku_id"], "store_id": combo["store_id"], "error": str(exc)})

            return JSONResponse(content=json.loads(json.dumps({
                "batch_summary": {
                    "total_combinations": len(results) + len(errors),
                    "successful": len(results),
                    "failed": len(errors),
                    "total_reorders": sum(1 for r in results if r["inventory"]["reorder_required"]),
                    "total_units_to_dispatch": sum(r["allocation"]["quantity"] for r in results if r["allocation"]["quantity"] > 0),
                },
                "results": results,
                "errors": errors,
            }, default=_numpy_default)))
        else:
            # Full batch run
            batch_result = pipeline.run()
            return JSONResponse(content=json.loads(json.dumps(batch_result, default=_numpy_default)))

    except Exception as exc:
        logger.exception("Weekly run failed")
        raise HTTPException(status_code=500, detail=f"Weekly run failed: {exc}") from exc


# --------------------------------------------------------------------------- #
# POST /full -- Manual override / What-if analysis
# --------------------------------------------------------------------------- #


@router.post("/full", response_model=FullForecastResponse)
def execute_full_forecast(payload: FullForecastRequest):
    """Generate the complete Final Response with all fields explicitly provided.

    Use this for what-if analysis or when you want to override system defaults.
    """
    try:
        builder = _get_response_builder()
        forecasts = [
            {"week_start": fc.week_start, "P10": fc.P10, "P50": fc.P50, "P90": fc.P90}
            for fc in payload.forecasts
        ]

        planner_explanation = ""
        if payload.use_llm_explanation:
            try:
                context = {
                    "sku": payload.style_code,
                    "store": payload.store_name or payload.store_id,
                    "p50_forecast": forecasts[0]["P50"] if forecasts else 0,
                    "current_stock": payload.current_stock,
                    "demand_classification": payload.demand_classification,
                    "life_cycle_stage": payload.life_cycle_stage,
                }
                planner_explanation = get_planner_allocation(context)
            except Exception as llm_exc:
                logger.warning(f"LLM explanation failed, using template: {llm_exc}")

        response = builder.build(
            sku_id=payload.sku_id, style_code=payload.style_code,
            store_id=payload.store_id, store_name=payload.store_name,
            store_tier=payload.store_tier, store_region=payload.store_region,
            week_start_date=payload.week_start_date, fiscal_week=payload.fiscal_week,
            demand_classification=payload.demand_classification,
            zero_ratio=payload.zero_ratio, cv=payload.cv,
            model_route=payload.model_route, forecasts=forecasts,
            recent_demand_history=payload.recent_demand_history,
            is_on_promotion=payload.is_on_promotion,
            current_stock=payload.current_stock, in_transit=payload.in_transit,
            lead_time_days=payload.lead_time_days, service_level=payload.service_level,
            cost_context=payload.cost_context,
            stockout_probability=payload.stockout_probability,
            demand_std=payload.demand_std,
            discount_pct=payload.discount_pct,
            is_festival_week=payload.is_festival_week,
            days_before_holiday=payload.days_before_holiday,
            is_sale_event=payload.is_sale_event,
            season=payload.season, weeks_since_launch=payload.weeks_since_launch,
            life_cycle_stage=payload.life_cycle_stage,
            sell_through_rate=payload.sell_through_rate,
            from_location=payload.from_location,
            planner_explanation=planner_explanation,
        )
        return FullForecastResponse(**response)

    except Exception as exc:
        logger.exception("Full forecast generation failed")
        raise HTTPException(status_code=500, detail=f"Full forecast failed: {exc}") from exc


# --------------------------------------------------------------------------- #
# POST /predict -- Quick quantile inference
# --------------------------------------------------------------------------- #


@router.post("/predict", response_model=InferenceResponse)
def execute_predict(payload: InferenceRequest):
    """Generate multi-quantile bounds (P10/P50/P90) on a real-time HTTP payload."""
    config = _get_config()
    output_predictions: list[DemandPrediction] = []

    try:
        routing_blocks: dict[str, list[dict]] = {}
        for row in payload.observations:
            dt_val = row.demand_type_classified
            if dt_val not in routing_blocks:
                routing_blocks[dt_val] = []
            flat_dict = {
                "sku_id": row.sku_id, "store_id": row.store_id,
                "week_start_date": row.week_start_date,
                "demand_type_classified": row.demand_type_classified,
            }
            flat_dict.update(row.features)
            routing_blocks[dt_val].append(flat_dict)

        for d_string, row_dicts in routing_blocks.items():
            demand_type = DemandType(d_string)
            df = pl.DataFrame(row_dicts)
            model = get_loaded_model(demand_type)

            missing_cols = [c for c in model.feature_names if c not in df.columns]
            if missing_cols:
                df = df.with_columns(
                    [pl.lit(None, dtype=pl.Float32).alias(c) for c in missing_cols]
                )

            pred_res = model.predict(df, quantiles=["P10", "P50", "P90"])
            for i in range(df.height):
                output_predictions.append(DemandPrediction(
                    sku_id=df["sku_id"][i], store_id=df["store_id"][i],
                    target_date=df["week_start_date"][i],
                    p10_forecast=round(float(pred_res.predictions["P10"][i]), 2),
                    p50_forecast=round(float(pred_res.predictions["P50"][i]), 2),
                    p90_forecast=round(float(pred_res.predictions["P90"][i]), 2),
                ))

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Inference execution failed")
        raise HTTPException(status_code=400, detail=f"Inference failed: {exc}") from exc

    return InferenceResponse(predictions=output_predictions, model_version=config.project.version)


# --------------------------------------------------------------------------- #
# POST /allocate -- LLM-assisted allocation (legacy)
# --------------------------------------------------------------------------- #


@router.post("/allocate", response_class=PlainTextResponse)
def execute_llm_allocation(payload: LLMAllocateRequest):
    """Call the LLM Planner agent for allocation explanation (legacy endpoint)."""
    try:
        result_text = get_planner_allocation(payload.context_data)
        return result_text
    except Exception as exc:
        logger.exception("LLM allocation failed")
        raise HTTPException(status_code=500, detail=f"LLM allocation failed: {exc}") from exc
