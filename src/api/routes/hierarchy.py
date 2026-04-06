"""Hierarchy API routes — Store, Style, and Category views.

Endpoints:
    POST /api/v1/forecast/store-view    → All SKUs at one store
    POST /api/v1/forecast/style-view    → One style across all stores (+ transfers)
    POST /api/v1/forecast/category-view → Subcategory/category rollup
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse

from src.core.config import load_config
from src.core.logger import get_logger
from src.pipeline.inference_pipeline import InferencePipeline
from src.pipeline.hierarchy_aggregator import HierarchyAggregator

logger = get_logger("api.hierarchy")

router = APIRouter(prefix="/api/v1/forecast", tags=["Hierarchy Views"])


# --------------------------------------------------------------------------- #
# Custom JSON encoder for numpy types
# --------------------------------------------------------------------------- #

def _numpy_default(obj: Any) -> Any:
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _safe_json(data: dict) -> JSONResponse:
    body = json.dumps(data, default=_numpy_default, ensure_ascii=False)
    return JSONResponse(content=json.loads(body))


# --------------------------------------------------------------------------- #
# Request schemas
# --------------------------------------------------------------------------- #

class StoreViewRequest(BaseModel):
    store_id: str = Field(..., description="Store ID, e.g. STORE-MUM-0042")


class StyleViewRequest(BaseModel):
    style_code: str = Field(..., description="Style code, e.g. JNS-DK-001")


class CategoryViewRequest(BaseModel):
    subcategory: str | None = Field(None, description="Filter by subcategory, e.g. Jeans")
    category: str | None = Field(None, description="Filter by category, e.g. Tops")
    store_id: str | None = Field(None, description="Optional store filter")


# --------------------------------------------------------------------------- #
# Shared: run full batch and cache it within the request
# --------------------------------------------------------------------------- #

_config = None
_pipeline = None
_aggregator = None


def _get_services():
    global _config, _pipeline, _aggregator
    if _config is None:
        _config = load_config("config")
        _pipeline = InferencePipeline(_config)
        _aggregator = HierarchyAggregator(_config)
    return _pipeline, _aggregator


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@router.post("/store-view", summary="Store Dashboard View",
             description="Returns all SKUs at a given store with aggregated metrics, "
                         "subcategory breakdowns, and category rollups.")
async def store_view(req: StoreViewRequest):
    """GET a single store's complete dashboard: all SKUs, subcategory totals,
    category totals, stock risk, and reorder needs.
    """
    try:
        pipeline, aggregator = _get_services()
        logger.info("Store view requested: {}", req.store_id)

        # Run batch for all combos (could be cached in production)
        batch = pipeline.run()
        results = batch["results"]

        view = aggregator.store_view(req.store_id, results)
        return _safe_json(view)

    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Store view failed: {}", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/style-view", summary="Style / Manufacturing View",
             description="Returns aggregated demand for one style across ALL stores, "
                         "with per-store breakdown and inter-store transfer recommendations.")
async def style_view(req: StyleViewRequest):
    """Manufacturing/buying view: total demand for a style across the network,
    production signal, and inter-store transfer recommendations.
    """
    try:
        pipeline, aggregator = _get_services()
        logger.info("Style view requested: {}", req.style_code)

        batch = pipeline.run()
        results = batch["results"]

        view = aggregator.style_view(req.style_code, results)
        return _safe_json(view)

    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Style view failed: {}", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/category-view", summary="Category / Subcategory View",
             description="Returns aggregated demand at the subcategory or category level. "
                         "Optional store_id filter for store-specific category views.")
async def category_view(req: CategoryViewRequest):
    """Merchandise planning view: category/subcategory demand totals,
    coverage, trends, and reorder flags.
    """
    try:
        pipeline, aggregator = _get_services()
        logger.info(
            "Category view requested: cat={}, subcat={}, store={}",
            req.category, req.subcategory, req.store_id,
        )

        batch = pipeline.run()
        results = batch["results"]

        view = aggregator.category_view(
            results,
            subcategory=req.subcategory,
            category=req.category,
            store_id=req.store_id,
        )
        return _safe_json(view)

    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Category view failed: {}", exc)
        raise HTTPException(status_code=500, detail=str(exc))
