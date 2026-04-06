"""Pydantic definitions for tightly enforced API IO Contracts.

All request/response models are strictly typed and validated.
Model version is pulled from the project config at runtime.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Job Tracking
# --------------------------------------------------------------------------- #


class JobResponse(BaseModel):
    """Returned when a Background Machine Learning Job is accepted."""

    job_id: str = Field(..., description="Unique tracker ID of the scheduled job")
    status: str = Field(..., description="Current status (PENDING / RUNNING)")
    message: str


class JobStatusResponse(BaseModel):
    """Returned when polling the status of jobs."""

    job_id: str
    job_type: str
    status: str
    duration_seconds: float
    result: Optional[Any] = None
    error: Optional[str] = None


# --------------------------------------------------------------------------- #
# Real-time Inference
# --------------------------------------------------------------------------- #


class InferenceFeatureRow(BaseModel):
    """One row of time-series features necessary for per-SKU inference."""

    sku_id: str
    store_id: str
    week_start_date: str
    demand_type_classified: str = Field(
        ..., description="smooth, erratic, intermittent, lumpy"
    )
    features: Dict[str, Any] = Field(
        default_factory=dict, description="Remaining ML features"
    )


class InferenceRequest(BaseModel):
    """Payload to request P10/P50/P90 quantile estimations."""

    observations: List[InferenceFeatureRow]


class DemandPrediction(BaseModel):
    """Single prediction output with multi-quantile bounds."""

    sku_id: str
    store_id: str
    target_date: str
    p10_forecast: float
    p50_forecast: float
    p90_forecast: float


class InferenceResponse(BaseModel):
    """Wrapped inference result payload."""

    predictions: List[DemandPrediction]
    model_version: str = Field(
        default="2.0.0", description="Populated from project config at runtime"
    )


# --------------------------------------------------------------------------- #
# LLM Allocation (legacy)
# --------------------------------------------------------------------------- #


class LLMAllocateRequest(BaseModel):
    """Payload to request an LLM generated allocation response."""

    context_data: Dict[str, Any] = Field(
        default_factory=dict,
        description="The planning context data to provide to the LLM.",
    )


# --------------------------------------------------------------------------- #
# Full Forecast Response (computed — not LLM-fabricated)
# --------------------------------------------------------------------------- #


class ForecastHorizon(BaseModel):
    """Single week forecast with quantile bounds."""

    week_start: str
    P10: float
    P50: float
    P90: float


class FullForecastRequest(BaseModel):
    """Request payload for the complete computed forecast + allocation response.

    All numerical inputs are provided; the system COMPUTES the response.
    """

    # Identity
    sku_id: str = Field(..., example="SKU-MEN-JEANS-DK-BLUE-32W-30L")
    style_code: str = Field(..., example="JNS-DK-BLUE-001")
    store_id: str = Field(..., example="STORE-MUM-0042")
    store_name: str = Field(default="", example="Phoenix Palladium Mumbai")
    store_tier: str = Field(default="Tier1")
    store_region: str = Field(default="West")
    week_start_date: str = Field(..., example="2026-04-13")
    fiscal_week: str = Field(default="", example="FW2026-15")

    # Demand classification
    demand_classification: str = Field(default="smooth")
    zero_ratio: float = Field(default=0.08)
    cv: float = Field(default=0.34)
    model_route: str = Field(default="TFT_primary_LightGBM_complement")

    # Model predictions (pre-computed or from inference)
    forecasts: List[ForecastHorizon] = Field(
        ...,
        description="Multi-horizon P10/P50/P90 forecasts",
    )

    # Sensing inputs
    recent_demand_history: List[float] = Field(
        default_factory=list,
        description="Last 4+ weeks of corrected demand (most recent last)",
    )
    is_on_promotion: bool = False

    # Inventory state
    current_stock: int = Field(default=0, description="Units currently at store")
    in_transit: int = Field(default=0, description="Units in transit to store")
    lead_time_days: int = Field(default=10, description="Supplier lead time in days")
    service_level: float = Field(default=0.95, description="Target service level")
    cost_context: str = Field(
        default="neutral",
        description="Cost context for quantile selection: high_margin_peak_season, clearance_end_of_season, replenishment_basics, neutral",
    )
    stockout_probability: float = Field(
        default=0.10, description="From auxiliary stockout model (0-1)"
    )
    demand_std: float = Field(default=5.0, description="Recent demand std deviation")

    # Active context
    discount_pct: float = 0.0
    is_festival_week: bool = False
    days_before_holiday: int = 0
    is_sale_event: bool = False
    season: str = "Summer"
    weeks_since_launch: int = 0
    life_cycle_stage: str = "Maturity"
    sell_through_rate: float = 0.0

    # Allocation
    from_location: str = Field(default="DC-CENTRAL", description="Source warehouse/DC")

    # Optional LLM explanation override
    use_llm_explanation: bool = Field(
        default=False,
        description="If true, call LLM for planner explanation (slower). If false, use computed template.",
    )


class FullForecastResponse(BaseModel):
    """Complete computed forecast + inventory + allocation response.

    Matches the structure defined in ``project_context/Final response.txt``.
    Every numerical value is COMPUTED by the system.
    """

    forecast_record: Dict[str, Any]
    inventory_decision: Dict[str, Any]
    allocation_action: Dict[str, Any]
