"""Full Response Builder — The Core Business Output.

Orchestrates all system layers to produce the complete Final Response JSON
structure that matches the target in ``project_context/Final response.txt``:

    forecast_record → model predictions + sensing adjustments + context
    inventory_decision → safety stock + reorder point + order qty
    allocation_action → replenishment recommendation + planner interface

KEY PRINCIPLE: All numerical values are COMPUTED by the system.
The LLM is used ONLY for the natural language explanation text.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from src.core.config import MasterConfig
from src.core.logger import get_logger
from src.ops.inventory import AllocationAction, InventoryDecision, InventoryInputs, InventoryOptimizer
from src.ops.sensing import DemandSensingLayer, SensingResult

logger = get_logger("response_builder")


class FullResponseBuilder:
    """Builds the complete Final Response from computed model outputs.

    This is the central orchestrator that ensures every value in the
    response is computed, not fabricated. The LLM contributes only the
    ``planner_interface.explanation`` field.
    """

    def __init__(self, config: MasterConfig) -> None:
        self.config = config
        self.inventory_engine = InventoryOptimizer(config)
        self.sensing_layer = DemandSensingLayer(config)
        logger.info("FullResponseBuilder initialised")

    def build(
        self,
        *,
        # Identity
        sku_id: str,
        style_code: str,
        store_id: str,
        store_name: str,
        store_tier: str,
        store_region: str,
        week_start_date: str,
        fiscal_week: str,
        # Demand classification
        demand_classification: str,
        zero_ratio: float,
        cv: float,
        model_route: str,
        # Model predictions (multi-horizon)
        forecasts: list[dict[str, Any]],
        # Sensing inputs
        recent_demand_history: list[float],
        is_on_promotion: bool = False,
        # Inventory inputs
        current_stock: int = 0,
        in_transit: int = 0,
        lead_time_days: int = 10,
        service_level: float = 0.95,
        cost_context: str = "neutral",
        stockout_probability: float = 0.10,
        demand_std: float = 5.0,
        # Active context
        discount_pct: float = 0.0,
        is_festival_week: bool = False,
        days_before_holiday: int = 0,
        is_sale_event: bool = False,
        season: str = "Summer",
        weeks_since_launch: int = 0,
        life_cycle_stage: str = "Maturity",
        sell_through_rate: float = 0.0,
        # Allocation
        from_location: str = "DC-CENTRAL",
        # LLM explanation (pre-generated or empty)
        planner_explanation: str = "",
        # Run metadata
        model_name: str = "TFT_LightGBM_ensemble",
        ensemble_weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Build the complete Final Response JSON.

        Returns
        -------
        dict
            Full response matching the ``Final response.txt`` schema:
            ``forecast_record``, ``inventory_decision``, ``allocation_action``.
        """
        logger.info("Building full response for {} @ {} …", sku_id, store_id)

        if ensemble_weights is None:
            ensemble_weights = {"TFT": 0.65, "LightGBM": 0.35}

        # ── Generate run ID ──────────────────────────────────────────
        run_date = datetime.utcnow().strftime("%Y%m%d")
        run_hash = hashlib.md5(f"{sku_id}{store_id}{run_date}".encode()).hexdigest()[:3]
        run_id = f"RUN-{run_date}-{run_hash.upper()}"

        # ── Apply demand sensing to T+1 and T+2 ─────────────────────
        sensing_results: list[SensingResult] = []
        adjusted_forecasts = []

        for i, fc in enumerate(forecasts):
            horizon = i + 1
            p50 = fc.get("P50", 0)
            sensing = self.sensing_layer.sense_single(
                model_p50=p50,
                recent_demand_history=recent_demand_history,
                is_on_promotion=is_on_promotion,
                demand_cv=cv,
                horizon=horizon,
            )
            sensing_results.append(sensing)

            adj_fc = {
                "week_start": fc.get("week_start", ""),
                "P10": fc.get("P10", 0),
                "P50": round(sensing.post_sensing_p50) if sensing.applied else fc.get("P50", 0),
                "P90": fc.get("P90", 0),
            }
            adjusted_forecasts.append(adj_fc)

        # Build sensing adjustment block
        first_sensing = sensing_results[0] if sensing_results else None
        adjusted_horizons = [
            f"week_{i+1}" for i, s in enumerate(sensing_results) if s.applied
        ]

        sensing_block = {
            "applied": any(s.applied for s in sensing_results),
            "alpha": first_sensing.alpha if first_sensing else 1.0,
            "adjusted_horizons": adjusted_horizons,
            "pre_sensing_p50_week_1": first_sensing.pre_sensing_p50 if first_sensing else 0,
            "post_sensing_p50_week_1": first_sensing.post_sensing_p50 if first_sensing else 0,
            "note": first_sensing.note if first_sensing else "no sensing applied",
            "spike_guard_triggered": first_sensing.spike_guard_triggered if first_sensing else False,
            "correction_within_bound": first_sensing.correction_within_bound if first_sensing else True,
        }

        # ── Build forecast record ────────────────────────────────────
        forecast_weeks = {}
        for i, fc in enumerate(adjusted_forecasts):
            forecast_weeks[f"week_{i+1}"] = fc

        # Use the sensed P50 for week 1 as the primary demand signal
        p50_week1 = adjusted_forecasts[0]["P50"] if adjusted_forecasts else 0
        p10_week1 = adjusted_forecasts[0]["P10"] if adjusted_forecasts else 0
        p90_week1 = adjusted_forecasts[0]["P90"] if adjusted_forecasts else 0

        # ── Compute inventory decision ───────────────────────────────
        inv_inputs = InventoryInputs(
            current_stock=current_stock,
            in_transit=in_transit,
            lead_time_days=lead_time_days,
            service_level=service_level,
            cost_context=cost_context,
            p50_forecast=p50_week1,
            p10_forecast=p10_week1,
            p90_forecast=p90_week1,
            demand_std=demand_std,
            stockout_probability=stockout_probability,
        )

        inv_decision = self.inventory_engine.compute_decision(inv_inputs)

        # ── Build allocation action ──────────────────────────────────
        date_str = datetime.utcnow().strftime("%Y%m%d")
        store_short = store_id.replace("STORE-", "").replace("-", "")
        style_short = style_code.replace("-", "")[:10]
        action_id = f"ALLOC-{date_str}-{store_short}-{style_short}"

        # Generate default explanation if none provided
        if not planner_explanation:
            qty = inv_decision.decision["recommended_order_qty"]
            reorder = inv_decision.decision["reorder_required"]
            planner_explanation = self._generate_default_explanation(
                style_code=style_code,
                store_name=store_name,
                p50=p50_week1,
                demand_classification=demand_classification,
                life_cycle_stage=life_cycle_stage,
                current_stock=current_stock,
                reorder_point=inv_decision.calculations["reorder_point"],
                qty=qty,
                reorder_required=reorder,
                target_stock=inv_decision.decision["target_stock_level"],
            )

        allocation = self.inventory_engine.build_allocation_action(
            inv_decision,
            action_id=action_id,
            from_location=from_location,
            to_store=store_id,
            planner_explanation=planner_explanation,
        )

        # ── Assemble complete response ───────────────────────────────
        response = {
            "forecast_record": {
                "metadata": {
                    "forecast_run_id": run_id,
                    "forecast_generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "model": model_name,
                    "ensemble_weights": ensemble_weights,
                    "horizon_weeks": len(forecasts),
                },
                "identity": {
                    "sku_id": sku_id,
                    "style_code": style_code,
                    "store_id": store_id,
                    "store_name": store_name,
                    "store_tier": store_tier,
                    "store_region": store_region,
                    "week_start_date": week_start_date,
                    "fiscal_week": fiscal_week,
                },
                "demand_type": {
                    "classification": demand_classification,
                    "zero_ratio": zero_ratio,
                    "cv": cv,
                    "model_route": model_route,
                },
                "forecast": forecast_weeks,
                "sensing_adjustment": sensing_block,
                "active_context": {
                    "is_on_promotion": is_on_promotion,
                    "discount_pct": discount_pct,
                    "is_festival_week": is_festival_week,
                    "days_before_holiday": days_before_holiday,
                    "is_sale_event": is_sale_event,
                    "season": season,
                    "weeks_since_launch": weeks_since_launch,
                    "life_cycle_stage": life_cycle_stage,
                    "sell_through_rate": sell_through_rate,
                },
            },
            "inventory_decision": {
                "inputs": inv_decision.inputs,
                "model_outputs": inv_decision.model_outputs,
                "dual_target_bridge": inv_decision.dual_target_bridge,
                "calculations": inv_decision.calculations,
                "decision": inv_decision.decision,
            },
            "allocation_action": {
                "action_id": allocation.action_id,
                "type": allocation.type,
                "from_location": allocation.from_location,
                "to_store": allocation.to_store,
                "quantity": allocation.quantity,
                "post_allocation": allocation.post_allocation,
                "reconciliation": allocation.reconciliation,
                "planner_interface": allocation.planner_interface,
                "status": allocation.status,
            },
        }

        logger.info(
            "Full response built — run_id={}, reorder={}, qty={}",
            run_id,
            inv_decision.decision["reorder_required"],
            inv_decision.decision["recommended_order_qty"],
        )

        return self._sanitize(response)

    @staticmethod
    def _sanitize(obj):
        """Convert numpy types to native Python for JSON serialization."""
        if isinstance(obj, dict):
            return {k: FullResponseBuilder._sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [FullResponseBuilder._sanitize(item) for item in obj]
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    # ── Default explanation generator ────────────────────────────────── #

    @staticmethod
    def _generate_default_explanation(
        *,
        style_code: str,
        store_name: str,
        p50: float,
        demand_classification: str,
        life_cycle_stage: str,
        current_stock: int,
        reorder_point: int,
        qty: int,
        reorder_required: bool,
        target_stock: int,
    ) -> str:
        """Generate a human-readable allocation explanation without LLM."""
        phase_map = {
            "Maturity": "stable demand phase",
            "Growth": "growing demand phase",
            "Launch": "launch phase",
            "Decline": "declining demand phase",
        }
        phase_desc = phase_map.get(life_cycle_stage, "current demand phase")

        if reorder_required:
            return (
                f"This style is in a {phase_desc} at {store_name}. "
                f"The model forecasts {int(p50)} units next week at median demand "
                f"(classified as {demand_classification}). "
                f"Current stock ({current_stock}) is below the reorder point ({reorder_point}), "
                f"so {qty} units are recommended to restore stock to the target level "
                f"({target_stock}) and maintain adequate coverage."
            )
        else:
            return (
                f"This style is in a {phase_desc} at {store_name}. "
                f"The model forecasts {int(p50)} units next week at median demand. "
                f"Current stock ({current_stock}) is above the reorder point ({reorder_point}). "
                f"No replenishment needed at this time."
            )
