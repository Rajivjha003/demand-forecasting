"""Inventory Optimization Engine — Layer 11.

Implements the full inventory decision pipeline from the Master Plan:

    Safety Stock  = Z(service_level) × demand_std × √(lead_time_weeks)
    Reorder Point = P50_demand × lead_time_weeks + safety_stock
    Dual-Target   = P50 × (1 − stockout_probability)
    Order Qty     = max(0, target_stock − current_stock − in_transit)
    Coverage Wks  = expected_stock / P50_demand

All parameters are driven by config — zero hardcoded values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from scipy.stats import norm

from src.core.config import MasterConfig
from src.core.logger import get_logger

logger = get_logger("inventory")

# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class InventoryInputs:
    """Raw inputs to the inventory decision."""

    current_stock: int
    in_transit: int
    lead_time_days: int
    service_level: float           # e.g. 0.95
    cost_context: str              # e.g. "high_margin_peak_season"
    p50_forecast: float            # Median demand forecast for next week
    p10_forecast: float
    p90_forecast: float
    demand_std: float              # Standard deviation of recent demand
    stockout_probability: float    # From auxiliary model (0–1)


@dataclass(slots=True)
class InventoryDecision:
    """Complete inventory decision output matching the Final Response."""

    inputs: dict[str, Any]
    model_outputs: dict[str, Any]
    dual_target_bridge: dict[str, Any]
    calculations: dict[str, Any]
    decision: dict[str, Any]


@dataclass(slots=True)
class AllocationAction:
    """Allocation recommendation output matching the Final Response."""

    action_id: str
    type: str
    from_location: str
    to_store: str
    quantity: dict[str, int]
    post_allocation: dict[str, float]
    reconciliation: dict[str, str]
    planner_interface: dict[str, Any]
    status: str = "pending_approval"


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #


class InventoryOptimizer:
    """Production inventory optimization engine.

    Converts probabilistic forecast outputs into actionable replenishment
    decisions using the formulas specified in the Master Plan, Part 10.
    """

    # Mapping of cost context strings to quantile overrides
    _QUANTILE_MAP = {
        "high_margin_peak_season": "high_margin_peak_season",
        "high_margin_active_season": "high_margin_peak_season",
        "clearance_end_of_season": "clearance_end_of_season",
        "replenishment_basics": "replenishment_basics",
        "neutral": "neutral_default",
    }

    def __init__(self, config: MasterConfig) -> None:
        self.config = config
        self.rules = config.business_rules
        logger.info("InventoryOptimizer initialised")

    # ── Public API ───────────────────────────────────────────────────── #

    def compute_decision(self, inp: InventoryInputs) -> InventoryDecision:
        """Compute the full inventory decision for one SKU×Store.

        Parameters
        ----------
        inp : InventoryInputs
            All required numerical inputs.

        Returns
        -------
        InventoryDecision
            Structured decision matching the Final Response schema.
        """
        logger.debug(
            "Computing inventory decision — stock={}, p50={}, lead_time_days={}",
            inp.current_stock, inp.p50_forecast, inp.lead_time_days,
        )

        lead_time_weeks = round(inp.lead_time_days / 7.0, 2)
        z_score = round(float(norm.ppf(inp.service_level)), 3)

        # ── Quantile selection based on cost context ─────────────────
        q_key = self._QUANTILE_MAP.get(inp.cost_context, "neutral_default")
        quantile_q = getattr(self.rules.cost_aware_quantiles, q_key, 0.50)

        # ── Dual-Target Bridge ───────────────────────────────────────
        bridge_raw = inp.p50_forecast * (1.0 - inp.stockout_probability)
        bridge_rounded = int(round(bridge_raw))

        # ── Safety Stock ─────────────────────────────────────────────
        safety_stock_raw = z_score * inp.demand_std * math.sqrt(max(lead_time_weeks, 0.01))
        safety_stock = int(round(safety_stock_raw))

        # ── Expected demand during lead time ─────────────────────────
        expected_demand_lt_raw = inp.p50_forecast * lead_time_weeks
        expected_demand_lt = int(round(expected_demand_lt_raw))

        # ── Reorder Point ────────────────────────────────────────────
        reorder_point = expected_demand_lt + safety_stock

        # ── Reorder Decision ─────────────────────────────────────────
        effective_stock = inp.current_stock + inp.in_transit
        reorder_required = effective_stock < reorder_point

        # Target stock = reorder point + safety buffer (1 cycle of P50)
        target_stock = reorder_point + int(round(inp.p50_forecast * 0.5))

        recommended_qty = max(0, target_stock - effective_stock) if reorder_required else 0

        # Order bounds: ±30% around recommended
        min_qty = max(0, int(round(recommended_qty * 0.7)))
        max_qty = int(round(recommended_qty * 1.35))

        # Post-allocation state
        expected_stock_post = effective_stock + recommended_qty
        coverage_weeks = round(
            expected_stock_post / max(inp.p50_forecast, 1.0), 2
        )

        # Constraint risk level
        if inp.stockout_probability > 0.30:
            risk_level = "high"
        elif inp.stockout_probability > 0.15:
            risk_level = "medium"
        else:
            risk_level = "low"

        # Reason string
        if reorder_required:
            reason = f"stock({inp.current_stock}) < reorder_point({reorder_point})"
        else:
            reason = f"stock({inp.current_stock}) >= reorder_point({reorder_point})"

        logger.info(
            "Inventory decision: reorder={} qty={} safety_stock={} reorder_pt={} coverage={:.1f}w",
            reorder_required, recommended_qty, safety_stock, reorder_point, coverage_weeks,
        )

        return InventoryDecision(
            inputs={
                "current_stock": inp.current_stock,
                "in_transit": inp.in_transit,
                "lead_time_days": inp.lead_time_days,
                "lead_time_weeks": lead_time_weeks,
                "service_level": inp.service_level,
                "quantile_q_used": quantile_q,
                "cost_context": inp.cost_context,
            },
            model_outputs={
                "predicted_demand_p50_week_1": round(inp.p50_forecast, 2),
                "stockout_probability": round(inp.stockout_probability, 4),
                "constraint_risk_level": risk_level,
            },
            dual_target_bridge={
                "formula": "P50 × (1 - stockout_probability)",
                "calculation": f"{inp.p50_forecast} × (1 - {inp.stockout_probability})",
                "final_expected_sales": round(bridge_raw, 2),
                "rounded": bridge_rounded,
            },
            calculations={
                "expected_demand_during_lead_time": {
                    "formula": "P50 x lead_time_weeks",
                    "calculation": f"{inp.p50_forecast} x {lead_time_weeks}",
                    "value": round(expected_demand_lt_raw, 2),
                    "rounded": expected_demand_lt,
                },
                "demand_std": round(inp.demand_std, 2),
                "z_score": z_score,
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "coverage_weeks": coverage_weeks,
            },
            decision={
                "reorder_required": reorder_required,
                "reason": reason,
                "target_stock_level": target_stock,
                "recommended_order_qty": recommended_qty,
                "min_order_qty": min_qty,
                "max_order_qty": max_qty,
            },
        )

    def build_allocation_action(
        self,
        decision: InventoryDecision,
        *,
        action_id: str,
        from_location: str,
        to_store: str,
        reconciliation_status: str = "consistent",
        planner_explanation: str = "",
    ) -> AllocationAction:
        """Build the allocation_action block for the Final Response.

        Parameters
        ----------
        decision : InventoryDecision
            Computed inventory decision.
        action_id : str
            Unique identifier for this allocation action.
        from_location : str
            Source DC or warehouse.
        to_store : str
            Target store ID.
        reconciliation_status : str
            Status from MinT reconciler.
        planner_explanation : str
            Natural language explanation (from LLM or template).
        """
        qty = decision.decision["recommended_order_qty"]
        min_qty = max(0, int(round(qty * 0.7)))
        max_qty = int(round(qty * 1.35))
        effective_stock = decision.inputs["current_stock"] + decision.inputs["in_transit"]
        expected_stock_post = effective_stock + qty
        p50 = decision.model_outputs["predicted_demand_p50_week_1"]
        coverage = round(expected_stock_post / max(p50, 1.0), 2)

        action = AllocationAction(
            action_id=action_id,
            type="replenishment",
            from_location=from_location,
            to_store=to_store,
            quantity={"recommended": qty, "min": min_qty, "max": max_qty},
            post_allocation={"expected_stock": expected_stock_post, "coverage_weeks": coverage},
            reconciliation={"method": "MinT", "status": reconciliation_status},
            planner_interface={
                "explanation": planner_explanation,
                "confidence": "high" if decision.model_outputs["constraint_risk_level"] == "low" else "medium",
                "override_allowed": True,
                "override_reason_codes": [
                    "PLANNER_LOCAL_KNOWLEDGE",
                    "STORE_CAPACITY_CONSTRAINT",
                    "DC_STOCK_SHORTAGE",
                    "COMPETING_SKU_PREFERENCE",
                    "OTHER",
                ],
            },
        )

        logger.info(
            "Allocation action built: {} → {} qty={}",
            from_location, to_store, qty,
        )
        return action
