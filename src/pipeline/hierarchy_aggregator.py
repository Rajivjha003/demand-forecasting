"""Hierarchy Aggregator — Rolls up SKU-level forecasts to higher levels.

Provides three aggregation views:
    1. **Store View**: All SKUs at a given store with store-level totals
    2. **Style View**: One style across all stores + inter-store transfers
    3. **Category View**: Subcategory/category rollups

Usage:
    from src.pipeline.hierarchy_aggregator import HierarchyAggregator
    agg = HierarchyAggregator(config)
    store_view = agg.store_view("STORE-MUM-0042", batch_results)
    style_view = agg.style_view("JNS-DK-001", batch_results)
    cat_view   = agg.category_view("Jeans", batch_results)
"""

from __future__ import annotations

import math
from typing import Any

from src.core.config import MasterConfig
from src.core.logger import get_logger

logger = get_logger("hierarchy")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _sum_horizons(results: list[dict], n_horizons: int) -> dict[int, dict[str, float]]:
    """Sum P10/P50/P90 across results per week number.

    Returns: {week_num: {"p10": total, "p50": total, "p90": total}}
    """
    agg: dict[int, dict[str, float]] = {}
    for r in results:
        for h in r["forecast"]["horizons"]:
            w = h["week"]
            if w not in agg:
                agg[w] = {"p10": 0.0, "p50": 0.0, "p90": 0.0, "week_start": h.get("week_start", "")}
            agg[w]["p10"] += h["p10"]
            agg[w]["p50"] += h["p50"]
            agg[w]["p90"] += h["p90"]
    # Round values
    for w in agg:
        agg[w]["p10"] = round(agg[w]["p10"], 1)
        agg[w]["p50"] = round(agg[w]["p50"], 1)
        agg[w]["p90"] = round(agg[w]["p90"], 1)
    return agg


def _total_demand(results: list[dict], horizons: int | None = None) -> float:
    """Sum P50 demand across all horizons for a set of results."""
    total = 0.0
    for r in results:
        for h in r["forecast"]["horizons"]:
            if horizons and h["week"] > horizons:
                break
            total += h["p50"]
    return round(total, 1)


def _filter_by_store(results: list[dict], store_id: str) -> list[dict]:
    return [r for r in results if r["forecast"]["store_id"] == store_id]


def _filter_by_style(results: list[dict], style_code: str) -> list[dict]:
    return [r for r in results if r["forecast"]["style_code"] == style_code]


def _filter_by_subcategory(results: list[dict], subcategory: str) -> list[dict]:
    return [
        r for r in results
        if r.get("raw_response", {}).get("forecast_record", {}).get("demand_type", {}).get("subcategory", "") == subcategory
        or r.get("_meta", {}).get("subcategory", "") == subcategory
    ]


def _get_meta(r: dict) -> dict:
    """Extract metadata from a result, tolerating different nesting levels."""
    raw = r.get("raw_response", {})
    fr = raw.get("forecast_record", {})
    dt = fr.get("demand_type", {})
    return {
        "sku_id": r["forecast"]["sku_id"],
        "store_id": r["forecast"]["store_id"],
        "style_code": r["forecast"]["style_code"],
        "category": dt.get("category", r.get("_meta", {}).get("category", "")),
        "subcategory": dt.get("subcategory", r.get("_meta", {}).get("subcategory", "")),
    }


# --------------------------------------------------------------------------- #
# Main Aggregator
# --------------------------------------------------------------------------- #


class HierarchyAggregator:
    """Aggregates SKU-level forecasts into store, style, and category views."""

    def __init__(self, config: MasterConfig) -> None:
        self.config = config
        self.horizon_weeks = getattr(
            getattr(config, "forecasting", None), "horizon_weeks", 8
        )
        logger.info("HierarchyAggregator initialised — horizon={}w", self.horizon_weeks)

    # ------------------------------------------------------------------ #
    # 1. Store View
    # ------------------------------------------------------------------ #

    def store_view(self, store_id: str, results: list[dict]) -> dict[str, Any]:
        """All SKUs at a given store with aggregated metrics.

        Args:
            store_id: e.g. "STORE-MUM-0042"
            results: list of individual run_single outputs

        Returns:
            Store-level dashboard dict
        """
        store_results = _filter_by_store(results, store_id)
        if not store_results:
            raise ValueError(f"No results for store: {store_id}")

        total_stock = sum(r["inventory"]["current_stock"] for r in store_results)
        total_transit = sum(r["inventory"]["in_transit"] for r in store_results)
        total_demand = _total_demand(store_results)
        reorders = [r for r in store_results if r["inventory"]["reorder_required"]]
        total_order = sum(r["allocation"]["quantity"] for r in reorders)
        urgent = [r for r in store_results if r["allocation"]["urgency"] == "URGENT"]
        stockout_risk_skus = [
            r["forecast"]["sku_id"] for r in store_results
            if r["risk"]["stockout_risk"] in ("HIGH", "MEDIUM")
        ]

        # Weekly P50 sum
        weekly_sum = sum(
            r["forecast"]["horizons"][0]["p50"] for r in store_results
            if r["forecast"]["horizons"]
        )
        coverage = round(total_stock / weekly_sum, 1) if weekly_sum > 0 else 99.0

        # Group by subcategory
        subcat_groups: dict[str, list[dict]] = {}
        cat_groups: dict[str, list[dict]] = {}
        for r in store_results:
            meta = _get_meta(r)
            sc = meta["subcategory"] or "Unknown"
            cat = meta["category"] or "Unknown"
            subcat_groups.setdefault(sc, []).append(r)
            cat_groups.setdefault(cat, []).append(r)

        by_subcategory = {}
        for sc, sc_results in subcat_groups.items():
            sc_stock = sum(r["inventory"]["current_stock"] for r in sc_results)
            sc_demand = _total_demand(sc_results)
            sc_weekly = sum(
                r["forecast"]["horizons"][0]["p50"] for r in sc_results
                if r["forecast"]["horizons"]
            )
            by_subcategory[sc] = {
                "total_demand_nw": sc_demand,
                "total_stock": sc_stock,
                "coverage_weeks": round(sc_stock / sc_weekly, 1) if sc_weekly > 0 else 99.0,
                "reorder_needed": any(r["inventory"]["reorder_required"] for r in sc_results),
                "sku_count": len(sc_results),
            }

        by_category = {}
        for cat, cat_results in cat_groups.items():
            cat_stock = sum(r["inventory"]["current_stock"] for r in cat_results)
            cat_demand = _total_demand(cat_results)
            cat_weekly = sum(
                r["forecast"]["horizons"][0]["p50"] for r in cat_results
                if r["forecast"]["horizons"]
            )
            by_category[cat] = {
                "total_demand_nw": cat_demand,
                "total_stock": cat_stock,
                "coverage_weeks": round(cat_stock / cat_weekly, 1) if cat_weekly > 0 else 99.0,
                "sku_count": len(cat_results),
            }

        store_name = store_results[0]["forecast"].get("store_name", store_id)

        logger.info(
            "Store view built: {} — {} SKUs, {} reorders, {} units to order",
            store_id, len(store_results), len(reorders), total_order,
        )

        return {
            "store_summary": {
                "store_id": store_id,
                "store_name": store_name,
                "total_skus": len(store_results),
                "forecast_horizon_weeks": self.horizon_weeks,
                "total_forecast_demand": total_demand,
                "total_current_stock": total_stock,
                "total_in_transit": total_transit,
                "reorders_needed": len(reorders),
                "total_order_qty": total_order,
                "urgent_actions": len(urgent),
                "overall_coverage_weeks": coverage,
                "stockout_risk_skus": stockout_risk_skus,
            },
            "by_sku": store_results,
            "by_subcategory": by_subcategory,
            "by_category": by_category,
        }

    # ------------------------------------------------------------------ #
    # 2. Style View (Manufacturing / Buying)
    # ------------------------------------------------------------------ #

    def style_view(self, style_code: str, results: list[dict]) -> dict[str, Any]:
        """One style across all stores with aggregated demand and transfer recommendations.

        Args:
            style_code: e.g. "JNS-DK-001"
            results: list of individual run_single outputs

        Returns:
            Style-level view with per-store breakdown and transfer recs
        """
        style_results = _filter_by_style(results, style_code)
        if not style_results:
            raise ValueError(f"No results for style: {style_code}")

        meta = _get_meta(style_results[0])
        total_stock = sum(r["inventory"]["current_stock"] for r in style_results)
        total_transit = sum(r["inventory"]["in_transit"] for r in style_results)

        # Aggregate horizons across stores
        agg_horizons = _sum_horizons(style_results, self.horizon_weeks)
        total_demand = sum(v["p50"] for v in agg_horizons.values())

        # Determine production signal
        if len(agg_horizons) >= 2:
            weeks = sorted(agg_horizons.keys())
            first_half = sum(agg_horizons[w]["p50"] for w in weeks[:len(weeks)//2])
            second_half = sum(agg_horizons[w]["p50"] for w in weeks[len(weeks)//2:])
            if second_half > first_half * 1.1:
                prod_signal = "INCREASING"
            elif second_half < first_half * 0.9:
                prod_signal = "DECREASING"
            else:
                prod_signal = "STABLE"
        else:
            prod_signal = "STABLE"

        # Inter-store transfer recommendations
        transfers = self._recommend_transfers(style_results)

        logger.info(
            "Style view built: {} — {} stores, demand={}, signal={}",
            style_code, len(style_results), total_demand, prod_signal,
        )

        return {
            "style_summary": {
                "style_code": style_code,
                "sku_id": meta["sku_id"],
                "category": meta["category"],
                "subcategory": meta["subcategory"],
                "total_stores": len(style_results),
                "forecast_horizon_weeks": self.horizon_weeks,
                "aggregate_demand_by_week": {
                    f"week_{w}": {
                        "p10": agg_horizons[w]["p10"],
                        "p50": agg_horizons[w]["p50"],
                        "p90": agg_horizons[w]["p90"],
                    }
                    for w in sorted(agg_horizons.keys())
                },
                "total_demand_all_stores": round(total_demand, 1),
                "total_stock_all_stores": total_stock,
                "total_in_transit": total_transit,
                "production_signal": prod_signal,
            },
            "by_store": [
                {
                    "store_id": r["forecast"]["store_id"],
                    "store_name": r["forecast"].get("store_name", ""),
                    "demand_next_week_p50": r["forecast"]["horizons"][0]["p50"] if r["forecast"]["horizons"] else 0,
                    "current_stock": r["inventory"]["current_stock"],
                    "coverage_weeks": r["inventory"]["coverage_weeks"],
                    "reorder_required": r["inventory"]["reorder_required"],
                    "order_qty": r["allocation"]["quantity"],
                }
                for r in style_results
            ],
            "inter_store_transfers": transfers,
        }

    # ------------------------------------------------------------------ #
    # 3. Category View (Merchandise Planning)
    # ------------------------------------------------------------------ #

    def category_view(
        self,
        results: list[dict],
        subcategory: str | None = None,
        category: str | None = None,
        store_id: str | None = None,
    ) -> dict[str, Any]:
        """Category or subcategory rollup.

        Args:
            results: list of individual run_single outputs
            subcategory: optional filter (e.g. "Jeans")
            category: optional filter (e.g. "Tops")
            store_id: optional store filter
        """
        filtered = results
        if store_id:
            filtered = _filter_by_store(filtered, store_id)

        # Group by category+subcategory
        groups: dict[str, dict[str, list[dict]]] = {}
        for r in filtered:
            meta = _get_meta(r)
            cat = meta["category"] or "Unknown"
            sc = meta["subcategory"] or "Unknown"

            if subcategory and sc != subcategory:
                continue
            if category and cat != category:
                continue

            groups.setdefault(cat, {}).setdefault(sc, []).append(r)

        if not groups:
            raise ValueError(
                f"No results for category={category}, subcategory={subcategory}, store={store_id}"
            )

        category_rollups = {}
        for cat, subcats in groups.items():
            subcat_details = {}
            cat_total_demand = 0.0
            cat_total_stock = 0
            cat_weekly_demand = 0.0

            for sc, sc_results in subcats.items():
                sc_demand = _total_demand(sc_results)
                sc_stock = sum(r["inventory"]["current_stock"] for r in sc_results)
                sc_weekly = sum(
                    r["forecast"]["horizons"][0]["p50"] for r in sc_results
                    if r["forecast"]["horizons"]
                )

                # Trend detection
                agg_h = _sum_horizons(sc_results, self.horizon_weeks)
                weeks = sorted(agg_h.keys())
                if len(weeks) >= 4:
                    first_q = sum(agg_h[w]["p50"] for w in weeks[:len(weeks)//4])
                    last_q = sum(agg_h[w]["p50"] for w in weeks[-len(weeks)//4:])
                    if last_q > first_q * 1.1:
                        trend = "RISING"
                    elif last_q < first_q * 0.9:
                        trend = "FALLING"
                    else:
                        trend = "STABLE"
                else:
                    trend = "STABLE"

                subcat_details[sc] = {
                    "total_skus": len(sc_results),
                    "styles": list({r["forecast"]["style_code"] for r in sc_results}),
                    "total_demand_nw": sc_demand,
                    "total_stock": sc_stock,
                    "coverage_weeks": round(sc_stock / sc_weekly, 1) if sc_weekly > 0 else 99.0,
                    "reorder_needed": any(r["inventory"]["reorder_required"] for r in sc_results),
                    "demand_trend": trend,
                }

                cat_total_demand += sc_demand
                cat_total_stock += sc_stock
                cat_weekly_demand += sc_weekly

            category_rollups[cat] = {
                "total_demand_nw": round(cat_total_demand, 1),
                "total_stock": cat_total_stock,
                "coverage_weeks": round(cat_total_stock / cat_weekly_demand, 1) if cat_weekly_demand > 0 else 99.0,
                "subcategories": subcat_details,
            }

        logger.info(
            "Category view built — {} categories, store={}",
            len(category_rollups), store_id or "ALL",
        )

        return {
            "filter": {
                "category": category,
                "subcategory": subcategory,
                "store_id": store_id,
                "forecast_horizon_weeks": self.horizon_weeks,
            },
            "categories": category_rollups,
        }

    # ------------------------------------------------------------------ #
    # Inter-Store Transfer Engine
    # ------------------------------------------------------------------ #

    def _recommend_transfers(self, style_results: list[dict]) -> list[dict[str, Any]]:
        """Recommend inter-store inventory transfers for a single style.

        Logic:
          1. Find stores with EXCESS stock (coverage > 6 weeks)
          2. Find stores that NEED stock (reorder_required = True)
          3. Transfer excess→deficit, minimising DC dependency

        Args:
            style_results: results for one style across multiple stores

        Returns:
            List of transfer recommendation dicts
        """
        excess_stores = []
        deficit_stores = []

        for r in style_results:
            coverage = r["inventory"]["coverage_weeks"]
            stock = r["inventory"]["current_stock"]
            p50 = r["forecast"]["horizons"][0]["p50"] if r["forecast"]["horizons"] else 1
            safety = r["inventory"]["safety_stock"]

            if coverage > 6.0 and stock > safety * 2:
                # Has more than twice safety stock AND 6+ weeks coverage
                transferable = max(0, stock - int(safety * 1.5))
                if transferable > 0:
                    excess_stores.append({
                        "store_id": r["forecast"]["store_id"],
                        "store_name": r["forecast"].get("store_name", ""),
                        "current_stock": stock,
                        "coverage_weeks": coverage,
                        "transferable_qty": transferable,
                    })

            elif r["inventory"]["reorder_required"]:
                needed = r["allocation"]["quantity"]
                if needed > 0:
                    deficit_stores.append({
                        "store_id": r["forecast"]["store_id"],
                        "store_name": r["forecast"].get("store_name", ""),
                        "current_stock": stock,
                        "coverage_weeks": coverage,
                        "needed_qty": needed,
                    })

        transfers = []
        for deficit in deficit_stores:
            remaining_need = deficit["needed_qty"]

            for excess in excess_stores:
                if remaining_need <= 0:
                    break
                if excess["transferable_qty"] <= 0:
                    continue

                transfer_qty = min(remaining_need, excess["transferable_qty"])
                transfers.append({
                    "from_store": excess["store_id"],
                    "from_store_name": excess["store_name"],
                    "to_store": deficit["store_id"],
                    "to_store_name": deficit["store_name"],
                    "quantity": transfer_qty,
                    "reason": (
                        f"{excess['store_id']} has {excess['coverage_weeks']:.1f}w coverage "
                        f"(excess {excess['transferable_qty']} units), "
                        f"{deficit['store_id']} needs {deficit['needed_qty']} units"
                    ),
                    "saves_dc_order": True,
                })

                excess["transferable_qty"] -= transfer_qty
                remaining_need -= transfer_qty

        if transfers:
            logger.info(
                "Transfer recommendations: {} transfers, {} units moved",
                len(transfers), sum(t["quantity"] for t in transfers),
            )
        else:
            logger.info("No inter-store transfers needed")

        return transfers
