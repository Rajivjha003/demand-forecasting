# Phase 2: Hierarchical Forecasting & Store-Level Dashboards

## Current State (Audit)

### What We Have Now

| Aspect | Current State |
|--------|--------------|
| **Forecast granularity** | 1 SKU × 1 Store at a time |
| **Forecast horizon** | **4 weeks ahead** (T+1 to T+4) |
| **Batch mode** | `POST /weekly-run` runs all 15 combos, but returns flat list |
| **Hierarchy** | Not used — every SKU forecasted independently |
| **Views available** | Only SKU-level per store (no store rollup, no style rollup) |

### Product Hierarchy in Our Data

```
Category (4)
  └── Subcategory (5)
        └── Style Code (5)
              └── SKU (5) — size/color variants
                    └── × Store (3) = 15 combinations
```

| Category | Subcategory | Style Code | SKU |
|----------|-------------|------------|-----|
| Bottoms | Jeans | JNS-DK-001 | SKU-MEN-JEANS-DK-BL-32W30L |
| Footwear | Sneakers | SNK-KID-003 | SKU-KID-SNKR-BLUE-SZ4 |
| Outerwear | Coats | COT-BLK-004 | SKU-WOM-COAT-BLACK-M-L |
| Tops | Formal Shirts | SHT-WH-005 | SKU-MEN-SHIRT-WHITE-M-L |
| Tops | T-shirts | TSH-WH-002 | SKU-WOM-TSHIRT-WHITE-XS-S |

### Forecast Horizon: 4 Weeks

Currently forecasting **4 weeks** ahead with P10/P50/P90 per week:
- **Week 1 (T+1)**: Demand-sensed (EWM alpha blend with recent trend)
- **Week 2 (T+2)**: Demand-sensed (same, with decayed alpha)
- **Week 3 (T+3)**: Raw model output (no sensing)
- **Week 4 (T+4)**: Raw model output (with slight 2% decay per horizon)

> **Q: Is 4 weeks enough?**
> For fashion retail with 7-21 day lead times, **4 weeks is standard**. However, for better planning (factory ordering, container booking), we should have configurable horizon up to **8 or 12 weeks**.

---

## What Phase 2 Delivers

### 1. Store-Level Dashboard View

**New endpoint: `POST /api/v1/forecast/store-view`**

Send just `store_id` → get ALL SKUs at that store with aggregated metrics.

```json
// Request
{ "store_id": "STORE-MUM-0042" }

// Response
{
  "store_summary": {
    "store_id": "STORE-MUM-0042",
    "store_name": "Phoenix Palladium Mumbai",
    "total_skus": 5,
    "total_forecast_demand_4w": 524,
    "total_current_stock": 280,
    "total_in_transit": 250,
    "reorders_needed": 2,
    "total_order_qty": 85,
    "urgent_actions": 0,
    "overall_coverage_weeks": 2.8,
    "stockout_risk_skus": ["SKU-WOM-COAT-BLACK-M-L"]
  },
  "by_sku": [ ... 5 individual forecast results (same schema as /generate) ... ],
  "by_subcategory": {
    "Jeans": { "total_demand_4w": 212, "total_stock": 65, "coverage": 3.1, "reorder_needed": false },
    "Sneakers": { "total_demand_4w": 108, "total_stock": 52, "coverage": 2.4, "reorder_needed": true },
    ...
  },
  "by_category": {
    "Bottoms": { "total_demand_4w": 212, "total_stock": 65, "coverage": 3.1 },
    "Footwear": { "total_demand_4w": 108, "total_stock": 52, "coverage": 2.4 },
    ...
  }
}
```

**Why this matters:** A store manager doesn't look at one SKU at a time. They need a dashboard showing:
- Which SKUs need reorder NOW
- How much total stock to expect from DC this week
- Which categories are at risk

---

### 2. Style-Code Level View (Manufacturing / Buying)

**New endpoint: `POST /api/v1/forecast/style-view`**

Send `style_code` → get aggregated demand across ALL stores.

```json
// Request
{ "style_code": "JNS-DK-001" }

// Response
{
  "style_summary": {
    "style_code": "JNS-DK-001",
    "sku_id": "SKU-MEN-JEANS-DK-BL-32W30L",
    "category": "Bottoms",
    "subcategory": "Jeans",
    "total_stores": 3,
    "aggregate_demand_4w": {
      "week_1": { "p10": 140, "p50": 165, "p90": 195 },
      "week_2": { "p10": 135, "p50": 160, "p90": 190 },
      "week_3": { "p10": 130, "p50": 155, "p90": 185 },
      "week_4": { "p10": 125, "p50": 150, "p90": 180 }
    },
    "total_stock_all_stores": 190,
    "total_in_transit": 300,
    "dc_stock_available": 500,
    "production_signal": "STABLE"
  },
  "by_store": [ ... per-store breakdown ... ]
}
```

**Why this matters:** The **buying team** and **factory planner** don't care about individual stores. They need:
- Total demand for a style across all stores → decides production run size
- Stock position across the network → decides inter-store transfers
- Whether to place a new factory order

---

### 3. Subcategory / Category Level View (Merchandise Planning)

**New endpoint: `POST /api/v1/forecast/category-view`**

```json
// Request
{ "subcategory": "Jeans", "store_id": "STORE-MUM-0042" }  // Optional store_id

// Response — aggregated across all Jeans SKUs
{
  "subcategory_summary": {
    "subcategory": "Jeans",
    "total_skus": 1,
    "total_demand_4w": 212,
    "total_stock": 65,
    "coverage_weeks": 3.1,
    "growth_trend": "RISING"
  },
  "by_style": [ ... per-style breakdown ... ]
}
```

---

### 4. Configurable Forecast Horizon (4 → 8 → 12 weeks)

Update the pipeline to support variable horizons:

```yaml
# config/base.yaml (new field)
forecasting:
  horizon_weeks: 8    # Default: 4 → 8 for better planning
```

---

## Why Hierarchical Views = Better Inventory Management

> **Your instinct is 100% correct.** Here's exactly why:

| Level | Who Uses It | Decision They Make |
|-------|------------|-------------------|
| **SKU × Store** | Store planner | "Ship 22 units of Dark Blue Jeans to Mumbai" |
| **Style × All Stores** | Buyer / Allocator | "Total network needs 630 units of JNS-DK-001 this month" |
| **Subcategory** | Category manager | "Jeans category is growing 8% — increase open-to-buy" |
| **Category** | VP Merchandising | "Tops are declining, shift DC capacity to Bottoms" |

Without hierarchy, you can only see individual SKU-store pairs. With it:
- **Stockout prevention**: If Store Mumbai has excess Jeans but Delhi is short → inter-store transfer instead of DC order
- **Better allocation**: Total style-level demand → more accurate factory orders
- **DC capacity planning**: Category totals → decide how much warehouse space to allocate
- **Open-to-buy budgets**: Subcategory trends → inform buying budgets

---

## Proposed Changes

### New Files

| File | Purpose |
|------|---------|
| `src/pipeline/hierarchy_aggregator.py` [NEW] | Aggregates SKU-level forecasts up to style / subcategory / category |
| `src/api/routes/hierarchy.py` [NEW] | New API endpoints: `/store-view`, `/style-view`, `/category-view` |

### Modified Files

| File | Change |
|------|--------|
| `src/pipeline/inference_pipeline.py` | Support configurable `horizon_weeks` (4→8→12) |
| `src/api/server.py` | Register new hierarchy router |
| `config/base.yaml` | Add `forecasting.horizon_weeks` setting |
| `data/01_raw/store_inventory.csv` | Add `dc_stock` column for network-level visibility |
| `scripts/test_automation.py` | Add tests for new endpoints |
| `readme.md` | Document new endpoints |

---

## Verification Plan

### Automated Tests
- Test `/store-view` returns all 5 SKUs for a given store
- Test aggregated demand = sum of individual SKU demands
- Test `/style-view` aggregates across all 3 stores
- Test `/category-view` groups correctly
- Test configurable horizon (8-week forecast)

### Manual Verification
- Compare store-level totals with sum of individual `/generate` calls
- Verify hierarchy math: subcategory total = sum of style totals

---

## Open Questions

> [!IMPORTANT]
> **Q1:** Should the forecast horizon be increased from **4 weeks** to **8 weeks**? (8 weeks is better for buying decisions, 12 weeks for factory planning)

> [!IMPORTANT]
> **Q2:** Do you want **inter-store transfer** recommendations? (e.g., "Mumbai has 100 excess Jeans, Delhi needs 50 → transfer 50 from Mumbai to Delhi instead of ordering from DC") This is a natural extension of the style-level view.

> [!IMPORTANT]
> **Q3:** Should the hierarchy endpoints be separate (`/store-view`, `/style-view`, `/category-view`) or a single flexible endpoint like `/forecast/aggregate?level=store&id=STORE-MUM-0042`?
