<![CDATA[<div align="center">

# 🏭 Enterprise Demand Forecasting System

**AI-powered demand forecasting, inventory optimization & automated replenishment for retail**

`v1.0.0` · Python 3.12+ · FastAPI · LightGBM · TFT · Polars

---

*Predict how many units each store needs next week — and automatically tell the warehouse to ship them.*

</div>

---

## Table of Contents

- [What This System Does](#what-this-system-does)
- [Quick Start](#quick-start)
- [How It Works — Real-World Cycle](#how-it-works--real-world-cycle)
- [CLI Commands](#cli-commands)
- [API Reference](#api-reference)
  - [POST /forecast/generate](#1-post-apiv1forecastgenerate--the-key-endpoint)
  - [POST /forecast/weekly-run](#2-post-apiv1forecastweekly-run--batch-all-combinations)
  - [POST /forecast/full](#3-post-apiv1forecastfull--what-if-analysis)
  - [POST /forecast/predict](#4-post-apiv1forecastpredict--raw-quantile-inference)
  - [POST /forecast/allocate](#5-post-apiv1forecastallocate--llm-allocation-legacy)
  - [Other Endpoints](#6-other-endpoints)
- [UI Response Schema](#ui-response-schema)
- [Architecture Deep Dive](#architecture-deep-dive)
  - [Demand Classification](#demand-classification)
  - [Model Zoo](#model-zoo)
  - [Demand Sensing Layer](#demand-sensing-layer)
  - [Inventory Optimizer](#inventory-optimizer)
  - [Response Builder](#response-builder)
  - [LLM Integration](#llm-integration)
- [Configuration](#configuration)
- [Data Pipeline](#data-pipeline)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Available SKUs & Stores](#available-skus--stores)
- [Environment Setup](#environment-setup)
- [FAQ](#faq)

---

## What This System Does

A planner at a retail fashion company sends **just two fields**:

```json
{ "sku_id": "SKU-MEN-JEANS-DK-BL-32W30L", "store_id": "STORE-MUM-0042" }
```

The system returns a **complete, computed allocation recommendation**:

> *"Dark Blue Jeans at Phoenix Palladium Mumbai — forecast demand 53 units/week, current stock (65) + in-transit (100) covers 3.1 weeks. No reorder needed. Stock sufficient."*

When stock IS low, it says:

> *"Women's Black Coat at Select CityWalk Delhi — forecast demand 9 units/week, stock critically low (35). Ship 165 units from DC-NORTH-GURGAON immediately."*

**Everything is computed mathematically** — safety stock, reorder points, order quantities, risk levels. The LLM is used only for optional natural-language explanation text.

---

## Quick Start

```bash
# 1. Clone & navigate
cd D:\Forecasting

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the API server
python main.py api

# 5. Generate a forecast (separate terminal)
curl -X POST http://localhost:8000/api/v1/forecast/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"sku_id\": \"SKU-MEN-JEANS-DK-BL-32W30L\", \"store_id\": \"STORE-MUM-0042\"}"

# 6. Run weekly batch for ALL 15 SKU x Store combinations
curl -X POST http://localhost:8000/api/v1/forecast/weekly-run ^
  -H "Content-Type: application/json" ^
  -d "{}"

# 7. Run comprehensive tests
python scripts/test_automation.py --local-only
python scripts/test_automation.py              # includes API tests (server must be running)
```

---

## How It Works — Real-World Cycle

```
 MONTHLY (or on accuracy decay)          WEEKLY (Every Monday)
 ┌──────────────────────────┐            ┌────────────────────────────────────┐
 │  Retrain models          │            │  1. New week's sales data arrives  │
 │                          │            │  2. Load trained .pkl model        │
 │  python main.py train    │            │  3. Run inference → P10/P50/P90   │
 │                          │            │  4. Apply demand sensing (T+1/T+2)│
 │  Saves .pkl artifacts:   │───────────>│  5. Pull store_inventory.csv      │
 │  • lgbm_smooth.pkl       │  model is  │  6. Compute safety stock / reorder│
 │  • lgbm_erratic.pkl      │  reused    │  7. Generate allocation actions   │
 │  • lgbm_intermittent.pkl │  weekly    │  8. Return structured JSON to UI  │
 │  • lgbm_lumpy.pkl        │            │  9. Planner approves → dispatch   │
 └──────────────────────────┘            └────────────────────────────────────┘
```

> **Key insight:** The `.pkl` model is like a trained brain — you **use it** every week, but only **re-educate** it monthly (or when accuracy degrades).

| Frequency | What Happens | Command |
|-----------|-------------|---------|
| **Monthly** | Retrain models on all accumulated sales data | `python main.py train` |
| **Monthly** | Backtest to validate model performance | `python main.py backtest` |
| **Weekly** | Load `.pkl` + run inference on current inventory | `POST /forecast/weekly-run` |
| **On-demand** | Single SKU lookup for a planner | `POST /forecast/generate` |
| **On-demand** | What-if scenario analysis | `POST /forecast/full` |

---

## CLI Commands

All operations are launched through `main.py`:

```bash
python main.py <command> [options]
```

| Command | Description | Example |
|---------|-------------|---------|
| `train` | Train demand forecasting models | `python main.py train` |
| `train` | Train with specific engine | `python main.py train --engine tft` |
| `train` | Force data rebuild from raw CSV | `python main.py train --force-rebuild` |
| `backtest` | Run walk-forward backtesting | `python main.py backtest` |
| `inference` | Run batch inference (CLI mode) | `python main.py inference` |
| `api` | Start the FastAPI server on port 8000 | `python main.py api` |

### Options

| Flag | Description | Default |
|------|-------------|---------|
| `--config-dir` | Path to config directory | `config` |
| `--engine` | ML engine: `lightgbm` or `tft` | `lightgbm` |
| `--force-rebuild` | Force rebuild of parsed data (ignores cache) | `false` |

### Training Examples

```bash
# Train LightGBM models (default, fastest)
python main.py train

# Train Temporal Fusion Transformer (GPU recommended)
python main.py train --engine tft

# Force rebuild of feature data from raw CSV
python main.py train --force-rebuild

# Run walk-forward backtest to validate model accuracy
python main.py backtest
```

---

## API Reference

The API server runs on `http://localhost:8000`. Interactive docs at `http://localhost:8000/api/docs`.

---

### 1. `POST /api/v1/forecast/generate` — THE KEY ENDPOINT

**You send only `sku_id` + `store_id`. The system does everything else.**

This is the main endpoint planners use. The system:
1. Loads the trained model → runs inference → gets P10/P50/P90
2. Reads `store_inventory.csv` → gets current_stock, in_transit
3. Classifies demand type → smooth / erratic / intermittent / lumpy
4. Applies demand sensing → adjusts P50 based on recent trend
5. Computes safety stock, reorder point, order quantity
6. Checks: stock + in_transit vs reorder_point → HOLD or REPLENISH
7. Returns a full structured JSON for the UI

**Request:**

```bash
curl -X POST http://localhost:8000/api/v1/forecast/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"sku_id\": \"SKU-MEN-JEANS-DK-BL-32W30L\", \"store_id\": \"STORE-MUM-0042\"}"
```

**Response (200 OK):**

```json
{
  "forecast": {
    "sku_id": "SKU-MEN-JEANS-DK-BL-32W30L",
    "style_code": "JNS-DK-001",
    "store_id": "STORE-MUM-0042",
    "store_name": "Phoenix Palladium Mumbai",
    "demand_type": "smooth",
    "horizons": [
      { "week": 1, "week_start": "2026-04-13", "p10": 48, "p50": 53, "p90": 62 },
      { "week": 2, "week_start": "2026-04-20", "p10": 47, "p50": 52, "p90": 58 },
      { "week": 3, "week_start": "2026-04-27", "p10": 46, "p50": 47, "p90": 55 },
      { "week": 4, "week_start": "2026-05-04", "p10": 45, "p50": 46, "p90": 52 }
    ]
  },
  "inventory": {
    "current_stock": 65,
    "in_transit": 100,
    "safety_stock": 34,
    "reorder_point": 110,
    "reorder_required": false,
    "coverage_weeks": 3.1,
    "target_stock": 136
  },
  "allocation": {
    "action": "HOLD",
    "quantity": 0,
    "min_quantity": 0,
    "max_quantity": 15,
    "urgency": "LOW",
    "confidence": "HIGH",
    "from_location": "DC-WEST-BHIWANDI",
    "to_store": "STORE-MUM-0042"
  },
  "risk": {
    "stockout_risk": "LOW",
    "overstock_risk": "LOW",
    "demand_trend": "RISING",
    "coverage_weeks": 3.1,
    "sensing_applied": true,
    "spike_detected": false
  },
  "summary": {
    "headline": "No action needed for JNS-DK-001 at Phoenix Palladium Mumbai",
    "detail": "Current stock (65) plus in-transit (100) provides 3.1 weeks of coverage. Forecast demand: 53 units/week.",
    "notification": "JNS-DK-001 at Phoenix Palladium Mumbai: Stock sufficient. Coverage: 3.1 weeks."
  },
  "raw_response": { ... }
}
```

**Error responses:**

| Status | Cause |
|--------|-------|
| `404` | SKU or Store not found in inventory data |
| `500` | Model loading or computation failure |

---

### 2. `POST /api/v1/forecast/weekly-run` — Batch All Combinations

Runs inference for **ALL** SKU × Store combinations. This is the Monday morning batch job.

**Request (all combos):**

```bash
curl -X POST http://localhost:8000/api/v1/forecast/weekly-run ^
  -H "Content-Type: application/json" ^
  -d "{}"
```

**Request (filtered):**

```bash
curl -X POST http://localhost:8000/api/v1/forecast/weekly-run ^
  -H "Content-Type: application/json" ^
  -d "{\"store_ids\": [\"STORE-MUM-0042\"], \"sku_ids\": null}"
```

**Response (200 OK):**

```json
{
  "batch_summary": {
    "run_id": "BATCH-20260406-1435",
    "run_timestamp": "2026-04-06T09:05:35Z",
    "total_combinations": 15,
    "successful": 15,
    "failed": 0,
    "total_reorders": 3,
    "total_units_to_dispatch": 207,
    "urgent_actions": 0,
    "duration_seconds": 3.95
  },
  "results": [ ... 15 individual responses (same schema as /generate) ... ],
  "errors": []
}
```

---

### 3. `POST /api/v1/forecast/full` — What-If Analysis

For planners who want to override system defaults — e.g., simulate a promo, change stock, test a different service level.

**All fields are explicitly provided by the caller.**

```bash
curl -X POST http://localhost:8000/api/v1/forecast/full ^
  -H "Content-Type: application/json" ^
  -d "{
    \"sku_id\": \"SKU-MEN-JEANS-DK-BL-32W30L\",
    \"style_code\": \"JNS-DK-001\",
    \"store_id\": \"STORE-MUM-0042\",
    \"store_name\": \"Phoenix Palladium Mumbai\",
    \"store_tier\": \"Tier1\",
    \"store_region\": \"West\",
    \"week_start_date\": \"2026-04-13\",
    \"fiscal_week\": \"FW2026-15\",
    \"demand_classification\": \"smooth\",
    \"zero_ratio\": 0.08,
    \"cv\": 0.34,
    \"model_route\": \"TFT_primary\",
    \"forecasts\": [{\"week_start\": \"2026-04-13\", \"P10\": 28, \"P50\": 44, \"P90\": 62}],
    \"recent_demand_history\": [38, 42, 45, 43, 47, 40, 44, 46],
    \"current_stock\": 68,
    \"lead_time_days\": 10,
    \"service_level\": 0.95,
    \"demand_std\": 4.2,
    \"stockout_probability\": 0.14,
    \"from_location\": \"DC-WEST-BHIWANDI\"
  }"
```

---

### 4. `POST /api/v1/forecast/predict` — Raw Quantile Inference

Quick P10/P50/P90 prediction using loaded model boosters. Requires trained `.pkl` artifacts.

```json
{
  "observations": [
    {
      "sku_id": "SKU-MEN-JEANS-DK-BL-32W30L",
      "store_id": "STORE-MUM-0042",
      "week_start_date": "2026-04-13",
      "demand_type_classified": "smooth",
      "features": { "week_of_year": 15, "month": 4, ... }
    }
  ]
}
```

---

### 5. `POST /api/v1/forecast/allocate` — LLM Allocation (Legacy)

Calls the Gemini LLM planner agent for a natural-language allocation explanation. This is the legacy endpoint from the original manual workflow.

```json
{
  "context_data": {
    "sku": "JNS-DK-BLUE-001",
    "store": "STORE-MUM-0042",
    "current_stock": 68,
    "predicted_demand_p50": 44,
    "recommended_order": 22
  }
}
```

---

### 6. Other Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/system/health` | `GET` | Health check — returns `{"status": "healthy"}` |
| `/api/v1/jobs/train` | `POST` | Schedule model training job |
| `/api/v1/jobs/backtest` | `POST` | Schedule walk-forward backtest job |
| `/api/docs` | `GET` | Swagger interactive API documentation |
| `/api/redoc` | `GET` | ReDoc API documentation |

---

## UI Response Schema

The `/forecast/generate` response is structured for **direct consumption by frontend dashboards** (React, Next.js, Streamlit, etc.):

| Section | Purpose | Frontend Usage |
|---------|---------|----------------|
| `forecast` | 4-week P10/P50/P90 horizons | Line chart with confidence band |
| `forecast.horizons[].p10/p50/p90` | Quantile bounds per week | Forecast area chart |
| `inventory` | Stock, safety stock, reorder point | Inventory gauge / card |
| `inventory.coverage_weeks` | Weeks of stock remaining | Coverage bar |
| `allocation` | Action + qty + urgency | CTA button with priority badge |
| `allocation.from_location` | Source warehouse | Transfer order UI |
| `risk.stockout_risk` | HIGH / MEDIUM / LOW | Traffic light indicator |
| `risk.overstock_risk` | HIGH / MEDIUM / LOW | Warning badge |
| `risk.demand_trend` | RISING / STABLE / FALLING | Trend arrow icon |
| `summary.headline` | One-line action item | Dashboard card title |
| `summary.detail` | Full explanation paragraph | Expandable detail section |
| `summary.notification` | Push notification text | Toast/alert message |
| `raw_response` | Full detailed computation | Advanced/debug view |

### Allocation Actions

| Action | When | Meaning |
|--------|------|---------|
| `REPLENISH` | stock < reorder_point | Standard reorder needed |
| `BULK_REPLENISH` | order_qty > 2× weekly demand | Large urgency order |
| `HOLD` | stock >= reorder_point | No action needed |

### Urgency Levels

| Urgency | Trigger Condition |
|---------|-------------------|
| `URGENT` | Stock = 0 **OR** coverage < 1 week |
| `NORMAL` | Reorder required, stock > 0 |
| `LOW` | No reorder needed |

### Confidence Levels

| Confidence | Based On |
|------------|----------|
| `HIGH` | Smooth demand (low CV, no zeros) |
| `MEDIUM` | Erratic demand (high CV) |
| `LOW` | Intermittent or lumpy demand |

---

## Architecture Deep Dive

**Core Principle: Compute everything; LLM explains only.**

All numerical values (safety stock, reorder point, order quantity, coverage weeks, risk levels) are calculated by deterministic mathematical formulas. The LLM is used only for the optional `planner_interface.explanation` text field.

```
Sales Data (CSV) + Inventory Data (CSV)
        │
        ▼
┌─────────────────────────┐
│  Demand Type Classifier │ → smooth / erratic / intermittent / lumpy
│  (CV + Zero Ratio)      │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Model Inference        │ → P10 / P50 / P90 (4-week horizon)
│  (LightGBM or TFT)     │ → One model per demand type
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Demand Sensing Layer   │ → Spike guard (z-score)
│  (T+1, T+2 adjustment) │ → EWM alpha blend (trend correction)
│                         │ → Correction cap (±30%)
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Inventory Optimizer    │ → Safety Stock = Z(SL) × σ × √(LT_weeks)
│                         │ → Reorder Point = P50 × LT_weeks + SS
│                         │ → Order Qty = max(0, target - stock - transit)
│                         │ → Dual-Target Bridge = P50 × (1 - stockout_prob)
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Response Builder       │ → Structured JSON for UI
│                         │ → Summary, notification, risk indicators
│                         │ → Full raw_response for audit trail
└─────────────────────────┘
```

---

### Demand Classification

Every SKU×Store series is classified based on statistical properties:

| Type | Condition | Model Used | Alpha |
|------|-----------|------------|-------|
| **Smooth** | CV < 0.5 AND zero_ratio < 0.2 | LightGBM `quantile` | 0.80 |
| **Erratic** | CV ≥ 0.5 AND zero_ratio < 0.2 | LightGBM `quantile` | 0.60 |
| **Intermittent** | CV < 0.5 AND zero_ratio ≥ 0.2 | LightGBM `tweedie` | 0.60 |
| **Lumpy** | CV ≥ 0.5 AND zero_ratio ≥ 0.2 | LightGBM `tweedie` | 0.60 |

- **CV** = Coefficient of Variation (std / mean)
- **Zero Ratio** = fraction of weeks with zero sales
- Thresholds configured in `config/business_rules.yaml`

---

### Model Zoo

#### LightGBM (Primary — Production)

Four separate models, one per demand type. Each trained with demand-type-specific hyperparameters:

```yaml
# config/model.yaml
lightgbm:
  smooth:      # quantile objective, 1000 trees, depth=7, lr=0.05
  erratic:     # quantile objective, 1500 trees, depth=6, lr=0.03
  intermittent: # tweedie objective (power=1.5), 800 trees
  lumpy:       # tweedie objective (power=1.8), 800 trees
```

Trained models saved as:
- `artifacts/models/lgbm_smooth.pkl`
- `artifacts/models/lgbm_erratic.pkl`
- `artifacts/models/lgbm_intermittent.pkl`
- `artifacts/models/lgbm_lumpy.pkl`

#### Temporal Fusion Transformer (TFT — Experimental)

Deep learning transformer model for time series. Uses GPU (NVIDIA RTX 4070 recommended).

```yaml
# config/model.yaml
tft:
  hidden_size: 32
  attention_head_size: 4
  max_encoder_length: 52  # 1 year of weekly data
  max_prediction_length: 4  # 4-week horizon
  max_epochs: 50
  batch_size: 64
```

#### Ensemble (Future)

Meta-learner to combine LightGBM and TFT predictions with champion-challenger testing.

---

### Demand Sensing Layer

Adjusts the raw model forecast based on the most recent sales signal (last week's actual).

**Three guards:**

1. **Spike Guard** — If last week's sales z-score > 2.5 (vs baseline excluding that week), replace it with the median. Prevents a single anomalous week from distorting predictions.

2. **Alpha Blend** — EWM-weighted correction toward the recent trend:
   ```
   sensed_P50 = (1 - alpha) × model_P50 + alpha × last_week_actual
   ```
   Alpha depends on demand type: 0.80 for smooth, 0.60 for volatile.

3. **Correction Cap** — Maximum adjustment capped at ±30% of the original P50. Prevents over-correction.

Applied only to T+1 and T+2 horizons. Configured in `config/business_rules.yaml`:

```yaml
demand_sensing:
  alpha_smooth: 0.80
  alpha_volatile: 0.60
  max_correction_pct: 0.30
  spike_zscore_threshold: 2.5
```

---

### Inventory Optimizer

All formulas are deterministic — no ML, no LLM:

| Metric | Formula |
|--------|---------|
| **Lead Time (weeks)** | `lead_time_days / 7` |
| **Z-score** | `scipy.stats.norm.ppf(service_level)` — e.g. 0.95 → 1.645 |
| **Safety Stock** | `Z × σ_demand × √(LT_weeks)` |
| **Expected Demand During LT** | `P50 × LT_weeks` |
| **Reorder Point** | `Expected_Demand_LT + Safety_Stock` |
| **Target Stock** | `Reorder_Point + (0.5 × P50)` |
| **Recommended Order Qty** | `max(0, Target_Stock - Current_Stock - In_Transit)` if reorder required |
| **Coverage Weeks** | `(Stock + Transit + Order_Qty) / P50` |
| **Dual-Target Bridge** | `P50 × (1 - stockout_probability)` |

**Cost-aware quantile selection** from `business_rules.yaml`:

| Scenario | Quantile Used |
|----------|---------------|
| High margin, peak season | 0.67 (overstock bias) |
| Clearance / end-of-season | 0.33 (understock bias) |
| Replenishment basics | 0.60 |
| Neutral default | 0.50 |

---

### Response Builder

Assembles the full JSON response (`FullForecastResponse`) matching the spec in `project_context/Final response.txt`:

```
forecast_record
├── metadata          (run_id, timestamp, model, horizon)
├── identity          (sku, store, tier, region, fiscal_week)
├── demand_type       (classification, CV, zero_ratio, model_route)
├── forecast          (week_1 → week_4: P10/P50/P90)
├── sensing_adjustment (alpha, pre/post P50, spike_guard, cap)
└── active_context    (promo, festival, season, lifecycle)

inventory_decision
├── inputs            (stock, transit, lead_time, service_level)
├── model_outputs     (P50, stockout_prob, risk_level)
├── dual_target_bridge (formula + calculation)
├── calculations      (safety_stock, reorder_point, coverage)
└── decision          (reorder?, reason, target, order_qty, min/max)

allocation_action
├── action_id, type, from/to locations
├── quantity          (recommended, min, max)
├── post_allocation   (expected_stock, coverage)
├── reconciliation    (MinT method, status)
├── planner_interface (explanation, confidence, override controls)
└── status            (pending_approval)
```

---

### LLM Integration

Uses **Google Gemini** (`gemini-2.0-flash`) via `src/agents/llm_client.py` for **explanation text only**.

- **Planner Agent** (`src/agents/planner_agent.py`): Generates the `planner_interface.explanation` field
- **Diagnostic Agent** (`src/agents/diagnostic_agent.py`): Explains anomalies in demand patterns (future)
- **Credentials**: `service_key.json` (Google Cloud service account)

The LLM never computes numbers. It only explains the computed decisions in plain English.

---

## Configuration

All configuration in `config/` directory (YAML files loaded by Pydantic):

| File | Purpose |
|------|---------|
| `base.yaml` | Project metadata, path definitions, runtime settings |
| `model.yaml` | LightGBM hyperparams (per demand type), TFT config, ensemble settings |
| `business_rules.yaml` | Demand sensing alphas, spike threshold, cost-aware quantiles, cold start blend schedule |
| `features.yaml` | Feature registry: identity columns, targets, forbidden features, TFT covariates |
| `logging.yaml` | Log level, rotation, retention, JSON serialization |

### Key Configuration Patterns

```yaml
# base.yaml — Change data/model paths
paths:
  raw_data: "data/01_raw"
  model_artifacts: "artifacts/models"

# business_rules.yaml — Tune inventory behavior
demand_sensing:
  alpha_smooth: 0.80         # Higher = more aggressive trend correction
  spike_zscore_threshold: 2.5 # Lower = more sensitive to spikes

# model.yaml — Tune model performance
lightgbm:
  smooth:
    n_estimators: 1000        # More trees = slower but potentially more accurate
    learning_rate: 0.05       # Lower = needs more trees but generalizes better
```

---

## Data Pipeline

### Data Layers

```
data/
├── 00_catalog.db              # DuckDB catalog for metadata
├── 01_raw/                    # Raw POS data + inventory snapshot
│   ├── dataset.csv            # 2565 rows, 60+ cols, weekly sales by SKU×Store
│   └── store_inventory.csv    # 15 rows, current stock snapshot
├── 02_cleansed/               # Validated + cleaned data (auto-generated)
├── 03_features/               # Engineered features (auto-generated)
└── 04_inference/              # Inference output cache
```

### Sales Data (`dataset.csv`)

Weekly POS data updated every Monday with the previous week's actuals. Key columns:

| Column | Type | Description |
|--------|------|-------------|
| `sku_id` | string | SKU identifier (e.g., `SKU-MEN-JEANS-DK-BL-32W30L`) |
| `style_code` | string | Short code (e.g., `JNS-DK-001`) |
| `store_id` | string | Store ID (e.g., `STORE-MUM-0042`) |
| `store_name` | string | Human name (e.g., `Phoenix Palladium Mumbai`) |
| `week_start_date` | date | Week start (Monday) |
| `corrected_demand_units` | float | Actual demand corrected for stockouts |
| `observed_sales` | float | Raw sales (may be constrained by stockouts) |
| `stock_on_hand` | int | Inventory at hand |
| `in_transit_units` | int | Units arriving from DC |
| `lead_time_days` | int | DC-to-store lead time |
| `is_on_promotion` | bool | Promo flag |
| ... | ... | 60+ features total (see `config/features.yaml`) |

### Store Inventory (`store_inventory.csv`)

Current inventory snapshot for each SKU×Store. Generated from the latest row in `dataset.csv`.

```bash
# Regenerate from latest sales data
python scripts/_gen_inventory.py
```

In production, this is replaced by a live WMS/ERP API call or database query.

### Feature Registry (`config/features.yaml`)

Features are classified into gated groups to prevent data leakage:

| Group | Purpose | Example |
|-------|---------|---------|
| `identity_columns` | Keys, not features | `sku_id`, `store_id` |
| `target_columns` | What we predict | `corrected_demand_units` |
| `forbidden_from_main` | Blocked from model training (leakage risk) | `stock_on_hand`, `is_stockout` |
| `sensing_only` | Used only for post-forecast adjustment | `recent_sales_trend_ewm3` |
| `categorical_features` | Encoded categoricals for LightGBM | `season_encoded`, `brand_encoded` |
| `static_covariates_tft` | Time-invariant features for TFT | `store_cluster`, `style_emb_0` |
| `known_covariates_tft` | Known future features for TFT | `week_of_year`, `is_on_promotion` |

---

## Testing

### Comprehensive Automation Test (24 tests)

```bash
# All tests (local + API — server must be running)
python scripts/test_automation.py

# Local pipeline only (no server needed)
python scripts/test_automation.py --local-only

# API endpoints only (server must be running)
python scripts/test_automation.py --api-only

# Verbose mode (shows stack traces on failure)
python scripts/test_automation.py --verbose
```

**Test groups:**

| Group | Tests | What It Covers |
|-------|-------|----------------|
| GROUP 1: Data & Config | 4 | Config loads, dataset exists, inventory exists, all combos present |
| GROUP 2: Local Pipeline | 5 | Single inference, JSON serialization, batch 15 combos, edge cases |
| GROUP 3: Schema Validation | 6 | All response sections present with correct fields and types |
| GROUP 4: Business Logic | 3 | Reorder triggers correctly, DC mapping per region, demand type variety |
| GROUP 5: API Endpoints | 6 | /health, /docs, /generate, /weekly-run, error handling, filtered run |

Test report saved to: `artifacts/reports/automation_test_report.json`

### End-to-End Test (22 tests)

```bash
python scripts/master_e2e_test.py
```

Covers config validation, data loading, demand classification, sensing layer, inventory optimizer, response builder, and API endpoints.

---

## Project Structure

```
D:\Forecasting\
│
├── main.py                         # CLI entry point (train | backtest | inference | api)
├── pyproject.toml                  # Project metadata, pytest, ruff, mypy config
├── requirements.txt                # Python dependencies
├── readme.md                       # This file
│
├── config/                         # YAML configuration (Pydantic-validated)
│   ├── base.yaml                   # Project name, version, paths, runtime
│   ├── model.yaml                  # LightGBM (4 variants) + TFT + ensemble
│   ├── business_rules.yaml         # Sensing alpha, spike threshold, cold start
│   ├── features.yaml               # Feature registry (158 lines, gated groups)
│   └── logging.yaml                # Loguru sinks: console + JSON rotation
│
├── data/
│   ├── 01_raw/
│   │   ├── dataset.csv             # Weekly POS sales (2565 rows × 60+ cols)
│   │   └── store_inventory.csv     # Current inventory snapshot (15 combos)
│   ├── 02_cleansed/                # Validated data (auto-generated)
│   ├── 03_features/                # Engineered features (auto-generated)
│   └── 04_inference/               # Inference output cache
│
├── src/
│   ├── api/                        # FastAPI HTTP layer
│   │   ├── server.py               # App factory, CORS, lifespan startup
│   │   ├── schemas.py              # Pydantic request/response models
│   │   └── routes/
│   │       ├── inference.py        # /generate, /weekly-run, /full, /predict, /allocate
│   │       ├── model_jobs.py       # /train, /backtest async job triggers
│   │       └── status.py           # /health system check
│   │
│   ├── core/                       # Foundation layer
│   │   ├── config.py               # MasterConfig Pydantic loader (merges YAML files)
│   │   ├── types.py                # DemandType enum, NamedTuple definitions
│   │   ├── exceptions.py           # PipelineStageError, ConfigError hierarchy
│   │   └── logger.py               # Loguru setup (console + rotating JSON file)
│   │
│   ├── data/                       # Data engineering
│   │   ├── loader.py               # DataLoader: CSV → Polars DataFrame
│   │   ├── validator.py            # DataValidator: null checks, range checks
│   │   ├── splitter.py             # Train/val/test temporal split
│   │   └── column_registry.py      # Column name constants & lookup
│   │
│   ├── engine/                     # Domain logic
│   │   ├── classifier.py           # DemandTypeClassifier (CV + ZR → 4 types)
│   │   ├── cold_start.py           # KNN transfer learning for new SKUs
│   │   ├── demand_correction.py    # Unconstrained demand estimation
│   │   └── feature_engine/         # Feature engineering pipeline
│   │
│   ├── models/                     # ML model implementations
│   │   ├── base.py                 # Abstract base class for forecasters
│   │   ├── lgbm_trainer.py         # LightGBMForecaster (train + predict + save/load)
│   │   ├── tft_trainer.py          # TFT via pytorch-forecasting
│   │   ├── model_router.py         # Routes data to correct model by demand type
│   │   └── ensemble.py             # Ensemble meta-learner (future)
│   │
│   ├── ops/                        # Business operations
│   │   ├── sensing.py              # DemandSensingLayer (spike, blend, cap)
│   │   ├── inventory.py            # InventoryOptimizer (SS, ROP, order qty)
│   │   ├── response_builder.py     # FullResponseBuilder (JSON assembly)
│   │   ├── metrics.py              # WMAPE, MAE, RMSE, bias, coverage
│   │   └── reconciliation.py       # MinT hierarchical reconciliation
│   │
│   ├── pipeline/                   # Orchestrators
│   │   ├── train_pipeline.py       # Training orchestrator (load → validate → train → save)
│   │   ├── inference_pipeline.py   # Weekly inference engine (THE automated pipeline)
│   │   └── backtest.py             # Walk-forward backtesting engine
│   │
│   ├── agents/                     # LLM integration (Gemini)
│   │   ├── llm_client.py           # Google Gemini client (API key + system prompts)
│   │   ├── planner_agent.py        # Allocation explanation generator
│   │   └── diagnostic_agent.py     # Anomaly explanation (future)
│   │
│   └── ui/
│       └── dashboard.py            # Streamlit forecast visualisation dashboard
│
├── scripts/
│   ├── test_automation.py          # Comprehensive E2E test (24 tests, 5 groups)
│   ├── master_e2e_test.py          # Deep E2E test (22 tests, all layers)
│   ├── _gen_inventory.py           # Generate store_inventory.csv from dataset
│   ├── setup_env.sh                # Environment setup script
│   └── weekly_pulse.sh             # Cron job for weekly batch run
│
├── artifacts/
│   ├── models/                     # Trained .pkl model files
│   └── reports/                    # Test reports, backtest results
│
├── logs/                           # Rotating log files (Loguru)
├── checkpoints/                    # TFT training checkpoints
├── project_context/                # Business requirements & specs
│   ├── Final response.txt          # Target JSON response specification
│   ├── Forecasting.txt             # Full business requirements document
│   └── DemandForecasting_*.xlsx    # Feature registry spreadsheet
│
└── tests/                          # pytest unit tests
```

---

## Available SKUs & Stores

### SKUs

| SKU ID | Style Code | Category | Description |
|--------|-----------|----------|-------------|
| `SKU-MEN-JEANS-DK-BL-32W30L` | `JNS-DK-001` | Men's | Dark Blue Jeans 32W×30L |
| `SKU-MEN-SHIRT-WHITE-M-L` | `SHT-WH-005` | Men's | White Formal Shirt M-L |
| `SKU-WOM-TSHIRT-WHITE-XS-S` | `TSH-WH-002` | Women's | White T-Shirt XS-S |
| `SKU-WOM-COAT-BLACK-M-L` | `COT-BLK-004` | Women's | Black Coat M-L (lumpy demand) |
| `SKU-KID-SNKR-BLUE-SZ4` | `SNK-KID-003` | Kids | Blue Sneakers Size 4 |

### Stores

| Store ID | Name | Tier | Region | DC |
|----------|------|------|--------|-----|
| `STORE-MUM-0042` | Phoenix Palladium Mumbai | Tier1 | West | DC-WEST-BHIWANDI |
| `STORE-DEL-0018` | Select CityWalk Delhi | Tier1 | North | DC-NORTH-GURGAON |
| `STORE-PUN-0031` | Phoenix MarketCity Pune | Tier2 | West | DC-WEST-BHIWANDI |

### Distribution Centres

| Region | DC Location |
|--------|-------------|
| West | DC-WEST-BHIWANDI |
| North | DC-NORTH-GURGAON |
| South | DC-SOUTH-CHENNAI |
| East | DC-EAST-KOLKATA |

---

## Environment Setup

### Prerequisites

- **Python**: 3.12+
- **GPU** (optional): NVIDIA RTX 4070+ for TFT training (CUDA 12.x)
- **OS**: Windows 10/11 or Linux

### Installation

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# Install all dependencies
pip install -r requirements.txt

# Verify installation
python -c "import polars, lightgbm, fastapi; print('All dependencies OK')"
```

### Dependencies

| Category | Packages |
|----------|----------|
| Data & Performance | `polars`, `duckdb`, `numpy<2.0`, `pyarrow` |
| Machine Learning | `lightgbm`, `torch`, `pytorch-forecasting`, `scikit-learn`, `statsmodels` |
| Orchestration | `pydantic>=2.0`, `pyyaml` |
| Logging | `loguru`, `tqdm`, `joblib` |
| Explainability | `shap` |
| API | `fastapi>=0.111`, `uvicorn[standard]>=0.30` |
| Web UI | `streamlit`, `plotly`, `requests` |
| Testing | `pytest`, `pytest-cov`, `ruff` |

### Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `CONFIG_DIR` | Override config directory path | `config` |
| `GOOGLE_API_KEY` | Gemini LLM API key (for `/allocate` endpoint) | — |

---

## FAQ

### How do I add a new SKU or store?

1. Add the new SKU×Store rows to `data/01_raw/dataset.csv` with at least 8 weeks of history
2. Run `python scripts/_gen_inventory.py` to regenerate the inventory snapshot
3. Retrain: `python main.py train`
4. The new combo will automatically appear in `/weekly-run` results

### How do I change the service level?

Edit the `service_level` parameter in the `/forecast/full` request, or modify the default in `src/ops/inventory.py`. Default is 0.95 (95th percentile).

### What happens when a model artifact is missing?

The inference pipeline falls back to a **statistical baseline** (weighted average of recent demand with trend extrapolation). This ensures the system never fails to produce a forecast — it just won't be as accurate.

### How do I schedule the weekly batch?

```bash
# Windows Task Scheduler — run every Monday at 6:00 AM
schtasks /create /tn "Weekly Forecast" /tr "curl -X POST http://localhost:8000/api/v1/forecast/weekly-run" /sc weekly /d MON /st 06:00

# Linux cron
0 6 * * 1 curl -s -X POST http://localhost:8000/api/v1/forecast/weekly-run > /dev/null
```

### How do I connect to a live database instead of CSV?

Replace the `_load_inventory()` and `_load_sales_data()` methods in `src/pipeline/inference_pipeline.py` with your database queries (PostgreSQL, Snowflake, etc.). The rest of the pipeline doesn't care where the data comes from.

### How do I see what the model thinks is important?

Run SHAP analysis after training:

```python
import shap
model = LightGBMForecaster(demand_type=DemandType.SMOOTH)
model.load("artifacts/models/lgbm_smooth.pkl")
explainer = shap.TreeExplainer(model.booster)
```

### How do I launch the Streamlit dashboard?

```bash
streamlit run src/ui/dashboard.py
```

---

<div align="center">

**Built for enterprise retail demand planning.**

*Compute everything. LLM explains only.*

</div>
]]>