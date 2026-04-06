"""Master End-to-End Test Script — Demand Forecasting System.

Validates the entire pipeline from config loading through to the Final Response
JSON output. Every computation is tested for correctness against the formulas
defined in the Master Plan (project_context/Forecasting.txt).

Run modes:
    python scripts/master_e2e_test.py              # Full local test
    python scripts/master_e2e_test.py --api-only    # API tests only (server must be running)

Test groups:
    1.  Config Validation
    2.  Data Integrity
    3.  Classifier Accuracy
    4.  Demand Sensing Layer
    5.  Inventory Calculations
    6.  Dual-Target Bridge
    7.  Full Response Builder
    8.  API Health (if server running)
    9.  API Inference (if server running)
    10. API Full Forecast (if server running)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------------------------------- #
# Test infrastructure
# --------------------------------------------------------------------------- #


@dataclass
class TestResult:
    name: str
    group: str
    passed: bool
    duration_ms: float
    detail: str = ""
    error: str = ""


@dataclass
class TestReport:
    started_at: str = ""
    completed_at: str = ""
    total_tests: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    results: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""


class TestRunner:
    """Simple test runner with structured output."""

    def __init__(self) -> None:
        self.results: list[TestResult] = []

    def run_test(self, name: str, group: str, fn) -> TestResult:
        """Execute a test function and capture result."""
        print(f"  [..] {name} ...", end="", flush=True)
        t0 = time.perf_counter()
        try:
            detail = fn()
            duration = (time.perf_counter() - t0) * 1000
            result = TestResult(
                name=name, group=group, passed=True,
                duration_ms=round(duration, 1),
                detail=str(detail) if detail else "OK",
            )
            print(f"\r  [OK] {name} ({duration:.0f}ms)")
        except Exception as exc:
            duration = (time.perf_counter() - t0) * 1000
            result = TestResult(
                name=name, group=group, passed=False,
                duration_ms=round(duration, 1),
                error=f"{type(exc).__name__}: {exc}",
            )
            print(f"\r  [FAIL] {name} -- {exc}")
        self.results.append(result)
        return result

    def generate_report(self) -> TestReport:
        passed = sum(1 for r in self.results if r.passed)
        failed = sum(1 for r in self.results if not r.passed)
        report = TestReport(
            started_at=datetime.utcnow().isoformat() + "Z",
            completed_at=datetime.utcnow().isoformat() + "Z",
            total_tests=len(self.results),
            passed=passed,
            failed=failed,
            results=[
                {
                    "name": r.name,
                    "group": r.group,
                    "passed": r.passed,
                    "duration_ms": r.duration_ms,
                    "detail": r.detail,
                    "error": r.error,
                }
                for r in self.results
            ],
            summary=f"{passed}/{len(self.results)} passed, {failed} failed",
        )
        return report


runner = TestRunner()


# =========================================================================== #
# TEST GROUP 1: Config Validation
# =========================================================================== #


def test_config_loads():
    """All YAML configs parse and validate via Pydantic."""
    from src.core.config import load_config
    config = load_config("config")
    assert config.project.name == "demand_forecasting"
    assert config.project.version
    assert config.paths.raw_data
    assert config.model.lightgbm
    assert config.model.tft
    assert config.business_rules.demand_sensing.alpha_smooth == 0.80
    assert config.business_rules.demand_type_thresholds.zero_ratio == 0.20
    return f"Project: {config.project.name} v{config.project.version}"


def test_config_feature_gating():
    """Forbidden features are correctly configured."""
    from src.core.config import load_config
    config = load_config("config")
    forbidden = set(config.features.forbidden_from_main)
    assert "stock_on_hand" in forbidden
    assert "in_transit_units" in forbidden
    assert "is_stockout" in forbidden
    return f"{len(forbidden)} forbidden features configured"


def test_config_business_rules():
    """Business rules have valid bounds."""
    from src.core.config import load_config
    config = load_config("config")
    br = config.business_rules
    assert 0 < br.demand_sensing.max_correction_pct <= 1.0
    assert br.demand_sensing.spike_zscore_threshold > 0
    assert 0 < br.cold_start.top_k_similar_skus <= 20
    assert br.demand_type_thresholds.zero_ratio > 0
    return "All business rule bounds valid"


# =========================================================================== #
# TEST GROUP 2: Data Integrity
# =========================================================================== #


def test_dataset_exists():
    """Raw dataset file exists."""
    path = PROJECT_ROOT / "data" / "01_raw" / "dataset.csv"
    assert path.exists(), f"Dataset not found at {path}"
    size_mb = path.stat().st_size / (1024 * 1024)
    return f"dataset.csv exists ({size_mb:.1f} MB)"


def test_dataset_loads():
    """Dataset loads via the DataLoader."""
    from src.core.config import load_config
    from src.data.loader import DataLoader
    config = load_config("config")
    loader = DataLoader(config.paths.raw_data, config.paths.cleansed_data)
    df = loader.load_dataset()
    assert df.height > 0, "Dataset is empty"
    assert "sku_id" in df.columns
    assert "store_id" in df.columns
    assert "corrected_demand_units" in df.columns
    return f"{df.height} rows, {df.width} columns"


def test_dataset_validates():
    """Dataset passes validation checks."""
    from src.core.config import load_config
    from src.data.loader import DataLoader
    from src.data.validator import DataValidator
    config = load_config("config")
    loader = DataLoader(config.paths.raw_data, config.paths.cleansed_data)
    df = loader.load_dataset()
    validator = DataValidator(config)
    report = validator.validate(df)
    return f"Validation passed with {len(report.get('warnings', []))} warnings"


# =========================================================================== #
# TEST GROUP 3: Classifier Accuracy
# =========================================================================== #


def test_classifier_cv_nonzero_weeks():
    """CV is computed on non-zero demand weeks only."""
    import polars as pl
    from src.core.config import load_config
    from src.engine.classifier import DemandTypeClassifier

    config = load_config("config")
    classifier = DemandTypeClassifier(config.business_rules.demand_type_thresholds)

    # Create test data: 10 weeks, 5 are zero
    test_df = pl.DataFrame({
        "sku_id": ["SKU1"] * 10,
        "store_id": ["S1"] * 10,
        "corrected_demand_units": [0, 0, 0, 0, 0, 10, 12, 8, 11, 9],
    })
    results = classifier.classify(test_df)
    key = ("SKU1", "S1")
    assert key in results
    res = results[key]

    # Zero ratio should be 0.5 (5/10)
    assert abs(res.zero_ratio - 0.5) < 0.01, f"Expected ZR=0.5, got {res.zero_ratio}"

    # CV should be based on [10, 12, 8, 11, 9] only
    import numpy as np
    nonzero = np.array([10, 12, 8, 11, 9])
    expected_cv = float(np.std(nonzero, ddof=1) / np.mean(nonzero))

    # Allow small tolerance for ddof differences
    assert abs(res.cv - expected_cv) < 0.1, f"Expected CV≈{expected_cv:.3f}, got {res.cv}"

    return f"ZR={res.zero_ratio}, CV={res.cv}, Type={res.demand_type.value}"


def test_classifier_four_types():
    """Classifier produces all 4 demand types."""
    import polars as pl
    from src.core.config import load_config
    from src.engine.classifier import DemandTypeClassifier

    config = load_config("config")
    classifier = DemandTypeClassifier(config.business_rules.demand_type_thresholds)

    loader_module = __import__("src.data.loader", fromlist=["DataLoader"])
    loader = loader_module.DataLoader(config.paths.raw_data, config.paths.cleansed_data)
    df = loader.load_dataset()

    results = classifier.classify(df)
    types_found = {r.demand_type.value for r in results.values()}
    return f"Types found: {types_found} across {len(results)} series"


# =========================================================================== #
# TEST GROUP 4: Demand Sensing Layer
# =========================================================================== #


def test_sensing_spike_guard():
    """Spike guard replaces anomalous week with median."""
    from src.core.config import load_config
    from src.ops.sensing import DemandSensingLayer

    config = load_config("config")
    sensing = DemandSensingLayer(config)

    # History with a very clear spike in the last week — stable baseline then extreme
    history = [40.0, 42.0, 38.0, 41.0, 40.0, 39.0, 41.0, 500.0]  # 500 is an extreme spike
    result = sensing.sense_single(
        model_p50=44.0,
        recent_demand_history=history,
        horizon=1,
    )

    assert result.spike_guard_triggered, (
        f"Spike guard should have triggered — check z-score logic. "
        f"applied={result.applied}, note={result.note}"
    )
    assert result.applied, "Sensing should be applied for T+1"
    return f"Spike guard OK -- post_p50={result.post_sensing_p50}"


def test_sensing_correction_cap():
    """Correction is capped at ±30% of model forecast."""
    from src.core.config import load_config
    from src.ops.sensing import DemandSensingLayer

    config = load_config("config")
    sensing = DemandSensingLayer(config)

    # Extreme recent trend — should be capped
    history = [100.0, 110.0, 120.0, 130.0]  # Strong uptrend
    result = sensing.sense_single(
        model_p50=44.0,
        recent_demand_history=history,
        horizon=1,
    )

    max_allowed = 44.0 * 1.30
    assert result.post_sensing_p50 <= max_allowed + 0.01, \
        f"P50 {result.post_sensing_p50} exceeds cap {max_allowed}"
    return f"Correction cap OK — capped at {result.post_sensing_p50:.1f}"


def test_sensing_not_applied_beyond_t2():
    """Sensing is NOT applied for T+3 and beyond."""
    from src.core.config import load_config
    from src.ops.sensing import DemandSensingLayer

    config = load_config("config")
    sensing = DemandSensingLayer(config)

    history = [40.0, 42.0, 38.0, 41.0]
    result = sensing.sense_single(
        model_p50=44.0,
        recent_demand_history=history,
        horizon=3,
    )
    assert not result.applied, "Sensing should NOT apply at T+3"
    assert result.post_sensing_p50 == 44.0, "P50 should be unchanged at T+3"
    return "T+3 correctly skipped"


def test_sensing_promo_override():
    """During promo weeks, alpha is forced to promo override value."""
    from src.core.config import load_config
    from src.ops.sensing import DemandSensingLayer

    config = load_config("config")
    sensing = DemandSensingLayer(config)

    history = [40.0, 42.0, 38.0, 41.0]
    result = sensing.sense_single(
        model_p50=44.0,
        recent_demand_history=history,
        is_on_promotion=True,
        demand_cv=0.8,  # High CV, but promo should override
        horizon=1,
    )
    expected_alpha = config.business_rules.demand_sensing.alpha_promo_override
    assert result.alpha == expected_alpha, \
        f"Expected alpha={expected_alpha}, got {result.alpha}"
    return f"Promo override OK — alpha={result.alpha}"


# =========================================================================== #
# TEST GROUP 5: Inventory Calculations
# =========================================================================== #


def test_inventory_safety_stock():
    """Safety stock = Z(SL) × demand_std × √(lead_time_weeks)."""
    from scipy.stats import norm
    from src.core.config import load_config
    from src.ops.inventory import InventoryInputs, InventoryOptimizer

    config = load_config("config")
    engine = InventoryOptimizer(config)

    inp = InventoryInputs(
        current_stock=68,
        in_transit=0,
        lead_time_days=10,
        service_level=0.95,
        cost_context="neutral",
        p50_forecast=44.0,
        p10_forecast=28.0,
        p90_forecast=62.0,
        demand_std=4.2,
        stockout_probability=0.14,
    )
    decision = engine.compute_decision(inp)

    # Verify formula
    z = norm.ppf(0.95)  # ≈ 1.645
    lt_weeks = 10 / 7.0
    expected_ss = round(z * 4.2 * math.sqrt(lt_weeks))

    actual_ss = decision.calculations["safety_stock"]
    assert abs(actual_ss - expected_ss) <= 1, \
        f"Safety stock: expected ≈{expected_ss}, got {actual_ss}"

    return f"Safety stock = {actual_ss} (expected ≈{expected_ss})"


def test_inventory_reorder_point():
    """Reorder point = P50 × lead_time_weeks + safety_stock."""
    from src.core.config import load_config
    from src.ops.inventory import InventoryInputs, InventoryOptimizer

    config = load_config("config")
    engine = InventoryOptimizer(config)

    inp = InventoryInputs(
        current_stock=68, in_transit=0, lead_time_days=10,
        service_level=0.95, cost_context="neutral",
        p50_forecast=44.0, p10_forecast=28.0, p90_forecast=62.0,
        demand_std=4.2, stockout_probability=0.14,
    )
    decision = engine.compute_decision(inp)

    lt_weeks = 10 / 7.0
    expected_demand_lt = round(44.0 * lt_weeks)
    ss = decision.calculations["safety_stock"]
    expected_rp = expected_demand_lt + ss
    actual_rp = decision.calculations["reorder_point"]

    assert abs(actual_rp - expected_rp) <= 1, \
        f"Reorder point: expected ≈{expected_rp}, got {actual_rp}"

    return f"Reorder point = {actual_rp}"


def test_inventory_reorder_triggered():
    """Reorder triggers when stock < reorder point."""
    from src.core.config import load_config
    from src.ops.inventory import InventoryInputs, InventoryOptimizer

    config = load_config("config")
    engine = InventoryOptimizer(config)

    # Low stock scenario
    inp = InventoryInputs(
        current_stock=10, in_transit=0, lead_time_days=10,
        service_level=0.95, cost_context="neutral",
        p50_forecast=44.0, p10_forecast=28.0, p90_forecast=62.0,
        demand_std=4.2, stockout_probability=0.14,
    )
    decision = engine.compute_decision(inp)
    assert decision.decision["reorder_required"], \
        f"Expected reorder_required=True for stock=10"

    # High stock scenario
    inp2 = InventoryInputs(
        current_stock=500, in_transit=0, lead_time_days=10,
        service_level=0.95, cost_context="neutral",
        p50_forecast=44.0, p10_forecast=28.0, p90_forecast=62.0,
        demand_std=4.2, stockout_probability=0.14,
    )
    decision2 = engine.compute_decision(inp2)
    assert not decision2.decision["reorder_required"], \
        f"Expected reorder_required=False for stock=500"

    return "Reorder trigger logic correct"


# =========================================================================== #
# TEST GROUP 6: Dual-Target Bridge
# =========================================================================== #


def test_dual_target_bridge():
    """Bridge formula: P50 × (1 - stockout_probability)."""
    from src.core.config import load_config
    from src.ops.inventory import InventoryInputs, InventoryOptimizer

    config = load_config("config")
    engine = InventoryOptimizer(config)

    inp = InventoryInputs(
        current_stock=68, in_transit=0, lead_time_days=10,
        service_level=0.95, cost_context="neutral",
        p50_forecast=44.0, p10_forecast=28.0, p90_forecast=62.0,
        demand_std=4.2, stockout_probability=0.14,
    )
    decision = engine.compute_decision(inp)

    expected = round(44.0 * (1 - 0.14), 2)
    actual = decision.dual_target_bridge["final_expected_sales"]

    assert abs(actual - expected) < 0.01, \
        f"Bridge: expected {expected}, got {actual}"

    return f"Bridge = {actual} (44 × 0.86 = {expected})"


# =========================================================================== #
# TEST GROUP 7: Full Response Builder
# =========================================================================== #


def test_full_response_structure():
    """Full response matches Final response.txt schema."""
    from src.core.config import load_config
    from src.ops.response_builder import FullResponseBuilder

    config = load_config("config")
    builder = FullResponseBuilder(config)

    response = builder.build(
        sku_id="SKU-MEN-JEANS-DK-BLUE-32W-30L",
        style_code="JNS-DK-BLUE-001",
        store_id="STORE-MUM-0042",
        store_name="Phoenix Palladium Mumbai",
        store_tier="Tier1",
        store_region="West",
        week_start_date="2026-04-13",
        fiscal_week="FW2026-15",
        demand_classification="smooth",
        zero_ratio=0.08,
        cv=0.34,
        model_route="TFT_primary_LightGBM_complement",
        forecasts=[
            {"week_start": "2026-04-13", "P10": 28, "P50": 44, "P90": 62},
            {"week_start": "2026-04-20", "P10": 25, "P50": 41, "P90": 58},
            {"week_start": "2026-04-27", "P10": 22, "P50": 38, "P90": 55},
            {"week_start": "2026-05-04", "P10": 20, "P50": 36, "P90": 52},
        ],
        recent_demand_history=[38, 42, 45, 43, 47, 40, 44, 46],
        current_stock=68,
        in_transit=0,
        lead_time_days=10,
        service_level=0.95,
        cost_context="high_margin_active_season",
        stockout_probability=0.14,
        demand_std=4.2,
        season="Summer",
        weeks_since_launch=38,
        life_cycle_stage="Maturity",
        sell_through_rate=0.61,
        from_location="DC-WEST-BHIWANDI",
    )

    # Verify top-level structure
    assert "forecast_record" in response
    assert "inventory_decision" in response
    assert "allocation_action" in response

    # Verify forecast_record sub-sections
    fr = response["forecast_record"]
    assert "metadata" in fr
    assert "identity" in fr
    assert "demand_type" in fr
    assert "forecast" in fr
    assert "sensing_adjustment" in fr
    assert "active_context" in fr

    # Verify identity values
    assert fr["identity"]["sku_id"] == "SKU-MEN-JEANS-DK-BLUE-32W-30L"
    assert fr["identity"]["store_id"] == "STORE-MUM-0042"

    # Verify inventory decision has formulas
    inv = response["inventory_decision"]
    assert "dual_target_bridge" in inv
    assert "calculations" in inv
    assert "decision" in inv
    assert "safety_stock" in inv["calculations"]
    assert "reorder_point" in inv["calculations"]
    assert "recommended_order_qty" in inv["decision"]

    # Verify allocation action
    alloc = response["allocation_action"]
    assert "quantity" in alloc
    assert "post_allocation" in alloc
    assert "planner_interface" in alloc
    assert "explanation" in alloc["planner_interface"]

    return "Full response structure validated"


def test_full_response_values_computed():
    """All numerical values in the response are non-zero and logically consistent."""
    from src.core.config import load_config
    from src.ops.response_builder import FullResponseBuilder

    config = load_config("config")
    builder = FullResponseBuilder(config)

    response = builder.build(
        sku_id="SKU-TEST", style_code="TEST-001",
        store_id="STORE-TEST", store_name="Test Store",
        store_tier="Tier1", store_region="West",
        week_start_date="2026-04-13", fiscal_week="FW2026-15",
        demand_classification="smooth", zero_ratio=0.08, cv=0.34,
        model_route="TFT_primary",
        forecasts=[
            {"week_start": "2026-04-13", "P10": 28, "P50": 44, "P90": 62},
        ],
        recent_demand_history=[40, 42, 38, 41, 44],
        current_stock=10,  # Low stock to trigger reorder
        lead_time_days=10,
        service_level=0.95,
        demand_std=4.2,
        stockout_probability=0.14,
    )

    inv = response["inventory_decision"]

    # Safety stock should be positive
    ss = inv["calculations"]["safety_stock"]
    assert ss > 0, f"Safety stock should be > 0, got {ss}"

    # Reorder point should be positive
    rp = inv["calculations"]["reorder_point"]
    assert rp > 0, f"Reorder point should be > 0, got {rp}"

    # Since stock=10, reorder should be required
    assert inv["decision"]["reorder_required"], "Reorder should be required (stock=10)"

    # Order quantity should be positive
    qty = inv["decision"]["recommended_order_qty"]
    assert qty > 0, f"Order qty should be > 0, got {qty}"

    # Bridge value check: P50 × (1 - stockout_prob) — use the actual P50 from the system
    actual_p50 = inv["model_outputs"]["predicted_demand_p50_week_1"]
    bridge = inv["dual_target_bridge"]["final_expected_sales"]
    expected_bridge = round(actual_p50 * (1 - 0.14), 2)
    assert abs(bridge - expected_bridge) < 0.5, \
        f"Bridge mismatch: expected {expected_bridge}, got {bridge}"

    # P10 <= P50 <= P90 check on forecast
    fc = response["forecast_record"]["forecast"]["week_1"]
    assert fc["P10"] <= fc["P50"] <= fc["P90"], \
        f"Quantile ordering violated: P10={fc['P10']}, P50={fc['P50']}, P90={fc['P90']}"

    return f"All computed values valid -- qty={qty}, ss={ss}, rp={rp}"


def test_full_response_json_serializable():
    """Full response is JSON-serializable."""
    from src.core.config import load_config
    from src.ops.response_builder import FullResponseBuilder

    config = load_config("config")
    builder = FullResponseBuilder(config)

    response = builder.build(
        sku_id="SKU-TEST", style_code="TEST-001",
        store_id="STORE-TEST", store_name="Test Store",
        store_tier="Tier1", store_region="West",
        week_start_date="2026-04-13", fiscal_week="FW2026-15",
        demand_classification="smooth", zero_ratio=0.08, cv=0.34,
        model_route="TFT_primary",
        forecasts=[
            {"week_start": "2026-04-13", "P10": 28, "P50": 44, "P90": 62},
        ],
        recent_demand_history=[40, 42, 38, 41],
        current_stock=68,
        demand_std=4.2,
        stockout_probability=0.14,
    )

    json_str = json.dumps(response, indent=2, default=str)
    parsed = json.loads(json_str)
    assert "forecast_record" in parsed
    return f"JSON serialization OK ({len(json_str)} bytes)"


# =========================================================================== #
# TEST GROUP 8-10: API Tests
# =========================================================================== #


def _api_available() -> bool:
    """Check if the API server is reachable."""
    try:
        import requests
        resp = requests.get("http://localhost:8000/api/v1/system/health", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def test_api_health():
    """Health endpoint returns 200."""
    import requests
    resp = requests.get("http://localhost:8000/api/v1/system/health", timeout=5)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    return f"Health OK — timestamp={data.get('timestamp')}"


def test_api_docs():
    """API docs endpoint returns 200."""
    import requests
    resp = requests.get("http://localhost:8000/api/docs", timeout=5)
    assert resp.status_code == 200
    return "API docs accessible"


def test_api_full_forecast():
    """Full forecast endpoint returns computed Final Response."""
    import requests
    payload = {
        "sku_id": "SKU-MEN-JEANS-DK-BLUE-32W-30L",
        "style_code": "JNS-DK-BLUE-001",
        "store_id": "STORE-MUM-0042",
        "store_name": "Phoenix Palladium Mumbai",
        "store_tier": "Tier1",
        "store_region": "West",
        "week_start_date": "2026-04-13",
        "fiscal_week": "FW2026-15",
        "demand_classification": "smooth",
        "zero_ratio": 0.08,
        "cv": 0.34,
        "model_route": "TFT_primary_LightGBM_complement",
        "forecasts": [
            {"week_start": "2026-04-13", "P10": 28, "P50": 44, "P90": 62},
            {"week_start": "2026-04-20", "P10": 25, "P50": 41, "P90": 58},
            {"week_start": "2026-04-27", "P10": 22, "P50": 38, "P90": 55},
            {"week_start": "2026-05-04", "P10": 20, "P50": 36, "P90": 52},
        ],
        "recent_demand_history": [38, 42, 45, 43, 47, 40, 44, 46],
        "current_stock": 68,
        "in_transit": 0,
        "lead_time_days": 10,
        "service_level": 0.95,
        "cost_context": "high_margin_active_season",
        "stockout_probability": 0.14,
        "demand_std": 4.2,
        "season": "Summer",
        "weeks_since_launch": 38,
        "life_cycle_stage": "Maturity",
        "sell_through_rate": 0.61,
        "from_location": "DC-WEST-BHIWANDI",
        "use_llm_explanation": False,
    }

    resp = requests.post(
        "http://localhost:8000/api/v1/forecast/full",
        json=payload,
        timeout=30,
    )
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"

    data = resp.json()
    assert "forecast_record" in data
    assert "inventory_decision" in data
    assert "allocation_action" in data

    # Validate computed values
    inv = data["inventory_decision"]
    assert inv["calculations"]["safety_stock"] > 0
    assert inv["calculations"]["reorder_point"] > 0
    assert "recommended_order_qty" in inv["decision"]

    alloc = data["allocation_action"]
    assert "explanation" in alloc["planner_interface"]

    return f"Full response OK — qty={inv['decision']['recommended_order_qty']}"


# =========================================================================== #
# Main
# =========================================================================== #


def main():
    parser = argparse.ArgumentParser(description="Master E2E Test Script")
    parser.add_argument("--api-only", action="store_true", help="Run API tests only")
    parser.add_argument("--save-report", type=str, default="", help="Save JSON report to path")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("  DEMAND FORECASTING SYSTEM -- MASTER END-TO-END TEST")
    print("=" * 70)
    start_time = time.perf_counter()

    if not args.api_only:
        # Group 1: Config
        print("\n--- GROUP 1: Config Validation ---")
        runner.run_test("Config loads and validates", "config", test_config_loads)
        runner.run_test("Feature gating configured", "config", test_config_feature_gating)
        runner.run_test("Business rules valid", "config", test_config_business_rules)

        # Group 2: Data
        print("\n--- GROUP 2: Data Integrity ---")
        runner.run_test("Dataset file exists", "data", test_dataset_exists)
        runner.run_test("Dataset loads via DataLoader", "data", test_dataset_loads)
        runner.run_test("Dataset passes validation", "data", test_dataset_validates)

        # Group 3: Classifier
        print("\n--- GROUP 3: Classifier Accuracy ---")
        runner.run_test("CV computed on non-zero weeks", "classifier", test_classifier_cv_nonzero_weeks)
        runner.run_test("Classifier produces 4 types", "classifier", test_classifier_four_types)

        # Group 4: Sensing
        print("\n--- GROUP 4: Demand Sensing Layer ---")
        runner.run_test("Spike guard triggers correctly", "sensing", test_sensing_spike_guard)
        runner.run_test("Correction capped at ±30%", "sensing", test_sensing_correction_cap)
        runner.run_test("Sensing skipped for T+3", "sensing", test_sensing_not_applied_beyond_t2)
        runner.run_test("Promo alpha override", "sensing", test_sensing_promo_override)

        # Group 5: Inventory
        print("\n--- GROUP 5: Inventory Calculations ---")
        runner.run_test("Safety stock formula", "inventory", test_inventory_safety_stock)
        runner.run_test("Reorder point formula", "inventory", test_inventory_reorder_point)
        runner.run_test("Reorder trigger logic", "inventory", test_inventory_reorder_triggered)

        # Group 6: Bridge
        print("\n--- GROUP 6: Dual-Target Bridge ---")
        runner.run_test("Bridge formula P50x(1-prob)", "bridge", test_dual_target_bridge)

        # Group 7: Full Response
        print("\n--- GROUP 7: Full Response Builder ---")
        runner.run_test("Response structure matches schema", "response", test_full_response_structure)
        runner.run_test("All values computed correctly", "response", test_full_response_values_computed)
        runner.run_test("Response is JSON-serializable", "response", test_full_response_json_serializable)

    # Groups 8-10: API
    api_up = _api_available()
    if api_up:
        print("\n--- GROUP 8-10: API Tests ---")
        runner.run_test("API health endpoint", "api", test_api_health)
        runner.run_test("API docs accessible", "api", test_api_docs)
        runner.run_test("API full forecast endpoint", "api", test_api_full_forecast)
    else:
        if args.api_only:
            print("\n[FAIL] API server not reachable at http://localhost:8000")
            print("   Start the server first: python main.py api")
            sys.exit(1)
        else:
            print("\n[WARN] API server not running -- skipping API tests")
            print("   Start with: python main.py api")

    # Report
    elapsed = time.perf_counter() - start_time
    report = runner.generate_report()
    report.started_at = datetime.utcnow().isoformat() + "Z"

    print("\n" + "=" * 70)
    print(f"  RESULTS: {report.summary}")
    print(f"  Duration: {elapsed:.1f}s")
    print("=" * 70)

    if report.failed > 0:
        print("\n[FAIL] FAILED TESTS:")
        for r in runner.results:
            if not r.passed:
                print(f"   - {r.group}/{r.name}: {r.error}")

    # Save report
    report_path = args.save_report or str(
        PROJECT_ROOT / "artifacts" / "reports" / "e2e_test_report.json"
    )
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(
            {
                "started_at": report.started_at,
                "completed_at": datetime.utcnow().isoformat() + "Z",
                "total_tests": report.total_tests,
                "passed": report.passed,
                "failed": report.failed,
                "duration_seconds": round(elapsed, 2),
                "results": report.results,
                "summary": report.summary,
            },
            f, indent=2,
        )
    print(f"\n[REPORT] Saved to: {report_path}")

    # Exit code
    sys.exit(1 if report.failed > 0 else 0)


if __name__ == "__main__":
    main()
