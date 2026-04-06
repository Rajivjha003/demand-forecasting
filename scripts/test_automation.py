"""Comprehensive Automation Test — Tests everything end-to-end.

Tests:
  GROUP 1: Data & Config validation
  GROUP 2: Local pipeline (single + batch)
  GROUP 3: API endpoints (/generate, /weekly-run, /health, /docs)
  GROUP 4: Edge cases (invalid SKU, invalid store, error handling)
  GROUP 5: Response schema validation (all fields present, correct types)
  GROUP 6: Business logic validation (formulas, risk, urgency)

Usage:
    python scripts/test_automation.py                  # All tests
    python scripts/test_automation.py --local-only     # Skip API tests
    python scripts/test_automation.py --api-only       # API tests only
"""
import sys, json, time, os, traceback
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# --------------------------------------------------------------------------- #
# Test framework
# --------------------------------------------------------------------------- #
PASS_COUNT = 0
FAIL_COUNT = 0
TOTAL_COUNT = 0
FAILURES = []

def test(name, fn):
    global PASS_COUNT, FAIL_COUNT, TOTAL_COUNT
    TOTAL_COUNT += 1
    sys.stdout.write(f"  [{TOTAL_COUNT:02d}] {name} ... ")
    sys.stdout.flush()
    try:
        t0 = time.time()
        msg = fn()
        elapsed = int((time.time() - t0) * 1000)
        PASS_COUNT += 1
        print(f"PASS ({elapsed}ms) {msg or ''}")
    except Exception as exc:
        FAIL_COUNT += 1
        FAILURES.append((name, str(exc)))
        print(f"FAIL -- {exc}")
        if "--verbose" in sys.argv:
            traceback.print_exc()


def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# --------------------------------------------------------------------------- #
# GROUP 1: Data & Config
# --------------------------------------------------------------------------- #

def test_config_loads():
    from src.core.config import load_config
    config = load_config("config")
    assert config.project.name, "Project name is empty"
    assert config.project.version, "Version is empty"
    return f"project={config.project.name} v{config.project.version}"

def test_dataset_exists():
    path = Path("data/01_raw/dataset.csv")
    assert path.exists(), f"Dataset not found: {path}"
    import polars as pl
    df = pl.read_csv(str(path))
    assert df.height > 0, "Dataset is empty"
    return f"{df.height} rows, {df.width} cols"

def test_inventory_exists():
    path = Path("data/01_raw/store_inventory.csv")
    assert path.exists(), f"Inventory not found: {path}"
    import polars as pl
    df = pl.read_csv(str(path))
    assert df.height > 0, "Inventory is empty"
    assert "sku_id" in df.columns, "Missing sku_id column"
    assert "stock_on_hand" in df.columns, "Missing stock_on_hand column"
    return f"{df.height} SKU x Store combos"

def test_inventory_has_all_combos():
    import polars as pl
    inv = pl.read_csv("data/01_raw/store_inventory.csv")
    ds = pl.read_csv("data/01_raw/dataset.csv")
    expected = ds.select(["sku_id", "store_id"]).unique().height
    actual = inv.height
    assert actual == expected, f"Inventory has {actual} combos, dataset has {expected}"
    return f"All {actual} combos present"


# --------------------------------------------------------------------------- #
# GROUP 2: Local Pipeline
# --------------------------------------------------------------------------- #

def test_single_inference():
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    result = pipeline.run_single("SKU-MEN-JEANS-DK-BL-32W30L", "STORE-MUM-0042")
    assert "forecast" in result, "Missing forecast section"
    assert "inventory" in result, "Missing inventory section"
    assert "allocation" in result, "Missing allocation section"
    assert "risk" in result, "Missing risk section"
    assert "summary" in result, "Missing summary section"
    return f"action={result['allocation']['action']}, qty={result['allocation']['quantity']}"

def test_single_inference_json_safe():
    """Verify the result is fully JSON-serializable (no numpy types)."""
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    result = pipeline.run_single("SKU-MEN-JEANS-DK-BL-32W30L", "STORE-MUM-0042")
    json_str = json.dumps(result)  # Should NOT throw numpy.bool_ error
    parsed = json.loads(json_str)
    assert isinstance(parsed["inventory"]["reorder_required"], bool), \
        f"reorder_required should be bool, got {type(parsed['inventory']['reorder_required'])}"
    return f"JSON size={len(json_str)} bytes, all types native Python"

def test_batch_inference():
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    batch = pipeline.run()
    summary = batch["batch_summary"]
    assert summary["successful"] == 15, f"Expected 15 successful, got {summary['successful']}"
    assert summary["failed"] == 0, f"Expected 0 failures, got {summary['failed']}"
    assert summary["total_reorders"] >= 0, "total_reorders should be >= 0"
    return f"{summary['successful']}/15 OK, {summary['total_reorders']} reorders, {summary['total_units_to_dispatch']} units"

def test_all_stores_covered():
    """Every SKU x Store combo in inventory should produce a result."""
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    batch = pipeline.run()
    store_ids = set(r["forecast"]["store_id"] for r in batch["results"])
    assert "STORE-MUM-0042" in store_ids, "Mumbai store missing"
    assert "STORE-DEL-0018" in store_ids, "Delhi store missing"
    assert "STORE-PUN-0031" in store_ids, "Pune store missing"
    return f"All 3 stores present: {store_ids}"

def test_invalid_sku_raises():
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    try:
        pipeline.run_single("INVALID-SKU-999", "STORE-MUM-0042")
        assert False, "Should have raised ValueError"
    except ValueError as exc:
        assert "No inventory record" in str(exc)
    return "ValueError raised correctly"


# --------------------------------------------------------------------------- #
# GROUP 3: Response Schema Validation
# --------------------------------------------------------------------------- #

REQUIRED_FORECAST_FIELDS = ["sku_id", "style_code", "store_id", "store_name", "demand_type", "horizons"]
REQUIRED_INVENTORY_FIELDS = ["current_stock", "in_transit", "safety_stock", "reorder_point", "reorder_required", "coverage_weeks", "target_stock"]
REQUIRED_ALLOCATION_FIELDS = ["action", "quantity", "urgency", "confidence", "from_location", "to_store"]
REQUIRED_RISK_FIELDS = ["stockout_risk", "overstock_risk", "demand_trend", "coverage_weeks", "sensing_applied", "spike_detected"]
REQUIRED_SUMMARY_FIELDS = ["headline", "detail", "notification"]

def test_forecast_schema():
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    result = pipeline.run_single("SKU-MEN-JEANS-DK-BL-32W30L", "STORE-MUM-0042")
    fc = result["forecast"]
    for field in REQUIRED_FORECAST_FIELDS:
        assert field in fc, f"Missing forecast.{field}"
    horizons = fc["horizons"]
    assert len(horizons) >= 4, f"Expected at least 4 horizons, got {len(horizons)}"
    for h in horizons:
        assert "week" in h and "p10" in h and "p50" in h and "p90" in h
        assert h["p10"] <= h["p50"] <= h["p90"], f"Week {h['week']}: P10={h['p10']} <= P50={h['p50']} <= P90={h['p90']} violated"
    return f"All {len(REQUIRED_FORECAST_FIELDS)} fields + 4 horizons with P10<=P50<=P90"

def test_inventory_schema():
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    result = pipeline.run_single("SKU-MEN-JEANS-DK-BL-32W30L", "STORE-MUM-0042")
    inv = result["inventory"]
    for field in REQUIRED_INVENTORY_FIELDS:
        assert field in inv, f"Missing inventory.{field}"
    assert inv["safety_stock"] > 0, "Safety stock should be > 0"
    assert inv["reorder_point"] > 0, "Reorder point should be > 0"
    assert inv["coverage_weeks"] > 0, "Coverage weeks should be > 0"
    return f"ss={inv['safety_stock']}, rp={inv['reorder_point']}, coverage={inv['coverage_weeks']}w"

def test_allocation_schema():
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    result = pipeline.run_single("SKU-MEN-JEANS-DK-BL-32W30L", "STORE-MUM-0042")
    alloc = result["allocation"]
    for field in REQUIRED_ALLOCATION_FIELDS:
        assert field in alloc, f"Missing allocation.{field}"
    assert alloc["action"] in ("REPLENISH", "BULK_REPLENISH", "HOLD"), f"Invalid action: {alloc['action']}"
    assert alloc["urgency"] in ("URGENT", "NORMAL", "LOW"), f"Invalid urgency: {alloc['urgency']}"
    assert alloc["confidence"] in ("HIGH", "MEDIUM", "LOW"), f"Invalid confidence: {alloc['confidence']}"
    return f"action={alloc['action']}, urgency={alloc['urgency']}, confidence={alloc['confidence']}"

def test_risk_schema():
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    result = pipeline.run_single("SKU-MEN-JEANS-DK-BL-32W30L", "STORE-MUM-0042")
    risk = result["risk"]
    for field in REQUIRED_RISK_FIELDS:
        assert field in risk, f"Missing risk.{field}"
    assert risk["stockout_risk"] in ("HIGH", "MEDIUM", "LOW")
    assert risk["overstock_risk"] in ("HIGH", "MEDIUM", "LOW")
    assert risk["demand_trend"] in ("RISING", "STABLE", "FALLING")
    return f"stockout={risk['stockout_risk']}, overstock={risk['overstock_risk']}, trend={risk['demand_trend']}"

def test_summary_schema():
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    result = pipeline.run_single("SKU-MEN-JEANS-DK-BL-32W30L", "STORE-MUM-0042")
    summary = result["summary"]
    for field in REQUIRED_SUMMARY_FIELDS:
        assert field in summary, f"Missing summary.{field}"
    assert len(summary["headline"]) > 10, "Headline too short"
    assert len(summary["detail"]) > 20, "Detail too short"
    assert len(summary["notification"]) > 10, "Notification too short"
    return f"headline='{summary['headline'][:50]}...'"

def test_raw_response_included():
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    result = pipeline.run_single("SKU-MEN-JEANS-DK-BL-32W30L", "STORE-MUM-0042")
    raw = result.get("raw_response")
    assert raw is not None, "raw_response missing"
    assert "forecast_record" in raw, "raw missing forecast_record"
    assert "inventory_decision" in raw, "raw missing inventory_decision"
    assert "allocation_action" in raw, "raw missing allocation_action"
    return "Full raw_response with forecast_record, inventory_decision, allocation_action"


# --------------------------------------------------------------------------- #
# GROUP 4: Business Logic
# --------------------------------------------------------------------------- #

def test_reorder_when_stock_low():
    """When stock is very low, the system should recommend reorder."""
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    # COT-BLK-004 @ STORE-PUN-0031 has stock=8 and should trigger reorder
    result = pipeline.run_single("SKU-WOM-COAT-BLACK-M-L", "STORE-PUN-0031")
    assert result["inventory"]["reorder_required"], "Should need reorder with low stock"
    assert result["allocation"]["quantity"] > 0, "Should have order qty > 0"
    return f"qty={result['allocation']['quantity']}, urgency={result['allocation']['urgency']}"

def test_dc_mapping_correct():
    """Check that the right DC is selected for each region."""
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)

    # West store should use DC-WEST-BHIWANDI
    r_west = pipeline.run_single("SKU-MEN-JEANS-DK-BL-32W30L", "STORE-MUM-0042")
    assert "WEST" in r_west["allocation"]["from_location"], \
        f"Mumbai (West) should use DC-WEST, got {r_west['allocation']['from_location']}"

    # North store should use DC-NORTH-GURGAON
    r_north = pipeline.run_single("SKU-MEN-JEANS-DK-BL-32W30L", "STORE-DEL-0018")
    assert "NORTH" in r_north["allocation"]["from_location"], \
        f"Delhi (North) should use DC-NORTH, got {r_north['allocation']['from_location']}"
    return f"West->DC-WEST, North->DC-NORTH"

def test_demand_types_classified():
    """Different SKUs should get different demand types based on their patterns."""
    from src.core.config import load_config
    from src.pipeline.inference_pipeline import InferencePipeline
    config = load_config("config")
    pipeline = InferencePipeline(config)
    batch = pipeline.run()
    types_found = set(r["forecast"]["demand_type"] for r in batch["results"])
    assert len(types_found) > 1, f"Expected multiple demand types, got only: {types_found}"
    return f"Types found: {types_found}"


# --------------------------------------------------------------------------- #
# GROUP 5: API Tests (requires server running on port 8000)
# --------------------------------------------------------------------------- #

API_BASE = "http://127.0.0.1:8000"

def _api_get(path, timeout=5):
    import urllib.request
    req = urllib.request.Request(f"{API_BASE}{path}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode()
    except Exception as exc:
        return 0, str(exc)

def _api_post(path, data, timeout=30):
    import urllib.request
    body = json.dumps(data).encode()
    req = urllib.request.Request(
        f"{API_BASE}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode()
        try:
            return exc.code, json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return exc.code, {"detail": raw}
    except Exception as exc:
        return 0, str(exc)

def test_api_health():
    status, body = _api_get("/api/v1/system/health")
    assert status == 200, f"Health returned {status}: {body}"
    return "200 OK"

def test_api_docs():
    status, body = _api_get("/api/docs")
    assert status == 200, f"Docs returned {status}"
    return "200 OK"

def test_api_generate():
    status, body = _api_post("/api/v1/forecast/generate", {
        "sku_id": "SKU-MEN-JEANS-DK-BL-32W30L",
        "store_id": "STORE-MUM-0042"
    })
    assert status == 200, f"Generate returned {status}: {body}"
    assert "forecast" in body, "Missing forecast in API response"
    assert "inventory" in body, "Missing inventory in API response"
    assert "allocation" in body, "Missing allocation in API response"
    assert "risk" in body, "Missing risk in API response"
    assert "summary" in body, "Missing summary in API response"
    return f"200 OK, action={body['allocation']['action']}, qty={body['allocation']['quantity']}"

def test_api_generate_invalid_sku():
    status, body = _api_post("/api/v1/forecast/generate", {
        "sku_id": "INVALID-SKU",
        "store_id": "STORE-MUM-0042"
    })
    assert status == 404, f"Should return 404 for invalid SKU, got {status}"
    return "404 correctly returned"

def test_api_weekly_run():
    status, body = _api_post("/api/v1/forecast/weekly-run", {}, timeout=60)
    assert status == 200, f"Weekly run returned {status}: {body}"
    assert "batch_summary" in body, "Missing batch_summary"
    summary = body["batch_summary"]
    assert summary["successful"] == 15, f"Expected 15 successful, got {summary['successful']}"
    assert summary["failed"] == 0, f"Expected 0 failures"
    return f"15/15 OK, {summary['total_reorders']} reorders, {summary['total_units_to_dispatch']} units"

def test_api_weekly_run_filtered():
    status, body = _api_post("/api/v1/forecast/weekly-run", {
        "store_ids": ["STORE-MUM-0042"],
        "sku_ids": None
    }, timeout=30)
    assert status == 200, f"Filtered run returned {status}: {body}"
    summary = body["batch_summary"]
    assert summary["total_combinations"] == 5, f"Expected 5 combos for one store, got {summary['total_combinations']}"
    return f"5 combos for STORE-MUM-0042"


# --------------------------------------------------------------------------- #
# GROUP 6: Hierarchy Tests (requires server running)
# --------------------------------------------------------------------------- #

def test_api_store_view():
    status, body = _api_post("/api/v1/forecast/store-view", {
        "store_id": "STORE-MUM-0042"
    }, timeout=60)
    assert status == 200, f"Store view returned {status}: {body}"
    s = body["store_summary"]
    assert s["total_skus"] == 5, f"Expected 5 SKUs, got {s['total_skus']}"
    assert s["forecast_horizon_weeks"] == 8, f"Expected 8w horizon, got {s['forecast_horizon_weeks']}"
    assert "by_subcategory" in body, "Missing subcategory rollup"
    assert "by_category" in body, "Missing category rollup"
    assert len(body["by_subcategory"]) == 5, f"Expected 5 subcategories, got {len(body['by_subcategory'])}"
    return f"5 SKUs, {s['reorders_needed']} reorders, coverage={s['overall_coverage_weeks']}w"

def test_api_style_view():
    status, body = _api_post("/api/v1/forecast/style-view", {
        "style_code": "JNS-DK-001"
    }, timeout=60)
    assert status == 200, f"Style view returned {status}: {body}"
    s = body["style_summary"]
    assert s["total_stores"] == 3, f"Expected 3 stores, got {s['total_stores']}"
    assert s["subcategory"] == "Jeans", f"Expected Jeans, got {s['subcategory']}"
    assert "inter_store_transfers" in body, "Missing transfer recommendations"
    assert "aggregate_demand_by_week" in s, "Missing weekly demand"
    assert len(s["aggregate_demand_by_week"]) == 8, f"Expected 8 weeks, got {len(s['aggregate_demand_by_week'])}"
    return f"3 stores, signal={s['production_signal']}, transfers={len(body['inter_store_transfers'])}"

def test_api_category_view():
    status, body = _api_post("/api/v1/forecast/category-view", {}, timeout=60)
    assert status == 200, f"Category view returned {status}: {body}"
    cats = body["categories"]
    assert len(cats) == 4, f"Expected 4 categories, got {len(cats)}"
    for cat, v in cats.items():
        assert "subcategories" in v, f"Missing subcategories in {cat}"
        assert "total_demand_nw" in v, f"Missing demand in {cat}"
        assert "coverage_weeks" in v, f"Missing coverage in {cat}"
    return f"4 categories: {list(cats.keys())}"

def test_api_8_week_horizon():
    status, body = _api_post("/api/v1/forecast/generate", {
        "sku_id": "SKU-MEN-JEANS-DK-BL-32W30L",
        "store_id": "STORE-MUM-0042"
    })
    assert status == 200, f"Generate returned {status}"
    horizons = body["forecast"]["horizons"]
    assert len(horizons) == 8, f"Expected 8 horizons, got {len(horizons)}"
    assert horizons[7]["week"] == 8, "Last horizon should be week 8"
    return f"8 horizons, week 1 P50={horizons[0]['p50']}, week 8 P50={horizons[7]['p50']}"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    start_time = time.time()
    args = sys.argv[1:]
    skip_api = "--local-only" in args
    skip_local = "--api-only" in args

    print()
    print("=" * 60)
    print("  COMPREHENSIVE AUTOMATION TEST")
    print(f"  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print("=" * 60)

    if not skip_local:
        section("GROUP 1: Data & Configuration")
        test("Config loads correctly", test_config_loads)
        test("Dataset exists and readable", test_dataset_exists)
        test("Store inventory exists", test_inventory_exists)
        test("Inventory covers all combos", test_inventory_has_all_combos)

        section("GROUP 2: Local Pipeline")
        test("Single inference (automated)", test_single_inference)
        test("Single inference JSON-safe", test_single_inference_json_safe)
        test("Batch inference (15 combos)", test_batch_inference)
        test("All stores covered", test_all_stores_covered)
        test("Invalid SKU raises ValueError", test_invalid_sku_raises)

        section("GROUP 3: Response Schema Validation")
        test("Forecast schema complete", test_forecast_schema)
        test("Inventory schema complete", test_inventory_schema)
        test("Allocation schema complete", test_allocation_schema)
        test("Risk schema complete", test_risk_schema)
        test("Summary schema complete", test_summary_schema)
        test("Raw response included", test_raw_response_included)

        section("GROUP 4: Business Logic")
        test("Reorder triggers when stock low", test_reorder_when_stock_low)
        test("DC mapping per region correct", test_dc_mapping_correct)
        test("Multiple demand types classified", test_demand_types_classified)

    if not skip_api:
        section("GROUP 5: API Endpoints (server must be running)")
        test("GET /health", test_api_health)
        test("GET /docs", test_api_docs)
        test("POST /generate (automated)", test_api_generate)
        test("POST /generate invalid SKU -> 404", test_api_generate_invalid_sku)
        test("POST /weekly-run (batch 15)", test_api_weekly_run)
        test("POST /weekly-run (filtered)", test_api_weekly_run_filtered)

        section("GROUP 6: Hierarchy Endpoints")
        test("POST /store-view", test_api_store_view)
        test("POST /style-view", test_api_style_view)
        test("POST /category-view", test_api_category_view)
        test("8-week horizon in response", test_api_8_week_horizon)

    elapsed = time.time() - start_time

    # Report
    print()
    print("=" * 60)
    if FAIL_COUNT == 0:
        print(f"  ALL {PASS_COUNT} TESTS PASSED in {elapsed:.1f}s")
    else:
        print(f"  RESULTS: {PASS_COUNT}/{TOTAL_COUNT} passed, {FAIL_COUNT} failed ({elapsed:.1f}s)")
    print("=" * 60)

    if FAILURES:
        print()
        print("FAILURES:")
        for name, err in FAILURES:
            print(f"  - {name}: {err}")

    # Save report
    report_dir = Path("artifacts/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total": TOTAL_COUNT,
        "passed": PASS_COUNT,
        "failed": FAIL_COUNT,
        "duration_seconds": round(elapsed, 2),
        "failures": [{"name": n, "error": e} for n, e in FAILURES],
    }
    report_path = report_dir / "automation_test_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nReport saved: {report_path}")

    sys.exit(1 if FAIL_COUNT else 0)


if __name__ == "__main__":
    main()
