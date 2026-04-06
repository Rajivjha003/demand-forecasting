"""Generate store_inventory.csv from the latest row of each SKU x Store."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import polars as pl

df = pl.read_csv("data/01_raw/dataset.csv")
latest = df.sort("week_start_date").group_by(["sku_id", "store_id"]).last()
inv = latest.select([
    "sku_id", "style_code", "store_id", "store_name", "store_tier", "store_region",
    "stock_on_hand", "in_transit_units", "lead_time_days",
    "sell_through_rate", "life_cycle_stage", "weeks_since_launch",
    "is_on_promotion", "season", "week_start_date",
]).sort(["store_id", "sku_id"])
inv.write_csv("data/01_raw/store_inventory.csv")
print(inv.to_pandas().to_string())
print(f"\nSaved {inv.height} rows to data/01_raw/store_inventory.csv")
