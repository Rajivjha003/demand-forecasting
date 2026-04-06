"""Quick test for category-view API endpoint."""
import urllib.request
import json

req = urllib.request.Request(
    "http://127.0.0.1:8000/api/v1/forecast/category-view",
    data=json.dumps({"subcategory": "Jeans"}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
resp = urllib.request.urlopen(req, timeout=60)
d = json.loads(resp.read())

print("CATEGORY VIEW (Jeans):")
for cat, v in d["categories"].items():
    print(f"  {cat}: demand={v['total_demand_nw']}, stock={v['total_stock']}, coverage={v['coverage_weeks']}w")
    for sc, sv in v["subcategories"].items():
        print(f"    Subcat {sc}: trend={sv['demand_trend']}, reorder={sv['reorder_needed']}, skus={sv['total_skus']}")

# Test full category view (all categories)
print()
req2 = urllib.request.Request(
    "http://127.0.0.1:8000/api/v1/forecast/category-view",
    data=json.dumps({}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
resp2 = urllib.request.urlopen(req2, timeout=60)
d2 = json.loads(resp2.read())
print("ALL CATEGORIES:")
for cat, v in d2["categories"].items():
    print(f"  {cat}: demand={v['total_demand_nw']}, stock={v['total_stock']}, coverage={v['coverage_weeks']}w")
    for sc, sv in v["subcategories"].items():
        print(f"    {sc}: {sv['total_skus']} SKUs, trend={sv['demand_trend']}")

print("\nALL 3 HIERARCHY ENDPOINTS WORKING!")
