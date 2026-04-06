#!/usr/bin/env python3
"""
=============================================================================
 DEMAND FORECASTING DATASET GENERATOR  —  v7 COMPLETE
 Feature Registry: 13 Groups · 149 Features
 Target = corrected_demand_units
 Auto-extends to current week on every run.
 Usage:  python generate_demand_forecast_dataset.py
 Output: demand_forecasting_dataset_v7_complete.csv
=============================================================================
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import warnings, os, math
warnings.filterwarnings("ignore")

np.random.seed(42)
OUTPUT_FILE = "demand_forecasting_dataset_v7_complete.csv"

today          = pd.Timestamp.today().normalize()
current_monday = today - pd.Timedelta(days=today.weekday())
START_DATE     = pd.Timestamp("2023-01-02")
END_DATE       = current_monday
WEEKS          = pd.date_range(START_DATE, END_DATE, freq="W-MON")
print(f"[INFO] Generating {len(WEEKS)} weeks  ({START_DATE.date()} → {END_DATE.date()})")

SKUS = [
    {"sku_id":"SKU-MEN-JEANS-DK-BL-32W30L","style_code":"JNS-DK-001",
     "category":"Bottoms","subcategory":"Jeans","brand":"Levis",
     "gender":"Men","age_group":"Adult","color_family":"Blue","size_bucket":"M-L",
     "material":"Denim","original_price":2499,"price_tier":"Mid",
     "is_basic":1,"is_fashion":0,"is_seasonal":0,
     "product_hierarchy_l1":"Apparel","product_hierarchy_l2":"Bottomwear",
     "demand_type":"smooth","base_Tier1":42,"base_Tier2":26,
     "initial_alloc_Tier1":600,"initial_alloc_Tier2":380,
     "season_f":{"Spring":0.92,"Summer":0.85,"Fall":1.10,"Winter":1.18},
     "lead_time_days":10,"lead_time_var":1.5,"replenish_freq":7,"min_order_qty":12,
     "style_emb":[0.42,0.55,0.31,0.18]},
    {"sku_id":"SKU-WOM-TSHIRT-WHITE-XS-S","style_code":"TSH-WH-002",
     "category":"Tops","subcategory":"T-shirts","brand":"HM",
     "gender":"Women","age_group":"Adult","color_family":"Neutral","size_bucket":"XS-S",
     "material":"Cotton","original_price":799,"price_tier":"Budget",
     "is_basic":1,"is_fashion":0,"is_seasonal":0,
     "product_hierarchy_l1":"Apparel","product_hierarchy_l2":"Topwear",
     "demand_type":"erratic","base_Tier1":37,"base_Tier2":23,
     "initial_alloc_Tier1":550,"initial_alloc_Tier2":350,
     "season_f":{"Spring":1.20,"Summer":1.55,"Fall":0.95,"Winter":0.65},
     "lead_time_days":7,"lead_time_var":1.2,"replenish_freq":7,"min_order_qty":24,
     "style_emb":[0.18,0.32,0.22,0.65]},
    {"sku_id":"SKU-KID-SNKR-BLUE-SZ4","style_code":"SNK-KID-003",
     "category":"Footwear","subcategory":"Sneakers","brand":"Nike",
     "gender":"Kids","age_group":"Junior","color_family":"Blue","size_bucket":"XS-S",
     "material":"Synthetic","original_price":1999,"price_tier":"Mid",
     "is_basic":0,"is_fashion":1,"is_seasonal":0,
     "product_hierarchy_l1":"Footwear","product_hierarchy_l2":"Sports",
     "demand_type":"intermittent","base_Tier1":14,"base_Tier2":7,
     "initial_alloc_Tier1":300,"initial_alloc_Tier2":180,
     "season_f":{"Spring":1.15,"Summer":1.35,"Fall":0.90,"Winter":0.65},
     "lead_time_days":14,"lead_time_var":2.5,"replenish_freq":14,"min_order_qty":6,
     "style_emb":[0.38,0.72,0.58,0.44]},
    {"sku_id":"SKU-WOM-COAT-BLACK-M-L","style_code":"COT-BLK-004",
     "category":"Outerwear","subcategory":"Coats","brand":"Zara",
     "gender":"Women","age_group":"Adult","color_family":"Neutral","size_bucket":"M-L",
     "material":"Wool","original_price":5999,"price_tier":"Premium",
     "is_basic":0,"is_fashion":1,"is_seasonal":1,
     "product_hierarchy_l1":"Apparel","product_hierarchy_l2":"Outerwear",
     "demand_type":"lumpy","base_Tier1":11,"base_Tier2":5,
     "initial_alloc_Tier1":200,"initial_alloc_Tier2":120,
     "season_f":{"Spring":0.28,"Summer":0.04,"Fall":1.60,"Winter":2.10},
     "lead_time_days":21,"lead_time_var":4.0,"replenish_freq":21,"min_order_qty":6,
     "style_emb":[0.75,0.22,0.15,0.82]},
    {"sku_id":"SKU-MEN-SHIRT-WHITE-M-L","style_code":"SHT-WH-005",
     "category":"Tops","subcategory":"Formal Shirts","brand":"Arrow",
     "gender":"Men","age_group":"Adult","color_family":"Neutral","size_bucket":"M-L",
     "material":"Cotton","original_price":1499,"price_tier":"Mid",
     "is_basic":1,"is_fashion":0,"is_seasonal":0,
     "product_hierarchy_l1":"Apparel","product_hierarchy_l2":"Topwear",
     "demand_type":"smooth","base_Tier1":28,"base_Tier2":17,
     "initial_alloc_Tier1":500,"initial_alloc_Tier2":320,
     "season_f":{"Spring":1.05,"Summer":0.88,"Fall":1.12,"Winter":1.05},
     "lead_time_days":10,"lead_time_var":1.8,"replenish_freq":7,"min_order_qty":12,
     "style_emb":[0.35,0.28,0.18,0.60]},
]

STORES = [
    {"store_id":"STORE-MUM-0042","store_name":"Phoenix Palladium Mumbai",
     "store_format":"Mall","store_size_sqft":8500,"store_tier":"Tier1",
     "store_region":"West","store_city_cluster":"metro","store_age_years":8.5,
     "avg_weekly_footfall":12000,"store_cluster":1,"store_revenue_tier":"A",
     "demand_mult":1.00,"city":"Mumbai"},
    {"store_id":"STORE-DEL-0018","store_name":"Select CityWalk Delhi",
     "store_format":"Mall","store_size_sqft":9200,"store_tier":"Tier1",
     "store_region":"North","store_city_cluster":"metro","store_age_years":11.0,
     "avg_weekly_footfall":14000,"store_cluster":1,"store_revenue_tier":"A",
     "demand_mult":1.08,"city":"Delhi"},
    {"store_id":"STORE-PUN-0031","store_name":"Phoenix MarketCity Pune",
     "store_format":"Mall","store_size_sqft":6200,"store_tier":"Tier2",
     "store_region":"West","store_city_cluster":"tier2","store_age_years":5.5,
     "avg_weekly_footfall":7500,"store_cluster":2,"store_revenue_tier":"B",
     "demand_mult":0.62,"city":"Pune"},
]
SKU_MAP   = {s["sku_id"]: s for s in SKUS}
STORE_MAP = {s["store_id"]: s for s in STORES}

# ── SECTION 3: FESTIVAL & SALE CALENDAR ─────────────────────────────────────
def week_monday(date_str):
    d = pd.Timestamp(date_str)
    return d - pd.Timedelta(days=d.weekday())

RAW_FESTIVALS = [
    ("2022-10-24","Diwali",5),("2022-10-02","Navratri",4),("2022-10-05","Dussehra",3),
    ("2022-03-18","Holi",4),("2022-05-03","Eid",5),("2022-08-29","Onam",3),
    ("2022-04-13","Baisakhi",2),("2022-12-25","Christmas",3),
    ("2022-01-26","RepublicDay",1),("2022-08-15","IndependenceDay",1),
    ("2023-11-12","Diwali",5),("2023-10-15","Navratri",4),("2023-10-24","Dussehra",3),
    ("2023-03-08","Holi",4),("2023-04-22","Eid",5),("2023-08-29","Onam",3),
    ("2023-04-13","Baisakhi",2),("2023-12-25","Christmas",3),
    ("2023-01-26","RepublicDay",1),("2023-08-15","IndependenceDay",1),
    ("2024-11-01","Diwali",5),("2024-10-03","Navratri",4),("2024-10-12","Dussehra",3),
    ("2024-03-25","Holi",4),("2024-04-11","Eid",5),("2024-09-15","Onam",3),
    ("2024-04-13","Baisakhi",2),("2024-12-25","Christmas",3),
    ("2024-01-26","RepublicDay",1),("2024-08-15","IndependenceDay",1),
    ("2025-10-20","Diwali",5),("2025-09-22","Navratri",4),("2025-10-02","Dussehra",3),
    ("2025-03-14","Holi",4),("2025-03-31","Eid",5),("2025-09-05","Onam",3),
    ("2025-04-14","Baisakhi",2),("2025-12-25","Christmas",3),
    ("2025-01-26","RepublicDay",1),("2025-08-15","IndependenceDay",1),
    ("2026-01-26","RepublicDay",1),("2026-03-13","Holi",4),("2026-03-31","Eid",5),
]
FESTIVAL_MAP = {}
for date_str, name, score in RAW_FESTIVALS:
    ws = week_monday(date_str)
    if ws not in FESTIVAL_MAP or score > FESTIVAL_MAP[ws][1]:
        FESTIVAL_MAP[ws] = (name, score)

PREFEST_WEEKS = set()
for ws, (name, score) in FESTIVAL_MAP.items():
    if score >= 3:
        PREFEST_WEEKS.add(ws - pd.Timedelta(weeks=1))

PUB_HOLIDAYS = set()
for date_str, name, score in RAW_FESTIVALS:
    if name in ("RepublicDay","IndependenceDay","Diwali","Dussehra","Christmas"):
        PUB_HOLIDAYS.add(week_monday(date_str))

REGIONAL_HOLIDAYS = {}
for date_str, name, score in RAW_FESTIVALS:
    if name == "Onam":    REGIONAL_HOLIDAYS[week_monday(date_str)] = "South"
    elif name == "Baisakhi": REGIONAL_HOLIDAYS[week_monday(date_str)] = "Punjab"

RAW_SALES = [
    ("2022-12-19","2023-01-29","EOSS_Winter",0.40),
    ("2023-01-23","2023-02-05","RepublicDay_Sale",0.25),
    ("2023-06-12","2023-07-09","EOSS_Summer",0.35),
    ("2023-08-07","2023-08-20","Independence_Sale",0.20),
    ("2023-10-30","2023-11-12","Diwali_Sale",0.30),
    ("2023-12-18","2024-01-14","EOSS_Winter",0.40),
    ("2024-01-22","2024-02-04","RepublicDay_Sale",0.25),
    ("2024-06-10","2024-07-07","EOSS_Summer",0.35),
    ("2024-08-05","2024-08-18","Independence_Sale",0.20),
    ("2024-10-21","2024-11-03","Diwali_Sale",0.30),
    ("2024-12-16","2025-01-12","EOSS_Winter",0.40),
    ("2025-01-20","2025-02-02","RepublicDay_Sale",0.25),
    ("2025-06-09","2025-07-06","EOSS_Summer",0.35),
    ("2025-08-04","2025-08-17","Independence_Sale",0.20),
    ("2025-10-06","2025-10-19","Diwali_Sale",0.30),
    ("2025-12-15","2026-01-11","EOSS_Winter",0.40),
    ("2026-01-19","2026-02-01","RepublicDay_Sale",0.25),
]
SALE_MAP = {}
for s_str, e_str, name, disc in RAW_SALES:
    for w in pd.date_range(week_monday(s_str), week_monday(e_str), freq="W-MON"):
        SALE_MAP[w] = (name, disc)

SCHOOL_HOLIDAY_WEEKS = set()
for y in range(2022, 2027):
    SCHOOL_HOLIDAY_WEEKS.update(pd.date_range(f"{y}-05-05", f"{y}-06-08", freq="W-MON"))
    SCHOOL_HOLIDAY_WEEKS.update(pd.date_range(f"{y}-12-22", f"{y+1}-01-05", freq="W-MON"))
for dstr in ["2023-11-06","2024-10-28","2025-10-13"]:
    for i in range(2):
        SCHOOL_HOLIDAY_WEEKS.add(week_monday(dstr) + pd.Timedelta(weeks=i))

# ── SECTION 4: HELPER FUNCTIONS ──────────────────────────────────────────────
def get_season(ts):
    m = ts.month
    if m in [3,4,5]:  return "Spring"
    if m in [6,7,8]:  return "Summer"
    if m in [9,10,11]: return "Fall"
    return "Winter"

def get_weather(ts, city):
    woy = ts.isocalendar()[1]
    m   = ts.month
    if city == "Mumbai":
        temp = 27 + 4*np.sin(2*np.pi*(woy-26)/52)
        rain = max(0, 180*np.exp(-((m-7)**2)/3)) if 5<=m<=10 else 5
    elif city == "Delhi":
        temp = 25 + 15*np.sin(2*np.pi*(woy-26)/52)
        rain = max(0, 80*np.exp(-((m-7.5)**2)/2)) if 6<=m<=9 else 8
    else:
        temp = 26 + 5*np.sin(2*np.pi*(woy-26)/52)
        rain = max(0, 120*np.exp(-((m-7)**2)/3)) if 6<=m<=9 else 5
    rain += np.random.exponential(5)
    return round(temp,1), round(rain,1)

def weather_anomaly(ts, city, temp_actual):
    woy = ts.isocalendar()[1]
    norms = {"Mumbai":(27,4,2.5),"Delhi":(25,15,3.5),"Pune":(26,5,2.0)}
    base, amp, sigma = norms.get(city,(25,10,3.0))
    norm = base + amp*np.sin(2*np.pi*(woy-26)/52)
    return round((temp_actual-norm)/sigma, 3)

def google_trends(ts, category, is_fest):
    m = ts.month
    bases = {"Bottoms":55,"Tops":60,"Footwear":52,"Outerwear":40}
    base  = bases.get(category, 50)
    seas  = {"Tops":15*np.sin(2*np.pi*(m-4)/12),
             "Outerwear":20*np.sin(2*np.pi*(m-10)/12),
             "Footwear":10*np.sin(2*np.pi*(m-4)/12)}.get(category,0)
    return min(100, max(0, round(base+seas+(8 if is_fest else 0)+np.random.normal(0,5),1)))

def consumer_confidence(ts):
    m, y = ts.month, ts.year
    base = 100 + (y-2023)*2
    seas = 8*np.sin(2*np.pi*(m-10)/12)
    return round(min(130, max(80, base+seas+np.random.normal(0,3))),1)

def compute_base_demand(sku, store, ts, trend_factor):
    tier = store["store_tier"]
    base = sku[f"base_{tier}"] * store["demand_mult"] * trend_factor
    base *= sku["season_f"][get_season(ts)]
    ws = ts.normalize()
    fest_lifts = {
        "Diwali":   {"Bottoms":2.2,"Tops":2.0,"Footwear":1.8,"Outerwear":1.3},
        "Navratri": {"Tops":1.6,"Bottoms":1.5,"Footwear":1.3,"Outerwear":1.0},
        "Dussehra": {"Tops":1.4,"Bottoms":1.5,"Footwear":1.4,"Outerwear":1.1},
        "Holi":     {"Tops":1.6,"Bottoms":1.3,"Footwear":1.2,"Outerwear":1.0},
        "Eid":      {"Bottoms":1.8,"Tops":1.9,"Footwear":1.7,"Outerwear":1.1},
        "Christmas":{"Bottoms":1.4,"Tops":1.3,"Footwear":1.4,"Outerwear":1.5},
        "Onam":     {"Tops":1.5,"Bottoms":1.3,"Footwear":1.3,"Outerwear":1.0},
        "Baisakhi": {"Tops":1.3,"Bottoms":1.2,"Footwear":1.2,"Outerwear":1.0},
    }
    fest_lift = 1.0
    if ws in FESTIVAL_MAP:
        fname, fscore = FESTIVAL_MAP[ws]
        cat = sku["category"]
        fest_lift = fest_lifts.get(fname,{}).get(cat, 1.0+0.15*fscore/5)
    elif ws in PREFEST_WEEKS:
        fest_lift = 1.30
    base *= fest_lift
    promo_disc, is_promo, promo_type = 0.0, 0, "No_Promo"
    if ws in SALE_MAP:
        sname, sdisc = SALE_MAP[ws]
        base *= (1-sdisc)**(-1.4)
        promo_disc, is_promo, promo_type = sdisc, 1, "PctOff"
    if sku["category"]=="Outerwear" and store["city"]=="Delhi" and get_season(ts)=="Winter":
        base *= 1.45
    if sku["subcategory"]=="Sneakers" and sku["gender"]=="Kids" and ts.month in [6,7]:
        base *= 1.50
    if ts.day<=7 or ts.day>=24:
        base *= 1.05
    dt = sku["demand_type"]
    if dt=="smooth":
        noise = np.random.lognormal(0, 0.12)
    elif dt=="erratic":
        noise = np.random.lognormal(0, 0.28)
    elif dt=="intermittent":
        noise = np.random.uniform(0,0.2) if np.random.random()<0.22 else np.random.lognormal(0,0.30)
    else:
        zero_p = 0.55 if get_season(ts)=="Summer" else 0.15
        noise = 0.0 if np.random.random()<zero_p else np.random.lognormal(0,0.45)
    return max(0, round(base*noise)), promo_disc, is_promo, promo_type

    # ── SECTION 5: 2022 BUFFER FOR lag_52w ──────────────────────────────────────
print("[INFO] Generating 2022 demand buffer ...")
BUFFER_WEEKS  = pd.date_range("2022-01-03","2022-12-26",freq="W-MON")
BUFFER_DEMAND = {}
np.random.seed(42)
for sku in SKUS:
    for store in STORES:
        key = (sku["sku_id"], store["store_id"])
        BUFFER_DEMAND[key] = {}
        for bw in BUFFER_WEEKS:
            tf = 0.88 + 0.12*(bw-pd.Timestamp("2022-01-01")).days/365
            cd, _, _, _ = compute_base_demand(sku, store, bw, min(tf,1.0))
            BUFFER_DEMAND[key][bw] = cd

# ── SECTION 6: PRIMARY ROWS ──────────────────────────────────────────────────
print("[INFO] Generating primary rows ...")
np.random.seed(42)
rows = []
for sku in SKUS:
    for store in STORES:
        key = (sku["sku_id"], store["store_id"])
        for i, ws in enumerate(WEEKS):
            tf = min(1.0 + 0.05*(i/max(len(WEEKS)-1,1))*3, 1.18)
            cd, pd_, ip, pt = compute_base_demand(sku, store, ws, tf)
            ws_n   = ws.normalize()
            is_fest = 1 if ws_n in FESTIVAL_MAP else 0
            is_sale = 1 if ws_n in SALE_MAP else 0
            so_prob = 0.06 + (0.15 if is_fest else 0) + (0.12 if is_sale else 0) + (0.08 if cd>70 else 0)
            is_so   = int(np.random.random() < so_prob)
            is_con, con_sev, lost, soh = 0, 0.0, 0, cd+np.random.randint(5,30)
            if is_so:
                obs, lost, con_sev, is_con, soh = 0, cd, 1.0, 1, 0
            elif np.random.random()<(0.10 if (is_fest or is_sale) else 0.03) and cd>5:
                ratio = np.random.uniform(0.4, 0.8)
                obs   = max(0, round(cd*ratio))
                lost  = cd-obs; con_sev = round(1-ratio,3); is_con = 1
                soh   = obs+np.random.randint(2,8)
            else:
                obs = cd
            rows.append({"sku_id":sku["sku_id"],"style_code":sku["style_code"],
                "store_id":store["store_id"],"store_name":store["store_name"],
                "week_start_date":ws,"corrected_demand_units":cd,
                "observed_sales":obs,"lost_sales_estimate":lost,
                "is_constrained_target":is_con,
                "_is_so":is_so,"_con_sev":con_sev,"_soh":max(0,soh),
                "_pd":pd_,"_ip":ip,"_pt":pt})

df = pd.DataFrame(rows)
df = df.sort_values(["sku_id","store_id","week_start_date"]).reset_index(drop=True)
print(f"[INFO] Base rows: {len(df)}")

# ── SECTION 7: PRODUCT ATTRIBUTES (G7) ──────────────────────────────────────
for col, fn in [
    ("category",             lambda x: SKU_MAP[x]["category"]),
    ("subcategory",          lambda x: SKU_MAP[x]["subcategory"]),
    ("brand",                lambda x: SKU_MAP[x]["brand"]),
    ("gender",               lambda x: SKU_MAP[x]["gender"]),
    ("age_group",            lambda x: SKU_MAP[x]["age_group"]),
    ("color_family",         lambda x: SKU_MAP[x]["color_family"]),
    ("size_bucket",          lambda x: SKU_MAP[x]["size_bucket"]),
    ("material",             lambda x: SKU_MAP[x]["material"]),
    ("price_tier",           lambda x: SKU_MAP[x]["price_tier"]),
    ("is_basic",             lambda x: SKU_MAP[x]["is_basic"]),
    ("is_fashion",           lambda x: SKU_MAP[x]["is_fashion"]),
    ("is_seasonal",          lambda x: SKU_MAP[x]["is_seasonal"]),
    ("product_hierarchy_l1", lambda x: SKU_MAP[x]["product_hierarchy_l1"]),
    ("product_hierarchy_l2", lambda x: SKU_MAP[x]["product_hierarchy_l2"]),
    ("style_embedding",      lambda x: str(SKU_MAP[x]["style_emb"])),
]:
    df[col] = df["sku_id"].map(fn)

# Explode style_embedding string into 4 float feature columns
import ast
emb_matrix = df["style_embedding"].apply(ast.literal_eval)
for i in range(4):
    df[f"style_emb_{i}"] = emb_matrix.apply(lambda x: x[i])
df.drop(columns=["style_embedding"], inplace=True)

# ── SECTION 8: G1 CALENDAR & TIME (21 features) ──────────────────────────────
print("[INFO] Computing G1 Calendar ...")
df["week_of_year"]          = df["week_start_date"].dt.isocalendar().week.astype(int)
df["month"]                 = df["week_start_date"].dt.month
df["quarter"]               = df["week_start_date"].dt.quarter
df["year"]                  = df["week_start_date"].dt.year
df["fiscal_week"]           = df["week_of_year"]
df["fiscal_quarter"]        = df["quarter"]
df["fiscal_year"]           = df["year"]
df["season"]                = df["week_start_date"].map(get_season)
df["season_encoded"]        = df["season"].map({"Spring":0,"Summer":1,"Fall":2,"Winter":3})
df["is_weekend"]            = 1
df["is_month_start"]        = (df["week_start_date"].dt.day<=7).astype(int)
df["is_month_end"]          = (df["week_start_date"].dt.day>=24).astype(int)
df["is_quarter_start"]      = df["week_start_date"].apply(lambda x: 1 if (x.month in [1,4,7,10] and x.day<=14) else 0)
df["is_quarter_end"]        = df["week_start_date"].apply(lambda x: 1 if (x.month in [3,6,9,12] and x.day>=17) else 0)
df["is_year_start"]         = (df["week_start_date"].dt.dayofyear<=14).astype(int)
df["is_year_end"]           = (df["week_start_date"].dt.dayofyear>=351).astype(int)
df["weeks_to_year_end"]     = df["week_of_year"].apply(lambda w: max(0,52-w))
df["week_sin"]              = np.sin(2*np.pi*df["week_of_year"]/52)
df["week_cos"]              = np.cos(2*np.pi*df["week_of_year"]/52)
df["month_sin"]             = np.sin(2*np.pi*df["month"]/12)
df["month_cos"]             = np.cos(2*np.pi*df["month"]/12)
df["days_in_reporting_week"]= df["week_of_year"].apply(lambda w: 6 if w in [1,52,53] else 7)

# ── SECTION 9: G2 HOLIDAY & EVENT (13 features) ──────────────────────────────
print("[INFO] Computing G2 Holiday & Event ...")
ph_set = PUB_HOLIDAYS
def days_to_ph(ts, direction):
    ws = ts.normalize()
    if direction=="before": dists=[(p-ws).days for p in ph_set if p>=ws]
    else:                   dists=[(ws-p).days for p in ph_set if p<=ws]
    dists = [d for d in dists if d>=0]
    return min(dists) if dists else 7

df["is_public_holiday"]          = df["week_start_date"].map(lambda x: 1 if x.normalize() in ph_set else 0)
df["is_regional_holiday"]        = df["week_start_date"].map(lambda x: 1 if x.normalize() in REGIONAL_HOLIDAYS else 0)
df["days_before_public_holiday"] = df["week_start_date"].map(lambda x: min(7,days_to_ph(x,"before")))
df["days_after_public_holiday"]  = df["week_start_date"].map(lambda x: min(7,days_to_ph(x,"after")))
df["is_festival_week"]           = df["week_start_date"].map(lambda x: 1 if x.normalize() in FESTIVAL_MAP else 0)
df["festival_name"]              = df["week_start_date"].map(lambda x: FESTIVAL_MAP[x.normalize()][0] if x.normalize() in FESTIVAL_MAP else "No_Festival")
df["festival_importance_score"]  = df["week_start_date"].map(lambda x: FESTIVAL_MAP[x.normalize()][1] if x.normalize() in FESTIVAL_MAP else 0)
df["is_sale_event"]              = df["week_start_date"].map(lambda x: 1 if x.normalize() in SALE_MAP else 0)
df["sale_event_name"]            = df["week_start_date"].map(lambda x: SALE_MAP[x.normalize()][0] if x.normalize() in SALE_MAP else "No_Sale")
all_snames = sorted(df["sale_event_name"].unique())
df["sale_event_name_encoded"]    = df["sale_event_name"].map({s:i for i,s in enumerate(all_snames)})
all_fnames = sorted(df["festival_name"].unique())
df["festival_name_encoded"]      = df["festival_name"].map({f:i for i,f in enumerate(all_fnames)})
def days_before_sale(ts):
    ws=ts.normalize(); dists=[(p-ws).days for p in SALE_MAP.keys() if p>ws and (p-ws).days>0]
    return min(dists) if dists else 7
def days_after_sale(ts):
    ws=ts.normalize(); dists=[(ws-p).days for p in SALE_MAP.keys() if p<ws and (ws-p).days>0]
    return min(dists) if dists else 7
df["days_before_sale_event"] = df["week_start_date"].map(days_before_sale).clip(0,7)
df["days_after_sale_event"]  = df["week_start_date"].map(days_after_sale).clip(0,7)
df["is_payday_week"]         = ((df["is_month_start"]==1)|(df["is_month_end"]==1)).astype(int)
df["is_school_season"]       = df["week_start_date"].map(lambda x: 0 if x.normalize() in SCHOOL_HOLIDAY_WEEKS else 1)

# ── SECTION 10: G3 LAG FEATURES (13 features) ────────────────────────────────
print("[INFO] Computing G3 Lag Features ...")
for c in ["lag_1w","lag_2w","lag_3w","lag_4w","lag_6w","lag_8w","lag_12w","lag_13w","lag_26w","lag_52w","ewm_span3","ewm_span8","ewm_span26"]:
    df[c] = np.nan

for (sku_id, store_id), grp in df.groupby(["sku_id","store_id"]):
    key = (sku_id, store_id)
    buf = BUFFER_DEMAND.get(key,{})
    grp = grp.sort_values("week_start_date")
    all_dates  = sorted(list(buf.keys())+list(grp["week_start_date"]))
    all_demand = {d: buf[d] if d in buf else grp[grp.week_start_date==d]["corrected_demand_units"].values[0] for d in all_dates}
    for idx, row in grp.iterrows():
        ws  = row["week_start_date"]
        pos = all_dates.index(ws)
        def sl(n): return all_demand[all_dates[pos-n]] if pos-n>=0 else np.nan
        df.loc[idx,"lag_1w"]=sl(1); df.loc[idx,"lag_2w"]=sl(2); df.loc[idx,"lag_3w"]=sl(3)
        df.loc[idx,"lag_4w"]=sl(4); df.loc[idx,"lag_6w"]=sl(6); df.loc[idx,"lag_8w"]=sl(8)
        df.loc[idx,"lag_12w"]=sl(12); df.loc[idx,"lag_13w"]=sl(13); df.loc[idx,"lag_26w"]=sl(26); df.loc[idx,"lag_52w"]=sl(52)
        hist = pd.Series([all_demand[all_dates[j]] for j in range(max(0,pos-60),pos)])
        if len(hist)>=1:
            df.loc[idx,"ewm_span3"]  = hist.ewm(span=3, adjust=False).mean().iloc[-1]
            df.loc[idx,"ewm_span8"]  = hist.ewm(span=8, adjust=False).mean().iloc[-1]
            df.loc[idx,"ewm_span26"] = hist.ewm(span=26,adjust=False).mean().iloc[-1]

# ── SECTION 11: G4 ROLLING WINDOW STATS (21 features) ────────────────────────
print("[INFO] Computing G4 Rolling Stats ...")
rw_cols = ["roll_mean_2w","roll_mean_4w","roll_mean_8w","roll_mean_13w","roll_mean_26w","roll_mean_52w",
           "roll_median_4w","roll_median_13w","roll_std_4w","roll_std_8w","roll_std_13w","roll_std_26w",
           "roll_max_4w","roll_max_13w","roll_min_4w","roll_min_13w",
           "trend_signal_short","trend_signal_long","normalized_demand","log_demand","coeff_of_variation_13w"]
rw = {c:[] for c in rw_cols}

for idx, row in df.iterrows():
    key = (row["sku_id"], row["store_id"])
    buf = BUFFER_DEMAND.get(key,{})
    pg  = df[(df.sku_id==row["sku_id"])&(df.store_id==row["store_id"])&(df.week_start_date<row["week_start_date"])]
    hist = pd.concat([pd.Series({k:v for k,v in buf.items()}),
                      pd.Series(pg.set_index("week_start_date")["corrected_demand_units"])]).sort_index()
    def sr(n,stat):
        v=hist.iloc[-n:].values if len(hist)>=n else hist.values
        if len(v)==0: return 0.0
        return {"mean":np.mean,"median":np.median,"std":lambda x:np.std(x) if len(x)>1 else 0.0,
                "max":np.max,"min":np.min}[stat](v)
    rm2=sr(2,"mean"); rm4=sr(4,"mean"); rm8=sr(8,"mean"); rm13=sr(13,"mean")
    rm26=sr(26,"mean"); rm52=sr(52,"mean"); rm13g=max(rm13,1.0)
    rw["roll_mean_2w"].append(round(rm2,2));   rw["roll_mean_4w"].append(round(rm4,2))
    rw["roll_mean_8w"].append(round(rm8,2));   rw["roll_mean_13w"].append(round(rm13,2))
    rw["roll_mean_26w"].append(round(rm26,2)); rw["roll_mean_52w"].append(round(rm52,2))
    rw["roll_median_4w"].append(round(sr(4,"median"),2)); rw["roll_median_13w"].append(round(sr(13,"median"),2))
    rw["roll_std_4w"].append(round(sr(4,"std"),3));   rw["roll_std_8w"].append(round(sr(8,"std"),3))
    rw["roll_std_13w"].append(round(sr(13,"std"),3)); rw["roll_std_26w"].append(round(sr(26,"std"),3))
    rw["roll_max_4w"].append(round(sr(4,"max"),1));   rw["roll_max_13w"].append(round(sr(13,"max"),1))
    rw["roll_min_4w"].append(round(sr(4,"min"),1));   rw["roll_min_13w"].append(round(sr(13,"min"),1))
    rw["trend_signal_short"].append(round(rm4-rm13,3))
    rw["trend_signal_long"].append(round(rm13-rm26,3))
    rw["normalized_demand"].append(round(row["corrected_demand_units"]/rm13g,4))
    rw["log_demand"].append(round(float(np.log1p(row["corrected_demand_units"])),4))
    rw["coeff_of_variation_13w"].append(round(sr(13,"std")/rm13g,4))
for col,vals in rw.items(): df[col]=vals


# ── SECTION 12: G5 PRICE & PROMOTION (14 features) ───────────────────────────
print("[INFO] Computing G5 Price & Promotion ...")
df["original_price"] = df["sku_id"].map(lambda x: SKU_MAP[x]["original_price"])
df["unit_price"]     = df.apply(lambda r: round(r["original_price"]*(1-r["_pd"]),0)
                                 if r["_pd"]>0 else round(r["original_price"]*np.random.uniform(0.97,1.00),0),axis=1)
df["discount_pct"]   = ((df["original_price"]-df["unit_price"])/df["original_price"]).round(3)
df["is_on_promotion"]= df["_ip"]
df["promotion_type"] = df["_pt"]
df["promotion_type_encoded"] = df["promotion_type"].map({"No_Promo":0,"PctOff":1,"BOGO":2,"Bundle":3}).fillna(0).astype(int)
df=df.sort_values(["sku_id","store_id","week_start_date"])
df["weeks_on_promotion"]        = 0
df["cumulative_promo_weeks_13w"]= 0
for (s,st),grp in df.groupby(["sku_id","store_id"]):
    pa=grp["is_on_promotion"].values; con=np.zeros(len(pa),int); cu=np.zeros(len(pa),int); c=0
    for i in range(len(pa)):
        c=c+1 if pa[i]==1 else 0; con[i]=c; cu[i]=int(pa[max(0,i-12):i+1].sum())
    df.loc[grp.index,"weeks_on_promotion"]=con
    df.loc[grp.index,"cumulative_promo_weeks_13w"]=cu
cat_avg = df.groupby(["week_start_date","category"])["unit_price"].transform("mean")
df["price_vs_category_avg"] = (df["unit_price"]/cat_avg.clip(lower=1)).round(4)
sca_avg = df.groupby(["week_start_date","store_id","category"])["unit_price"].transform("mean")
df["price_vs_store_avg"]    = (df["unit_price"]/sca_avg.clip(lower=1)).round(4)
df["price_change_lag1"]     = df.groupby(["sku_id","store_id"])["unit_price"].diff().ne(0).astype(int)
elas_vals=[]
for (s,st),grp in df.groupby(["sku_id","store_id"]):
    grp=grp.sort_values("week_start_date")
    for idx,row in grp.iterrows():
        h=grp[(grp.week_start_date<row["week_start_date"])&(grp.is_on_promotion==0)&(grp.unit_price>0)&(grp.corrected_demand_units>0)].tail(13)
        if len(h)<5: elas_vals.append((idx,-1.4)); continue
        lp,ld=np.log(h["unit_price"].values),np.log(h["corrected_demand_units"].values)
        elas_vals.append((idx,round(float(np.clip(np.polyfit(lp,ld,1)[0] if np.std(lp)>0.001 else -1.4,-4,0)),3)))
elas_df=pd.DataFrame(elas_vals,columns=["idx","v"]).set_index("idx")
df["price_elasticity"]=elas_df["v"]
df["promo_competition_index"]=0
for sid,gs in df.groupby("store_id"):
    wkp=gs.groupby("week_start_date")["is_on_promotion"].sum().shift(1).fillna(0)
    for idx,row in gs.iterrows():
        df.loc[idx,"promo_competition_index"]=max(0,int(wkp.get(row["week_start_date"],0))-row["is_on_promotion"])
df["is_clearance"]   = ((df["discount_pct"]>0.30)&(df["weeks_on_promotion"]>3)).astype(int)
df["markdown_count"] = df.groupby(["sku_id","store_id"])["unit_price"].transform(lambda x:(x.diff()<-10).cumsum()).astype(int)

# ── SECTION 13: G6 INVENTORY & STOCK (7 features) ────────────────────────────
df["is_stockout"]           = df["_is_so"]
df["is_constrained"]        = df["is_constrained_target"]
df["constraint_severity"]   = df["_con_sev"]
df["stock_on_hand"]         = df["_soh"]
df["stockout_weeks_last_4w"]= (df.groupby(["sku_id","store_id"])["is_stockout"]
    .transform(lambda x: x.rolling(4,min_periods=1).sum().shift(1).fillna(0)).astype(int))
df["in_transit_units"]      = (df["roll_mean_4w"]*(df["sku_id"].map(lambda x: SKU_MAP[x]["lead_time_days"])/7)*1.2).round(0).astype(int)+np.random.randint(-3,8,len(df))
df["in_transit_units"]      = df["in_transit_units"].clip(lower=0)
df["stock_cover_weeks"]     = (df["stock_on_hand"]/df["roll_mean_4w"].clip(lower=0.1)).round(2)

# Section 13 — after all G6 columns are created, tag them:
CONTROLLED_COLS = [
    "stock_on_hand",
    "in_transit_units", 
    "stock_cover_weeks",
    "coverage_at_forecast_time",
    "is_stockout",
    "is_constrained",
    "constraint_severity",
    "stockout_weeks_last_4w",
]

# ── SECTION 14: G7 ENCODINGS ─────────────────────────────────────────────────
for col in ["category","subcategory","brand","gender","age_group","color_family",
            "size_bucket","material","price_tier","product_hierarchy_l1","product_hierarchy_l2"]:
    le=LabelEncoder(); df[f"{col}_encoded"]=le.fit_transform(df[col].astype(str))

# ── SECTION 15: G8 STORE ATTRIBUTES (9 features) ─────────────────────────────
for col,fn in [
    ("store_format",       lambda x: STORE_MAP[x]["store_format"]),
    ("store_size_sqft",    lambda x: STORE_MAP[x]["store_size_sqft"]),
    ("store_tier",         lambda x: STORE_MAP[x]["store_tier"]),
    ("store_region",       lambda x: STORE_MAP[x]["store_region"]),
    ("store_city_cluster", lambda x: STORE_MAP[x]["store_city_cluster"]),
    ("store_age_years",    lambda x: STORE_MAP[x]["store_age_years"]),
    ("avg_weekly_footfall",lambda x: STORE_MAP[x]["avg_weekly_footfall"]),
    ("store_cluster",      lambda x: STORE_MAP[x]["store_cluster"]),
    ("store_revenue_tier", lambda x: STORE_MAP[x]["store_revenue_tier"]),
]:
    df[col]=df["store_id"].map(fn)
for col in ["store_format","store_tier","store_region","store_city_cluster","store_revenue_tier"]:
    le=LabelEncoder(); df[f"{col}_encoded"]=le.fit_transform(df[col].astype(str))

# ── SECTION 16: G9 PRODUCT LIFECYCLE (8 features) ────────────────────────────
df["weeks_since_launch"]    = df["week_start_date"].map(lambda x: int((x-pd.Timestamp("2022-01-01")).days/7))
df["is_new_product"]        = (df["weeks_since_launch"]<4).astype(int)
df["is_end_of_life"]        = ((df["month"]==12)&(df["week_start_date"].dt.day>=15)&(df["is_clearance"]==1)).astype(int)
def lcs(r):
    if r["weeks_since_launch"]<4: return "Launch"
    if r["weeks_since_launch"]<16: return "Growth"
    if r["discount_pct"]>0.25: return "Clearance"
    if r["trend_signal_short"]<-3: return "Decline"
    return "Maturity"
df["life_cycle_stage"]         = df.apply(lcs,axis=1)
df["life_cycle_stage_encoded"] = df["life_cycle_stage"].map({"Launch":0,"Growth":1,"Maturity":2,"Decline":3,"Clearance":4})
def wks_rem(r):
    s,m,y=r["season"],r["month"],r["year"]
    ends={"Spring":pd.Timestamp(f"{y}-05-31"),"Summer":pd.Timestamp(f"{y}-08-31"),
          "Fall":pd.Timestamp(f"{y}-11-30"),"Winter":pd.Timestamp(f"{y+1}-02-28") if m==12 else pd.Timestamp(f"{y}-02-28")}
    return max(0,int((ends[s]-r["week_start_date"]).days/7))
df["weeks_remaining_in_season"] = df.apply(wks_rem,axis=1)
df["initial_allocation_units"]  = df.apply(lambda r: SKU_MAP[r["sku_id"]][f"initial_alloc_{STORE_MAP[r['store_id']]['store_tier']}"],axis=1)
df["sell_through_rate"]=0.0
for (s,st),grp in df.groupby(["sku_id","store_id"]):
    grp=grp.sort_values("week_start_date"); ia=grp["initial_allocation_units"].iloc[0]; cum=0.0
    for idx,row in grp.iterrows():
        df.loc[idx,"sell_through_rate"]=round(min(cum/max(ia,1),1.0),4); cum+=row["observed_sales"]
np.random.seed(7)
df["cumulative_returns_pct"]=df.apply(lambda r: round(min(0.08,0.02+0.03*r["is_fashion"]+np.random.uniform(0,0.015)),4),axis=1)

# ── SECTION 17: G10 CROSS-STORE & CROSS-SKU (7 features) ─────────────────────
print("[INFO] Computing G10 Cross-Store & Cross-SKU ...")
def build_lag1_map(agg_df,key_cols,val_col):
    t=agg_df.copy(); t["__wn"]=t["week_start_date"]+pd.Timedelta(weeks=1)
    return t.set_index(key_cols[:-1]+["__wn"])[val_col]
csd=df.groupby(["store_id","category","week_start_date"])["corrected_demand_units"].sum().reset_index()
m1=build_lag1_map(csd,["store_id","category","week_start_date"],"corrected_demand_units")
df["category_demand_store_lag1"]=df.apply(lambda r: m1.get((r["store_id"],r["category"],r["week_start_date"]),np.nan),axis=1)
bsd=df.groupby(["store_id","brand","week_start_date"])["corrected_demand_units"].sum().reset_index()
m2=build_lag1_map(bsd,["store_id","brand","week_start_date"],"corrected_demand_units")
df["brand_demand_store_lag1"]=df.apply(lambda r: m2.get((r["store_id"],r["brand"],r["week_start_date"]),np.nan),axis=1)
srd=df.groupby(["style_code","store_region","week_start_date"])["corrected_demand_units"].sum().reset_index()
m3=build_lag1_map(srd,["style_code","store_region","week_start_date"],"corrected_demand_units")
df["style_demand_region_lag1"]=df.apply(lambda r: m3.get((r["style_code"],r["store_region"],r["week_start_date"]),np.nan),axis=1)
scd=df.groupby(["style_code","week_start_date"])["corrected_demand_units"].sum().reset_index()
scd["__wn"]=scd["week_start_date"]+pd.Timedelta(weeks=1)
m4=scd.set_index(["style_code","__wn"])["corrected_demand_units"]
df["style_demand_chain_lag1"]=df.apply(lambda r: m4.get((r["style_code"],r["week_start_date"]),np.nan),axis=1)
std_=df.groupby(["store_id","week_start_date"])["corrected_demand_units"].sum().reset_index()
std_["__wn"]=std_["week_start_date"]+pd.Timedelta(weeks=1)
m5=std_.set_index(["store_id","__wn"])["corrected_demand_units"]
df["store_total_demand_lag1"]=df.apply(lambda r: m5.get((r["store_id"],r["week_start_date"]),np.nan),axis=1)
sku_sims={s["sku_id"]:[o["sku_id"] for o in sorted([x for x in SKUS if x["sku_id"]!=s["sku_id"]],
    key=lambda x:-(2*(x["category"]==s["category"])+1*(x["price_tier"]==s["price_tier"])))[:3]] for s in SKUS}
sim_idx=df.set_index(["sku_id","store_id","week_start_date"])["corrected_demand_units"]
def sim_lag(row):
    pw=row["week_start_date"]-pd.Timedelta(weeks=1)
    v=[sim_idx.get((s,row["store_id"],pw),np.nan) for s in sku_sims.get(row["sku_id"],[])]
    v=[x for x in v if not np.isnan(x)]; return round(np.mean(v),2) if v else np.nan
df["similar_sku_demand_lag1"]=df.apply(sim_lag,axis=1)
cpw=df.groupby(["store_id","category","week_start_date"])["is_on_promotion"].sum().reset_index()
cpw["__wn"]=cpw["week_start_date"]+pd.Timedelta(weeks=1)
m6=cpw.set_index(["store_id","category","__wn"])["is_on_promotion"]
df["cannibalization_index_lag1"]=df.apply(lambda r: max(0,int(m6.get((r["store_id"],r["category"],r["week_start_date"]),0))-r["is_on_promotion"]),axis=1)

# ── SECTION 18: G11 EXTERNAL / EXOGENOUS (9 features) ────────────────────────
print("[INFO] Computing G11 External/Exogenous ...")
np.random.seed(99)
city_m={s["store_id"]:s["city"] for s in STORES}
wdata=[get_weather(r["week_start_date"],city_m[r["store_id"]]) for _,r in df.iterrows()]
df["temperature_avg"]          = [w[0] for w in wdata]
df["rainfall_mm"]              = [w[1] for w in wdata]
df["weather_anomaly_zscore"]   = [weather_anomaly(r["week_start_date"],city_m[r["store_id"]],w[0]) for (_,r),w in zip(df.iterrows(),wdata)]
df["google_trends_score"]      = df.apply(lambda r: google_trends(r["week_start_date"],r["category"],r["is_festival_week"]==1),axis=1)
df["local_event_flag"]         = df.apply(lambda r: int(np.random.random()<(0.45 if r["month"] in [3,4,5] and city_m[r["store_id"]] in ["Mumbai","Delhi"] else 0.08)),axis=1)
df["school_holiday_flag"]      = 1-df["is_school_season"]
df["competitor_promo_flag"]    = df.apply(lambda r: int(np.random.random()<(0.60 if r["is_sale_event"] else 0.10)),axis=1)
df["consumer_confidence_index"]= df["week_start_date"].map(consumer_confidence)
np.random.seed(55)
def ftfall(r):
    b=STORE_MAP[r["store_id"]]["avg_weekly_footfall"]
    return round(b*(1+0.2*np.sin(2*np.pi*(r["month"]-10)/12))*(1.15 if r["is_festival_week"] or r["is_sale_event"] else 1)*np.random.uniform(0.92,1.08),0)
df["_ff"]=df.apply(ftfall,axis=1)
df["footfall_index_lag1"]=df.groupby("store_id")["_ff"].shift(1)
df.drop(columns=["_ff"],inplace=True)

# ── SECTION 19: G12 DEMAND SENSING (5 features) ──────────────────────────────
df["recent_sales_trend_ewm3"] = df.groupby(["sku_id","store_id"])["corrected_demand_units"].transform(lambda x: x.ewm(span=3,adjust=False).mean().shift(1))
df["demand_acceleration"]     = df["lag_1w"]-df["lag_2w"]
df["anomaly_score_zscore"]    = ((df["lag_1w"]-df["roll_mean_4w"].clip(lower=1))/df["roll_std_4w"].clip(lower=0.1)).round(4)
np.random.seed(21)
# intraweek_day1_signal and intraweek_day3_signal are NOT generated here.
# These are real-time operational signals computed mid-week during live inference only.
# They have no valid representation in historical training data.

# ── SECTION 20: G13 LEAD TIME & REPLENISHMENT (7 features) ───────────────────
df["lead_time_days"]               = df["sku_id"].map(lambda x: SKU_MAP[x]["lead_time_days"])
df["lead_time_variability_std"]    = df["sku_id"].map(lambda x: SKU_MAP[x]["lead_time_var"])
df["replenishment_frequency_avg"]  = df["sku_id"].map(lambda x: SKU_MAP[x]["replenish_freq"])
df["days_since_last_replenishment"]= (df["week_of_year"]%df["replenishment_frequency_avg"].clip(lower=1).map(lambda x: max(1,int(x/7)))).astype(int)*7
df["order_cycle_weeks"]   = (df["replenishment_frequency_avg"]/7).round(0).astype(int).clip(lower=1)
df["min_order_quantity"]  = df["sku_id"].map(lambda x: SKU_MAP[x]["min_order_qty"])
# coverage_at_forecast_time is identical to stock_cover_weeks.
# Both are kept because stock_cover_weeks routes to Inventory Engine
# while coverage_at_forecast_time routes to TFT static covariate only.
df["coverage_at_forecast_time"] = (df["stock_on_hand"]/df["roll_mean_4w"].clip(lower=0.1)).round(2)

# ── SECTION 21: DEMAND TYPE CLASSIFICATION ───────────────────────────────────
df["zero_ratio_13w"] = df.groupby(["sku_id","store_id"])["corrected_demand_units"].transform(
    lambda x: x.rolling(13,min_periods=4).apply(lambda v:(v==0).mean()).shift(1).fillna(0.1))
df["demand_type_classified"] = df.apply(
    lambda r: ("intermittent" if r["zero_ratio_13w"]>=0.20 and r["coeff_of_variation_13w"]<0.5
               else "lumpy"   if r["zero_ratio_13w"]>=0.20 and r["coeff_of_variation_13w"]>=0.5
               else "erratic" if r["zero_ratio_13w"]<0.20  and r["coeff_of_variation_13w"]>=0.5
               else "smooth"), axis=1)

le = LabelEncoder()
df["demand_type_classified_encoded"] = le.fit_transform(df["demand_type_classified"].astype(str))

# ── SECTION 22: FINALISE & SAVE ──────────────────────────────────────────────
print("[INFO] Finalising and saving ...")
drop_cols=[c for c in df.columns if c.startswith("_")]
df.drop(columns=drop_cols,inplace=True,errors="ignore")
ID_COLS     = ["sku_id","style_code","store_id","store_name","week_start_date"]
TARGET_COLS = ["corrected_demand_units","observed_sales","lost_sales_estimate","is_constrained_target"]

# Columns for Demand Correction Engine and Auxiliary Model only — NOT main demand features
AUX_MODEL_COLS = ["is_stockout", "is_constrained", "constraint_severity", "stockout_weeks_last_4w"]

# Columns for Inventory Optimization Engine only — NOT any demand model  
INVENTORY_COLS = ["stock_on_hand", "in_transit_units", "stock_cover_weeks", "coverage_at_forecast_time"]

CONTROLLED_COLS = AUX_MODEL_COLS + INVENTORY_COLS

# Sensing Layer features — post-inference only, never training inputs
SENSING_COLS = [
    "recent_sales_trend_ewm3",
    "demand_acceleration", 
    "anomaly_score_zscore",
    "intraweek_day1_signal",
    "intraweek_day3_signal",
]
SENSING_COLS = [c for c in SENSING_COLS if c in df.columns]

# Main demand model feature set — controlled features explicitly excluded
FEAT_COLS = [c for c in df.columns if c not in ID_COLS + TARGET_COLS + CONTROLLED_COLS + SENSING_COLS]

# Raw string columns — human-readable labels only, NOT model inputs
# Models use the corresponding _encoded columns
STRING_REF_COLS = [c for c in FEAT_COLS if df[c].dtype == object and c + "_encoded" in df.columns]
if "style_embedding" in df.columns:  # if not already exploded above
    STRING_REF_COLS.append("style_embedding")

# Clean numeric feature set for model training
FEAT_COLS = [c for c in FEAT_COLS if c not in STRING_REF_COLS]

# Final save order: IDs | Targets | NumericFeats | StringRefs | Aux | Inventory | Sensing
final_df = df[ID_COLS + TARGET_COLS + FEAT_COLS + STRING_REF_COLS + AUX_MODEL_COLS + INVENTORY_COLS + SENSING_COLS].copy()
fill_map    = {
    "category_demand_store_lag1": final_df["roll_mean_4w"]*3,
    "brand_demand_store_lag1":    final_df["roll_mean_4w"]*2,
    "style_demand_region_lag1":   final_df["roll_mean_4w"]*2,
    "style_demand_chain_lag1":    final_df["roll_mean_4w"]*3,
    "store_total_demand_lag1":    final_df["roll_mean_4w"]*8,
    "similar_sku_demand_lag1":    final_df["roll_mean_4w"],
    "footfall_index_lag1":        final_df["avg_weekly_footfall"],
    "recent_sales_trend_ewm3":    final_df["roll_mean_4w"],
    "demand_acceleration":        0.0,
    "anomaly_score_zscore":       0.0,
    "price_elasticity":           -1.4,
}
for col,fill in fill_map.items():
    if col in final_df.columns:
        final_df[col]=final_df[col].fillna(fill if isinstance(fill,(int,float)) else fill)
final_df[final_df.select_dtypes("float64").columns]=final_df.select_dtypes("float64").round(4)
final_df.to_csv(OUTPUT_FILE, index=False)
print("="*60)
print(f"  SAVED  →  {OUTPUT_FILE}")
print(f"  Rows      : {len(final_df):,}")
print(f"  Columns   : {len(final_df.columns)}")
print(f"  Nulls     : {final_df.isnull().sum().sum()}")
print(f"  Date range: {final_df.week_start_date.min()} → {final_df.week_start_date.max()}")
print(f"  FEAT_COLS   : {len(FEAT_COLS)} (149 registry + {len(FEAT_COLS)-149} encoded variants)")
print(f"  AUX cols    : {len(AUX_MODEL_COLS)}")
print(f"  INV cols    : {len(INVENTORY_COLS)}")
print(f"  SENSING cols: {len(SENSING_COLS)}")
print("="*60)