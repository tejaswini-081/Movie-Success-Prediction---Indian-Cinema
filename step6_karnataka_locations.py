"""
Karnataka Release Location Recommender & Territory Collection Breakdown
Uses your trained MLR model (from data/movies.csv) + Karnataka's 7 official
distribution territories (BKT, MMCH, Mumbai-Karnataka, Hyderabad-Karnataka,
Durga, SCB, South Kanara) to recommend top release centres and screen allocation.

Run: python step6_karnataka_locations.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = "outputs_real"
os.makedirs(OUT, exist_ok=True)

# 1. Train MLR on your real dataset (same features as analyze_real.py)
df = pd.read_csv("data/movies.csv").dropna(subset=["budget_cr", "box_office_cr", "lead_pop", "support_pop", "director_pop"]).copy()
df = df[(df.budget_cr > 0) & (df.box_office_cr > 0)]

df["log_budget"] = np.log1p(df["budget_cr"])
df["log_bo"] = np.log1p(df["box_office_cr"])
m = df["release_month"].fillna(6)
df["month_sin"] = np.sin(2 * np.pi * m / 12)
df["month_cos"] = np.cos(2 * np.pi * m / 12)

base_feats = ["log_budget", "month_sin", "month_cos", "lead_pop", "support_pop", "director_pop"]
genre_dummies = pd.get_dummies(df["genre"].fillna("Unknown"), prefix="g", drop_first=True).astype(float)
X = pd.concat([df[base_feats], genre_dummies], axis=1)
y = df["log_bo"]

model = make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)

# 2. Karnataka's 7 Film Distribution Circuits (baseline share + genre/language weights)
TERRITORIES = [
    {"code": "BKT", "region": "Bengaluru - Kolar - Tumakuru", "cities": "Bengaluru, Tumakuru, Kolar",
     "base_share": 0.46, "urban_multiplex": 1.35, "mass_action": 1.00, "coastal_rooted": 1.05, "hindi_english_boost": 1.40},
    {"code": "MMCH", "region": "Old Mysore (Mysuru - Mandya - Hassan - Kodagu)", "cities": "Mysuru, Mandya, Hassan, Madikeri",
     "base_share": 0.17, "urban_multiplex": 1.00, "mass_action": 1.10, "coastal_rooted": 1.15, "hindi_english_boost": 0.80},
    {"code": "Mumbai-Karnataka", "region": "North-West (Hubballi-Dharwad - Belagavi - Vijayapura)", "cities": "Hubballi, Dharwad, Belagavi, Vijayapura, Gadag",
     "base_share": 0.14, "urban_multiplex": 0.95, "mass_action": 1.20, "coastal_rooted": 0.95, "hindi_english_boost": 1.05},
    {"code": "Hyderabad-Karnataka", "region": "Kalyana Karnataka (Kalaburagi - Ballari - Raichur - Bidar)", "cities": "Kalaburagi, Ballari, Raichur, Bidar",
     "base_share": 0.08, "urban_multiplex": 0.80, "mass_action": 1.30, "coastal_rooted": 0.85, "hindi_english_boost": 1.00},
    {"code": "Durga", "region": "Central Karnataka (Davanagere - Chitradurga)", "cities": "Davanagere, Chitradurga",
     "base_share": 0.06, "urban_multiplex": 0.85, "mass_action": 1.25, "coastal_rooted": 0.95, "hindi_english_boost": 0.75},
    {"code": "SCB", "region": "Malnad Belt (Shivamogga - Chikkamagaluru - Bhadravathi)", "cities": "Shivamogga, Chikkamagaluru, Bhadravathi",
     "base_share": 0.05, "urban_multiplex": 0.90, "mass_action": 1.05, "coastal_rooted": 1.20, "hindi_english_boost": 0.75},
    {"code": "South Kanara", "region": "Coastal Karnataka (Mangaluru - Udupi)", "cities": "Mangaluru, Udupi, Kundapura",
     "base_share": 0.04, "urban_multiplex": 1.20, "mass_action": 0.90, "coastal_rooted": 1.65, "hindi_english_boost": 1.15},
]

def recommend_karnataka_locations(title, budget_cr, genre="Action", language="Kannada",
                                  release_month=10, lead_pop=12.0, support_pop=6.0, director_pop=8.0,
                                  karnataka_share_of_total=0.22):
    # Build feature row matching X columns
    row = {c: 0.0 for c in X.columns}
    row["log_budget"] = np.log1p(budget_cr)
    row["month_sin"] = np.sin(2 * np.pi * release_month / 12)
    row["month_cos"] = np.cos(2 * np.pi * release_month / 12)
    row["lead_pop"] = lead_pop
    row["support_pop"] = support_pop
    row["director_pop"] = director_pop
    g_col = f"g_{genre}"
    if g_col in row:
        row[g_col] = 1.0

    pred_total_cr = float(np.expm1(model.predict(pd.DataFrame([row]))[0]))
    # For Kannada films, ~65-75% of domestic gross comes from Karnataka; for Hindi/Pan-India ~15-25%
    ka_ratio = 0.70 if language.lower() == "kannada" else karnataka_share_of_total
    pred_ka_cr = pred_total_cr * ka_ratio

    tdf = pd.DataFrame(TERRITORIES)
    w = tdf["base_share"].copy()

    if genre.lower() in ["thriller", "mystery", "horror", "comedy", "romance"]:
        w *= tdf["urban_multiplex"]
    elif genre.lower() in ["action", "crime"]:
        w *= tdf["mass_action"]
    elif genre.lower() in ["drama", "history"]:
        w *= tdf["coastal_rooted"]

    if language.lower() in ["hindi", "english"]:
        w *= tdf["hindi_english_boost"]

    tdf["adj_share"] = w / w.sum()
    tdf["est_collection_cr"] = (pred_ka_cr * tdf["adj_share"]).round(2)
    tdf["share_pct"] = (tdf["adj_share"] * 100).round(1)
    tdf = tdf.sort_values("est_collection_cr", ascending=False).reset_index(drop=True)

    print(f"\n=== KARNATAKA RELEASE LOCATION ANALYSIS: {title} ({language} | {genre} | Budget: Rs {budget_cr} cr) ===")
    print(f"Predicted Overall Collection : Rs {pred_total_cr:.1f} cr")
    print(f"Estimated Karnataka Gross    : Rs {pred_ka_cr:.1f} cr\n")
    print(tdf[["code", "cities", "share_pct", "est_collection_cr"]].to_string(index=False))

    top3 = ", ".join(tdf.head(3)["code"] + " (" + tdf.head(3)["cities"] + ")")
    print(f"\nRecommended Priority Release Centres: {top3}")
    return tdf

# Run 2 sample release scenarios (Kannada Mass/Action vs Urban Thriller/Hindi)
df_action = recommend_karnataka_locations(
    title="Sample Kannada Action Film", budget_cr=60.0, genre="Action", language="Kannada",
    release_month=10, lead_pop=15.0, support_pop=7.0, director_pop=9.0
)

df_urban = recommend_karnataka_locations(
    title="Sample Urban Thriller / Pan-India Release", budget_cr=120.0, genre="Thriller", language="Hindi",
    release_month=11, lead_pop=18.0, support_pop=9.0, director_pop=10.0
)

# Save comparison chart across all 7 Karnataka territories
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(df_action))
order = df_action["code"].tolist()
u_aligned = df_urban.set_index("code").loc[order].reset_index()

ax.bar(x - 0.18, df_action["share_pct"], width=0.36, label="Kannada Mass/Action (e.g., Bengaluru, Mysuru, Hubballi, Ballari)")
ax.bar(x + 0.18, u_aligned["share_pct"], width=0.36, label="Urban Thriller / Hindi Release (Multiplex-heavy)")
ax.set_xticks(x)
ax.set_xticklabels(order, rotation=20, ha="right")
ax.set_ylabel("Estimated Karnataka Box Office Share (%)")
ax.set_title("Karnataka Territory Box Office Share by Release Location & Genre")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/karnataka_locations.png", dpi=150)
plt.close()
print(f"\nSaved plot: {OUT}/karnataka_locations.png")