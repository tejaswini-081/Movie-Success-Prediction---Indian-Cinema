"""Merges the Kaggle Hindi file + your hand-collected South Indian CSVs into data/movies.csv
Expected files in data/ :
  kaggle_hindi.csv      (downloaded from Kaggle, any column order)
  south_*.csv           (tamil/telugu/malayalam/kannada, using south_template.csv columns)
Run:  python merge_data.py"""
import glob, re
import pandas as pd

INDUSTRY = {"hindi": "Bollywood", "telugu": "Tollywood", "tamil": "Kollywood",
            "malayalam": "Mollywood", "kannada": "Sandalwood"}

def num(x):
    """'₹1,200.5 Cr' -> 1200.5 ; blanks -> NaN"""
    if pd.isna(x): return float("nan")
    s = re.sub(r"[^0-9.]", "", str(x).replace(",", ""))
    return float(s) if s.count(".") <= 1 and s not in ("", ".") else float("nan")

def pick(df, names):
    low = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n in low: return low[n]
    return None

frames = []
# ---- Kaggle Hindi file
try:
    k = pd.read_csv("data/kaggle_hindi.csv", encoding="utf-8")
except UnicodeDecodeError:
    k = pd.read_csv("data/kaggle_hindi.csv", encoding="latin-1")
print("Kaggle columns:", k.columns.tolist())
cm, cw, cb = pick(k, ["movie", "movie_name", "title"]), pick(k, ["worldwide", "worldwide_cr"]), pick(k, ["budget", "budget_cr"])
cd, cv = pick(k, ["release_date", "released date", "released_date", "date", "release date"]), pick(k, ["verdict"])
assert cm and cw and cb, "Could not find movie/worldwide/budget columns - tell your guide/Claude the column names above"
cg = pick(k, ["india gross", "india_gross"])
kb, kw = k[cb].map(num), k[cw].map(num)
kb = kb.mask(kb <= 1)            # Budget=1 is a placeholder for "unknown" in this dataset
print(f"Placeholder budgets (<=1) treated as missing: {int((k[cb].map(num) <= 1).sum())}")
kdf = pd.DataFrame({"movie_name": k[cm], "language": "Hindi",
    "release_date": k[cd] if cd else None, "budget_cr": kb, "worldwide_cr": kw,
    "genre": None, "lead_actor": None, "director": None, "verdict": k[cv] if cv else None})
if cg:   # Hollywood films released in India have a tiny India share of their huge worldwide gross
    share = k[cg].map(num) / kw
    foreign = share < 0.15
    kdf[foreign].assign(india_share=share[foreign].round(3)).to_csv("data/excluded_foreign_films.csv", index=False)
    print(f"Likely Hollywood/foreign films removed: {int(foreign.sum())} (list saved to data/excluded_foreign_films.csv - REVIEW IT)")
    kdf = kdf[~foreign]
frames.append(kdf)

# ---- hand-collected South Indian files
for f in sorted(glob.glob("data/south_*.csv")):
    s = pd.read_csv(f); print(f"{f}: {len(s)} rows")
    s["budget_cr"], s["worldwide_cr"] = s["budget_cr"].map(num), s["worldwide_cr"].map(num)
    frames.append(s)

d = pd.concat(frames, ignore_index=True)
d["language"] = d["language"].astype(str).str.strip().str.title()
d["industry"] = d["language"].str.lower().map(INDUSTRY)
d["release_date"] = pd.to_datetime(d["release_date"].astype(str), errors="coerce", dayfirst=True, format="mixed")
d["release_month"], d["release_year"] = d["release_date"].dt.month, d["release_date"].dt.year
n0 = len(d)
d = d.dropna(subset=["movie_name", "budget_cr", "worldwide_cr"])
d = d[(d.budget_cr > 0) & (d.worldwide_cr > 0)]
d["_k"] = d.movie_name.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
d["_south"] = d.language != "Hindi"
d = d.sort_values("_south", ascending=False).drop_duplicates("_k").drop(columns=["_k", "_south"])
d = d.rename(columns={"movie_name": "title", "worldwide_cr": "box_office_cr"})
d.to_csv("data/movies.csv", index=False)

print(f"\nRows in: {n0} | rows kept: {len(d)} (dropped missing/zero budget or collection, and duplicates)")
print("\nFilms per industry (aim for 30+ each):\n", d.industry.value_counts(dropna=False).to_string())
print("\nBudget & collection summary (Rs crore):\n", d[["budget_cr", "box_office_cr"]].describe().round(1).to_string())
print("\nSaved data/movies.csv")