"""Adds cast popularity from TMDB to data/movies.csv  (run AFTER merge_data.py).
Needs: tmdb_key.txt in the project folder (your TMDB API key).  Run: python fetch_tmdb.py
Safe to re-run: results are cached in data/tmdb_cache.json, so reruns resume where they stopped."""
import json, os, re, sys, time, difflib, urllib.request, urllib.parse, urllib.error
import pandas as pd

KEY = open("tmdb_key.txt").read().strip() if os.path.exists("tmdb_key.txt") else ""
CACHE_FILE = "data/tmdb_cache.json"
cache = json.load(open(CACHE_FILE, encoding="utf-8")) if os.path.exists(CACHE_FILE) else {}
def save_cache(): json.dump(cache, open(CACHE_FILE, "w", encoding="utf-8"))

def api(path, **params):
    """One TMDB call. Retries on rate-limit/timeouts. Returns None if the network keeps failing."""
    headers = {"Accept": "application/json"}
    if KEY.startswith("eyJ"): headers["Authorization"] = "Bearer " + KEY
    else: params["api_key"] = KEY
    url = "https://api.themoviedb.org/3" + path + "?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429: time.sleep(2 + attempt * 2); continue
            if e.code == 401: sys.exit("TMDB rejected the key (401). Check tmdb_key.txt has only the key, no spaces/quotes.")
            if e.code == 404: return {}
            time.sleep(2)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            time.sleep(2 + attempt * 2)          # network hiccup: wait and try again
    return None

def cached(k, fn):
    """Returns cached value; network failures (None) are NOT cached, so a rerun retries them."""
    if k not in cache:
        v = fn()
        if v is None: return None
        cache[k] = v; time.sleep(0.03)
    return cache[k]

norm = lambda s: re.sub(r"[^a-z0-9 ]", "", str(s).lower()).strip()

def find_movie(title, year):
    def search(y):
        p = {"query": title, "include_adult": "false"}
        if y: p["primary_release_year"] = int(y)
        r = api("/search/movie", **p)
        return None if r is None else r.get("results", [])
    res = (cached(f"search:{title}|{year}", lambda: search(year)) if year else []) or []
    if not res: res = cached(f"search:{title}|", lambda: search(None)) or []
    best, score = None, 0
    for r in res[:8]:
        sim = difflib.SequenceMatcher(None, norm(title), norm(r.get("title", ""))).ratio()
        sim = max(sim, difflib.SequenceMatcher(None, norm(title), norm(r.get("original_title", ""))).ratio())
        ry = int(r["release_date"][:4]) if r.get("release_date") else None
        if year and ry and abs(ry - int(year)) > 1: continue
        s = sim + 0.001 * min(r.get("popularity", 0), 100)
        if sim >= 0.6 and s > score: best, score = r, s
    return best

def person_pop(pid):
    return (cached(f"person:{pid}", lambda: api(f"/person/{pid}")) or {}).get("popularity")

def main():
    assert KEY, "tmdb_key.txt not found or empty - put your TMDB key in it (project folder)"
    df = pd.read_csv("data/movies.csv")
    for c in ["tmdb_id", "tmdb_title", "tmdb_year", "lead_pop", "support_pop", "director_pop"]:
        if c in df.columns: df = df.drop(columns=c)
    genres = {g["id"]: g["name"] for g in (cached("genres", lambda: api("/genre/movie/list")) or {}).get("genres", [])}
    rows, unmatched = [], []
    try:
        for i, r in df.iterrows():
            yr = r["release_year"] if pd.notna(r.get("release_year")) else None
            m = find_movie(r["title"], yr)
            if not m:
                rows.append({}); unmatched.append(r["title"]); continue
            cr = cached(f"credits:{m['id']}", lambda: api(f"/movie/{m['id']}/credits")) or {}
            cast = cr.get("cast", [])[:4]
            direc = next((c for c in cr.get("crew", []) if c.get("job") == "Director"), None)
            pops = [person_pop(c["id"]) for c in cast]
            sup = [p for p in pops[1:] if p is not None]
            rows.append({"tmdb_id": m["id"], "tmdb_title": m.get("title"),
                         "tmdb_year": int(m["release_date"][:4]) if m.get("release_date") else None,
                         "lead_pop": pops[0] if pops else None,
                         "support_pop": sum(sup) / len(sup) if sup else None,
                         "director_pop": person_pop(direc["id"]) if direc else None,
                         "_genre": genres.get((m.get("genre_ids") or [None])[0]),
                         "_lead": cast[0]["name"] if cast else None, "_dir": direc["name"] if direc else None})
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(df)} films done"); save_cache()
    finally:
        save_cache()                                   # progress is kept even if something crashes
    t = pd.DataFrame(rows, index=df.index)
    for g, col in [("genre", "_genre"), ("lead_actor", "_lead"), ("director", "_dir")]:
        if col in t: df[g] = df[g].where(df[g].notna(), t[col])
    df = df.join(t[[c for c in t.columns if not c.startswith("_")]])
    df.to_csv("data/movies.csv", index=False)
    pd.DataFrame({"title": unmatched}).to_csv("data/tmdb_unmatched.csv", index=False)
    ok = df["lead_pop"].notna().sum()
    print(f"\nMatched {int(df['tmdb_id'].notna().sum())}/{len(df)} films on TMDB; {ok} have cast popularity.")
    print("Unmatched titles saved to data/tmdb_unmatched.csv")
    print("\nSpot-check 5 matches (does the TMDB title match your film?):")
    print(df.dropna(subset=["tmdb_id"]).sample(min(5, ok), random_state=1)[["title", "tmdb_title", "tmdb_year", "lead_actor", "lead_pop"]].to_string(index=False))

if __name__ == "__main__":
    main()