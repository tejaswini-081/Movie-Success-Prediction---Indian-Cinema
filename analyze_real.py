"""Runs EDA + multilinear regression (+ PCA when cast features exist) on data/movies.csv
Run:  python analyze_real.py      Outputs -> outputs_real/"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

pd.set_option("display.width", 200)
OUT = "outputs_real"; os.makedirs(OUT, exist_ok=True)
CAST = ["lead_pop", "support_pop", "director_pop"]     # added later by the TMDB step; used automatically if present

df = pd.read_csv("data/movies.csv")
d = df.dropna(subset=["budget_cr", "box_office_cr"]).copy()
d = d[(d.budget_cr > 0) & (d.box_office_cr > 0)]
d = d.dropna(subset=[c for c in CAST if c in d.columns])   # films with no TMDB match are left out
print(f"=== 1. DATA: {len(d)} films ===")
print(d["industry"].value_counts().to_string())
print("Missing release month:", int(d.release_month.isna().sum()))
print("\nTop 5 by collection:\n", d.nlargest(5, "box_office_cr")[["title", "budget_cr", "box_office_cr"]].to_string(index=False))
print("\nBottom 5 by collection:\n", d.nsmallest(5, "box_office_cr")[["title", "budget_cr", "box_office_cr"]].to_string(index=False))

d["log_budget"], d["log_bo"] = np.log1p(d.budget_cr), np.log1p(d.box_office_cr)
m = d.release_month.fillna(0)
d["month_sin"] = np.where(m > 0, np.sin(2 * np.pi * m / 12), 0.0)
d["month_cos"] = np.where(m > 0, np.cos(2 * np.pi * m / 12), 0.0)

# ---- 2. scatter + correlation
print("\n=== 2. CORRELATION WITH BOX OFFICE ===")
print(f"Pearson  (budget vs collection)      : {d.budget_cr.corr(d.box_office_cr):.3f}")
print(f"Spearman (budget vs collection)      : {d.budget_cr.corr(d.box_office_cr, method='spearman'):.3f}")
print(f"Pearson  (log budget vs log collect.) : {d.log_budget.corr(d.log_bo):.3f}")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
sns.regplot(data=d, x="budget_cr", y="box_office_cr", ax=ax[0], scatter_kws={"alpha": .5, "s": 15}, line_kws={"color": "red"})
ax[0].set_title("Budget vs collection (Rs cr)")
sns.regplot(data=d, x="log_budget", y="log_bo", ax=ax[1], scatter_kws={"alpha": .5, "s": 15}, line_kws={"color": "red"})
ax[1].set_title(f"log(1+budget) vs log(1+collection)  r={d.log_budget.corr(d.log_bo):.2f}")
if d.release_month.notna().any():
    d.dropna(subset=["release_month"]).boxplot(column="log_bo", by="release_month", ax=ax[2]); ax[2].set_title("log collection by release month"); plt.suptitle("")
plt.tight_layout(); plt.savefig(f"{OUT}/scatter_plots.png", dpi=150); plt.close()
cols = ["budget_cr", "box_office_cr"] + [c for c in CAST if c in d.columns]
plt.figure(figsize=(6, 5)); sns.heatmap(d[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.tight_layout(); plt.savefig(f"{OUT}/correlation_heatmap.png", dpi=150); plt.close()

# ---- 3. multilinear regression (log target, back-transformed to Rs crore for MAE/RMSE)
feats = ["log_budget", "month_sin", "month_cos"] + [c for c in CAST if c in d.columns]
X = d[feats].copy()
if d.industry.nunique() > 1: X = X.join(pd.get_dummies(d.industry, prefix="ind", drop_first=True).astype(float))
if "genre" in d.columns and d.genre.notna().sum() > 0: X = X.join(pd.get_dummies(d.genre.fillna("Unknown"), prefix="g", drop_first=True).astype(float))
y = d.log_bo
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
mlr = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr, ytr)
p = mlr.predict(Xte); p_cr, y_cr = np.expm1(p), np.expm1(yte)
base = np.full(len(y_cr), np.expm1(ytr).mean())
print(f"\n=== 3. MULTILINEAR REGRESSION ({len(Xtr)} train / {len(Xte)} test) ===")
print("Features:", list(X.columns))
print(f"MAE  = {mean_absolute_error(y_cr, p_cr):.1f} cr   (baseline always-guess-mean MAE = {mean_absolute_error(y_cr, base):.1f} cr)")
print(f"RMSE = {np.sqrt(mean_squared_error(y_cr, p_cr)):.1f} cr")
print(f"R2 (log scale)   = {r2_score(yte, p):.3f}")
print(f"R2 (crore scale) = {r2_score(y_cr, p_cr):.3f}")
cv = cross_val_score(make_pipeline(StandardScaler(), LinearRegression()), X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
print(f"5-fold CV R2 (log scale) = {cv.mean():.3f} +/- {cv.std():.3f}")
print("\nStandardised coefficients (log scale):\n", pd.Series(mlr[-1].coef_, index=X.columns).sort_values(key=abs, ascending=False).round(3).to_string())
plt.figure(figsize=(5.5, 5)); plt.scatter(yte, p, s=14, alpha=.6); lim = [min(yte.min(), p.min()), max(yte.max(), p.max())]
plt.plot(lim, lim, "r--"); plt.xlabel("Actual log(1+collection)"); plt.ylabel("Predicted"); plt.title("MLR on held-out test films")
plt.tight_layout(); plt.savefig(f"{OUT}/mlr_actual_vs_pred.png", dpi=150); plt.close()

# ---- 4. PCA on cast popularity (only once cast features exist)
cp = [c for c in CAST if c in d.columns]
print("\n=== 4. PCA ON CAST POPULARITY ===")
if len(cp) < 2:
    print("Skipped: cast popularity columns not in data yet (next step adds them from TMDB).")
else:
    dd = d.dropna(subset=cp)
    pca = PCA().fit(StandardScaler().fit_transform(dd[cp]))
    print("Explained variance:", pca.explained_variance_ratio_.round(3), "| cumulative:", pca.explained_variance_ratio_.cumsum().round(3))
    print("Loadings:\n", pd.DataFrame(pca.components_, columns=cp).round(2).to_string())
    others = [c for c in X.columns if c not in cp]
    itr, ite = train_test_split(dd.index, test_size=0.2, random_state=42)
    def run(use_pca, k=2):
        if use_pca:
            sc = StandardScaler().fit(dd.loc[itr, cp]); pc = PCA(k).fit(sc.transform(dd.loc[itr, cp]))
            f = lambda i: np.hstack([X.loc[i, others].values, pc.transform(sc.transform(dd.loc[i, cp]))])
        else:
            f = lambda i: np.hstack([X.loc[i, others].values, dd.loc[i, cp].values])
        mm = make_pipeline(StandardScaler(), LinearRegression()).fit(f(itr), dd.loc[itr, "log_bo"]); return r2_score(dd.loc[ite, "log_bo"], mm.predict(f(ite)))
    print(f"Does PCA help?  raw cast R2 = {run(False):.3f} | PCA(2) R2 = {run(True):.3f}   (report honestly either way)")
print(f"\nPlots saved in ./{OUT}/")