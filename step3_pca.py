import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from common import *

df = load()
Z = StandardScaler().fit_transform(df[CAST_COLS])
pca = PCA().fit(Z)
print("Explained variance ratio:", pca.explained_variance_ratio_.round(3))
print("Cumulative:", pca.explained_variance_ratio_.cumsum().round(3))
print("\nLoadings:\n", pd.DataFrame(pca.components_, columns=CAST_COLS).round(2))

plt.figure(figsize=(6, 4))
plt.plot(range(1, len(CAST_COLS)+1), pca.explained_variance_ratio_.cumsum(), "o-")
plt.axhline(.9, ls="--", c="r"); plt.xlabel("Components"); plt.ylabel("Cumulative variance")
plt.title("PCA on cast popularity metrics"); plt.tight_layout(); plt.savefig("outputs/pca_variance.png", dpi=150)

# Does PCA help? Compare MLR with raw cast cols vs. 2 principal components
k = 2
idx_tr, idx_te = train_test_split(df.index, test_size=0.2, random_state=42)
def fit_eval(use_pca):
    others = df[NUM_COLS]
    if use_pca:
        sc = StandardScaler().fit(df.loc[idx_tr, CAST_COLS]); p = PCA(k).fit(sc.transform(df.loc[idx_tr, CAST_COLS]))
        f = lambda i: np.hstack([others.loc[i].values, p.transform(sc.transform(df.loc[i, CAST_COLS]))])
    else:
        f = lambda i: np.hstack([others.loc[i].values, df.loc[i, CAST_COLS].values])
    m = LinearRegression().fit(f(idx_tr), df.loc[idx_tr, TARGET]); pr = m.predict(f(idx_te))
    return r2_score(df.loc[idx_te, TARGET], pr), mean_absolute_error(df.loc[idx_te, TARGET], pr)
for name, flag in [("Raw cast features", False), (f"PCA ({k} comps)", True)]:
    r2, mae = fit_eval(flag); print(f"{name:20s} R2={r2:.3f}  MAE={mae:.2f}")
