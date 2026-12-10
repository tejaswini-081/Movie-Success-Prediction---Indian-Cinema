import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from common import *
df = load()
print(df.describe().T)

feats = ["budget_cr", "marketing_cr", "trailer_views_m", "trailer_sentiment", "actor_insta_m", "actor_prev_gross_cr"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, f in zip(axes.ravel(), feats):
    sns.regplot(data=df, x=f, y=TARGET, ax=ax, scatter_kws={"alpha": .4, "s": 15}, line_kws={"color": "red"})
    ax.set_title(f"{f} vs {TARGET}  (r = {df[f].corr(df[TARGET]):.2f})")
plt.tight_layout(); plt.savefig("outputs/scatter_plots.png", dpi=150)

plt.figure(figsize=(9, 7))
sns.heatmap(df[NUM_COLS + CAST_COLS + [TARGET]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix"); plt.tight_layout(); plt.savefig("outputs/correlation_heatmap.png", dpi=150)
print("\nCorrelation with box office:\n", df[NUM_COLS + CAST_COLS + [TARGET]].corr()[TARGET].sort_values(ascending=False))
