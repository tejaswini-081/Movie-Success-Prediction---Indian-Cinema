"""Generates a SYNTHETIC placeholder dataset so you can test the pipeline today.
Replace data/movies.csv with your real data (same column names) before final submission."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 300
budget = rng.uniform(5, 300, n)                         # Rs crore
insta = rng.uniform(0.2, 40, n)                         # lead actor Instagram followers (M)
yt = insta * rng.uniform(0.2, 0.6, n) + rng.normal(0, 1, n).clip(-1)   # correlated with insta
prev_gross = insta * 3 + rng.normal(0, 15, n)           # actor's avg previous gross (Rs cr)
dir_gross = prev_gross * 0.5 + rng.normal(0, 20, n)
trailer_views = rng.uniform(1, 80, n)                   # millions
sentiment = np.clip(rng.normal(0.2, 0.4, n), -1, 1)
marketing = budget * rng.uniform(0.05, 0.3, n)
genre = rng.choice(["Action", "Drama", "Comedy", "Thriller", "Romance"], n)
lang = rng.choice(["Hindi", "Telugu", "Tamil", "Kannada", "Malayalam"], n)
bo = (0.9*budget + 1.2*prev_gross + 0.5*trailer_views + 40*sentiment
      + 3*np.sqrt(marketing) + rng.normal(0, 30, n)).clip(1)
pd.DataFrame(dict(title=[f"Movie_{i}" for i in range(n)], genre=genre, language=lang,
    budget_cr=budget.round(1), actor_insta_m=insta.round(2), actor_youtube_m=yt.clip(0).round(2),
    actor_prev_gross_cr=prev_gross.clip(0).round(1), director_prev_gross_cr=dir_gross.clip(0).round(1),
    trailer_views_m=trailer_views.round(1), trailer_sentiment=sentiment.round(3),
    marketing_cr=marketing.round(1), box_office_cr=bo.round(1))).to_csv("data/movies.csv", index=False)
print("Saved data/movies.csv")
