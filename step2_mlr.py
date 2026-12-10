import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from common import *

df = load()
X = pd.get_dummies(df[NUM_COLS + CAST_COLS + ["genre", "language"]], columns=["genre", "language"], drop_first=True)
y = df[TARGET]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

m = LinearRegression().fit(Xtr_s, ytr)
pred = m.predict(Xte_s)
print(f"MAE  = {mean_absolute_error(yte, pred):.2f} cr")
print(f"RMSE = {np.sqrt(mean_squared_error(yte, pred)):.2f} cr")
print(f"R2   = {r2_score(yte, pred):.3f}")
print(f"Baseline (predict mean) MAE = {mean_absolute_error(yte, np.full(len(yte), ytr.mean())):.2f} cr")
print("\nStandardised coefficients:")
print(pd.Series(m.coef_, index=X.columns).sort_values(key=abs, ascending=False).round(2))
