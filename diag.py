import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
df = pd.read_csv("data/kaggle_hindi.csv")
print(df.dtypes)
print(df[["Movie", "Budget", "Worldwide"]].head(12))
print(df[df["Movie"].str.contains("Jawan|Pathaan|Animal|Gadar|Dunki", case=False, na=False)][["Movie", "Budget", "Worldwide", "India Gross", "Overseas"]])
print(df["Budget"].value_counts().head(8))
w = pd.to_numeric(df["Worldwide"], errors="coerce")
print(df.assign(W=w).sort_values("W", ascending=False)[["Movie", "Budget", "Worldwide"]].head(8))