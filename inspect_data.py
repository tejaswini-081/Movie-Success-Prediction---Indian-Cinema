import pandas as pd
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
df = pd.read_csv("data/kaggle_hindi.csv")
print(df.shape)
print(df.columns.tolist())
print(df.head(8))
print(df.dtypes)
print(df.isna().sum())