"""OPTIONAL: trailer-comment sentiment. Needs: pip install vaderSentiment
Input: data/comments.csv with columns title, comment. Output: data/sentiment.csv (merge into movies.csv)."""
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
an = SentimentIntensityAnalyzer()
c = pd.read_csv("data/comments.csv")
c["score"] = c["comment"].astype(str).apply(lambda t: an.polarity_scores(t)["compound"])
c.groupby("title")["score"].mean().rename("trailer_sentiment").reset_index().to_csv("data/sentiment.csv", index=False)
print("Saved data/sentiment.csv")
