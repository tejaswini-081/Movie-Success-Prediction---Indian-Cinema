import pandas as pd
CAST_COLS = ["actor_insta_m", "actor_youtube_m", "actor_prev_gross_cr", "director_prev_gross_cr"]
NUM_COLS  = ["budget_cr", "trailer_views_m", "trailer_sentiment", "marketing_cr"]
TARGET = "box_office_cr"

def load():
    df = pd.read_csv("data/movies.csv").dropna(subset=[TARGET])
    df = df[df[TARGET] > 0].drop_duplicates("title")
    return df
