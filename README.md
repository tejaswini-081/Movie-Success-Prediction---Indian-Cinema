# Movie Success Prediction - Indian Cinema
Run in order after `pip install -r requirements.txt`:
1. python make_sample_data.py   (SYNTHETIC test data - delete once you have real data in data/movies.csv)
2. python step1_eda.py          (scatter plots + correlation)
3. python step2_mlr.py          (multilinear regression, MAE/RMSE/R2)
4. python step3_pca.py          (PCA on cast metrics, raw vs PCA comparison)
5. python step4_steepest_descent.py (marketing optimisation)
Optional: step5_sentiment_optional.py
