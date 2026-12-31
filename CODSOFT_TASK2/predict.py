"""Demo: score some test transactions with the saved model. Run from this folder."""
import joblib
import pandas as pd

from train import features, load

saved = joblib.load("results/fraud_model.joblib")
data = load("data/fraudTest.csv")
# 5 real frauds and 5 legitimate transactions
sample = pd.concat([data[data.is_fraud == k].sample(5, random_state=1) for k in (1, 0)])
prob = saved["model"].predict_proba(features(sample))[:, 1]

show = sample[["trans_date_trans_time", "category", "amt"]].copy()
show["actual"] = sample.is_fraud.map({1: "FRAUD", 0: "legit"})
show["predicted"] = ["FRAUD" if p >= saved["threshold"] else "legit" for p in prob]
show["fraud_score"] = prob.round(3)
print(show.to_string(index=False))
