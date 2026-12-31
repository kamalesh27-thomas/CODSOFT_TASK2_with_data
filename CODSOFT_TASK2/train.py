"""CodSoft ML Internship, Task 2: Credit Card Fraud Detection."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             classification_report, precision_recall_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

COLS = ["trans_date_trans_time", "category", "amt", "gender", "lat", "long",
        "city_pop", "dob", "merch_lat", "merch_long", "is_fraud"]
CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos",
    "personal_care", "shopping_net", "shopping_pos", "travel"]


def load(path):
    """Read only the needed columns (rows are already in time order)."""
    return pd.read_csv(path, usecols=COLS)


def features(df):
    when = pd.to_datetime(df["trans_date_trans_time"])
    x = pd.DataFrame({
        "amt": df["amt"],
        "hour": when.dt.hour,
        "weekday": when.dt.dayofweek,
        "age": (when - pd.to_datetime(df["dob"])).dt.days / 365.25,
        "male": (df["gender"] == "M").astype(int),
        "city_pop": np.log1p(df["city_pop"]),
        # rough distance between the customer and the merchant, in degrees
        "distance": np.hypot(df["lat"] - df["merch_lat"], df["long"] - df["merch_long"]),
    })
    for c in CATEGORIES:
        x[f"cat_{c}"] = (df["category"] == c).astype(int)
    return x.astype("float32")


def undersample(x, y, ratio=30):
    """Keep every fraud and `ratio` random legitimate transactions per fraud."""
    fraud = y[y == 1].index
    legit = y[y == 0].sample(min(len(fraud) * ratio, int((y == 0).sum())), random_state=42).index
    keep = fraud.union(legit)
    return x.loc[keep], y.loc[keep]


def main():
    out = Path("results")
    out.mkdir(exist_ok=True)

    train = load("data/fraudTrain.csv")
    x, y = features(train), train["is_fraud"]
    del train
    print(f"Training rows: {len(y):,}, fraud: {y.mean():.2%}")

    # earlier 80% to fit, latest 20% to validate
    cut = int(len(y) * 0.8)
    x_fit, y_fit = undersample(x.iloc[:cut], y.iloc[:cut])
    x_val, y_val = x.iloc[cut:], y.iloc[cut:]

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=3,
                                                n_jobs=-1, random_state=42),
    }
    results = {}
    for name, model in models.items():
        prob = model.fit(x_fit, y_fit).predict_proba(x_val)[:, 1]
        precision, recall, cuts = precision_recall_curve(y_val, prob)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        best = np.argmax(f1[:-1])
        results[name] = {"pr_auc": average_precision_score(y_val, prob), "precision": precision[best],
                         "recall": recall[best], "f1": f1[best], "threshold": cuts[best]}
        print(name, {k: round(float(v), 4) for k, v in results[name].items()}, flush=True)

    table = pd.DataFrame(results).T.sort_values("pr_auc", ascending=False)
    table.to_csv(out / "model_comparison.csv", index_label="model")
    name = table.index[0]
    threshold = float(table.iloc[0]["threshold"])

    print(f"\nBest model: {name}. Retraining on all training data...")
    model = models[name].fit(*undersample(x, y))
    joblib.dump({"model": model, "threshold": threshold}, out / "fraud_model.joblib", compress=3)

    test = load("data/fraudTest.csv")
    x_test, y_test = features(test), test["is_fraud"]
    prob = model.predict_proba(x_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    report = (f"Model: {name}\nThreshold: {threshold:.3f}\n"
              f"Test PR-AUC: {average_precision_score(y_test, prob):.4f}\n\n"
              + classification_report(y_test, pred, target_names=["legitimate", "fraud"], digits=4))
    print(report)
    (out / "test_report.txt").write_text(report, encoding="utf-8")

    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["legitimate", "fraud"], cmap="Blues", values_format="d")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
