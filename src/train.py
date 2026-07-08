"""
train.py
Trains and compares models predicting final_economic_stress_score.

Uses a TEMPORAL split (train on years <= TRAIN_CUTOFF, test on later years)
rather than a random split. For a forecasting-style panel dataset, a random
split lets the model see a country's 2023 data while predicting its 2020 --
that's not how this would be used in production, so it would overstate
real-world accuracy. The temporal split is the honest test.
"""
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import sys
sys.path.append(os.path.dirname(__file__))
from features import build_feature_matrix

MODEL_DIR = "models"
REPORT_PATH = "reports/model_comparison.json"
RANDOM_STATE = 42
TRAIN_CUTOFF = 2020  # train on <= this year, test on years after it


def get_models():
    return {
        "linear_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=400, max_depth=12, min_samples_leaf=3,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "gradient_boosting": HistGradientBoostingRegressor(
            max_depth=6, learning_rate=0.05, max_iter=300,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate(y_true, y_pred):
    return {
        "MAE": round(mean_absolute_error(y_true, y_pred), 3),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 3),
        "R2": round(r2_score(y_true, y_pred), 3),
        "MAPE": round(float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1, None)))) * 100, 2),
    }


def run():
    X, y, df = build_feature_matrix()

    train_mask = df["year"] <= TRAIN_CUTOFF
    test_mask = df["year"] > TRAIN_CUTOFF

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    print(f"Train: {len(X_train)} rows (<= {TRAIN_CUTOFF}), Test: {len(X_test)} rows (> {TRAIN_CUTOFF})")

    models = get_models()
    results, fitted = {}, {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate(y_test.values, preds)
        results[name] = metrics
        fitted[name] = model
        print(f"{name:20s} test R2={metrics['R2']:.3f}  MAE={metrics['MAE']:.3f}  RMSE={metrics['RMSE']:.3f}")

    best_name = max(results, key=lambda k: results[k]["R2"])
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, f"{MODEL_DIR}/best_model.pkl")
    joblib.dump(list(X.columns), f"{MODEL_DIR}/feature_columns.pkl")

    with open(REPORT_PATH, "w") as f:
        json.dump({"results": results, "best_model": best_name,
                    "train_cutoff_year": TRAIN_CUTOFF}, f, indent=2)

    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=X.columns)
    elif hasattr(best_model, "named_steps"):
        coefs = best_model.named_steps["model"].coef_
        importances = pd.Series(np.abs(coefs), index=X.columns)
    else:
        importances = pd.Series(dtype=float)

    if not importances.empty:
        importances.sort_values(ascending=False).head(20).to_csv(
            "reports/feature_importance.csv", header=["importance"]
        )

    return results, best_name


if __name__ == "__main__":
    run()
