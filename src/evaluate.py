"""
evaluate.py
Loads the trained best model and produces diagnostic plots on the
held-out (post-cutoff-year) test set: predicted vs actual, residuals,
and feature importance.
"""
import sys, os
sys.path.append(os.path.dirname(__file__))

import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from features import build_feature_matrix

FIG_DIR = "reports/figures"
TRAIN_CUTOFF = 2020


def run():
    X, y, df = build_feature_matrix()
    test_mask = df["year"] > TRAIN_CUTOFF
    X_test, y_test = X[test_mask], y[test_mask]

    model = joblib.load("models/best_model.pkl")
    preds = model.predict(X_test)
    residuals = y_test.values - preds

    os.makedirs(FIG_DIR, exist_ok=True)

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, preds, alpha=0.4, color="#4C72B0", s=15)
    lims = [0, 100]
    plt.plot(lims, lims, "--", color="gray")
    plt.xlabel("Actual stress score")
    plt.ylabel("Predicted stress score")
    plt.title(f"Predicted vs. Actual (years > {TRAIN_CUTOFF})")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/09_predicted_vs_actual.png")
    plt.close()

    plt.figure(figsize=(7, 4.5))
    sns.histplot(residuals, bins=30, kde=True, color="#c44e52")
    plt.axvline(0, color="black", linestyle="--")
    plt.title("Residual Distribution (Actual - Predicted)")
    plt.xlabel("Residual (stress points)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/10_residuals.png")
    plt.close()

    if os.path.exists("reports/feature_importance.csv"):
        imp = pd.read_csv("reports/feature_importance.csv", index_col=0).head(15)
        plt.figure(figsize=(8, 6))
        sns.barplot(x=imp["importance"], y=imp.index, hue=imp.index, palette="mako", legend=False)
        plt.title("Top 15 Driver Importance (Feature Importance)")
        plt.tight_layout()
        plt.savefig(f"{FIG_DIR}/11_feature_importance.png")
        plt.close()

    print("Evaluation plots saved to reports/figures/")


if __name__ == "__main__":
    run()
