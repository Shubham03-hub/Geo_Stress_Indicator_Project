"""
features.py
Builds the model-ready feature matrix (X) and target (y).

Target: final_economic_stress_score (0-100, higher = more economic stress)

LEAKAGE_COLUMNS are excluded on principle: final_economic_stress_score is an
exact weighted sum of the first five, and economic_stress_score/stress_category
are direct duplicates/bucketings of it. None may appear as a feature.
"""
import pandas as pd

CLEAN_PATH = "data/processed/stress_clean.csv"
TARGET = "final_economic_stress_score"

LEAKAGE_COLUMNS = [
    "inflation_score", "unemployment_score", "gdp_growth_score",
    "income_vulnerability_score", "food_pressure_score",
    "economic_stress_score", "stress_category", "data_completeness_score",
]

NUMERIC_FEATURES = [
    "year", "gdp_growth", "inflation", "unemployment",
    "log_gdp_per_capita", "log_population",
    "food_production_index", "cereal_yield", "log_cereal_production",
    "agricultural_land_pct", "dietary_energy_supply_adequacy",
    "stress_lag1", "gdp_growth_lag1", "inflation_lag1",
    "stress_3yr_avg", "gdp_growth_volatility_5yr",
]

CATEGORICAL_FEATURES = ["region", "income_group"]


def build_feature_matrix(df: pd.DataFrame = None):
    if df is None:
        df = pd.read_csv(CLEAN_PATH)

    df = df.copy()
    X_numeric = df[NUMERIC_FEATURES].copy()
    X_categorical = pd.get_dummies(df[CATEGORICAL_FEATURES], prefix=CATEGORICAL_FEATURES)

    X = pd.concat([X_numeric, X_categorical], axis=1)
    y = df[TARGET].copy()

    return X, y, df


if __name__ == "__main__":
    X, y, df = build_feature_matrix()
    print(f"Feature matrix: {X.shape[0]} rows x {X.shape[1]} columns")
    print(f"Target range: {y.min():.1f} - {y.max():.1f}, mean {y.mean():.1f}")
    for c in LEAKAGE_COLUMNS:
        assert c not in X.columns, f"LEAKAGE: {c} is in the feature matrix"
    print("Leakage check passed: none of", LEAKAGE_COLUMNS, "are in X")
