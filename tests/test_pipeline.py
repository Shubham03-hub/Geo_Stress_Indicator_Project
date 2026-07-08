"""
tests/test_pipeline.py
Run with: pytest tests/ -v
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import pytest

from preprocessing import load_raw, clean, TARGET
from features import build_feature_matrix, LEAKAGE_COLUMNS


@pytest.fixture(scope="module")
def raw_df():
    return load_raw()


@pytest.fixture(scope="module")
def clean_df(raw_df):
    return clean(raw_df)


def test_raw_data_loads(raw_df):
    assert len(raw_df) > 0
    assert TARGET in raw_df.columns


def test_clean_drops_rows_without_target(clean_df):
    assert clean_df[TARGET].isna().sum() == 0


def test_clean_indicators_fully_imputed(clean_df):
    raw_indicators = ["gdp_growth", "inflation", "unemployment", "gdp_per_capita",
                        "population", "food_production_index"]
    for col in raw_indicators:
        assert clean_df[col].isna().sum() == 0, f"{col} still has missing values after imputation"


def test_lag_features_exist(clean_df):
    for col in ["stress_lag1", "gdp_growth_lag1", "inflation_lag1",
                "stress_3yr_avg", "gdp_growth_volatility_5yr"]:
        assert col in clean_df.columns


def test_lag_features_no_nan(clean_df):
    for col in ["stress_lag1", "gdp_growth_lag1", "inflation_lag1", "stress_3yr_avg"]:
        assert clean_df[col].isna().sum() == 0


def test_feature_matrix_shape(clean_df):
    X, y, df = build_feature_matrix(clean_df)
    assert len(X) == len(y) == len(clean_df)
    assert X.isna().sum().sum() == 0, "Feature matrix should not contain NaNs"


def test_target_not_in_features(clean_df):
    X, y, df = build_feature_matrix(clean_df)
    assert TARGET not in X.columns


def test_no_leakage_columns_in_features(clean_df):
    """final_economic_stress_score is an exact weighted sum of the sub-scores;
    none of them (or duplicates/bucketings of the target) may be features."""
    X, y, df = build_feature_matrix(clean_df)
    for col in LEAKAGE_COLUMNS:
        assert col not in X.columns, f"{col} would leak the target"


def test_target_in_valid_range(clean_df):
    assert clean_df[TARGET].between(0, 100).all()


def test_stress_lag_is_causally_prior(clean_df):
    """Spot-check: for a country with 2+ years of data, stress_lag1 in year N
    should equal the target's value in year N-1 (not a future value)."""
    sample = clean_df[clean_df["country_code"] == clean_df["country_code"].iloc[0]].sort_values("year")
    if len(sample) > 1:
        second_row = sample.iloc[1]
        first_row = sample.iloc[0]
        assert abs(second_row["stress_lag1"] - first_row[TARGET]) < 1e-6
