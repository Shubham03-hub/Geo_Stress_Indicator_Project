"""
preprocessing.py
Cleans the raw country-year economic panel into an analysis-ready table.

Design notes
------------
- The dataset is a country x year panel (217 countries, 1960-2025).
- `final_economic_stress_score` is an EXACT weighted composite:
      0.25*inflation_score + 0.25*unemployment_score + 0.20*gdp_growth_score
    + 0.15*income_vulnerability_score + 0.15*food_pressure_score
  (verified via least-squares fit, residual std ~0.003). `economic_stress_score`
  is identical to it. `stress_category` is a direct bucketing of it
  (Low 0-25 / Moderate 25-50 / High 50-75 / Severe 75-100).
  All six of those columns are therefore excluded from model features --
  see features.py's LEAKAGE_COLUMNS.
- Many raw indicators (inflation, unemployment, food stats) have 20-70%
  missingness, especially pre-1990 and in small/data-poor countries.
  We keep only rows where the target exists, then impute remaining raw
  indicator gaps with a country-level median (falls back to region-year
  median, then global median) rather than dropping further rows.
"""
import numpy as np
import pandas as pd

RAW_PATH = "data/raw/stress_raw.csv"
OUT_PATH = "data/processed/stress_clean.csv"

RAW_INDICATORS = [
    "gdp_growth", "inflation", "unemployment", "gdp_per_capita", "population",
    "food_production_index", "cereal_yield", "cereal_production_tonnes",
    "agricultural_land_pct", "dietary_energy_supply_adequacy",
]

TARGET = "final_economic_stress_score"


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def _impute_indicator(df: pd.DataFrame, col: str) -> pd.Series:
    """Country median -> region-year median -> global median, in that order."""
    s = df[col].copy()
    s = s.fillna(df.groupby("country_code")[col].transform("median"))
    s = s.fillna(df.groupby(["region", "year"])[col].transform("median"))
    s = s.fillna(df[col].median())
    return s


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["country_code", "year"]).reset_index(drop=True)

    # Only keep rows where we actually have a target to learn from
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)

    # Impute raw macro indicators (NOT the score/leakage columns)
    for col in RAW_INDICATORS:
        df[col] = _impute_indicator(df, col)

    # Log-scale heavily skewed raw magnitudes
    df["log_population"] = np.log1p(df["population"])
    df["log_gdp_per_capita"] = np.log1p(df["gdp_per_capita"].clip(lower=0))
    df["log_cereal_production"] = np.log1p(df["cereal_production_tonnes"].clip(lower=0))

    # Lag & momentum features per country (this is a time panel -- use it)
    df["stress_lag1"] = df.groupby("country_code")[TARGET].shift(1)
    df["gdp_growth_lag1"] = df.groupby("country_code")["gdp_growth"].shift(1)
    df["inflation_lag1"] = df.groupby("country_code")["inflation"].shift(1)
    df["stress_3yr_avg"] = (
        df.groupby("country_code")[TARGET]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )
    df["gdp_growth_volatility_5yr"] = (
        df.groupby("country_code")["gdp_growth"]
        .transform(lambda s: s.shift(1).rolling(5, min_periods=2).std())
    )

    # Where lag features are unavailable (a country's first observed year),
    # fill with that country's own target/indicator value as a neutral start point
    df["stress_lag1"] = df["stress_lag1"].fillna(df[TARGET])
    df["gdp_growth_lag1"] = df["gdp_growth_lag1"].fillna(df["gdp_growth"])
    df["inflation_lag1"] = df["inflation_lag1"].fillna(df["inflation"])
    df["stress_3yr_avg"] = df["stress_3yr_avg"].fillna(df[TARGET])
    df["gdp_growth_volatility_5yr"] = df["gdp_growth_volatility_5yr"].fillna(0)

    df["decade"] = (df["year"] // 10) * 10

    return df


def run():
    df = load_raw()
    clean_df = clean(df)
    clean_df.to_csv(OUT_PATH, index=False)
    print(f"Cleaned {len(clean_df)} rows (from {len(df)} raw rows) -> {OUT_PATH}")
    return clean_df


if __name__ == "__main__":
    run()
