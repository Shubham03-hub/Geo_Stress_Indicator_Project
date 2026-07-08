"""
dashboard/app.py
Streamlit dashboard for the Global Geo-Economic Stress project.

Run:  streamlit run dashboard/app.py
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

from features import build_feature_matrix

st.set_page_config(page_title="Geo-Economic Stress Dashboard", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "stress_clean.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.pkl")
FEATCOLS_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "feature_columns.pkl")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "..", "reports", "model_comparison.json")

TARGET = "final_economic_stress_score"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(FEATCOLS_PATH)
    return model, feature_cols


df = load_data()

st.title("🌍 Global Geo-Economic Stress Dashboard")
st.caption("Country-level economic stress: 215 countries, 1960–2025.")

latest_year = int(df["year"].max())
latest = df[df["year"] == latest_year]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Countries tracked", df["country_name"].nunique())
c2.metric(f"Avg. stress ({latest_year})", f"{latest[TARGET].mean():.1f}")
c3.metric("Most stressed", latest.loc[latest[TARGET].idxmax(), "country_name"])
c4.metric("Least stressed", latest.loc[latest[TARGET].idxmin(), "country_name"])

st.divider()

tab1, tab2, tab3 = st.tabs(["🗺️ World Map & Trends", "🔍 Country Lookup", "🤖 Stress Predictor"])

# ---------------- Tab 1: Map & trends ----------------
with tab1:
    year_choice = st.slider("Year", int(df["year"].min()), int(df["year"].max()), latest_year)
    year_df = df[df["year"] == year_choice]

    fig_map = px.choropleth(
        year_df, locations="iso3", color=TARGET,
        hover_name="country_name",
        color_continuous_scale="RdYlGn_r", range_color=(0, 100),
        title=f"Economic Stress Score by Country ({year_choice})",
    )
    fig_map.update_layout(height=520, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig_map, use_container_width=True)

    left, right = st.columns(2)
    with left:
        region_avg = year_df.groupby("region")[TARGET].mean().sort_values(ascending=False).reset_index()
        fig_r = px.bar(region_avg, x=TARGET, y="region", orientation="h", title="Avg. Stress by Region")
        st.plotly_chart(fig_r, use_container_width=True)
    with right:
        yearly_global = df.groupby("year")[TARGET].mean().reset_index()
        fig_t = px.line(yearly_global, x="year", y=TARGET, title="Global Average Stress Over Time")
        st.plotly_chart(fig_t, use_container_width=True)

    st.subheader(f"Most stressed countries in {year_choice}")
    top15 = year_df.nlargest(15, TARGET)[["country_name", "region", "income_group", TARGET]]
    st.dataframe(top15.reset_index(drop=True), use_container_width=True)

# ---------------- Tab 2: Country lookup ----------------
with tab2:
    country_choice = st.selectbox("Pick a country", sorted(df["country_name"].unique()))
    country_df = df[df["country_name"] == country_choice].sort_values("year")

    latest_row = country_df.iloc[-1]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latest stress score", f"{latest_row[TARGET]:.1f}")
    m2.metric("GDP growth", f"{latest_row['gdp_growth']:.1f}%" if pd.notna(latest_row["gdp_growth"]) else "—")
    m3.metric("Inflation", f"{latest_row['inflation']:.1f}%" if pd.notna(latest_row["inflation"]) else "—")
    m4.metric("Unemployment", f"{latest_row['unemployment']:.1f}%" if pd.notna(latest_row["unemployment"]) else "—")

    fig_trend = px.line(country_df, x="year", y=TARGET, title=f"{country_choice}: Stress Score Over Time", markers=True)
    st.plotly_chart(fig_trend, use_container_width=True)

    fig_indicators = px.line(country_df, x="year", y=["gdp_growth", "inflation", "unemployment"],
                               title=f"{country_choice}: Key Macro Indicators")
    st.plotly_chart(fig_indicators, use_container_width=True)

    st.dataframe(country_df[["year", TARGET, "stress_category", "gdp_growth", "inflation",
                               "unemployment", "gdp_per_capita"]].reset_index(drop=True),
                 use_container_width=True)

# ---------------- Tab 3: Predictor ----------------
with tab3:
    st.write("Predicts a country's economic stress score from raw macro indicators — "
             "not from the sub-scores that mathematically define the target.")

    model, feature_cols = load_model()

    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH) as f:
            report = json.load(f)
        best = report["best_model"]
        st.caption(f"Model in use: **{best}** — tested on years after "
                    f"{report['train_cutoff_year']} "
                    f"(R² = {report['results'][best]['R2']}, MAE = {report['results'][best]['MAE']} points)")

    colA, colB = st.columns(2)
    region = colA.selectbox("Region", sorted(df["region"].unique()))
    income_group = colB.selectbox("Income group", sorted(df["income_group"].unique()))

    colC, colD, colE = st.columns(3)
    gdp_growth = colC.slider("GDP growth (%)", -15.0, 15.0, 2.0)
    inflation = colD.slider("Inflation (%)", -5.0, 100.0, 5.0)
    unemployment = colE.slider("Unemployment (%)", 0.0, 40.0, 7.0)

    colF, colG = st.columns(2)
    gdp_per_capita = colF.number_input("GDP per capita (USD)", min_value=100, value=8000, step=500)
    population = colG.number_input("Population", min_value=10000, value=20_000_000, step=100000)

    colH, colI, colJ = st.columns(3)
    food_index = colH.slider("Food production index", 0.0, 200.0, 100.0)
    ag_land_pct = colI.slider("Agricultural land (%)", 0.0, 100.0, 40.0)
    diet_adequacy = colJ.slider("Dietary energy supply adequacy", 50.0, 200.0, 110.0)

    year_input = st.number_input("Year", min_value=1960, max_value=2030, value=2025)

    if st.button("Predict stress score", type="primary"):
        row = {c: 0 for c in feature_cols}
        row["year"] = year_input
        row["gdp_growth"] = gdp_growth
        row["inflation"] = inflation
        row["unemployment"] = unemployment
        row["log_gdp_per_capita"] = np.log1p(gdp_per_capita)
        row["log_population"] = np.log1p(population)
        row["food_production_index"] = food_index
        row["cereal_yield"] = df["cereal_yield"].median()
        row["log_cereal_production"] = np.log1p(df["cereal_production_tonnes"].median())
        row["agricultural_land_pct"] = ag_land_pct
        row["dietary_energy_supply_adequacy"] = diet_adequacy
        # No history for a hypothetical scenario -- use current inputs as a neutral proxy
        row["stress_lag1"] = df[TARGET].median()
        row["gdp_growth_lag1"] = gdp_growth
        row["inflation_lag1"] = inflation
        row["stress_3yr_avg"] = df[TARGET].median()
        row["gdp_growth_volatility_5yr"] = df["gdp_growth_volatility_5yr"].median()

        region_col = f"region_{region}"
        if region_col in row:
            row[region_col] = 1
        income_col = f"income_group_{income_group}"
        if income_col in row:
            row[income_col] = 1

        X_input = pd.DataFrame([row])[feature_cols]
        pred = model.predict(X_input)[0]
        pred = float(np.clip(pred, 0, 100))

        if pred <= 25:
            cat, color = "Low", "🟢"
        elif pred <= 50:
            cat, color = "Moderate", "🟡"
        elif pred <= 75:
            cat, color = "High", "🟠"
        else:
            cat, color = "Severe", "🔴"

        st.success(f"Predicted stress score: **{pred:.1f} / 100** — {color} {cat}")
