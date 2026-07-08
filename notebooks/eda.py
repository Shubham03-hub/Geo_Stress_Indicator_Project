"""
eda.py
Generates exploratory analysis figures for the country-year stress panel.
Run from project root: python notebooks/eda.py
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

FIG_DIR = "reports/figures"
df = pd.read_csv("data/processed/stress_clean.csv")
os.makedirs(FIG_DIR, exist_ok=True)
TARGET = "final_economic_stress_score"

# 1. Distribution of stress score
plt.figure(figsize=(7, 4.5))
sns.histplot(df[TARGET], bins=30, kde=True, color="#c44e52")
plt.title("Distribution of Final Economic Stress Score")
plt.xlabel("Stress score (0=low stress, 100=severe)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/01_score_distribution.png")
plt.close()

# 2. Global average stress trend over time
yearly = df.groupby("year")[TARGET].mean().reset_index()
plt.figure(figsize=(9, 4.5))
plt.plot(yearly["year"], yearly[TARGET], color="#4C72B0", marker="o", markersize=3)
plt.title("Global Average Economic Stress Score Over Time")
plt.xlabel("Year")
plt.ylabel("Avg. stress score")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/02_global_trend.png")
plt.close()

# 3. Stress by region (latest year available)
latest_year = df["year"].max()
latest = df[df["year"] == latest_year]
region_avg = latest.groupby("region")[TARGET].mean().sort_values(ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(x=region_avg.values, y=region_avg.index, hue=region_avg.index, palette="rocket", legend=False)
plt.title(f"Average Stress Score by Region ({latest_year})")
plt.xlabel("Avg. stress score")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/03_stress_by_region.png")
plt.close()

# 4. Stress by income group
income_avg = latest.groupby("income_group")[TARGET].mean().sort_values(ascending=False)
plt.figure(figsize=(8, 4.5))
sns.barplot(x=income_avg.values, y=income_avg.index, hue=income_avg.index, palette="mako", legend=False)
plt.title(f"Average Stress Score by Income Group ({latest_year})")
plt.xlabel("Avg. stress score")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/04_stress_by_income.png")
plt.close()

# 5. Top 15 most-stressed countries (latest year)
top_stressed = latest.nlargest(15, TARGET)[["country_name", TARGET]].sort_values(TARGET)
plt.figure(figsize=(8, 6))
plt.barh(top_stressed["country_name"], top_stressed[TARGET], color="#c44e52")
plt.title(f"15 Most Economically Stressed Countries ({latest_year})")
plt.xlabel("Stress score")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/05_top_stressed_countries.png")
plt.close()

# 6. Correlation of raw indicators with stress
indicator_cols = ["gdp_growth", "inflation", "unemployment", "log_gdp_per_capita",
                    "food_production_index", "agricultural_land_pct",
                    "dietary_energy_supply_adequacy", TARGET]
plt.figure(figsize=(8, 7))
sns.heatmap(df[indicator_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Correlation: Raw Macro Indicators vs. Stress Score")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/06_indicator_correlation.png")
plt.close()

# 7. Inflation vs stress scatter
plt.figure(figsize=(7, 5))
sample = df.sample(min(3000, len(df)), random_state=42)
sns.scatterplot(data=sample, x="inflation", y=TARGET, alpha=0.4, color="#55a868")
plt.xlim(-10, 100)
plt.title("Inflation vs. Economic Stress Score")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/07_inflation_vs_stress.png")
plt.close()

# 8. Stress category counts over decades
cat_decade = df.dropna(subset=["stress_category"]).groupby(["decade", "stress_category"]).size().unstack(fill_value=0)
cat_decade = cat_decade[[c for c in ["Low", "Moderate", "High", "Severe"] if c in cat_decade.columns]]
cat_decade.plot(kind="bar", stacked=True, figsize=(10, 5), colormap="RdYlGn_r")
plt.title("Stress Category Mix by Decade")
plt.ylabel("Number of country-year observations")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/08_stress_category_by_decade.png")
plt.close()

summary = {
    "n_rows": int(len(df)),
    "n_countries": int(df["country_name"].nunique()),
    "year_range": [int(df["year"].min()), int(df["year"].max())],
    "avg_stress_score": round(float(df[TARGET].mean()), 2),
    "latest_year": int(latest_year),
    "most_stressed_country_latest": top_stressed.iloc[-1]["country_name"],
    "least_stressed_region_latest": region_avg.idxmin(),
    "most_stressed_region_latest": region_avg.idxmax(),
}
with open("reports/eda_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("EDA complete. Figures saved to reports/figures/")
print(json.dumps(summary, indent=2))
