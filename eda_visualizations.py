"""
Cybersecurity Attack Data - EDA Visualizations
===============================================
Reads the cleaned dataset produced by preprocess_cybersecurity_attacks.py
and generates exploratory charts saved as PNG files under ./eda_plots/.

Run:  python eda_visualizations.py
Requires: cybersecurity_attacks_cleaned.csv (run the preprocessing
script first if it doesn't exist yet).
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

CLEANED_PATH = "cybersecurity_attacks_cleaned.csv"
RAW_PATH = "cybersecurity_attacks.csv"
OUTPUT_DIR = "eda_plots"

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

os.makedirs(OUTPUT_DIR, exist_ok=True)


def savefig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(CLEANED_PATH, parse_dates=["Timestamp"])
df_raw = pd.read_csv(RAW_PATH)

# ---------------------------------------------------------------------------
# 1. Missing-value heatmap (BEFORE treatment, from raw data)
# ---------------------------------------------------------------------------
plt.figure(figsize=(12, 6))
sns.heatmap(df_raw.isnull(), cbar=False, cmap="rocket_r", yticklabels=False)
plt.title("Missing Values Heatmap (Raw Dataset, Before Treatment)")
plt.xlabel("Column")
savefig("01_missing_values_heatmap.png")

missing_pct = (df_raw.isnull().sum() / len(df_raw) * 100).sort_values(ascending=False)
missing_pct = missing_pct[missing_pct > 0]
plt.figure(figsize=(10, 5))
sns.barplot(x=missing_pct.values, y=missing_pct.index, hue=missing_pct.index,
            palette="rocket", legend=False)
plt.title("Missing Value Percentage by Column (Raw Dataset)")
plt.xlabel("% Missing")
plt.ylabel("")
savefig("02_missing_values_by_column.png")

# ---------------------------------------------------------------------------
# 2. Categorical distributions
# ---------------------------------------------------------------------------
categorical_fields = [
    "Attack Type", "Protocol", "Traffic Type", "Action Taken",
    "Severity Level", "Packet Type", "Network Segment",
    "Attack Signature", "Log Source",
]
categorical_fields = [c for c in categorical_fields if c in df.columns]

fig, axes = plt.subplots(3, 3, figsize=(16, 13))
axes = axes.flatten()
for ax, col in zip(axes, categorical_fields):
    order = df[col].value_counts().index
    sns.countplot(data=df, y=col, order=order, hue=col, palette="viridis",
                  legend=False, ax=ax)
    ax.set_title(col)
    ax.set_xlabel("Count")
    ax.set_ylabel("")
for ax in axes[len(categorical_fields):]:
    ax.axis("off")
fig.suptitle("Categorical Field Distributions", fontsize=16, y=1.02)
savefig("03_categorical_distributions.png")

# ---------------------------------------------------------------------------
# 3. Numerical distributions with IQR outlier bounds marked
# ---------------------------------------------------------------------------
numeric_fields = ["Source Port", "Destination Port", "Packet Length", "Anomaly Scores"]
numeric_fields = [c for c in numeric_fields if c in df.columns]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
for ax, col in zip(axes, numeric_fields):
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    sns.histplot(df[col], bins=40, kde=True, color="steelblue", ax=ax)
    ax.axvline(lower, color="red", linestyle="--", linewidth=1, label="IQR lower bound")
    ax.axvline(upper, color="red", linestyle="--", linewidth=1, label="IQR upper bound")
    ax.set_title(f"{col} Distribution")
    ax.legend(fontsize=8)
fig.suptitle("Numerical Feature Distributions (IQR Bounds Marked, Not Removed)", fontsize=15, y=1.02)
savefig("04_numerical_distributions.png")

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
for ax, col in zip(axes, numeric_fields):
    sns.boxplot(y=df[col], color="lightseagreen", ax=ax)
    ax.set_title(col)
fig.suptitle("Boxplots - Outlier Visualization", fontsize=15, y=1.03)
savefig("05_numerical_boxplots.png")

# ---------------------------------------------------------------------------
# 4. Time-based attack patterns
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

hourly = df.groupby("Hour").size()
sns.lineplot(x=hourly.index, y=hourly.values, marker="o", ax=axes[0, 0], color="darkorange")
axes[0, 0].set_title("Attacks by Hour of Day")
axes[0, 0].set_xlabel("Hour")
axes[0, 0].set_ylabel("Attack Count")

day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow = df["DayOfWeek"].value_counts().reindex(day_order)
sns.barplot(x=dow.index, y=dow.values, hue=dow.index, palette="magma",
            legend=False, ax=axes[0, 1])
axes[0, 1].set_title("Attacks by Day of Week")
axes[0, 1].set_xlabel("")
axes[0, 1].set_ylabel("Attack Count")
axes[0, 1].tick_params(axis="x", rotation=30)

monthly = df.groupby("Month").size()
sns.barplot(x=monthly.index, y=monthly.values, hue=monthly.index, palette="crest",
            legend=False, ax=axes[1, 0])
axes[1, 0].set_title("Attacks by Month")
axes[1, 0].set_xlabel("Month")
axes[1, 0].set_ylabel("Attack Count")

daily_trend = df.set_index("Timestamp").resample("D").size()
axes[1, 1].plot(daily_trend.index, daily_trend.values, color="teal", linewidth=1)
axes[1, 1].set_title("Daily Attack Volume Trend")
axes[1, 1].set_xlabel("Date")
axes[1, 1].set_ylabel("Attack Count")
axes[1, 1].tick_params(axis="x", rotation=30)

fig.suptitle("Time-Based Attack Patterns", fontsize=16, y=1.02)
savefig("06_time_based_patterns.png")

# ---------------------------------------------------------------------------
# 5. Attack Type vs Severity Level (cross-tab heatmap)
# ---------------------------------------------------------------------------
if "Attack Type" in df.columns and "Severity Level" in df.columns:
    cross = pd.crosstab(df["Attack Type"], df["Severity Level"])
    plt.figure(figsize=(7, 5))
    sns.heatmap(cross, annot=True, fmt="d", cmap="YlOrRd")
    plt.title("Attack Type vs Severity Level")
    savefig("07_attacktype_vs_severity.png")

# ---------------------------------------------------------------------------
# 6. Correlation heatmap of numeric features
# ---------------------------------------------------------------------------
corr = df[numeric_fields].corr()
plt.figure(figsize=(6, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, vmin=-1, vmax=1)
plt.title("Correlation Heatmap - Numerical Features")
savefig("08_correlation_heatmap.png")

# ---------------------------------------------------------------------------
# 7. Anomaly Scores by Attack Type
# ---------------------------------------------------------------------------
if "Attack Type" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="Attack Type", y="Anomaly Scores", hue="Attack Type",
                palette="Set2", legend=False)
    plt.title("Anomaly Scores by Attack Type")
    savefig("09_anomaly_scores_by_attacktype.png")

print(f"\nAll EDA visualizations saved to ./{OUTPUT_DIR}/")
