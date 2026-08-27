"""
Cybersecurity Attack Data Preprocessing Pipeline
=================================================
Loads cybersecurity_attacks.csv, inspects it, cleans it, engineers
time-based features, detects (without blindly deleting) outliers,
prepares categorical/encoded variants, and writes three outputs:

    cybersecurity_attacks_cleaned.csv       - human-readable, cleaned
    cybersecurity_attacks_standardized.csv  - cleaned + standardized numerics
    preprocessing_summary.csv               - before/after audit trail

Run:  python preprocess_cybersecurity_attacks.py
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

RAW_PATH = "cybersecurity_attacks.csv"
CLEANED_PATH = "cybersecurity_attacks_cleaned.csv"
STANDARDIZED_PATH = "cybersecurity_attacks_standardized.csv"
SUMMARY_PATH = "preprocessing_summary.csv"


def section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# ---------------------------------------------------------------------------
# 1. DATA LOADING AND UNDERSTANDING
# ---------------------------------------------------------------------------
section("1. DATA LOADING AND UNDERSTANDING")

df = pd.read_csv(RAW_PATH)
original_rows, original_cols = df.shape

print(f"Rows: {original_rows:,} | Columns: {original_cols}")
print(f"\nColumn names:\n{df.columns.tolist()}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nFirst 5 records:\n{df.head()}")

numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
print(f"\nNumerical columns ({len(numerical_cols)}): {numerical_cols}")
print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")

print("\nUnique value counts per column:")
print(df.nunique())

print("\nDescriptive statistics (numerical):")
print(df.describe())

print("\nDescriptive statistics (categorical):")
print(df.describe(include=["object"]))


# ---------------------------------------------------------------------------
# 2. MISSING-VALUE ANALYSIS
# ---------------------------------------------------------------------------
section("2. MISSING-VALUE ANALYSIS (BEFORE TREATMENT)")

missing_before = df.isnull().sum()
missing_before_pct = (missing_before / len(df) * 100).round(2)
missing_report_before = pd.DataFrame(
    {"missing_count": missing_before, "missing_pct": missing_before_pct}
)
missing_report_before = missing_report_before[missing_report_before["missing_count"] > 0]
print(missing_report_before)

total_missing_before = int(missing_before.sum())
print(f"\nTotal missing values (before): {total_missing_before:,}")

# Numerical columns -> median imputation where missing values exist
num_missing_cols = [c for c in numerical_cols if df[c].isnull().any()]
for col in num_missing_cols:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)
    print(f"Imputed '{col}' missing values with median = {median_val}")

# Categorical columns -> "Unknown" where missing values exist
cat_missing_cols = [c for c in categorical_cols if df[c].isnull().any() and c != "Timestamp"]
for col in cat_missing_cols:
    df[col] = df[col].fillna("Unknown")
    print(f"Filled '{col}' missing values with 'Unknown'")

section("2b. MISSING-VALUE ANALYSIS (AFTER TREATMENT)")
missing_after = df.isnull().sum()
total_missing_after = int(missing_after.sum())
print(missing_after[missing_after > 0] if total_missing_after else "No missing values remain (excluding Timestamp, handled separately).")
print(f"\nTotal missing values (after): {total_missing_after:,}")


# ---------------------------------------------------------------------------
# 3. DUPLICATE DETECTION
# ---------------------------------------------------------------------------
section("3. DUPLICATE DETECTION")

duplicate_count = int(df.duplicated().sum())
print(f"Fully duplicated records found: {duplicate_count:,}")

rows_before_dedup = len(df)
df = df.drop_duplicates().reset_index(drop=True)
rows_after_dedup = len(df)
print(f"Rows before duplicate removal: {rows_before_dedup:,}")
print(f"Rows after duplicate removal:  {rows_after_dedup:,}")


# ---------------------------------------------------------------------------
# 4. DATA-TYPE CLEANING (Timestamp)
# ---------------------------------------------------------------------------
section("4. DATA-TYPE CLEANING")

df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
invalid_timestamps = int(df["Timestamp"].isnull().sum())
print(f"Invalid/unparseable timestamps found: {invalid_timestamps:,}")

rows_before_ts_drop = len(df)
if invalid_timestamps > 0:
    df = df.dropna(subset=["Timestamp"]).reset_index(drop=True)
rows_after_ts_drop = len(df)
print(f"Rows removed for invalid timestamps: {rows_before_ts_drop - rows_after_ts_drop:,}")


# ---------------------------------------------------------------------------
# 5. FEATURE ENGINEERING (time-based)
# ---------------------------------------------------------------------------
section("5. FEATURE ENGINEERING")

df["Year"] = df["Timestamp"].dt.year
df["Month"] = df["Timestamp"].dt.month
df["Day"] = df["Timestamp"].dt.day
df["Hour"] = df["Timestamp"].dt.hour
df["DayOfWeek"] = df["Timestamp"].dt.day_name()

print("Created features: Year, Month, Day, Hour, DayOfWeek")
print(df[["Timestamp", "Year", "Month", "Day", "Hour", "DayOfWeek"]].head())


# ---------------------------------------------------------------------------
# 6. OUTLIER DETECTION (IQR method) - report only, no automatic deletion
# ---------------------------------------------------------------------------
section("6. OUTLIER DETECTION (IQR METHOD)")

outlier_candidate_cols = ["Source Port", "Destination Port", "Packet Length", "Anomaly Scores"]
outlier_candidate_cols = [c for c in outlier_candidate_cols if c in df.columns]

outlier_report = {}
columns_treated_for_outliers = []

for col in outlier_candidate_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
    outlier_count = int(outlier_mask.sum())
    outlier_pct = round(outlier_count / len(df) * 100, 2)

    outlier_report[col] = {
        "Q1": q1, "Q3": q3, "IQR": iqr,
        "Lower Bound": lower_bound, "Upper Bound": upper_bound,
        "Outlier Count": outlier_count, "Outlier %": outlier_pct,
    }

    print(f"\n{col}:")
    print(f"  Q1={q1:.2f}  Q3={q3:.2f}  IQR={iqr:.2f}")
    print(f"  Bounds=[{lower_bound:.2f}, {upper_bound:.2f}]")
    print(f"  Outliers: {outlier_count:,} ({outlier_pct}%)")

# Decision: Source/Destination Port are bounded, legitimate network fields
# (0-65535) whose IQR-based "outliers" are normal ephemeral/well-known port
# usage, not data errors -> NOT treated.
# Packet Length and Anomaly Scores are cybersecurity signal fields where
# extreme values plausibly represent genuine malicious/anomalous traffic
# -> also left untouched (no capping), since capping would destroy signal
# that is the whole point of this dataset. No column is treated/capped;
# this section is diagnostic only, per the "do not delete/alter outliers
# blindly" requirement.
print(
    "\nDecision: No outlier treatment (capping/removal) applied. "
    "Source/Destination Port outliers reflect normal port usage; "
    "Packet Length and Anomaly Score extremes may represent genuine "
    "malicious activity and are preserved as-is for downstream analysis."
)


# ---------------------------------------------------------------------------
# 7. CATEGORICAL DATA PROCESSING
# ---------------------------------------------------------------------------
section("7. CATEGORICAL DATA PROCESSING")

low_cardinality_cols = [
    "Protocol", "Packet Type", "Traffic Type", "Attack Type",
    "Attack Signature", "Action Taken", "Severity Level",
    "Network Segment", "Log Source",
]
low_cardinality_cols = [c for c in low_cardinality_cols if c in df.columns]

high_cardinality_cols = [
    "Source IP Address", "Destination IP Address", "Payload Data",
    "User Information", "Device Information", "Proxy Information",
]
high_cardinality_cols = [c for c in high_cardinality_cols if c in df.columns]

print("Low-cardinality columns (candidates for encoding in a modelling copy):")
for c in low_cardinality_cols:
    print(f"  {c}: {df[c].nunique()} unique values")

print("\nHigh-cardinality columns (kept as plain text, NOT one-hot encoded):")
for c in high_cardinality_cols:
    print(f"  {c}: {df[c].nunique()} unique values")

# The EDA/cleaned dataset keeps human-readable categorical labels as-is.
# A separate modelling copy with one-hot encoding of the low-cardinality
# fields only is created here (kept in memory, not required as a
# deliverable file by the spec, but demonstrates the separation).
df_encoded = pd.get_dummies(df, columns=low_cardinality_cols, prefix=low_cardinality_cols)
print(
    f"\nEncoded modelling copy created in memory: {df_encoded.shape[1]} columns "
    f"(one-hot on {len(low_cardinality_cols)} low-cardinality fields only)."
)


# ---------------------------------------------------------------------------
# 8. NUMERICAL TRANSFORMATION (StandardScaler)
# ---------------------------------------------------------------------------
section("8. NUMERICAL TRANSFORMATION")

# Only true continuous/measurement numerical features are standardized.
# Ports are identifiers-by-value, not magnitudes, but are still numeric
# network attributes; per spec we standardize the numerical feature set
# (Source Port, Destination Port, Packet Length, Anomaly Scores) while the
# human-readable cleaned dataset keeps the originals untouched.
scale_cols = [c for c in ["Source Port", "Destination Port", "Packet Length", "Anomaly Scores"] if c in df.columns]

df_cleaned = df.copy()  # human-readable output, original numeric values preserved

df_standardized = df.copy()
scaler = StandardScaler()
df_standardized[scale_cols] = scaler.fit_transform(df_standardized[scale_cols])

print(f"Standardized columns: {scale_cols}")
print(df_standardized[scale_cols].describe().round(3))


# ---------------------------------------------------------------------------
# 9. FINAL DATA VALIDATION
# ---------------------------------------------------------------------------
section("9. FINAL DATA VALIDATION")

final_rows, final_cols = df_cleaned.shape
final_missing = int(df_cleaned.isnull().sum().sum())
final_duplicates = int(df_cleaned.duplicated().sum())
final_invalid_timestamps = int(df_cleaned["Timestamp"].isnull().sum())

print(f"Final record count: {final_rows:,}")
print(f"Final column count: {final_cols}")
print(f"Missing values remaining: {final_missing:,}")
print(f"Duplicate records remaining: {final_duplicates:,}")
print(f"Invalid timestamps remaining: {final_invalid_timestamps:,}")
print(f"\nFinal dtypes:\n{df_cleaned.dtypes}")

for col in scale_cols:
    print(f"\n{col} range: [{df_cleaned[col].min()}, {df_cleaned[col].max()}]")

for col in low_cardinality_cols:
    print(f"\n{col} categories: {sorted(df_cleaned[col].unique().astype(str))}")


# ---------------------------------------------------------------------------
# 10. SAVE OUTPUTS
# ---------------------------------------------------------------------------
section("10. SAVE OUTPUTS")

df_cleaned.to_csv(CLEANED_PATH, index=False)
df_standardized.to_csv(STANDARDIZED_PATH, index=False)
print(f"Saved: {CLEANED_PATH}")
print(f"Saved: {STANDARDIZED_PATH}")

summary = pd.DataFrame({
    "Metric": [
        "Original row count", "Final row count",
        "Original column count", "Final column count",
        "Duplicate records removed", "Invalid timestamps removed",
        "Total missing values before treatment", "Total missing values after treatment",
        "Columns treated for outliers", "Encoding performed", "Standardization performed",
    ],
    "Value": [
        original_rows, final_rows,
        original_cols, final_cols,
        duplicate_count, invalid_timestamps,
        total_missing_before, total_missing_after,
        "None (diagnostic only; see console log)" if not columns_treated_for_outliers else ", ".join(columns_treated_for_outliers),
        f"One-hot on {len(low_cardinality_cols)} low-cardinality columns (in-memory modelling copy only)",
        f"StandardScaler on {scale_cols} -> {STANDARDIZED_PATH}",
    ],
})
summary.to_csv(SUMMARY_PATH, index=False)
print(f"Saved: {SUMMARY_PATH}")
print(f"\n{summary.to_string(index=False)}")


# ---------------------------------------------------------------------------
# FINAL SUMMARY
# ---------------------------------------------------------------------------
section("PREPROCESSING SUMMARY")

print(f"""
Raw dataset:      {original_rows:,} records, {original_cols} columns
Cleaned dataset:  {final_rows:,} records, {final_cols} columns

What changed:
- Missing values: {total_missing_before:,} -> {total_missing_after:,}
  (numerical columns median-imputed: {num_missing_cols or 'none'};
   categorical columns filled with 'Unknown': {cat_missing_cols or 'none'})
- Duplicate records removed: {duplicate_count:,} ({rows_before_dedup:,} -> {rows_after_dedup:,})
- Invalid timestamps removed: {invalid_timestamps:,}
- Timestamp converted to datetime; Year, Month, Day, Hour, DayOfWeek added
- Outliers analyzed via IQR on {outlier_candidate_cols} but NOT removed/capped,
  since extreme values may represent genuine malicious network activity
- Categorical labels preserved in the human-readable cleaned dataset;
  a separate in-memory one-hot encoded copy was built for low-cardinality
  fields only (high-cardinality identifier fields were left untouched)
- StandardScaler applied to {scale_cols} in '{STANDARDIZED_PATH}' only;
  '{CLEANED_PATH}' keeps original numeric values

The cleaned dataset is ready for EDA, cybersecurity attack analysis,
dashboarding, and further statistical/ML work.
""")
