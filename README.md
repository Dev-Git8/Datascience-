# Cybersecurity Attack Data — Preprocessing & EDA

A complete, reproducible Python pipeline that turns a raw, messy cybersecurity
attack log (~40,000 records) into a clean, analysis-ready dataset, plus a
set of exploratory visualizations that surface the main patterns in the data.

This project is deliberately scoped to **data preprocessing and exploratory
analysis** — it does not build a predictive model.

---

## Table of Contents

- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Pipeline Details](#pipeline-details)
  1. [Data Loading & Understanding](#1-data-loading--understanding)
  2. [Missing-Value Analysis & Treatment](#2-missing-value-analysis--treatment)
  3. [Duplicate Detection](#3-duplicate-detection)
  4. [Data-Type Cleaning](#4-data-type-cleaning)
  5. [Feature Engineering](#5-feature-engineering)
  6. [Outlier Detection](#6-outlier-detection)
  7. [Categorical Data Processing](#7-categorical-data-processing)
  8. [Numerical Transformation](#8-numerical-transformation)
  9. [Final Validation](#9-final-validation)
  10. [Outputs](#10-outputs)
- [Exploratory Visualizations](#exploratory-visualizations)
- [Design Decisions](#design-decisions)
- [License](#license)

---

## Dataset

`cybersecurity_attacks.csv` — **40,000 records × 25 columns**, simulating
network traffic and intrusion/attack events.

| Category | Columns |
|---|---|
| Network | `Source IP Address`, `Destination IP Address`, `Source Port`, `Destination Port`, `Protocol` |
| Traffic | `Packet Length`, `Packet Type`, `Traffic Type`, `Payload Data` |
| Detection | `Malware Indicators`, `Anomaly Scores`, `Alerts/Warnings`, `Attack Type`, `Attack Signature` |
| Response | `Action Taken`, `Severity Level` |
| Context | `User Information`, `Device Information`, `Network Segment`, `Proxy Information` |
| Logging | `Firewall Logs`, `IDS/IPS Alerts`, `Log Source`, `Location` |
| Time | `Timestamp` |

The raw file contains real data-quality issues — missing values across
several columns, mixed timestamp formats, and a wide spread of numerical
ranges — that the pipeline explicitly detects and handles rather than
assuming away.

> **Note:** the raw and generated CSV files are **not committed** to this
> repository (they're large — 17–21 MB each). See [How to Run](#how-to-run)
> to regenerate them locally. Place `cybersecurity_attacks.csv` in the repo
> root before running the scripts.

---

## Project Structure

```
.
├── preprocess_cybersecurity_attacks.py   # Main preprocessing pipeline
├── eda_visualizations.py                 # Generates EDA charts from the cleaned data
├── eda_plots/                            # Output charts (PNG, committed)
│   ├── 01_missing_values_heatmap.png
│   ├── 02_missing_values_by_column.png
│   ├── 03_categorical_distributions.png
│   ├── 04_numerical_distributions.png
│   ├── 05_numerical_boxplots.png
│   ├── 06_time_based_patterns.png
│   ├── 07_attacktype_vs_severity.png
│   ├── 08_correlation_heatmap.png
│   └── 09_anomaly_scores_by_attacktype.png
├── preprocessing_summary.csv             # Before/after audit trail (committed)
├── cybersecurity_attacks.csv             # Raw data (gitignored — add locally)
├── cybersecurity_attacks_cleaned.csv     # Generated (gitignored)
├── cybersecurity_attacks_standardized.csv# Generated (gitignored)
├── .gitignore
└── README.md
```

---

## Requirements

- Python 3.9+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

Install everything with:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## How to Run

1. Place `cybersecurity_attacks.csv` in the project root.
2. Run the preprocessing pipeline:

   ```bash
   python preprocess_cybersecurity_attacks.py
   ```

   This prints a full step-by-step report to the console and writes:
   - `cybersecurity_attacks_cleaned.csv`
   - `cybersecurity_attacks_standardized.csv`
   - `preprocessing_summary.csv`

3. Generate the EDA charts from the cleaned dataset:

   ```bash
   python eda_visualizations.py
   ```

   This writes 9 PNG charts to `eda_plots/`.

Optional — capture the console report to a log file:

```bash
python preprocess_cybersecurity_attacks.py > preprocessing_log.txt
```

---

## Pipeline Details

### 1. Data Loading & Understanding

Loads the CSV with pandas and programmatically inspects it — shape, column
names, dtypes, first 5 rows, numerical vs. categorical columns, unique-value
counts, and descriptive statistics. Nothing about the schema is assumed in
advance.

### 2. Missing-Value Analysis & Treatment

- Reports missing count and percentage **per column**, before and after treatment.
- **Numerical** columns → median imputation (robust to skew/outliers).
- **Categorical** columns → filled with `"Unknown"` (preserves the record
  instead of discarding it).
- Rows are **never dropped** just because they have missing values — the
  dataset has too many partially-missing-but-otherwise-valid records for
  that to be appropriate.

In this dataset, all missing values were found in categorical columns
(`Malware Indicators`, `Alerts/Warnings`, `Proxy Information`,
`Firewall Logs`, `IDS/IPS Alerts`) — ~99,929 missing cells total, resolved
to 0.

### 3. Duplicate Detection

Checks for **fully duplicated rows** (every column identical) and reports
the count before/after removal. Records that merely share an IP, timestamp,
or attack type are **not** treated as duplicates — those are legitimate
repeated observations in network traffic.

### 4. Data-Type Cleaning

Converts `Timestamp` to proper `datetime` using `pd.to_datetime(..., errors="coerce")`,
so malformed values become `NaT` instead of crashing the pipeline. The count
of invalid timestamps is reported, and only genuinely invalid rows are
dropped (there is no fallback guessing of a broken timestamp's real value).

### 5. Feature Engineering

Derives five time-based features from `Timestamp`, keeping the original
column intact:

- `Year`
- `Month`
- `Day`
- `Hour`
- `DayOfWeek`

These support the temporal analysis in the [Exploratory Visualizations](#exploratory-visualizations)
section and any future dashboarding.

### 6. Outlier Detection

Applies the **IQR method** (`Q1`, `Q3`, `IQR`, lower/upper bound, outlier
count and percentage) to `Source Port`, `Destination Port`, `Packet Length`,
and `Anomaly Scores`.

**No automatic deletion or capping is applied.** This is security data —
an extreme packet length or anomaly score is often exactly the signal a
security analyst is looking for, not noise. Bounds are computed and reported
for diagnostic purposes only; the reasoning is logged explicitly in the
pipeline output. See [Design Decisions](#design-decisions) for the full
rationale.

### 7. Categorical Data Processing

- **Low-cardinality** fields (`Protocol`, `Packet Type`, `Traffic Type`,
  `Attack Type`, `Attack Signature`, `Action Taken`, `Severity Level`,
  `Network Segment`, `Log Source`) keep their human-readable labels in the
  main cleaned dataset.
- **High-cardinality identifier** fields (`Source/Destination IP Address`,
  `Payload Data`, `User/Device Information`, `Proxy Information`) are left
  as plain text — one-hot encoding these would create tens of thousands of
  meaningless columns.
- A **separate, in-memory** one-hot-encoded copy is built from the
  low-cardinality fields only, to demonstrate how a downstream modelling
  dataset would be derived — kept isolated from the human-readable output.

### 8. Numerical Transformation

`StandardScaler` (mean 0, std 1) is applied to `Source Port`,
`Destination Port`, `Packet Length`, and `Anomaly Scores` — **only** in the
standardized output file. Identifiers and categorical fields are never
scaled. Two parallel CSVs are produced so neither use case (human-readable
analysis vs. ML-ready features) overwrites the other.

### 9. Final Validation

Re-checks record/column counts, missing values, duplicates, dtypes, invalid
timestamps, numerical ranges, and categorical value sets, then prints a
final preprocessing summary comparing the raw and cleaned dataset.

### 10. Outputs

| File | Description |
|---|---|
| `cybersecurity_attacks_cleaned.csv` | Human-readable, cleaned dataset with original numeric values preserved |
| `cybersecurity_attacks_standardized.csv` | Same dataset with numeric features standardized |
| `preprocessing_summary.csv` | Row/column counts, duplicates removed, missing values before/after, outlier/encoding/standardization notes |

---

## Exploratory Visualizations

Generated by `eda_visualizations.py` from the cleaned dataset, saved to
[`eda_plots/`](eda_plots).

| Chart | What it shows |
|---|---|
| `01_missing_values_heatmap.png` | Where missing values occurred in the raw data |
| `02_missing_values_by_column.png` | Missing-value percentage per affected column |
| `03_categorical_distributions.png` | Value counts across Attack Type, Protocol, Traffic Type, Severity Level, etc. |
| `04_numerical_distributions.png` | Distributions of Port/Packet Length/Anomaly Score with IQR bounds overlaid |
| `05_numerical_boxplots.png` | Boxplots highlighting spread and outliers for each numeric field |
| `06_time_based_patterns.png` | Attack volume by hour of day, day of week, month, and daily trend |
| `07_attacktype_vs_severity.png` | Cross-tab heatmap of Attack Type vs. Severity Level |
| `08_correlation_heatmap.png` | Correlation matrix across numeric features |
| `09_anomaly_scores_by_attacktype.png` | Anomaly Score spread broken out by Attack Type |

Example — time-based attack patterns:

![Time-based attack patterns](eda_plots/06_time_based_patterns.png)

---

## Design Decisions

A few choices in this pipeline are deliberate and worth calling out:

- **No blind row deletion for missing data.** With missing values
  concentrated in categorical fields, imputing `"Unknown"` preserves every
  record's other 24 attributes instead of discarding useful rows.
- **Outliers are reported, not removed.** In a cybersecurity dataset,
  "extreme" values (a very large packet, an unusually high anomaly score)
  are often the actual signal of interest. Automatically capping or
  deleting them would erase the exact events an analyst would want to
  investigate.
- **High-cardinality fields are never one-hot encoded.** Columns like IP
  addresses or free-text device/user info can have as many unique values as
  there are rows — encoding them would balloon the dataset to tens of
  thousands of near-useless columns.
- **Two separate output files instead of one.** Standardizing numeric
  features in place would make the "cleaned" dataset unreadable for humans
  doing EDA or building a dashboard. Keeping a raw-scale and a
  standardized copy means both audiences get exactly what they need.

---

## License

For educational and portfolio use.
