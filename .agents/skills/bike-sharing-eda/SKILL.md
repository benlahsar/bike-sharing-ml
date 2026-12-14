---
name: bike-sharing-eda
description: >-
  Perform Exploratory Data Analysis (EDA) on the UCI Bike Sharing hourly dataset
  (data/hour.csv). Use this skill when inspecting dataset dimensions, checking data
  quality, analyzing temporal/weather patterns, checking multicollinearity, or
  generating EDA figures for results/figures/.
---

# Bike Sharing EDA

Follow this procedure when conducting or updating Exploratory Data Analysis on `data/hour.csv`.

## Steps

1. **Load and Inspect Schema**
   - Load `data/hour.csv` with `pandas.read_csv`.
   - Verify expected shape (17,379 rows, 17 columns) and inspect `dtypes`, head/tail, and summary statistics (`describe()`).
   - Confirm chronological ordering via `dteday` and `hr` (or `instant`).

2. **Data Quality & Leakage Checks**
   - Check for missing values (`isna().sum()`) and duplicate rows (`duplicated().sum()`).
   - Verify the target identity `cnt == casual + registered` across all rows.
   - Document that `casual` and `registered` are target components and must be excluded from modeling features, and note identifier/date columns (`instant`, `dteday`).

3. **Univariate & Temporal Pattern Analysis**
   - Inspect the distribution of `cnt` (mean, median, skewness, outliers).
   - Analyze rental demand across:
     - Hour of day (`hr`: 0–23), comparing `workingday == 1` vs. `workingday == 0` (commute peaks vs. weekend leisure).
     - Day of week (`weekday`), month (`mnth`), year (`yr`: 2011 vs. 2012), `season` (1–4), and `holiday`.

4. **Weather & Multicollinearity Analysis**
   - Analyze `cnt` across `weathersit` categories (1–4; note if category 4 has very few observations).
   - Examine relationships between `cnt` and normalized weather variables (`temp`, `atemp`, `hum`, `windspeed`).
   - Compute a correlation matrix for numerical features and check multicollinearity—especially between `temp` and `atemp`.

5. **Export Figures & Record Findings**
   - Save clear, labeled plots (title, axis labels, units/legend) to `results/figures/` (create the directory if needed).
   - Record only observations directly supported by printed outputs and generated plots.

## Validation

- Confirm all EDA cells/scripts execute cleanly via `uv run` with zero errors.
- Verify that exported plot files exist in `results/figures/` and are non-empty.
