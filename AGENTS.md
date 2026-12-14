# AGENTS.md

Project-level instructions for AI agents working in `bike-sharing-ml`.

## Project Overview

- **Goal:** Predict hourly bike rental demand (`cnt`) using **Linear Regression** on the UCI Bike Sharing Dataset (`data/hour.csv`), investigating how temporal and weather conditions influence demand.
- **Scope:** Regression-only academic ML project. Do not introduce classification tasks, unrelated web/app development, or complex black-box models unless explicitly requested by the user.
- **Environment:** Python >= 3.11 managed with `uv` (`.python-version`, `pyproject.toml`, `uv.lock`). Always run Python, Jupyter, and scripts via `uv run ...` (e.g., `uv run python ...`, `uv run jupyter ...`).

## Repository Layout

- `data/` — Raw dataset files (`hour.csv`, `day.csv`, `Readme.txt`). Primary dataset is `data/hour.csv` (17,379 hourly records). Never modify raw data files in place.
- `notebooks/` — Exploratory and modeling Jupyter notebooks (e.g., `01_bike_sharing_demand_prediction.ipynb`).
- `src/bike_sharing_ml/` — Reusable Python modules/scripts if extracted from notebooks.
- `results/figures/` — Exported EDA and diagnostic plots.
- `results/metrics/` — Exported evaluation metrics (baseline vs. Linear Regression).

## Strict ML & Data Integrity Rules

1. **Prevent Target Leakage:**
   - The target is `cnt = casual + registered`.
   - **Never** include `casual` or `registered` as input features.
   - Remove identifier/raw date columns (`instant`, `dteday`) from model features unless explicitly extracting valid non-leaking features.
2. **Chronological Split Only:**
   - Observations are time-ordered. **Never** use a random train/test split.
   - Use a chronological split (80% earlier observations for training, 20% later observations for testing) and keep the test set untouched during EDA, feature selection, and preprocessing fitting.
3. **Fit Preprocessing on Training Data Only:**
   - Use scikit-learn `Pipeline` and `ColumnTransformer` so scalers, encoders, and transformers are fit strictly on `X_train` and only `.transform()` is applied to `X_test`.
4. **Baseline Comparison & Required Metrics:**
   - Always compare `LinearRegression` against a simple baseline (e.g., `DummyRegressor(strategy="mean")` on training `cnt`).
   - Report **MAE**, **MSE**, **RMSE**, and **R²**.
5. **Evidence-Based Reporting:**
   - Never fabricate, assume, or hardcode metrics, EDA findings, or plot observations. Only report values directly observed from executed code outputs.
   - Set random seeds (`random_state`) for any stochastic operations and keep notebook execution order sequential and reproducible.

## Available Project Skills

Use the specialized skills in `.agents/skills/` when performing corresponding tasks:
- `bike-sharing-eda` — Dataset inspection, data quality checks, and EDA visualizations for `data/hour.csv`.
- `bike-sharing-modeling` — Chronological splitting, leak-free preprocessing pipelines, Linear Regression training, baseline comparison, and diagnostic plotting.
- `notebook-uv-workflow` — Running Python scripts and executing/verifying Jupyter notebooks reproducibly with `uv`.
