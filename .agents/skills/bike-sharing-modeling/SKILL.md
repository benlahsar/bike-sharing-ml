---
name: bike-sharing-modeling
description: >-
  Build, train, evaluate, and diagnose the Linear Regression pipeline for hourly
  bike rental prediction (cnt) on data/hour.csv. Use this skill when splitting data
  chronologically, configuring leak-free scikit-learn preprocessing, comparing
  against a mean baseline, computing MAE/MSE/RMSE/R², or generating diagnostic
  plots and coefficient interpretations.
---

# Bike Sharing Modeling & Evaluation

Follow this procedure for preprocessing, training, baseline comparison, and diagnostics.

## Steps

1. **Feature Selection & Leakage Prevention**
   - Separate target `y = df["cnt"]`.
   - Drop target-leaking columns (`casual`, `registered`) and raw identifiers (`instant`, `dteday`) from `X`.
   - Justify any feature engineering (e.g., cyclical sin/cos encoding for `hr`, `mnth`, `weekday`, or one-hot encoding for categorical variables `season`, `weathersit`, `hr`, `weekday`, `mnth`; dropping `atemp` or `temp` if addressing multicollinearity).

2. **Chronological Train/Test Split**
   - Sort by chronological order (`dteday`, `hr` or `instant`) if not already guaranteed.
   - Split **chronologically** (80% earliest rows for training, 20% latest rows for testing)—**never** use `train_test_split(..., shuffle=True)`.
   - Document the exact split index and date ranges of train vs. test sets.

3. **Leak-Free Preprocessing Pipeline**
   - Build a scikit-learn `ColumnTransformer` + `Pipeline` with `LinearRegression()`.
   - Encode categorical features (e.g., `OneHotEncoder(drop="first", handle_unknown="ignore")`) and scale/transform numerical or cyclical features inside the pipeline.
   - Fit the pipeline **only** on `(X_train, y_train)`.

4. **Baseline & Model Evaluation**
   - Fit a `DummyRegressor(strategy="mean")` baseline on `(X_train, y_train)`.
   - Evaluate both the baseline and `LinearRegression` pipeline on the test set using:
     - **MAE** (`mean_absolute_error`)
     - **MSE** (`mean_squared_error`)
     - **RMSE** (`root_mean_squared_error`)
     - **R²** (`r2_score`)
   - Export metrics (e.g., JSON or CSV) to `results/metrics/`.

5. **Diagnostics & Interpretation**
   - Generate and save diagnostic plots to `results/figures/`:
     - Actual vs. predicted `cnt` (with `y = x` reference line).
     - Residual distribution (histogram / KDE).
     - Residuals vs. predicted values (check heteroscedasticity, non-linearity, negative predictions).
   - Inspect model coefficients (`.coef_`, `.intercept_`) mapped to transformed feature names (`get_feature_names_out()`) and interpret them conditional on other features.

## Validation

- Verify `casual` and `registered` are absent from `X.columns`.
- Verify `train.index.max() < test.index.min()` (or `max(train dteday, hr) < min(test dteday, hr)`).
- Confirm metrics files exist in `results/metrics/` and diagnostic plots exist in `results/figures/`.
- Report only metrics and observations produced by the actual run.
