# Bike Sharing Demand Prediction Using Linear Regression

An academic Machine Learning project investigating how temporal and
weather conditions relate to hourly bike rental demand, using a **Linear
Regression** model.

## Research question

**How do temporal and weather conditions influence hourly bike rental
demand?**

## Objectives

-   Explore hourly bike rental data using Exploratory Data Analysis
    (EDA).
-   Identify rental patterns across hours, days, months, seasons, and
    weather conditions.
-   Prepare relevant features for regression.
-   Train a Linear Regression model to predict hourly rental demand.
-   Evaluate the model against a simple baseline.
-   Interpret results and discuss limitations.

## Dataset

This project uses the **UCI Bike Sharing Dataset**, specifically
`hour.csv`.

-   **Source:** [UCI Machine Learning Repository --- Bike Sharing
    Dataset](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset)
-   **Download:** [Dataset ZIP
    archive](https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip)
-   **Data context:** Capital Bikeshare system in Washington, D.C.,
    during 2011--2012.
-   **Target:** `cnt`, the total number of bike rentals per hour.

The archive contains `hour.csv`, `day.csv`, and a dataset description
file. This project focuses on `hour.csv`.

### Important: prevent target leakage

The target is calculated as:

``` text
cnt = casual + registered
```

Therefore, **`casual` and `registered` must not be used as input
features** when predicting `cnt`. Including them would leak the target
information and produce misleading evaluation results.

Inspect the dataset and its documentation before deciding which other
columns to retain or remove.

## Project scope

This is a **regression-only** project. It uses Linear Regression as the
single predictive model, with a mean-prediction baseline.

The workflow covers:

1.  Dataset inspection and EDA.
2.  Data cleaning and preprocessing.
3.  Feature selection and justified feature engineering.
4.  Chronological 80/20 train/test split.
5.  Leak-free preprocessing and Linear Regression training.
6.  Final evaluation against a mean-prediction baseline.
7.  Interpretation, diagnostics, and limitations.

Classification and unrelated application development are outside the
scope.

## Repository structure

Suggested structure:

``` text
bike-sharing-ml/
├── src/
│   ├── data/
│   │   └── hour.csv
│   └── notebooks/
│       └── eda.ipynb
├── results/
│   ├── figures/
│   └── metrics/
├── README.md
├── pyproject.toml
├── uv.lock
├── .python-version
└── .gitignore
```

Adjust filenames as the project develops. Store exported charts and
metrics in `results/`.

## Requirements

-   Python 3.12
-   [uv](https://docs.astral.sh/uv/)
-   Visual Studio Code (optional)
-   Jupyter

Python libraries:

-   pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   scikit-learn
-   Jupyter

## Setup

### 1. Clone the repository

``` bash
git clone <repository-url>
cd bike-sharing-ml
```

Replace `<repository-url>` with the actual Git repository URL.

### 2. Install dependencies

If `pyproject.toml` and `uv.lock` are already present:

``` bash
uv sync
```

To initialize the environment for the first time:

``` bash
uv init --bare
uv python pin 3.12
uv add pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 3. Download the dataset

Download and extract the [official UCI dataset ZIP
archive](https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip).
Place `hour.csv` inside `src/data/`.

Expected path:

``` text
src/data/hour.csv
```

### 4. Start Jupyter

``` bash
uv run jupyter lab
```

Open `src/notebooks/eda.ipynb`.

Execute the notebook from the repository root with:

``` bash
uv run jupyter nbconvert --to notebook --execute --inplace src/notebooks/eda.ipynb
```

Run Python scripts with:

``` bash
uv run python path/to/script.py
```

## Methodology

### 1. Exploratory Data Analysis

The analysis examines:

-   Dataset dimensions, columns, and data types.
-   Missing values, duplicate rows, and unusual observations.
-   Descriptive statistics and feature distributions.
-   Hourly, weekday, monthly, and seasonal demand patterns.
-   Relationships between weather conditions and rental demand.
-   Correlations between numerical variables.

Visualizations support observations. Conclusions must be based on actual
outputs rather than assumptions.

### 2. Preprocessing and feature engineering

The notebook performs EDA on the training period only. Preprocessing
decisions include:

-   Excluding target-leaking columns (`casual` and `registered`).
-   Excluding raw identifiers (`instant` and `dteday`).
-   One-hot encoding calendar and weather categories.
-   Excluding `atemp` after examining its strong multicollinearity with
    `temp`.

Scikit-learn `Pipeline` and `ColumnTransformer` ensure preprocessing is
fit on the training period only.

### 3. Training and testing strategy

Because observations are time-dependent, use a **chronological split**,
not a random split.

The notebook uses a chronological 80/20 split:

-   80% of the earliest observations for training.
-   20% of the latest observations for final testing.

Linear Regression has no project-level hyperparameter selection step,
so a separate validation set is not required. The test period remains
untouched until final evaluation.

Reserve the test set for final evaluation. Do not use it to fit
preprocessing steps or make modeling decisions.

### 4. Model

The notebook trains **LinearRegression**, implemented with
scikit-learn. A `DummyRegressor(strategy="mean")` provides a simple
reference baseline; it is not treated as a candidate predictive model.

It estimates a linear relationship between selected input features and
hourly rental demand. Its coefficients describe how the model's
prediction changes with each feature, conditional on the other included
features.

### 5. Evaluation

Evaluate the model using:

  -----------------------------------------------------------------------
  Metric                              Purpose
  ----------------------------------- -----------------------------------
  MAE                                 Average absolute prediction error,
                                      in rentals

  MSE                                 Average squared prediction error

  RMSE                                Error measure in the target's
                                      original unit; penalizes large
                                      errors more strongly

  R²                                  Proportion of target variance
                                      explained by the model, relative to
                                      a mean baseline
  -----------------------------------------------------------------------

Compare all three models with the mean-prediction baseline.

Useful diagnostic visualizations include:

-   Actual versus predicted rental counts.
-   Residual distribution.
-   Residuals versus predicted values.

## Results

Running the notebook exports Linear Regression and baseline test
metrics to `results/metrics/test_metrics.csv`, coefficients to
`results/metrics/linear_regression_coefficients.csv`, and diagnostic
figures to `results/figures/`. Metrics must be read from a fresh,
successful notebook execution; obsolete multi-model results are not
reported here.

## Limitations

-   The dataset represents one bike-sharing system in Washington, D.C.
-   The observations cover 2011--2012 and may not reflect current travel
    patterns or demand.
-   Findings may not generalize to other cities or periods.
-   Linear Regression may not capture nonlinear relationships or
    complex interactions.
-   Performance depends on selected features, preprocessing decisions,
    and the chronological evaluation period.
-   Observational relationships do not prove causation.

## Reproducibility

-   Keep dependency definitions in `pyproject.toml` and `uv.lock`.
-   Record the Python version in `.python-version`.
-   Document the chronological split and preprocessing decisions.
-   Set random seeds for operations that use randomness.
-   Keep notebook execution order consistent.
-   Do not include metrics or conclusions that cannot be reproduced.

## References

1.  Fanaee-T, H., & Gama, J. (2013). *Event labeling combining ensemble
    detectors and background knowledge*. Progress in Artificial
    Intelligence, 2, 113--127.
2.  UCI Machine Learning Repository. *Bike Sharing Dataset*.
    https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset
3.  scikit-learn documentation. https://scikit-learn.org/stable/

## Project status

**Notebook workflow implemented** --- EDA, chronological 80/20
splitting, Linear Regression, baseline comparison, final test metrics,
coefficient export, and diagnostic figures are defined in the notebook.

------------------------------------------------------------------------

**Academic subject:** Machine Learning\
**Task:** Regression\
**Algorithm:** LinearRegression (with DummyRegressor baseline)\
**Dataset:** UCI Bike Sharing Dataset (`hour.csv`)
