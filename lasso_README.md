# Lasso Regression on Hitters Data

Predicting baseball player **salaries** using **Lasso Regression** with automated alpha selection via **LassoCV**. Lasso's L1 penalty shrinks irrelevant coefficients to exactly zero, acting as a built-in feature selector.

---

## Overview

This notebook:

1. Loads and cleans the Hitters dataset (median imputation for missing salaries)
2. Encodes categorical features with one-hot encoding
3. Fits a baseline Lasso model (`alpha=1`)
4. Tunes `alpha` over 100 random candidates using 10-fold `LassoCV`
5. Evaluates the tuned model with RMSE and R²
6. Visualizes non-zero feature coefficients

---

## Project Structure

```
lasso-regression-hitters/
│
├── lasso_regression.ipynb   # Main notebook
├── Hitters.csv              # MLB Hitters dataset
├── requirements.txt         # Python dependencies
└── README.md
```

---

## Dataset

The `Hitters.csv` dataset contains MLB player statistics and salaries:

| Column     | Description                          |
|------------|--------------------------------------|
| AtBat      | Number of times at bat               |
| Hits       | Number of hits                       |
| HmRun      | Number of home runs                  |
| Runs       | Number of runs                       |
| RBI        | Runs batted in                       |
| Walks      | Number of walks                      |
| Years      | Years in the major leagues           |
| CAtBat     | Career at bats                       |
| League     | League (A / N) → encoded             |
| Division   | Division (E / W) → encoded           |
| NewLeague  | League at start of season → encoded  |
| **Salary** | **1987 annual salary in thousands (target)** |

---

## Workflow

```
Load Data → Impute Missing Salary → One-Hot Encode Categoricals
    → Train/Test Split → Baseline Lasso → LassoCV Tuning
        → Tuned Model → Evaluation → Coefficient Plot
```

---

## Results

| Model               | RMSE   | R²   |
|---------------------|--------|------|
| Lasso (alpha=1)     | ~330   | ~0.45|
| Lasso (best alpha)  | ~316   | ~0.49|

Lasso automatically zeroes out weak predictors, retaining only the most informative features.

---

## Getting Started

### Installation

```bash
git clone https://github.com/your-username/lasso-regression-hitters.git
cd lasso-regression-hitters
pip install -r requirements.txt
jupyter notebook lasso_regression.ipynb
```

---

## Requirements

```
numpy
pandas
matplotlib
scikit-learn
jupyter
```

---

## Key Fixes from Original Code

| Bug | Fix |
|-----|-----|
| `X_train, X_test = train_test_split(x, y, ...)` — lowercase `x` undefined | Changed to uppercase `X` (the prepared feature matrix) |
| `y_pred u lasso_model.predict(...)` — `u` instead of `=` | `y_pred = lasso_model.predict(X_test)` |
| `mp.sqrt(...)` — `mp` is not imported | `np.sqrt(...)` |
| `mean_squared_errer(...)` — typo | `mean_squared_error(...)` |
| `lasso_cv_model # LassoCV(...)` — entire line commented out | Removed `#` so the assignment executes |
| `max_iterm10000` — typo, missing `=` | `max_iter=10000` |
| `n_jobsz-1` — typo, `z` instead of `=` | `n_jobs=-1` |
| `alphas = mp.random...` — `mp` undefined | `np.random.randint(...)` |
| `y_traim` — typo | `y_train` |
| `Lasso().set_params(alpha=14)` — hardcoded alpha | Uses `lasso_cv_model.alpha_` dynamically |
| Missing R² on tuned model | Added `r2_score` for tuned model |
| No coefficient visualization | Added horizontal bar chart of Lasso coefficients |

---

## License

MIT License
