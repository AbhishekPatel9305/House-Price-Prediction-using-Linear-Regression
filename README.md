# HomeValue Studio — End-to-End Real Estate Valuation

Leak-free machine learning pipeline and interactive **Streamlit valuation app** for residential real estate pricing.

## What's Inside
- **Leak-free multi-model benchmark (`src/housing/train.py`):** 5-fold cross-validation comparing `LinearRegression`, `Ridge (log-target)`, `RandomForest (log-target)`, and `HistGradientBoosting (log-target)` with `ColumnTransformer` imputation, scaling, and one-hot encoding.
- **Domain feature engineering (`src/housing/features.py`):** `TotalSF`, `TotalBath`, `HouseAge`, `YearsSinceRemod`, `IsRemodeled`, and `QualityXArea`.
- **Interactive Streamlit UI (`app.py`):**
  - Single-home estimator with **80% confidence interval** and neighborhood comparison
  - 5-fold CV leaderboard + permutation feature importance chart
  - Market analytics by neighborhood
  - **Batch CSV valuation** with template download and scored CSV export
  - Optional upload for any real Kaggle Ames-compatible `train.csv`
- **Automated CI & tests:** `pytest` unit/integration suite verified via GitHub Actions.

> **Dataset note:** The previous `train.csv` file in this repository was accidentally populated with git command text. It has been replaced by a deterministic Ames-inspired sample dataset generator (`src/housing/data.py`), and users can upload any real Ames `train.csv` directly via `--data` or the Streamlit sidebar.

## Quickstart

```bash
pip install -r requirements.txt
python house_price_prediction.py
streamlit run app.py
```

## Run Tests

```bash
pytest -v
```

## Deployment

- **Streamlit Community Cloud (free):** [Deploy app.py](https://share.streamlit.io/deploy?repository=AbhishekPatel9305/House-Price-Prediction-using-Linear-Regression&branch=main&mainModule=app.py)
- **Render (Docker):** [Deploy to Render](https://render.com/deploy?repo=https://github.com/AbhishekPatel9305/House-Price-Prediction-using-Linear-Regression)
- **Local Docker:**

```bash
docker build -t homevalue-studio .
docker run --rm -p 8501:8501 homevalue-studio
```
