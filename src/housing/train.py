from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import TARGET_COLUMN, generate_sample_dataset, validate_dataset
from .features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, engineer_features


@dataclass
class TrainingSummary:
    best_model_name: str
    cv_results: pd.DataFrame
    holdout_metrics: dict[str, float]
    feature_importance: pd.DataFrame
    pipeline: Any
    interval_radius: float


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )


def get_candidate_models(random_state: int = 42) -> dict[str, Any]:
    return {
        "Linear Regression": LinearRegression(),
        "Ridge (log-target)": Ridge(alpha=10.0),
        "Random Forest (log-target)": RandomForestRegressor(
            n_estimators=180,
            max_depth=16,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoosting (log-target)": HistGradientBoostingRegressor(
            max_depth=6,
            learning_rate=0.06,
            max_iter=260,
            random_state=random_state,
        ),
    }


def _wrap_model(name: str, estimator: Any) -> Pipeline:
    pre = build_preprocessor()
    if "(log-target)" in name:
        model = TransformedTargetRegressor(
            regressor=estimator,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    else:
        model = estimator
    return Pipeline(steps=[("preprocessor", pre), ("model", model)])


def train_and_benchmark(
    df: pd.DataFrame,
    random_state: int = 42,
    cv_splits: int = 5,
    test_size: float = 0.2,
) -> TrainingSummary:
    clean_df = validate_dataset(df, require_target=True)
    feat_df = engineer_features(clean_df)
    X = feat_df[ALL_FEATURES]
    y = pd.to_numeric(clean_df[TARGET_COLUMN], errors="coerce").astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    rows = []
    pipelines: dict[str, Pipeline] = {}
    for name, est in get_candidate_models(random_state=random_state).items():
        pipe = _wrap_model(name, est)
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=kf,
            scoring={
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
                "r2": "r2",
            },
            n_jobs=-1,
        )
        rows.append(
            {
                "Model": name,
                "CV RMSE": float(-scores["test_rmse"].mean()),
                "CV MAE": float(-scores["test_mae"].mean()),
                "CV R2": float(scores["test_r2"].mean()),
                "RMSE Std": float(scores["test_rmse"].std()),
            }
        )
        pipelines[name] = pipe

    cv_results = pd.DataFrame(rows).sort_values("CV RMSE").reset_index(drop=True)
    best_name = str(cv_results.iloc[0]["Model"])
    best_pipe = pipelines[best_name]
    best_pipe.fit(X_train, y_train)

    y_pred = best_pipe.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))
    mape = float(np.mean(np.abs((y_test - y_pred) / np.maximum(y_test, 1.0))) * 100.0)
    residuals = np.abs(y_test.to_numpy() - y_pred)
    interval_radius = float(np.quantile(residuals, 0.80))

    perm = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=8, random_state=random_state, n_jobs=-1
    )
    feat_imp = (
        pd.DataFrame({"Feature": ALL_FEATURES, "Importance": perm.importances_mean})
        .sort_values("Importance", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    return TrainingSummary(
        best_model_name=best_name,
        cv_results=cv_results,
        holdout_metrics={"rmse": rmse, "mae": mae, "r2": r2, "mape": mape},
        feature_importance=feat_imp,
        pipeline=best_pipe,
        interval_radius=interval_radius,
    )


def predict_dataframe(summary: TrainingSummary, raw_df: pd.DataFrame) -> pd.DataFrame:
    validated = validate_dataset(raw_df, require_target=False)
    feat_df = engineer_features(validated)
    preds = summary.pipeline.predict(feat_df[ALL_FEATURES])
    out = validated.copy()
    out["PredictedPrice"] = np.round(preds, -2)
    out["RangeLow"] = np.round(np.maximum(0.0, preds - summary.interval_radius), -2)
    out["RangeHigh"] = np.round(preds + summary.interval_radius, -2)
    return out


def save_artifacts(summary: TrainingSummary, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(summary.pipeline, out_dir / "best_model.joblib")
    metadata = {
        "best_model_name": summary.best_model_name,
        "holdout_metrics": summary.holdout_metrics,
        "interval_radius": summary.interval_radius,
        "cv_results": summary.cv_results.to_dict(orient="records"),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_or_generate_dataset(data_path: Path | None) -> tuple[pd.DataFrame, str]:
    if data_path and data_path.exists():
        try:
            df = pd.read_csv(data_path)
            validate_dataset(df, require_target=True)
            return df, f"Loaded dataset: {data_path.name} ({len(df)} rows)"
        except ValueError:
            pass
    sample = generate_sample_dataset(n_samples=600, seed=42)
    return sample, "Using built-in Ames-inspired sample dataset (600 homes)"
