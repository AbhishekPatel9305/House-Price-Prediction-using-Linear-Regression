from __future__ import annotations

import pytest

from src.housing import (
    ALL_FEATURES,
    engineer_features,
    generate_sample_dataset,
    predict_dataframe,
    train_and_benchmark,
    validate_dataset,
)


def test_generate_sample_dataset_is_deterministic() -> None:
    a = generate_sample_dataset(n_samples=120, seed=7)
    b = generate_sample_dataset(n_samples=120, seed=7)
    assert a.equals(b)
    assert len(a) == 120
    assert "SalePrice" in a.columns


def test_feature_engineering_adds_expected_columns() -> None:
    df = generate_sample_dataset(n_samples=40, seed=1)
    feat = engineer_features(df)
    for col in ALL_FEATURES:
        assert col in feat.columns
    assert (feat["HouseAge"] >= 0).all()
    assert (feat["TotalSF"] >= feat["GrLivArea"]).all()


def test_validate_dataset_raises_on_missing_columns() -> None:
    df = generate_sample_dataset(n_samples=10).drop(columns=["GrLivArea"])
    with pytest.raises(ValueError, match="GrLivArea"):
        validate_dataset(df, require_target=True)


def test_train_benchmark_and_predict_end_to_end() -> None:
    df = generate_sample_dataset(n_samples=220, seed=42)
    summary = train_and_benchmark(df, cv_splits=3, test_size=0.2)
    assert len(summary.cv_results) == 4
    assert summary.holdout_metrics["r2"] > 0.75
    assert summary.interval_radius > 0

    scored = predict_dataframe(summary, df.drop(columns=["SalePrice"]).head(5))
    assert {"PredictedPrice", "RangeLow", "RangeHigh"}.issubset(scored.columns)
    assert (scored["RangeHigh"] > scored["RangeLow"]).all()
    assert (scored["PredictedPrice"] > 0).all()
