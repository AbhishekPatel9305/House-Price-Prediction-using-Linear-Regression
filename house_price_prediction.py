from __future__ import annotations

import argparse
from pathlib import Path

from src.housing import load_or_generate_dataset, save_artifacts, train_and_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark regression models and save the best house price estimator."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/housing_sample.csv"),
        help="Path to Ames-compatible CSV dataset (falls back to synthetic sample if missing).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models"),
        help="Directory to write best_model.joblib and metrics.json.",
    )
    parser.add_argument("--cv", type=int, default=5, help="Number of CV folds.")
    args = parser.parse_args()

    df, source_msg = load_or_generate_dataset(args.data)
    print(source_msg)
    summary = train_and_benchmark(df, cv_splits=args.cv)
    save_artifacts(summary, args.out)

    print("\n=== Cross-Validation Benchmark ===")
    print(summary.cv_results.to_string(index=False))
    print(f"\nBest Model: {summary.best_model_name}")
    m = summary.holdout_metrics
    print(
        f"Holdout -> RMSE: ${m['rmse']:,.0f} | MAE: ${m['mae']:,.0f} | "
        f"R2: {m['r2']:.4f} | MAPE: {m['mape']:.2f}%"
    )
    print(f"80% Prediction Interval: +/- ${summary.interval_radius:,.0f}")
    print(f"\nSaved artifacts to {args.out.resolve()}")


if __name__ == "__main__":
    main()
