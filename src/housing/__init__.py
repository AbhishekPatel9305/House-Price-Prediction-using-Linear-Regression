"""Real Estate Valuation Platform — ML Training & Benchmark Package."""

from .data import BASE_COLUMNS, NEIGHBORHOODS, TARGET_COLUMN, generate_sample_dataset, validate_dataset
from .features import ALL_FEATURES, engineer_features
from .train import TrainingSummary, load_or_generate_dataset, predict_dataframe, save_artifacts, train_and_benchmark

__all__ = [
    "ALL_FEATURES",
    "BASE_COLUMNS",
    "NEIGHBORHOODS",
    "TARGET_COLUMN",
    "TrainingSummary",
    "engineer_features",
    "generate_sample_dataset",
    "load_or_generate_dataset",
    "predict_dataframe",
    "save_artifacts",
    "train_and_benchmark",
    "validate_dataset",
]
