from __future__ import annotations

import numpy as np
import pandas as pd

NEIGHBORHOODS = {
    "Meadowbrook": 1.18,
    "Oakridge": 1.32,
    "Riverside": 1.05,
    "OldTown": 0.86,
    "CollegePark": 0.96,
    "ClearCreek": 1.12,
    "Northgate": 1.24,
    "PineHill": 0.92,
}

BASE_COLUMNS = [
    "GrLivArea",
    "TotalBsmtSF",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "BedroomAbvGr",
    "FullBath",
    "HalfBath",
    "GarageCars",
    "YearBuilt",
    "YearRemodAdd",
    "Neighborhood",
]
TARGET_COLUMN = "SalePrice"


def generate_sample_dataset(n_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic Ames-inspired housing dataset for reproducible runs.

    Clearly labeled as synthetic sample data; users can swap in the real Kaggle
    Ames `train.csv` via the CLI (`--data path/to/train.csv`) or Streamlit UI.
    """
    rng = np.random.default_rng(seed)
    names = list(NEIGHBORHOODS.keys())
    neighborhood = rng.choice(names, size=n_samples)
    mult = np.array([NEIGHBORHOODS[n] for n in neighborhood])

    overall_qual = np.clip(rng.normal(6.1, 1.35, n_samples).round().astype(int), 2, 10)
    overall_cond = np.clip(rng.normal(5.5, 1.05, n_samples).round().astype(int), 2, 9)
    gr_liv_area = np.clip(rng.normal(1520, 480, n_samples).round().astype(int), 580, 3800)
    total_bsmt_sf = np.clip((gr_liv_area * rng.uniform(0.45, 0.95, n_samples)).round().astype(int), 0, 2600)
    lot_area = np.clip(rng.lognormal(9.12, 0.42, n_samples).round().astype(int), 2200, 32000)

    bedrooms = np.clip((gr_liv_area / 520 + rng.normal(0.2, 0.65, n_samples)).round().astype(int), 1, 6)
    full_bath = np.clip((gr_liv_area / 880 + rng.normal(0.1, 0.45, n_samples)).round().astype(int), 1, 4)
    half_bath = rng.choice([0, 1, 2], size=n_samples, p=[0.6, 0.36, 0.04])
    garage_cars = np.clip((overall_qual / 3.2 + rng.normal(0.0, 0.55, n_samples)).round().astype(int), 0, 4)

    year_built = rng.integers(1945, 2025, size=n_samples)
    remod_offset = rng.integers(0, 28, size=n_samples)
    year_remod = np.minimum(2025, year_built + remod_offset)

    age = 2026 - year_built
    years_since_remod = 2026 - year_remod

    log_price = (
        10.55
        + 0.00028 * gr_liv_area
        + 0.00014 * total_bsmt_sf
        + 0.000006 * np.minimum(lot_area, 20000)
        + 0.105 * overall_qual
        + 0.028 * overall_cond
        + 0.032 * bedrooms
        + 0.068 * full_bath
        + 0.032 * half_bath
        + 0.058 * garage_cars
        - 0.0022 * age
        - 0.0018 * years_since_remod
        + np.log(mult)
        + rng.normal(0.0, 0.095, n_samples)
    )
    sale_price = np.round(np.exp(log_price), -2).astype(int)

    df = pd.DataFrame(
        {
            "GrLivArea": gr_liv_area,
            "TotalBsmtSF": total_bsmt_sf,
            "LotArea": lot_area,
            "OverallQual": overall_qual,
            "OverallCond": overall_cond,
            "BedroomAbvGr": bedrooms,
            "FullBath": full_bath,
            "HalfBath": half_bath,
            "GarageCars": garage_cars,
            "YearBuilt": year_built,
            "YearRemodAdd": year_remod,
            "Neighborhood": neighborhood,
            "SalePrice": sale_price,
        }
    )

    # Inject a small realistic missing-value rate to exercise imputation pipelines
    miss_idx = rng.choice(n_samples, size=max(4, n_samples // 40), replace=False)
    df.loc[miss_idx[: len(miss_idx) // 2], "TotalBsmtSF"] = np.nan
    df.loc[miss_idx[len(miss_idx) // 2 :], "GarageCars"] = np.nan
    return df


def validate_dataset(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    required = list(BASE_COLUMNS) + ([TARGET_COLUMN] if require_target else [])
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df.copy()
