from __future__ import annotations

import pandas as pd

NUMERIC_FEATURES = [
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
    "TotalSF",
    "TotalBath",
    "HouseAge",
    "YearsSinceRemod",
    "IsRemodeled",
    "QualityXArea",
]
CATEGORICAL_FEATURES = ["Neighborhood"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def engineer_features(df: pd.DataFrame, reference_year: int = 2026) -> pd.DataFrame:
    """Create leak-free domain features from raw property attributes."""
    out = df.copy()
    bsmt = pd.to_numeric(out["TotalBsmtSF"], errors="coerce").fillna(0.0)
    liv = pd.to_numeric(out["GrLivArea"], errors="coerce").fillna(0.0)
    full_bath = pd.to_numeric(out["FullBath"], errors="coerce").fillna(0.0)
    half_bath = pd.to_numeric(out["HalfBath"], errors="coerce").fillna(0.0)
    year_built = pd.to_numeric(out["YearBuilt"], errors="coerce").fillna(1985)
    year_remod = pd.to_numeric(out["YearRemodAdd"], errors="coerce").fillna(year_built)
    qual = pd.to_numeric(out["OverallQual"], errors="coerce").fillna(5.0)

    out["TotalSF"] = liv + bsmt
    out["TotalBath"] = full_bath + 0.5 * half_bath
    out["HouseAge"] = (reference_year - year_built).clip(lower=0)
    out["YearsSinceRemod"] = (reference_year - year_remod).clip(lower=0)
    out["IsRemodeled"] = (year_remod > year_built).astype(float)
    out["QualityXArea"] = qual * liv
    return out
