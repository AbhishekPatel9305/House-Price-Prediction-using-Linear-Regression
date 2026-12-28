from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.housing import (
    NEIGHBORHOODS,
    generate_sample_dataset,
    predict_dataframe,
    train_and_benchmark,
)

st.set_page_config(
    page_title="HomeValue Studio — Real Estate ML Valuation",
    page_icon="🏠",
    layout="wide",
)


@st.cache_resource(show_spinner="Training & cross-validating 4 regression models...")
def get_trained_state(csv_bytes: bytes | None = None):
    if csv_bytes is not None:
        from io import BytesIO

        df = pd.read_csv(BytesIO(csv_bytes))
        source = f"Uploaded CSV ({len(df)} homes)"
    else:
        sample_path = Path("data/housing_sample.csv")
        if sample_path.exists():
            df = pd.read_csv(sample_path)
            source = f"Built-in Ames-inspired sample ({len(df)} homes)"
        else:
            df = generate_sample_dataset(n_samples=600, seed=42)
            source = "Generated Ames-inspired sample (600 homes)"
    summary = train_and_benchmark(df, cv_splits=5)
    return df, summary, source


st.title("HomeValue Studio")
st.caption("Leak-free real estate valuation, 4-model CV benchmark, confidence bands, and batch CSV scoring.")

with st.sidebar:
    st.subheader("Dataset")
    uploaded_train = st.file_uploader(
        "Optional: upload Ames-compatible training CSV",
        type=["csv"],
        key="train_csv",
    )
    train_bytes = uploaded_train.getvalue() if uploaded_train is not None else None

try:
    df, summary, source_label = get_trained_state(train_bytes)
except ValueError as exc:
    st.error(f"Uploaded dataset invalid: {exc}")
    st.stop()

st.caption(f"Active dataset: **{source_label}** · Best model: **{summary.best_model_name}**")

m = summary.holdout_metrics
k1, k2, k3, k4 = st.columns(4)
k1.metric("Holdout R²", f"{m['r2']:.4f}")
k2.metric("Holdout RMSE", f"${m['rmse']:,.0f}")
k3.metric("Holdout MAE", f"${m['mae']:,.0f}")
k4.metric("Holdout MAPE", f"{m['mape']:.2f}%")

tab_val, tab_bench, tab_market, tab_batch = st.tabs(
    ["Estimate Home", "Model Benchmark", "Market Analytics", "Batch CSV Valuation"]
)

with tab_val:
    c1, c2, c3 = st.columns(3)
    with c1:
        neighborhood = st.selectbox("Neighborhood", sorted(df["Neighborhood"].dropna().unique().tolist()))
        gr_liv_area = st.slider("Above-grade living area (sq ft)", 600, 3800, 1650, step=50)
        total_bsmt_sf = st.slider("Basement area (sq ft)", 0, 2600, 950, step=50)
        lot_area = st.slider("Lot size (sq ft)", 2500, 30000, 9200, step=250)
    with c2:
        overall_qual = st.slider("Overall quality (1–10)", 1, 10, 7)
        overall_cond = st.slider("Overall condition (1–10)", 1, 10, 6)
        bedrooms = st.slider("Bedrooms above grade", 1, 6, 3)
        garage_cars = st.slider("Garage capacity (cars)", 0, 4, 2)
    with c3:
        full_bath = st.slider("Full bathrooms", 1, 4, 2)
        half_bath = st.slider("Half bathrooms", 0, 2, 1)
        year_built = st.slider("Year built", 1945, 2025, 2006)
        year_remod = st.slider("Year remodeled", year_built, 2025, max(year_built, 2016))

    input_df = pd.DataFrame(
        [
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
            }
        ]
    )
    scored = predict_dataframe(summary, input_df).iloc[0]
    pred_price = scored["PredictedPrice"]
    ppsf = pred_price / max(gr_liv_area, 1)

    st.divider()
    r1, r2, r3 = st.columns(3)
    r1.metric("Estimated Market Value", f"${pred_price:,.0f}")
    r2.metric("80% Confidence Range", f"${scored['RangeLow']:,.0f} – ${scored['RangeHigh']:,.0f}")
    r3.metric("Price per Sq Ft", f"${ppsf:,.0f}/sf")

    if neighborhood in NEIGHBORHOODS:
        nb_avg = df.loc[df["Neighborhood"] == neighborhood, "SalePrice"].mean()
        diff_pct = ((pred_price - nb_avg) / max(nb_avg, 1)) * 100
        st.info(
            f"Compared to the **{neighborhood}** median/average (${nb_avg:,.0f}), "
            f"this home is **{diff_pct:+.1f}%**."
        )

with tab_bench:
    st.subheader("5-Fold Cross-Validation Leaderboard")
    st.dataframe(summary.cv_results, use_container_width=True, hide_index=True)
    st.subheader("Top 10 Permutation Feature Importances")
    st.bar_chart(summary.feature_importance.set_index("Feature")["Importance"])

with tab_market:
    st.subheader("Average Price by Neighborhood")
    nb_summary = (
        df.groupby("Neighborhood")["SalePrice"]
        .agg(Homes="count", **{"Mean Price": "mean", "Median Price": "median"})
        .reset_index()
        .sort_values("Mean Price", ascending=False)
    )
    st.bar_chart(nb_summary.set_index("Neighborhood")["Median Price"])
    st.dataframe(nb_summary, use_container_width=True, hide_index=True)

with tab_batch:
    st.subheader("Score Multiple Properties from CSV")
    sample_template = df.drop(columns=["SalePrice"], errors="ignore").head(5)
    st.download_button(
        "Download sample input CSV template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="housing_input_template.csv",
        mime="text/csv",
    )
    batch_file = st.file_uploader("Upload property CSV to score", type=["csv"], key="batch_csv")
    if batch_file is not None:
        try:
            batch_df = pd.read_csv(batch_file)
            scored_batch = predict_dataframe(summary, batch_df)
            st.dataframe(scored_batch, use_container_width=True, hide_index=True)
            st.download_button(
                "Download scored predictions CSV",
                data=scored_batch.to_csv(index=False).encode("utf-8"),
                file_name="scored_home_valuations.csv",
                mime="text/csv",
            )
        except ValueError as exc:
            st.error(f"Batch CSV error: {exc}")
