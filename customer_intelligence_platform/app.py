from pathlib import Path
from typing import Optional

import streamlit as st

from config import RAW_DATA_DIR, ensure_project_directories, get_default_config
from dashboard.churn_analysis import render_churn_analysis_page
from dashboard.clv_analysis import render_clv_analysis_page
from dashboard.cohort_validation import render_cohort_validation_page
from dashboard.data_inventory import render_data_inventory_page
from dashboard.helpers import load_dashboard_data
from dashboard.overview import render_overview_page
from dashboard.segmentation import render_segmentation_page
from modules.evaluation import run_full_platform_pipeline
from modules.synthetic_data import generate_synthetic_datasets


st.set_page_config(
    page_title="Customer Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _save_uploaded_file(uploaded_file, target_stem: str) -> Path:
    ensure_project_directories()
    suffix = Path(uploaded_file.name).suffix.lower() or ".csv"
    dest_path = RAW_DATA_DIR / f"{target_stem}{suffix}"
    dest_path.write_bytes(uploaded_file.getbuffer())
    return dest_path


def _configure_and_run_pipeline(
    data_source_choice: str,
    tx_path: Optional[Path],
    eng_path: Optional[Path],
    churn_path: Optional[Path],
    obs_days: int,
    pred_days: int,
    inactivity_days: int,
    churn_mode: str,
    clv_horizon: int,
    k_choice: str,
) -> None:
    if data_source_choice == "Upload Custom CSV / Parquet Files":
        if tx_path is None or eng_path is None or churn_path is None:
            st.sidebar.error("Upload Transactions, Engagement, and Churn Labels files before running.")
            return
        cfg = get_default_config("real")
        cfg.transactions_path = tx_path
        cfg.engagement_path = eng_path
        cfg.churn_path = churn_path
    else:
        cfg = get_default_config("synthetic")
        if not cfg.transactions_path.exists():
            generate_synthetic_datasets(cfg.synthetic)

    cfg.temporal.observation_window_days = int(obs_days)
    cfg.temporal.prediction_window_days = int(pred_days)
    cfg.temporal.churn_inactivity_threshold_days = int(inactivity_days)
    cfg.temporal.churn_definition_mode = churn_mode
    cfg.temporal.clv_forecast_horizon_days = int(clv_horizon)
    cfg.default_n_clusters = None if k_choice == "Auto (Silhouette)" else int(k_choice)

    with st.spinner("Running full Customer Intelligence pipeline (cleaning, cohorts, churn, segmentation, CLV, validation)..."):
        run_full_platform_pipeline(cfg, save_outputs=True)
    st.sidebar.success("Pipeline completed and reports updated.")


def main() -> None:
    """Launch the multi-page Customer Intelligence Platform Streamlit application."""
    st.sidebar.title("Customer Intelligence")

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Executive Overview",
            "Data Inventory",
            "Customer Churn Analysis",
            "Customer Segmentation",
            "CLV Forecasting",
            "Temporal Validation",
        ],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Pipeline Configuration")

    data_source_choice = st.sidebar.radio(
        "Dataset Source",
        options=["Synthetic Test Mode (data/sample)", "Upload Custom CSV / Parquet Files"],
    )

    tx_path: Optional[Path] = None
    eng_path: Optional[Path] = None
    churn_path: Optional[Path] = None

    if data_source_choice == "Upload Custom CSV / Parquet Files":
        up_tx = st.sidebar.file_uploader("Transactions (.csv / .parquet)", type=["csv", "parquet"], key="up_tx")
        up_eng = st.sidebar.file_uploader("Engagement (.csv / .parquet)", type=["csv", "parquet"], key="up_eng")
        up_churn = st.sidebar.file_uploader("Churn Labels (.csv / .parquet)", type=["csv", "parquet"], key="up_churn")
        if up_tx is not None:
            tx_path = _save_uploaded_file(up_tx, "transactions")
        if up_eng is not None:
            eng_path = _save_uploaded_file(up_eng, "engagement")
        if up_churn is not None:
            churn_path = _save_uploaded_file(up_churn, "churn_labels")

    obs_days = st.sidebar.slider("Observation Window (days)", min_value=60, max_value=365, value=180, step=30)
    pred_days = st.sidebar.slider("Prediction Window (days)", min_value=30, max_value=180, value=90, step=30)
    inactivity_days = st.sidebar.slider("Churn Inactivity Threshold (days)", min_value=30, max_value=180, value=90, step=15)
    churn_mode = st.sidebar.selectbox("Churn Definition Mode", options=["hybrid", "subscription_label", "inactivity"])
    clv_horizon = st.sidebar.selectbox("CLV Forecast Horizon (days)", options=[90, 180, 365], index=0)
    k_choice = st.sidebar.selectbox("Segmentation Clusters (k)", options=["Auto (Silhouette)", "4", "5", "6", "7", "8"])

    if st.sidebar.button("Run Full Pipeline", type="primary"):
        _configure_and_run_pipeline(
            data_source_choice,
            tx_path,
            eng_path,
            churn_path,
            obs_days,
            pred_days,
            inactivity_days,
            churn_mode,
            clv_horizon,
            k_choice,
        )

    data = load_dashboard_data()

    page_renderers = {
        "Executive Overview": render_overview_page,
        "Data Inventory": render_data_inventory_page,
        "Customer Churn Analysis": render_churn_analysis_page,
        "Customer Segmentation": render_segmentation_page,
        "CLV Forecasting": render_clv_analysis_page,
        "Temporal Validation": render_cohort_validation_page,
    }
    page_renderers[page](data)


if __name__ == "__main__":
    main()
