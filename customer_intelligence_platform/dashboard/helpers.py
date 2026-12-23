import io
import json
from pathlib import Path
from typing import Dict

import pandas as pd
import streamlit as st

from config import PROCESSED_DATA_DIR, REPORTS_DIR, SAMPLE_DATA_DIR


def _read_csv_safe(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _read_parquet_safe(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def load_dashboard_data() -> Dict[str, object]:
    """Load persisted reports and processed datasets for dashboard rendering."""
    manifest_path = SAMPLE_DATA_DIR / "dataset_manifest.json"
    manifest_info: Dict[str, object] = {}
    if manifest_path.exists():
        try:
            manifest_info = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest_info = {}

    inventory_summary = _read_csv_safe(REPORTS_DIR / "inventory_summary.csv")
    data_origin = "SYNTHETIC_SAMPLE"
    if not inventory_summary.empty and "data_origin" in inventory_summary.columns:
        data_origin = str(inventory_summary["data_origin"].iloc[0])
    elif manifest_info:
        data_origin = str(manifest_info.get("data_origin", "SYNTHETIC_SAMPLE"))

    return {
        "data_origin": data_origin,
        "manifest": manifest_info,
        "inventory_summary": inventory_summary,
        "schema_mapping": _read_csv_safe(REPORTS_DIR / "schema_mapping.csv"),
        "column_profile": _read_csv_safe(REPORTS_DIR / "column_profile.csv"),
        "referential_integrity": _read_csv_safe(REPORTS_DIR / "referential_integrity.csv"),
        "data_quality_issues": _read_csv_safe(REPORTS_DIR / "data_quality_issues.csv"),
        "customer_inventory": _read_csv_safe(REPORTS_DIR / "customer_inventory_report.csv"),
        "cleaning_audit": _read_csv_safe(REPORTS_DIR / "data_cleaning_audit.csv"),
        "customer_features_eval": _read_csv_safe(REPORTS_DIR / "customer_feature_dataset.csv"),
        "churn_validation_metrics": _read_csv_safe(REPORTS_DIR / "churn_validation_metrics.csv"),
        "churn_model_comparison": _read_csv_safe(REPORTS_DIR / "churn_model_comparison.csv"),
        "churn_predictions": _read_csv_safe(REPORTS_DIR / "churn_predictions.csv"),
        "churn_calibration": _read_csv_safe(REPORTS_DIR / "churn_calibration_analysis.csv"),
        "churn_feature_importance": _read_csv_safe(REPORTS_DIR / "churn_feature_importance.csv"),
        "segmentation_k_eval": _read_csv_safe(REPORTS_DIR / "segmentation_k_evaluation.csv"),
        "segmentation_summary": _read_csv_safe(REPORTS_DIR / "customer_segmentation_summary.csv"),
        "segmentation_assignments": _read_csv_safe(REPORTS_DIR / "customer_segmentation_assignments.csv"),
        "clv_model_comparison": _read_csv_safe(REPORTS_DIR / "clv_model_comparison.csv"),
        "clv_forecasts": _read_csv_safe(REPORTS_DIR / "clv_forecasts.csv"),
        "clv_by_segment": _read_csv_safe(REPORTS_DIR / "clv_by_segment.csv"),
        "clv_horizon_summary": _read_csv_safe(REPORTS_DIR / "clv_horizon_summary.csv"),
        "temporal_cohort_schedule": _read_csv_safe(REPORTS_DIR / "temporal_cohort_schedule.csv"),
        "temporal_role_summary": _read_csv_safe(REPORTS_DIR / "temporal_role_summary.csv"),
        "temporal_calendar_metrics": _read_csv_safe(REPORTS_DIR / "temporal_calendar_cohort_metrics.csv"),
        "temporal_acquisition_metrics": _read_csv_safe(REPORTS_DIR / "temporal_acquisition_cohort_metrics.csv"),
        "temporal_vintage_groups": _read_csv_safe(REPORTS_DIR / "temporal_acquisition_vintage_groups.csv"),
        "temporal_excluded_customers": _read_csv_safe(REPORTS_DIR / "temporal_excluded_customers.csv"),
        "consolidated_comparison": _read_csv_safe(REPORTS_DIR / "consolidated_model_comparison.csv"),
        "business_insights": _read_csv_safe(REPORTS_DIR / "business_insights_summary.csv"),
        "customer_master": _read_csv_safe(REPORTS_DIR / "customer_intelligence_master.csv"),
        "transactions_clean": _read_parquet_safe(PROCESSED_DATA_DIR / "transactions_clean.parquet"),
        "engagement_clean": _read_parquet_safe(PROCESSED_DATA_DIR / "engagement_clean.parquet"),
        "churn_clean": _read_parquet_safe(PROCESSED_DATA_DIR / "churn_clean.parquet"),
    }


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame into UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    """Serialize one or more DataFrames into an in-memory Excel workbook."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            safe_name = sheet_name[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)
    buffer.seek(0)
    return buffer.getvalue()


def render_export_buttons(
    label_prefix: str,
    df: pd.DataFrame,
    file_stem: str,
    key_prefix: str,
) -> None:
    """Render side-by-side CSV and Excel download buttons for a report DataFrame."""
    if df.empty:
        return
    col_csv, col_xlsx = st.columns(2)
    with col_csv:
        st.download_button(
            label=f"Download {label_prefix} (CSV)",
            data=dataframe_to_csv_bytes(df),
            file_name=f"{file_stem}.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv",
        )
    with col_xlsx:
        st.download_button(
            label=f"Download {label_prefix} (Excel)",
            data=dataframe_to_excel_bytes({file_stem: df}),
            file_name=f"{file_stem}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"{key_prefix}_xlsx",
        )


def render_data_origin_banner(data_origin: str) -> None:
    """Display an unambiguous banner showing whether the active data is synthetic or uploaded."""
    if data_origin == "SYNTHETIC_SAMPLE":
        st.info(
            "Active Mode: SYNTHETIC_SAMPLE — Clearly identified multi-table test data generated in data/sample/ for reproducible pipeline verification."
        )
    else:
        st.success(f"Active Mode: {data_origin} — Using user-provided customer datasets.")
