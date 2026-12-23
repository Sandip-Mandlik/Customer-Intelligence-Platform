from pathlib import Path
from typing import Dict

import plotly.express as px
import streamlit as st

from config import REPORTS_DIR
from dashboard.helpers import render_data_origin_banner, render_export_buttons


def render_overview_page(data: Dict[str, object]) -> None:
    """Render Page 1: Executive Overview with KPIs, value/risk charts, insights, and exports."""
    st.header("Executive Overview")
    render_data_origin_banner(str(data["data_origin"]))

    master_df = data["customer_master"]
    inventory_summary = data["inventory_summary"]
    consolidated_df = data["consolidated_comparison"]
    insights_df = data["business_insights"]
    clv_by_seg_df = data["clv_by_segment"]

    if master_df.empty:
        st.warning("Pipeline outputs are not generated yet. Click 'Run Full Pipeline' in the sidebar.")
        return

    churn_row = inventory_summary[inventory_summary["dataset"] == "churn"] if not inventory_summary.empty else None
    tx_row = inventory_summary[inventory_summary["dataset"] == "transactions"] if not inventory_summary.empty else None

    total_master_customers = int(churn_row["total_records"].iloc[0]) if churn_row is not None and not churn_row.empty else len(master_df)
    total_transactions = int(tx_row["total_records"].iloc[0]) if tx_row is not None and not tx_row.empty else 0
    eval_customers = len(master_df)
    observed_churn_rate = float(master_df["churn_target"].mean()) if "churn_target" in master_df.columns else 0.0
    active_predicted = int((master_df["predicted_churn_class"] == 0).sum())
    at_risk_customers = int((master_df["risk_tier"] == "High Risk").sum())
    avg_hist_value = float(master_df["historical_customer_value"].mean())
    total_pred_clv = float(master_df["predicted_future_clv"].sum())
    total_expected_clv = float(master_df["total_expected_clv"].sum())

    row1_cols = st.columns(4)
    row1_cols[0].metric("Total Customers (Master / Eval)", f"{total_master_customers:,} / {eval_customers:,}")
    row1_cols[1].metric("Total Transactions (Raw)", f"{total_transactions:,}")
    row1_cols[2].metric("Eval Cohort Churn Rate", f"{observed_churn_rate:.2%}")
    row1_cols[3].metric("Predicted Active / High-Risk", f"{active_predicted:,} / {at_risk_customers:,}")

    row2_cols = st.columns(3)
    row2_cols[0].metric("Avg Historical Customer Value", f"${avg_hist_value:,.2f}")
    row2_cols[1].metric("Predicted Total Future CLV", f"${total_pred_clv:,.2f}")
    row2_cols[2].metric("Total Expected CLV", f"${total_expected_clv:,.2f}")

    st.divider()
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        risk_seg = (
            master_df.groupby(["segment_label", "risk_tier"], as_index=False)
            .size()
            .rename(columns={"size": "customers"})
        )
        fig_risk = px.bar(
            risk_seg,
            x="segment_label",
            y="customers",
            color="risk_tier",
            barmode="stack",
            title="Customer Segments by Predicted Churn Risk Tier",
            color_discrete_map={"Low Risk": "#2ca02c", "Medium Risk": "#ff7f0e", "High Risk": "#d62728"},
        )
        fig_risk.update_layout(xaxis_title="Segment", yaxis_title="Customers")
        st.plotly_chart(fig_risk, width="stretch")

    with chart_col2:
        if not clv_by_seg_df.empty:
            fig_clv = px.bar(
                clv_by_seg_df,
                x="segment_label",
                y=["avg_historical_customer_value", "avg_predicted_future_clv"],
                barmode="stack",
                title="Average Historical vs Predicted Future CLV by Segment",
            )
            fig_clv.update_layout(xaxis_title="Segment", yaxis_title="Value ($)", legend_title="Component")
            st.plotly_chart(fig_clv, width="stretch")

    st.subheader("Business Findings & Recommendations")
    if not insights_df.empty:
        st.dataframe(insights_df, width="stretch", hide_index=True)

    st.subheader("Consolidated Model Comparison")
    if not consolidated_df.empty:
        st.dataframe(consolidated_df, width="stretch", hide_index=True)

    st.subheader("Reports & Downloads")
    render_export_buttons("Model Performance Comparison", consolidated_df, "consolidated_model_comparison", "overview_comp")
    render_export_buttons("Customer Intelligence Master", master_df, "customer_intelligence_master", "overview_master")

    consolidated_xlsx_path = Path(REPORTS_DIR / "customer_intelligence_consolidated_report.xlsx")
    if consolidated_xlsx_path.exists():
        st.download_button(
            label="Download Complete Multi-Sheet Executive Workbook (Excel)",
            data=consolidated_xlsx_path.read_bytes(),
            file_name="customer_intelligence_consolidated_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="overview_full_excel",
        )
