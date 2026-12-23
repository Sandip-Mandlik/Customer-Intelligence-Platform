from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.helpers import render_data_origin_banner, render_export_buttons


def render_clv_analysis_page(data: Dict[str, object]) -> None:
    """Render Page 5: Historical vs Predicted Future CLV, Segment Value, and Model Evaluation."""
    st.header("Customer Lifetime Value (CLV) Forecasting")
    render_data_origin_banner(str(data["data_origin"]))

    clv_preds = data["clv_forecasts"]
    clv_comp = data["clv_model_comparison"]
    clv_by_seg = data["clv_by_segment"]
    horizon_summary = data["clv_horizon_summary"]

    if clv_preds.empty or clv_comp.empty:
        st.warning("CLV forecast outputs not found. Run the pipeline from the sidebar.")
        return

    val_status = str(clv_preds["clv_validation_status"].iloc[0])
    horizon_days = int(clv_preds["clv_horizon_days"].iloc[0])
    best_model = str(clv_preds["best_clv_model"].iloc[0])

    if val_status == "VALIDATED_ON_MATURED_OUTCOMES":
        st.success(f"Validation Status: {val_status} ({horizon_days}-day horizon verified against actual future transactions using {best_model}).")
    else:
        st.warning(f"Validation Status: {val_status} ({horizon_days}-day forecast exceeds observable dataset end date; error metrics are omitted).")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Avg Historical Value", f"${clv_preds['historical_customer_value'].mean():,.2f}")
    k2.metric(f"Avg Predicted Future CLV ({horizon_days}d)", f"${clv_preds['predicted_future_clv'].mean():,.2f}")
    k3.metric("Avg Total Expected CLV", f"${clv_preds['total_expected_clv'].mean():,.2f}")
    k4.metric("Total Predicted Future CLV", f"${clv_preds['predicted_future_clv'].sum():,.2f}")

    c1, c2 = st.columns(2)
    with c1:
        fig_hist = px.histogram(
            clv_preds,
            x="predicted_future_clv",
            nbins=40,
            title=f"Predicted Future CLV Distribution ({horizon_days}d Horizon)",
        )
        fig_hist.update_layout(xaxis_title="Predicted Future CLV ($)", yaxis_title="Customers")
        st.plotly_chart(fig_hist, width="stretch")

    with c2:
        if not clv_by_seg.empty:
            fig_seg = px.bar(
                clv_by_seg,
                x="segment_label",
                y=["avg_historical_customer_value", "avg_predicted_future_clv"],
                barmode="stack",
                title="Historical vs Predicted Future CLV by Segment",
            )
            fig_seg.update_layout(xaxis_title="Segment", yaxis_title="Average Value ($)")
            st.plotly_chart(fig_seg, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        fig_hv = px.scatter(
            clv_preds,
            x="historical_customer_value",
            y="predicted_future_clv",
            color="segment_label",
            hover_data=["customer_id", "total_expected_clv", "rfm_score"],
            title="Historical Customer Value vs Forecasted Future CLV",
            opacity=0.7,
        )
        st.plotly_chart(fig_hv, width="stretch")

    with c4:
        if val_status == "VALIDATED_ON_MATURED_OUTCOMES" and clv_preds["actual_future_clv"].notna().all():
            max_axis = float(max(clv_preds["actual_future_clv"].quantile(0.99), clv_preds["predicted_future_clv"].quantile(0.99), 100.0))
            fig_avp = px.scatter(
                clv_preds,
                x="actual_future_clv",
                y="predicted_future_clv",
                color="segment_label",
                hover_data=["customer_id"],
                title=f"Actual vs Predicted Future Value ({best_model})",
                opacity=0.65,
            )
            fig_avp.add_trace(
                go.Scatter(x=[0, max_axis], y=[0, max_axis], mode="lines", name="Ideal (y=x)", line=dict(dash="dash", color="black"))
            )
            st.plotly_chart(fig_avp, width="stretch")
        else:
            st.info(f"Actual future value comparison is unavailable because the {horizon_days}-day forecast horizon extends beyond observed transactions.")

    st.subheader("CLV Model Comparison & Configurable Forecast Horizons")
    tab_comp, tab_hor, tab_seg_tbl = st.tabs(["Model Comparison", "3 / 6 / 12-Month Horizons", "CLV by Segment Table"])
    with tab_comp:
        st.dataframe(clv_comp, width="stretch", hide_index=True)
    with tab_hor:
        st.dataframe(horizon_summary, width="stretch", hide_index=True)
    with tab_seg_tbl:
        st.dataframe(clv_by_seg, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Highest-Value Customers by Predicted CLV")
    top_n = st.slider("Number of Top Customers to Display", 10, 200, 25, 5, key="clv_top_n")
    top_customers = clv_preds.sort_values("predicted_future_clv", ascending=False).head(top_n)
    st.dataframe(top_customers, width="stretch", hide_index=True)

    st.subheader("Export CLV Reports")
    render_export_buttons("CLV Forecast Report", clv_preds, "clv_forecasts", "clv_pred_exp")
    render_export_buttons("CLV Model Comparison", clv_comp, "clv_model_comparison", "clv_comp_exp")
