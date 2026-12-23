from typing import Dict

import plotly.express as px
import streamlit as st

from dashboard.helpers import render_data_origin_banner, render_export_buttons


def render_segmentation_page(data: Dict[str, object]) -> None:
    """Render Page 4: Customer Segmentation, RFM Analysis, PCA Clusters, and Interactive Filters."""
    st.header("Customer Segmentation & RFM Analysis")
    render_data_origin_banner(str(data["data_origin"]))

    k_eval = data["segmentation_k_eval"]
    seg_summary = data["segmentation_summary"]
    seg_assignments = data["segmentation_assignments"]
    master_df = data["customer_master"]

    if seg_summary.empty or seg_assignments.empty:
        st.warning("Segmentation results not found. Run the pipeline from the sidebar.")
        return

    selected_k = int(seg_summary.shape[0])
    sil_val = float(k_eval.loc[k_eval["selected"] == True, "silhouette_score"].iloc[0]) if not k_eval.empty and (k_eval["selected"] == True).any() else 0.0
    top_seg = seg_summary.iloc[0]

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Selected Clusters (k)", f"{selected_k}")
    kpi_cols[1].metric("Eval Silhouette Score", f"{sil_val:.4f}")
    kpi_cols[2].metric("Largest Revenue Segment", str(top_seg["segment_label"]))
    kpi_cols[3].metric("Top Segment Avg Spend", f"${top_seg['avg_monetary_value']:,.2f}")

    st.subheader("Segment Profiles")
    st.dataframe(seg_summary, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_share = px.pie(
            seg_summary,
            names="segment_label",
            values="customer_count",
            hole=0.4,
            title="Customer Share by Segment",
        )
        st.plotly_chart(fig_share, width="stretch")

    with c2:
        fig_pca = px.scatter(
            seg_assignments,
            x="pca_1",
            y="pca_2",
            color="segment_label",
            hover_data=["customer_id", "recency_days", "frequency", "monetary_value", "rfm_score"],
            title="Customer Segments in 2D PCA Space",
            opacity=0.75,
        )
        st.plotly_chart(fig_pca, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        if not k_eval.empty:
            fig_elbow = px.line(
                k_eval,
                x="k",
                y="silhouette_score",
                markers=True,
                title="Silhouette Score Across Candidate Cluster Counts (k)",
            )
            st.plotly_chart(fig_elbow, width="stretch")

    with c4:
        fig_rfm = px.histogram(
            seg_assignments,
            x="rfm_score",
            color="segment_label",
            barmode="stack",
            title="RFM Composite Score Distribution by Segment",
        )
        st.plotly_chart(fig_rfm, width="stretch")

    comp_metrics = seg_summary.melt(
        id_vars="segment_label",
        value_vars=["avg_monetary_value", "avg_recency_days", "avg_frequency", "avg_engagement_score"],
        var_name="metric",
        value_name="value",
    )
    fig_comp = px.bar(
        comp_metrics,
        x="segment_label",
        y="value",
        color="segment_label",
        facet_col="metric",
        facet_col_wrap=2,
        title="Cluster Profile Comparison Across RFM & Engagement",
    )
    fig_comp.update_yaxes(matches=None)
    st.plotly_chart(fig_comp, width="stretch")

    st.divider()
    st.subheader("Interactive Customer Segment Explorer")
    source_df = master_df if not master_df.empty else seg_assignments
    f1, f2, f3 = st.columns(3)
    with f1:
        selected_segs = st.multiselect(
            "Filter by Segment",
            options=sorted(source_df["segment_label"].dropna().unique()),
            default=sorted(source_df["segment_label"].dropna().unique()),
            key="seg_filter_multi",
        )
    with f2:
        min_rfm, max_rfm = int(source_df["rfm_score"].min()), int(source_df["rfm_score"].max())
        rfm_range = st.slider("RFM Score Range", min_rfm, max_rfm, (min_rfm, max_rfm), key="seg_rfm_slider")
    with f3:
        min_spend = st.number_input("Min Observation Spend ($)", min_value=0.0, value=0.0, step=50.0, key="seg_min_spend")

    filtered_seg = source_df[
        source_df["segment_label"].isin(selected_segs)
        & source_df["rfm_score"].between(rfm_range[0], rfm_range[1])
        & (source_df["monetary_value"] >= min_spend)
    ]
    st.dataframe(filtered_seg, width="stretch", hide_index=True)

    st.subheader("Export Segmentation Reports")
    render_export_buttons("Customer Segmentation Summary", seg_summary, "customer_segmentation_summary", "seg_sum_exp")
    render_export_buttons("Customer Segmentation Assignments", seg_assignments, "customer_segmentation_assignments", "seg_assign_exp")
