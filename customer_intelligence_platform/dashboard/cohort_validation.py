from typing import Dict

import plotly.express as px
import streamlit as st

from dashboard.helpers import render_data_origin_banner, render_export_buttons
from modules.temporal_validation import COHORT_DISTINCTION_EXPLANATION


def render_cohort_validation_page(data: Dict[str, object]) -> None:
    """Render Page 6: Chronological Calendar Cohort Evaluation, Acquisition Vintages, and Exclusions."""
    st.header("Temporal Validation & Later Customer Cohorts")
    render_data_origin_banner(str(data["data_origin"]))

    schedule_df = data["temporal_cohort_schedule"]
    role_summary = data["temporal_role_summary"]
    calendar_df = data["temporal_calendar_metrics"]
    acq_df = data["temporal_acquisition_metrics"]
    vintage_df = data["temporal_vintage_groups"]
    excluded_df = data["temporal_excluded_customers"]

    if calendar_df.empty:
        st.warning("Temporal validation outputs not found. Run the pipeline from the sidebar.")
        return

    st.info(COHORT_DISTINCTION_EXPLANATION)

    st.subheader("Training, Validation & Final Evaluation Cohort Summaries")
    st.dataframe(role_summary, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        cal_long = calendar_df.melt(
            id_vars="cutoff_date",
            value_vars=["roc_auc", "pr_auc", "recall"],
            var_name="metric",
            value_name="score",
        )
        fig_stab = px.line(
            cal_long,
            x="cutoff_date",
            y="score",
            color="metric",
            markers=True,
            title="Model Performance Stability Across Calendar Cutoffs",
        )
        fig_stab.update_yaxes(range=[0, 1.05])
        st.plotly_chart(fig_stab, width="stretch")

    with c2:
        fig_churn = px.bar(
            calendar_df,
            x="cutoff_date",
            y="actual_churn_rate",
            color="cohort_role",
            title="Actual Cohort Churn Rate Across Chronological Periods",
        )
        fig_churn.update_yaxes(tickformat=".1%")
        st.plotly_chart(fig_churn, width="stretch")

    st.subheader("Walk-Forward Calendar Cohort Evaluation Metrics")
    st.dataframe(calendar_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Later Acquisition Cohort Evaluation (Within Reserved Eval Period)")
    if not vintage_df.empty:
        st.dataframe(vintage_df, width="stretch", hide_index=True)

    if not acq_df.empty:
        c3, c4 = st.columns(2)
        with c3:
            acq_long = acq_df.melt(
                id_vars="acquisition_cohort",
                value_vars=["roc_auc", "pr_auc", "recall"],
                var_name="metric",
                value_name="score",
            )
            fig_acq_perf = px.line(
                acq_long,
                x="acquisition_cohort",
                y="score",
                color="metric",
                markers=True,
                title="Churn Discrimination Across Customer Acquisition Quarters",
            )
            fig_acq_perf.update_yaxes(range=[0, 1.05])
            st.plotly_chart(fig_acq_perf, width="stretch")

        with c4:
            fig_acq_rate = px.bar(
                acq_df,
                x="acquisition_cohort",
                y=["actual_churn_rate", "avg_predicted_churn_prob"],
                barmode="group",
                title="Actual Churn Rate vs Mean Predicted Risk by Acquisition Cohort",
            )
            st.plotly_chart(fig_acq_rate, width="stretch")

        st.dataframe(acq_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Window Schedule & Documented Excluded Customers")
    tab_sched, tab_excl = st.tabs(["Observation & Prediction Window Schedule", "Excluded Customers Log"])
    with tab_sched:
        st.dataframe(schedule_df, width="stretch", hide_index=True)
    with tab_excl:
        st.dataframe(excluded_df, width="stretch", hide_index=True)

    st.subheader("Export Cohort Validation Reports")
    render_export_buttons("Calendar Cohort Validation", calendar_df, "temporal_calendar_cohort_metrics", "val_cal_exp")
    render_export_buttons("Acquisition Cohort Validation", acq_df, "temporal_acquisition_cohort_metrics", "val_acq_exp")
