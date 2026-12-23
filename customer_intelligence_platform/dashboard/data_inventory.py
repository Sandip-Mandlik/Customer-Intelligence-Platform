from typing import Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.helpers import render_data_origin_banner, render_export_buttons


def render_data_inventory_page(data: Dict[str, object]) -> None:
    """Render Page 2: Data Inventory, Schema Mapping, Quality Reports, and Date-Filtered Records."""
    st.header("Data Inventory & Quality Audit")
    render_data_origin_banner(str(data["data_origin"]))

    inventory_summary = data["inventory_summary"]
    schema_mapping = data["schema_mapping"]
    column_profile = data["column_profile"]
    referential_integrity = data["referential_integrity"]
    data_quality_issues = data["data_quality_issues"]
    cleaning_audit = data["cleaning_audit"]
    customer_inventory = data["customer_inventory"]
    transactions_clean = data["transactions_clean"]
    engagement_clean = data["engagement_clean"]

    if inventory_summary.empty:
        st.warning("Inventory reports not found. Run the pipeline from the sidebar.")
        return

    st.subheader("Dataset Inventory Summary")
    st.dataframe(inventory_summary, width="stretch", hide_index=True)

    col_ref, col_schema = st.columns(2)
    with col_ref:
        st.subheader("Cross-Dataset Referential Integrity")
        st.dataframe(referential_integrity, width="stretch", hide_index=True)
    with col_schema:
        st.subheader("Schema Mapping Report")
        st.dataframe(schema_mapping, width="stretch", hide_index=True)

    st.subheader("Data Quality Audit & Cleaning Log")
    tab_issues, tab_cleaning, tab_missing = st.tabs(
        ["Detected Quality Issues", "Cleaning Audit Log", "Missing Value & Column Profiles"]
    )
    with tab_issues:
        st.dataframe(data_quality_issues, width="stretch", hide_index=True)
        non_zero = data_quality_issues[data_quality_issues["affected_count"] > 0]
        if not non_zero.empty:
            non_zero = non_zero.copy()
            non_zero["issue_label"] = non_zero["dataset"] + ": " + non_zero["issue_category"]
            fig_dq = px.bar(
                non_zero.sort_values("affected_count"),
                x="affected_count",
                y="issue_label",
                color="severity",
                orientation="h",
                title="Detected Data Quality Anomalies Before Cleaning",
                color_discrete_map={"HIGH": "#d62728", "MEDIUM": "#ff7f0e", "INFO": "#1f77b4"},
            )
            st.plotly_chart(fig_dq, width="stretch")

    with tab_cleaning:
        st.dataframe(cleaning_audit, width="stretch", hide_index=True)

    with tab_missing:
        st.dataframe(column_profile, width="stretch", hide_index=True)
        missing_cols = column_profile[column_profile["missing_count"] > 0].copy()
        if not missing_cols.empty:
            missing_cols["column_label"] = missing_cols["dataset"] + "." + missing_cols["column_name"]
            fig_miss = px.bar(
                missing_cols.sort_values("missing_pct"),
                x="missing_pct",
                y="column_label",
                color="dataset",
                orientation="h",
                title="Missing Value Percentage by Column",
            )
            st.plotly_chart(fig_miss, width="stretch")

    st.divider()
    st.subheader("Interactive Date Range Filters & Dataset Explorers")

    if not transactions_clean.empty:
        transactions_clean = transactions_clean.copy()
        transactions_clean["transaction_date"] = pd.to_datetime(transactions_clean["transaction_date"])
        min_tx_date = transactions_clean["transaction_date"].min().date()
        max_tx_date = transactions_clean["transaction_date"].max().date()
    else:
        min_tx_date = None
        max_tx_date = None

    if not engagement_clean.empty:
        engagement_clean = engagement_clean.copy()
        engagement_clean["engagement_date"] = pd.to_datetime(engagement_clean["engagement_date"])
        min_eng_date = engagement_clean["engagement_date"].min().date()
        max_eng_date = engagement_clean["engagement_date"].max().date()
    else:
        min_eng_date = None
        max_eng_date = None

    if min_tx_date and max_tx_date:
        date_range = st.date_input(
            "Filter Transaction & Engagement Date Range",
            value=(min_tx_date, max_tx_date),
            min_value=min(min_tx_date, min_eng_date or min_tx_date),
            max_value=max(max_tx_date, max_eng_date or max_tx_date),
            key="inventory_date_filter",
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        else:
            start_d, end_d = pd.Timestamp(min_tx_date), pd.Timestamp(max_tx_date)

        tx_filtered = transactions_clean[
            (transactions_clean["transaction_date"] >= start_d)
            & (transactions_clean["transaction_date"] <= end_d)
        ]
        eng_filtered = (
            engagement_clean[
                (engagement_clean["engagement_date"] >= start_d)
                & (engagement_clean["engagement_date"] <= end_d)
            ]
            if not engagement_clean.empty
            else engagement_clean
        )
    else:
        tx_filtered = transactions_clean
        eng_filtered = engagement_clean

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        if not tx_filtered.empty:
            tx_monthly = (
                tx_filtered.assign(month=tx_filtered["transaction_date"].dt.to_period("M").dt.to_timestamp())
                .groupby("month", as_index=False)
                .agg(transactions=("transaction_date", "count"), revenue=("transaction_amount", "sum"))
            )
            fig_tx = px.line(
                tx_monthly,
                x="month",
                y="transactions",
                markers=True,
                title=f"Filtered Transaction Volume ({len(tx_filtered):,} rows)",
            )
            st.plotly_chart(fig_tx, width="stretch")

    with col_t2:
        if not eng_filtered.empty:
            eng_metric_cols = [
                col
                for col in ("website_visits", "app_sessions", "email_interactions")
                if col in eng_filtered.columns
            ]
            if eng_metric_cols:
                eng_monthly = (
                    eng_filtered.assign(month=eng_filtered["engagement_date"].dt.to_period("M").dt.to_timestamp())
                    .groupby("month", as_index=False)[eng_metric_cols]
                    .sum()
                )
                fig_eng = px.line(
                    eng_monthly,
                    x="month",
                    y=eng_metric_cols,
                    markers=True,
                    title=f"Filtered Engagement Activity ({len(eng_filtered):,} rows)",
                )
                st.plotly_chart(fig_eng, width="stretch")

    tab_cust, tab_tx, tab_eng = st.tabs(["Customer Table", "Transaction Table", "Engagement Table"])
    with tab_cust:
        search_cid = st.text_input("Search Customer ID", value="", key="inv_cust_search")
        cust_view = (
            customer_inventory[
                customer_inventory["customer_id"].astype(str).str.contains(search_cid, case=False, na=False)
            ]
            if search_cid
            else customer_inventory
        )
        st.dataframe(cust_view.head(500), width="stretch", hide_index=True)
    with tab_tx:
        st.dataframe(tx_filtered.head(500), width="stretch", hide_index=True)
    with tab_eng:
        st.dataframe(eng_filtered.head(500), width="stretch", hide_index=True)

    st.subheader("Export Data Inventory & Quality Reports")
    render_export_buttons("Customer Inventory Report", customer_inventory, "customer_inventory_report", "inv_cust_exp")
    render_export_buttons("Data Quality Report", data_quality_issues, "data_quality_issues", "inv_dq_exp")
