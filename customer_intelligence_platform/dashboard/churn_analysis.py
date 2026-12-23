from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

from dashboard.helpers import render_data_origin_banner, render_export_buttons


def _safe_bucket_column(series: pd.Series, labels: list) -> pd.Series:
    valid = series.dropna()
    if valid.nunique() < 2:
        return pd.Series("Single Tier", index=series.index)
    try:
        binned = pd.qcut(series, q=min(len(labels), valid.nunique()), duplicates="drop")
        n_cats = len(binned.cat.categories)
        return binned.cat.rename_categories(labels[:n_cats]).astype(str).fillna("Missing")
    except ValueError:
        return pd.Series("All Customers", index=series.index)


def render_churn_analysis_page(data: Dict[str, object]) -> None:
    """Render Page 3: Churn Distributions, Model Performance, Calibration, and Individual Risk Scores."""
    st.header("Customer Churn Analysis & Prediction")
    render_data_origin_banner(str(data["data_origin"]))

    churn_preds = data["churn_predictions"]
    eval_metrics = data["churn_model_comparison"]
    val_metrics = data["churn_validation_metrics"]
    calibration_df = data["churn_calibration"]
    feat_imp_df = data["churn_feature_importance"]
    features_eval = data["customer_features_eval"]

    if churn_preds.empty or eval_metrics.empty:
        st.warning("Churn modeling outputs not found. Run the pipeline from the sidebar.")
        return

    best_row = eval_metrics[eval_metrics["model"] == churn_preds["best_model"].iloc[0]].iloc[0]
    m_cols = st.columns(5)
    m_cols[0].metric("Selected Model", str(best_row["model"]))
    m_cols[1].metric("Eval PR-AUC", f"{best_row['pr_auc']:.4f}")
    m_cols[2].metric("Eval ROC-AUC", f"{best_row['roc_auc']:.4f}")
    m_cols[3].metric("Eval Recall", f"{best_row['recall']:.4f}")
    m_cols[4].metric("Threshold / Brier", f"{best_row['threshold']:.2f} / {best_row['brier_score']:.3f}")

    c1, c2 = st.columns(2)
    with c1:
        risk_counts = churn_preds["risk_tier"].value_counts().reset_index()
        risk_counts.columns = ["risk_tier", "customers"]
        fig_dist = px.pie(
            risk_counts,
            names="risk_tier",
            values="customers",
            hole=0.45,
            title="Predicted Risk Tier Distribution",
            color="risk_tier",
            color_discrete_map={"Low Risk": "#2ca02c", "Medium Risk": "#ff7f0e", "High Risk": "#d62728"},
        )
        st.plotly_chart(fig_dist, width="stretch")

    with c2:
        cohort_churn = (
            churn_preds.groupby("acquisition_cohort", as_index=False)
            .agg(
                actual_churn_rate=("churn_target", "mean"),
                avg_predicted_prob=("predicted_churn_probability", "mean"),
                customers=("customer_id", "count"),
            )
            .sort_values("acquisition_cohort")
        )
        fig_cohort = px.bar(
            cohort_churn,
            x="acquisition_cohort",
            y=["actual_churn_rate", "avg_predicted_prob"],
            barmode="group",
            title="Churn Rate & Predicted Risk by Acquisition Cohort",
        )
        fig_cohort.update_layout(yaxis_title="Rate / Probability")
        st.plotly_chart(fig_cohort, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        eng_df = churn_preds.copy()
        eng_df["engagement_tier"] = _safe_bucket_column(
            eng_df["engagement_score"], ["Low Engagement", "Moderate Engagement", "High Engagement", "Top Engagement"]
        )
        eng_summary = (
            eng_df.groupby("engagement_tier", as_index=False)
            .agg(churn_rate=("churn_target", "mean"), customers=("customer_id", "count"))
        )
        fig_eng = px.bar(
            eng_summary,
            x="engagement_tier",
            y="churn_rate",
            text="customers",
            title="Observed Churn Rate by Engagement Level",
            color="churn_rate",
            color_continuous_scale="RdYlGn_r",
        )
        st.plotly_chart(fig_eng, width="stretch")

    with c4:
        val_df = churn_preds.copy()
        val_df["value_tier"] = _safe_bucket_column(
            val_df["monetary_value"], ["Low Spend", "Mid-Low Spend", "Mid-High Spend", "High Spend"]
        )
        val_summary = (
            val_df.groupby("value_tier", as_index=False)
            .agg(churn_rate=("churn_target", "mean"), customers=("customer_id", "count"))
        )
        fig_val = px.bar(
            val_summary,
            x="value_tier",
            y="churn_rate",
            text="customers",
            title="Observed Churn Rate by Customer Value Tier",
            color="churn_rate",
            color_continuous_scale="RdYlGn_r",
        )
        st.plotly_chart(fig_val, width="stretch")

    st.subheader("Model Performance Comparison (Validation vs Reserved Eval Cohort)")
    tab_eval, tab_val, tab_cm, tab_cal, tab_imp = st.tabs(
        ["Reserved Eval Metrics", "Validation Metrics", "Confusion Matrix & Report", "Calibration Analysis", "Feature Importance"]
    )
    with tab_eval:
        st.dataframe(eval_metrics, width="stretch", hide_index=True)
        metrics_long = eval_metrics.melt(
            id_vars="model",
            value_vars=["pr_auc", "roc_auc", "recall", "precision", "f1_score"],
            var_name="metric",
            value_name="score",
        )
        fig_m = px.bar(
            metrics_long,
            x="model",
            y="score",
            color="metric",
            barmode="group",
            title="Churn Model Metrics on Reserved Evaluation Cohort",
        )
        st.plotly_chart(fig_m, width="stretch")

    with tab_val:
        st.dataframe(val_metrics, width="stretch", hide_index=True)

    with tab_cm:
        y_true_cm = churn_preds["churn_target"].astype(int).to_numpy()
        y_pred_cm = churn_preds["predicted_churn_class"].astype(int).to_numpy()
        cm_mat = confusion_matrix(y_true_cm, y_pred_cm, labels=[0, 1])
        fig_cm = px.imshow(
            cm_mat,
            text_auto=True,
            x=["Predicted Active (0)", "Predicted Churned (1)"],
            y=["Actual Active (0)", "Actual Churned (1)"],
            color_continuous_scale="Blues",
            title=f"Confusion Matrix — {best_row['model']} (Threshold={best_row['threshold']:.2f})",
        )
        col_cm_plot, col_cm_rep = st.columns(2)
        with col_cm_plot:
            st.plotly_chart(fig_cm, width="stretch")
        with col_cm_rep:
            rep_dict = classification_report(
                y_true_cm, y_pred_cm, target_names=["Active (0)", "Churned (1)"], output_dict=True, zero_division=0
            )
            rep_rows = []
            for label_key, stats_obj in rep_dict.items():
                if isinstance(stats_obj, dict):
                    rep_rows.append(
                        {
                            "class_or_avg": label_key,
                            "precision": round(float(stats_obj["precision"]), 4),
                            "recall": round(float(stats_obj["recall"]), 4),
                            "f1_score": round(float(stats_obj["f1-score"]), 4),
                            "support": int(stats_obj["support"]),
                        }
                    )
            st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)

    with tab_cal:
        if not calibration_df.empty:
            fig_cal = go.Figure()
            fig_cal.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfectly Calibrated", line=dict(dash="dash", color="black"))
            )
            for model_name, grp in calibration_df.groupby("model"):
                fig_cal.add_trace(
                    go.Scatter(
                        x=grp["mean_predicted_probability"],
                        y=grp["observed_positive_rate"],
                        mode="lines+markers",
                        name=str(model_name),
                    )
                )
            fig_cal.update_layout(
                title="Calibration Reliability Diagram — Reserved Evaluation Cohort",
                xaxis_title="Mean Predicted Probability",
                yaxis_title="Observed Churn Rate",
            )
            st.plotly_chart(fig_cal, width="stretch")

    with tab_imp:
        if not feat_imp_df.empty:
            top_imp = feat_imp_df.head(15).sort_values("importance")
            fig_imp = px.bar(
                top_imp,
                x="importance",
                y="feature",
                orientation="h",
                title=f"Top 15 Predictors ({top_imp['model'].iloc[0]})",
            )
            st.plotly_chart(fig_imp, width="stretch")

    st.divider()
    st.subheader("Individual Customer Churn Predictions")
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        selected_tiers = st.multiselect(
            "Filter by Risk Tier",
            options=sorted(churn_preds["risk_tier"].unique()),
            default=sorted(churn_preds["risk_tier"].unique()),
            key="churn_risk_filter",
        )
    with f_col2:
        min_prob = st.slider("Minimum Churn Probability", 0.0, 1.0, 0.0, 0.05, key="churn_prob_slider")
    with f_col3:
        cid_query = st.text_input("Search Customer ID", value="", key="churn_cid_search")

    filtered = churn_preds[
        churn_preds["risk_tier"].isin(selected_tiers)
        & (churn_preds["predicted_churn_probability"] >= min_prob)
    ]
    if cid_query:
        filtered = filtered[filtered["customer_id"].astype(str).str.contains(cid_query, case=False, na=False)]

    st.dataframe(
        filtered.sort_values("predicted_churn_probability", ascending=False),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Export Churn Reports")
    render_export_buttons("Churn Prediction Report", churn_preds, "churn_predictions", "churn_pred_exp")
    if not features_eval.empty:
        render_export_buttons("Customer Feature Dataset", features_eval, "customer_feature_dataset", "churn_feat_exp")
