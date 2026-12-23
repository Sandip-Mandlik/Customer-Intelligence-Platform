import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import REPORTS_DIR, PlatformConfig, ensure_project_directories
from modules.churn_prediction import ChurnModelingResult, run_churn_prediction_pipeline
from modules.clv_forecasting import CLVForecastingResult, run_clv_forecasting_pipeline
from modules.customer_segmentation import CustomerSegmentationResult, run_customer_segmentation_pipeline
from modules.data_cleaning import DataCleaningResult, run_data_cleaning
from modules.data_inventory import DataInventoryResult, run_data_inventory
from modules.feature_engineering import engineer_cohort_features
from modules.temporal_validation import TemporalValidationResult, run_temporal_validation_pipeline
from modules.temporal_windows import CohortWindowData, resolve_dataset_bounds, run_temporal_window_audit


@dataclass
class FullPlatformResult:
    """End-to-end container holding results from every module in the Customer Intelligence Platform."""

    data_origin: str
    is_synthetic: bool
    inventory: DataInventoryResult
    cleaning: DataCleaningResult
    cohorts: List[CohortWindowData]
    all_cohorts_features_df: pd.DataFrame
    churn: ChurnModelingResult
    segmentation: CustomerSegmentationResult
    clv: CLVForecastingResult
    temporal_validation: TemporalValidationResult
    consolidated_model_comparison_df: pd.DataFrame
    business_insights_df: pd.DataFrame
    customer_intelligence_master_df: pd.DataFrame
    report_paths: Dict[str, Path]


def _build_consolidated_comparison_table(
    churn_res: ChurnModelingResult,
    seg_res: CustomerSegmentationResult,
    clv_res: CLVForecastingResult,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    for _, row in churn_res.eval_metrics_df.iterrows():
        rows.append(
            {
                "task_domain": "Churn Prediction (Eval)",
                "model_or_segment": row["model"],
                "primary_metric_name": "PR-AUC / ROC-AUC",
                "primary_metric_value": f"{row['pr_auc']:.4f} / {row['roc_auc']:.4f}",
                "secondary_metrics": (
                    f"Acc={row['accuracy']:.4f}, Prec={row['precision']:.4f}, "
                    f"Rec={row['recall']:.4f}, F1={row['f1_score']:.4f}, Brier={row['brier_score']:.4f}"
                ),
                "timing_or_size": f"train={row['training_time_sec']:.3f}s, pred={row['prediction_time_sec']:.4f}s",
                "is_selected": row["model"] == churn_res.best_model_name,
            }
        )

    for _, row in seg_res.cluster_summary_df.iterrows():
        rows.append(
            {
                "task_domain": "Customer Segmentation (K-Means)",
                "model_or_segment": f"k={seg_res.selected_k} | {row['segment_label']}",
                "primary_metric_name": "Silhouette Score",
                "primary_metric_value": f"{seg_res.silhouette_score_value:.4f}",
                "secondary_metrics": f"Avg Value=${row['avg_monetary_value']:.2f}, Churn={row['observed_churn_rate']:.1%}",
                "timing_or_size": f"size={int(row['customer_count'])} ({row['customer_pct']:.1f}%)",
                "is_selected": True,
            }
        )

    for _, row in clv_res.model_comparison_df.iterrows():
        if pd.notna(row["rmse"]):
            primary_val = f"RMSE={row['rmse']:.2f}, MAE={row['mae']:.2f}, R2={row['r2']:.4f}"
            sec_val = f"Actual=${row['actual_total_future_value']:,.2f} vs Pred=${row['predicted_total_future_value']:,.2f}"
        else:
            primary_val = "UNMATURED_HORIZON"
            sec_val = f"Predicted Total=${row['predicted_total_future_value']:,.2f} (outcomes pending)"
        rows.append(
            {
                "task_domain": f"CLV Forecasting ({clv_res.forecast_horizon_days}d)",
                "model_or_segment": row["model"],
                "primary_metric_name": "RMSE / MAE / R2",
                "primary_metric_value": primary_val,
                "secondary_metrics": sec_val,
                "timing_or_size": row["validation_status"],
                "is_selected": row["model"] == clv_res.best_model_name,
            }
        )

    return pd.DataFrame(rows)


def _build_business_insights(
    churn_res: ChurnModelingResult,
    seg_res: CustomerSegmentationResult,
    clv_res: CLVForecastingResult,
    temp_res: TemporalValidationResult,
) -> pd.DataFrame:
    insights: List[Dict[str, str]] = []

    best_eval_row = churn_res.eval_metrics_df[churn_res.eval_metrics_df["model"] == churn_res.best_model_name].iloc[0]
    top_features = ", ".join(churn_res.feature_importance_df["feature"].head(5).tolist()) if not churn_res.feature_importance_df.empty else "N/A"
    insights.append(
        {
            "pillar": "Churn Prediction",
            "finding": (
                f"{churn_res.best_model_name} (selected on validation PR-AUC, threshold={churn_res.best_threshold:.2f}) "
                f"achieved Recall={best_eval_row['recall']:.3f}, PR-AUC={best_eval_row['pr_auc']:.3f}, and "
                f"ROC-AUC={best_eval_row['roc_auc']:.3f} on the reserved evaluation cohort."
            ),
            "business_implication": f"Top behavioral drivers include {top_features}; proactive retention campaigns should target High Risk accounts prior to inactivity decay.",
        }
    )

    top_seg = seg_res.cluster_summary_df.iloc[0]
    highest_churn_seg = seg_res.cluster_summary_df.sort_values("observed_churn_rate", ascending=False).iloc[0]
    insights.append(
        {
            "pillar": "Customer Segmentation",
            "finding": (
                f"K-Means (k={seg_res.selected_k}, Silhouette={seg_res.silhouette_score_value:.3f}) identified '{top_seg['segment_label']}' "
                f"({top_seg['customer_pct']:.1f}% of customers, avg spend ${top_seg['avg_monetary_value']:.2f}, churn {top_seg['observed_churn_rate']:.1%}) "
                f"versus '{highest_churn_seg['segment_label']}' (churn {highest_churn_seg['observed_churn_rate']:.1%})."
            ),
            "business_implication": "VIP loyalty incentives should protect high-value frequent buyers while automated re-engagement targets declining/low-engagement clusters.",
        }
    )

    best_clv_row = clv_res.model_comparison_df[clv_res.model_comparison_df["model"] == clv_res.best_model_name].iloc[0]
    gg_interp = str(clv_res.gamma_gamma_assumption.get("interpretation", ""))
    if clv_res.eval_outcomes_matured:
        clv_finding = (
            f"{clv_res.best_model_name} forecast ${best_clv_row['predicted_total_future_value']:,.2f} vs actual "
            f"${best_clv_row['actual_total_future_value']:,.2f} over {clv_res.forecast_horizon_days} days "
            f"(MAE=${best_clv_row['mae']:.2f}, RMSE=${best_clv_row['rmse']:.2f}, R2={best_clv_row['r2']:.3f})."
        )
    else:
        clv_finding = (
            f"{clv_res.best_model_name} produced forecast-only projections totaling "
            f"${best_clv_row['predicted_total_future_value']:,.2f} over {clv_res.forecast_horizon_days} days (outcomes not yet matured)."
        )
    insights.append(
        {
            "pillar": "CLV Forecasting",
            "finding": f"{clv_finding} Gamma-Gamma check: {gg_interp}",
            "business_implication": "Distinguishing historical from predicted future CLV allows marketing budgets to allocate spend strictly toward future expected return.",
        }
    )

    stab = temp_res.stability_summary
    insights.append(
        {
            "pillar": "Temporal Validation",
            "finding": (
                f"Across chronological cohorts, mean ROC-AUC={stab['roc_auc_mean_across_cohorts']:.3f} "
                f"(std={stab['roc_auc_std_across_cohorts']:.3f}), mean PR-AUC={stab['pr_auc_mean_across_cohorts']:.3f}, "
                f"with validation-to-eval ROC-AUC shift of {stab['val_to_eval_roc_auc_delta']:+.3f}."
            ),
            "business_implication": "Models generalize reliably across both later calendar periods and later acquisition vintages without temporal leakage.",
        }
    )

    return pd.DataFrame(insights)


def _build_customer_intelligence_master(
    churn_res: ChurnModelingResult,
    seg_res: CustomerSegmentationResult,
    clv_res: CLVForecastingResult,
    data_origin: str,
) -> pd.DataFrame:
    master = churn_res.eval_predictions_df.merge(
        seg_res.segmented_customers_df[
            ["customer_id", "cluster_id", "segment_label", "pca_1", "pca_2", "average_order_value", "total_website_visits", "total_app_sessions"]
        ],
        on="customer_id",
        how="left",
    ).merge(
        clv_res.clv_predictions_df[
            [
                "customer_id",
                "historical_customer_value",
                "predicted_future_clv",
                "total_expected_clv",
                "actual_future_clv",
                "bgnbd_predicted_purchases",
                "gamma_gamma_expected_aov",
                "clv_horizon_days",
                "clv_validation_status",
            ]
        ],
        on="customer_id",
        how="left",
    )
    master["data_origin"] = data_origin
    return master.sort_values("total_expected_clv", ascending=False).reset_index(drop=True)


def run_full_platform_pipeline(
    config: PlatformConfig,
    save_outputs: bool = True,
) -> FullPlatformResult:
    """Execute the complete end-to-end Customer Intelligence pipeline across all modules."""
    ensure_project_directories()
    inventory_res = run_data_inventory(config, save_outputs=save_outputs)
    cleaning_res = run_data_cleaning(config, inventory_result=inventory_res, save_outputs=save_outputs)

    min_date, max_date = resolve_dataset_bounds(
        cleaning_res.transactions_clean,
        cleaning_res.engagement_clean,
        cleaning_res.churn_clean,
        config.temporal,
    )
    _, _, cohorts = run_temporal_window_audit(config, cleaning_result=cleaning_res)

    cohort_frames: List[pd.DataFrame] = []
    for cohort in cohorts:
        df_feat = engineer_cohort_features(cohort, config.temporal, include_targets=True)
        if not df_feat.empty:
            df_feat["cohort_role"] = cohort.role
            cohort_frames.append(df_feat)
    all_cohorts_features_df = pd.concat(cohort_frames, ignore_index=True)

    churn_res = run_churn_prediction_pipeline(
        config, all_cohorts_features_df=all_cohorts_features_df, save_outputs=save_outputs
    )
    seg_res = run_customer_segmentation_pipeline(
        config, all_cohorts_features_df=all_cohorts_features_df, save_outputs=save_outputs
    )
    clv_res = run_clv_forecasting_pipeline(
        config,
        all_cohorts_features_df=all_cohorts_features_df,
        segmented_customers_df=seg_res.segmented_customers_df,
        dataset_max_date=max_date,
        save_outputs=save_outputs,
    )
    temp_res = run_temporal_validation_pipeline(
        config,
        all_cohorts_features_df=all_cohorts_features_df,
        churn_result=churn_res,
        cohorts=cohorts,
        save_outputs=save_outputs,
    )

    consolidated_df = _build_consolidated_comparison_table(churn_res, seg_res, clv_res)
    insights_df = _build_business_insights(churn_res, seg_res, clv_res, temp_res)
    master_df = _build_customer_intelligence_master(churn_res, seg_res, clv_res, inventory_res.data_origin)

    report_paths: Dict[str, Path] = {}
    if save_outputs:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        consolidated_csv = REPORTS_DIR / "consolidated_model_comparison.csv"
        insights_csv = REPORTS_DIR / "business_insights_summary.csv"
        master_csv = REPORTS_DIR / "customer_intelligence_master.csv"
        master_excel = REPORTS_DIR / "customer_intelligence_consolidated_report.xlsx"

        consolidated_df.to_csv(consolidated_csv, index=False)
        insights_df.to_csv(insights_csv, index=False)
        master_df.to_csv(master_csv, index=False)

        with pd.ExcelWriter(master_excel, engine="openpyxl") as writer:
            consolidated_df.to_excel(writer, sheet_name="Model_Comparison", index=False)
            insights_df.to_excel(writer, sheet_name="Business_Insights", index=False)
            inventory_res.inventory_summary_df.to_excel(writer, sheet_name="Data_Inventory", index=False)
            inventory_res.data_quality_issues_df.to_excel(writer, sheet_name="Data_Quality", index=False)
            churn_res.eval_metrics_df.to_excel(writer, sheet_name="Churn_Eval_Metrics", index=False)
            seg_res.cluster_summary_df.to_excel(writer, sheet_name="Segmentation_Summary", index=False)
            clv_res.model_comparison_df.to_excel(writer, sheet_name="CLV_Model_Comparison", index=False)
            clv_res.clv_by_segment_df.to_excel(writer, sheet_name="CLV_By_Segment", index=False)
            temp_res.calendar_cohort_metrics_df.to_excel(writer, sheet_name="Temporal_Calendar_Eval", index=False)
            temp_res.acquisition_cohort_metrics_df.to_excel(writer, sheet_name="Acquisition_Cohort_Eval", index=False)
            master_df.head(5000).to_excel(writer, sheet_name="Customer_Master_Eval", index=False)

        with sqlite3.connect(config.sqlite_db_path) as conn:
            master_df.to_sql("customer_intelligence_master", conn, if_exists="replace", index=False)
            consolidated_df.to_sql("consolidated_model_comparison", conn, if_exists="replace", index=False)

        report_paths = {
            "consolidated_model_comparison_csv": consolidated_csv,
            "business_insights_csv": insights_csv,
            "customer_intelligence_master_csv": master_csv,
            "customer_intelligence_consolidated_excel": master_excel,
        }

    return FullPlatformResult(
        data_origin=inventory_res.data_origin,
        is_synthetic=inventory_res.is_synthetic,
        inventory=inventory_res,
        cleaning=cleaning_res,
        cohorts=cohorts,
        all_cohorts_features_df=all_cohorts_features_df,
        churn=churn_res,
        segmentation=seg_res,
        clv=clv_res,
        temporal_validation=temp_res,
        consolidated_model_comparison_df=consolidated_df,
        business_insights_df=insights_df,
        customer_intelligence_master_df=master_df,
        report_paths=report_paths,
    )


if __name__ == "__main__":
    from config import get_default_config

    full_res = run_full_platform_pipeline(get_default_config("synthetic"), save_outputs=True)
    print(f"End-to-End Pipeline Completed | Data Origin: {full_res.data_origin}")
    print("\n--- CONSOLIDATED MODEL COMPARISON ---")
    print(full_res.consolidated_model_comparison_df.to_string(index=False))
    print("\n--- BUSINESS INSIGHTS ---")
    print(full_res.business_insights_df.to_string(index=False))
