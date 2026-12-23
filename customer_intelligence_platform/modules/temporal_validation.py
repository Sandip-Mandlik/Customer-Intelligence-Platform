from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline

from config import REPORTS_DIR, VISUALIZATIONS_DIR, PlatformConfig, ensure_project_directories
from modules.churn_prediction import ChurnModelingResult, build_preprocessor, run_churn_prediction_pipeline
from modules.feature_engineering import get_model_feature_columns, run_feature_engineering_pipeline
from modules.temporal_windows import CohortWindowData, run_temporal_window_audit, summarize_cohort_schedule


COHORT_DISTINCTION_EXPLANATION = (
    "A later calendar-time evaluation period shifts the observation cutoff T_cutoff forward in calendar time "
    "(e.g., evaluating all eligible active customers as of 2025-10-02 vs 2025-07-04), testing model resilience "
    "to seasonality, macro shifts, and behavioral drift across calendar periods. By contrast, a later acquisition "
    "cohort groups customers by when they first joined (customer_start_date, e.g., 2025Q1-2025Q3 joiners vs "
    "2023Q3-2024Q2 joiners), testing whether patterns learned from older customer vintages generalize to newer "
    "customer vintages that have satisfied minimum observation tenure and matured prediction windows."
)


@dataclass
class TemporalValidationResult:
    """Container holding chronological cohort stability metrics, vintage breakdowns, and visual paths."""

    cohort_distinction_explanation: str
    cohort_schedule_df: pd.DataFrame
    role_summary_df: pd.DataFrame
    calendar_cohort_metrics_df: pd.DataFrame
    acquisition_cohort_metrics_df: pd.DataFrame
    acquisition_vintage_group_df: pd.DataFrame
    excluded_customers_summary_df: pd.DataFrame
    stability_summary: Dict[str, float]
    visualization_paths: Dict[str, Path]
    report_paths: Dict[str, Path]


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return np.nan
    return round(float(roc_auc_score(y_true, y_prob)), 4)


def _safe_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return np.nan
    return round(float(average_precision_score(y_true, y_prob)), 4)


def _compute_walk_forward_calendar_metrics(
    all_df: pd.DataFrame,
    churn_res: ChurnModelingResult,
    random_seed: int,
) -> pd.DataFrame:
    ordered_cohorts = (
        all_df[["cohort_name", "cohort_role", "cutoff_date"]]
        .drop_duplicates()
        .sort_values("cutoff_date")
        .reset_index(drop=True)
    )
    numerical_cols, categorical_cols = get_model_feature_columns(all_df)
    feature_cols = numerical_cols + categorical_cols
    threshold = churn_res.best_threshold

    rows: List[Dict[str, object]] = []
    for idx in range(1, len(ordered_cohorts)):
        target_cohort_name = str(ordered_cohorts.loc[idx, "cohort_name"])
        target_role = str(ordered_cohorts.loc[idx, "cohort_role"])
        target_cutoff = pd.Timestamp(ordered_cohorts.loc[idx, "cutoff_date"])

        prior_train_names = ordered_cohorts.loc[: idx - 1, "cohort_name"].tolist()
        if target_role == "eval":
            prior_train_df = all_df[all_df["cohort_role"] == "train"].copy()
            churn_pipe = churn_res.best_pipeline
        else:
            prior_train_df = all_df[all_df["cohort_name"].isin(prior_train_names)].copy()
            churn_pipe = clone(churn_res.best_pipeline)
            churn_pipe.fit(prior_train_df[feature_cols], prior_train_df["churn_target"].astype(int).to_numpy())

        test_df = all_df[all_df["cohort_name"] == target_cohort_name].copy()
        y_true = test_df["churn_target"].astype(int).to_numpy()
        y_prob = churn_pipe.predict_proba(test_df[feature_cols])[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

        clv_mae = np.nan
        clv_rmse = np.nan
        clv_r2 = np.nan
        matured_train_clv = prior_train_df[prior_train_df["clv_outcome_matured"].fillna(False)]
        matured_test_clv = test_df[test_df["clv_outcome_matured"].fillna(False)]
        if not matured_train_clv.empty and not matured_test_clv.empty and len(matured_test_clv) >= 10:
            clv_pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
                    (
                        "regressor",
                        GradientBoostingRegressor(
                            n_estimators=150,
                            learning_rate=0.05,
                            max_depth=3,
                            subsample=0.85,
                            random_state=random_seed,
                        ),
                    ),
                ]
            )
            clv_pipe.fit(
                matured_train_clv[feature_cols],
                matured_train_clv["future_monetary_value"].to_numpy(),
            )
            clv_pred = np.clip(clv_pipe.predict(matured_test_clv[feature_cols]), 0.0, None)
            clv_actual = matured_test_clv["future_monetary_value"].to_numpy()
            clv_mae = round(float(mean_absolute_error(clv_actual, clv_pred)), 2)
            clv_rmse = round(float(root_mean_squared_error(clv_actual, clv_pred)), 2)
            clv_r2 = round(float(r2_score(clv_actual, clv_pred)), 4)

        rows.append(
            {
                "cohort_name": target_cohort_name,
                "cohort_role": target_role,
                "cutoff_date": target_cutoff.strftime("%Y-%m-%d"),
                "training_cohort_count": len(prior_train_names) if target_role != "eval" else int(all_df[all_df["cohort_role"] == "train"]["cohort_name"].nunique()),
                "eligible_customers": int(len(test_df)),
                "actual_churn_rate": round(float(np.mean(y_true)), 4),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "roc_auc": _safe_auc(y_true, y_prob),
                "pr_auc": _safe_pr_auc(y_true, y_prob),
                "clv_mae": clv_mae,
                "clv_rmse": clv_rmse,
                "clv_r2": clv_r2,
            }
        )

    return pd.DataFrame(rows)


def _compute_acquisition_cohort_metrics(
    all_df: pd.DataFrame,
    churn_res: ChurnModelingResult,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    eval_df = all_df[all_df["cohort_role"] == "eval"].copy()
    numerical_cols, categorical_cols = get_model_feature_columns(eval_df)
    feature_cols = numerical_cols + categorical_cols

    eval_df["pred_prob"] = churn_res.best_pipeline.predict_proba(eval_df[feature_cols])[:, 1]
    eval_df["pred_class"] = (eval_df["pred_prob"] >= churn_res.best_threshold).astype(int)

    acq_rows: List[Dict[str, object]] = []
    for acq_quarter, group in eval_df.groupby("acquisition_cohort"):
        y_true = group["churn_target"].astype(int).to_numpy()
        y_prob = group["pred_prob"].to_numpy()
        y_pred = group["pred_class"].to_numpy()
        acq_rows.append(
            {
                "acquisition_cohort": str(acq_quarter),
                "customers": int(len(group)),
                "avg_tenure_days": round(float(group["customer_tenure_days"].mean()), 1),
                "actual_churn_rate": round(float(np.mean(y_true)), 4),
                "avg_predicted_churn_prob": round(float(np.mean(y_prob)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "roc_auc": _safe_auc(y_true, y_prob),
                "pr_auc": _safe_pr_auc(y_true, y_prob),
                "avg_historical_value": round(float(group["historical_total_value"].mean()), 2),
                "avg_actual_future_clv": round(float(group["future_monetary_value"].mean()), 2)
                if group["clv_outcome_matured"].all()
                else np.nan,
            }
        )
    acq_df = pd.DataFrame(acq_rows).sort_values("acquisition_cohort").reset_index(drop=True)

    sorted_quarters = sorted(acq_df["acquisition_cohort"].unique())
    split_idx = max(1, len(sorted_quarters) // 2)
    early_quarters = set(sorted_quarters[:split_idx])
    eval_df["vintage_bucket"] = np.where(
        eval_df["acquisition_cohort"].isin(early_quarters),
        "Earlier Acquisition Cohorts",
        "Later Acquisition Cohorts",
    )

    vintage_rows: List[Dict[str, object]] = []
    for bucket, group in eval_df.groupby("vintage_bucket"):
        y_true = group["churn_target"].astype(int).to_numpy()
        y_prob = group["pred_prob"].to_numpy()
        y_pred = group["pred_class"].to_numpy()
        vintage_rows.append(
            {
                "vintage_bucket": bucket,
                "acquisition_quarters": ", ".join(sorted(group["acquisition_cohort"].unique())),
                "customers": int(len(group)),
                "actual_churn_rate": round(float(np.mean(y_true)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "roc_auc": _safe_auc(y_true, y_prob),
                "pr_auc": _safe_pr_auc(y_true, y_prob),
            }
        )
    vintage_df = pd.DataFrame(vintage_rows)
    return acq_df, vintage_df


def _build_role_summary(
    cohort_schedule_df: pd.DataFrame,
    calendar_metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for role in ("train", "validation", "eval"):
        sched = cohort_schedule_df[cohort_schedule_df["role"] == role]
        metrics = calendar_metrics_df[calendar_metrics_df["cohort_role"] == role]
        rows.append(
            {
                "cohort_role": role,
                "num_cohorts": int(len(sched)),
                "cutoff_span": f"{sched['cutoff_date'].min()} to {sched['cutoff_date'].max()}" if not sched.empty else "",
                "total_eligible_rows": int(sched["eligible_customers"].sum()) if not sched.empty else 0,
                "total_excluded_rows": int(sched["excluded_customers"].sum()) if not sched.empty else 0,
                "mean_churn_rate": round(float(sched["churn_rate"].mean()), 4) if not sched.empty else np.nan,
                "mean_roc_auc": round(float(metrics["roc_auc"].mean()), 4) if not metrics.empty else np.nan,
                "mean_pr_auc": round(float(metrics["pr_auc"].mean()), 4) if not metrics.empty else np.nan,
                "mean_recall": round(float(metrics["recall"].mean()), 4) if not metrics.empty else np.nan,
                "mean_clv_rmse": round(float(metrics["clv_rmse"].mean()), 2) if not metrics.empty and metrics["clv_rmse"].notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _generate_temporal_visualizations(
    calendar_df: pd.DataFrame,
    acq_df: pd.DataFrame,
    output_dir: Path,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(calendar_df["cutoff_date"], calendar_df["roc_auc"], marker="o", linewidth=2, label="ROC-AUC", color="#1f77b4")
    axes[0].plot(calendar_df["cutoff_date"], calendar_df["pr_auc"], marker="s", linewidth=2, label="PR-AUC", color="#2ca02c")
    axes[0].plot(calendar_df["cutoff_date"], calendar_df["recall"], marker="^", linewidth=2, label="Recall", color="#ff7f0e")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xlabel("Calendar Cutoff Date")
    axes[0].set_ylabel("Metric Score")
    axes[0].set_title("Churn Model Performance Stability Over Calendar Time")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend()

    axes[1].bar(calendar_df["cutoff_date"], calendar_df["actual_churn_rate"] * 100.0, color="#d62728", alpha=0.8)
    axes[1].set_xlabel("Calendar Cutoff Date")
    axes[1].set_ylabel("Actual Cohort Churn Rate (%)")
    axes[1].set_title("Cohort Churn Rate Over Chronological Cutoffs")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    stability_path = output_dir / "temporal_cohort_stability.png"
    fig.savefig(stability_path, dpi=150)
    plt.close(fig)
    paths["temporal_cohort_stability"] = stability_path

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(acq_df["acquisition_cohort"], acq_df["roc_auc"], marker="o", linewidth=2, label="ROC-AUC", color="#1f77b4")
    axes[0].plot(acq_df["acquisition_cohort"], acq_df["pr_auc"], marker="s", linewidth=2, label="PR-AUC", color="#2ca02c")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xlabel("Customer Acquisition Quarter")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Performance Across Acquisition Cohorts (Eval Period)")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].legend()

    axes[1].bar(acq_df["acquisition_cohort"], acq_df["actual_churn_rate"] * 100.0, color="#4c72b0", alpha=0.85, label="Actual Churn %")
    axes[1].plot(acq_df["acquisition_cohort"], acq_df["avg_predicted_churn_prob"] * 100.0, marker="o", color="#d62728", linewidth=2, label="Mean Pred Prob %")
    axes[1].set_xlabel("Customer Acquisition Quarter")
    axes[1].set_ylabel("Rate / Probability (%)")
    axes[1].set_title("Actual Churn vs Predicted Risk by Acquisition Cohort")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend()
    fig.tight_layout()
    acq_path = output_dir / "acquisition_cohort_evaluation.png"
    fig.savefig(acq_path, dpi=150)
    plt.close(fig)
    paths["acquisition_cohort_evaluation"] = acq_path

    return paths


def run_temporal_validation_pipeline(
    config: PlatformConfig,
    all_cohorts_features_df: Optional[pd.DataFrame] = None,
    churn_result: Optional[ChurnModelingResult] = None,
    cohorts: Optional[List[CohortWindowData]] = None,
    save_outputs: bool = True,
) -> TemporalValidationResult:
    """Evaluate churn and CLV model stability across chronological and acquisition cohorts."""
    ensure_project_directories()
    if cohorts is None:
        _, exclusions_raw, cohorts = run_temporal_window_audit(config)
    else:
        exclusions_frames = [c.excluded_customers for c in cohorts if not c.excluded_customers.empty]
        exclusions_raw = pd.concat(exclusions_frames, ignore_index=True) if exclusions_frames else pd.DataFrame()

    cohort_schedule_df = summarize_cohort_schedule(cohorts)

    if all_cohorts_features_df is None:
        _, all_cohorts_features_df, _ = run_feature_engineering_pipeline(config, save_outputs=False)
    if churn_result is None:
        churn_result = run_churn_prediction_pipeline(config, all_cohorts_features_df=all_cohorts_features_df, save_outputs=False)

    calendar_cohort_metrics_df = _compute_walk_forward_calendar_metrics(
        all_cohorts_features_df, churn_result, config.random_seed
    )
    acquisition_cohort_metrics_df, acquisition_vintage_group_df = _compute_acquisition_cohort_metrics(
        all_cohorts_features_df, churn_result
    )
    role_summary_df = _build_role_summary(cohort_schedule_df, calendar_cohort_metrics_df)

    if not exclusions_raw.empty:
        excluded_customers_summary_df = (
            exclusions_raw.groupby(["cohort_name", "exclusion_reason"], as_index=False)
            .size()
            .rename(columns={"size": "excluded_count"})
        )
    else:
        excluded_customers_summary_df = pd.DataFrame(columns=["cohort_name", "exclusion_reason", "excluded_count"])

    val_row = calendar_cohort_metrics_df[calendar_cohort_metrics_df["cohort_role"] == "validation"]
    eval_row = calendar_cohort_metrics_df[calendar_cohort_metrics_df["cohort_role"] == "eval"]

    val_roc = float(val_row["roc_auc"].iloc[0]) if not val_row.empty else np.nan
    eval_roc = float(eval_row["roc_auc"].iloc[0]) if not eval_row.empty else np.nan
    val_pr = float(val_row["pr_auc"].iloc[0]) if not val_row.empty else np.nan
    eval_pr = float(eval_row["pr_auc"].iloc[0]) if not eval_row.empty else np.nan

    stability_summary = {
        "roc_auc_mean_across_cohorts": round(float(calendar_cohort_metrics_df["roc_auc"].mean()), 4),
        "roc_auc_std_across_cohorts": round(float(calendar_cohort_metrics_df["roc_auc"].std(ddof=0)), 4),
        "pr_auc_mean_across_cohorts": round(float(calendar_cohort_metrics_df["pr_auc"].mean()), 4),
        "pr_auc_std_across_cohorts": round(float(calendar_cohort_metrics_df["pr_auc"].std(ddof=0)), 4),
        "recall_mean_across_cohorts": round(float(calendar_cohort_metrics_df["recall"].mean()), 4),
        "val_to_eval_roc_auc_delta": round(eval_roc - val_roc, 4) if np.isfinite(val_roc) and np.isfinite(eval_roc) else np.nan,
        "val_to_eval_pr_auc_delta": round(eval_pr - val_pr, 4) if np.isfinite(val_pr) and np.isfinite(eval_pr) else np.nan,
    }

    visualization_paths: Dict[str, Path] = {}
    report_paths: Dict[str, Path] = {}
    if save_outputs:
        visualization_paths = _generate_temporal_visualizations(
            calendar_cohort_metrics_df,
            acquisition_cohort_metrics_df,
            VISUALIZATIONS_DIR,
        )
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        sched_csv = REPORTS_DIR / "temporal_cohort_schedule.csv"
        role_csv = REPORTS_DIR / "temporal_role_summary.csv"
        cal_csv = REPORTS_DIR / "temporal_calendar_cohort_metrics.csv"
        acq_csv = REPORTS_DIR / "temporal_acquisition_cohort_metrics.csv"
        vint_csv = REPORTS_DIR / "temporal_acquisition_vintage_groups.csv"
        excl_csv = REPORTS_DIR / "temporal_excluded_customers.csv"

        cohort_schedule_df.to_csv(sched_csv, index=False)
        role_summary_df.to_csv(role_csv, index=False)
        calendar_cohort_metrics_df.to_csv(cal_csv, index=False)
        acquisition_cohort_metrics_df.to_csv(acq_csv, index=False)
        acquisition_vintage_group_df.to_csv(vint_csv, index=False)
        excluded_customers_summary_df.to_csv(excl_csv, index=False)

        report_paths = {
            "temporal_cohort_schedule_csv": sched_csv,
            "temporal_role_summary_csv": role_csv,
            "temporal_calendar_metrics_csv": cal_csv,
            "temporal_acquisition_metrics_csv": acq_csv,
            "temporal_vintage_groups_csv": vint_csv,
            "temporal_excluded_customers_csv": excl_csv,
        }

    return TemporalValidationResult(
        cohort_distinction_explanation=COHORT_DISTINCTION_EXPLANATION,
        cohort_schedule_df=cohort_schedule_df,
        role_summary_df=role_summary_df,
        calendar_cohort_metrics_df=calendar_cohort_metrics_df,
        acquisition_cohort_metrics_df=acquisition_cohort_metrics_df,
        acquisition_vintage_group_df=acquisition_vintage_group_df,
        excluded_customers_summary_df=excluded_customers_summary_df,
        stability_summary=stability_summary,
        visualization_paths=visualization_paths,
        report_paths=report_paths,
    )


if __name__ == "__main__":
    from config import get_default_config

    cfg = get_default_config("synthetic")
    all_df = pd.read_parquet(cfg.sqlite_db_path.parent / "customer_features_all_cohorts.parquet")
    churn_res = run_churn_prediction_pipeline(cfg, all_cohorts_features_df=all_df, save_outputs=False)
    res = run_temporal_validation_pipeline(
        cfg, all_cohorts_features_df=all_df, churn_result=churn_res, save_outputs=True
    )
    print("\n--- ROLE SUMMARY ---")
    print(res.role_summary_df.to_string(index=False))
    print("\n--- CALENDAR COHORT STABILITY ---")
    print(res.calendar_cohort_metrics_df.to_string(index=False))
    print("\n--- ACQUISITION VINTAGE GROUPS (EVAL PERIOD) ---")
    print(res.acquisition_vintage_group_df.to_string(index=False))
    print("\nStability Summary:", res.stability_summary)
