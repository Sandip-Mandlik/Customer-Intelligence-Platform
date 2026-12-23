from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import PROCESSED_DATA_DIR, REPORTS_DIR, PlatformConfig, TemporalWindowConfig
from modules.temporal_windows import CohortWindowData


LEAKAGE_FORBIDDEN_COLUMNS = {
    "churn_status",
    "churn_date",
    "last_active_date",
    "subscription_status",
    "churn_target",
    "future_monetary_value",
    "future_transaction_count",
}


def _safe_quantile_score(series: pd.Series, ascending_is_better: bool, bins: int = 5) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=int)
    ranked = series.rank(method="first", ascending=ascending_is_better)
    if ranked.nunique() < bins:
        scaled = np.ceil(bins * ranked / max(1, len(ranked))).astype(int)
        return scaled.clip(1, bins)
    labels = list(range(1, bins + 1))
    return pd.qcut(ranked, q=bins, labels=labels).astype(int)


def _compute_mode_or_default(series: pd.Series, default_value: str = "None") -> str:
    clean = series.dropna()
    if clean.empty:
        return default_value
    modes = clean.mode()
    if modes.empty:
        return default_value
    return str(modes.iloc[0])


def _aggregate_transaction_features(
    cohort: CohortWindowData,
    temporal_cfg: TemporalWindowConfig,
) -> pd.DataFrame:
    base = cohort.eligible_customers[["customer_id", "customer_start_date", "cutoff_date", "tenure_days_at_cutoff"]].copy()
    cutoff_ts = cohort.cutoff_date
    w_obs = temporal_cfg.observation_window_days
    qualifying_statuses = {status.lower() for status in temporal_cfg.qualifying_order_statuses}

    obs_tx = cohort.obs_transactions.copy()
    hist_tx = cohort.history_transactions.copy()

    if not obs_tx.empty and (obs_tx["transaction_date"] > cutoff_ts).any():
        raise AssertionError("Temporal leakage detected in obs_transactions after cutoff_date.")
    if not hist_tx.empty and (hist_tx["transaction_date"] > cutoff_ts).any():
        raise AssertionError("Temporal leakage detected in history_transactions after cutoff_date.")

    if "order_status" in obs_tx.columns:
        obs_qual = obs_tx[obs_tx["order_status"].str.lower().isin(qualifying_statuses)].copy()
        hist_qual = hist_tx[hist_tx["order_status"].str.lower().isin(qualifying_statuses)].copy()
    else:
        obs_qual = obs_tx.copy()
        hist_qual = hist_tx.copy()

    if not obs_qual.empty:
        agg_spec: Dict[str, Tuple[str, object]] = {
            "frequency": ("transaction_id", "count") if "transaction_id" in obs_qual.columns else ("transaction_date", "count"),
            "obs_last_purchase_date": ("transaction_date", "max"),
        }
        if "transaction_amount" in obs_qual.columns:
            agg_spec["monetary_value"] = ("transaction_amount", "sum")
            agg_spec["average_order_value"] = ("transaction_amount", "mean")
        if "quantity" in obs_qual.columns:
            agg_spec["average_purchase_quantity"] = ("quantity", "mean")
        if "discount" in obs_qual.columns:
            obs_qual["is_discounted"] = (obs_qual["discount"] > 0).astype(int)
            agg_spec["discount_usage_rate"] = ("is_discounted", "mean")
            agg_spec["average_discount_amount"] = ("discount", "mean")
        if "product_id" in obs_qual.columns:
            agg_spec["unique_products_count"] = ("product_id", "nunique")
        if "product_category" in obs_qual.columns:
            agg_spec["product_category_diversity"] = ("product_category", "nunique")
            agg_spec["primary_product_category"] = ("product_category", _compute_mode_or_default)
        if "payment_method" in obs_qual.columns:
            agg_spec["primary_payment_method"] = ("payment_method", _compute_mode_or_default)

        obs_agg = obs_qual.groupby("customer_id", as_index=False).agg(**agg_spec)
        recent_30_cut = cutoff_ts - pd.Timedelta(days=30)
        recent_60_cut = cutoff_ts - pd.Timedelta(days=60)
        recent_30 = (
            obs_qual[obs_qual["transaction_date"] >= recent_30_cut]
            .groupby("customer_id")
            .size()
            .rename("recent_30d_txn_count")
        )
        recent_60 = (
            obs_qual[obs_qual["transaction_date"] >= recent_60_cut]
            .groupby("customer_id")
            .size()
            .rename("recent_60d_txn_count")
        )
        obs_agg = obs_agg.merge(recent_30, on="customer_id", how="left").merge(recent_60, on="customer_id", how="left")
    else:
        obs_agg = pd.DataFrame(columns=["customer_id"])

    if not obs_tx.empty and "order_status" in obs_tx.columns:
        obs_tx["is_refund_or_cancel"] = obs_tx["order_status"].str.lower().isin({"refunded", "cancelled"}).astype(int)
        all_agg_spec: Dict[str, Tuple[str, object]] = {
            "all_obs_txn_count": ("transaction_date", "count"),
            "refund_or_cancel_rate": ("is_refund_or_cancel", "mean"),
        }
        if "transaction_amount" in obs_tx.columns:
            all_agg_spec["gross_transaction_value"] = ("transaction_amount", "sum")
        all_obs_agg = obs_tx.groupby("customer_id", as_index=False).agg(**all_agg_spec)
    else:
        all_obs_agg = pd.DataFrame(columns=["customer_id"])

    if not hist_qual.empty:
        hist_spec: Dict[str, Tuple[str, object]] = {
            "historical_frequency": ("transaction_date", "count"),
            "first_purchase_date": ("transaction_date", "min"),
            "last_purchase_date": ("transaction_date", "max"),
        }
        if "transaction_amount" in hist_qual.columns:
            hist_spec["historical_total_value"] = ("transaction_amount", "sum")
        hist_agg = hist_qual.groupby("customer_id", as_index=False).agg(**hist_spec)
    else:
        hist_agg = pd.DataFrame(columns=["customer_id"])

    merged = (
        base.merge(obs_agg, on="customer_id", how="left")
        .merge(all_obs_agg, on="customer_id", how="left")
        .merge(hist_agg, on="customer_id", how="left")
    )

    zero_fill_cols = [
        "frequency",
        "monetary_value",
        "average_order_value",
        "average_purchase_quantity",
        "discount_usage_rate",
        "average_discount_amount",
        "unique_products_count",
        "product_category_diversity",
        "recent_30d_txn_count",
        "recent_60d_txn_count",
        "all_obs_txn_count",
        "refund_or_cancel_rate",
        "gross_transaction_value",
        "historical_frequency",
        "historical_total_value",
    ]
    for col in zero_fill_cols:
        if col not in merged.columns:
            merged[col] = 0.0
        merged[col] = merged[col].fillna(0.0)

    for int_col in ("frequency", "unique_products_count", "product_category_diversity", "recent_30d_txn_count", "recent_60d_txn_count", "all_obs_txn_count", "historical_frequency"):
        merged[int_col] = merged[int_col].astype(int)

    for str_col in ("primary_payment_method", "primary_product_category"):
        if str_col not in merged.columns:
            merged[str_col] = "None"
        merged[str_col] = merged[str_col].fillna("None")

    for date_col in ("first_purchase_date", "last_purchase_date"):
        if date_col not in merged.columns:
            merged[date_col] = pd.NaT
        else:
            merged[date_col] = pd.to_datetime(merged[date_col], errors="coerce")

    merged["total_transaction_value"] = merged["monetary_value"]
    merged["has_purchase_history"] = (merged["historical_frequency"] > 0).astype(int)

    last_purchase_ref = merged["last_purchase_date"]
    raw_recency = (cutoff_ts - last_purchase_ref).dt.days
    merged["recency_days"] = raw_recency.fillna(w_obs + 1).astype(int)

    effective_obs_days = merged["tenure_days_at_cutoff"].clip(lower=1, upper=w_obs)
    merged["purchase_frequency"] = (merged["frequency"] / (effective_obs_days / 30.0)).round(4)

    prior_120_count = (merged["frequency"] - merged["recent_60d_txn_count"]).clip(lower=0)
    recent_60_rate = merged["recent_60d_txn_count"] / 2.0
    prior_120_rate = prior_120_count / 4.0
    merged["txn_velocity_ratio"] = np.where(
        prior_120_rate > 0,
        recent_60_rate / prior_120_rate,
        np.where(recent_60_rate > 0, 2.0, 1.0),
    ).round(4)

    merged["bgnbd_repeat_frequency"] = (merged["historical_frequency"] - 1).clip(lower=0).astype(int)
    merged["bgnbd_recency_days"] = (
        (merged["last_purchase_date"] - merged["first_purchase_date"]).dt.days.fillna(0).clip(lower=0).astype(int)
    )
    merged["bgnbd_T_days"] = (
        (cutoff_ts - merged["first_purchase_date"]).dt.days.fillna(0).clip(lower=0).astype(int)
    )

    return merged


def _aggregate_engagement_features(
    cohort: CohortWindowData,
    temporal_cfg: TemporalWindowConfig,
) -> pd.DataFrame:
    base = cohort.eligible_customers[["customer_id", "cutoff_date", "tenure_days_at_cutoff"]].copy()
    cutoff_ts = cohort.cutoff_date
    w_obs = temporal_cfg.observation_window_days

    obs_eng = cohort.obs_engagement.copy()
    hist_eng = cohort.history_engagement.copy()

    if not obs_eng.empty and (obs_eng["engagement_date"] > cutoff_ts).any():
        raise AssertionError("Temporal leakage detected in obs_engagement after cutoff_date.")
    if not hist_eng.empty and (hist_eng["engagement_date"] > cutoff_ts).any():
        raise AssertionError("Temporal leakage detected in history_engagement after cutoff_date.")

    if not obs_eng.empty:
        obs_eng_sorted = obs_eng.sort_values(["customer_id", "engagement_date"])
        eng_agg_spec: Dict[str, Tuple[str, object]] = {
            "engagement_record_count": ("engagement_date", "count"),
        }
        if "website_visits" in obs_eng_sorted.columns:
            eng_agg_spec["total_website_visits"] = ("website_visits", "sum")
        if "app_sessions" in obs_eng_sorted.columns:
            eng_agg_spec["avg_app_sessions"] = ("app_sessions", "mean")
            eng_agg_spec["total_app_sessions"] = ("app_sessions", "sum")
        if "email_interactions" in obs_eng_sorted.columns:
            eng_agg_spec["total_email_interactions"] = ("email_interactions", "sum")
        if "support_tickets" in obs_eng_sorted.columns:
            eng_agg_spec["total_support_tickets"] = ("support_tickets", "sum")
        if "support_interactions" in obs_eng_sorted.columns:
            eng_agg_spec["total_support_interactions"] = ("support_interactions", "sum")
        if "marketing_responses" in obs_eng_sorted.columns:
            eng_agg_spec["total_marketing_responses"] = ("marketing_responses", "sum")
        if "engagement_score" in obs_eng_sorted.columns:
            eng_agg_spec["engagement_score"] = ("engagement_score", "mean")
            eng_agg_spec["latest_engagement_score"] = ("engagement_score", "last")
        if "last_login_date" in obs_eng_sorted.columns:
            eng_agg_spec["obs_last_login_date"] = ("last_login_date", "max")

        eng_agg = obs_eng_sorted.groupby("customer_id", as_index=False).agg(**eng_agg_spec)

        if "engagement_score" in obs_eng_sorted.columns:
            recent_45_cut = cutoff_ts - pd.Timedelta(days=45)
            recent_eng = (
                obs_eng_sorted[obs_eng_sorted["engagement_date"] >= recent_45_cut]
                .groupby("customer_id")["engagement_score"]
                .mean()
                .rename("recent_45d_engagement_score")
            )
            prior_eng = (
                obs_eng_sorted[obs_eng_sorted["engagement_date"] < recent_45_cut]
                .groupby("customer_id")["engagement_score"]
                .mean()
                .rename("prior_engagement_score")
            )
            eng_agg = eng_agg.merge(recent_eng, on="customer_id", how="left").merge(
                prior_eng, on="customer_id", how="left"
            )
    else:
        eng_agg = pd.DataFrame(columns=["customer_id"])

    if not hist_eng.empty and "last_login_date" in hist_eng.columns:
        hist_login = (
            hist_eng.groupby("customer_id", as_index=False)["last_login_date"]
            .max()
            .rename(columns={"last_login_date": "hist_last_login_date"})
        )
        merged = base.merge(eng_agg, on="customer_id", how="left").merge(hist_login, on="customer_id", how="left")
    else:
        merged = base.merge(eng_agg, on="customer_id", how="left")

    merged["has_engagement_history"] = (merged.get("engagement_record_count", pd.Series(0, index=merged.index)).fillna(0) > 0).astype(int)

    for col in (
        "engagement_record_count",
        "total_website_visits",
        "total_app_sessions",
        "total_email_interactions",
        "total_support_tickets",
        "total_support_interactions",
        "total_marketing_responses",
    ):
        if col not in merged.columns:
            merged[col] = 0.0
        merged[col] = merged[col].fillna(0.0)

    if "avg_app_sessions" not in merged.columns:
        merged["avg_app_sessions"] = 0.0
    merged["avg_app_sessions"] = merged["avg_app_sessions"].fillna(0.0).round(4)

    effective_obs_months = (merged["tenure_days_at_cutoff"].clip(lower=1, upper=w_obs) / 30.0)
    merged["email_interaction_frequency"] = (merged["total_email_interactions"] / effective_obs_months).round(4)
    merged["support_ticket_frequency"] = (merged["total_support_tickets"] / effective_obs_months).round(4)

    merged["marketing_response_rate"] = np.where(
        merged["total_email_interactions"] > 0,
        (merged["total_marketing_responses"] / merged["total_email_interactions"]).clip(0.0, 1.0),
        0.0,
    ).round(4)

    if "hist_last_login_date" in merged.columns:
        hist_login_ts = pd.to_datetime(merged["hist_last_login_date"], errors="coerce")
        login_days = (cutoff_ts - hist_login_ts).dt.days
        merged["days_since_last_login"] = login_days.fillna(w_obs + 1).clip(lower=0).astype(int)
    else:
        merged["days_since_last_login"] = w_obs + 1

    if "engagement_score" not in merged.columns:
        merged["engagement_score"] = np.nan
    if "latest_engagement_score" not in merged.columns:
        merged["latest_engagement_score"] = np.nan

    if {"recent_45d_engagement_score", "prior_engagement_score"}.issubset(merged.columns):
        merged["engagement_score_trend"] = (
            merged["recent_45d_engagement_score"] - merged["prior_engagement_score"]
        ).round(3)
    else:
        merged["engagement_score_trend"] = np.nan

    keep_cols = [
        "customer_id",
        "has_engagement_history",
        "engagement_record_count",
        "total_website_visits",
        "avg_app_sessions",
        "total_app_sessions",
        "email_interaction_frequency",
        "support_ticket_frequency",
        "total_support_tickets",
        "total_support_interactions",
        "days_since_last_login",
        "engagement_score",
        "latest_engagement_score",
        "engagement_score_trend",
        "marketing_response_rate",
    ]
    return merged[keep_cols]


def _derive_activity_status(recency_days: int, has_purchase: int, days_since_login: int) -> str:
    if has_purchase == 0 and days_since_login > 90:
        return "Inactive_No_Purchase"
    if recency_days <= 30:
        return "Active_Recent"
    if recency_days <= 90:
        return "Active_Moderate"
    return "Dormant_At_Risk"


def engineer_cohort_features(
    cohort: CohortWindowData,
    temporal_cfg: TemporalWindowConfig,
    include_targets: bool = False,
) -> pd.DataFrame:
    """Create a complete leak-free customer-level feature table with RFM scores for one cohort."""
    if cohort.eligible_customers.empty:
        return pd.DataFrame()

    tx_features = _aggregate_transaction_features(cohort, temporal_cfg)
    eng_features = _aggregate_engagement_features(cohort, temporal_cfg)

    meta = cohort.eligible_customers[
        ["customer_id", "customer_start_date", "subscription_status", "cutoff_date", "tenure_days_at_cutoff", "cohort_name"]
    ].copy()
    meta["is_subscription_account"] = (
        meta["subscription_status"].astype(str).str.lower().isin({"active", "paused", "cancelled"}).astype(int)
    )
    meta["acquisition_cohort"] = meta["customer_start_date"].dt.to_period("Q").astype(str)
    meta["acquisition_month"] = meta["customer_start_date"].dt.to_period("M").astype(str)
    meta["customer_tenure_days"] = meta["tenure_days_at_cutoff"].astype(int)

    features = meta.drop(columns=["subscription_status", "tenure_days_at_cutoff"]).merge(
        tx_features.drop(columns=["customer_start_date", "cutoff_date", "tenure_days_at_cutoff"]),
        on="customer_id",
        how="left",
    ).merge(eng_features, on="customer_id", how="left")

    features["customer_activity_status"] = [
        _derive_activity_status(int(rec), int(has_p), int(login_d))
        for rec, has_p, login_d in zip(
            features["recency_days"],
            features["has_purchase_history"],
            features["days_since_last_login"],
        )
    ]

    features["r_score"] = _safe_quantile_score(features["recency_days"], ascending_is_better=False, bins=5)
    features["f_score"] = _safe_quantile_score(features["frequency"], ascending_is_better=True, bins=5)
    features["m_score"] = _safe_quantile_score(features["monetary_value"], ascending_is_better=True, bins=5)
    features["rfm_score"] = features["r_score"] + features["f_score"] + features["m_score"]
    features["rfm_segment_code"] = (
        features["r_score"].astype(str) + features["f_score"].astype(str) + features["m_score"].astype(str)
    )

    forbidden_present = LEAKAGE_FORBIDDEN_COLUMNS.intersection(set(features.columns))
    if forbidden_present:
        raise AssertionError(f"Forbidden leakage columns found in feature table: {sorted(forbidden_present)}")

    if include_targets and not cohort.targets_df.empty:
        target_cols = [
            "customer_id",
            "churn_target",
            "label_source",
            "future_monetary_value",
            "future_transaction_count",
            "clv_horizon_days",
            "clv_outcome_matured",
        ]
        features = features.merge(cohort.targets_df[target_cols], on="customer_id", how="left")

    return features.reset_index(drop=True)


def get_model_feature_columns(feature_df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return numerical and categorical model input feature column lists excluding identifiers and targets."""
    excluded = {
        "customer_id",
        "customer_start_date",
        "cutoff_date",
        "cohort_name",
        "cohort_role",
        "first_purchase_date",
        "last_purchase_date",
        "obs_last_purchase_date",
        "acquisition_month",
        "rfm_segment_code",
        "churn_target",
        "label_source",
        "future_monetary_value",
        "future_transaction_count",
        "clv_horizon_days",
        "clv_outcome_matured",
        "churn_status",
        "churn_date",
        "last_active_date",
        "subscription_status",
    }
    candidate_cols = [col for col in feature_df.columns if col not in excluded]
    numerical_cols = [
        col for col in candidate_cols if pd.api.types.is_numeric_dtype(feature_df[col])
    ]
    categorical_cols = [
        col for col in candidate_cols if col not in numerical_cols
    ]
    return numerical_cols, categorical_cols


def run_feature_engineering_pipeline(
    config: PlatformConfig,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Path]]:
    """Engineer features for all chronological cohorts and export the latest mature feature table."""
    from modules.temporal_windows import run_temporal_window_audit

    _, _, cohorts = run_temporal_window_audit(config)
    cohort_feature_frames: List[pd.DataFrame] = []
    for cohort in cohorts:
        df_feat = engineer_cohort_features(cohort, config.temporal, include_targets=True)
        if not df_feat.empty:
            df_feat["cohort_role"] = cohort.role
            cohort_feature_frames.append(df_feat)

    all_cohorts_features_df = pd.concat(cohort_feature_frames, ignore_index=True)
    eval_features_df = all_cohorts_features_df[all_cohorts_features_df["cohort_role"] == "eval"].copy()

    saved_paths: Dict[str, Path] = {}
    if save_outputs:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        eval_parquet = PROCESSED_DATA_DIR / "customer_features_eval.parquet"
        all_parquet = PROCESSED_DATA_DIR / "customer_features_all_cohorts.parquet"
        eval_csv = REPORTS_DIR / "customer_feature_dataset.csv"
        eval_features_df.to_parquet(eval_parquet, index=False)
        all_cohorts_features_df.to_parquet(all_parquet, index=False)
        eval_features_df.to_csv(eval_csv, index=False)
        saved_paths = {
            "eval_features_parquet": eval_parquet,
            "all_cohorts_features_parquet": all_parquet,
            "eval_features_csv": eval_csv,
        }

    return eval_features_df, all_cohorts_features_df, saved_paths


if __name__ == "__main__":
    from config import get_default_config

    cfg = get_default_config("synthetic")
    eval_df, all_df, paths = run_feature_engineering_pipeline(cfg, save_outputs=True)
    num_cols, cat_cols = get_model_feature_columns(eval_df)
    print(f"Latest Mature Cohort Rows: {len(eval_df)}, Total Cohort-Customer Rows: {len(all_df)}")
    print(f"Model Numerical Features ({len(num_cols)}): {num_cols}")
    print(f"Model Categorical Features ({len(cat_cols)}): {cat_cols}")
    print("\n--- SAMPLE RFM & LIFECYCLE SUMMARY ---")
    print(
        eval_df[
            ["customer_id", "recency_days", "frequency", "monetary_value", "rfm_score", "engagement_score", "customer_tenure_days", "churn_target"]
        ].head(10).to_string(index=False)
    )
