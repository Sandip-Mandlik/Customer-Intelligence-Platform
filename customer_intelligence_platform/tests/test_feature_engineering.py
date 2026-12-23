import pandas as pd

from config import TemporalWindowConfig, get_default_config
from modules.data_cleaning import run_data_cleaning
from modules.feature_engineering import (
    LEAKAGE_FORBIDDEN_COLUMNS,
    engineer_cohort_features,
    get_model_feature_columns,
    run_feature_engineering_pipeline,
)
from modules.temporal_windows import build_cohort_window


def test_feature_engineering_counterfactual_future_mutation_has_zero_leakage() -> None:
    """Mutate post-cutoff transactions, engagement, and churn labels to prove zero feature leakage."""
    cfg = get_default_config("synthetic")
    clean = run_data_cleaning(cfg, save_outputs=False)
    cutoff = pd.Timestamp("2025-04-05")
    temporal_cfg = TemporalWindowConfig(observation_window_days=180, prediction_window_days=90)

    baseline_cohort = build_cohort_window(
        cohort_name="leak_check_base",
        role="train",
        cutoff_date=cutoff,
        transactions_clean=clean.transactions_clean,
        engagement_clean=clean.engagement_clean,
        churn_clean=clean.churn_clean,
        temporal_cfg=temporal_cfg,
    )
    baseline_features = engineer_cohort_features(baseline_cohort, temporal_cfg, include_targets=False)

    mutated_tx = clean.transactions_clean.copy()
    post_tx_mask = mutated_tx["transaction_date"] > cutoff
    mutated_tx.loc[post_tx_mask, "transaction_amount"] = 999999.0
    mutated_tx.loc[post_tx_mask, "quantity"] = 500

    mutated_eng = clean.engagement_clean.copy()
    post_eng_mask = mutated_eng["engagement_date"] > cutoff
    mutated_eng.loc[post_eng_mask, "website_visits"] = 9999
    mutated_eng.loc[post_eng_mask, "engagement_score"] = 0.0

    mutated_churn = clean.churn_clean.copy()
    post_churn_mask = mutated_churn["churn_date"].notna() & (mutated_churn["churn_date"] > cutoff)
    mutated_churn.loc[post_churn_mask, "churn_status"] = "Active"
    mutated_churn.loc[post_churn_mask, "last_active_date"] = pd.Timestamp("2099-01-01")

    mutated_cohort = build_cohort_window(
        cohort_name="leak_check_base",
        role="train",
        cutoff_date=cutoff,
        transactions_clean=mutated_tx,
        engagement_clean=mutated_eng,
        churn_clean=mutated_churn,
        temporal_cfg=temporal_cfg,
    )
    mutated_features = engineer_cohort_features(mutated_cohort, temporal_cfg, include_targets=False)

    pd.testing.assert_frame_equal(baseline_features, mutated_features)


def test_feature_columns_exclude_all_forbidden_and_target_fields() -> None:
    """Verify model input columns contain no forbidden target or post-cutoff metadata fields."""
    cfg = get_default_config("synthetic")
    eval_df, all_df, paths = run_feature_engineering_pipeline(cfg, save_outputs=True)

    assert len(eval_df) > 500
    assert len(all_df) > len(eval_df)
    assert paths["eval_features_parquet"].exists()
    assert paths["eval_features_csv"].exists()

    num_cols, cat_cols = get_model_feature_columns(eval_df)
    model_cols = set(num_cols) | set(cat_cols)
    assert model_cols.isdisjoint(LEAKAGE_FORBIDDEN_COLUMNS)
    assert "customer_id" not in model_cols
    assert "cohort_role" not in model_cols
    assert {"recency_days", "frequency", "monetary_value", "rfm_score", "engagement_score", "customer_tenure_days"}.issubset(
        model_cols
    )
    assert eval_df["r_score"].between(1, 5).all()
    assert eval_df["f_score"].between(1, 5).all()
    assert eval_df["m_score"].between(1, 5).all()
