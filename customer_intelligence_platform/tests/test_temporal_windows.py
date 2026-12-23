import pandas as pd

from config import TemporalWindowConfig, get_default_config
from modules.temporal_windows import (
    build_cohort_window,
    run_temporal_window_audit,
)


def test_temporal_windows_enforce_strict_cutoff_boundaries() -> None:
    """Verify observation slices contain no future events and prediction windows mature cleanly."""
    cfg = get_default_config("synthetic")
    summary_df, exclusions_df, cohorts = run_temporal_window_audit(cfg)

    assert len(cohorts) >= 3
    assert summary_df["churn_outcome_matured"].all()
    assert not exclusions_df.empty

    roles = [cohort.role for cohort in cohorts]
    assert roles[-2:] == ["validation", "eval"]
    assert all(role == "train" for role in roles[:-2])

    for idx in range(1, len(cohorts)):
        assert cohorts[idx - 1].prediction_end <= cohorts[idx].cutoff_date

    for cohort in cohorts:
        if not cohort.obs_transactions.empty:
            assert cohort.obs_transactions["transaction_date"].max() <= cohort.cutoff_date
            assert cohort.obs_transactions["transaction_date"].min() >= cohort.observation_start
        if not cohort.history_transactions.empty:
            assert cohort.history_transactions["transaction_date"].max() <= cohort.cutoff_date
        if not cohort.obs_engagement.empty:
            assert cohort.obs_engagement["engagement_date"].max() <= cohort.cutoff_date
            assert cohort.obs_engagement["engagement_date"].min() >= cohort.observation_start
            if "last_login_date" in cohort.obs_engagement.columns:
                valid_logins = cohort.obs_engagement["last_login_date"].dropna()
                if not valid_logins.empty:
                    assert valid_logins.max() <= cohort.cutoff_date
        if not cohort.pred_transactions.empty:
            assert cohort.pred_transactions["transaction_date"].min() > cohort.cutoff_date
            assert cohort.pred_transactions["transaction_date"].max() <= cohort.prediction_end


def test_unmatured_prediction_window_documents_exclusions() -> None:
    """Verify an unmatured cutoff excludes all active candidates rather than fabricating outcomes."""
    from modules.data_cleaning import run_data_cleaning

    cfg = get_default_config("synthetic")
    cleaning_res = run_data_cleaning(cfg, save_outputs=False)
    unmatured_cohort = build_cohort_window(
        cohort_name="unmatured_test",
        role="eval",
        cutoff_date=pd.Timestamp("2025-12-15"),
        transactions_clean=cleaning_res.transactions_clean,
        engagement_clean=cleaning_res.engagement_clean,
        churn_clean=cleaning_res.churn_clean,
        temporal_cfg=TemporalWindowConfig(observation_window_days=180, prediction_window_days=90),
        dataset_max_date=pd.Timestamp("2025-12-31"),
    )

    assert unmatured_cohort.churn_outcome_matured is False
    assert unmatured_cohort.eligible_customers.empty
    assert (
        unmatured_cohort.excluded_customers["exclusion_reason"] == "prediction_window_not_matured"
    ).any()


def test_inactivity_mode_and_subscription_mode_both_work() -> None:
    """Verify configurable churn definitions support both subscription_label and inactivity modes."""
    cfg_sub = get_default_config("synthetic")
    cfg_sub.temporal.churn_definition_mode = "subscription_label"
    summary_sub, _, cohorts_sub = run_temporal_window_audit(cfg_sub)
    assert summary_sub["eligible_customers"].min() > 100
    assert set(cohorts_sub[-1].targets_df["label_source"]).issubset({"subscription_churn_date"})

    cfg_inact = get_default_config("synthetic")
    cfg_inact.temporal.churn_definition_mode = "inactivity"
    summary_inact, _, cohorts_inact = run_temporal_window_audit(cfg_inact)
    assert summary_inact["eligible_customers"].min() > 100
    assert set(cohorts_inact[-1].targets_df["label_source"]).issubset({"inactivity_threshold"})
