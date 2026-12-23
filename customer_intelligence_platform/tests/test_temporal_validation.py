import pandas as pd

from config import PROCESSED_DATA_DIR, get_default_config
from modules.churn_prediction import run_churn_prediction_pipeline
from modules.feature_engineering import run_feature_engineering_pipeline
from modules.temporal_validation import run_temporal_validation_pipeline


def _load_cohorts_df() -> pd.DataFrame:
    feat_path = PROCESSED_DATA_DIR / "customer_features_all_cohorts.parquet"
    if feat_path.exists():
        return pd.read_parquet(feat_path)
    _, all_df, _ = run_feature_engineering_pipeline(get_default_config("synthetic"), save_outputs=True)
    return all_df


def test_temporal_validation_calendar_and_acquisition_cohorts() -> None:
    """Verify walk-forward calendar stability and later acquisition cohort evaluation outputs."""
    cfg = get_default_config("synthetic")
    all_df = _load_cohorts_df()
    churn_res = run_churn_prediction_pipeline(cfg, all_cohorts_features_df=all_df, save_outputs=False)
    val_res = run_temporal_validation_pipeline(
        cfg, all_cohorts_features_df=all_df, churn_result=churn_res, save_outputs=True
    )

    assert set(val_res.role_summary_df["cohort_role"]) == {"train", "validation", "eval"}
    assert len(val_res.calendar_cohort_metrics_df) >= 5
    assert (val_res.calendar_cohort_metrics_df["roc_auc"] > 0.65).all()
    assert set(val_res.acquisition_vintage_group_df["vintage_bucket"]) == {
        "Earlier Acquisition Cohorts",
        "Later Acquisition Cohorts",
    }
    assert not val_res.excluded_customers_summary_df.empty
    assert "calendar-time" in val_res.cohort_distinction_explanation.lower()
    assert "acquisition" in val_res.cohort_distinction_explanation.lower()
    for viz_path in val_res.visualization_paths.values():
        assert viz_path.exists()
