import numpy as np
import pandas as pd

from config import PROCESSED_DATA_DIR, REPORTS_DIR, get_default_config
from modules.clv_forecasting import run_clv_forecasting_pipeline
from modules.customer_segmentation import run_customer_segmentation_pipeline
from modules.feature_engineering import run_feature_engineering_pipeline


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    feat_path = PROCESSED_DATA_DIR / "customer_features_all_cohorts.parquet"
    if feat_path.exists():
        all_df = pd.read_parquet(feat_path)
    else:
        _, all_df, _ = run_feature_engineering_pipeline(get_default_config("synthetic"), save_outputs=True)

    seg_path = REPORTS_DIR / "customer_segmentation_assignments.csv"
    if seg_path.exists():
        seg_df = pd.read_csv(seg_path)
    else:
        seg_res = run_customer_segmentation_pipeline(
            get_default_config("synthetic"), all_cohorts_features_df=all_df, save_outputs=True
        )
        seg_df = seg_res.segmented_customers_df
    return all_df, seg_df


def test_clv_forecasting_models_and_components() -> None:
    """Verify BG/NBD + Gamma-Gamma and ML CLV models run, validate on 90d, and export reports."""
    cfg = get_default_config("synthetic")
    all_df, seg_df = _load_inputs()

    res = run_clv_forecasting_pipeline(
        cfg,
        all_cohorts_features_df=all_df,
        segmented_customers_df=seg_df,
        save_outputs=True,
    )

    assert res.eval_outcomes_matured is True
    assert res.validation_status == "VALIDATED_ON_MATURED_OUTCOMES"
    assert {"BG/NBD + Gamma-Gamma", "Ridge Regression", "Gradient Boosting Regressor", "XGBoost Regressor"}.issubset(
        set(res.model_comparison_df["model"])
    )
    assert res.model_comparison_df["rmse"].notna().all()
    assert (res.clv_predictions_df["predicted_future_clv"] >= 0).all()
    assert np.allclose(
        res.clv_predictions_df["total_expected_clv"],
        res.clv_predictions_df["historical_customer_value"] + res.clv_predictions_df["predicted_future_clv"],
        atol=0.05,
    )
    assert set(res.horizon_summary_df["horizon_days"]) == {90, 180, 365}
    for viz_path in res.visualization_paths.values():
        assert viz_path.exists()


def test_unmatured_clv_horizon_does_not_claim_validation() -> None:
    """Verify 365-day forecast on eval cohort refuses to claim validated error metrics when outcomes are unavailable."""
    cfg = get_default_config("synthetic")
    cfg.temporal.clv_forecast_horizon_days = 365
    all_df, seg_df = _load_inputs()

    res = run_clv_forecasting_pipeline(
        cfg,
        all_cohorts_features_df=all_df,
        segmented_customers_df=seg_df,
        dataset_max_date=pd.Timestamp("2025-12-31"),
        save_outputs=False,
    )

    assert res.eval_outcomes_matured is False
    assert res.validation_status == "UNMATURED_HORIZON_NOT_VALIDATED"
    assert res.model_comparison_df["rmse"].isna().all()
    assert res.clv_predictions_df["actual_future_clv"].isna().all()
    assert (res.clv_predictions_df["predicted_future_clv"] >= 0).all()
