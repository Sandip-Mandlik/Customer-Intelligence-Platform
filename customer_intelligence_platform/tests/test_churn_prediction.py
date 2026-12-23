import joblib
import pandas as pd

from config import PROCESSED_DATA_DIR, get_default_config
from modules.churn_prediction import run_churn_prediction_pipeline
from modules.feature_engineering import run_feature_engineering_pipeline


def _load_or_build_cohorts_df() -> pd.DataFrame:
    parquet_path = PROCESSED_DATA_DIR / "customer_features_all_cohorts.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    _, all_df, _ = run_feature_engineering_pipeline(get_default_config("synthetic"), save_outputs=True)
    return all_df


def test_churn_pipeline_trains_all_six_models_and_saves_artifacts() -> None:
    """Verify all six churn models train, produce valid probabilities, and save models and reports."""
    cfg = get_default_config("synthetic")
    all_df = _load_or_build_cohorts_df()
    result = run_churn_prediction_pipeline(cfg, all_cohorts_features_df=all_df, save_outputs=True)

    expected_models = {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "XGBoost",
        "LightGBM",
    }
    assert set(result.eval_metrics_df["model"]) == expected_models
    assert result.best_model_name in expected_models
    assert (result.eval_metrics_df["roc_auc"] > 0.5).all()
    assert (result.eval_metrics_df["pr_auc"] > 0.15).all()

    probs = result.eval_predictions_df["predicted_churn_probability"]
    assert probs.between(0.0, 1.0).all()
    assert result.model_paths["best_churn_model"].exists()
    loaded = joblib.load(result.model_paths["best_churn_model"])
    assert loaded["model_name"] == result.best_model_name

    for viz_path in result.visualization_paths.values():
        assert viz_path.exists()


def test_eval_cohort_labels_never_influence_training_or_threshold_selection() -> None:
    """Flip final eval cohort churn labels to prove zero influence on training, model selection, or predictions."""
    cfg = get_default_config("synthetic")
    all_df = _load_or_build_cohorts_df()

    base_res = run_churn_prediction_pipeline(cfg, all_cohorts_features_df=all_df, save_outputs=False)

    corrupted_df = all_df.copy()
    eval_mask = corrupted_df["cohort_role"] == "eval"
    corrupted_df.loc[eval_mask, "churn_target"] = 1 - corrupted_df.loc[eval_mask, "churn_target"].astype(int)

    corrupted_res = run_churn_prediction_pipeline(cfg, all_cohorts_features_df=corrupted_df, save_outputs=False)

    assert base_res.best_model_name == corrupted_res.best_model_name
    assert base_res.best_threshold == corrupted_res.best_threshold
    pd.testing.assert_series_equal(
        base_res.eval_predictions_df["predicted_churn_probability"],
        corrupted_res.eval_predictions_df["predicted_churn_probability"],
    )
