import pandas as pd

from config import PROCESSED_DATA_DIR, get_default_config
from modules.customer_segmentation import run_customer_segmentation_pipeline
from modules.feature_engineering import run_feature_engineering_pipeline


def _load_or_build_cohorts_df() -> pd.DataFrame:
    parquet_path = PROCESSED_DATA_DIR / "customer_features_all_cohorts.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    _, all_df, _ = run_feature_engineering_pipeline(get_default_config("synthetic"), save_outputs=True)
    return all_df


def test_customer_segmentation_produces_valid_clusters_and_artifacts() -> None:
    """Verify K-Means segmentation fits pre-cutoff features, computes silhouette, and exports charts."""
    cfg = get_default_config("synthetic")
    all_df = _load_or_build_cohorts_df()
    result = run_customer_segmentation_pipeline(cfg, all_cohorts_features_df=all_df, save_outputs=True)

    assert result.selected_k >= 4
    assert -1.0 < result.silhouette_score_value < 1.0
    assert len(result.cluster_summary_df) == result.selected_k
    assert result.cluster_summary_df["customer_count"].sum() == len(result.segmented_customers_df)
    assert result.segmented_customers_df["segment_label"].notna().all()
    assert result.model_paths["segmentation_pipeline"].exists()
    for viz_path in result.visualization_paths.values():
        assert viz_path.exists()
