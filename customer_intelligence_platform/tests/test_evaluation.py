import sqlite3

from config import get_default_config
from modules.evaluation import run_full_platform_pipeline


def test_full_end_to_end_pipeline_produces_consolidated_reports_and_sqlite() -> None:
    """Verify end-to-end execution produces master table, consolidated comparison, Excel, and SQLite."""
    cfg = get_default_config("synthetic")
    res = run_full_platform_pipeline(cfg, save_outputs=True)

    assert res.data_origin == "SYNTHETIC_SAMPLE"
    assert res.is_synthetic is True
    assert not res.consolidated_model_comparison_df.empty
    assert len(res.business_insights_df) == 4
    assert len(res.customer_intelligence_master_df) == len(res.churn.eval_predictions_df)

    required_master_cols = {
        "customer_id",
        "segment_label",
        "rfm_score",
        "predicted_churn_probability",
        "predicted_churn_class",
        "risk_tier",
        "historical_customer_value",
        "predicted_future_clv",
        "total_expected_clv",
        "data_origin",
    }
    assert required_master_cols.issubset(set(res.customer_intelligence_master_df.columns))

    assert res.report_paths["customer_intelligence_consolidated_excel"].exists()
    assert res.report_paths["customer_intelligence_master_csv"].exists()

    with sqlite3.connect(cfg.sqlite_db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {"customer_intelligence_master", "consolidated_model_comparison"}.issubset(tables)
