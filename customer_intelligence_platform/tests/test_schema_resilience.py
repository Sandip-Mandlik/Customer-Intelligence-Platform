from pathlib import Path

import numpy as np
import pandas as pd

from config import get_default_config
from modules.data_cleaning import run_data_cleaning
from modules.data_inventory import run_data_inventory
from modules.feature_engineering import engineer_cohort_features
from modules.temporal_windows import resolve_dataset_bounds, run_temporal_window_audit


def test_minimal_aliased_real_schema_pipeline_runs_without_fabricating_missing_fields(tmp_path: Path) -> None:
    """Verify ingestion, cleaning, temporal slicing, and feature engineering handle partial aliased schemas."""
    rng = np.random.default_rng(7)
    n_customers = 60
    start_dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 120, size=n_customers), unit="D")
    cust_ids = [f"REAL_{i:03d}" for i in range(n_customers)]

    churn_df = pd.DataFrame(
        {
            "cust_id": cust_ids,
            "signup_date": start_dates.strftime("%Y-%m-%d"),
            "churn_flag": ["Unknown"] * n_customers,
        }
    )

    tx_rows = []
    eng_rows = []
    for idx, cid in enumerate(cust_ids):
        s_date = start_dates[idx]
        for k in range(6):
            tx_date = s_date + pd.Timedelta(days=int(k * 45 + rng.integers(1, 20)))
            if tx_date <= pd.Timestamp("2025-06-30"):
                tx_rows.append(
                    {
                        "cust_id": cid,
                        "order_date": tx_date.strftime("%Y-%m-%d"),
                        "amount": round(float(rng.uniform(25.0, 200.0)), 2),
                    }
                )
        for k in range(5):
            e_date = s_date + pd.Timedelta(days=int(k * 50 + 10))
            if e_date <= pd.Timestamp("2025-06-30"):
                eng_rows.append(
                    {
                        "cust_id": cid,
                        "activity_date": e_date.strftime("%Y-%m-%d"),
                        "web_visits": int(rng.integers(1, 15)),
                    }
                )

    tx_path = tmp_path / "tx_minimal.csv"
    eng_path = tmp_path / "eng_minimal.csv"
    churn_path = tmp_path / "churn_minimal.csv"
    pd.DataFrame(tx_rows).to_csv(tx_path, index=False)
    pd.DataFrame(eng_rows).to_csv(eng_path, index=False)
    churn_df.to_csv(churn_path, index=False)

    cfg = get_default_config("real")
    cfg.transactions_path = tx_path
    cfg.engagement_path = eng_path
    cfg.churn_path = churn_path
    cfg.temporal.churn_definition_mode = "inactivity"
    cfg.temporal.observation_window_days = 120
    cfg.temporal.prediction_window_days = 60
    cfg.temporal.churn_inactivity_threshold_days = 60

    inv = run_data_inventory(cfg, save_outputs=False)
    assert inv.data_origin == "REAL_UPLOADED"
    missing_fields = set(
        inv.schema_mapping_df.loc[
            inv.schema_mapping_df["mapping_status"] == "MISSING_FROM_SOURCE", "logical_field"
        ]
    )
    assert {"discount", "app_sessions", "churn_date"}.issubset(missing_fields)

    clean = run_data_cleaning(cfg, inventory_result=inv, save_outputs=False)
    min_d, max_d = resolve_dataset_bounds(
        clean.transactions_clean, clean.engagement_clean, clean.churn_clean, cfg.temporal
    )
    assert min_d < max_d

    _, _, cohorts = run_temporal_window_audit(cfg, cleaning_result=clean)
    assert len(cohorts) >= 2
    feat_df = engineer_cohort_features(cohorts[-1], cfg.temporal, include_targets=True)
    assert not feat_df.empty
    assert "recency_days" in feat_df.columns
    assert "total_website_visits" in feat_df.columns
    assert feat_df["engagement_score"].isna().all()
