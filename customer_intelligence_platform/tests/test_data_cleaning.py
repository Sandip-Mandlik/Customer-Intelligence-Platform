import sqlite3

from config import get_default_config
from modules.data_cleaning import run_data_cleaning


def test_data_cleaning_removes_defects_without_fabricating_churn_dates() -> None:
    """Verify cleaning removes duplicates, orphans, invalid dates, and logs label flags cleanly."""
    cfg = get_default_config("synthetic")
    result = run_data_cleaning(cfg, save_outputs=True)

    tx = result.transactions_clean
    eng = result.engagement_clean
    ch = result.churn_clean

    assert tx["customer_id"].isna().sum() == 0
    assert tx["transaction_date"].isna().sum() == 0
    assert tx["transaction_id"].duplicated().sum() == 0
    assert set(tx["customer_id"]).issubset(set(ch["customer_id"]))

    assert eng["customer_id"].isna().sum() == 0
    assert eng["engagement_date"].isna().sum() == 0
    assert eng.duplicated(subset=["customer_id", "engagement_date"]).sum() == 0
    assert (eng["last_login_date"] > eng["engagement_date"]).sum() == 0
    assert set(eng["customer_id"]).issubset(set(ch["customer_id"]))

    assert ch["customer_id"].duplicated().sum() == 0
    assert ((ch["churn_status"] == "Active") & ch["churn_date"].notna()).sum() == 0
    assert ch["missing_churn_date_flag"].sum() == 3

    tx_with_churn = tx.merge(ch[["customer_id", "churn_date"]], on="customer_id", how="left")
    post_churn = tx_with_churn[
        tx_with_churn["churn_date"].notna()
        & (tx_with_churn["transaction_date"] > tx_with_churn["churn_date"])
    ]
    assert len(post_churn) == 0

    assert len(result.quarantined_transactions) == 12
    assert result.processed_paths["transactions_parquet"].exists()
    assert result.processed_paths["engagement_parquet"].exists()
    assert result.processed_paths["churn_parquet"].exists()
    assert result.processed_paths["sqlite_db"].exists()

    with sqlite3.connect(result.processed_paths["sqlite_db"]) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {"transactions_clean", "engagement_clean", "churn_clean", "cleaning_audit"}.issubset(tables)
