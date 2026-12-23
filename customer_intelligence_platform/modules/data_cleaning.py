import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import PROCESSED_DATA_DIR, REPORTS_DIR, PlatformConfig, ensure_project_directories
from modules.data_inventory import DataInventoryResult, run_data_inventory


@dataclass
class DataCleaningResult:
    """Container holding cleaned datasets, audit logs, and persisted output paths."""

    data_origin: str
    is_synthetic: bool
    transactions_clean: pd.DataFrame
    engagement_clean: pd.DataFrame
    churn_clean: pd.DataFrame
    quarantined_transactions: pd.DataFrame
    cleaning_audit_df: pd.DataFrame
    processed_paths: Dict[str, Path]


def _clean_churn_table(churn_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    audit: List[Dict[str, object]] = []
    df = churn_df.copy()
    initial_rows = len(df)

    missing_cid = int(df["customer_id"].isna().sum())
    if missing_cid > 0:
        df = df.dropna(subset=["customer_id"]).copy()
    audit.append({"dataset": "churn", "step": "drop_missing_customer_id", "rows_affected": missing_cid, "detail": "Removed rows without customer_id"})

    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["customer_id"], keep="first").copy()
    audit.append({"dataset": "churn", "step": "deduplicate_customer_id", "rows_affected": before_dedup - len(df), "detail": "Kept first record per customer_id"})

    if "churn_status" in df.columns:
        status_norm = df["churn_status"].fillna("Unknown").astype(str).str.strip().str.lower()
        status_map = {
            "active": "Active",
            "0": "Active",
            "false": "Active",
            "no": "Active",
            "churned": "Churned",
            "1": "Churned",
            "true": "Churned",
            "yes": "Churned",
            "cancelled": "Churned",
            "unknown": "Unknown",
        }
        df["churn_status"] = status_norm.map(status_map).fillna("Unknown")

    if "subscription_status" in df.columns:
        df["subscription_status"] = (
            df["subscription_status"].fillna("unknown").astype(str).str.strip().str.lower()
        )

    df["label_inconsistency_flag"] = False
    df["missing_churn_date_flag"] = False

    if {"churn_status", "churn_date"}.issubset(df.columns):
        active_with_date_mask = (df["churn_status"] == "Active") & df["churn_date"].notna()
        active_with_date_count = int(active_with_date_mask.sum())
        if active_with_date_count > 0:
            df.loc[active_with_date_mask, "label_inconsistency_flag"] = True
            df.loc[active_with_date_mask, "churn_date"] = pd.NaT
        audit.append(
            {
                "dataset": "churn",
                "step": "clear_contradictory_churn_date_on_active",
                "rows_affected": active_with_date_count,
                "detail": "Cleared churn_date on rows explicitly marked Active and flagged inconsistency",
            }
        )

        churned_no_date_mask = (df["churn_status"] == "Churned") & df["churn_date"].isna()
        churned_no_date_count = int(churned_no_date_mask.sum())
        if churned_no_date_count > 0:
            df.loc[churned_no_date_mask, "missing_churn_date_flag"] = True
        audit.append(
            {
                "dataset": "churn",
                "step": "flag_churned_missing_churn_date",
                "rows_affected": churned_no_date_count,
                "detail": "Flagged Churned rows lacking churn_date without fabricating dates",
            }
        )

    audit.append({"dataset": "churn", "step": "final_clean_row_count", "rows_affected": len(df), "detail": f"Retained from {initial_rows} raw rows"})
    return df.reset_index(drop=True), audit


def _clean_transactions_table(
    transactions_df: pd.DataFrame,
    valid_customer_ids: set,
    churn_lookup: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, object]]]:
    audit: List[Dict[str, object]] = []
    df = transactions_df.copy()
    initial_rows = len(df)

    missing_cid = int(df["customer_id"].isna().sum())
    df = df.dropna(subset=["customer_id"]).copy()
    audit.append({"dataset": "transactions", "step": "drop_missing_customer_id", "rows_affected": missing_cid, "detail": "Dropped transactions with missing customer_id"})

    df["customer_id"] = df["customer_id"].astype(str).str.strip()

    invalid_dates = int(df["transaction_date"].isna().sum())
    df = df.dropna(subset=["transaction_date"]).copy()
    audit.append({"dataset": "transactions", "step": "drop_invalid_transaction_date", "rows_affected": invalid_dates, "detail": "Dropped transactions with invalid or missing transaction_date"})

    before_exact = len(df)
    df = df.drop_duplicates().copy()
    audit.append({"dataset": "transactions", "step": "drop_exact_duplicates", "rows_affected": before_exact - len(df), "detail": "Removed exact duplicate rows"})

    if "transaction_id" in df.columns:
        before_key = len(df)
        non_null_tid = df["transaction_id"].notna()
        df_with_tid = df[non_null_tid].drop_duplicates(subset=["transaction_id"], keep="first")
        df_without_tid = df[~non_null_tid]
        df = pd.concat([df_with_tid, df_without_tid], ignore_index=True)
        audit.append({"dataset": "transactions", "step": "deduplicate_transaction_id", "rows_affected": before_key - len(df), "detail": "Kept first row per transaction_id"})

    orphan_mask = ~df["customer_id"].isin(valid_customer_ids)
    orphan_rows = df[orphan_mask].copy()
    orphan_rows["quarantine_reason"] = "orphan_customer_id_not_in_churn_master"
    df = df[~orphan_mask].copy()
    audit.append({"dataset": "transactions", "step": "quarantine_orphan_customers", "rows_affected": int(orphan_mask.sum()), "detail": "Quarantined transactions whose customer_id is absent from churn master"})

    if "order_status" in df.columns:
        df["order_status"] = df["order_status"].fillna("unknown").astype(str).str.strip().str.lower()
    if "payment_method" in df.columns:
        df["payment_method"] = df["payment_method"].fillna("Unknown").astype(str).str.strip()
    if "product_category" in df.columns:
        df["product_category"] = df["product_category"].fillna("Unknown").astype(str).str.strip()

    if "quantity" in df.columns:
        non_pos_qty = int((df["quantity"] <= 0).sum())
        if non_pos_qty > 0:
            df = df[df["quantity"] > 0].copy()
        audit.append({"dataset": "transactions", "step": "filter_non_positive_quantity", "rows_affected": non_pos_qty, "detail": "Removed rows with quantity <= 0"})

    if "transaction_amount" in df.columns:
        neg_amt = int((df["transaction_amount"] < 0).sum())
        if neg_amt > 0:
            df = df[df["transaction_amount"] >= 0].copy()
        audit.append({"dataset": "transactions", "step": "filter_negative_transaction_amount", "rows_affected": neg_amt, "detail": "Removed rows with negative transaction_amount"})

    if "discount" in df.columns:
        missing_disc = int(df["discount"].isna().sum())
        df["discount_missing_flag"] = df["discount"].isna()
        df["discount"] = df["discount"].fillna(0.0).clip(lower=0.0)
        audit.append({"dataset": "transactions", "step": "flag_and_zero_missing_discount", "rows_affected": missing_disc, "detail": "Preserved discount_missing_flag and set missing discount to 0.0"})

    post_churn_rows = pd.DataFrame()
    if {"customer_id", "churn_date"}.issubset(churn_lookup.columns):
        merged = df.merge(churn_lookup[["customer_id", "churn_date"]], on="customer_id", how="left")
        post_churn_mask = merged["churn_date"].notna() & (merged["transaction_date"] > merged["churn_date"])
        post_churn_count = int(post_churn_mask.sum())
        if post_churn_count > 0:
            post_churn_rows = df.loc[post_churn_mask.values].copy()
            post_churn_rows["quarantine_reason"] = "transaction_after_verified_churn_date"
            df = df.loc[~post_churn_mask.values].copy()
        audit.append({"dataset": "transactions", "step": "quarantine_post_churn_transactions", "rows_affected": post_churn_count, "detail": "Quarantined transactions dated strictly after verified churn_date"})

    quarantined = pd.concat([orphan_rows, post_churn_rows], ignore_index=True)
    df = df.sort_values(["customer_id", "transaction_date"]).reset_index(drop=True)
    audit.append({"dataset": "transactions", "step": "final_clean_row_count", "rows_affected": len(df), "detail": f"Retained from {initial_rows} raw rows"})
    return df, quarantined, audit


def _clean_engagement_table(
    engagement_df: pd.DataFrame,
    valid_customer_ids: set,
    churn_lookup: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    audit: List[Dict[str, object]] = []
    df = engagement_df.copy()
    initial_rows = len(df)

    missing_cid = int(df["customer_id"].isna().sum())
    df = df.dropna(subset=["customer_id"]).copy()
    audit.append({"dataset": "engagement", "step": "drop_missing_customer_id", "rows_affected": missing_cid, "detail": "Dropped engagement rows missing customer_id"})

    df["customer_id"] = df["customer_id"].astype(str).str.strip()

    invalid_dates = int(df["engagement_date"].isna().sum())
    df = df.dropna(subset=["engagement_date"]).copy()
    audit.append({"dataset": "engagement", "step": "drop_invalid_engagement_date", "rows_affected": invalid_dates, "detail": "Dropped engagement rows with invalid or missing engagement_date"})

    before_exact = len(df)
    df = df.drop_duplicates().copy()
    audit.append({"dataset": "engagement", "step": "drop_exact_duplicates", "rows_affected": before_exact - len(df), "detail": "Removed exact duplicate engagement rows"})

    before_key = len(df)
    df = df.drop_duplicates(subset=["customer_id", "engagement_date"], keep="first").copy()
    audit.append({"dataset": "engagement", "step": "deduplicate_customer_engagement_date", "rows_affected": before_key - len(df), "detail": "Kept first row per (customer_id, engagement_date)"})

    orphan_mask = ~df["customer_id"].isin(valid_customer_ids)
    orphan_count = int(orphan_mask.sum())
    if orphan_count > 0:
        df = df[~orphan_mask].copy()
    audit.append({"dataset": "engagement", "step": "exclude_orphan_customers", "rows_affected": orphan_count, "detail": "Excluded engagement rows whose customer_id is absent from churn master"})

    if "last_login_date" in df.columns:
        future_login_mask = df["last_login_date"].notna() & (df["last_login_date"] > df["engagement_date"])
        future_count = int(future_login_mask.sum())
        if future_count > 0:
            df.loc[future_login_mask, "last_login_date"] = df.loc[future_login_mask, "engagement_date"]
        audit.append({"dataset": "engagement", "step": "clamp_future_last_login_date", "rows_affected": future_count, "detail": "Clamped last_login_date exceeding engagement_date"})

    for count_col in (
        "website_visits",
        "app_sessions",
        "email_interactions",
        "support_tickets",
        "support_interactions",
        "marketing_responses",
    ):
        if count_col in df.columns:
            neg_vals = int((df[count_col] < 0).sum())
            if neg_vals > 0:
                df[count_col] = df[count_col].clip(lower=0)

    if {"customer_id", "churn_date"}.issubset(churn_lookup.columns):
        merged = df.merge(churn_lookup[["customer_id", "churn_date"]], on="customer_id", how="left")
        post_churn_mask = merged["churn_date"].notna() & (merged["engagement_date"] > merged["churn_date"])
        post_churn_count = int(post_churn_mask.sum())
        if post_churn_count > 0:
            df = df.loc[~post_churn_mask.values].copy()
        audit.append({"dataset": "engagement", "step": "exclude_post_churn_engagement", "rows_affected": post_churn_count, "detail": "Removed engagement logs dated strictly after verified churn_date"})

    df = df.sort_values(["customer_id", "engagement_date"]).reset_index(drop=True)
    audit.append({"dataset": "engagement", "step": "final_clean_row_count", "rows_affected": len(df), "detail": f"Retained from {initial_rows} raw rows"})
    return df, audit


def _persist_cleaned_outputs(
    transactions_clean: pd.DataFrame,
    engagement_clean: pd.DataFrame,
    churn_clean: pd.DataFrame,
    quarantined_transactions: pd.DataFrame,
    cleaning_audit_df: pd.DataFrame,
    sqlite_db_path: Path,
) -> Dict[str, Path]:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {
        "transactions_parquet": PROCESSED_DATA_DIR / "transactions_clean.parquet",
        "engagement_parquet": PROCESSED_DATA_DIR / "engagement_clean.parquet",
        "churn_parquet": PROCESSED_DATA_DIR / "churn_clean.parquet",
        "quarantined_transactions_csv": PROCESSED_DATA_DIR / "quarantined_transactions.csv",
        "cleaning_audit_csv": REPORTS_DIR / "data_cleaning_audit.csv",
        "sqlite_db": sqlite_db_path,
    }

    transactions_clean.to_parquet(paths["transactions_parquet"], index=False)
    engagement_clean.to_parquet(paths["engagement_parquet"], index=False)
    churn_clean.to_parquet(paths["churn_parquet"], index=False)
    quarantined_transactions.to_csv(paths["quarantined_transactions_csv"], index=False)
    cleaning_audit_df.to_csv(paths["cleaning_audit_csv"], index=False)

    with sqlite3.connect(sqlite_db_path) as conn:
        transactions_clean.to_sql("transactions_clean", conn, if_exists="replace", index=False)
        engagement_clean.to_sql("engagement_clean", conn, if_exists="replace", index=False)
        churn_clean.to_sql("churn_clean", conn, if_exists="replace", index=False)
        cleaning_audit_df.to_sql("cleaning_audit", conn, if_exists="replace", index=False)

    return paths


def run_data_cleaning(
    config: PlatformConfig,
    inventory_result: DataInventoryResult = None,
    save_outputs: bool = True,
) -> DataCleaningResult:
    """Clean mapped datasets transparently without fabricating missing values and persist processed tables."""
    ensure_project_directories()
    if inventory_result is None:
        inventory_result = run_data_inventory(config, save_outputs=False)

    churn_clean, churn_audit = _clean_churn_table(inventory_result.churn_df)
    valid_customer_ids = set(churn_clean["customer_id"].astype(str))

    transactions_clean, quarantined_transactions, tx_audit = _clean_transactions_table(
        inventory_result.transactions_df,
        valid_customer_ids,
        churn_clean,
    )
    engagement_clean, eng_audit = _clean_engagement_table(
        inventory_result.engagement_df,
        valid_customer_ids,
        churn_clean,
    )

    cleaning_audit_df = pd.DataFrame(churn_audit + tx_audit + eng_audit)
    cleaning_audit_df["data_origin"] = inventory_result.data_origin

    processed_paths: Dict[str, Path] = {}
    if save_outputs:
        processed_paths = _persist_cleaned_outputs(
            transactions_clean,
            engagement_clean,
            churn_clean,
            quarantined_transactions,
            cleaning_audit_df,
            config.sqlite_db_path,
        )

    return DataCleaningResult(
        data_origin=inventory_result.data_origin,
        is_synthetic=inventory_result.is_synthetic,
        transactions_clean=transactions_clean,
        engagement_clean=engagement_clean,
        churn_clean=churn_clean,
        quarantined_transactions=quarantined_transactions,
        cleaning_audit_df=cleaning_audit_df,
        processed_paths=processed_paths,
    )


if __name__ == "__main__":
    from config import get_default_config

    cleaning_res = run_data_cleaning(get_default_config("synthetic"), save_outputs=True)
    print(f"Data Origin: {cleaning_res.data_origin}")
    print("\n--- CLEANING AUDIT ---")
    print(cleaning_res.cleaning_audit_df.to_string(index=False))
    print(f"\nQuarantined transactions: {len(cleaning_res.quarantined_transactions)}")
