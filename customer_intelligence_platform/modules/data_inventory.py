import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import (
    REPORTS_DIR,
    VISUALIZATIONS_DIR,
    PlatformConfig,
    SchemaMappingConfig,
    ensure_project_directories,
)


DATE_COLUMNS_BY_DATASET: Dict[str, Tuple[str, ...]] = {
    "transactions": ("transaction_date",),
    "engagement": ("engagement_date", "last_login_date"),
    "churn": ("churn_date", "last_active_date", "customer_start_date"),
}

IDENTIFIER_COLUMNS = {"customer_id", "transaction_id", "product_id"}


@dataclass
class DataInventoryResult:
    """Container holding mapped datasets, inventory tables, quality reports, and artifact paths."""

    data_origin: str
    is_synthetic: bool
    transactions_df: pd.DataFrame
    engagement_df: pd.DataFrame
    churn_df: pd.DataFrame
    inventory_summary_df: pd.DataFrame
    column_profile_df: pd.DataFrame
    schema_mapping_df: pd.DataFrame
    referential_integrity_df: pd.DataFrame
    data_quality_issues_df: pd.DataFrame
    customer_inventory_df: pd.DataFrame
    visualization_paths: Dict[str, Path]
    report_paths: Dict[str, Path]


def load_tabular_file(file_path: Path) -> pd.DataFrame:
    """Load a CSV or Parquet file into a DataFrame without fabricating missing files."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}. Upload the required CSV/Parquet file or enable synthetic-data mode."
        )
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(file_path)
    raise ValueError(f"Unsupported file format '{suffix}' for {file_path}. Expected CSV or Parquet.")


def detect_data_origin(config: PlatformConfig) -> Tuple[str, bool]:
    """Identify clearly whether the loaded datasets come from synthetic testing data or real files."""
    manifest_path = config.transactions_path.parent / "dataset_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if bool(manifest.get("is_synthetic", False)):
                return str(manifest.get("data_origin", "SYNTHETIC_SAMPLE")), True
        except json.JSONDecodeError:
            pass
    if config.data_mode == "synthetic":
        return "SYNTHETIC_SAMPLE", True
    return "REAL_UPLOADED", False


def _normalize_column_name(column_name: str) -> str:
    return str(column_name).strip().lower().replace(" ", "_").replace("-", "_")


def map_dataset_schema(
    raw_df: pd.DataFrame,
    dataset_name: str,
    expected_fields: Tuple[str, ...],
    schema_config: SchemaMappingConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Map source dataset columns onto the canonical logical schema without inventing missing fields."""
    source_columns = list(raw_df.columns)
    normalized_lookup = {_normalize_column_name(col): col for col in source_columns}
    overrides = schema_config.custom_overrides.get(dataset_name, {})

    rename_map: Dict[str, str] = {}
    used_source_columns = set()
    mapping_rows: List[Dict[str, object]] = []

    for logical_field in expected_fields:
        matched_source: Optional[str] = None
        match_rule = "MISSING_FROM_SOURCE"

        if logical_field in overrides and overrides[logical_field] in source_columns:
            matched_source = overrides[logical_field]
            match_rule = "CUSTOM_OVERRIDE"
        elif logical_field in source_columns and logical_field not in used_source_columns:
            matched_source = logical_field
            match_rule = "EXACT_MATCH"
        else:
            candidates = schema_config.column_aliases.get(logical_field, [logical_field])
            for candidate in candidates:
                norm_candidate = _normalize_column_name(candidate)
                if norm_candidate in normalized_lookup:
                    candidate_col = normalized_lookup[norm_candidate]
                    if candidate_col not in used_source_columns:
                        matched_source = candidate_col
                        match_rule = "ALIAS_MATCH"
                        break

        if matched_source is not None:
            rename_map[matched_source] = logical_field
            used_source_columns.add(matched_source)
            status = "MAPPED"
        else:
            status = "MISSING_FROM_SOURCE"

        mapping_rows.append(
            {
                "dataset": dataset_name,
                "logical_field": logical_field,
                "mapped_source_column": matched_source,
                "mapping_status": status,
                "match_rule": match_rule,
                "is_required_key": logical_field in schema_config.required_keys.get(dataset_name, ()),
            }
        )

    for extra_col in source_columns:
        if extra_col not in used_source_columns:
            mapping_rows.append(
                {
                    "dataset": dataset_name,
                    "logical_field": extra_col,
                    "mapped_source_column": extra_col,
                    "mapping_status": "UNMAPPED_EXTRA_COLUMN",
                    "match_rule": "PRESERVED_SOURCE",
                    "is_required_key": False,
                }
            )

    mapped_df = raw_df.rename(columns=rename_map).copy()
    return mapped_df, pd.DataFrame(mapping_rows)


def _parse_dates_with_audit(df: pd.DataFrame, date_columns: Tuple[str, ...]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    parsed_df = df.copy()
    invalid_counts: Dict[str, int] = {}
    for col in date_columns:
        if col not in parsed_df.columns:
            continue
        raw_series = parsed_df[col]
        non_empty_mask = raw_series.notna() & (raw_series.astype(str).str.strip() != "")
        parsed_series = pd.to_datetime(raw_series, errors="coerce", format="mixed")
        invalid_mask = non_empty_mask & parsed_series.isna()
        invalid_counts[col] = int(invalid_mask.sum())
        parsed_df[col] = parsed_series
    return parsed_df, invalid_counts


def _classify_column_kind(series: pd.Series, column_name: str, date_columns: Tuple[str, ...]) -> str:
    if column_name in IDENTIFIER_COLUMNS:
        return "identifier"
    if column_name in date_columns or pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numerical"
    return "categorical"


def profile_dataset_columns(
    df: pd.DataFrame,
    dataset_name: str,
    date_columns: Tuple[str, ...],
) -> pd.DataFrame:
    """Compute column-level missing counts, types, unique counts, and numerical/categorical classification."""
    total_rows = len(df)
    rows: List[Dict[str, object]] = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        non_null_count = int(total_rows - missing_count)
        missing_pct = round(100.0 * missing_count / total_rows, 2) if total_rows > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))
        column_kind = _classify_column_kind(series, str(col), date_columns)
        rows.append(
            {
                "dataset": dataset_name,
                "column_name": str(col),
                "data_type": str(series.dtype),
                "column_kind": column_kind,
                "total_rows": int(total_rows),
                "non_null_count": non_null_count,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "unique_count": unique_count,
            }
        )
    return pd.DataFrame(rows)


def _compute_dataset_summary_row(
    df: pd.DataFrame,
    dataset_name: str,
    primary_date_col: str,
    invalid_date_counts: Dict[str, int],
    key_columns: Tuple[str, ...],
) -> Dict[str, object]:
    total_records = int(len(df))
    unique_customers = int(df["customer_id"].dropna().astype(str).nunique()) if "customer_id" in df.columns else 0
    missing_customer_id = int(df["customer_id"].isna().sum()) if "customer_id" in df.columns else total_records
    unique_transactions = (
        int(df["transaction_id"].dropna().astype(str).nunique()) if "transaction_id" in df.columns else np.nan
    )

    min_date_str = None
    max_date_str = None
    if primary_date_col in df.columns:
        valid_dates = df[primary_date_col].dropna()
        if not valid_dates.empty:
            min_date_str = valid_dates.min().strftime("%Y-%m-%d")
            max_date_str = valid_dates.max().strftime("%Y-%m-%d")

    exact_duplicates = int(df.duplicated().sum())
    available_keys = [col for col in key_columns if col in df.columns]
    key_duplicates = (
        int(df.dropna(subset=available_keys).duplicated(subset=available_keys).sum())
        if available_keys
        else 0
    )
    total_invalid_dates = int(sum(invalid_date_counts.values()))
    total_missing_cells = int(df.isna().sum().sum())

    num_cols = [
        col
        for col in df.columns
        if _classify_column_kind(df[col], str(col), DATE_COLUMNS_BY_DATASET[dataset_name]) == "numerical"
    ]
    cat_cols = [
        col
        for col in df.columns
        if _classify_column_kind(df[col], str(col), DATE_COLUMNS_BY_DATASET[dataset_name]) == "categorical"
    ]

    return {
        "dataset": dataset_name,
        "total_records": total_records,
        "unique_customers": unique_customers,
        "unique_transactions": unique_transactions,
        "primary_date_column": primary_date_col,
        "min_date": min_date_str,
        "max_date": max_date_str,
        "missing_customer_ids": missing_customer_id,
        "total_missing_cells": total_missing_cells,
        "exact_duplicate_rows": exact_duplicates,
        "key_duplicate_rows": key_duplicates,
        "invalid_dates_count": total_invalid_dates,
        "numerical_columns_count": len(num_cols),
        "categorical_columns_count": len(cat_cols),
        "numerical_columns": ", ".join(num_cols),
        "categorical_columns": ", ".join(cat_cols),
    }


def _evaluate_referential_integrity(
    transactions_df: pd.DataFrame,
    engagement_df: pd.DataFrame,
    churn_df: pd.DataFrame,
) -> pd.DataFrame:
    tx_cids = set(transactions_df["customer_id"].dropna().astype(str)) if "customer_id" in transactions_df.columns else set()
    eng_cids = set(engagement_df["customer_id"].dropna().astype(str)) if "customer_id" in engagement_df.columns else set()
    churn_cids = set(churn_df["customer_id"].dropna().astype(str)) if "customer_id" in churn_df.columns else set()

    union_cids = tx_cids | eng_cids | churn_cids
    tx_not_in_churn = tx_cids - churn_cids
    eng_not_in_churn = eng_cids - churn_cids
    churn_without_tx = churn_cids - tx_cids
    churn_without_eng = churn_cids - eng_cids
    tx_not_in_eng = tx_cids - eng_cids
    eng_not_in_tx = eng_cids - tx_cids

    tx_orphan_rows = (
        int(transactions_df["customer_id"].dropna().astype(str).isin(tx_not_in_churn).sum())
        if "customer_id" in transactions_df.columns
        else 0
    )
    eng_orphan_rows = (
        int(engagement_df["customer_id"].dropna().astype(str).isin(eng_not_in_churn).sum())
        if "customer_id" in engagement_df.columns
        else 0
    )

    records = [
        {"check_name": "Union of unique customers across all datasets", "unique_customer_count": len(union_cids), "affected_record_count": np.nan},
        {"check_name": "Customers present in all three datasets", "unique_customer_count": len(tx_cids & eng_cids & churn_cids), "affected_record_count": np.nan},
        {"check_name": "Transaction customer_ids missing from churn dataset", "unique_customer_count": len(tx_not_in_churn), "affected_record_count": tx_orphan_rows},
        {"check_name": "Engagement customer_ids missing from churn dataset", "unique_customer_count": len(eng_not_in_churn), "affected_record_count": eng_orphan_rows},
        {"check_name": "Churn customers with zero transaction records", "unique_customer_count": len(churn_without_tx), "affected_record_count": len(churn_without_tx)},
        {"check_name": "Churn customers with zero engagement records", "unique_customer_count": len(churn_without_eng), "affected_record_count": len(churn_without_eng)},
        {"check_name": "Transaction customers missing from engagement dataset", "unique_customer_count": len(tx_not_in_eng), "affected_record_count": np.nan},
        {"check_name": "Engagement customers missing from transaction dataset", "unique_customer_count": len(eng_not_in_tx), "affected_record_count": np.nan},
    ]
    return pd.DataFrame(records)


def _audit_data_quality_issues(
    transactions_df: pd.DataFrame,
    engagement_df: pd.DataFrame,
    churn_df: pd.DataFrame,
    tx_invalid_dates: Dict[str, int],
    eng_invalid_dates: Dict[str, int],
    churn_invalid_dates: Dict[str, int],
    schema_mapping_df: pd.DataFrame,
) -> pd.DataFrame:
    issues: List[Dict[str, object]] = []

    missing_required = schema_mapping_df[
        (schema_mapping_df["mapping_status"] == "MISSING_FROM_SOURCE") & (schema_mapping_df["is_required_key"])
    ]
    for _, row in missing_required.iterrows():
        issues.append(
            {
                "dataset": row["dataset"],
                "issue_category": "Missing Required Key Column",
                "severity": "HIGH",
                "affected_count": 1,
                "description": f"Required logical key '{row['logical_field']}' was not found in source schema.",
            }
        )

    for dataset_name, df, invalid_dict, key_cols in (
        ("transactions", transactions_df, tx_invalid_dates, ("transaction_id",)),
        ("engagement", engagement_df, eng_invalid_dates, ("customer_id", "engagement_date")),
        ("churn", churn_df, churn_invalid_dates, ("customer_id",)),
    ):
        if "customer_id" in df.columns:
            missing_cid = int(df["customer_id"].isna().sum())
            issues.append(
                {
                    "dataset": dataset_name,
                    "issue_category": "Missing customer_id",
                    "severity": "HIGH" if missing_cid > 0 else "INFO",
                    "affected_count": missing_cid,
                    "description": "Records lacking customer_id cannot be joined to customer profiles.",
                }
            )
        exact_dups = int(df.duplicated().sum())
        issues.append(
            {
                "dataset": dataset_name,
                "issue_category": "Exact Duplicate Rows",
                "severity": "MEDIUM" if exact_dups > 0 else "INFO",
                "affected_count": exact_dups,
                "description": "Fully duplicated records across all columns.",
            }
        )
        valid_keys = [col for col in key_cols if col in df.columns]
        if valid_keys:
            key_dups = int(df.dropna(subset=valid_keys).duplicated(subset=valid_keys).sum())
            issues.append(
                {
                    "dataset": dataset_name,
                    "issue_category": f"Duplicate Key ({', '.join(valid_keys)})",
                    "severity": "HIGH" if key_dups > 0 else "INFO",
                    "affected_count": key_dups,
                    "description": "Duplicate primary/natural keys detected.",
                }
            )
        for date_col, invalid_count in invalid_dict.items():
            issues.append(
                {
                    "dataset": dataset_name,
                    "issue_category": f"Invalid Date ({date_col})",
                    "severity": "HIGH" if invalid_count > 0 else "INFO",
                    "affected_count": int(invalid_count),
                    "description": f"Non-empty values in '{date_col}' that failed timestamp parsing.",
                }
            )

    if {"transaction_amount", "quantity", "unit_price"}.issubset(transactions_df.columns):
        neg_amount = int((transactions_df["transaction_amount"] < 0).sum())
        neg_qty = int((transactions_df["quantity"] <= 0).sum())
        issues.append(
            {
                "dataset": "transactions",
                "issue_category": "Negative Transaction Amount",
                "severity": "MEDIUM" if neg_amount > 0 else "INFO",
                "affected_count": neg_amount,
                "description": "Transactions with negative net amount.",
            }
        )
        issues.append(
            {
                "dataset": "transactions",
                "issue_category": "Non-Positive Quantity",
                "severity": "MEDIUM" if neg_qty > 0 else "INFO",
                "affected_count": neg_qty,
                "description": "Transactions with quantity <= 0.",
            }
        )

    if {"engagement_date", "last_login_date"}.issubset(engagement_df.columns):
        future_login = int(
            (
                engagement_df["last_login_date"].notna()
                & engagement_df["engagement_date"].notna()
                & (engagement_df["last_login_date"] > engagement_df["engagement_date"])
            ).sum()
        )
        issues.append(
            {
                "dataset": "engagement",
                "issue_category": "last_login_date After engagement_date",
                "severity": "HIGH" if future_login > 0 else "INFO",
                "affected_count": future_login,
                "description": "Potential lookahead anomaly where last_login_date exceeds engagement_date.",
            }
        )

    if {"churn_status", "churn_date"}.issubset(churn_df.columns):
        status_norm = churn_df["churn_status"].astype(str).str.strip().str.lower()
        active_with_churn_date = int(((status_norm == "active") & churn_df["churn_date"].notna()).sum())
        churned_tokens = {"churned", "1", "true", "yes", "cancelled"}
        churned_without_date = int((status_norm.isin(churned_tokens) & churn_df["churn_date"].isna()).sum())
        issues.append(
            {
                "dataset": "churn",
                "issue_category": "Active Label With Populated churn_date",
                "severity": "HIGH" if active_with_churn_date > 0 else "INFO",
                "affected_count": active_with_churn_date,
                "description": "Customers marked Active while also having a churn_date.",
            }
        )
        issues.append(
            {
                "dataset": "churn",
                "issue_category": "Churned Label Missing churn_date",
                "severity": "MEDIUM" if churned_without_date > 0 else "INFO",
                "affected_count": churned_without_date,
                "description": "Customers labeled Churned with missing churn_date.",
            }
        )

    if {"customer_id", "churn_date"}.issubset(churn_df.columns) and {"customer_id", "transaction_date"}.issubset(
        transactions_df.columns
    ):
        merged_tx = transactions_df[["customer_id", "transaction_date"]].merge(
            churn_df[["customer_id", "churn_date", "customer_start_date"]]
            if "customer_start_date" in churn_df.columns
            else churn_df[["customer_id", "churn_date"]],
            on="customer_id",
            how="inner",
        )
        post_churn_tx = int(
            (
                merged_tx["churn_date"].notna()
                & merged_tx["transaction_date"].notna()
                & (merged_tx["transaction_date"] > merged_tx["churn_date"])
            ).sum()
        )
        issues.append(
            {
                "dataset": "cross_dataset",
                "issue_category": "Transactions Dated After churn_date",
                "severity": "HIGH" if post_churn_tx > 0 else "INFO",
                "affected_count": post_churn_tx,
                "description": "Transactions recorded strictly after the customer's churn_date.",
            }
        )
        if "customer_start_date" in merged_tx.columns:
            pre_start_tx = int(
                (
                    merged_tx["customer_start_date"].notna()
                    & merged_tx["transaction_date"].notna()
                    & (merged_tx["transaction_date"] < merged_tx["customer_start_date"])
                ).sum()
            )
            issues.append(
                {
                    "dataset": "cross_dataset",
                    "issue_category": "Transactions Dated Before customer_start_date",
                    "severity": "MEDIUM" if pre_start_tx > 0 else "INFO",
                    "affected_count": pre_start_tx,
                    "description": "Transactions occurring prior to recorded customer_start_date.",
                }
            )

    tx_cids = set(transactions_df["customer_id"].dropna().astype(str)) if "customer_id" in transactions_df.columns else set()
    eng_cids = set(engagement_df["customer_id"].dropna().astype(str)) if "customer_id" in engagement_df.columns else set()
    churn_cids = set(churn_df["customer_id"].dropna().astype(str)) if "customer_id" in churn_df.columns else set()

    issues.append(
        {
            "dataset": "cross_dataset",
            "issue_category": "Orphan Customer IDs (Transactions Not in Churn Table)",
            "severity": "HIGH" if len(tx_cids - churn_cids) > 0 else "INFO",
            "affected_count": len(tx_cids - churn_cids),
            "description": "Distinct customer_id values in transactions absent from churn/customer table.",
        }
    )
    issues.append(
        {
            "dataset": "cross_dataset",
            "issue_category": "Orphan Customer IDs (Engagement Not in Churn Table)",
            "severity": "HIGH" if len(eng_cids - churn_cids) > 0 else "INFO",
            "affected_count": len(eng_cids - churn_cids),
            "description": "Distinct customer_id values in engagement absent from churn/customer table.",
        }
    )
    return pd.DataFrame(issues)


def _build_customer_inventory_table(
    transactions_df: pd.DataFrame,
    engagement_df: pd.DataFrame,
    churn_df: pd.DataFrame,
    data_origin: str,
) -> pd.DataFrame:
    base_customers = churn_df.dropna(subset=["customer_id"]).drop_duplicates(subset=["customer_id"]).copy()
    tx_valid = transactions_df.dropna(subset=["customer_id"]).copy()
    eng_valid = engagement_df.dropna(subset=["customer_id"]).copy()

    tx_agg = (
        tx_valid.groupby("customer_id", as_index=False)
        .agg(
            transaction_count=("transaction_id", "count") if "transaction_id" in tx_valid.columns else ("customer_id", "count"),
            total_transaction_amount=("transaction_amount", "sum") if "transaction_amount" in tx_valid.columns else ("customer_id", "count"),
            first_transaction_date=("transaction_date", "min") if "transaction_date" in tx_valid.columns else ("customer_id", "count"),
            last_transaction_date=("transaction_date", "max") if "transaction_date" in tx_valid.columns else ("customer_id", "count"),
        )
    )
    eng_agg = (
        eng_valid.groupby("customer_id", as_index=False)
        .agg(
            engagement_records=("engagement_date", "count") if "engagement_date" in eng_valid.columns else ("customer_id", "count"),
            total_website_visits=("website_visits", "sum") if "website_visits" in eng_valid.columns else ("customer_id", "count"),
            total_app_sessions=("app_sessions", "sum") if "app_sessions" in eng_valid.columns else ("customer_id", "count"),
            avg_engagement_score=("engagement_score", "mean") if "engagement_score" in eng_valid.columns else ("customer_id", "count"),
        )
    )

    merged = base_customers.merge(tx_agg, on="customer_id", how="left").merge(eng_agg, on="customer_id", how="left")
    for count_col in ("transaction_count", "engagement_records", "total_website_visits", "total_app_sessions"):
        if count_col in merged.columns:
            merged[count_col] = merged[count_col].fillna(0).astype(int)
    if "total_transaction_amount" in merged.columns:
        merged["total_transaction_amount"] = merged["total_transaction_amount"].fillna(0.0).round(2)
    if "avg_engagement_score" in merged.columns:
        merged["avg_engagement_score"] = merged["avg_engagement_score"].round(2)
    merged["data_origin"] = data_origin
    return merged


def generate_inventory_visualizations(
    transactions_df: pd.DataFrame,
    engagement_df: pd.DataFrame,
    churn_df: pd.DataFrame,
    column_profile_df: pd.DataFrame,
    data_quality_issues_df: pd.DataFrame,
    output_dir: Path = VISUALIZATIONS_DIR,
) -> Dict[str, Path]:
    """Create and save the six required data inventory and quality visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved_paths: Dict[str, Path] = {}

    missing_df = column_profile_df[column_profile_df["missing_count"] > 0].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    if not missing_df.empty:
        missing_df["label"] = missing_df["dataset"] + "." + missing_df["column_name"]
        missing_df = missing_df.sort_values("missing_pct", ascending=True)
        sns.barplot(data=missing_df, x="missing_pct", y="label", hue="dataset", dodge=False, ax=ax)
        ax.set_xlabel("Missing Values (%)")
        ax.set_ylabel("Dataset Column")
        ax.set_title("Missing Value Distribution Across Datasets")
    else:
        ax.text(0.5, 0.5, "No missing values detected across mapped columns", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    missing_path = output_dir / "missing_value_distribution.png"
    fig.savefig(missing_path, dpi=150)
    plt.close(fig)
    saved_paths["missing_value_distribution"] = missing_path

    fig, ax1 = plt.subplots(figsize=(11, 5))
    if "transaction_date" in transactions_df.columns and transactions_df["transaction_date"].notna().any():
        tx_time = transactions_df.dropna(subset=["transaction_date"]).copy()
        tx_time["month"] = tx_time["transaction_date"].dt.to_period("M").dt.to_timestamp()
        agg_dict: Dict[str, Tuple[str, str]] = {"txn_count": ("transaction_date", "count")}
        if "transaction_amount" in tx_time.columns:
            agg_dict["total_revenue"] = ("transaction_amount", "sum")
        monthly_tx = tx_time.groupby("month", as_index=False).agg(**agg_dict).sort_values("month")
        ax1.plot(monthly_tx["month"], monthly_tx["txn_count"], marker="o", color="#1f77b4", label="Transaction Count")
        ax1.set_xlabel("Month")
        ax1.set_ylabel("Transaction Count", color="#1f77b4")
        if "total_revenue" in monthly_tx.columns:
            ax2 = ax1.twinx()
            ax2.bar(monthly_tx["month"], monthly_tx["total_revenue"], width=18, alpha=0.25, color="#2ca02c", label="Revenue")
            ax2.set_ylabel("Total Transaction Amount", color="#2ca02c")
        ax1.set_title("Transaction Volume and Value Over Time")
        fig.autofmt_xdate()
    else:
        ax1.text(0.5, 0.5, "No valid transaction_date values available", ha="center", va="center")
        ax1.set_axis_off()
    fig.tight_layout()
    tx_vol_path = output_dir / "transaction_volume_over_time.png"
    fig.savefig(tx_vol_path, dpi=150)
    plt.close(fig)
    saved_paths["transaction_volume_over_time"] = tx_vol_path

    fig, ax = plt.subplots(figsize=(11, 5))
    acq_series = None
    if "customer_start_date" in churn_df.columns and churn_df["customer_start_date"].notna().any():
        acq_series = churn_df.dropna(subset=["customer_start_date"])["customer_start_date"]
    elif {"customer_id", "transaction_date"}.issubset(transactions_df.columns):
        acq_series = transactions_df.dropna(subset=["customer_id", "transaction_date"]).groupby("customer_id")["transaction_date"].min()

    if acq_series is not None and not acq_series.empty:
        monthly_acq = (
            acq_series.dt.to_period("M")
            .value_counts()
            .sort_index()
            .rename_axis("month")
            .reset_index(name="new_customers")
        )
        monthly_acq["month"] = monthly_acq["month"].dt.to_timestamp()
        ax.bar(monthly_acq["month"], monthly_acq["new_customers"], width=20, color="#4c72b0", edgecolor="white")
        ax.set_xlabel("Acquisition Month")
        ax.set_ylabel("New Customers Acquired")
        ax.set_title("Customer Acquisition Over Time")
        fig.autofmt_xdate()
    else:
        ax.text(0.5, 0.5, "No acquisition date data available", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    acq_path = output_dir / "customer_acquisition_over_time.png"
    fig.savefig(acq_path, dpi=150)
    plt.close(fig)
    saved_paths["customer_acquisition_over_time"] = acq_path

    fig, ax = plt.subplots(figsize=(11, 5))
    if "engagement_date" in engagement_df.columns and engagement_df["engagement_date"].notna().any():
        eng_time = engagement_df.dropna(subset=["engagement_date"]).copy()
        eng_time["month"] = eng_time["engagement_date"].dt.to_period("M").dt.to_timestamp()
        metric_cols = [
            col
            for col in ("website_visits", "app_sessions", "email_interactions", "support_tickets")
            if col in eng_time.columns
        ]
        if metric_cols:
            monthly_eng = eng_time.groupby("month", as_index=False)[metric_cols].sum().sort_values("month")
            for metric_col in metric_cols:
                ax.plot(monthly_eng["month"], monthly_eng[metric_col], marker="o", linewidth=1.8, label=metric_col)
            ax.legend()
            ax.set_xlabel("Month")
            ax.set_ylabel("Monthly Activity Count")
            ax.set_title("Customer Engagement Activity Over Time")
            fig.autofmt_xdate()
        else:
            monthly_cnt = eng_time.groupby("month").size().reset_index(name="records")
            ax.plot(monthly_cnt["month"], monthly_cnt["records"], marker="o")
            ax.set_title("Engagement Records Over Time")
    else:
        ax.text(0.5, 0.5, "No valid engagement_date values available", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    eng_path = output_dir / "engagement_activity_over_time.png"
    fig.savefig(eng_path, dpi=150)
    plt.close(fig)
    saved_paths["engagement_activity_over_time"] = eng_path

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if "churn_status" in churn_df.columns:
        status_counts = churn_df["churn_status"].fillna("Missing").astype(str).value_counts()
        sns.barplot(x=status_counts.index, y=status_counts.values, ax=axes[0], palette="Set2", hue=status_counts.index, legend=False)
        axes[0].set_title("Raw Churn Status Distribution")
        axes[0].set_xlabel("Churn Status")
        axes[0].set_ylabel("Customers")
    else:
        axes[0].text(0.5, 0.5, "churn_status unavailable", ha="center", va="center")
        axes[0].set_axis_off()

    if "subscription_status" in churn_df.columns:
        sub_counts = churn_df["subscription_status"].fillna("Missing").astype(str).value_counts()
        sns.barplot(x=sub_counts.index, y=sub_counts.values, ax=axes[1], palette="pastel", hue=sub_counts.index, legend=False)
        axes[1].set_title("Subscription Status Distribution")
        axes[1].set_xlabel("Subscription Status")
        axes[1].set_ylabel("Customers")
    else:
        axes[1].text(0.5, 0.5, "subscription_status unavailable", ha="center", va="center")
        axes[1].set_axis_off()
    fig.tight_layout()
    churn_dist_path = output_dir / "churn_label_distribution.png"
    fig.savefig(churn_dist_path, dpi=150)
    plt.close(fig)
    saved_paths["churn_label_distribution"] = churn_dist_path

    fig, ax = plt.subplots(figsize=(11, 5.5))
    non_zero_issues = data_quality_issues_df[data_quality_issues_df["affected_count"] > 0].copy()
    if not non_zero_issues.empty:
        non_zero_issues["issue_label"] = non_zero_issues["dataset"] + ": " + non_zero_issues["issue_category"]
        non_zero_issues = non_zero_issues.sort_values("affected_count", ascending=True)
        sns.barplot(
            data=non_zero_issues,
            x="affected_count",
            y="issue_label",
            hue="severity",
            dodge=False,
            ax=ax,
            palette={"HIGH": "#d62728", "MEDIUM": "#ff7f0e", "INFO": "#1f77b4"},
        )
        ax.set_xlabel("Affected Records / Entities")
        ax.set_ylabel("Quality Issue")
        ax.set_title("Data Quality Audit Summary")
    else:
        ax.text(0.5, 0.5, "Zero structural or temporal data quality anomalies detected", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    dq_summary_path = output_dir / "data_quality_summary.png"
    fig.savefig(dq_summary_path, dpi=150)
    plt.close(fig)
    saved_paths["data_quality_summary"] = dq_summary_path

    return saved_paths


def export_inventory_reports(
    inventory_summary_df: pd.DataFrame,
    column_profile_df: pd.DataFrame,
    schema_mapping_df: pd.DataFrame,
    referential_integrity_df: pd.DataFrame,
    data_quality_issues_df: pd.DataFrame,
    customer_inventory_df: pd.DataFrame,
    output_dir: Path = REPORTS_DIR,
) -> Dict[str, Path]:
    """Export data inventory and data quality reports in CSV and Excel formats."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_paths: Dict[str, Path] = {}

    csv_tables = {
        "inventory_summary_csv": ("inventory_summary.csv", inventory_summary_df),
        "column_profile_csv": ("column_profile.csv", column_profile_df),
        "schema_mapping_csv": ("schema_mapping.csv", schema_mapping_df),
        "referential_integrity_csv": ("referential_integrity.csv", referential_integrity_df),
        "data_quality_issues_csv": ("data_quality_issues.csv", data_quality_issues_df),
        "customer_inventory_csv": ("customer_inventory_report.csv", customer_inventory_df),
    }
    for key, (filename, df) in csv_tables.items():
        path = output_dir / filename
        df.to_csv(path, index=False)
        report_paths[key] = path

    excel_path = output_dir / "data_inventory_and_quality_report.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        inventory_summary_df.to_excel(writer, sheet_name="Inventory_Summary", index=False)
        schema_mapping_df.to_excel(writer, sheet_name="Schema_Mapping", index=False)
        column_profile_df.to_excel(writer, sheet_name="Column_Profiles", index=False)
        referential_integrity_df.to_excel(writer, sheet_name="Referential_Integrity", index=False)
        data_quality_issues_df.to_excel(writer, sheet_name="Data_Quality_Issues", index=False)
        customer_inventory_df.head(5000).to_excel(writer, sheet_name="Customer_Inventory_Top5k", index=False)
    report_paths["data_inventory_excel"] = excel_path

    return report_paths


def run_data_inventory(
    config: PlatformConfig,
    save_outputs: bool = True,
) -> DataInventoryResult:
    """Execute complete schema mapping, data inventory, quality audit, charts, and exports."""
    ensure_project_directories()
    data_origin, is_synthetic = detect_data_origin(config)

    raw_tx = load_tabular_file(config.transactions_path)
    raw_eng = load_tabular_file(config.engagement_path)
    raw_churn = load_tabular_file(config.churn_path)

    tx_mapped, tx_schema_df = map_dataset_schema(
        raw_tx, "transactions", config.schema.transaction_fields, config.schema
    )
    eng_mapped, eng_schema_df = map_dataset_schema(
        raw_eng, "engagement", config.schema.engagement_fields, config.schema
    )
    churn_mapped, churn_schema_df = map_dataset_schema(
        raw_churn, "churn", config.schema.churn_fields, config.schema
    )

    tx_parsed, tx_invalid_dates = _parse_dates_with_audit(tx_mapped, DATE_COLUMNS_BY_DATASET["transactions"])
    eng_parsed, eng_invalid_dates = _parse_dates_with_audit(eng_mapped, DATE_COLUMNS_BY_DATASET["engagement"])
    churn_parsed, churn_invalid_dates = _parse_dates_with_audit(churn_mapped, DATE_COLUMNS_BY_DATASET["churn"])

    schema_mapping_df = pd.concat([tx_schema_df, eng_schema_df, churn_schema_df], ignore_index=True)

    column_profile_df = pd.concat(
        [
            profile_dataset_columns(tx_parsed, "transactions", DATE_COLUMNS_BY_DATASET["transactions"]),
            profile_dataset_columns(eng_parsed, "engagement", DATE_COLUMNS_BY_DATASET["engagement"]),
            profile_dataset_columns(churn_parsed, "churn", DATE_COLUMNS_BY_DATASET["churn"]),
        ],
        ignore_index=True,
    )

    summary_rows = [
        _compute_dataset_summary_row(
            tx_parsed, "transactions", "transaction_date", tx_invalid_dates, ("transaction_id",)
        ),
        _compute_dataset_summary_row(
            eng_parsed, "engagement", "engagement_date", eng_invalid_dates, ("customer_id", "engagement_date")
        ),
        _compute_dataset_summary_row(
            churn_parsed, "churn", "customer_start_date", churn_invalid_dates, ("customer_id",)
        ),
    ]
    inventory_summary_df = pd.DataFrame(summary_rows)
    inventory_summary_df["data_origin"] = data_origin

    referential_integrity_df = _evaluate_referential_integrity(tx_parsed, eng_parsed, churn_parsed)
    data_quality_issues_df = _audit_data_quality_issues(
        tx_parsed,
        eng_parsed,
        churn_parsed,
        tx_invalid_dates,
        eng_invalid_dates,
        churn_invalid_dates,
        schema_mapping_df,
    )
    customer_inventory_df = _build_customer_inventory_table(tx_parsed, eng_parsed, churn_parsed, data_origin)

    visualization_paths: Dict[str, Path] = {}
    report_paths: Dict[str, Path] = {}
    if save_outputs:
        visualization_paths = generate_inventory_visualizations(
            tx_parsed,
            eng_parsed,
            churn_parsed,
            column_profile_df,
            data_quality_issues_df,
            VISUALIZATIONS_DIR,
        )
        report_paths = export_inventory_reports(
            inventory_summary_df,
            column_profile_df,
            schema_mapping_df,
            referential_integrity_df,
            data_quality_issues_df,
            customer_inventory_df,
            REPORTS_DIR,
        )

    return DataInventoryResult(
        data_origin=data_origin,
        is_synthetic=is_synthetic,
        transactions_df=tx_parsed,
        engagement_df=eng_parsed,
        churn_df=churn_parsed,
        inventory_summary_df=inventory_summary_df,
        column_profile_df=column_profile_df,
        schema_mapping_df=schema_mapping_df,
        referential_integrity_df=referential_integrity_df,
        data_quality_issues_df=data_quality_issues_df,
        customer_inventory_df=customer_inventory_df,
        visualization_paths=visualization_paths,
        report_paths=report_paths,
    )


if __name__ == "__main__":
    from config import get_default_config

    result = run_data_inventory(get_default_config("synthetic"), save_outputs=True)
    print(f"Data Origin: {result.data_origin} (is_synthetic={result.is_synthetic})")
    print("\n--- INVENTORY SUMMARY ---")
    print(result.inventory_summary_df.to_string(index=False))
    print("\n--- REFERENTIAL INTEGRITY ---")
    print(result.referential_integrity_df.to_string(index=False))
    print("\n--- DATA QUALITY ISSUES ---")
    print(result.data_quality_issues_df.to_string(index=False))
