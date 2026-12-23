import tokenize
from pathlib import Path

import pandas as pd
import pytest

from config import PROJECT_ROOT, SchemaMappingConfig, get_default_config
from modules.data_inventory import (
    load_tabular_file,
    map_dataset_schema,
    run_data_inventory,
)


def test_no_python_code_comments_in_project() -> None:
    """Verify every Python file in the project contains zero # comments."""
    python_files = sorted(PROJECT_ROOT.rglob("*.py"))
    assert len(python_files) > 0
    comment_violations = []
    for py_file in python_files:
        with py_file.open("r", encoding="utf-8") as handle:
            for token in tokenize.generate_tokens(handle.readline):
                if token.type == tokenize.COMMENT:
                    comment_violations.append((str(py_file), token.start[0], token.string))
    assert comment_violations == []


def test_missing_dataset_raises_file_not_found(tmp_path: Path) -> None:
    """Verify missing datasets raise an explicit error instead of fabricating data."""
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        load_tabular_file(missing_path)


def test_schema_mapping_aliases_and_missing_fields() -> None:
    """Verify alias mapping succeeds and unprovided columns stay reported as missing."""
    raw_df = pd.DataFrame(
        {
            "cust_id": ["C1", "C2"],
            "order_date": ["2025-01-01", "2025-01-05"],
            "amount": [45.0, 90.0],
            "custom_note": ["vip", "standard"],
        }
    )
    schema_cfg = SchemaMappingConfig()
    mapped_df, mapping_report = map_dataset_schema(
        raw_df, "transactions", schema_cfg.transaction_fields, schema_cfg
    )

    assert {"customer_id", "transaction_date", "transaction_amount", "custom_note"}.issubset(
        mapped_df.columns
    )
    assert "discount" not in mapped_df.columns

    discount_row = mapping_report[mapping_report["logical_field"] == "discount"].iloc[0]
    assert discount_row["mapping_status"] == "MISSING_FROM_SOURCE"

    extra_row = mapping_report[mapping_report["logical_field"] == "custom_note"].iloc[0]
    assert extra_row["mapping_status"] == "UNMAPPED_EXTRA_COLUMN"


def test_data_inventory_on_synthetic_sample_datasets() -> None:
    """Verify data inventory detects counts, dates, duplicates, orphans, and exports artifacts."""
    cfg = get_default_config("synthetic")
    result = run_data_inventory(cfg, save_outputs=True)

    assert result.is_synthetic is True
    assert result.data_origin == "SYNTHETIC_SAMPLE"
    assert len(result.inventory_summary_df) == 3

    tx_summary = result.inventory_summary_df.loc[
        result.inventory_summary_df["dataset"] == "transactions"
    ].iloc[0]
    assert tx_summary["total_records"] > 10000
    assert tx_summary["invalid_dates_count"] >= 6
    assert tx_summary["exact_duplicate_rows"] >= 1
    assert tx_summary["key_duplicate_rows"] >= 12
    assert tx_summary["missing_customer_ids"] == 8

    issues = result.data_quality_issues_df.set_index(["dataset", "issue_category"])["affected_count"]
    assert issues[("cross_dataset", "Orphan Customer IDs (Transactions Not in Churn Table)")] == 8
    assert issues[("cross_dataset", "Transactions Dated After churn_date")] >= 4
    assert issues[("churn", "Active Label With Populated churn_date")] >= 1
    assert issues[("churn", "Churned Label Missing churn_date")] >= 1

    assert len(result.visualization_paths) == 6
    for viz_path in result.visualization_paths.values():
        assert viz_path.exists()
        assert viz_path.stat().st_size > 1000

    assert result.report_paths["data_inventory_excel"].exists()
    assert result.report_paths["customer_inventory_csv"].exists()
