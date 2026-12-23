import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import SyntheticDataConfig, ensure_project_directories


PRODUCT_CATALOG: Dict[str, Tuple[Tuple[str, float], ...]] = {
    "Electronics": (("SKU_E01", 185.0), ("SKU_E02", 95.0), ("SKU_E03", 320.0), ("SKU_E04", 55.0)),
    "Home & Living": (("SKU_H01", 72.0), ("SKU_H02", 130.0), ("SKU_H03", 44.0), ("SKU_H04", 98.0)),
    "Apparel": (("SKU_A01", 48.0), ("SKU_A02", 82.0), ("SKU_A03", 64.0), ("SKU_A04", 115.0)),
    "Beauty & Health": (("SKU_B01", 34.0), ("SKU_B02", 58.0), ("SKU_B03", 76.0), ("SKU_B04", 29.0)),
    "Sports & Outdoors": (("SKU_S01", 92.0), ("SKU_S02", 145.0), ("SKU_S03", 60.0), ("SKU_S04", 210.0)),
    "Books & Media": (("SKU_M01", 22.0), ("SKU_M02", 36.0), ("SKU_M03", 45.0), ("SKU_M04", 18.0)),
}

PAYMENT_METHODS = ("Credit Card", "Debit Card", "Digital Wallet", "Bank Transfer", "BNPL")
ORDER_STATUS_CHOICES = ("completed", "delivered", "refunded", "cancelled")
ORDER_STATUS_WEIGHTS = (0.58, 0.32, 0.06, 0.04)

SEGMENT_PARAMS: Dict[str, Dict[str, float]] = {
    "high_value_loyal": {
        "weight": 0.18,
        "monthly_txn_rate": 2.1,
        "aov_multiplier": 1.65,
        "monthly_churn_hazard": 0.014,
        "base_web_visits": 9.5,
        "base_app_sessions": 12.0,
        "email_rate": 4.2,
        "support_rate": 0.18,
        "discount_prob": 0.20,
        "discount_mean": 0.07,
        "marketing_prob": 0.55,
    },
    "steady_buyer": {
        "weight": 0.30,
        "monthly_txn_rate": 1.05,
        "aov_multiplier": 1.10,
        "monthly_churn_hazard": 0.030,
        "base_web_visits": 5.5,
        "base_app_sessions": 6.0,
        "email_rate": 2.6,
        "support_rate": 0.25,
        "discount_prob": 0.30,
        "discount_mean": 0.10,
        "marketing_prob": 0.38,
    },
    "discount_shopper": {
        "weight": 0.22,
        "monthly_txn_rate": 0.80,
        "aov_multiplier": 0.85,
        "monthly_churn_hazard": 0.052,
        "base_web_visits": 4.2,
        "base_app_sessions": 3.5,
        "email_rate": 2.0,
        "support_rate": 0.32,
        "discount_prob": 0.68,
        "discount_mean": 0.20,
        "marketing_prob": 0.42,
    },
    "at_risk_declining": {
        "weight": 0.15,
        "monthly_txn_rate": 0.85,
        "aov_multiplier": 0.95,
        "monthly_churn_hazard": 0.095,
        "base_web_visits": 4.0,
        "base_app_sessions": 3.2,
        "email_rate": 1.5,
        "support_rate": 0.65,
        "discount_prob": 0.35,
        "discount_mean": 0.12,
        "marketing_prob": 0.22,
    },
    "low_engagement": {
        "weight": 0.15,
        "monthly_txn_rate": 0.38,
        "aov_multiplier": 0.72,
        "monthly_churn_hazard": 0.072,
        "base_web_visits": 1.8,
        "base_app_sessions": 1.2,
        "email_rate": 0.9,
        "support_rate": 0.30,
        "discount_prob": 0.28,
        "discount_mean": 0.11,
        "marketing_prob": 0.15,
    },
}


def _generate_customer_profiles(
    rng: np.random.Generator,
    n_customers: int,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> List[Dict[str, object]]:
    total_days = (end_ts - start_ts).days
    segment_names = list(SEGMENT_PARAMS.keys())
    segment_weights = np.array([SEGMENT_PARAMS[name]["weight"] for name in segment_names])
    segment_weights = segment_weights / segment_weights.sum()

    profiles: List[Dict[str, object]] = []
    for idx in range(1, n_customers + 1):
        customer_id = f"CUST_{idx:05d}"
        segment = str(rng.choice(segment_names, p=segment_weights))
        params = SEGMENT_PARAMS[segment]

        cohort_draw = rng.random()
        if cohort_draw < 0.36:
            join_offset = int(rng.integers(0, min(180, total_days)))
        elif cohort_draw < 0.84:
            join_offset = int(rng.integers(180, max(181, total_days - 90)))
        else:
            join_offset = int(rng.integers(max(0, total_days - 120), max(1, total_days - 10)))

        start_date = start_ts + pd.Timedelta(days=join_offset)
        is_subscription = bool(rng.random() < 0.70)

        active_months_possible = max(0.2, (end_ts - start_date).days / 30.0)
        churn_rate_per_month = params["monthly_churn_hazard"]
        time_to_churn_months = rng.exponential(scale=1.0 / churn_rate_per_month)
        did_churn = time_to_churn_months < active_months_possible

        churn_ts = pd.NaT
        stop_ts = end_ts
        if did_churn:
            churn_days = max(14, int(round(time_to_churn_months * 30.0)))
            candidate_stop = start_date + pd.Timedelta(days=churn_days)
            if candidate_stop < end_ts:
                stop_ts = candidate_stop
                if is_subscription:
                    churn_ts = candidate_stop

        if is_subscription:
            if pd.notna(churn_ts):
                subscription_status = "cancelled"
                churn_status = "Churned"
            elif rng.random() < 0.06:
                subscription_status = "paused"
                churn_status = "Active"
            else:
                subscription_status = "active"
                churn_status = "Active"
        else:
            subscription_status = "non_subscription"
            churn_status = "Unknown"

        profiles.append(
            {
                "customer_id": customer_id,
                "segment": segment,
                "start_date": start_date,
                "stop_ts": stop_ts,
                "churn_ts": churn_ts,
                "is_subscription": is_subscription,
                "subscription_status": subscription_status,
                "churn_status": churn_status,
                "did_stop_early": did_churn and (stop_ts < end_ts),
                "affinity_categories": rng.choice(
                    list(PRODUCT_CATALOG.keys()),
                    size=int(rng.integers(2, 5)),
                    replace=False,
                ).tolist(),
            }
        )
    return profiles


def _simulate_customer_transactions(
    rng: np.random.Generator,
    profiles: List[Dict[str, object]],
) -> Tuple[pd.DataFrame, Dict[str, pd.Timestamp]]:
    categories = list(PRODUCT_CATALOG.keys())
    rows: List[Dict[str, object]] = []
    last_txn_dates: Dict[str, pd.Timestamp] = {}
    txn_counter = 1

    for profile in profiles:
        customer_id = str(profile["customer_id"])
        if rng.random() < 0.015:
            continue

        segment = str(profile["segment"])
        params = SEGMENT_PARAMS[segment]
        start_date = pd.Timestamp(profile["start_date"])
        stop_ts = pd.Timestamp(profile["stop_ts"])
        affinity = list(profile["affinity_categories"])

        active_days = max(1, (stop_ts - start_date).days)
        mean_inter_arrival = 30.0 / params["monthly_txn_rate"]

        current_day = int(rng.integers(0, min(14, active_days + 1)))
        while current_day <= active_days:
            txn_date = start_date + pd.Timedelta(days=current_day)
            if txn_date > stop_ts:
                break

            days_to_stop = (stop_ts - txn_date).days
            if profile["did_stop_early"] and days_to_stop <= 45 and rng.random() < 0.35:
                gap = max(3, int(rng.exponential(scale=mean_inter_arrival * 1.4)))
                current_day += gap
                continue

            if rng.random() < 0.78:
                category = str(rng.choice(affinity))
            else:
                category = str(rng.choice(categories))

            sku, base_price = PRODUCT_CATALOG[category][int(rng.integers(0, len(PRODUCT_CATALOG[category])))]
            quantity = int(rng.choice([1, 1, 1, 2, 2, 3, 4], p=[0.42, 0.20, 0.10, 0.12, 0.08, 0.05, 0.03]))
            price_noise = float(rng.lognormal(mean=0.0, sigma=0.22))
            unit_price = round(base_price * params["aov_multiplier"] * price_noise, 2)

            if txn_date.month in (11, 12):
                unit_price = round(unit_price * 1.06, 2)

            gross_amount = quantity * unit_price
            if rng.random() < params["discount_prob"]:
                discount_rate = float(np.clip(rng.normal(params["discount_mean"], 0.05), 0.02, 0.40))
                discount = round(gross_amount * discount_rate, 2)
            else:
                discount = 0.0

            net_amount = round(max(1.0, gross_amount - discount), 2)
            order_status = str(rng.choice(ORDER_STATUS_CHOICES, p=ORDER_STATUS_WEIGHTS))
            payment_method = str(rng.choice(PAYMENT_METHODS))

            rows.append(
                {
                    "customer_id": customer_id,
                    "transaction_id": f"TXN_{txn_counter:07d}",
                    "transaction_date": txn_date.strftime("%Y-%m-%d"),
                    "product_id": sku,
                    "product_category": category,
                    "quantity": quantity,
                    "unit_price": unit_price,
                    "transaction_amount": net_amount,
                    "discount": discount,
                    "payment_method": payment_method,
                    "order_status": order_status,
                }
            )
            txn_counter += 1

            prev_last = last_txn_dates.get(customer_id)
            if prev_last is None or txn_date > prev_last:
                last_txn_dates[customer_id] = txn_date

            seasonal_scale = 0.82 if txn_date.month in (11, 12) else 1.0
            gap = max(2, int(rng.exponential(scale=mean_inter_arrival * seasonal_scale)))
            current_day += gap

    return pd.DataFrame(rows), last_txn_dates


def _simulate_customer_engagement(
    rng: np.random.Generator,
    profiles: List[Dict[str, object]],
) -> Tuple[pd.DataFrame, Dict[str, pd.Timestamp]]:
    rows: List[Dict[str, object]] = []
    last_eng_dates: Dict[str, pd.Timestamp] = {}

    for profile in profiles:
        customer_id = str(profile["customer_id"])
        if rng.random() < 0.012:
            continue

        segment = str(profile["segment"])
        params = SEGMENT_PARAMS[segment]
        start_date = pd.Timestamp(profile["start_date"])
        stop_ts = pd.Timestamp(profile["stop_ts"])
        did_stop_early = bool(profile["did_stop_early"])

        period_start = start_date
        last_seen_login = start_date
        while period_start <= stop_ts:
            period_end = min(stop_ts, period_start + pd.Timedelta(days=13))
            days_to_stop = (stop_ts - period_end).days

            decay_factor = 1.0
            support_boost = 1.0
            if did_stop_early and days_to_stop <= 60:
                decay_factor = max(0.15, 0.25 + 0.75 * (days_to_stop / 60.0))
                support_boost = 2.2

            scale_two_weeks = 14.0 / 30.0
            website_visits = int(rng.poisson(lam=max(0.05, params["base_web_visits"] * scale_two_weeks * decay_factor)))
            app_sessions = int(rng.poisson(lam=max(0.05, params["base_app_sessions"] * scale_two_weeks * decay_factor)))
            email_interactions = int(rng.poisson(lam=max(0.02, params["email_rate"] * scale_two_weeks * decay_factor)))
            support_tickets = int(rng.poisson(lam=max(0.01, params["support_rate"] * scale_two_weeks * support_boost)))
            support_interactions = support_tickets * int(rng.integers(1, 4)) if support_tickets > 0 else 0
            marketing_responses = int(rng.binomial(n=max(1, email_interactions), p=min(0.95, params["marketing_prob"] * decay_factor)))

            if website_visits + app_sessions > 0:
                login_offset = int(rng.integers(0, max(1, (period_end - period_start).days + 1)))
                candidate_login = period_start + pd.Timedelta(days=login_offset)
                if candidate_login > last_seen_login:
                    last_seen_login = candidate_login

            raw_score = (
                website_visits * 3.5
                + app_sessions * 4.5
                + email_interactions * 3.0
                + marketing_responses * 5.0
                - support_tickets * 4.0
            )
            engagement_score = round(float(np.clip(25.0 + raw_score + rng.normal(0.0, 5.0), 0.0, 100.0)), 2)

            rows.append(
                {
                    "customer_id": customer_id,
                    "engagement_date": period_end.strftime("%Y-%m-%d"),
                    "website_visits": website_visits,
                    "app_sessions": app_sessions,
                    "email_interactions": email_interactions,
                    "support_tickets": support_tickets,
                    "support_interactions": support_interactions,
                    "last_login_date": last_seen_login.strftime("%Y-%m-%d"),
                    "marketing_responses": marketing_responses,
                    "engagement_score": engagement_score,
                }
            )
            last_eng_dates[customer_id] = max(last_seen_login, period_end)
            period_start = period_start + pd.Timedelta(days=14)

    return pd.DataFrame(rows), last_eng_dates


def _build_churn_labels_table(
    profiles: List[Dict[str, object]],
    last_txn_dates: Dict[str, pd.Timestamp],
    last_eng_dates: Dict[str, pd.Timestamp],
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for profile in profiles:
        customer_id = str(profile["customer_id"])
        start_date = pd.Timestamp(profile["start_date"])
        churn_ts = profile["churn_ts"]
        last_candidates = [start_date]
        if customer_id in last_txn_dates:
            last_candidates.append(last_txn_dates[customer_id])
        if customer_id in last_eng_dates:
            last_candidates.append(last_eng_dates[customer_id])
        last_active = max(last_candidates)
        if pd.notna(churn_ts):
            last_active = min(last_active, pd.Timestamp(churn_ts))

        rows.append(
            {
                "customer_id": customer_id,
                "churn_status": profile["churn_status"],
                "churn_date": pd.Timestamp(churn_ts).strftime("%Y-%m-%d") if pd.notna(churn_ts) else None,
                "last_active_date": last_active.strftime("%Y-%m-%d"),
                "subscription_status": profile["subscription_status"],
                "customer_start_date": start_date.strftime("%Y-%m-%d"),
            }
        )
    return pd.DataFrame(rows)


def _inject_realistic_quality_issues(
    rng: np.random.Generator,
    transactions_df: pd.DataFrame,
    engagement_df: pd.DataFrame,
    churn_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    tx = transactions_df.copy()
    eng = engagement_df.copy()
    ch = churn_df.copy()
    summary: Dict[str, int] = {}

    n_tx = len(tx)
    null_discount_idx = rng.choice(tx.index, size=max(5, int(0.012 * n_tx)), replace=False)
    tx.loc[null_discount_idx, "discount"] = np.nan
    null_pay_idx = rng.choice(tx.index, size=max(5, int(0.006 * n_tx)), replace=False)
    tx.loc[null_pay_idx, "payment_method"] = None
    missing_tx_cid_idx = rng.choice(tx.index, size=8, replace=False)
    tx.loc[missing_tx_cid_idx, "customer_id"] = None
    invalid_tx_date_idx = rng.choice(tx.index.difference(missing_tx_cid_idx), size=6, replace=False)
    tx.loc[invalid_tx_date_idx, "transaction_date"] = rng.choice(["invalid_date", "2024-02-30", "99-99-2024"], size=6)
    dup_tx_rows = tx.sample(n=12, random_state=42)
    tx = pd.concat([tx, dup_tx_rows], ignore_index=True)

    orphan_tx_rows = tx.sample(n=8, random_state=11).copy()
    orphan_tx_rows["customer_id"] = [f"CUST_ORPHAN_{i:03d}" for i in range(1, 9)]
    orphan_tx_rows["transaction_id"] = [f"TXN_ORPHAN_{i:03d}" for i in range(1, 9)]
    tx = pd.concat([tx, orphan_tx_rows], ignore_index=True)

    n_eng = len(eng)
    null_score_idx = rng.choice(eng.index, size=max(5, int(0.010 * n_eng)), replace=False)
    eng.loc[null_score_idx, "engagement_score"] = np.nan
    null_ticket_idx = rng.choice(eng.index, size=max(5, int(0.008 * n_eng)), replace=False)
    eng.loc[null_ticket_idx, "support_tickets"] = np.nan
    missing_eng_cid_idx = rng.choice(eng.index, size=8, replace=False)
    eng.loc[missing_eng_cid_idx, "customer_id"] = None
    invalid_eng_date_idx = rng.choice(eng.index.difference(missing_eng_cid_idx), size=5, replace=False)
    eng.loc[invalid_eng_date_idx, "engagement_date"] = "not_a_date"
    dup_eng_rows = eng.sample(n=10, random_state=42)
    eng = pd.concat([eng, dup_eng_rows], ignore_index=True)

    orphan_eng_rows = eng.sample(n=8, random_state=19).copy()
    orphan_eng_rows["customer_id"] = [f"CUST_ORPHAN_{i:03d}" for i in range(1, 9)]
    eng = pd.concat([eng, orphan_eng_rows], ignore_index=True)

    churned_mask = ch["churn_status"] == "Churned"
    churned_indices = ch.index[churned_mask]
    active_sub_indices = ch.index[(ch["churn_status"] == "Active") & (ch["subscription_status"] == "active")]

    inconsistent_active_idx = rng.choice(active_sub_indices, size=min(3, len(active_sub_indices)), replace=False)
    ch.loc[inconsistent_active_idx, "churn_date"] = "2025-11-15"

    inconsistent_churned_idx = rng.choice(churned_indices, size=min(3, len(churned_indices)), replace=False)
    ch.loc[inconsistent_churned_idx, "churn_date"] = None

    post_churn_candidates = ch.loc[churned_indices.difference(inconsistent_churned_idx)].head(4)
    post_churn_tx_rows: List[Dict[str, object]] = []
    for idx_num, (_, row) in enumerate(post_churn_candidates.iterrows(), start=1):
        post_date = (pd.Timestamp(row["churn_date"]) + pd.Timedelta(days=12)).strftime("%Y-%m-%d")
        post_churn_tx_rows.append(
            {
                "customer_id": row["customer_id"],
                "transaction_id": f"TXN_POSTCHURN_{idx_num:03d}",
                "transaction_date": post_date,
                "product_id": "SKU_E01",
                "product_category": "Electronics",
                "quantity": 1,
                "unit_price": 99.0,
                "transaction_amount": 99.0,
                "discount": 0.0,
                "payment_method": "Credit Card",
                "order_status": "completed",
            }
        )
    if post_churn_tx_rows:
        tx = pd.concat([tx, pd.DataFrame(post_churn_tx_rows)], ignore_index=True)

    summary["missing_customer_id_transactions"] = 8
    summary["missing_customer_id_engagement"] = 8
    summary["invalid_transaction_dates"] = 6
    summary["invalid_engagement_dates"] = 5
    summary["duplicate_transactions_injected"] = 12
    summary["duplicate_engagement_injected"] = 10
    summary["orphan_customer_records_per_table"] = 8
    summary["inconsistent_churn_labels"] = int(len(inconsistent_active_idx) + len(inconsistent_churned_idx))
    summary["post_churn_transactions_injected"] = len(post_churn_tx_rows)
    return tx, eng, ch, summary


def generate_synthetic_datasets(config: SyntheticDataConfig) -> Dict[str, object]:
    """Generate clearly labeled synthetic transaction, engagement, and churn CSV files."""
    ensure_project_directories()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.random_seed)

    start_ts = pd.Timestamp(config.start_date)
    end_ts = pd.Timestamp(config.end_date)

    profiles = _generate_customer_profiles(rng, config.n_customers, start_ts, end_ts)
    transactions_df, last_txn_dates = _simulate_customer_transactions(rng, profiles)
    engagement_df, last_eng_dates = _simulate_customer_engagement(rng, profiles)
    churn_df = _build_churn_labels_table(profiles, last_txn_dates, last_eng_dates)

    quality_summary: Dict[str, int] = {}
    if config.inject_quality_issues:
        transactions_df, engagement_df, churn_df, quality_summary = _inject_realistic_quality_issues(
            rng, transactions_df, engagement_df, churn_df
        )

    tx_path = config.output_dir / "transactions.csv"
    eng_path = config.output_dir / "engagement.csv"
    churn_path = config.output_dir / "churn_labels.csv"
    manifest_path = config.output_dir / "dataset_manifest.json"

    transactions_df.to_csv(tx_path, index=False)
    engagement_df.to_csv(eng_path, index=False)
    churn_df.to_csv(churn_path, index=False)

    manifest = {
        "is_synthetic": True,
        "data_origin": "SYNTHETIC_SAMPLE",
        "warning": "Clearly identified synthetic sample datasets generated for pipeline development and testing.",
        "config": {
            key: str(val) if isinstance(val, Path) else val
            for key, val in asdict(config).items()
        },
        "row_counts": {
            "transactions": int(len(transactions_df)),
            "engagement": int(len(engagement_df)),
            "churn_labels": int(len(churn_df)),
        },
        "injected_quality_issues": quality_summary,
        "files": {
            "transactions": str(tx_path),
            "engagement": str(eng_path),
            "churn_labels": str(churn_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    manifest_result = generate_synthetic_datasets(SyntheticDataConfig())
    print(json.dumps(manifest_result, indent=2))
