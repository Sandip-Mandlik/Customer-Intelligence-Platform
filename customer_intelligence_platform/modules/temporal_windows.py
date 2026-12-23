from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import PlatformConfig, TemporalWindowConfig


@dataclass
class CohortWindowData:
    """Strictly time-sliced observation features inputs and verified prediction-window outcomes for one cohort."""

    cohort_name: str
    role: str
    observation_start: pd.Timestamp
    cutoff_date: pd.Timestamp
    prediction_end: pd.Timestamp
    clv_horizon_end: pd.Timestamp
    churn_outcome_matured: bool
    clv_outcome_matured: bool
    churn_definition_justification: str
    eligible_customers: pd.DataFrame
    excluded_customers: pd.DataFrame
    obs_transactions: pd.DataFrame
    history_transactions: pd.DataFrame
    obs_engagement: pd.DataFrame
    history_engagement: pd.DataFrame
    pred_transactions: pd.DataFrame
    targets_df: pd.DataFrame


def resolve_dataset_bounds(
    transactions_df: pd.DataFrame,
    engagement_df: pd.DataFrame,
    churn_df: pd.DataFrame,
    temporal_cfg: TemporalWindowConfig,
) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Determine observable minimum and maximum dates respecting optional dataset_cutoff_date."""
    min_candidates = []
    max_candidates = []

    if not transactions_df.empty and "transaction_date" in transactions_df.columns:
        min_candidates.append(transactions_df["transaction_date"].min())
        max_candidates.append(transactions_df["transaction_date"].max())
    if not engagement_df.empty and "engagement_date" in engagement_df.columns:
        min_candidates.append(engagement_df["engagement_date"].min())
        max_candidates.append(engagement_df["engagement_date"].max())
    if not churn_df.empty and "customer_start_date" in churn_df.columns:
        min_candidates.append(churn_df["customer_start_date"].dropna().min())

    min_date = pd.Timestamp(min(min_candidates)).normalize()
    observed_max = pd.Timestamp(max(max_candidates)).normalize()
    if temporal_cfg.dataset_cutoff_date:
        configured_max = pd.Timestamp(temporal_cfg.dataset_cutoff_date).normalize()
        dataset_max = min(observed_max, configured_max)
    else:
        dataset_max = observed_max
    return min_date, dataset_max


def build_churn_definition_justification(temporal_cfg: TemporalWindowConfig) -> str:
    """Return a clear business justification for the configured churn definition."""
    mode = temporal_cfg.churn_definition_mode
    w_obs = temporal_cfg.observation_window_days
    w_pred = temporal_cfg.prediction_window_days
    inactivity = temporal_cfg.churn_inactivity_threshold_days

    if mode == "subscription_label":
        return (
            f"Subscription-based churn: customers active at cutoff with explicit churn_date inside "
            f"(cutoff, cutoff + {w_pred}d] are labeled churned; pre-cutoff cancellations are excluded."
        )
    if mode == "inactivity":
        return (
            f"Non-subscription inactivity churn: customers active in the {w_obs}-day observation window "
            f"with zero qualifying purchases in (cutoff, cutoff + {w_pred}d] and inactivity >= {inactivity} days "
            f"at prediction-window end are labeled churned."
        )
    return (
        f"Hybrid churn definition: subscription accounts use verified churn_date within (cutoff, cutoff + {w_pred}d]; "
        f"non-subscription accounts active in the {w_obs}-day observation window are labeled churned when they "
        f"record zero qualifying purchases in the {w_pred}-day prediction window and reach >= {inactivity} days "
        f"since last qualifying purchase."
    )


def build_cohort_window(
    cohort_name: str,
    role: str,
    cutoff_date: pd.Timestamp,
    transactions_clean: pd.DataFrame,
    engagement_clean: pd.DataFrame,
    churn_clean: pd.DataFrame,
    temporal_cfg: TemporalWindowConfig,
    dataset_max_date: Optional[pd.Timestamp] = None,
) -> CohortWindowData:
    """Slice transaction, engagement, and label tables around cutoff_date with zero future leakage."""
    cutoff_ts = pd.Timestamp(cutoff_date).normalize()
    obs_start = cutoff_ts - pd.Timedelta(days=temporal_cfg.observation_window_days)
    pred_end = cutoff_ts + pd.Timedelta(days=temporal_cfg.prediction_window_days)
    clv_horizon_end = cutoff_ts + pd.Timedelta(days=temporal_cfg.clv_forecast_horizon_days)

    if dataset_max_date is None:
        _, dataset_max_date = resolve_dataset_bounds(
            transactions_clean, engagement_clean, churn_clean, temporal_cfg
        )

    churn_outcome_matured = bool(pred_end <= dataset_max_date)
    clv_outcome_matured = bool(clv_horizon_end <= dataset_max_date)

    history_tx = transactions_clean[transactions_clean["transaction_date"] <= cutoff_ts].copy()
    obs_tx = history_tx[history_tx["transaction_date"] >= obs_start].copy()

    history_eng = engagement_clean[engagement_clean["engagement_date"] <= cutoff_ts].copy()
    if "last_login_date" in history_eng.columns:
        history_eng["last_login_date"] = history_eng["last_login_date"].where(
            history_eng["last_login_date"].isna() | (history_eng["last_login_date"] <= cutoff_ts),
            cutoff_ts,
        )
    obs_eng = history_eng[history_eng["engagement_date"] >= obs_start].copy()

    pred_tx = transactions_clean[
        (transactions_clean["transaction_date"] > cutoff_ts)
        & (transactions_clean["transaction_date"] <= pred_end)
    ].copy()
    clv_tx = transactions_clean[
        (transactions_clean["transaction_date"] > cutoff_ts)
        & (transactions_clean["transaction_date"] <= clv_horizon_end)
    ].copy()

    qualifying_statuses = {status.lower() for status in temporal_cfg.qualifying_order_statuses}
    if "order_status" in history_tx.columns:
        obs_qual_tx = obs_tx[obs_tx["order_status"].str.lower().isin(qualifying_statuses)]
        pred_qual_tx = pred_tx[pred_tx["order_status"].str.lower().isin(qualifying_statuses)]
        clv_qual_tx = clv_tx[clv_tx["order_status"].str.lower().isin(qualifying_statuses)]
    else:
        obs_qual_tx = obs_tx
        pred_qual_tx = pred_tx
        clv_qual_tx = clv_tx

    obs_qual_cids = set(obs_qual_tx["customer_id"])
    obs_last_qual_map = (
        obs_qual_tx.groupby("customer_id")["transaction_date"].max().to_dict()
        if not obs_qual_tx.empty
        else {}
    )
    pred_qual_counts = (
        pred_qual_tx.groupby("customer_id").size().to_dict() if not pred_qual_tx.empty else {}
    )

    if clv_outcome_matured and not clv_qual_tx.empty:
        clv_future_spend = clv_qual_tx.groupby("customer_id")["transaction_amount"].sum().to_dict()
        clv_future_cnt = clv_qual_tx.groupby("customer_id").size().to_dict()
    else:
        clv_future_spend = {}
        clv_future_cnt = {}

    eligible_rows: List[Dict[str, object]] = []
    excluded_rows: List[Dict[str, object]] = []
    target_rows: List[Dict[str, object]] = []

    for _, row in churn_clean.iterrows():
        cid = str(row["customer_id"])
        start_date = row.get("customer_start_date", pd.NaT)
        churn_date = row.get("churn_date", pd.NaT)
        sub_status = str(row.get("subscription_status", "unknown")).lower()
        missing_churn_date_flag = bool(row.get("missing_churn_date_flag", False))

        if pd.isna(start_date) or start_date > cutoff_ts:
            excluded_rows.append(
                {
                    "customer_id": cid,
                    "cohort_name": cohort_name,
                    "exclusion_reason": "not_acquired_by_cutoff",
                }
            )
            continue

        tenure_days = int((cutoff_ts - start_date).days)
        if tenure_days < temporal_cfg.min_observation_tenure_days:
            excluded_rows.append(
                {
                    "customer_id": cid,
                    "cohort_name": cohort_name,
                    "exclusion_reason": "insufficient_observation_tenure",
                }
            )
            continue

        if missing_churn_date_flag:
            excluded_rows.append(
                {
                    "customer_id": cid,
                    "cohort_name": cohort_name,
                    "exclusion_reason": "ambiguous_churn_label_missing_date",
                }
            )
            continue

        if pd.notna(churn_date) and churn_date <= cutoff_ts:
            excluded_rows.append(
                {
                    "customer_id": cid,
                    "cohort_name": cohort_name,
                    "exclusion_reason": "already_churned_before_cutoff",
                }
            )
            continue

        if not churn_outcome_matured:
            excluded_rows.append(
                {
                    "customer_id": cid,
                    "cohort_name": cohort_name,
                    "exclusion_reason": "prediction_window_not_matured",
                }
            )
            continue

        is_subscription_account = sub_status in ("active", "paused", "cancelled")
        mode = temporal_cfg.churn_definition_mode

        if mode == "subscription_label" and not is_subscription_account:
            excluded_rows.append(
                {
                    "customer_id": cid,
                    "cohort_name": cohort_name,
                    "exclusion_reason": "non_subscription_excluded_in_subscription_mode",
                }
            )
            continue

        if mode == "inactivity" or (mode == "hybrid" and not is_subscription_account):
            if cid not in obs_qual_cids:
                excluded_rows.append(
                    {
                        "customer_id": cid,
                        "cohort_name": cohort_name,
                        "exclusion_reason": "no_qualifying_purchase_in_observation_window",
                    }
                )
                continue
            pred_cnt = int(pred_qual_counts.get(cid, 0))
            last_obs_txn = obs_last_qual_map[cid]
            inactivity_at_pred_end = int((pred_end - last_obs_txn).days)
            churn_target = int(
                pred_cnt == 0 and inactivity_at_pred_end >= temporal_cfg.churn_inactivity_threshold_days
            )
            label_source = "inactivity_threshold"
        else:
            churn_target = int(pd.notna(churn_date) and (churn_date > cutoff_ts) and (churn_date <= pred_end))
            label_source = "subscription_churn_date"

        eligible_rows.append(
            {
                "customer_id": cid,
                "customer_start_date": start_date,
                "subscription_status": sub_status,
                "cutoff_date": cutoff_ts,
                "tenure_days_at_cutoff": tenure_days,
                "cohort_name": cohort_name,
            }
        )

        future_clv_val = round(float(clv_future_spend.get(cid, 0.0)), 2) if clv_outcome_matured else np.nan
        future_clv_txns = int(clv_future_cnt.get(cid, 0)) if clv_outcome_matured else np.nan
        target_rows.append(
            {
                "customer_id": cid,
                "cohort_name": cohort_name,
                "cutoff_date": cutoff_ts,
                "prediction_end": pred_end,
                "churn_target": churn_target,
                "label_source": label_source,
                "future_monetary_value": future_clv_val,
                "future_transaction_count": future_clv_txns,
                "clv_horizon_days": temporal_cfg.clv_forecast_horizon_days,
                "clv_outcome_matured": clv_outcome_matured,
            }
        )

    eligible_df = pd.DataFrame(eligible_rows)
    excluded_df = pd.DataFrame(excluded_rows)
    targets_df = pd.DataFrame(target_rows)

    eligible_ids = set(eligible_df["customer_id"]) if not eligible_df.empty else set()
    obs_tx_filtered = obs_tx[obs_tx["customer_id"].isin(eligible_ids)].copy()
    history_tx_filtered = history_tx[history_tx["customer_id"].isin(eligible_ids)].copy()
    obs_eng_filtered = obs_eng[obs_eng["customer_id"].isin(eligible_ids)].copy()
    history_eng_filtered = history_eng[history_eng["customer_id"].isin(eligible_ids)].copy()

    return CohortWindowData(
        cohort_name=cohort_name,
        role=role,
        observation_start=obs_start,
        cutoff_date=cutoff_ts,
        prediction_end=pred_end,
        clv_horizon_end=clv_horizon_end,
        churn_outcome_matured=churn_outcome_matured,
        clv_outcome_matured=clv_outcome_matured,
        churn_definition_justification=build_churn_definition_justification(temporal_cfg),
        eligible_customers=eligible_df,
        excluded_customers=excluded_df,
        obs_transactions=obs_tx_filtered,
        history_transactions=history_tx_filtered,
        obs_engagement=obs_eng_filtered,
        history_engagement=history_eng_filtered,
        pred_transactions=pred_tx,
        targets_df=targets_df,
    )


def generate_chronological_cohort_schedule(
    min_date: pd.Timestamp,
    dataset_max_date: pd.Timestamp,
    temporal_cfg: TemporalWindowConfig,
) -> List[Tuple[str, str, pd.Timestamp]]:
    """Create chronological training, validation, and reserved final evaluation cohort cutoffs."""
    w_obs = temporal_cfg.observation_window_days
    w_pred = temporal_cfg.prediction_window_days

    if temporal_cfg.evaluation_cohort_date:
        eval_cutoff = pd.Timestamp(temporal_cfg.evaluation_cohort_date).normalize()
    else:
        eval_cutoff = dataset_max_date - pd.Timedelta(days=w_pred)

    earliest_cutoff = min_date + pd.Timedelta(days=w_obs)
    if eval_cutoff <= earliest_cutoff:
        raise ValueError(
            "Dataset time span is too short for the configured observation and prediction windows."
        )

    val_cutoff = eval_cutoff - pd.Timedelta(days=w_pred)
    if val_cutoff <= earliest_cutoff:
        return [
            ("train_cohort_1", "train", earliest_cutoff),
            ("eval_cohort", "eval", eval_cutoff),
        ]

    train_cutoffs: List[pd.Timestamp] = []
    candidate = val_cutoff - pd.Timedelta(days=w_pred)
    while candidate >= earliest_cutoff:
        train_cutoffs.append(candidate)
        candidate = candidate - pd.Timedelta(days=w_pred)
    train_cutoffs.sort()

    if not train_cutoffs:
        train_cutoffs = [earliest_cutoff]

    schedule: List[Tuple[str, str, pd.Timestamp]] = []
    for idx, cutoff in enumerate(train_cutoffs, start=1):
        schedule.append((f"train_cohort_{idx}", "train", cutoff))
    schedule.append(("validation_cohort", "validation", val_cutoff))
    schedule.append(("final_eval_cohort", "eval", eval_cutoff))
    return schedule


def summarize_cohort_schedule(cohorts: List[CohortWindowData]) -> pd.DataFrame:
    """Summarize observation/prediction windows, maturity, sample sizes, and churn rates across cohorts."""
    rows: List[Dict[str, object]] = []
    for cohort in cohorts:
        n_eligible = len(cohort.eligible_customers)
        n_excluded = len(cohort.excluded_customers)
        churn_rate = (
            round(float(cohort.targets_df["churn_target"].mean()), 4)
            if not cohort.targets_df.empty
            else np.nan
        )
        avg_future_clv = (
            round(float(cohort.targets_df["future_monetary_value"].mean()), 2)
            if cohort.clv_outcome_matured and not cohort.targets_df.empty
            else np.nan
        )
        rows.append(
            {
                "cohort_name": cohort.cohort_name,
                "role": cohort.role,
                "observation_start": cohort.observation_start.strftime("%Y-%m-%d"),
                "cutoff_date": cohort.cutoff_date.strftime("%Y-%m-%d"),
                "prediction_end": cohort.prediction_end.strftime("%Y-%m-%d"),
                "clv_horizon_end": cohort.clv_horizon_end.strftime("%Y-%m-%d"),
                "churn_outcome_matured": cohort.churn_outcome_matured,
                "clv_outcome_matured": cohort.clv_outcome_matured,
                "eligible_customers": n_eligible,
                "excluded_customers": n_excluded,
                "churn_rate": churn_rate,
                "avg_actual_future_clv": avg_future_clv,
            }
        )
    return pd.DataFrame(rows)


def run_temporal_window_audit(
    config: PlatformConfig,
    cleaning_result=None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[CohortWindowData]]:
    """Build all chronological cohorts and return schedule summary plus excluded customer documentation."""
    from modules.data_cleaning import run_data_cleaning

    if cleaning_result is None:
        cleaning_result = run_data_cleaning(config, save_outputs=False)
    min_date, max_date = resolve_dataset_bounds(
        cleaning_result.transactions_clean,
        cleaning_result.engagement_clean,
        cleaning_result.churn_clean,
        config.temporal,
    )
    schedule = generate_chronological_cohort_schedule(min_date, max_date, config.temporal)

    cohorts: List[CohortWindowData] = []
    exclusion_frames: List[pd.DataFrame] = []
    for cohort_name, role, cutoff_ts in schedule:
        cohort = build_cohort_window(
            cohort_name=cohort_name,
            role=role,
            cutoff_date=cutoff_ts,
            transactions_clean=cleaning_result.transactions_clean,
            engagement_clean=cleaning_result.engagement_clean,
            churn_clean=cleaning_result.churn_clean,
            temporal_cfg=config.temporal,
            dataset_max_date=max_date,
        )
        cohorts.append(cohort)
        if not cohort.excluded_customers.empty:
            exclusion_frames.append(cohort.excluded_customers)

    summary_df = summarize_cohort_schedule(cohorts)
    exclusions_df = pd.concat(exclusion_frames, ignore_index=True) if exclusion_frames else pd.DataFrame()
    return summary_df, exclusions_df, cohorts


if __name__ == "__main__":
    from config import get_default_config

    cfg = get_default_config("synthetic")
    summary_df, exclusions_df, cohort_list = run_temporal_window_audit(cfg)
    print(build_churn_definition_justification(cfg.temporal))
    print("\n--- CHRONOLOGICAL COHORT SCHEDULE ---")
    print(summary_df.to_string(index=False))
    if not exclusions_df.empty:
        print("\n--- EXCLUDED CUSTOMERS BY REASON ---")
        print(
            exclusions_df.groupby(["cohort_name", "exclusion_reason"]).size().reset_index(name="count").to_string(index=False)
        )
