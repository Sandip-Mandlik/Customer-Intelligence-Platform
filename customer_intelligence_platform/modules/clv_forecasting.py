from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from config import MODELS_DIR, REPORTS_DIR, VISUALIZATIONS_DIR, PlatformConfig, ensure_project_directories
from modules.churn_prediction import build_preprocessor
from modules.feature_engineering import get_model_feature_columns, run_feature_engineering_pipeline

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    XGBRegressor = None
    HAS_XGBOOST = False


@dataclass
class CLVForecastingResult:
    """Container holding CLV models, forecasts, validation metrics, assumption checks, and charts."""

    best_model_name: str
    forecast_horizon_days: int
    eval_outcomes_matured: bool
    validation_status: str
    gamma_gamma_assumption: Dict[str, object]
    model_comparison_df: pd.DataFrame
    clv_predictions_df: pd.DataFrame
    clv_by_segment_df: pd.DataFrame
    horizon_summary_df: pd.DataFrame
    visualization_paths: Dict[str, Path]
    model_paths: Dict[str, Path]
    report_paths: Dict[str, Path]


class BGNBDModel:
    """Buy-Till-You-Die BG/NBD model for predicting future customer transaction counts."""

    def __init__(self, penalizer_coef: float = 0.01) -> None:
        self.penalizer_coef = penalizer_coef
        self.params_: Optional[np.ndarray] = None

    def _negative_log_likelihood(
        self, log_params: np.ndarray, x: np.ndarray, t_x: np.ndarray, T: np.ndarray
    ) -> float:
        r, alpha, a, b = np.exp(log_params)
        a_adj = a + 1.0

        a1 = special.gammaln(r + x) - special.gammaln(r) + r * np.log(alpha)
        a2 = (
            special.gammaln(a_adj + b)
            + special.gammaln(b + x)
            - special.gammaln(b)
            - special.gammaln(a_adj + b + x)
        )
        term_alive = -(r + x) * np.log(alpha + T)
        repeat_mask = x > 0
        log_prob = term_alive.copy()
        if np.any(repeat_mask):
            term_dropout = (
                np.log(a_adj)
                - np.log(b + x[repeat_mask] - 1.0)
                - (r + x[repeat_mask]) * np.log(alpha + t_x[repeat_mask])
            )
            log_prob[repeat_mask] = np.logaddexp(term_alive[repeat_mask], term_dropout)

        ll = np.sum(a1 + a2 + log_prob)
        penalty = self.penalizer_coef * float(np.sum(log_params ** 2))
        if not np.isfinite(ll):
            return 1e12
        return float(-ll / max(1, len(x)) + penalty)

    def fit(self, repeat_freq: np.ndarray, recency_months: np.ndarray, T_months: np.ndarray) -> "BGNBDModel":
        valid_mask = (T_months > 0) & (recency_months >= 0) & (recency_months <= T_months)
        x = np.asarray(repeat_freq[valid_mask], dtype=float)
        t_x = np.asarray(recency_months[valid_mask], dtype=float)
        T = np.asarray(T_months[valid_mask], dtype=float)

        init_log = np.log([1.0, 1.0, 0.5, 1.5])
        bounds = [(-6.0, 5.0), (-6.0, 6.0), (-6.0, 5.0), (-6.0, 6.0)]
        res = optimize.minimize(
            self._negative_log_likelihood,
            init_log,
            args=(x, t_x, T),
            method="L-BFGS-B",
            bounds=bounds,
        )
        r, alpha, a_raw, b = np.exp(res.x)
        self.params_ = np.array([r, alpha, a_raw + 1.0, b], dtype=float)
        return self

    def predict_purchases(
        self,
        horizon_months: float,
        repeat_freq: np.ndarray,
        recency_months: np.ndarray,
        T_months: np.ndarray,
    ) -> np.ndarray:
        if self.params_ is None:
            raise RuntimeError("BGNBDModel must be fitted before prediction.")
        r, alpha, a, b = self.params_
        x = np.asarray(repeat_freq, dtype=float)
        t_x = np.asarray(recency_months, dtype=float)
        T = np.maximum(np.asarray(T_months, dtype=float), 1e-3)
        t = float(horizon_months)

        denom = np.ones_like(x)
        repeat_mask = x > 0
        if np.any(repeat_mask):
            ratio_alive = (alpha + T[repeat_mask]) / (alpha + t_x[repeat_mask])
            log_term = np.log(a) - np.log(b + x[repeat_mask] - 1.0) + (r + x[repeat_mask]) * np.log(np.maximum(ratio_alive, 1e-9))
            denom[repeat_mask] = 1.0 + np.exp(np.clip(log_term, -30.0, 30.0))

        z = t / (alpha + T + t)
        hyp = special.hyp2f1(r + x, b + x, a + b + x - 1.0, z)
        factor = (a + b + x - 1.0) / max(1e-4, a - 1.0)
        bracket = 1.0 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp
        expected = (factor * bracket) / denom
        expected = np.where(T_months <= 0, 0.0, expected)
        return np.clip(np.nan_to_num(expected, nan=0.0, posinf=50.0, neginf=0.0), 0.0, 100.0)


class GammaGammaModel:
    """Gamma-Gamma monetary model for expected order value conditioned on customer frequency."""

    def __init__(self, penalizer_coef: float = 0.01) -> None:
        self.penalizer_coef = penalizer_coef
        self.params_: Optional[np.ndarray] = None
        self.population_mean_aov_: float = 0.0

    def _negative_log_likelihood(
        self, log_params: np.ndarray, freq: np.ndarray, monetary_avg: np.ndarray
    ) -> float:
        p, q_raw, gamma = np.exp(log_params)
        q = q_raw + 1.0
        ll = (
            special.gammaln(p * freq + q)
            - special.gammaln(p * freq)
            - special.gammaln(q)
            + q * np.log(gamma)
            + (p * freq - 1.0) * np.log(monetary_avg)
            + (p * freq) * np.log(freq)
            - (p * freq + q) * np.log(freq * monetary_avg + gamma)
        )
        total_ll = np.sum(ll)
        penalty = self.penalizer_coef * float(np.sum(log_params ** 2))
        if not np.isfinite(total_ll):
            return 1e12
        return float(-total_ll / max(1, len(freq)) + penalty)

    def fit(self, total_freq: np.ndarray, avg_order_value: np.ndarray) -> "GammaGammaModel":
        valid = (total_freq >= 2) & (avg_order_value > 0)
        freq = np.asarray(total_freq[valid], dtype=float)
        m_avg = np.asarray(avg_order_value[valid], dtype=float)
        self.population_mean_aov_ = float(np.mean(avg_order_value[avg_order_value > 0])) if np.any(avg_order_value > 0) else 0.0

        if len(freq) < 20:
            self.params_ = np.array([1.0, 2.0, max(1.0, self.population_mean_aov_)], dtype=float)
            return self

        init_log = np.log([2.0, 2.0, max(1.0, float(np.median(m_avg)))])
        bounds = [(-4.0, 5.0), (-4.0, 5.0), (-2.0, 10.0)]
        res = optimize.minimize(
            self._negative_log_likelihood,
            init_log,
            args=(freq, m_avg),
            method="L-BFGS-B",
            bounds=bounds,
        )
        p, q_raw, gamma = np.exp(res.x)
        self.params_ = np.array([p, q_raw + 1.0, gamma], dtype=float)
        return self

    def predict_expected_aov(self, total_freq: np.ndarray, avg_order_value: np.ndarray) -> np.ndarray:
        if self.params_ is None:
            raise RuntimeError("GammaGammaModel must be fitted before prediction.")
        p, q, gamma = self.params_
        freq = np.maximum(np.asarray(total_freq, dtype=float), 0.0)
        m_avg = np.maximum(np.asarray(avg_order_value, dtype=float), 0.0)
        expected_aov = (p * (gamma + freq * m_avg)) / np.maximum(1e-4, p * freq + q - 1.0)
        fallback = np.where(m_avg > 0, m_avg, self.population_mean_aov_)
        return np.where(freq >= 1, np.clip(expected_aov, 0.0, 1e5), fallback)


def check_gamma_gamma_independence_assumption(train_df: pd.DataFrame) -> Dict[str, object]:
    """Test whether repeat transaction frequency and average order value satisfy Gamma-Gamma independence."""
    repeat_df = train_df[(train_df["historical_frequency"] >= 2) & (train_df["average_order_value"] > 0)]
    if len(repeat_df) < 10:
        return {
            "sample_size": len(repeat_df),
            "pearson_correlation": np.nan,
            "p_value": np.nan,
            "assumption_satisfied": False,
            "interpretation": "Insufficient repeat buyers to validate Gamma-Gamma independence assumption.",
        }
    corr, p_val = stats.pearsonr(repeat_df["historical_frequency"], repeat_df["average_order_value"])
    satisfied = bool(abs(corr) < 0.30)
    interpretation = (
        "Frequency and AOV show weak correlation (|r| < 0.30), supporting Gamma-Gamma independence."
        if satisfied
        else "Frequency and AOV show substantial correlation (|r| >= 0.30); ML regressors may capture joint value drivers better than strict Gamma-Gamma."
    )
    return {
        "sample_size": int(len(repeat_df)),
        "pearson_correlation": round(float(corr), 4),
        "p_value": round(float(p_val), 6),
        "assumption_satisfied": satisfied,
        "interpretation": interpretation,
    }


def _compute_regression_metrics(
    model_name: str,
    y_true: Optional[np.ndarray],
    y_pred: np.ndarray,
    matured: bool,
) -> Dict[str, object]:
    pred_total = round(float(np.sum(y_pred)), 2)
    pred_mean = round(float(np.mean(y_pred)), 2)
    if not matured or y_true is None or np.isnan(y_true).any():
        return {
            "model": model_name,
            "mae": np.nan,
            "rmse": np.nan,
            "r2": np.nan,
            "actual_total_future_value": np.nan,
            "predicted_total_future_value": pred_total,
            "actual_mean_future_value": np.nan,
            "predicted_mean_future_value": pred_mean,
            "validation_status": "UNMATURED_HORIZON_NOT_VALIDATED",
        }
    return {
        "model": model_name,
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "actual_total_future_value": round(float(np.sum(y_true)), 2),
        "predicted_total_future_value": pred_total,
        "actual_mean_future_value": round(float(np.mean(y_true)), 2),
        "predicted_mean_future_value": pred_mean,
        "validation_status": "VALIDATED_ON_MATURED_OUTCOMES",
    }


def _generate_clv_visualizations(
    clv_df: pd.DataFrame,
    clv_by_segment_df: pd.DataFrame,
    matured: bool,
    best_model_name: str,
    horizon_days: int,
    output_dir: Path,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(clv_df["predicted_future_clv"], bins=35, color="#1f77b4", edgecolor="white", alpha=0.85)
    axes[0].axvline(clv_df["predicted_future_clv"].mean(), color="#d62728", linestyle="--", label=f"Mean={clv_df['predicted_future_clv'].mean():.2f}")
    axes[0].set_xlabel(f"Predicted Future CLV ({horizon_days}d)")
    axes[0].set_ylabel("Customer Count")
    axes[0].set_title(f"Predicted Future CLV Distribution ({best_model_name})")
    axes[0].legend()

    axes[1].scatter(
        clv_df["historical_customer_value"],
        clv_df["predicted_future_clv"],
        alpha=0.45,
        s=24,
        color="#2ca02c",
    )
    axes[1].set_xlabel("Historical Customer Value")
    axes[1].set_ylabel(f"Predicted Future CLV ({horizon_days}d)")
    axes[1].set_title("Historical vs Predicted Future Customer Value")
    fig.tight_layout()
    dist_path = output_dir / "clv_distribution_and_hist_vs_pred.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)
    paths["clv_distribution_and_hist_vs_pred"] = dist_path

    fig, ax = plt.subplots(figsize=(11, 5.5))
    seg_ordered = clv_by_segment_df.sort_values("avg_total_expected_clv", ascending=True)
    y_pos = np.arange(len(seg_ordered))
    ax.barh(y_pos, seg_ordered["avg_historical_customer_value"], label="Avg Historical Value", color="#4c72b0")
    ax.barh(
        y_pos,
        seg_ordered["avg_predicted_future_clv"],
        left=seg_ordered["avg_historical_customer_value"],
        label=f"Avg Predicted Future CLV ({horizon_days}d)",
        color="#dd8452",
    )
    ax.set_yticks(y_pos, seg_ordered["segment_label"])
    ax.set_xlabel("Customer Value")
    ax.set_title("Historical vs Predicted Future CLV by Customer Segment")
    ax.legend()
    fig.tight_layout()
    seg_path = output_dir / "clv_by_segment.png"
    fig.savefig(seg_path, dpi=150)
    plt.close(fig)
    paths["clv_by_segment"] = seg_path

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    if matured and clv_df["actual_future_clv"].notna().all():
        actual = clv_df["actual_future_clv"].to_numpy()
        pred = clv_df["predicted_future_clv"].to_numpy()
        max_lim = float(max(np.percentile(actual, 99), np.percentile(pred, 99), 1.0))
        axes[0].scatter(actual, pred, alpha=0.45, s=22, color="#1f77b4")
        axes[0].plot([0, max_lim], [0, max_lim], linestyle="--", color="#d62728", label="Perfect Forecast (y=x)")
        axes[0].set_xlim(0, max_lim * 1.05)
        axes[0].set_ylim(0, max_lim * 1.05)
        axes[0].set_xlabel("Actual Future Value")
        axes[0].set_ylabel("Predicted Future CLV")
        axes[0].set_title(f"Actual vs Predicted Future CLV ({best_model_name})")
        axes[0].legend()

        residuals = actual - pred
        axes[1].hist(residuals, bins=35, color="#9467bd", edgecolor="white", alpha=0.85)
        axes[1].axvline(0.0, color="black", linestyle="--")
        axes[1].set_xlabel("Residual (Actual - Predicted)")
        axes[1].set_ylabel("Customer Count")
        axes[1].set_title("CLV Forecast Residual Distribution")
    else:
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                f"Future {horizon_days}d outcomes are not yet matured in dataset.\nForecasts shown without claiming validation.",
                ha="center",
                va="center",
            )
            ax.set_axis_off()
    fig.tight_layout()
    actual_pred_path = output_dir / "clv_actual_vs_predicted.png"
    fig.savefig(actual_pred_path, dpi=150)
    plt.close(fig)
    paths["clv_actual_vs_predicted"] = actual_pred_path

    return paths


def _build_horizon_summary(
    config: PlatformConfig,
    bgnbd_model: BGNBDModel,
    gg_model: GammaGammaModel,
    eval_df: pd.DataFrame,
    best_ml_90d_preds: np.ndarray,
    eval_max_date: pd.Timestamp,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    eval_cutoff = pd.Timestamp(eval_df["cutoff_date"].iloc[0])

    for horizon_days in config.temporal.clv_supported_horizons_days:
        horizon_months = horizon_days / 30.0
        horizon_end = eval_cutoff + pd.Timedelta(days=horizon_days)
        matured = bool(horizon_end <= eval_max_date)

        bg_purchases = bgnbd_model.predict_purchases(
            horizon_months,
            eval_df["bgnbd_repeat_frequency"].to_numpy(),
            (eval_df["bgnbd_recency_days"] / 30.0).to_numpy(),
            (eval_df["bgnbd_T_days"] / 30.0).to_numpy(),
        )
        expected_aov = gg_model.predict_expected_aov(
            eval_df["historical_frequency"].to_numpy(),
            eval_df["average_order_value"].to_numpy(),
        )
        bg_gg_pred = np.clip(bg_purchases * expected_aov, 0.0, None)
        ml_scaled_pred = np.clip(best_ml_90d_preds * (horizon_days / max(1, config.temporal.prediction_window_days)), 0.0, None)

        rows.append(
            {
                "horizon_days": horizon_days,
                "horizon_months": int(round(horizon_months)),
                "forecast_end_date": horizon_end.strftime("%Y-%m-%d"),
                "outcomes_matured_as_of_dataset_max": matured,
                "validation_claim_status": "VALIDATED" if matured else "FORECAST_ONLY_UNMATURED",
                "bgnbd_gg_total_predicted_clv": round(float(np.sum(bg_gg_pred)), 2),
                "bgnbd_gg_avg_predicted_clv": round(float(np.mean(bg_gg_pred)), 2),
                "ml_scaled_total_predicted_clv": round(float(np.sum(ml_scaled_pred)), 2),
                "ml_scaled_avg_predicted_clv": round(float(np.mean(ml_scaled_pred)), 2),
            }
        )
    return pd.DataFrame(rows)


def run_clv_forecasting_pipeline(
    config: PlatformConfig,
    all_cohorts_features_df: Optional[pd.DataFrame] = None,
    segmented_customers_df: Optional[pd.DataFrame] = None,
    dataset_max_date: Optional[pd.Timestamp] = None,
    save_outputs: bool = True,
) -> CLVForecastingResult:
    """Train BG/NBD + Gamma-Gamma and ML CLV models on matured cohorts and forecast customer value."""
    ensure_project_directories()
    if all_cohorts_features_df is None:
        _, all_cohorts_features_df, _ = run_feature_engineering_pipeline(config, save_outputs=False)

    horizon_days = int(config.temporal.clv_forecast_horizon_days)
    horizon_months = horizon_days / 30.0

    matured_train_df = all_cohorts_features_df[
        (all_cohorts_features_df["cohort_role"] == "train")
        & (all_cohorts_features_df["clv_outcome_matured"].fillna(False))
    ].copy()
    matured_val_df = all_cohorts_features_df[
        (all_cohorts_features_df["cohort_role"] == "validation")
        & (all_cohorts_features_df["clv_outcome_matured"].fillna(False))
    ].copy()
    eval_df = all_cohorts_features_df[all_cohorts_features_df["cohort_role"] == "eval"].copy()

    if eval_df.empty:
        raise ValueError("Evaluation cohort is empty.")

    if dataset_max_date is None:
        max_pred_end = pd.to_datetime(eval_df["cutoff_date"]).max() + pd.Timedelta(
            days=config.temporal.prediction_window_days
        )
        dataset_max_date = max_pred_end

    eval_cutoff = pd.to_datetime(eval_df["cutoff_date"]).max()
    eval_matured = bool(
        eval_df["clv_outcome_matured"].fillna(False).all()
        and (eval_cutoff + pd.Timedelta(days=horizon_days) <= dataset_max_date)
    )

    ref_df = all_cohorts_features_df[all_cohorts_features_df["cohort_role"] == "train"].copy()
    gamma_gamma_check = check_gamma_gamma_independence_assumption(ref_df)

    bgnbd_model = BGNBDModel(penalizer_coef=0.01).fit(
        ref_df["bgnbd_repeat_frequency"].to_numpy(),
        (ref_df["bgnbd_recency_days"] / 30.0).to_numpy(),
        (ref_df["bgnbd_T_days"] / 30.0).to_numpy(),
    )
    gg_model = GammaGammaModel(penalizer_coef=0.01).fit(
        ref_df["historical_frequency"].to_numpy(),
        ref_df["average_order_value"].to_numpy(),
    )

    eval_bg_purchases = bgnbd_model.predict_purchases(
        horizon_months,
        eval_df["bgnbd_repeat_frequency"].to_numpy(),
        (eval_df["bgnbd_recency_days"] / 30.0).to_numpy(),
        (eval_df["bgnbd_T_days"] / 30.0).to_numpy(),
    )
    eval_expected_aov = gg_model.predict_expected_aov(
        eval_df["historical_frequency"].to_numpy(),
        eval_df["average_order_value"].to_numpy(),
    )
    eval_bg_gg_preds = np.clip(eval_bg_purchases * eval_expected_aov, 0.0, None)

    numerical_cols, categorical_cols = get_model_feature_columns(ref_df)
    feature_cols = numerical_cols + categorical_cols

    ml_models: Dict[str, Pipeline] = {}
    eval_predictions_by_model: Dict[str, np.ndarray] = {"BG/NBD + Gamma-Gamma": eval_bg_gg_preds}
    comparison_rows: List[Dict[str, object]] = []

    val_bg_gg_preds = None
    y_val = None
    if not matured_val_df.empty:
        val_bg_purchases = bgnbd_model.predict_purchases(
            horizon_months,
            matured_val_df["bgnbd_repeat_frequency"].to_numpy(),
            (matured_val_df["bgnbd_recency_days"] / 30.0).to_numpy(),
            (matured_val_df["bgnbd_T_days"] / 30.0).to_numpy(),
        )
        val_expected_aov = gg_model.predict_expected_aov(
            matured_val_df["historical_frequency"].to_numpy(),
            matured_val_df["average_order_value"].to_numpy(),
        )
        val_bg_gg_preds = np.clip(val_bg_purchases * val_expected_aov, 0.0, None)
        y_val = matured_val_df["future_monetary_value"].to_numpy()

    y_eval_actual = (
        eval_df["future_monetary_value"].to_numpy()
        if eval_matured and "future_monetary_value" in eval_df.columns
        else None
    )

    bg_val_metrics = _compute_regression_metrics("BG/NBD + Gamma-Gamma", y_val, val_bg_gg_preds, matured=val_bg_gg_preds is not None) if val_bg_gg_preds is not None else {"rmse": np.nan, "mae": np.nan, "r2": np.nan}
    bg_eval_metrics = _compute_regression_metrics("BG/NBD + Gamma-Gamma", y_eval_actual, eval_bg_gg_preds, matured=eval_matured)
    bg_eval_metrics["validation_rmse"] = bg_val_metrics.get("rmse", np.nan)
    bg_eval_metrics["validation_mae"] = bg_val_metrics.get("mae", np.nan)
    bg_eval_metrics["validation_r2"] = bg_val_metrics.get("r2", np.nan)
    comparison_rows.append(bg_eval_metrics)

    candidate_regressors: Dict[str, object] = {
        "Ridge Regression": Ridge(alpha=10.0, random_state=config.random_seed),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=config.random_seed,
        ),
    }
    if HAS_XGBOOST and XGBRegressor is not None:
        candidate_regressors["XGBoost Regressor"] = XGBRegressor(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=config.random_seed,
            n_jobs=-1,
        )

    if not matured_train_df.empty:
        train_horizon_days = int(matured_train_df["clv_horizon_days"].iloc[0]) if "clv_horizon_days" in matured_train_df.columns else horizon_days
        horizon_scale = float(horizon_days) / max(1, train_horizon_days)
        X_train = matured_train_df[feature_cols]
        y_train = matured_train_df["future_monetary_value"].to_numpy()
        X_eval = eval_df[feature_cols]

        for reg_name, regressor in candidate_regressors.items():
            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
                    ("regressor", regressor),
                ]
            )
            pipe.fit(X_train, y_train)
            ml_models[reg_name] = pipe

            eval_pred = np.clip(pipe.predict(X_eval) * horizon_scale, 0.0, None)
            eval_predictions_by_model[reg_name] = eval_pred

            val_metrics_dict: Dict[str, object] = {"rmse": np.nan, "mae": np.nan, "r2": np.nan}
            if not matured_val_df.empty and y_val is not None and train_horizon_days == horizon_days:
                val_pred = np.clip(pipe.predict(matured_val_df[feature_cols]), 0.0, None)
                val_metrics_dict = _compute_regression_metrics(reg_name, y_val, val_pred, matured=True)

            eval_metrics_dict = _compute_regression_metrics(reg_name, y_eval_actual, eval_pred, matured=eval_matured)
            eval_metrics_dict["validation_rmse"] = val_metrics_dict.get("rmse", np.nan)
            eval_metrics_dict["validation_mae"] = val_metrics_dict.get("mae", np.nan)
            eval_metrics_dict["validation_r2"] = val_metrics_dict.get("r2", np.nan)
            comparison_rows.append(eval_metrics_dict)

    model_comparison_df = pd.DataFrame(comparison_rows)
    if model_comparison_df["validation_rmse"].notna().any():
        model_comparison_df = model_comparison_df.sort_values("validation_rmse", ascending=True).reset_index(drop=True)
    best_model_name = str(model_comparison_df.iloc[0]["model"])
    best_eval_preds = eval_predictions_by_model[best_model_name]

    clv_predictions_df = eval_df[
        [
            "customer_id",
            "cohort_name",
            "cutoff_date",
            "recency_days",
            "frequency",
            "monetary_value",
            "average_order_value",
            "historical_total_value",
            "rfm_score",
            "engagement_score",
            "churn_target",
        ]
    ].copy()
    clv_predictions_df = clv_predictions_df.rename(columns={"historical_total_value": "historical_customer_value"})

    if segmented_customers_df is not None and "segment_label" in segmented_customers_df.columns:
        clv_predictions_df = clv_predictions_df.merge(
            segmented_customers_df[["customer_id", "segment_label"]],
            on="customer_id",
            how="left",
        )
    else:
        clv_predictions_df["segment_label"] = "Unsegmented"

    clv_predictions_df["segment_label"] = clv_predictions_df["segment_label"].fillna("Unsegmented")
    clv_predictions_df["bgnbd_predicted_purchases"] = np.round(eval_bg_purchases, 3)
    clv_predictions_df["gamma_gamma_expected_aov"] = np.round(eval_expected_aov, 2)
    clv_predictions_df["bgnbd_gg_future_clv"] = np.round(eval_bg_gg_preds, 2)
    clv_predictions_df["predicted_future_clv"] = np.round(best_eval_preds, 2)
    clv_predictions_df["total_expected_clv"] = np.round(
        clv_predictions_df["historical_customer_value"] + clv_predictions_df["predicted_future_clv"], 2
    )
    clv_predictions_df["actual_future_clv"] = (
        np.round(y_eval_actual, 2) if eval_matured and y_eval_actual is not None else np.nan
    )
    clv_predictions_df["best_clv_model"] = best_model_name
    clv_predictions_df["clv_horizon_days"] = horizon_days
    clv_predictions_df["clv_validation_status"] = (
        "VALIDATED_ON_MATURED_OUTCOMES" if eval_matured else "UNMATURED_HORIZON_NOT_VALIDATED"
    )

    clv_by_segment_df = (
        clv_predictions_df.groupby("segment_label", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            avg_historical_customer_value=("historical_customer_value", "mean"),
            avg_predicted_future_clv=("predicted_future_clv", "mean"),
            avg_total_expected_clv=("total_expected_clv", "mean"),
            total_predicted_future_clv=("predicted_future_clv", "sum"),
            total_expected_clv=("total_expected_clv", "sum"),
            avg_actual_future_clv=("actual_future_clv", "mean"),
        )
        .sort_values("avg_total_expected_clv", ascending=False)
        .reset_index(drop=True)
    )
    for col in (
        "avg_historical_customer_value",
        "avg_predicted_future_clv",
        "avg_total_expected_clv",
        "total_predicted_future_clv",
        "total_expected_clv",
        "avg_actual_future_clv",
    ):
        clv_by_segment_df[col] = clv_by_segment_df[col].round(2)

    horizon_summary_df = _build_horizon_summary(
        config,
        bgnbd_model,
        gg_model,
        eval_df,
        best_eval_preds,
        dataset_max_date,
    )

    validation_status = (
        "VALIDATED_ON_MATURED_OUTCOMES" if eval_matured else "UNMATURED_HORIZON_NOT_VALIDATED"
    )

    visualization_paths: Dict[str, Path] = {}
    model_paths: Dict[str, Path] = {}
    report_paths: Dict[str, Path] = {}

    if save_outputs:
        visualization_paths = _generate_clv_visualizations(
            clv_predictions_df,
            clv_by_segment_df,
            eval_matured,
            best_model_name,
            horizon_days,
            VISUALIZATIONS_DIR,
        )

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        clv_bundle_path = MODELS_DIR / "clv_models_bundle.joblib"
        joblib.dump(
            {
                "best_model_name": best_model_name,
                "horizon_days": horizon_days,
                "bgnbd_model": bgnbd_model,
                "gamma_gamma_model": gg_model,
                "ml_models": ml_models,
            },
            clv_bundle_path,
        )
        model_paths = {"clv_models_bundle": clv_bundle_path}

        comp_csv = REPORTS_DIR / "clv_model_comparison.csv"
        preds_csv = REPORTS_DIR / "clv_forecasts.csv"
        seg_csv = REPORTS_DIR / "clv_by_segment.csv"
        horizon_csv = REPORTS_DIR / "clv_horizon_summary.csv"

        model_comparison_df.to_csv(comp_csv, index=False)
        clv_predictions_df.to_csv(preds_csv, index=False)
        clv_by_segment_df.to_csv(seg_csv, index=False)
        horizon_summary_df.to_csv(horizon_csv, index=False)

        report_paths = {
            "clv_model_comparison_csv": comp_csv,
            "clv_forecasts_csv": preds_csv,
            "clv_by_segment_csv": seg_csv,
            "clv_horizon_summary_csv": horizon_csv,
        }

    return CLVForecastingResult(
        best_model_name=best_model_name,
        forecast_horizon_days=horizon_days,
        eval_outcomes_matured=eval_matured,
        validation_status=validation_status,
        gamma_gamma_assumption=gamma_gamma_check,
        model_comparison_df=model_comparison_df,
        clv_predictions_df=clv_predictions_df,
        clv_by_segment_df=clv_by_segment_df,
        horizon_summary_df=horizon_summary_df,
        visualization_paths=visualization_paths,
        model_paths=model_paths,
        report_paths=report_paths,
    )


if __name__ == "__main__":
    from config import get_default_config

    cfg = get_default_config("synthetic")
    seg_assignments = pd.read_csv(REPORTS_DIR / "customer_segmentation_assignments.csv")
    all_cohorts_df = pd.read_parquet(cfg.sqlite_db_path.parent / "customer_features_all_cohorts.parquet")
    res = run_clv_forecasting_pipeline(
        cfg,
        all_cohorts_features_df=all_cohorts_df,
        segmented_customers_df=seg_assignments,
        save_outputs=True,
    )
    print(f"Best CLV Model: {res.best_model_name} | Status: {res.validation_status}")
    print("Gamma-Gamma Assumption Check:", res.gamma_gamma_assumption)
    print("\n--- CLV MODEL COMPARISON ---")
    print(res.model_comparison_df.to_string(index=False))
    print("\n--- CLV BY SEGMENT ---")
    print(res.clv_by_segment_df.to_string(index=False))
    print("\n--- CONFIGURABLE HORIZONS (3 / 6 / 12 MONTHS) ---")
    print(res.horizon_summary_df.to_string(index=False))
