import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import MODELS_DIR, REPORTS_DIR, VISUALIZATIONS_DIR, PlatformConfig, ensure_project_directories
from modules.feature_engineering import get_model_feature_columns, run_feature_engineering_pipeline

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    LGBMClassifier = None
    HAS_LIGHTGBM = False


@dataclass
class ChurnModelingResult:
    """Container holding trained churn models, metrics, calibration data, and eval predictions."""

    best_model_name: str
    best_threshold: float
    best_pipeline: Pipeline
    all_pipelines: Dict[str, Pipeline]
    validation_metrics_df: pd.DataFrame
    eval_metrics_df: pd.DataFrame
    eval_predictions_df: pd.DataFrame
    confusion_matrices: Dict[str, np.ndarray]
    classification_reports: Dict[str, Dict[str, object]]
    calibration_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    visualization_paths: Dict[str, Path]
    model_paths: Dict[str, Path]
    report_paths: Dict[str, Path]


def build_preprocessor(numerical_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for missing values, encoding, and scaling."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numerical_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )


def _build_candidate_estimators(positive_rate: float, random_seed: int) -> Dict[str, object]:
    use_imbalance_weight = positive_rate < 0.35
    class_weight_setting = "balanced" if use_imbalance_weight else None
    scale_pos_weight = float((1.0 - positive_rate) / max(1e-4, positive_rate)) if use_imbalance_weight else 1.0

    estimators: Dict[str, object] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500,
            class_weight=class_weight_setting,
            C=1.0,
            random_state=random_seed,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=20,
            class_weight=class_weight_setting,
            random_state=random_seed,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=10,
            class_weight=class_weight_setting,
            n_jobs=-1,
            random_state=random_seed,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=random_seed,
        ),
    }

    if HAS_XGBOOST and XGBClassifier is not None:
        estimators["XGBoost"] = XGBClassifier(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_seed,
            n_jobs=-1,
        )

    if HAS_LIGHTGBM and LGBMClassifier is not None:
        estimators["LightGBM"] = LGBMClassifier(
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            random_state=random_seed,
            verbosity=-1,
            n_jobs=-1,
        )

    return estimators


def _tune_threshold_on_validation(y_true: np.ndarray, y_prob: np.ndarray, min_recall: float = 0.65) -> float:
    candidate_thresholds = np.linspace(0.20, 0.75, 56)
    best_threshold = 0.50
    best_score = -1.0

    for thresh in candidate_thresholds:
        preds = (y_prob >= thresh).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        if rec >= min_recall and f1 > best_score:
            best_score = f1
            best_threshold = float(round(thresh, 3))

    if best_score < 0:
        for thresh in candidate_thresholds:
            preds = (y_prob >= thresh).astype(int)
            f1 = f1_score(y_true, preds, zero_division=0)
            if f1 > best_score:
                best_score = f1
                best_threshold = float(round(thresh, 3))
    return best_threshold


def _compute_classification_metrics(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    train_time: float,
    pred_time: float,
) -> Dict[str, object]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "model": model_name,
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else np.nan,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else np.nan,
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "training_time_sec": round(float(train_time), 4),
        "prediction_time_sec": round(float(pred_time), 4),
    }


def _extract_feature_importance(pipeline: Pipeline, model_name: str) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    selector = pipeline.named_steps["selector"]
    model = pipeline.named_steps["classifier"]

    feature_names = np.array(preprocessor.get_feature_names_out())
    selected_mask = selector.get_support()
    selected_names = feature_names[selected_mask]

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        return pd.DataFrame(columns=["model", "feature", "importance"])

    df_imp = pd.DataFrame(
        {
            "model": model_name,
            "feature": selected_names,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)
    return df_imp.reset_index(drop=True)


def _generate_churn_visualizations(
    y_eval: np.ndarray,
    eval_probs: Dict[str, np.ndarray],
    best_model_name: str,
    best_threshold: float,
    feature_importance_df: pd.DataFrame,
    output_dir: Path,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for model_name, probs in eval_probs.items():
        fpr, tpr, _ = roc_curve(y_eval, probs)
        roc_val = roc_auc_score(y_eval, probs)
        axes[0].plot(fpr, tpr, linewidth=1.8, label=f"{model_name} (AUC={roc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("ROC Curves — Reserved Evaluation Cohort")
    axes[0].legend(fontsize=8)

    baseline_rate = float(np.mean(y_eval))
    for model_name, probs in eval_probs.items():
        prec, rec, _ = precision_recall_curve(y_eval, probs)
        pr_val = average_precision_score(y_eval, probs)
        axes[1].plot(rec, prec, linewidth=1.8, label=f"{model_name} (PR-AUC={pr_val:.3f})")
    axes[1].axhline(baseline_rate, linestyle="--", color="gray", linewidth=1, label=f"Baseline={baseline_rate:.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curves — Reserved Evaluation Cohort")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    roc_pr_path = output_dir / "churn_roc_pr_curves.png"
    fig.savefig(roc_pr_path, dpi=150)
    plt.close(fig)
    paths["churn_roc_pr_curves"] = roc_pr_path

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", label="Perfectly calibrated")
    for model_name, probs in eval_probs.items():
        frac_pos, mean_pred = calibration_curve(y_eval, probs, n_bins=8, strategy="quantile")
        brier = brier_score_loss(y_eval, probs)
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=1.6, label=f"{model_name} (Brier={brier:.3f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction of Positives")
    ax.set_title("Probability Calibration Analysis — Evaluation Cohort")
    ax.legend(fontsize=8)
    fig.tight_layout()
    cal_path = output_dir / "churn_calibration_curve.png"
    fig.savefig(cal_path, dpi=150)
    plt.close(fig)
    paths["churn_calibration_curve"] = cal_path

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    best_probs = eval_probs[best_model_name]
    best_preds = (best_probs >= best_threshold).astype(int)
    cm = confusion_matrix(y_eval, best_preds)
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks([0, 1], ["Active (0)", "Churned (1)"])
    axes[0].set_yticks([0, 1], ["Active (0)", "Churned (1)"])
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("Actual Label")
    axes[0].set_title(f"Confusion Matrix — {best_model_name} (t={best_threshold:.2f})")
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    if not feature_importance_df.empty:
        top_imp = feature_importance_df.head(15).iloc[::-1]
        axes[1].barh(top_imp["feature"], top_imp["importance"], color="#2b6cb0")
        axes[1].set_xlabel("Importance Magnitude")
        axes[1].set_title(f"Top 15 Predictive Features — {best_model_name}")
    else:
        axes[1].text(0.5, 0.5, "Feature importance unavailable", ha="center", va="center")
        axes[1].set_axis_off()
    fig.tight_layout()
    cm_imp_path = output_dir / "churn_confusion_and_importance.png"
    fig.savefig(cm_imp_path, dpi=150)
    plt.close(fig)
    paths["churn_confusion_and_importance"] = cm_imp_path

    return paths


def run_churn_prediction_pipeline(
    config: PlatformConfig,
    all_cohorts_features_df: Optional[pd.DataFrame] = None,
    save_outputs: bool = True,
) -> ChurnModelingResult:
    """Train, compare, calibrate, and validate churn prediction models strictly on chronological splits."""
    ensure_project_directories()
    if all_cohorts_features_df is None:
        _, all_cohorts_features_df, _ = run_feature_engineering_pipeline(config, save_outputs=False)

    train_df = all_cohorts_features_df[all_cohorts_features_df["cohort_role"] == "train"].copy()
    val_df = all_cohorts_features_df[all_cohorts_features_df["cohort_role"] == "validation"].copy()
    eval_df = all_cohorts_features_df[all_cohorts_features_df["cohort_role"] == "eval"].copy()

    if train_df.empty or val_df.empty or eval_df.empty:
        raise ValueError("Chronological cohorts must include non-empty train, validation, and eval splits.")

    numerical_cols, categorical_cols = get_model_feature_columns(train_df)
    feature_cols = numerical_cols + categorical_cols

    X_train = train_df[feature_cols]
    y_train = train_df["churn_target"].astype(int).to_numpy()
    X_val = val_df[feature_cols]
    y_val = val_df["churn_target"].astype(int).to_numpy()
    X_eval = eval_df[feature_cols]
    y_eval = eval_df["churn_target"].astype(int).to_numpy()

    train_pos_rate = float(np.mean(y_train))
    estimators = _build_candidate_estimators(train_pos_rate, config.random_seed)

    all_pipelines: Dict[str, Pipeline] = {}
    val_rows: List[Dict[str, object]] = []
    eval_rows: List[Dict[str, object]] = []
    val_thresholds: Dict[str, float] = {}
    eval_probs: Dict[str, np.ndarray] = {}
    confusion_matrices: Dict[str, np.ndarray] = {}
    classification_reports: Dict[str, Dict[str, object]] = {}
    calibration_records: List[Dict[str, object]] = []

    for model_name, estimator in estimators.items():
        preprocessor = build_preprocessor(numerical_cols, categorical_cols)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("selector", VarianceThreshold(threshold=0.0)),
                ("classifier", estimator),
            ]
        )

        train_start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_elapsed = time.perf_counter() - train_start

        val_prob = pipeline.predict_proba(X_val)[:, 1]
        tuned_threshold = _tune_threshold_on_validation(y_val, val_prob, min_recall=0.65)
        val_thresholds[model_name] = tuned_threshold

        val_rows.append(
            _compute_classification_metrics(
                model_name, y_val, val_prob, tuned_threshold, train_elapsed, 0.0
            )
        )

        eval_start = time.perf_counter()
        eval_prob = pipeline.predict_proba(X_eval)[:, 1]
        eval_elapsed = time.perf_counter() - eval_start

        eval_probs[model_name] = eval_prob
        eval_pred = (eval_prob >= tuned_threshold).astype(int)
        confusion_matrices[model_name] = confusion_matrix(y_eval, eval_pred)
        classification_reports[model_name] = classification_report(
            y_eval, eval_pred, output_dict=True, zero_division=0
        )

        eval_rows.append(
            _compute_classification_metrics(
                model_name, y_eval, eval_prob, tuned_threshold, train_elapsed, eval_elapsed
            )
        )

        frac_pos, mean_pred = calibration_curve(y_eval, eval_prob, n_bins=8, strategy="quantile")
        for bin_idx, (mp, fp) in enumerate(zip(mean_pred, frac_pos), start=1):
            calibration_records.append(
                {
                    "model": model_name,
                    "bin_index": bin_idx,
                    "mean_predicted_probability": round(float(mp), 4),
                    "observed_positive_rate": round(float(fp), 4),
                }
            )

        all_pipelines[model_name] = pipeline

    validation_metrics_df = pd.DataFrame(val_rows).sort_values(
        by=["pr_auc", "recall", "roc_auc"], ascending=False
    ).reset_index(drop=True)
    eval_metrics_df = pd.DataFrame(eval_rows).sort_values(
        by=["pr_auc", "recall", "roc_auc"], ascending=False
    ).reset_index(drop=True)

    best_model_name = str(validation_metrics_df.iloc[0]["model"])
    best_threshold = float(val_thresholds[best_model_name])
    best_pipeline = all_pipelines[best_model_name]

    feature_importance_df = _extract_feature_importance(best_pipeline, best_model_name)

    best_eval_prob = eval_probs[best_model_name]
    best_eval_pred = (best_eval_prob >= best_threshold).astype(int)

    eval_predictions_df = eval_df[
        [
            "customer_id",
            "cohort_name",
            "cutoff_date",
            "recency_days",
            "frequency",
            "monetary_value",
            "rfm_score",
            "engagement_score",
            "customer_tenure_days",
            "acquisition_cohort",
            "churn_target",
        ]
    ].copy()
    eval_predictions_df["best_model"] = best_model_name
    eval_predictions_df["decision_threshold"] = best_threshold
    eval_predictions_df["predicted_churn_probability"] = np.round(best_eval_prob, 4)
    eval_predictions_df["predicted_churn_class"] = best_eval_pred
    eval_predictions_df["risk_tier"] = pd.cut(
        eval_predictions_df["predicted_churn_probability"],
        bins=[-0.01, 0.30, 0.60, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    ).astype(str)

    calibration_df = pd.DataFrame(calibration_records)

    visualization_paths: Dict[str, Path] = {}
    model_paths: Dict[str, Path] = {}
    report_paths: Dict[str, Path] = {}

    if save_outputs:
        visualization_paths = _generate_churn_visualizations(
            y_eval,
            eval_probs,
            best_model_name,
            best_threshold,
            feature_importance_df,
            VISUALIZATIONS_DIR,
        )

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        best_model_path = MODELS_DIR / "best_churn_model.joblib"
        bundle_path = MODELS_DIR / "churn_models_bundle.joblib"
        joblib.dump({"model_name": best_model_name, "threshold": best_threshold, "pipeline": best_pipeline}, best_model_path)
        joblib.dump({"pipelines": all_pipelines, "thresholds": val_thresholds, "feature_columns": feature_cols}, bundle_path)
        model_paths = {"best_churn_model": best_model_path, "churn_models_bundle": bundle_path}

        val_csv = REPORTS_DIR / "churn_validation_metrics.csv"
        eval_csv = REPORTS_DIR / "churn_model_comparison.csv"
        preds_csv = REPORTS_DIR / "churn_predictions.csv"
        cal_csv = REPORTS_DIR / "churn_calibration_analysis.csv"
        imp_csv = REPORTS_DIR / "churn_feature_importance.csv"

        validation_metrics_df.to_csv(val_csv, index=False)
        eval_metrics_df.to_csv(eval_csv, index=False)
        eval_predictions_df.to_csv(preds_csv, index=False)
        calibration_df.to_csv(cal_csv, index=False)
        feature_importance_df.to_csv(imp_csv, index=False)

        report_paths = {
            "churn_validation_metrics_csv": val_csv,
            "churn_model_comparison_csv": eval_csv,
            "churn_predictions_csv": preds_csv,
            "churn_calibration_csv": cal_csv,
            "churn_feature_importance_csv": imp_csv,
        }

    return ChurnModelingResult(
        best_model_name=best_model_name,
        best_threshold=best_threshold,
        best_pipeline=best_pipeline,
        all_pipelines=all_pipelines,
        validation_metrics_df=validation_metrics_df,
        eval_metrics_df=eval_metrics_df,
        eval_predictions_df=eval_predictions_df,
        confusion_matrices=confusion_matrices,
        classification_reports=classification_reports,
        calibration_df=calibration_df,
        feature_importance_df=feature_importance_df,
        visualization_paths=visualization_paths,
        model_paths=model_paths,
        report_paths=report_paths,
    )


if __name__ == "__main__":
    from config import get_default_config

    res = run_churn_prediction_pipeline(get_default_config("synthetic"), save_outputs=True)
    print(f"Selected Best Model (via Validation PR-AUC): {res.best_model_name} (threshold={res.best_threshold})")
    print("\n--- VALIDATION COHORT METRICS ---")
    print(res.validation_metrics_df.to_string(index=False))
    print("\n--- RESERVED FINAL EVALUATION COHORT METRICS ---")
    print(res.eval_metrics_df.to_string(index=False))
    print("\n--- BEST MODEL CONFUSION MATRIX (EVAL) ---")
    print(res.confusion_matrices[res.best_model_name])
