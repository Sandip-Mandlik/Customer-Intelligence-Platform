from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from config import MODELS_DIR, REPORTS_DIR, VISUALIZATIONS_DIR, PlatformConfig, ensure_project_directories
from modules.feature_engineering import run_feature_engineering_pipeline


SEGMENTATION_FEATURES = [
    "recency_days",
    "frequency",
    "monetary_value",
    "average_order_value",
    "engagement_score",
    "total_website_visits",
    "total_app_sessions",
    "support_ticket_frequency",
    "customer_tenure_days",
    "discount_usage_rate",
]

SKEWED_NON_NEGATIVE_FEATURES = {
    "recency_days",
    "frequency",
    "monetary_value",
    "average_order_value",
    "total_website_visits",
    "total_app_sessions",
    "support_ticket_frequency",
}


@dataclass
class CustomerSegmentationResult:
    """Container holding segmentation models, k-evaluation, cluster summaries, and visual paths."""

    selected_k: int
    silhouette_score_value: float
    feature_columns: List[str]
    preprocessor: Pipeline
    kmeans_model: KMeans
    pca_model: PCA
    cluster_label_map: Dict[int, str]
    k_evaluation_df: pd.DataFrame
    cluster_summary_df: pd.DataFrame
    segmented_customers_df: pd.DataFrame
    visualization_paths: Dict[str, Path]
    model_paths: Dict[str, Path]
    report_paths: Dict[str, Path]


def _log_transform_skewed(X: np.ndarray, skewed_indices: Tuple[int, ...]) -> np.ndarray:
    transformed = np.array(X, dtype=float, copy=True)
    for idx in skewed_indices:
        transformed[:, idx] = np.log1p(np.clip(transformed[:, idx], 0.0, None))
    return transformed


def _assign_business_segment_labels(
    cluster_stats: pd.DataFrame,
    overall_medians: pd.Series,
) -> Dict[int, str]:
    available_labels = [
        "High Value Customers",
        "Loyal Customers",
        "Potential Loyalists",
        "New Customers",
        "At-Risk Customers",
        "Customers Needing Attention",
        "Low Engagement Customers",
    ]
    used_labels = set()
    mapping: Dict[int, str] = {}

    med_rec = max(1.0, float(overall_medians["recency_days"]))
    med_freq = max(1.0, float(overall_medians["frequency"]))
    med_mon = max(1.0, float(overall_medians["monetary_value"]))
    med_eng = max(1.0, float(overall_medians["engagement_score"]))
    med_tenure = max(1.0, float(overall_medians["customer_tenure_days"]))

    ranked_clusters = cluster_stats.sort_values("avg_monetary_value", ascending=False)
    for _, row in ranked_clusters.iterrows():
        cid = int(row["cluster_id"])
        rec = float(row["avg_recency_days"])
        freq = float(row["avg_frequency"])
        mon = float(row["avg_monetary_value"])
        eng = float(row["avg_engagement_score"])
        tenure = float(row["avg_tenure_days"])

        if mon >= 1.5 * med_mon and freq >= 1.25 * med_freq and rec <= med_rec and "High Value Customers" not in used_labels:
            label = "High Value Customers"
        elif mon >= 0.85 * med_mon and freq >= 0.90 * med_freq and eng >= 0.90 * med_eng and "Loyal Customers" not in used_labels:
            label = "Loyal Customers"
        elif tenure <= 0.70 * med_tenure and freq >= 0.40 * med_freq and rec <= 1.50 * med_rec and "New Customers" not in used_labels:
            label = "New Customers"
        elif rec >= 2.20 * med_rec and freq < 0.35 * med_freq and "At-Risk Customers" not in used_labels:
            label = "At-Risk Customers"
        elif eng < 0.85 * med_eng and freq < 0.75 * med_freq and "Low Engagement Customers" not in used_labels:
            label = "Low Engagement Customers"
        elif mon >= 0.70 * med_mon and rec <= 1.50 * med_rec and "Potential Loyalists" not in used_labels:
            label = "Potential Loyalists"
        elif "Customers Needing Attention" not in used_labels:
            label = "Customers Needing Attention"
        else:
            remaining = [cand for cand in available_labels if cand not in used_labels]
            label = remaining[0] if remaining else f"Segment {cid + 1}"

        used_labels.add(label)
        mapping[cid] = label

    return mapping


def _generate_segmentation_visualizations(
    k_eval_df: pd.DataFrame,
    selected_k: int,
    segmented_df: pd.DataFrame,
    cluster_summary_df: pd.DataFrame,
    pca_explained_variance: np.ndarray,
    output_dir: Path,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    paths: Dict[str, Path] = {}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(k_eval_df["k"], k_eval_df["inertia"], marker="o", color="#1f77b4", linewidth=2)
    axes[0].axvline(selected_k, color="#d62728", linestyle="--", label=f"Selected k={selected_k}")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (Within-Cluster SSE)")
    axes[0].set_title("Elbow Method for K-Means Clustering")
    axes[0].legend()

    axes[1].plot(k_eval_df["k"], k_eval_df["silhouette_score"], marker="s", color="#2ca02c", linewidth=2)
    axes[1].axvline(selected_k, color="#d62728", linestyle="--", label=f"Selected k={selected_k}")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Score by Number of Clusters")
    axes[1].legend()
    fig.tight_layout()
    elbow_path = output_dir / "segmentation_elbow_silhouette.png"
    fig.savefig(elbow_path, dpi=150)
    plt.close(fig)
    paths["segmentation_elbow_silhouette"] = elbow_path

    fig, ax = plt.subplots(figsize=(10, 6.5))
    sns.scatterplot(
        data=segmented_df,
        x="pca_1",
        y="pca_2",
        hue="segment_label",
        palette="Set2",
        alpha=0.75,
        s=48,
        ax=ax,
    )
    centroids_pca = segmented_df.groupby("segment_label")[["pca_1", "pca_2"]].mean()
    ax.scatter(
        centroids_pca["pca_1"],
        centroids_pca["pca_2"],
        marker="X",
        s=180,
        c="black",
        edgecolor="white",
        linewidth=1.2,
        label="Cluster Centroids",
        zorder=5,
    )
    var1 = 100.0 * float(pca_explained_variance[0])
    var2 = 100.0 * float(pca_explained_variance[1])
    ax.set_xlabel(f"PCA Component 1 ({var1:.1f}% variance)")
    ax.set_ylabel(f"PCA Component 2 ({var2:.1f}% variance)")
    ax.set_title(f"Customer Segmentation in 2D PCA Space (k={selected_k})")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    pca_path = output_dir / "segmentation_pca_clusters.png"
    fig.savefig(pca_path, dpi=150)
    plt.close(fig)
    paths["segmentation_pca_clusters"] = pca_path

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    ordered = cluster_summary_df.sort_values("avg_monetary_value", ascending=False)
    metrics_specs = [
        ("avg_monetary_value", "Average Monetary Value", "#1f77b4", axes[0, 0]),
        ("avg_recency_days", "Average Recency (Days)", "#d62728", axes[0, 1]),
        ("avg_frequency", "Average Frequency (Orders)", "#2ca02c", axes[1, 0]),
        ("avg_engagement_score", "Average Engagement Score", "#9467bd", axes[1, 1]),
    ]
    for col, title, color, axis in metrics_specs:
        axis.barh(ordered["segment_label"], ordered[col], color=color)
        axis.set_title(title)
        axis.invert_yaxis()
    fig.suptitle("Customer Segment RFM and Engagement Comparison", fontsize=13)
    fig.tight_layout()
    profile_path = output_dir / "segmentation_profile_comparison.png"
    fig.savefig(profile_path, dpi=150)
    plt.close(fig)
    paths["segmentation_profile_comparison"] = profile_path

    return paths


def run_customer_segmentation_pipeline(
    config: PlatformConfig,
    all_cohorts_features_df: Optional[pd.DataFrame] = None,
    save_outputs: bool = True,
) -> CustomerSegmentationResult:
    """Fit K-Means segmentation on training pre-cutoff RFM/engagement features and segment evaluation customers."""
    ensure_project_directories()
    if all_cohorts_features_df is None:
        _, all_cohorts_features_df, _ = run_feature_engineering_pipeline(config, save_outputs=False)

    train_ref_df = all_cohorts_features_df[
        all_cohorts_features_df["cohort_role"].isin(["train", "validation"])
    ].copy()
    eval_df = all_cohorts_features_df[all_cohorts_features_df["cohort_role"] == "eval"].copy()

    if train_ref_df.empty or eval_df.empty:
        raise ValueError("Segmentation requires non-empty reference and eval cohorts.")

    feature_cols = [col for col in SEGMENTATION_FEATURES if col in eval_df.columns]
    skewed_indices = tuple(
        idx for idx, col in enumerate(feature_cols) if col in SKEWED_NON_NEGATIVE_FEATURES
    )

    preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("log_transform", FunctionTransformer(_log_transform_skewed, kw_args={"skewed_indices": skewed_indices})),
            ("scaler", StandardScaler()),
        ]
    )

    X_ref = preprocessor.fit_transform(train_ref_df[feature_cols])
    X_eval = preprocessor.transform(eval_df[feature_cols])

    k_eval_rows: List[Dict[str, object]] = []
    candidate_models: Dict[int, KMeans] = {}
    for k in config.n_clusters_candidates:
        km = KMeans(n_clusters=int(k), n_init=20, random_state=config.random_seed)
        ref_labels = km.fit_predict(X_ref)
        eval_labels = km.predict(X_eval)
        sil_eval = float(silhouette_score(X_eval, eval_labels))
        ch_eval = float(calinski_harabasz_score(X_eval, eval_labels))
        k_eval_rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil_eval, 4),
                "calinski_harabasz_score": round(ch_eval, 2),
                "train_silhouette_score": round(float(silhouette_score(X_ref, ref_labels, sample_size=min(2000, len(X_ref)), random_state=config.random_seed)), 4),
            }
        )
        candidate_models[int(k)] = km

    k_evaluation_df = pd.DataFrame(k_eval_rows)

    if config.default_n_clusters is not None and config.default_n_clusters in candidate_models:
        selected_k = int(config.default_n_clusters)
    else:
        meaningful_k = k_evaluation_df[k_evaluation_df["k"] >= 4]
        if meaningful_k.empty:
            meaningful_k = k_evaluation_df
        selected_k = int(meaningful_k.sort_values("train_silhouette_score", ascending=False).iloc[0]["k"])

    k_evaluation_df["selected"] = k_evaluation_df["k"] == selected_k
    selected_kmeans = candidate_models[selected_k]
    selected_silhouette = float(
        k_evaluation_df.loc[k_evaluation_df["k"] == selected_k, "silhouette_score"].iloc[0]
    )

    pca_model = PCA(n_components=2, random_state=config.random_seed)
    pca_model.fit(X_ref)
    eval_pca = pca_model.transform(X_eval)
    eval_clusters = selected_kmeans.predict(X_eval)

    segmented_df = eval_df[
        [
            "customer_id",
            "cohort_name",
            "cutoff_date",
            "recency_days",
            "frequency",
            "monetary_value",
            "average_order_value",
            "rfm_score",
            "engagement_score",
            "total_website_visits",
            "total_app_sessions",
            "support_ticket_frequency",
            "customer_tenure_days",
            "discount_usage_rate",
            "historical_total_value",
            "churn_target",
        ]
    ].copy()
    segmented_df["cluster_id"] = eval_clusters
    segmented_df["pca_1"] = np.round(eval_pca[:, 0], 4)
    segmented_df["pca_2"] = np.round(eval_pca[:, 1], 4)

    raw_cluster_stats = (
        segmented_df.groupby("cluster_id", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary_value=("monetary_value", "mean"),
            avg_engagement_score=("engagement_score", "mean"),
            avg_tenure_days=("customer_tenure_days", "mean"),
            avg_support_ticket_freq=("support_ticket_frequency", "mean"),
            avg_historical_value=("historical_total_value", "mean"),
            total_segment_revenue=("monetary_value", "sum"),
            observed_churn_rate=("churn_target", "mean"),
        )
    )

    overall_medians = eval_df[
        ["recency_days", "frequency", "monetary_value", "engagement_score", "customer_tenure_days"]
    ].median()
    cluster_label_map = _assign_business_segment_labels(raw_cluster_stats, overall_medians)

    segmented_df["segment_label"] = segmented_df["cluster_id"].map(cluster_label_map)
    raw_cluster_stats["segment_label"] = raw_cluster_stats["cluster_id"].map(cluster_label_map)
    raw_cluster_stats["customer_pct"] = (
        100.0 * raw_cluster_stats["customer_count"] / max(1, len(segmented_df))
    ).round(2)

    numeric_round_cols = [
        "avg_recency_days",
        "avg_frequency",
        "avg_monetary_value",
        "avg_engagement_score",
        "avg_tenure_days",
        "avg_support_ticket_freq",
        "avg_historical_value",
        "total_segment_revenue",
        "observed_churn_rate",
    ]
    for col in numeric_round_cols:
        raw_cluster_stats[col] = raw_cluster_stats[col].round(3 if col == "observed_churn_rate" else 2)

    cluster_summary_df = (
        raw_cluster_stats[
            [
                "cluster_id",
                "segment_label",
                "customer_count",
                "customer_pct",
                "avg_recency_days",
                "avg_frequency",
                "avg_monetary_value",
                "avg_engagement_score",
                "avg_tenure_days",
                "avg_support_ticket_freq",
                "avg_historical_value",
                "total_segment_revenue",
                "observed_churn_rate",
            ]
        ]
        .sort_values("avg_monetary_value", ascending=False)
        .reset_index(drop=True)
    )

    visualization_paths: Dict[str, Path] = {}
    model_paths: Dict[str, Path] = {}
    report_paths: Dict[str, Path] = {}

    if save_outputs:
        visualization_paths = _generate_segmentation_visualizations(
            k_evaluation_df,
            selected_k,
            segmented_df,
            cluster_summary_df,
            pca_model.explained_variance_ratio_,
            VISUALIZATIONS_DIR,
        )

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        seg_model_path = MODELS_DIR / "segmentation_pipeline.joblib"
        joblib.dump(
            {
                "selected_k": selected_k,
                "feature_columns": feature_cols,
                "preprocessor": preprocessor,
                "kmeans_model": selected_kmeans,
                "pca_model": pca_model,
                "cluster_label_map": cluster_label_map,
            },
            seg_model_path,
        )
        model_paths = {"segmentation_pipeline": seg_model_path}

        k_eval_csv = REPORTS_DIR / "segmentation_k_evaluation.csv"
        summary_csv = REPORTS_DIR / "customer_segmentation_summary.csv"
        assignments_csv = REPORTS_DIR / "customer_segmentation_assignments.csv"

        k_evaluation_df.to_csv(k_eval_csv, index=False)
        cluster_summary_df.to_csv(summary_csv, index=False)
        segmented_df.to_csv(assignments_csv, index=False)

        report_paths = {
            "segmentation_k_evaluation_csv": k_eval_csv,
            "customer_segmentation_summary_csv": summary_csv,
            "customer_segmentation_assignments_csv": assignments_csv,
        }

    return CustomerSegmentationResult(
        selected_k=selected_k,
        silhouette_score_value=selected_silhouette,
        feature_columns=feature_cols,
        preprocessor=preprocessor,
        kmeans_model=selected_kmeans,
        pca_model=pca_model,
        cluster_label_map=cluster_label_map,
        k_evaluation_df=k_evaluation_df,
        cluster_summary_df=cluster_summary_df,
        segmented_customers_df=segmented_df,
        visualization_paths=visualization_paths,
        model_paths=model_paths,
        report_paths=report_paths,
    )


if __name__ == "__main__":
    from config import get_default_config

    seg_res = run_customer_segmentation_pipeline(get_default_config("synthetic"), save_outputs=True)
    print(f"Selected k={seg_res.selected_k} (Silhouette={seg_res.silhouette_score_value})")
    print("\n--- K EVALUATION ---")
    print(seg_res.k_evaluation_df.to_string(index=False))
    print("\n--- CUSTOMER SEGMENTATION SUMMARY ---")
    print(seg_res.cluster_summary_df.to_string(index=False))
