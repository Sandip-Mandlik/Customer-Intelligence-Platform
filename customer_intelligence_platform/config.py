from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = RESULTS_DIR / "reports"
VISUALIZATIONS_DIR = RESULTS_DIR / "visualizations"
SQLITE_DB_PATH = PROCESSED_DATA_DIR / "customer_intelligence.db"

RANDOM_SEED = 42


def ensure_project_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SAMPLE_DATA_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        REPORTS_DIR,
        VISUALIZATIONS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


@dataclass
class SchemaMappingConfig:
    """Canonical logical schemas and candidate column aliases for uploaded datasets."""

    transaction_fields: Tuple[str, ...] = (
        "customer_id",
        "transaction_id",
        "transaction_date",
        "product_id",
        "product_category",
        "quantity",
        "unit_price",
        "transaction_amount",
        "discount",
        "payment_method",
        "order_status",
    )
    engagement_fields: Tuple[str, ...] = (
        "customer_id",
        "engagement_date",
        "website_visits",
        "app_sessions",
        "email_interactions",
        "support_tickets",
        "support_interactions",
        "last_login_date",
        "marketing_responses",
        "engagement_score",
    )
    churn_fields: Tuple[str, ...] = (
        "customer_id",
        "churn_status",
        "churn_date",
        "last_active_date",
        "subscription_status",
        "customer_start_date",
    )
    required_keys: Dict[str, Tuple[str, ...]] = field(
        default_factory=lambda: {
            "transactions": ("customer_id", "transaction_date"),
            "engagement": ("customer_id", "engagement_date"),
            "churn": ("customer_id",),
        }
    )
    column_aliases: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "customer_id": ["customer_id", "cust_id", "client_id", "user_id", "account_id", "customerid"],
            "transaction_id": ["transaction_id", "txn_id", "order_id", "invoice_no", "invoice_id"],
            "transaction_date": ["transaction_date", "order_date", "txn_date", "purchase_date", "invoice_date"],
            "product_id": ["product_id", "sku", "item_id", "stock_code", "product_code"],
            "product_category": ["product_category", "category", "dept", "department", "item_category"],
            "quantity": ["quantity", "qty", "units", "item_qty"],
            "unit_price": ["unit_price", "price", "item_price", "unit_cost"],
            "transaction_amount": ["transaction_amount", "amount", "total_amount", "revenue", "sales", "order_total"],
            "discount": ["discount", "discount_amount", "discount_pct", "promo_discount"],
            "payment_method": ["payment_method", "pay_method", "payment_type"],
            "order_status": ["order_status", "status", "txn_status", "fulfillment_status"],
            "engagement_date": ["engagement_date", "activity_date", "event_date", "log_date", "date"],
            "website_visits": ["website_visits", "web_visits", "site_visits", "page_views"],
            "app_sessions": ["app_sessions", "mobile_sessions", "sessions", "app_opens"],
            "email_interactions": ["email_interactions", "email_clicks", "email_opens"],
            "support_tickets": ["support_tickets", "tickets", "tickets_opened", "num_tickets"],
            "support_interactions": ["support_interactions", "support_contacts", "agent_interactions"],
            "last_login_date": ["last_login_date", "last_login", "recent_login_date"],
            "marketing_responses": ["marketing_responses", "campaign_responses", "promo_responses"],
            "engagement_score": ["engagement_score", "activity_score", "health_score"],
            "churn_status": ["churn_status", "churned", "is_churned", "churn_flag", "churn"],
            "churn_date": ["churn_date", "cancellation_date", "cancel_date", "churned_at"],
            "last_active_date": ["last_active_date", "last_seen_date", "last_activity_date"],
            "subscription_status": ["subscription_status", "plan_status", "account_status", "sub_status"],
            "customer_start_date": ["customer_start_date", "signup_date", "join_date", "acquisition_date", "created_at"],
        }
    )
    custom_overrides: Dict[str, Dict[str, str]] = field(
        default_factory=lambda: {"transactions": {}, "engagement": {}, "churn": {}}
    )


@dataclass
class TemporalWindowConfig:
    """Configurable temporal parameters for observation, prediction, churn, and CLV horizons."""

    observation_window_days: int = 180
    prediction_window_days: int = 90
    churn_inactivity_threshold_days: int = 90
    dataset_cutoff_date: Optional[str] = None
    evaluation_cohort_date: Optional[str] = None
    clv_forecast_horizon_days: int = 90
    clv_supported_horizons_days: Tuple[int, ...] = (90, 180, 365)
    min_observation_tenure_days: int = 30
    churn_definition_mode: str = "hybrid"
    qualifying_order_statuses: Tuple[str, ...] = ("completed", "delivered", "shipped", "paid")


@dataclass
class SyntheticDataConfig:
    """Configuration for clearly labeled synthetic sample dataset generation."""

    n_customers: int = 2500
    start_date: str = "2023-07-01"
    end_date: str = "2025-12-31"
    random_seed: int = RANDOM_SEED
    inject_quality_issues: bool = True
    output_dir: Path = SAMPLE_DATA_DIR


@dataclass
class PlatformConfig:
    """Top-level platform configuration uniting data mode, schemas, windows, and modeling."""

    data_mode: str = "synthetic"
    business_model: str = "hybrid"
    random_seed: int = RANDOM_SEED
    transactions_path: Path = SAMPLE_DATA_DIR / "transactions.csv"
    engagement_path: Path = SAMPLE_DATA_DIR / "engagement.csv"
    churn_path: Path = SAMPLE_DATA_DIR / "churn_labels.csv"
    schema: SchemaMappingConfig = field(default_factory=SchemaMappingConfig)
    temporal: TemporalWindowConfig = field(default_factory=TemporalWindowConfig)
    synthetic: SyntheticDataConfig = field(default_factory=SyntheticDataConfig)
    n_clusters_candidates: Tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
    default_n_clusters: Optional[int] = None
    sqlite_db_path: Path = SQLITE_DB_PATH


def get_default_config(data_mode: str = "synthetic") -> PlatformConfig:
    """Return a validated default configuration for synthetic or real dataset mode."""
    ensure_project_directories()
    if data_mode == "real":
        return PlatformConfig(
            data_mode="real",
            transactions_path=RAW_DATA_DIR / "transactions.csv",
            engagement_path=RAW_DATA_DIR / "engagement.csv",
            churn_path=RAW_DATA_DIR / "churn_labels.csv",
        )
    return PlatformConfig(data_mode="synthetic")
