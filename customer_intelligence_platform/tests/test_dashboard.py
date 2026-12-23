from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import PROJECT_ROOT
from dashboard.helpers import load_dashboard_data


def test_dashboard_data_loader_finds_generated_reports() -> None:
    """Verify dashboard loader reads generated master, model, and inventory tables."""
    data = load_dashboard_data()
    assert data["data_origin"] == "SYNTHETIC_SAMPLE"
    assert not data["customer_master"].empty
    assert not data["inventory_summary"].empty
    assert not data["churn_predictions"].empty
    assert not data["segmentation_summary"].empty
    assert not data["clv_forecasts"].empty
    assert not data["temporal_calendar_metrics"].empty


def test_all_six_streamlit_pages_render_without_exception() -> None:
    """Navigate through every dashboard page in Streamlit AppTest and verify zero runtime errors."""
    app_path = str(Path(PROJECT_ROOT) / "app.py")
    pages = [
        "Executive Overview",
        "Data Inventory",
        "Customer Churn Analysis",
        "Customer Segmentation",
        "CLV Forecasting",
        "Temporal Validation",
    ]
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    for page_name in pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception
        assert len(at.header) >= 1
