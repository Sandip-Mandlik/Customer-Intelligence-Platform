# Customer Intelligence Platform for Churn Prediction, Segmentation, and CLV Forecasting

An end-to-end, reproducible Python Data Science and Machine Learning platform that processes multi-table customer transactions, engagement activity, and churn/subscription labels under strict chronological observation and prediction windows.

## Key Capabilities

1. **Data Inventory & Quality Audit (`modules/data_inventory.py`)**
   - Ingests CSV and Parquet datasets and maps source columns onto canonical Transaction, Engagement, and Churn schemas without fabricating missing fields.
   - Audits missing values, exact/key duplicates, invalid dates, orphan `customer_id`s, label inconsistencies, and post-churn anomalies.
   - Generates tabular quality reports and 6 diagnostic visualizations.

2. **Transparent Data Cleaning (`modules/data_cleaning.py`)**
   - Resolves invalid dates, duplicates, and orphan records while preserving missing-value audit flags and quarantining anomalous transactions (`data/processed/quarantined_transactions.csv`).
   - Persists cleaned datasets in Parquet and SQLite (`data/processed/customer_intelligence.db`).

3. **Configurable Temporal Windows (`modules/temporal_windows.py`)**
   - Enforces `Observation Window -> Feature Generation -> Prediction Window -> Outcome Verification`.
   - Supports **hybrid**, **subscription-label**, and **inactivity-based** churn definitions.
   - Enforces prediction-window maturity and logs every customer excluded due to insufficient tenure or unmatured future windows.

4. **Leak-Free Feature Engineering & RFM (`modules/feature_engineering.py`)**
   - Computes transaction, engagement decay, lifecycle, RFM (`r_score`, `f_score`, `m_score`, `rfm_score`), and BG/NBD sufficient statistics strictly from records on or before `cutoff_date`.

5. **Churn Prediction (`modules/churn_prediction.py`)**
   - Trains and compares **Logistic Regression**, **Decision Tree**, **Random Forest**, **Gradient Boosting**, **XGBoost**, and **LightGBM** using `Pipeline` and `ColumnTransformer`.
   - Performs validation-only model and decision-threshold selection, ROC/PR curve evaluation, calibration analysis, and scoring on an untouched reserved final evaluation cohort.

6. **Customer Segmentation (`modules/customer_segmentation.py`)**
   - Applies log-transformation, `StandardScaler`, Elbow analysis, Silhouette scoring, and **K-Means Clustering** with 2D PCA projection and data-driven business segment labels.

7. **CLV Forecasting (`modules/clv_forecasting.py`)**
   - Distinguishes **Historical Customer Value**, **Predicted Future CLV**, and **Total Expected CLV**.
   - Evaluates **BG/NBD + Gamma-Gamma** (including empirical frequency-AOV independence verification), **Ridge Regression**, **Gradient Boosting Regressor**, and **XGBoost Regressor** across configurable **3-, 6-, and 12-month** horizons, refusing to claim validation when future outcomes are unmatured.

8. **Chronological & Acquisition Cohort Validation (`modules/temporal_validation.py`)**
   - Performs expanding walk-forward calendar evaluation and compares **Earlier vs. Later Acquisition Cohorts** inside the reserved evaluation window.

9. **Interactive 6-Page Streamlit Dashboard (`app.py`, `dashboard/*.py`)**
   - Executive Overview, Data Inventory, Customer Churn Analysis, Customer Segmentation, CLV Forecasting, and Temporal Validation with interactive Plotly charts, filters, parameter controls, and CSV/Excel downloads.

---

## Project Structure

```text
customer_intelligence_platform/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample/
├── modules/
│   ├── synthetic_data.py
│   ├── data_inventory.py
│   ├── data_cleaning.py
│   ├── temporal_windows.py
│   ├── feature_engineering.py
│   ├── churn_prediction.py
│   ├── customer_segmentation.py
│   ├── clv_forecasting.py
│   ├── temporal_validation.py
│   └── evaluation.py
├── dashboard/
│   ├── helpers.py
│   ├── overview.py
│   ├── data_inventory.py
│   ├── churn_analysis.py
│   ├── segmentation.py
│   ├── clv_analysis.py
│   └── cohort_validation.py
├── models/
├── results/
│   ├── reports/
│   └── visualizations/
└── tests/
```

---

## Installation

```bash
cd customer_intelligence_platform
pip install -r requirements.txt
```

---

## Execution Guide

### 1. Synthetic-Data Mode (Testing & Development)
All synthetic sample datasets in `data/sample/` are explicitly marked `is_synthetic: true` (`data_origin: "SYNTHETIC_SAMPLE"`).

```bash
python -m modules.synthetic_data
```

### 2. Run the Complete End-to-End Pipeline
Runs data inventory, cleaning, temporal cohorts, feature engineering, churn prediction, segmentation, CLV forecasting, temporal validation, and exports all CSV, Excel, Parquet, SQLite, Joblib, and visualization artifacts:

```bash
python -m modules.evaluation
```

### 3. Run Individual Modules

```bash
python -m modules.data_inventory
python -m modules.data_cleaning
python -m modules.temporal_windows
python -m modules.feature_engineering
python -m modules.churn_prediction
python -m modules.customer_segmentation
python -m modules.clv_forecasting
python -m modules.temporal_validation
```

### 4. Launch the Interactive Dashboard

```bash
streamlit run app.py
```

Using real datasets: upload CSV or Parquet files directly in the dashboard sidebar (`Upload Custom CSV / Parquet Files`) or point `config.get_default_config("real")` to files inside `data/raw/`.

### 5. Run Automated Tests (Quality, Leakage & Zero-Comment Checks)

```bash
python -m pytest -v tests/
```
