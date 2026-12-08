"""About Project page: Problem Statement, Methodology, Algorithms, Team & Scope."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import PROJECT_LOGO_PATH
from src.prediction import load_metrics_report
from src.ui_theme import (
    PROJECT_META,
    apply_custom_theme,
    configure_page,
    render_college_info_section,
    render_logo,
    render_page_header,
    render_section_heading,
)

configure_page(page_title="About Project | Credit Card Fraud Detection", page_icon=":material/info:")
apply_custom_theme()
metrics_data = load_metrics_report()

render_logo(
    PROJECT_LOGO_PATH,
    width_px=240,
    align="center",
    alt_text="Credit Card Fraud Detection Project Logo",
    margin_bottom="0.25rem",
)

render_page_header(
    title="About Project",
    subtitle=f"{PROJECT_META['project_title']} — {PROJECT_META['project_type']}",
    kicker=None,
    centered=True,
)

# 1. Problem Statement & Purpose
render_section_heading("1. Problem Statement & Purpose")
col_ps, col_pur = st.columns(2)
with col_ps:
    with st.container(border=True):
        st.markdown("**Problem Statement**")
        st.write(
            "Credit card fraud datasets exhibit severe class imbalance—fraudulent transactions "
            "typically form less than 0.2% of total records. Standard models trained without "
            "imbalance awareness and evaluated on raw accuracy can reach 99.8% accuracy while "
            "failing to detect most fraud cases. At the same time, high false-positive rates "
            "cause inconvenience to legitimate cardholders."
        )
with col_pur:
    with st.container(border=True):
        st.markdown("**Purpose**")
        st.write(
            "To design, implement, and empirically compare four supervised machine learning "
            "models under reproducible imbalance-handling techniques and validation-driven "
            "threshold tuning. This project provides a clean, leak-free comparative study "
            "and a working fraud prediction application."
        )

# 2. Objectives
render_section_heading("2. Project Objectives")
st.markdown(
    """
    1. Automatically detect, validate, and inspect the transaction CSV stored in `data/` without modifying the raw file.
    2. Perform duplicate auditing, missing-value handling, and stratified Train / Validation / Test splitting (60% / 20% / 20%).
    3. Compare **Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost**.
    4. Evaluate cost-sensitive **Class Weighting** against **SMOTE oversampling** applied strictly on training data.
    5. Select decision thresholds on validation data and compare models using **Recall, Precision, F1-Score, PR-AUC, and ROC-AUC** rather than Accuracy alone.
    6. Provide interactive single transaction scoring and bulk CSV fraud prediction through Streamlit.
    """
)

# 3. Dataset
render_section_heading("3. Dataset Details")
if metrics_data:
    ds = metrics_data["dataset_info"]
    clean = metrics_data["cleaning_summary"]
    split = metrics_data["split_summary"]
    ds_rows = [
        {"Attribute": "Dataset File", "Details": ds["file_name"]},
        {"Attribute": "Total Records (Raw)", "Details": f"{ds['n_rows']:,} rows × {ds['n_columns']} columns"},
        {"Attribute": "Input Features", "Details": f"{ds['n_features']} numeric features (Time, V1–V28 PCA components, Amount)"},
        {"Attribute": "Target Variable", "Details": f"`{ds['target_column']}` (0 = Legitimate, 1 = Fraud)"},
        {"Attribute": "Class Breakdown", "Details": f"Legitimate = {ds['class_counts']['0']:,} | Fraud = {ds['class_counts']['1']:,} ({ds['fraud_percentage']:.4f}%)"},
        {"Attribute": "Missing / Duplicate Audit", "Details": f"Missing values = {ds['missing_values_total']} | Duplicates removed = {clean['duplicates_removed']:,}"},
        {"Attribute": "Stratified Split (Seed 42)", "Details": f"Train = {split['train']['total']:,} | Validation = {split['validation']['total']:,} | Test = {split['test']['total']:,}"},
    ]
    st.dataframe(pd.DataFrame(ds_rows), width="stretch", hide_index=True)
else:
    st.info("Run `python train_model.py` to populate live dataset statistics from `data/`.")

# 4. Methodology & Algorithms
render_section_heading("4. Methodology & Algorithms")
meth_col, algo_col = st.columns(2)
with meth_col:
    with st.container(border=True):
        st.markdown("**Experimental Methodology**")
        st.markdown(
            """
            1. **Cleaning & Deduplication:** Remove exact duplicates prior to splitting to avoid cross-split leakage.
            2. **Leak-Free Preprocessing:** Fit median imputation and `RobustScaler` on `Time` and `Amount` strictly on the training set (plus `StandardScaler` inside Logistic Regression).
            3. **Imbalance Mitigation:** Compare Class Weighting (`balanced` / `scale_pos_weight`) vs. SMOTE applied exclusively to training samples.
            4. **Threshold Selection:** Optimize classification threshold $\\tau^*$ on the 20% validation set by maximizing validation $F_1$-score.
            5. **Evaluation:** Single-pass evaluation on the untouched 20% hold-out test set using PR-AUC, Recall, Precision, F1-Score, ROC-AUC, and Confusion Matrices.
            """
        )

with algo_col:
    with st.container(border=True):
        st.markdown("**Algorithms Compared**")
        st.markdown(
            """
            - **Logistic Regression:** Linear probabilistic baseline using `StandardScaler` and `class_weight="balanced"` (or SMOTE).
            - **Decision Tree:** Interpretable non-linear rule splits with bounded depth (`max_depth=8`) to prevent overfitting.
            - **Random Forest:** Bagged ensemble of 120 decision trees using `balanced_subsample` weighting to reduce variance.
            - **XGBoost:** Histogram-based gradient boosted trees optimized for PR-AUC (`eval_metric="aucpr"`) with `scale_pos_weight`.
            """
        )

# 5. Technology Stack
render_section_heading("5. Technology Stack")
tech_rows = [
    {"Category": "Language", "Tool / Library": "Python 3", "Usage": "Core ML pipeline and application logic"},
    {"Category": "Data Handling", "Tool / Library": "Pandas, NumPy", "Usage": "Dataset loading, inspection, and array transforms"},
    {"Category": "Machine Learning", "Tool / Library": "Scikit-learn, XGBoost, Imbalanced-learn", "Usage": "Preprocessing, splitting, 4 classifiers, SMOTE, metrics"},
    {"Category": "Visualization", "Tool / Library": "Plotly, Matplotlib, Seaborn", "Usage": "Interactive dashboard plots and 300-DPI report charts"},
    {"Category": "Frontend & Persistence", "Tool / Library": "Streamlit, Joblib", "Usage": "Multi-page academic web UI and serialized pipelines"},
]
st.dataframe(pd.DataFrame(tech_rows), width="stretch", hide_index=True)

# 6. University & Team Details (university logo only in institutional information section)
render_section_heading("6. University & Team Details")
render_college_info_section(show_border=True, logo_width=145)
team_cols = st.columns(2)
for idx, member in enumerate(PROJECT_META["team"]):
    with team_cols[idx % 2]:
        with st.container(border=True):
            st.markdown(f"**{member['Name']}**")
            st.caption(member["Role / Details"])

# 7. Limitations & Future Scope
render_section_heading("7. Limitations & Future Scope")
lim_col, fut_col = st.columns(2)
with lim_col:
    with st.container(border=True):
        st.markdown("**Limitations**")
        st.markdown(
            """
            - Features `V1–V28` are PCA-transformed for privacy, limiting merchant-level interpretability.
            - Models are trained offline on a static historical dataset rather than continuously adapting to concept drift.
            - F1-based threshold optimization treats false-positive friction and monetary fraud loss symmetrically.
            """
        )
with fut_col:
    with st.container(border=True):
        st.markdown("**Future Scope**")
        st.markdown(
            """
            - Cost-sensitive thresholding incorporating transaction `Amount` and investigation cost.
            - Per-transaction explainability using SHAP values for fraud analysts.
            - Unsupervised anomaly detection (Autoencoders / Isolation Forest) for zero-day fraud patterns.
            - Real-time REST / streaming inference deployment with periodic retraining pipelines.
            """
        )
