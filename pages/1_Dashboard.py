"""Dashboard page with dataset KPIs, class charts, model overview, and pipeline summary."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import plot_class_distribution, plot_class_donut
from src.config import MODEL_DISPLAY_NAMES, MODEL_ORDER
from src.data_loader import DatasetValidationError, load_and_inspect_dataset
from src.prediction import load_metrics_report
from src.ui_theme import (
    apply_custom_theme,
    configure_page,
    render_callout_note,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)

configure_page(page_title="Dashboard | Credit Card Fraud Detection", page_icon=":material/dashboard:")
apply_custom_theme()
metrics_data = load_metrics_report()

render_page_header(
    title="Dashboard",
    subtitle="Overview of transaction statistics, class imbalance, and trained fraud detection models.",
    kicker=None,
    centered=True,
)


@st.cache_data(show_spinner="Loading dataset from data/...")
def _load_cached_info() -> tuple[pd.DataFrame, dict]:
    return load_and_inspect_dataset()


try:
    df_raw, info = _load_cached_info()
except DatasetValidationError as exc:
    st.error(f"**Dataset Validation Error:** {exc}")
    st.stop()
except Exception as exc:
    st.error(f"Unexpected error while loading dataset: {exc}")
    st.stop()

fraud_count = info["class_counts"]["1"]
legit_count = info["class_counts"]["0"]

if metrics_data:
    best_info = metrics_data["best_overall"]
    best_model_name = best_info["model_name"].replace(" Classifier", "")
    best_metrics = best_info["metrics_tuned"]
    best_subtext = (
        f"PR-AUC: {best_metrics['pr_auc']:.4f} | "
        f"F1-Score: {best_metrics['f1_score']:.4f}"
    )
else:
    best_model_name = "Not Trained"
    best_subtext = "Run python train_model.py to train models"

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        label="Total Transactions",
        value=f"{info['n_rows']:,}",
        subtext=f"{info['n_features']} features ({info['file_name']})",
    )
with k2:
    render_kpi_card(
        label="Fraud Transactions",
        value=f"{fraud_count:,}",
        subtext=f"Legitimate: {legit_count:,}",
    )
with k3:
    render_kpi_card(
        label="Fraud Rate",
        value=f"{info['fraud_percentage']:.4f}%",
        subtext=f"Ratio {info['imbalance_ratio']:.1f} : 1 (Legit to Fraud)",
    )
with k4:
    render_kpi_card(
        label="Best Overall Model",
        value=best_model_name,
        subtext=best_subtext,
    )

render_callout_note(
    f"Out of <strong>{info['n_rows']:,}</strong> total card transactions, "
    f"<strong>{legit_count:,} ({info['legit_percentage']:.4f}%)</strong> are legitimate and only "
    f"<strong>{fraud_count:,} ({info['fraud_percentage']:.4f}%)</strong> are fraudulent &mdash; "
    f"about <strong>{info['imbalance_ratio']:.0f} legitimate transactions for every 1 fraud case</strong>. "
    "Because fraud is so rare, simple accuracy alone is misleading, so models are evaluated using "
    "Recall, Precision, F1-Score, PR-AUC, and ROC-AUC."
)

render_section_heading("Dataset Class Distribution")
chart_c1, chart_c2 = st.columns([1.15, 1.0])
with chart_c1:
    st.plotly_chart(
        plot_class_distribution(info["class_counts"], log_scale=False),
        width="stretch",
    )
with chart_c2:
    st.plotly_chart(
        plot_class_donut(info["class_counts"]),
        width="stretch",
    )

if metrics_data:
    primary_strategy = metrics_data.get("primary_strategy", "class_weighted")
    primary_models = metrics_data.get("strategies", {}).get(primary_strategy, {}).get("models", {})
    if primary_models:
        render_section_heading("Models Overview (Test Set Results)")
        overview_descriptions = {
            "logistic_regression": "Linear model that learns feature weights to separate fraud from normal transactions.",
            "decision_tree": "Rule-based tree that splits transactions through a sequence of feature conditions.",
            "random_forest": "Ensemble of multiple decision trees that averages predictions to improve stability.",
            "xgboost": "Gradient-boosted decision trees built sequentially to correct earlier prediction errors.",
        }
        overview_rows = []
        for mk in MODEL_ORDER:
            if mk not in primary_models:
                continue
            tm = primary_models[mk]["test_tuned"]
            overview_rows.append(
                {
                    "Model": MODEL_DISPLAY_NAMES[mk].replace(" Classifier", ""),
                    "Approach": overview_descriptions.get(mk, ""),
                    "Recall": round(tm["recall"], 4),
                    "Precision": round(tm["precision"], 4),
                    "F1-Score": round(tm["f1_score"], 4),
                    "PR-AUC": round(tm["pr_auc"], 4),
                }
            )
        st.dataframe(pd.DataFrame(overview_rows), width="stretch", hide_index=True)

render_section_heading("How the Fraud Detection Pipeline Works")
s1, s2 = st.columns(2)
with s1:
    with st.container(border=True):
        st.markdown("**1. Dataset Inspection & Cleaning**")
        st.write(
            "The dataset CSV in `data/` is validated read-only for schema, missing values, and "
            "duplicate records. Exact duplicate rows are removed before splitting so identical "
            "transactions cannot appear in both training and testing sets."
        )
    with st.container(border=True):
        st.markdown("**2. Stratified Split & Preprocessing**")
        st.write(
            "Transactions are divided using stratified sampling into 60% Training, 20% Validation, "
            "and 20% Test sets. Median imputation and `RobustScaler` (on `Time` and `Amount`) "
            "are fitted strictly on the training split."
        )

with s2:
    with st.container(border=True):
        st.markdown("**3. Multi-Model & Imbalance Training**")
        st.write(
            "Logistic Regression, Decision Tree, Random Forest, and XGBoost are trained using "
            "Class Weighting and compared against SMOTE oversampling applied only to training data."
        )
    with st.container(border=True):
        st.markdown("**4. Threshold Selection & Prediction**")
        st.write(
            "Decision thresholds maximizing validation F1-Score are selected on the validation set, "
            "evaluated once on the hold-out test set, and deployed for single and bulk CSV prediction."
        )
