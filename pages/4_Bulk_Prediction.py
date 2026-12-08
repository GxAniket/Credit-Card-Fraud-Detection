"""Standalone Bulk CSV Transaction Prediction page (kept for backward compatibility)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import BULK_SAMPLE_CSV, MODEL_DISPLAY_NAMES, MODEL_ORDER, STRATEGY_DISPLAY_NAMES
from src.prediction import (
    PredictionError,
    load_metrics_report,
    load_model_registry,
    predict_bulk_transactions,
)
from src.ui_theme import (
    apply_custom_theme,
    configure_page,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)

configure_page(page_title="Bulk Prediction | Credit Card Fraud Detection", page_icon="📁")
apply_custom_theme()
metrics_data = load_metrics_report()

render_page_header(
    title="Bulk CSV Transaction Prediction",
    subtitle="Upload a CSV file, validate schema columns, run batch inference, and download predictions.",
    kicker="Credit Card Fraud Detection • Batch Inference",
)

try:
    registry = load_model_registry()
except PredictionError as exc:
    st.error(str(exc))
    st.stop()

feature_columns: list[str] = registry["feature_columns"]
strategies = registry["strategies"]
available_strategies = list(strategies.keys())
best_overall = registry.get("best_overall", {})

render_section_heading("1. Select Model & Upload CSV")
c1, c2, c3 = st.columns([1.0, 1.1, 1.2])

with c1:
    default_strat_idx = (
        available_strategies.index(best_overall.get("strategy"))
        if best_overall.get("strategy") in available_strategies
        else 0
    )
    selected_strategy = st.selectbox(
        "Training Strategy",
        options=available_strategies,
        format_func=lambda s: STRATEGY_DISPLAY_NAMES.get(s, s),
        index=default_strat_idx,
    )

strategy_models = strategies[selected_strategy]
model_choices = [k for k in MODEL_ORDER if k in strategy_models]
default_model_idx = (
    model_choices.index(best_overall.get("model_key"))
    if best_overall.get("model_key") in model_choices
    else 0
)

with c2:
    selected_model = st.selectbox(
        "Machine Learning Model",
        options=model_choices,
        format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
        index=default_model_idx,
    )

model_meta = strategy_models[selected_model]
opt_threshold = float(model_meta["optimal_threshold"])

with c3:
    thr_mode = st.radio(
        "Threshold Mode",
        options=[f"Optimal (τ* = {opt_threshold:.3f})", "Custom"],
        horizontal=True,
    )
    if thr_mode == "Custom":
        applied_threshold = st.slider(
            "Custom Fraud Threshold",
            min_value=0.05,
            max_value=0.95,
            value=round(opt_threshold, 2),
            step=0.01,
        )
    else:
        applied_threshold = opt_threshold

with st.expander("Required CSV Schema & Sample Test File", expanded=False):
    st.write(
        f"Uploaded CSV must contain the **{len(feature_columns)}** numeric columns: "
        f"`{', '.join(feature_columns)}`."
    )
    if BULK_SAMPLE_CSV.exists():
        st.download_button(
            label="Download Sample Test CSV (50 Real Hold-Out Transactions)",
            data=BULK_SAMPLE_CSV.read_bytes(),
            file_name="sample_bulk_test.csv",
            mime="text/csv",
        )

uploaded_file = st.file_uploader("Upload Transaction CSV File", type=["csv"])
if uploaded_file is None:
    st.info("Upload a CSV file above (or download the 50-row sample test CSV to test batch prediction).")
    st.stop()

try:
    uploaded_df = pd.read_csv(uploaded_file)
    result_df, summary = predict_bulk_transactions(
        df=uploaded_df,
        model_key=selected_model,
        strategy=selected_strategy,
        threshold=applied_threshold,
    )
except PredictionError as exc:
    st.error(f"**Validation Error:** {exc}")
    st.stop()
except Exception as exc:
    st.error(f"Prediction failed: {exc}")
    st.stop()

render_section_heading("2. Bulk Prediction Summary")
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Uploaded Transactions", f"{summary['total_transactions']:,}", f"Missing imputed: {summary['missing_values_imputed']}")
with k2:
    render_kpi_card("Predicted Fraud", f"{summary['predicted_fraud']:,}", f"Threshold: {summary['threshold_used']:.4f}")
with k3:
    render_kpi_card("Predicted Legitimate", f"{summary['predicted_legit']:,}", f"Model: {summary['model_name']}")
with k4:
    render_kpi_card("Predicted Fraud Rate", f"{summary['predicted_fraud_pct']:.2f}%", STRATEGY_DISPLAY_NAMES.get(selected_strategy, selected_strategy))

if summary["supports_probability"] and "Fraud_Probability" in result_df.columns:
    fig_hist = px.histogram(
        result_df,
        x="Fraud_Probability",
        color="Prediction_Label",
        nbins=30,
        color_discrete_map={"Legitimate": "#1E40AF", "Fraud": "#DC2626"},
        title="Predicted Fraud Probability Distribution",
        template="plotly_white",
    )
    fig_hist.add_vline(x=applied_threshold, line_dash="dash", line_color="#374151")
    fig_hist.update_layout(height=320, margin=dict(l=40, r=20, t=45, b=35))
    st.plotly_chart(fig_hist, width="stretch")

render_section_heading("3. Prediction Results & CSV Export")
st.dataframe(result_df.head(500), width="stretch")
st.download_button(
    label="Download Complete Predictions CSV",
    data=result_df.to_csv(index=False).encode("utf-8"),
    file_name=f"fraud_predictions_{selected_model}_{selected_strategy}.csv",
    mime="text/csv",
    type="primary",
)
