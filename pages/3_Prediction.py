"""Page 5: Unified Single Transaction & Bulk CSV Fraud Prediction."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import BULK_SAMPLE_CSV, MODEL_DISPLAY_NAMES, MODEL_ORDER, STRATEGY_DISPLAY_NAMES
from src.prediction import (
    PredictionError,
    load_metrics_report,
    load_model_registry,
    load_sample_transactions,
    predict_bulk_transactions,
    predict_single_transaction,
)
from src.ui_theme import (
    apply_custom_theme,
    configure_page,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)

configure_page(page_title="Prediction | Credit Card Fraud Detection", page_icon="🔍")
apply_custom_theme()
metrics_data = load_metrics_report()

render_page_header(
    title="Fraud Prediction",
    subtitle="Predict fraud risk for an individual transaction or upload a CSV file for batch prediction.",
    kicker="Credit Card Fraud Detection • Inference",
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

# Shared Model & Threshold Configuration
render_section_heading("Model & Threshold Selection")
cfg1, cfg2, cfg3 = st.columns([1.0, 1.1, 1.2])

with cfg1:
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
        key="pred_strategy",
    )

strategy_models = strategies[selected_strategy]
model_choices = [k for k in MODEL_ORDER if k in strategy_models]
default_model_idx = (
    model_choices.index(best_overall.get("model_key"))
    if best_overall.get("model_key") in model_choices
    else 0
)

with cfg2:
    selected_model = st.selectbox(
        "Machine Learning Model",
        options=model_choices,
        format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
        index=default_model_idx,
        key="pred_model",
    )

model_meta = strategy_models[selected_model]
opt_threshold = float(model_meta["optimal_threshold"])

with cfg3:
    thr_option = st.radio(
        "Decision Threshold",
        options=[f"Optimal (τ* = {opt_threshold:.3f})", "Custom Threshold"],
        horizontal=True,
        key="pred_thr_mode",
    )
    if thr_option == "Custom Threshold":
        applied_threshold = st.slider(
            "Adjust Fraud Probability Threshold",
            min_value=0.05,
            max_value=0.95,
            value=round(opt_threshold, 2),
            step=0.01,
            key="pred_thr_slider",
        )
    else:
        applied_threshold = opt_threshold

tab_single, tab_bulk = st.tabs(["Single Transaction Prediction", "Bulk CSV Prediction"])

# ---------------------------------------------------------------------------
# TAB 1: SINGLE TRANSACTION PREDICTION
# ---------------------------------------------------------------------------
with tab_single:
    samples_payload = load_sample_transactions() or {}
    medians: dict[str, float] = samples_payload.get("medians", {c: 0.0 for c in feature_columns})
    samples_list: list[dict] = samples_payload.get("samples", [])

    for col in feature_columns:
        state_key = f"single_feat_{col}"
        if state_key not in st.session_state:
            st.session_state[state_key] = float(medians.get(col, 0.0))

    st.markdown("**Quick-Fill Test Transactions**")
    st.caption(
        "Load a real anonymized hold-out transaction from `results/sample_transactions.json` "
        "or reset all inputs to dataset medians."
    )

    btn_cols = st.columns(len(samples_list) + 1)
    for idx, sample in enumerate(samples_list):
        with btn_cols[idx]:
            if st.button(sample["label"], key=f"btn_sample_{idx}", width="stretch"):
                for col in feature_columns:
                    st.session_state[f"single_feat_{col}"] = float(sample["features"][col])
                st.session_state["loaded_sample_note"] = (
                    f"Loaded {sample['label']} (Actual Label: "
                    f"{'Fraud (1)' if sample['actual_class'] == 1 else 'Legitimate (0)'})."
                )
                st.rerun()

    with btn_cols[-1]:
        if st.button("Reset to Medians", key="btn_reset_medians", width="stretch"):
            for col in feature_columns:
                st.session_state[f"single_feat_{col}"] = float(medians.get(col, 0.0))
            st.session_state["loaded_sample_note"] = "Reset all features to dataset medians."
            st.rerun()

    if st.session_state.get("loaded_sample_note"):
        st.info(st.session_state["loaded_sample_note"])

    with st.expander("Paste Comma-Separated Feature Vector (Optional)", expanded=False):
        st.caption(
            f"Enter {len(feature_columns)} numeric values in order: "
            f"{', '.join(feature_columns[:5])} ... {feature_columns[-1]}"
        )
        raw_csv_line = st.text_input("Feature Vector", placeholder="e.g., 406.0, -2.31, 1.95, ...")
        if st.button("Apply Pasted Values", key="btn_apply_paste"):
            parts = [p.strip() for p in raw_csv_line.split(",") if p.strip() != ""]
            if len(parts) != len(feature_columns):
                st.error(f"Expected {len(feature_columns)} values, got {len(parts)}.")
            else:
                try:
                    parsed = [float(p) for p in parts]
                    for col, val in zip(feature_columns, parsed):
                        st.session_state[f"single_feat_{col}"] = val
                    st.session_state["loaded_sample_note"] = "Applied pasted feature values."
                    st.rerun()
                except ValueError:
                    st.error("All pasted entries must be valid numbers.")

    with st.form("single_prediction_form"):
        primary_cols = [c for c in ("Time", "Amount") if c in feature_columns]
        other_cols = [c for c in feature_columns if c not in primary_cols]

        if primary_cols:
            st.markdown("**Transaction Timing & Amount**")
            p_cols = st.columns(len(primary_cols))
            for idx, col in enumerate(primary_cols):
                with p_cols[idx]:
                    st.number_input(
                        f"{col}" + (" (seconds)" if col == "Time" else " ($)"),
                        key=f"single_feat_{col}",
                        format="%.4f",
                        step=1.0,
                    )

        st.markdown("**PCA Transaction Features (V1–V28)**")
        n_per_row = 5
        for start in range(0, len(other_cols), n_per_row):
            row_slice = other_cols[start : start + n_per_row]
            grid = st.columns(n_per_row)
            for idx, col in enumerate(row_slice):
                with grid[idx]:
                    st.number_input(
                        col,
                        key=f"single_feat_{col}",
                        format="%.6f",
                        step=0.1,
                    )

        submitted = st.form_submit_button(
            "Predict Transaction",
            type="primary",
            width="stretch",
        )

    if submitted:
        input_payload = {
            col: float(st.session_state[f"single_feat_{col}"]) for col in feature_columns
        }
        try:
            result = predict_single_transaction(
                transaction_values=input_payload,
                model_key=selected_model,
                strategy=selected_strategy,
                threshold=applied_threshold,
            )
        except PredictionError as exc:
            st.error(str(exc))
            st.stop()

        render_section_heading("Prediction Output")
        res_left, res_right = st.columns([1.2, 1.0])
        with res_left:
            with st.container(border=True):
                if result["predicted_class"] == 1:
                    st.error("Prediction: **FRAUDULENT TRANSACTION (Class 1)**")
                else:
                    st.success("Prediction: **LEGITIMATE TRANSACTION (Class 0)**")

                m_a, m_b, m_c = st.columns(3)
                m_a.metric("Fraud Probability", f"{result['fraud_probability'] * 100:.2f}%")
                m_b.metric("Legitimate Probability", f"{result['legit_probability'] * 100:.2f}%")
                m_c.metric("Applied Threshold", f"{result['threshold_used']:.4f}")

                st.write(
                    f"**Model:** {result['model_name']} ({STRATEGY_DISPLAY_NAMES.get(selected_strategy, selected_strategy)})"
                )
                st.progress(min(max(result["fraud_probability"], 0.0), 1.0))

        with res_right:
            prob_df = pd.DataFrame(
                {
                    "Class": ["Legitimate (0)", "Fraud (1)"],
                    "Probability": [result["legit_probability"], result["fraud_probability"]],
                }
            )
            fig_prob = go.Figure(
                data=[
                    go.Bar(
                        x=prob_df["Class"],
                        y=prob_df["Probability"],
                        marker_color=["#1E40AF", "#DC2626"],
                        text=[f"{v * 100:.2f}%" for v in prob_df["Probability"]],
                        textposition="outside",
                    )
                ]
            )
            fig_prob.add_hline(
                y=applied_threshold,
                line_dash="dash",
                line_color="#374151",
                annotation_text=f"Threshold ({applied_threshold:.2f})",
            )
            fig_prob.update_layout(
                template="plotly_white",
                title="Class Probability Breakdown",
                yaxis=dict(range=[0, 1.15], title="Probability"),
                height=280,
                margin=dict(l=40, r=20, t=45, b=30),
            )
            st.plotly_chart(fig_prob, width="stretch")

# ---------------------------------------------------------------------------
# TAB 2: BULK CSV PREDICTION
# ---------------------------------------------------------------------------
with tab_bulk:
    with st.expander("Required CSV Columns & Sample File", expanded=False):
        st.write(
            f"Uploaded CSV must contain the **{len(feature_columns)}** numeric columns: "
            f"`{', '.join(feature_columns)}`. Extra columns (such as `Class`) are preserved in the output."
        )
        if BULK_SAMPLE_CSV.exists():
            st.download_button(
                label="Download Sample Test CSV (50 Real Hold-Out Transactions)",
                data=BULK_SAMPLE_CSV.read_bytes(),
                file_name="sample_bulk_test.csv",
                mime="text/csv",
            )

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV File",
        type=["csv"],
        help="Upload a CSV matching the trained transaction feature columns.",
        key="bulk_csv_uploader",
    )

    if uploaded_file is None:
        st.info("Upload a CSV file above (or download the 50-row sample CSV to test batch prediction).")
    else:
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
            st.error(f"Could not process uploaded CSV: {exc}")
            st.stop()

        render_section_heading("Batch Prediction Summary")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            render_kpi_card("Uploaded Rows", f"{summary['total_transactions']:,}", f"Missing imputed: {summary['missing_values_imputed']}")
        with b2:
            render_kpi_card("Predicted Fraud", f"{summary['predicted_fraud']:,}", f"Threshold: {summary['threshold_used']:.4f}")
        with b3:
            render_kpi_card("Predicted Legitimate", f"{summary['predicted_legit']:,}", f"Model: {summary['model_name']}")
        with b4:
            render_kpi_card("Predicted Fraud Rate", f"{summary['predicted_fraud_pct']:.2f}%", STRATEGY_DISPLAY_NAMES.get(selected_strategy, selected_strategy))

        if "ground_truth_eval" in summary:
            gt = summary["ground_truth_eval"]
            st.success(
                f"Ground-truth `Class` column detected — Batch Performance: "
                f"PR-AUC = `{gt['pr_auc']:.4f}`, F1 = `{gt['f1_score']:.4f}`, "
                f"Recall = `{gt['recall']:.4f}`, Precision = `{gt['precision']:.4f}`."
            )

        if summary["supports_probability"] and "Fraud_Probability" in result_df.columns:
            fig_hist = px.histogram(
                result_df,
                x="Fraud_Probability",
                color="Prediction_Label",
                nbins=30,
                color_discrete_map={"Legitimate": "#1E40AF", "Fraud": "#DC2626"},
                title="Fraud Probability Distribution",
                template="plotly_white",
            )
            fig_hist.add_vline(
                x=applied_threshold,
                line_dash="dash",
                line_color="#374151",
                annotation_text=f"Threshold ({applied_threshold:.3f})",
            )
            fig_hist.update_layout(height=320, margin=dict(l=40, r=20, t=45, b=35))
            st.plotly_chart(fig_hist, width="stretch")

        filter_opt = st.radio(
            "Filter Results Table",
            options=["All Transactions", "Flagged Fraud Only", "Legitimate Only"],
            horizontal=True,
            key="bulk_filter_opt",
        )
        if filter_opt == "Flagged Fraud Only":
            display_df = result_df[result_df["Predicted_Class"] == 1]
        elif filter_opt == "Legitimate Only":
            display_df = result_df[result_df["Predicted_Class"] == 0]
        else:
            display_df = result_df

        st.dataframe(display_df.head(500), width="stretch")
        if len(display_df) > 500:
            st.caption(f"Showing first 500 of {len(display_df):,} rows. Download CSV for full predictions.")

        st.download_button(
            label="Download Predictions CSV",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name=f"fraud_predictions_{selected_model}_{selected_strategy}.csv",
            mime="text/csv",
            type="primary",
        )
