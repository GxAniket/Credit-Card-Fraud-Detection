"""Model Comparison page: clear, faculty-friendly evaluation of all four ML models."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.charts import (
    plot_auc_comparison,
    plot_confusion_matrix_card,
    plot_pr_curves,
    plot_prf_comparison,
    plot_roc_curves,
    plot_strategy_comparison,
    plot_threshold_sweep,
    plot_training_time_comparison,
)
from src.config import MODEL_DISPLAY_NAMES, MODEL_ORDER, STRATEGY_DISPLAY_NAMES
from src.prediction import load_metrics_report
from src.ui_theme import (
    apply_custom_theme,
    configure_page,
    render_callout_note,
    render_page_header,
    render_section_heading,
)

configure_page(page_title="Model Comparison | Credit Card Fraud Detection", page_icon=":material/balance:")
apply_custom_theme()
metrics_data = load_metrics_report()

render_page_header(
    title="Model Comparison",
    subtitle="This page compares four machine learning models to evaluate how effectively they identify fraudulent credit card transactions.",
    kicker=None,
    centered=True,
)

if metrics_data is None:
    st.error("No evaluation results found (`results/metrics.json`). Run `python train_model.py` first.")
    st.stop()

strategies = metrics_data.get("strategies", {})
available_strategies = list(strategies.keys())
best_overall = metrics_data["best_overall"]

# Compact evaluation view selectors
ctrl1, ctrl2 = st.columns(2)
with ctrl1:
    selected_strategy = st.selectbox(
        "Imbalance Handling Strategy",
        options=available_strategies,
        format_func=lambda s: STRATEGY_DISPLAY_NAMES.get(s, s),
        index=available_strategies.index(best_overall["strategy"])
        if best_overall["strategy"] in available_strategies
        else 0,
    )
with ctrl2:
    threshold_mode = st.radio(
        "Decision Threshold",
        options=["Validation-Tuned Optimal Threshold", "Default 0.50 Threshold"],
        horizontal=True,
    )

eval_key = "test_tuned" if threshold_mode.startswith("Validation") else "test_default"
strategy_block = strategies[selected_strategy]
models_dict = strategy_block["models"]
ordered_keys = [k for k in MODEL_ORDER if k in models_dict]
test_split = metrics_data.get("split_summary", {}).get("test", {})

if test_split:
    st.caption(
        f"Evaluated on the untouched 20% hold-out test set ({test_split.get('total', 0):,} transactions, "
        f"including {test_split.get('fraud', 0):,} actual fraud cases) under {STRATEGY_DISPLAY_NAMES.get(selected_strategy, selected_strategy)}."
    )


def _short_name(model_key: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_key, model_key).replace(" Classifier", "")


# ---------------------------------------------------------------------------
# A. Model Overview
# ---------------------------------------------------------------------------
render_section_heading("A. Model Overview")
overview_items = [
    ("Logistic Regression", "Learns patterns to classify transactions."),
    ("Decision Tree", "Makes predictions using a sequence of decision rules."),
    ("Random Forest", "Combines multiple decision trees to improve prediction."),
    ("XGBoost", "Uses boosted decision trees to improve predictive performance."),
]
ov_cols = st.columns(4)
for col, (m_name, m_desc) in zip(ov_cols, overview_items):
    with col:
        with st.container(border=True):
            st.markdown(f"**{m_name}**")
            st.write(m_desc)

# ---------------------------------------------------------------------------
# B. Model Comparison Table
# ---------------------------------------------------------------------------
render_section_heading("B. Model Comparison Table")

table_rows = []
for k in ordered_keys:
    m = models_dict[k][eval_key]
    table_rows.append(
        {
            "Model": _short_name(k),
            "Recall": round(float(m["recall"]), 4),
            "Precision": round(float(m["precision"]), 4),
            "F1-Score": round(float(m["f1_score"]), 4),
            "PR-AUC": round(float(m["pr_auc"]), 4),
            "ROC-AUC": round(float(m["roc_auc"]), 4),
            "Training Time": round(float(models_dict[k]["train_time_seconds"]), 2),
        }
    )

st.dataframe(
    pd.DataFrame(table_rows),
    width="stretch",
    hide_index=True,
    column_config={
        "Model": st.column_config.TextColumn("Model"),
        "Recall": st.column_config.NumberColumn(
            "Recall",
            format="%.4f",
            help="How many actual fraud transactions the model successfully detected.",
        ),
        "Precision": st.column_config.NumberColumn(
            "Precision",
            format="%.4f",
            help="How many transactions predicted as fraud were actually fraud.",
        ),
        "F1-Score": st.column_config.NumberColumn(
            "F1-Score",
            format="%.4f",
            help="A balance between precision and recall.",
        ),
        "PR-AUC": st.column_config.NumberColumn(
            "PR-AUC",
            format="%.4f",
            help="Measures performance across precision and recall, especially useful for imbalanced datasets.",
        ),
        "ROC-AUC": st.column_config.NumberColumn(
            "ROC-AUC",
            format="%.4f",
            help="Measures how well the model distinguishes fraud from legitimate transactions.",
        ),
        "Training Time": st.column_config.NumberColumn(
            "Training Time",
            format="%.2f s",
            help="How long the model took to train.",
        ),
    },
)

with st.container(border=True):
    st.markdown("**What Each Metric Means**")
    g1, g2 = st.columns(2)
    with g1:
        st.markdown(
            """
            - **Recall:** How many actual fraud transactions the model successfully detected.
            - **Precision:** How many transactions predicted as fraud were actually fraud.
            - **F1-Score:** A balance between precision and recall.
            """
        )
    with g2:
        st.markdown(
            """
            - **PR-AUC:** Measures performance across precision and recall, especially useful for imbalanced datasets.
            - **ROC-AUC:** Measures how well the model distinguishes fraud from legitimate transactions.
            - **Training Time:** How long the model took to train.
            """
        )
    st.caption(
        f"Note: Raw Accuracy is omitted from the table because {metrics_data['dataset_info']['legit_percentage']:.2f}% "
        "of transactions are legitimate, so even weak fraud detectors score above 99% accuracy."
    )

# ---------------------------------------------------------------------------
# C. Explain the Results
# ---------------------------------------------------------------------------
render_section_heading("What Do These Results Mean?")


def _leaders(metric_key: str, higher_is_better: bool = True, from_model_root: bool = False) -> tuple[list[str], float]:
    values = {}
    for k in ordered_keys:
        if from_model_root:
            values[k] = float(models_dict[k][metric_key])
        else:
            values[k] = float(models_dict[k][eval_key][metric_key])
    best_val = max(values.values()) if higher_is_better else min(values.values())
    winners = [k for k, v in values.items() if abs(v - best_val) < 1e-9]
    return winners, best_val


def _names_str(keys: list[str]) -> str:
    return " and ".join(_short_name(k) for k in keys)


rec_winners, rec_val = _leaders("recall")
prec_winners, prec_val = _leaders("precision")
f1_winners, f1_val = _leaders("f1_score")
pr_winners, pr_val = _leaders("pr_auc")
roc_winners, roc_val = _leaders("roc_auc")
fast_winners, fast_val = _leaders("train_time_seconds", higher_is_better=False, from_model_root=True)

total_fraud_test = test_split.get("fraud", 0)
rec_top_m = models_dict[rec_winners[0]][eval_key]
prec_top_m = models_dict[prec_winners[0]][eval_key]

st.markdown(
    f"""
    - **Highest Fraud Detection (Recall):** **{_names_str(rec_winners)}** detected the highest proportion of actual fraud cases
      (Recall = **{rec_val:.4f}**, catching **{rec_top_m['tp']} out of {total_fraud_test}** fraud transactions).
    - **Highest Precision (Fewest False Alarms):** **{_names_str(prec_winners)}** had the highest precision
      (**{prec_val:.4f}**, meaning **{prec_top_m['tp']} out of {prec_top_m['tp'] + prec_top_m['fp']}** flagged alerts were actual fraud,
      with **{prec_top_m['fp']}** false alarm(s)).
    - **Best F1-Score (Precision–Recall Balance):** **{_names_str(f1_winners)}** achieved the best F1-Score (**{f1_val:.4f}**).
    - **Highest PR-AUC:** **{_names_str(pr_winners)}** achieved the highest PR-AUC (**{pr_val:.4f}**), indicating the strongest
      precision–recall trade-off across probability thresholds.
    - **Highest ROC-AUC:** **{_names_str(roc_winners)}** achieved the highest ROC-AUC (**{roc_val:.4f}**), separating legitimate
      and fraudulent transactions most reliably across all thresholds.
    - **Fastest Training Time:** **{_names_str(fast_winners)}** trained fastest in **{fast_val:.2f} seconds**.
    """
)
st.caption(
    "Key takeaway: No single model leads in every metric. For example, while "
    f"{_names_str(rec_winners)} caught the most fraud cases and trained fastest, "
    f"{_names_str(prec_winners)} produced far fewer false alarms and achieved the highest F1-Score, PR-AUC, and ROC-AUC."
)

# ---------------------------------------------------------------------------
# D. Performance Charts
# ---------------------------------------------------------------------------
render_section_heading("D. Performance Charts")

st.plotly_chart(
    plot_prf_comparison(models_dict, eval_key=eval_key),
    width="stretch",
)
st.plotly_chart(
    plot_training_time_comparison(models_dict),
    width="stretch",
)

auc_c1, auc_c2 = st.columns(2)
with auc_c1:
    st.plotly_chart(
        plot_auc_comparison(
            models_dict,
            metric_key="pr_auc",
            title="PR-AUC Comparison by Model",
            yaxis_title="PR-AUC Score",
            eval_key=eval_key,
        ),
        width="stretch",
    )
with auc_c2:
    st.plotly_chart(
        plot_auc_comparison(
            models_dict,
            metric_key="roc_auc",
            title="ROC-AUC Comparison by Model",
            yaxis_title="ROC-AUC Score",
            eval_key=eval_key,
        ),
        width="stretch",
    )

baseline_prev = test_split.get("fraud", 0) / max(test_split.get("total", 1), 1)
curve_c1, curve_c2 = st.columns(2)
with curve_c1:
    st.plotly_chart(
        plot_roc_curves(models_dict, eval_key="test_tuned"),
        width="stretch",
    )
    st.caption("ROC curves closer to the top-left corner show stronger separation between legitimate and fraud cases.")
with curve_c2:
    st.plotly_chart(
        plot_pr_curves(models_dict, baseline_prevalence=baseline_prev, eval_key="test_tuned"),
        width="stretch",
    )
    st.caption("Precision-Recall curves closer to the top-right corner indicate high fraud recall with fewer false alarms.")

# ---------------------------------------------------------------------------
# E. Confusion Matrix
# ---------------------------------------------------------------------------
render_section_heading("E. Confusion Matrix")
st.write(
    "A confusion matrix breaks each model's predictions into four exact outcomes on the test set:"
)
cm_exp1, cm_exp2 = st.columns(2)
with cm_exp1:
    st.markdown(
        """
        - **True Positive (TP):** Fraudulent transaction correctly identified as fraud.
        - **True Negative (TN):** Legitimate transaction correctly identified as legitimate.
        """
    )
with cm_exp2:
    st.markdown(
        """
        - **False Positive (FP):** Legitimate transaction wrongly flagged as fraud (false alarm).
        - **False Negative (FN):** Fraudulent transaction missed and labeled legitimate (missed fraud).
        """
    )
st.caption(
    "In fraud detection, False Negatives represent undetected financial fraud, while False Positives cause "
    "unnecessary alerts for genuine cardholders. Reviewing these four counts helps evaluate real-world trade-offs."
)

cm_cols = st.columns(2)
for idx, k in enumerate(ordered_keys):
    m = models_dict[k][eval_key]
    cm_title = f"{_short_name(k)} (TP={m['tp']}, FN={m['fn']}, FP={m['fp']})"
    with cm_cols[idx % 2]:
        st.plotly_chart(
            plot_confusion_matrix_card(m["confusion_matrix"], title=cm_title),
            width="stretch",
        )

# ---------------------------------------------------------------------------
# F. Best Model Summary
# ---------------------------------------------------------------------------
render_section_heading("F. Best Model Summary")
best_m = best_overall["metrics_tuned"]
best_strategy_key = best_overall["strategy"]
best_model_key = best_overall["model_key"]
best_train_time = strategies[best_strategy_key]["models"][best_model_key]["train_time_seconds"]
weights = metrics_data.get("selection_criterion", {}).get("weights", {})

render_callout_note(
    f"<strong>Selected Best Model:</strong> {best_overall['model_name'].replace(' Classifier', '')} "
    f"({best_overall['strategy_display']})<br/><br/>"
    f"<strong>Evaluation Criterion:</strong> Models are ranked using the project's existing weighted evaluation score "
    f"(<code>{weights.get('pr_auc', 0.50):.2f} &times; PR-AUC + {weights.get('f1_score', 0.30):.2f} &times; F1-Score + {weights.get('recall', 0.20):.2f} &times; Recall</code>), "
    "which prioritizes fraud detection quality under severe class imbalance rather than raw Accuracy.<br/><br/>"
    "<strong>Why It Was Selected (Actual Test Metrics):</strong>"
    "<ul style='margin:0.4rem 0 0 1.2rem;'>"
    f"<li><strong>PR-AUC:</strong> {best_m['pr_auc']:.4f} (highest overall precision–recall performance)</li>"
    f"<li><strong>F1-Score:</strong> {best_m['f1_score']:.4f} (strongest balance between precision and recall)</li>"
    f"<li><strong>Precision:</strong> {best_m['precision']:.4f} ({best_m['tp']} true frauds out of {best_m['tp'] + best_m['fp']} flagged transactions, only {best_m['fp']} false positive)</li>"
    f"<li><strong>Recall:</strong> {best_m['recall']:.4f} (detected {best_m['tp']} out of {best_m['tp'] + best_m['fn']} actual fraud cases)</li>"
    f"<li><strong>ROC-AUC:</strong> {best_m['roc_auc']:.4f} | <strong>Training Time:</strong> {best_train_time:.2f} s</li>"
    "</ul>"
)

# ---------------------------------------------------------------------------
# Additional Technical Details (Class Weighting vs SMOTE, Threshold Tuning & Report Figures)
# ---------------------------------------------------------------------------
with st.expander("Imbalance Strategy Comparison (Class Weighting vs. SMOTE), Threshold Tuning & Report Figures", expanded=False):
    st.markdown("**1. Class Weighting vs. SMOTE Comparison**")
    if "class_weighted" in strategies and "smote" in strategies:
        st.plotly_chart(plot_strategy_comparison(strategies), width="stretch")
        sm_info = metrics_data.get("smote_summary")
        if sm_info:
            st.caption(
                f"SMOTE applied to training split only ({sm_info.get('backend', 'SMOTE')}): "
                f"Fraud samples increased from {sm_info['before']['fraud']:,} to {sm_info['after']['fraud']:,} "
                f"(+{sm_info['synthetic_fraud_samples_generated']:,} synthetic samples)."
            )
        delta_rows = []
        for k in MODEL_ORDER:
            cw_m = strategies["class_weighted"]["models"][k]["test_tuned"]
            sm_m = strategies["smote"]["models"][k]["test_tuned"]
            delta_rows.append(
                {
                    "Model": _short_name(k),
                    "CW PR-AUC": round(cw_m["pr_auc"], 4),
                    "SMOTE PR-AUC": round(sm_m["pr_auc"], 4),
                    "CW F1": round(cw_m["f1_score"], 4),
                    "SMOTE F1": round(sm_m["f1_score"], 4),
                    "CW Recall": round(cw_m["recall"], 4),
                    "SMOTE Recall": round(sm_m["recall"], 4),
                    "CW Precision": round(cw_m["precision"], 4),
                    "SMOTE Precision": round(sm_m["precision"], 4),
                }
            )
        st.dataframe(pd.DataFrame(delta_rows), width="stretch", hide_index=True)

    st.markdown("**2. Validation Threshold Optimization**")
    st.caption(
        "Optimal probability thresholds are selected on the 20% validation set by maximizing validation F1-Score."
    )
    thr_model = st.selectbox(
        "Select Model for Threshold Curve",
        options=ordered_keys,
        format_func=_short_name,
    )
    val_tuning = models_dict[thr_model]["validation_tuning"]
    st.plotly_chart(
        plot_threshold_sweep(val_tuning, _short_name(thr_model)),
        width="stretch",
    )
    st.info(
        f"Optimal Threshold = `{val_tuning['optimal_threshold']:.4f}` — "
        f"Validation F1 = `{val_tuning['val_f1_at_optimal']:.4f}`, "
        f"Precision = `{val_tuning['val_precision_at_optimal']:.4f}`, "
        f"Recall = `{val_tuning['val_recall_at_optimal']:.4f}`"
    )

    st.markdown("**3. Saved Report Figures (`results/charts/`)**")
    chart_paths = metrics_data.get("chart_paths", {})
    for label, path_str in chart_paths.items():
        p = Path(path_str)
        if p.exists():
            st.download_button(
                label=f"Download {p.name}",
                data=p.read_bytes(),
                file_name=p.name,
                mime="image/png",
                key=f"dl_{label}",
            )
