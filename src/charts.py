"""Interactive Plotly chart builders for the Streamlit fraud detection dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import MODEL_COLORS, MODEL_DISPLAY_NAMES, MODEL_ORDER, THEME_COLORS


def _short_model_name(model_key: str) -> str:
    """Return concise, readable model name for charts and tables."""
    return MODEL_DISPLAY_NAMES.get(model_key, model_key).replace(" Classifier", "")


def _apply_plotly_white_theme(fig: go.Figure, height: int = 410) -> go.Figure:
    """Apply clean white academic styling to Plotly figures."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1F2937", family="sans-serif", size=12),
        title_font=dict(color="#111827", size=15),
        title_x=0.5,
        title_xanchor="center",
        height=height,
        margin=dict(l=50, r=25, t=60, b=50),
        legend=dict(
            bgcolor="rgba(255,255,255,0.96)",
            bordercolor="#E5E7EB",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#F1F5F9",
        linecolor="#CBD5E1",
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#F1F5F9",
        linecolor="#CBD5E1",
        automargin=True,
    )
    return fig


def plot_class_distribution(class_counts: dict[str, int], log_scale: bool = False) -> go.Figure:
    """Bar chart comparing Legitimate vs Fraud transaction counts."""
    legit = int(class_counts.get("0", 0))
    fraud = int(class_counts.get("1", 0))
    total = max(legit + fraud, 1)
    labels = ["Legitimate (Class 0)", "Fraudulent (Class 1)"]
    values = [legit, fraud]
    pcts = [legit / total * 100.0, fraud / total * 100.0]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=[THEME_COLORS["legit"], THEME_COLORS["fraud"]],
                text=[f"{v:,} ({p:.3f}%)" for v, p in zip(values, pcts)],
                textposition="outside",
                hovertemplate="%{x}<br>Transactions: %{y:,}<extra></extra>",
                width=0.48,
            )
        ]
    )
    fig.update_layout(
        title="Transaction Class Counts" + (" (Log Scale)" if log_scale else ""),
        xaxis_title="Transaction Class",
        yaxis_title="Number of Transactions",
        yaxis_type="log" if log_scale else "linear",
    )
    if log_scale:
        fig.update_yaxes(range=[0, np.log10(max(values) * 4.5)])
    else:
        fig.update_yaxes(range=[0, max(values) * 1.22])
    return _apply_plotly_white_theme(fig, height=390)


def plot_class_donut(class_counts: dict[str, int]) -> go.Figure:
    """Donut chart highlighting severe class imbalance."""
    legit = int(class_counts.get("0", 0))
    fraud = int(class_counts.get("1", 0))
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Legitimate (0)", "Fraudulent (1)"],
                values=[legit, fraud],
                hole=0.58,
                marker=dict(colors=[THEME_COLORS["legit"], THEME_COLORS["fraud"]]),
                textinfo="label+percent",
                hovertemplate="%{label}<br>Transactions: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Proportion of Legitimate vs. Fraud Transactions",
        annotations=[
            dict(
                text=f"Fraud Share<br>{fraud / max(legit + fraud, 1) * 100:.3f}%",
                x=0.5,
                y=0.5,
                font_size=13,
                font_color="#111827",
                showarrow=False,
            )
        ],
    )
    return _apply_plotly_white_theme(fig, height=390)


def plot_amount_and_time_distributions(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Compare log-amount and elapsed time distributions across classes using pre-binned histograms."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Transaction Amount Distribution (Log10 Scale)",
            "Transaction Time Distribution (Hours Elapsed)",
        ),
    )
    legit_df = df[df[target_col] == 0]
    fraud_df = df[df[target_col] == 1]

    def _binned_density(series: pd.Series, bins: int, value_range: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        counts, edges = np.histogram(series.to_numpy(dtype=float), bins=bins, range=value_range, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return centers, counts

    amt_legit = np.log10(legit_df["Amount"] + 1.0)
    amt_fraud = np.log10(fraud_df["Amount"] + 1.0)
    amt_range = (float(min(amt_legit.min(), amt_fraud.min())), float(max(amt_legit.max(), amt_fraud.max())))
    x_al, y_al = _binned_density(amt_legit, 45, amt_range)
    x_af, y_af = _binned_density(amt_fraud, 45, amt_range)

    fig.add_trace(
        go.Bar(x=x_al, y=y_al, name="Legitimate (0)", marker_color=THEME_COLORS["legit"], opacity=0.55),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=x_af, y=y_af, name="Fraud (1)", marker_color=THEME_COLORS["fraud"], opacity=0.65),
        row=1,
        col=1,
    )

    time_legit = legit_df["Time"] / 3600.0
    time_fraud = fraud_df["Time"] / 3600.0
    time_range = (float(min(time_legit.min(), time_fraud.min())), float(max(time_legit.max(), time_fraud.max())))
    x_tl, y_tl = _binned_density(time_legit, 48, time_range)
    x_tf, y_tf = _binned_density(time_fraud, 48, time_range)

    fig.add_trace(
        go.Bar(x=x_tl, y=y_tl, name="Legitimate (0)", marker_color=THEME_COLORS["legit"], opacity=0.55, showlegend=False),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(x=x_tf, y=y_tf, name="Fraud (1)", marker_color=THEME_COLORS["fraud"], opacity=0.65, showlegend=False),
        row=1,
        col=2,
    )

    fig.update_layout(
        barmode="overlay",
        title="Transaction Amount and Time Patterns by Class",
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    fig.update_xaxes(title_text="log10(Transaction Amount + 1)", row=1, col=1)
    fig.update_xaxes(title_text="Elapsed Time (Hours)", row=1, col=2)
    fig.update_yaxes(title_text="Relative Density", row=1, col=1)
    fig.update_yaxes(title_text="Relative Density", row=1, col=2)
    return _apply_plotly_white_theme(fig, height=420)


def plot_prf_comparison(
    models_dict: dict[str, Any],
    eval_key: str = "test_tuned",
) -> go.Figure:
    """Grouped bar chart comparing Recall, Precision, and F1-Score across the four models."""
    ordered_keys = [k for k in MODEL_ORDER if k in models_dict]
    model_names = [_short_model_name(k) for k in ordered_keys]

    metric_specs = [
        ("recall", "Recall", "#0F3D75"),
        ("precision", "Precision", "#2563EB"),
        ("f1_score", "F1-Score", "#0D9488"),
    ]

    fig = go.Figure()
    for metric_key, metric_label, color in metric_specs:
        vals = [float(models_dict[k][eval_key][metric_key]) for k in ordered_keys]
        fig.add_trace(
            go.Bar(
                name=metric_label,
                x=model_names,
                y=vals,
                marker_color=color,
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
                textfont=dict(size=10),
                hovertemplate="%{x}<br>" + metric_label + ": %{y:.4f}<extra></extra>",
            )
        )

    fig.update_layout(
        barmode="group",
        title="Recall, Precision, and F1-Score by Model",
        xaxis_title="Machine Learning Model",
        yaxis_title="Score (0 to 1)",
        yaxis=dict(range=[0, 1.19]),
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5,
                    entrywidth=90, entrywidthmode="pixels"),
    )
    fig.update_layout(bargap=0.22, bargroupgap=0.08)
    fig.update_xaxes(tickangle=-18, automargin=True)
    fig = _apply_plotly_white_theme(fig, height=470)
    fig.update_layout(margin=dict(l=55, r=25, t=75, b=115))
    return fig


def plot_auc_comparison(
    models_dict: dict[str, Any],
    metric_key: str,
    title: str,
    yaxis_title: str,
    eval_key: str = "test_tuned",
) -> go.Figure:
    """Bar chart comparing PR-AUC or ROC-AUC across the four models."""
    ordered_keys = [k for k in MODEL_ORDER if k in models_dict]
    names = [_short_model_name(k) for k in ordered_keys]
    vals = [float(models_dict[k][eval_key][metric_key]) for k in ordered_keys]
    colors = [MODEL_COLORS[k] for k in ordered_keys]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=vals,
                marker_color=colors,
                text=[f"{v:.4f}" for v in vals],
                textposition="outside",
                width=0.5,
                hovertemplate="%{x}<br>" + yaxis_title + ": %{y:.4f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Machine Learning Model",
        yaxis_title=yaxis_title,
        yaxis=dict(range=[0, 1.14]),
        showlegend=False,
    )
    return _apply_plotly_white_theme(fig, height=380)


def plot_training_time_comparison(models_dict: dict[str, Any]) -> go.Figure:
    """Bar chart comparing model training time in seconds."""
    ordered_keys = [k for k in MODEL_ORDER if k in models_dict]
    names = [_short_model_name(k) for k in ordered_keys]
    times = [float(models_dict[k]["train_time_seconds"]) for k in ordered_keys]
    colors = [MODEL_COLORS[k] for k in ordered_keys]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=times,
                marker_color=colors,
                text=[f"{t:.2f} s" for t in times],
                textposition="outside",
                width=0.46,
                hovertemplate="%{x}<br>Training Time: %{y:.3f} s<extra></extra>",
            )
        ]
    )
    max_t = max(times) if times else 1.0
    fig.update_layout(
        title="Model Training Time Comparison",
        xaxis_title="Machine Learning Model",
        yaxis_title="Training Time (Seconds)",
        yaxis=dict(range=[0, max_t * 1.25]),
        showlegend=False,
    )
    return _apply_plotly_white_theme(fig, height=370)


def plot_model_comparison_bars(
    models_dict: dict[str, Any],
    eval_key: str = "test_tuned",
) -> go.Figure:
    """Grouped bar chart comparing all four models across fraud evaluation metrics."""
    metric_specs = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-Score"),
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
    ]
    ordered_keys = [k for k in MODEL_ORDER if k in models_dict]
    fig = go.Figure()
    for model_key in ordered_keys:
        m = models_dict[model_key][eval_key]
        vals = [float(m[mk]) for mk, _ in metric_specs]
        fig.add_trace(
            go.Bar(
                name=_short_model_name(model_key),
                x=[lbl for _, lbl in metric_specs],
                y=vals,
                marker_color=MODEL_COLORS[model_key],
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
            )
        )

    fig.update_layout(
        barmode="group",
        title="Multi-Model Fraud Evaluation Metrics Comparison",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1.12]),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    return _apply_plotly_white_theme(fig, height=450)


def plot_roc_curves(
    models_dict: dict[str, Any],
    eval_key: str = "test_tuned",
) -> go.Figure:
    """Combined interactive ROC curve comparison."""
    ordered_keys = [k for k in MODEL_ORDER if k in models_dict]
    fig = go.Figure()
    for model_key in ordered_keys:
        m = models_dict[model_key][eval_key]
        roc = m.get("roc_curve", {})
        fig.add_trace(
            go.Scatter(
                x=roc.get("fpr", []),
                y=roc.get("tpr", []),
                mode="lines",
                name=f"{_short_model_name(model_key)} (AUC = {m['roc_auc']:.4f})",
                line=dict(color=MODEL_COLORS[model_key], width=2.4),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (0.5000)",
            line=dict(color="#94A3B8", width=1.6, dash="dash"),
        )
    )
    fig.update_layout(
        title="ROC Curves Comparison",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Recall)",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.03]),
        legend=dict(x=0.38, y=0.06),
    )
    return _apply_plotly_white_theme(fig, height=420)


def plot_pr_curves(
    models_dict: dict[str, Any],
    baseline_prevalence: float,
    eval_key: str = "test_tuned",
) -> go.Figure:
    """Combined interactive Precision-Recall curves (primary curve for imbalanced fraud data)."""
    ordered_keys = [k for k in MODEL_ORDER if k in models_dict]
    fig = go.Figure()
    for model_key in ordered_keys:
        m = models_dict[model_key][eval_key]
        pr = m.get("pr_curve", {})
        fig.add_trace(
            go.Scatter(
                x=pr.get("recall", []),
                y=pr.get("precision", []),
                mode="lines",
                name=f"{_short_model_name(model_key)} (PR-AUC = {m['pr_auc']:.4f})",
                line=dict(color=MODEL_COLORS[model_key], width=2.4),
            )
        )
    fig.add_hline(
        y=baseline_prevalence,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Baseline Fraud Rate ({baseline_prevalence:.4f})",
        annotation_position="top left",
    )
    fig.update_layout(
        title="Precision-Recall Curves Comparison",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.03]),
        legend=dict(x=0.03, y=0.06),
    )
    return _apply_plotly_white_theme(fig, height=420)


def plot_confusion_matrix_card(
    cm: list[list[int]],
    title: str,
) -> go.Figure:
    """Annotated Plotly heatmap for a 2x2 confusion matrix with readable light shading."""
    arr = np.array(cm, dtype=int)
    row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1)
    pcts = arr / row_sums * 100.0
    text_labels = [
        [f"{arr[i, j]:,}<br>({pcts[i, j]:.1f}%)" for j in range(2)]
        for i in range(2)
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=pcts,
            x=["Predicted Legitimate (0)", "Predicted Fraud (1)"],
            y=["Actual Legitimate (0)", "Actual Fraud (1)"],
            text=text_labels,
            texttemplate="%{text}",
            textfont={"size": 13, "color": "#111827"},
            colorscale=[[0.0, "#F8FAFC"], [0.5, "#DBEAFE"], [1.0, "#93C5FD"]],
            zmin=0,
            zmax=100,
            showscale=False,
        )
    )
    fig.update_layout(title=title)
    fig.update_yaxes(autorange="reversed")
    return _apply_plotly_white_theme(fig, height=320)


def plot_strategy_comparison(strategy_results: dict[str, Any]) -> go.Figure:
    """Compare Class Weighting vs SMOTE across PR-AUC, F1-score, and Recall."""
    cw = strategy_results["class_weighted"]["models"]
    sm = strategy_results["smote"]["models"]
    ordered_keys = [k for k in MODEL_ORDER if k in cw and k in sm]
    names = [_short_model_name(k) for k in ordered_keys]

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("PR-AUC", "F1-Score (Tuned)", "Recall (Tuned)"),
    )
    for col_idx, metric_key in enumerate(["pr_auc", "f1_score", "recall"], start=1):
        cw_vals = [cw[k]["test_tuned"][metric_key] for k in ordered_keys]
        sm_vals = [sm[k]["test_tuned"][metric_key] for k in ordered_keys]
        fig.add_trace(
            go.Bar(
                name="Class Weighting",
                x=names,
                y=cw_vals,
                marker_color="#0F3D75",
                text=[f"{v:.3f}" for v in cw_vals],
                textposition="outside",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )
        fig.add_trace(
            go.Bar(
                name="SMOTE (Train Only)",
                x=names,
                y=sm_vals,
                marker_color="#0D9488",
                text=[f"{v:.3f}" for v in sm_vals],
                textposition="outside",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )
        fig.update_yaxes(range=[0, 1.14], row=1, col=col_idx)

    fig.update_layout(
        barmode="group",
        title="Class Weighting vs. SMOTE Comparison (Test Set)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    return _apply_plotly_white_theme(fig, height=430)


def plot_threshold_sweep(
    val_tuning: dict[str, Any],
    model_name: str,
) -> go.Figure:
    """Plot validation Precision, Recall, and F1-score versus decision threshold."""
    sweep = val_tuning.get("threshold_sweep", [])
    thrs = [p["threshold"] for p in sweep]
    precs = [p["precision"] for p in sweep]
    recs = [p["recall"] for p in sweep]
    f1s = [p["f1_score"] for p in sweep]
    opt_t = float(val_tuning.get("optimal_threshold", 0.5))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=thrs, y=precs, mode="lines", name="Precision", line=dict(color="#2563EB", width=2.2))
    )
    fig.add_trace(
        go.Scatter(x=thrs, y=recs, mode="lines", name="Recall", line=dict(color="#0D9488", width=2.2))
    )
    fig.add_trace(
        go.Scatter(x=thrs, y=f1s, mode="lines", name="F1-Score", line=dict(color="#0F3D75", width=2.8))
    )
    fig.add_vline(
        x=opt_t,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Optimal τ* = {opt_t:.3f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"Validation Threshold Optimization — {model_name}",
        xaxis_title="Decision Threshold",
        yaxis_title="Validation Score",
        yaxis=dict(range=[0, 1.05]),
    )
    return _apply_plotly_white_theme(fig, height=390)
