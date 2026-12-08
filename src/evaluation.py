"""Model evaluation metrics, validation threshold tuning, ranking, and research charts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig_ccfd"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    CHARTS_DIR,
    COMPOSITE_WEIGHTS,
    MODEL_COLORS,
    MODEL_DISPLAY_NAMES,
    MODEL_ORDER,
    STRATEGY_DISPLAY_NAMES,
    THEME_COLORS,
)


def compute_composite_score(metrics: dict[str, Any]) -> float:
    """Weighted fraud detection score emphasizing PR-AUC, F1-score, and Recall."""
    return float(
        COMPOSITE_WEIGHTS["pr_auc"] * metrics["pr_auc"]
        + COMPOSITE_WEIGHTS["f1_score"] * metrics["f1_score"]
        + COMPOSITE_WEIGHTS["recall"] * metrics["recall"]
    )


def select_optimal_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Find the probability threshold on validation data maximizing F1-score."""
    y_arr = np.asarray(y_true, dtype=int)
    prob_arr = np.asarray(y_prob, dtype=float)

    precisions, recalls, thresholds = precision_recall_curve(y_arr, prob_arr)
    # precision_recall_curve returns N+1 precision/recall points for N thresholds
    p_valid = precisions[:-1]
    r_valid = recalls[:-1]
    denom = p_valid + r_valid
    f1_scores = np.divide(
        2.0 * p_valid * r_valid,
        denom,
        out=np.zeros_like(denom, dtype=float),
        where=denom > 0,
    )

    mask = (thresholds >= 0.01) & (thresholds <= 0.99)
    if np.any(mask):
        candidate_indices = np.where(mask)[0]
        best_local = candidate_indices[int(np.argmax(f1_scores[candidate_indices]))]
    elif len(thresholds) > 0:
        best_local = int(np.argmax(f1_scores))
    else:
        return {
            "optimal_threshold": 0.50,
            "val_f1_at_optimal": 0.0,
            "val_precision_at_optimal": 0.0,
            "val_recall_at_optimal": 0.0,
            "threshold_sweep": [],
        }

    optimal_threshold = float(thresholds[best_local])
    best_f1 = float(f1_scores[best_local])
    best_prec = float(p_valid[best_local])
    best_rec = float(r_valid[best_local])

    # Build a clean threshold sweep grid covering both low and high thresholds (0.05..0.995)
    grid = np.unique(
        np.round(
            np.concatenate(
                [
                    np.linspace(0.05, 0.90, 18),
                    np.linspace(0.91, 0.995, 18),
                    np.array([optimal_threshold]),
                ]
            ),
            4,
        )
    )
    sweep_points: list[dict[str, float]] = []
    for thr in grid:
        preds = (prob_arr >= thr).astype(int)
        sweep_points.append(
            {
                "threshold": float(thr),
                "precision": round(float(precision_score(y_arr, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_arr, preds, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_arr, preds, zero_division=0)), 4),
            }
        )

    return {
        "optimal_threshold": round(optimal_threshold, 6),
        "val_f1_at_optimal": round(best_f1, 6),
        "val_precision_at_optimal": round(best_prec, 6),
        "val_recall_at_optimal": round(best_rec, 6),
        "threshold_sweep": sweep_points,
    }


def _downsample_xy(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int = 180,
) -> tuple[list[float], list[float]]:
    """Downsample curve arrays uniformly while preserving exact endpoints."""
    n = len(x)
    if n <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    return (
        [round(float(x[i]), 5) for i in idx],
        [round(float(y[i]), 5) for i in idx],
    )


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    include_curves: bool = True,
) -> dict[str, Any]:
    """Compute full classification and imbalanced fraud metrics for a threshold."""
    y_arr = np.asarray(y_true, dtype=int)
    prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (prob_arr >= threshold).astype(int)

    acc = float(accuracy_score(y_arr, y_pred))
    prec = float(precision_score(y_arr, y_pred, zero_division=0))
    rec = float(recall_score(y_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_arr, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_arr, prob_arr))
    pr_auc = float(average_precision_score(y_arr, prob_arr))

    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    metrics: dict[str, Any] = {
        "threshold": round(float(threshold), 6),
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    metrics["composite_score"] = round(compute_composite_score(metrics), 6)

    if include_curves:
        fpr, tpr, _ = roc_curve(y_arr, prob_arr)
        pr_prec, pr_rec, _ = precision_recall_curve(y_arr, prob_arr)
        fpr_ds, tpr_ds = _downsample_xy(fpr, tpr, max_points=180)
        # precision_recall_curve outputs decreasing recall; reverse so x=recall ascends
        pr_rec_ds, pr_prec_ds = _downsample_xy(pr_rec[::-1], pr_prec[::-1], max_points=180)
        metrics["roc_curve"] = {"fpr": fpr_ds, "tpr": tpr_ds}
        metrics["pr_curve"] = {"recall": pr_rec_ds, "precision": pr_prec_ds}

    return metrics


def select_best_model(
    models_results: dict[str, dict[str, Any]],
    eval_key: str = "test_tuned",
) -> str:
    """Rank models by composite fraud score (PR-AUC, F1, Recall), never Accuracy alone."""
    def _rank_tuple(model_key: str) -> tuple[float, float, float, float]:
        m = models_results[model_key][eval_key]
        return (
            float(m["composite_score"]),
            float(m["pr_auc"]),
            float(m["f1_score"]),
            float(m["recall"]),
        )

    return max(models_results.keys(), key=_rank_tuple)


def _setup_research_plot_style() -> None:
    """Apply clean white and dark-blue publication styling to Matplotlib."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#0F172A",
            "axes.titlecolor": "#0F3D75",
            "axes.titleweight": "bold",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.size": 10,
        }
    )


def generate_all_charts(
    df_raw: pd.DataFrame,
    target_col: str,
    strategy_results: dict[str, dict[str, Any]],
    raw_curves: dict[str, dict[str, dict[str, np.ndarray]]],
    primary_strategy: str = "class_weighted",
    charts_dir: Path = CHARTS_DIR,
) -> dict[str, str]:
    """Generate and save 300-DPI research charts for the dataset and model results."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    _setup_research_plot_style()
    saved_paths: dict[str, str] = {}

    # 1. Class distribution chart
    counts = df_raw[target_col].value_counts().sort_index()
    legit_n = int(counts.get(0, 0))
    fraud_n = int(counts.get(1, 0))
    total_n = max(legit_n + fraud_n, 1)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    labels = ["Legitimate (0)", "Fraud (1)"]
    vals = [legit_n, fraud_n]
    colors = [THEME_COLORS["legit"], THEME_COLORS["fraud"]]

    bars0 = axes[0].bar(labels, vals, color=colors, width=0.52, edgecolor="#0F172A", linewidth=0.6)
    axes[0].set_title("Transaction Class Distribution (Linear Scale)")
    axes[0].set_ylabel("Number of Transactions")
    for bar, val in zip(bars0, vals):
        pct = val / total_n * 100.0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.015,
            f"{val:,}\n({pct:.3f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )
    axes[0].set_ylim(0, max(vals) * 1.18)

    bars1 = axes[1].bar(labels, vals, color=colors, width=0.52, edgecolor="#0F172A", linewidth=0.6)
    axes[1].set_yscale("log")
    axes[1].set_title("Transaction Class Distribution (Log Scale)")
    axes[1].set_ylabel("Transactions (Log Scale)")
    for bar, val in zip(bars1, vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.2,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    axes[1].set_ylim(1, max(vals) * 3.5)

    fig.suptitle(
        f"Dataset Imbalance Overview (Total = {total_n:,} | Ratio = {legit_n / max(fraud_n, 1):.1f}:1)",
        fontsize=12,
        fontweight="bold",
        color="#0F3D75",
    )
    fig.tight_layout()
    p_class = charts_dir / "class_distribution.png"
    fig.savefig(p_class, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths["class_distribution"] = str(p_class)

    # 2. Amount & Time distribution by class (if columns exist)
    if "Amount" in df_raw.columns and "Time" in df_raw.columns:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        legit_df = df_raw[df_raw[target_col] == 0]
        fraud_df = df_raw[df_raw[target_col] == 1]

        axes[0].hist(
            np.log10(legit_df["Amount"] + 1.0),
            bins=45,
            density=True,
            alpha=0.55,
            color=THEME_COLORS["legit"],
            label="Legitimate (0)",
        )
        axes[0].hist(
            np.log10(fraud_df["Amount"] + 1.0),
            bins=35,
            density=True,
            alpha=0.65,
            color=THEME_COLORS["fraud"],
            label="Fraud (1)",
        )
        axes[0].set_title("Log10(Amount + 1) Density by Class")
        axes[0].set_xlabel("log10(Transaction Amount + 1)")
        axes[0].set_ylabel("Density")
        axes[0].legend(frameon=True)

        axes[1].hist(
            legit_df["Time"] / 3600.0,
            bins=48,
            density=True,
            alpha=0.55,
            color=THEME_COLORS["legit"],
            label="Legitimate (0)",
        )
        axes[1].hist(
            fraud_df["Time"] / 3600.0,
            bins=48,
            density=True,
            alpha=0.65,
            color=THEME_COLORS["fraud"],
            label="Fraud (1)",
        )
        axes[1].set_title("Transaction Time Distribution (Hours) by Class")
        axes[1].set_xlabel("Elapsed Time (Hours)")
        axes[1].set_ylabel("Density")
        axes[1].legend(frameon=True)

        fig.tight_layout()
        p_amt = charts_dir / "amount_time_distribution.png"
        fig.savefig(p_amt, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved_paths["amount_time_distribution"] = str(p_amt)

    primary_models = strategy_results[primary_strategy]["models"]
    primary_curves = raw_curves[primary_strategy]
    ordered_keys = [k for k in MODEL_ORDER if k in primary_models]

    # 3. Model performance comparison bar chart (validation-tuned threshold metrics)
    metric_keys = ["precision", "recall", "f1_score", "roc_auc", "pr_auc"]
    metric_labels = ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(metric_keys))
    width = 0.19

    fig, ax = plt.subplots(figsize=(12, 5.2))
    for idx, model_key in enumerate(ordered_keys):
        vals = [primary_models[model_key]["test_tuned"][m] for m in metric_keys]
        offset = (idx - (len(ordered_keys) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=MODEL_DISPLAY_NAMES[model_key],
            color=MODEL_COLORS[model_key],
            edgecolor="#FFFFFF",
            linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.012,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(
        f"Model Performance Comparison ({STRATEGY_DISPLAY_NAMES[primary_strategy]}, Tuned Threshold)"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, frameon=True)
    fig.tight_layout()
    p_bar = charts_dir / "model_comparison_bar.png"
    fig.savefig(p_bar, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths["model_comparison_bar"] = str(p_bar)

    # 4. Combined ROC curves
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for model_key in ordered_keys:
        fpr = primary_curves[model_key]["fpr"]
        tpr = primary_curves[model_key]["tpr"]
        auc_val = primary_models[model_key]["test_tuned"]["roc_auc"]
        ax.plot(
            fpr,
            tpr,
            lw=2.2,
            color=MODEL_COLORS[model_key],
            label=f"{MODEL_DISPLAY_NAMES[model_key]} (ROC-AUC = {auc_val:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", lw=1.4, color="#64748B", label="Random Baseline (0.5000)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(f"ROC Curves Comparison ({STRATEGY_DISPLAY_NAMES[primary_strategy]})")
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    p_roc = charts_dir / "roc_curves.png"
    fig.savefig(p_roc, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths["roc_curves"] = str(p_roc)

    # 5. Combined Precision-Recall curves
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for model_key in ordered_keys:
        rec = primary_curves[model_key]["pr_recall"]
        prec = primary_curves[model_key]["pr_precision"]
        pr_auc_val = primary_models[model_key]["test_tuned"]["pr_auc"]
        ax.plot(
            rec,
            prec,
            lw=2.2,
            color=MODEL_COLORS[model_key],
            label=f"{MODEL_DISPLAY_NAMES[model_key]} (PR-AUC = {pr_auc_val:.4f})",
        )
    baseline_rate = fraud_n / total_n
    ax.axhline(
        baseline_rate,
        linestyle="--",
        lw=1.3,
        color="#DC2626",
        label=f"No-Skill Prevalence ({baseline_rate:.4f})",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Recall (True Positive Rate)")
    ax.set_ylabel("Precision (Positive Predictive Value)")
    ax.set_title(
        f"Precision-Recall Curves ({STRATEGY_DISPLAY_NAMES[primary_strategy]})"
    )
    ax.legend(loc="lower left", frameon=True, fontsize=9)
    fig.tight_layout()
    p_pr = charts_dir / "pr_curves.png"
    fig.savefig(p_pr, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths["pr_curves"] = str(p_pr)

    # 6. 2x2 Confusion Matrices
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8))
    for ax, model_key in zip(axes.ravel(), ordered_keys):
        tuned_m = primary_models[model_key]["test_tuned"]
        cm = np.array(tuned_m["confusion_matrix"], dtype=int)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_pct = cm / row_sums * 100.0
        annot = np.empty_like(cm, dtype=object)
        for i in range(2):
            for j in range(2):
                annot[i, j] = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"

        sns.heatmap(
            cm_pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            ax=ax,
            vmin=0,
            vmax=100,
            linewidths=0.8,
            linecolor="#CBD5E1",
            xticklabels=["Pred Legit (0)", "Pred Fraud (1)"],
            yticklabels=["Actual Legit (0)", "Actual Fraud (1)"],
            annot_kws={"size": 9.5, "weight": "bold"},
        )
        ax.set_title(
            f"{MODEL_DISPLAY_NAMES[model_key]}\n(Thr={tuned_m['threshold']:.3f} | F1={tuned_m['f1_score']:.3f} | Recall={tuned_m['recall']:.3f})",
            fontsize=10,
        )

    fig.suptitle(
        f"Test-Set Confusion Matrices ({STRATEGY_DISPLAY_NAMES[primary_strategy]})",
        fontsize=12.5,
        fontweight="bold",
        color="#0F3D75",
    )
    fig.tight_layout()
    p_cm = charts_dir / "confusion_matrices.png"
    fig.savefig(p_cm, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths["confusion_matrices"] = str(p_cm)

    # 7. Validation threshold tuning curves
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
    for ax, model_key in zip(axes.ravel(), ordered_keys):
        val_info = primary_models[model_key]["validation_tuning"]
        sweep = val_info["threshold_sweep"]
        if sweep:
            thrs = [p["threshold"] for p in sweep]
            precs = [p["precision"] for p in sweep]
            recs = [p["recall"] for p in sweep]
            f1s = [p["f1_score"] for p in sweep]
            ax.plot(thrs, precs, label="Precision", color="#2563EB", lw=1.8)
            ax.plot(thrs, recs, label="Recall", color="#0D9488", lw=1.8)
            ax.plot(thrs, f1s, label="F1-Score", color="#0F3D75", lw=2.3)
            opt_t = val_info["optimal_threshold"]
            ax.axvline(
                opt_t,
                color="#DC2626",
                linestyle="--",
                lw=1.6,
                label=f"Optimal τ* = {opt_t:.3f}",
            )
        ax.set_title(MODEL_DISPLAY_NAMES[model_key], fontsize=10.5)
        ax.set_xlabel("Decision Threshold")
        ax.set_ylabel("Validation Score")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="best", fontsize=8, frameon=True)

    fig.suptitle(
        "Validation-Set Threshold Optimization Curves (Precision, Recall & F1-Score)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F3D75",
    )
    fig.tight_layout()
    p_thr = charts_dir / "threshold_tuning_curves.png"
    fig.savefig(p_thr, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths["threshold_tuning_curves"] = str(p_thr)

    # 8. Imbalance strategy comparison (Class-Weighted vs SMOTE) if both exist
    if "class_weighted" in strategy_results and "smote" in strategy_results:
        cw_models = strategy_results["class_weighted"]["models"]
        sm_models = strategy_results["smote"]["models"]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
        comp_metrics = [
            ("pr_auc", "PR-AUC (Average Precision)"),
            ("f1_score", "F1-Score (Tuned)"),
            ("recall", "Recall / Sensitivity (Tuned)"),
        ]
        x_m = np.arange(len(ordered_keys))
        bar_w = 0.35
        short_names = ["LogReg", "DecisionTree", "RandomForest", "XGBoost"]

        for ax, (m_key, m_title) in zip(axes, comp_metrics):
            cw_vals = [cw_models[k]["test_tuned"][m_key] for k in ordered_keys]
            sm_vals = [sm_models[k]["test_tuned"][m_key] for k in ordered_keys]
            b1 = ax.bar(
                x_m - bar_w / 2,
                cw_vals,
                bar_w,
                label="Class Weighting",
                color="#0F3D75",
            )
            b2 = ax.bar(
                x_m + bar_w / 2,
                sm_vals,
                bar_w,
                label="SMOTE (Train Only)",
                color="#0D9488",
            )
            for bar, v in list(zip(b1, cw_vals)) + list(zip(b2, sm_vals)):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#0F172A",
                )
            ax.set_xticks(x_m)
            ax.set_xticklabels(short_names, rotation=12, fontweight="bold")
            ax.set_ylim(0, 1.12)
            ax.set_title(m_title, fontsize=10.5)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.05),
            ncol=2,
            frameon=True,
            fontsize=9.5,
        )
        fig.suptitle(
            "Imbalance Handling Experiment: Class Weighting vs. SMOTE (Test Set)",
            fontsize=12.5,
            fontweight="bold",
            color="#0F3D75",
        )
        fig.tight_layout(rect=[0, 0.04, 1, 0.96])
        p_imb = charts_dir / "imbalance_strategy_comparison.png"
        fig.savefig(p_imb, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved_paths["imbalance_strategy_comparison"] = str(p_imb)

    return saved_paths
