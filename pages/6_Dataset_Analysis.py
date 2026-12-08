"""Dataset Analysis page: class distribution, missing values, duplicates, and feature distributions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import (
    plot_amount_and_time_distributions,
    plot_class_distribution,
)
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

configure_page(page_title="Dataset Analysis | Credit Card Fraud Detection", page_icon=":material/bar_chart:")
apply_custom_theme()
metrics_data = load_metrics_report()

render_page_header(
    title="Dataset Analysis",
    subtitle="Exploratory audit of class imbalance, data quality, transaction amounts, and timing patterns.",
    kicker=None,
    centered=True,
)


@st.cache_data(show_spinner="Inspecting dataset...")
def _load_cached_data() -> tuple[pd.DataFrame, dict]:
    return load_and_inspect_dataset()


try:
    df_raw, info = _load_cached_data()
except DatasetValidationError as exc:
    st.error(f"**Dataset Validation Error:** {exc}")
    st.stop()
except Exception as exc:
    st.error(f"Unexpected error while reading dataset: {exc}")
    st.stop()

# High-level audit metrics
m1, m2, m3, m4 = st.columns(4)
with m1:
    render_kpi_card("Dataset Rows", f"{info['n_rows']:,}", f"{info['n_columns']} columns ({info['n_features']} features)")
with m2:
    render_kpi_card("Missing Values", f"{info['missing_values_total']:,}", f"Infinite values: {info['numeric_inf_count']:,}")
with m3:
    render_kpi_card(
        "Duplicate Records",
        f"{info['duplicate_rows_total']:,}",
        f"Legit: {info['duplicate_by_class']['0']:,} | Fraud: {info['duplicate_by_class']['1']:,}",
    )
with m4:
    render_kpi_card(
        "Imbalance Ratio",
        f"{info['imbalance_ratio']:.2f} : 1",
        f"Fraud share: {info['fraud_percentage']:.4f}%",
    )

unique_rows = info["n_rows"] - info["duplicate_rows_total"]
render_callout_note(
    f"The dataset contains <strong>{info['n_rows']:,}</strong> transactions and "
    f"<strong>{info['n_columns']}</strong> columns with <strong>{info['missing_values_total']:,}</strong> missing values. "
    f"Before model training, <strong>{info['duplicate_rows_total']:,}</strong> exact duplicate rows are removed from "
    f"an in-memory copy, leaving <strong>{unique_rows:,}</strong> unique transactions so identical records "
    "cannot leak across training, validation, and test splits."
)

# 1. Class Distribution
render_section_heading("1. Class Distribution")
scale_choice = st.radio(
    "Chart Y-Axis Scale",
    options=["Linear Scale", "Logarithmic Scale"],
    horizontal=True,
)
st.caption(
    "On a linear scale, the fraud bar is barely visible compared to legitimate transactions; "
    "switching to a logarithmic scale makes both classes easy to compare visually."
)

c_dist1, c_dist2 = st.columns([1.25, 1.0])
with c_dist1:
    st.plotly_chart(
        plot_class_distribution(info["class_counts"], log_scale=(scale_choice == "Logarithmic Scale")),
        width="stretch",
    )
with c_dist2:
    dist_table = pd.DataFrame(
        [
            {
                "Class Label": "0 — Legitimate",
                "Count": f"{info['class_counts']['0']:,}",
                "Percentage (%)": f"{info['legit_percentage']:.4f}%",
            },
            {
                "Class Label": "1 — Fraudulent",
                "Count": f"{info['class_counts']['1']:,}",
                "Percentage (%)": f"{info['fraud_percentage']:.4f}%",
            },
            {
                "Class Label": "Total",
                "Count": f"{info['n_rows']:,}",
                "Percentage (%)": "100.0000%",
            },
        ]
    )
    st.dataframe(dist_table, width="stretch", hide_index=True)

    if metrics_data and "split_summary" in metrics_data:
        sp = metrics_data["split_summary"]
        st.markdown("**Stratified Data Split (After Deduplication)**")
        split_df = pd.DataFrame(
            [
                {
                    "Split": label,
                    "Rows": f"{sp[key]['total']:,}",
                    "Fraud Cases": sp[key]["fraud"],
                    "Fraud %": f"{sp[key]['fraud_pct']:.4f}%",
                }
                for label, key in (("Train (60%)", "train"), ("Validation (20%)", "validation"), ("Test (20%)", "test"))
            ]
        )
        st.dataframe(split_df, width="stretch", hide_index=True)
        st.caption(
            "Stratified splitting preserves the same fraud proportion across the training, validation, and test partitions."
        )

# 2. Missing Values & Duplicate Audit
render_section_heading("2. Missing Values & Duplicate Audit")
aud1, aud2 = st.columns(2)
with aud1:
    with st.container(border=True):
        st.markdown("**Missing Values Check**")
        if info["missing_values_total"] == 0:
            st.success("No missing (NaN) values found in any of the 31 columns.")
        else:
            missing_df = pd.DataFrame(
                [{"Column": col, "Missing Count": cnt} for col, cnt in info["missing_by_column"].items()]
            )
            st.dataframe(missing_df, width="stretch", hide_index=True)
        st.caption(
            "Median imputation fitted on the training split safely handles any missing numeric values during inference."
        )

with aud2:
    with st.container(border=True):
        st.markdown("**Duplicate Records Audit**")
        dup_df = pd.DataFrame(
            [
                {"Category": "Total Exact Duplicate Rows", "Count": f"{info['duplicate_rows_total']:,}"},
                {"Category": "Legitimate Duplicates (Class 0)", "Count": f"{info['duplicate_by_class']['0']:,}"},
                {"Category": "Fraud Duplicates (Class 1)", "Count": f"{info['duplicate_by_class']['1']:,}"},
                {"Category": "Unique Rows Used for Training/Eval", "Count": f"{unique_rows:,}"},
            ]
        )
        st.dataframe(dup_df, width="stretch", hide_index=True)
        st.caption(
            "The raw CSV in `data/` is never modified; deduplication happens only in memory before splitting."
        )

# 3. Feature Analysis
render_section_heading("3. Transaction Amount & Time Analysis")
if info["class_amount_stats"]:
    amt = info["class_amount_stats"]
    st.markdown("**Transaction Amount Breakdown by Class**")
    amt_df = pd.DataFrame(
        [
            {
                "Class": "Legitimate (0)",
                "Count": f"{amt['legitimate']['count']:,}",
                "Mean ($)": round(amt["legitimate"]["mean"], 2),
                "Median ($)": round(amt["legitimate"]["median"], 2),
                "Std Dev": round(amt["legitimate"]["std"], 2),
                "Min ($)": round(amt["legitimate"]["min"], 2),
                "Max ($)": round(amt["legitimate"]["max"], 2),
            },
            {
                "Class": "Fraud (1)",
                "Count": f"{amt['fraud']['count']:,}",
                "Mean ($)": round(amt["fraud"]["mean"], 2),
                "Median ($)": round(amt["fraud"]["median"], 2),
                "Std Dev": round(amt["fraud"]["std"], 2),
                "Min ($)": round(amt["fraud"]["min"], 2),
                "Max ($)": round(amt["fraud"]["max"], 2),
            },
        ]
    )
    st.dataframe(amt_df, width="stretch", hide_index=True)
    st.caption(
        f"Fraudulent transactions have a lower median amount (${amt['fraud']['median']:.2f}) than legitimate ones "
        f"(${amt['legitimate']['median']:.2f}), while their average amount is higher (${amt['fraud']['mean']:.2f} vs. "
        f"${amt['legitimate']['mean']:.2f}), showing that fraud includes both small test charges and high-value transactions."
    )

if "Amount" in df_raw.columns and "Time" in df_raw.columns:
    st.plotly_chart(
        plot_amount_and_time_distributions(df_raw, info["target_column"]),
        width="stretch",
    )
    st.caption(
        "Left: Log-transformed transaction amounts compress extreme values so small and large charges can be compared together. "
        "Right: Transaction timing spans roughly 48 hours from the first recorded transaction."
    )

tab_summary, tab_preview = st.tabs(["Feature Summary Statistics", "Sample Rows Preview"])
with tab_summary:
    stats_rows = [
        {
            "Feature": col,
            "Type": info["dtypes"][col],
            "Min": round(vals["min"], 4),
            "25%": round(vals["q25"], 4),
            "Median": round(vals["median"], 4),
            "Mean": round(vals["mean"], 4),
            "75%": round(vals["q75"], 4),
            "Max": round(vals["max"], 4),
            "Std Dev": round(vals["std"], 4),
        }
        for col, vals in info["feature_summary"].items()
    ]
    st.dataframe(pd.DataFrame(stats_rows), width="stretch", hide_index=True)

with tab_preview:
    filter_choice = st.selectbox(
        "Select Rows to Preview",
        options=["First 10 Rows", "Fraud Sample Rows (Class = 1)", "Legitimate Sample Rows (Class = 0)"],
    )
    if filter_choice.startswith("Fraud"):
        st.dataframe(df_raw[df_raw[info["target_column"]] == 1].head(15), width="stretch")
    elif filter_choice.startswith("Legitimate"):
        st.dataframe(df_raw[df_raw[info["target_column"]] == 0].head(15), width="stretch")
    else:
        st.dataframe(df_raw.head(10), width="stretch")
