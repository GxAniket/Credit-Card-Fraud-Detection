"""Main Streamlit entrypoint with 6-page navigation and Project Home Page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import PROJECT_LOGO_PATH
from src.ui_theme import (
    PROJECT_META,
    apply_custom_theme,
    configure_page,
    render_college_info_section,
    render_logo,
    render_section_heading,
)

configure_page(
    page_title="Credit Card Fraud Detection | B.Tech Minor Project",
    page_icon=":material/security:",
)
apply_custom_theme()


def render_home() -> None:
    """Page 1: Clean Home page following the academic layout sequence."""
    # 1. Credit Card Fraud Detection project logo (only project logo in hero)
    render_logo(
        PROJECT_LOGO_PATH,
        width_px=320,
        align="center",
        alt_text="Credit Card Fraud Detection Project Logo",
        margin_bottom="0.25rem",
    )

    # 2. Prominent project title below the project logo
    st.markdown(
        f'<h1 class="home-hero-title">{PROJECT_META["project_title"]}</h1>',
        unsafe_allow_html=True,
    )

    # 3 & 4. Project Introduction & Project Purpose
    intro_col, purp_col = st.columns(2)
    with intro_col:
        render_section_heading("Project Introduction")
        st.write(
            "This project uses supervised machine learning to identify potentially fraudulent "
            "credit card transactions from anonymized transaction data. By analyzing patterns in "
            "transaction timing, amount, and transformed behavioral features, the application "
            "compares multiple classification models and supports interactive fraud prediction."
        )
    with purp_col:
        render_section_heading("Project Purpose")
        st.write(
            "In financial transaction records, legitimate payments far outnumber fraudulent ones, "
            "creating severe class imbalance where standard accuracy can be misleading. The purpose "
            "of this project is to evaluate four machine learning models using appropriate imbalance "
            "strategies and evaluation metrics so fraud is detected effectively with fewer false alarms."
        )

    # 5. Key features (implemented features only)
    render_section_heading("Key Features")
    kf1, kf2 = st.columns(2)
    with kf1:
        st.markdown(
            """
            - **Dataset analysis and visualisation:** Inspect transaction counts, class imbalance, missing values, duplicates, and feature distributions.
            - **Fraud and legitimate transaction analysis:** Compare transaction behavior and amounts across legitimate and fraudulent records.
            - **Comparison of four machine learning models:** Train and compare Logistic Regression, Decision Tree, Random Forest, and XGBoost.
            """
        )
    with kf2:
        st.markdown(
            """
            - **Model performance evaluation:** Review Recall, Precision, F1-Score, PR-AUC, ROC-AUC, training time, and confusion matrices.
            - **Fraud prediction:** Run single transaction prediction and bulk CSV prediction with selectable models and thresholds.
            """
        )

    # 6. Models used
    render_section_heading("Models Used")
    m_cols = st.columns(4)
    model_items = [
        ("Logistic Regression", "Linear classification baseline"),
        ("Decision Tree", "Rule-based tree classifier"),
        ("Random Forest", "Ensemble of decision trees"),
        ("XGBoost", "Gradient boosted trees"),
    ]
    for col, (name, role) in zip(m_cols, model_items):
        with col:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(role)

    # 7. Project team & university information
    render_section_heading("Project Team & University Information")
    team_df = pd.DataFrame(PROJECT_META["team"])
    st.dataframe(team_df, width="stretch", hide_index=True)

    render_college_info_section(show_border=True, logo_width=145)

    # Start the interactive prediction workflow directly.
    _, btn_col, _ = st.columns([1.6, 1.0, 1.6])
    with btn_col:
        if st.button("Start", type="primary", width="stretch", key="home_start_btn"):
            st.switch_page(prediction_page)


home_page = st.Page(render_home, title="Home", icon=":material/home:", default=True)
dashboard_page = st.Page("pages/1_Dashboard.py", title="Dashboard", icon=":material/dashboard:")
dataset_page = st.Page("pages/6_Dataset_Analysis.py", title="Dataset Analysis", icon=":material/bar_chart:")
comparison_page = st.Page("pages/2_Model_Comparison.py", title="Model Comparison", icon=":material/balance:")
prediction_page = st.Page("pages/3_Prediction.py", title="Prediction", icon=":material/search:")
about_page = st.Page("pages/5_About_Project.py", title="About Project", icon=":material/info:")

pg = st.navigation(
    [home_page, dashboard_page, dataset_page, comparison_page, prediction_page, about_page]
)
pg.run()
