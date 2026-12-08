# Credit Card Fraud Detection Using Multiple Machine Learning Models

**B.Tech Minor Project**  
**Institution:** Uttaranchal University, Dehradun  
**Department:** Computer Science and Engineering  

### Project Team
1. **Aniket Sundriyal**
2. **Aung Ko Myo**
3. **Shaksham Aswal**
4. **Ayush Pratap Singh**

---

## Overview

This project presents a comparative empirical machine learning study and interactive **Streamlit** application for detecting fraudulent credit card transactions under severe class imbalance. Rather than claiming a novel algorithm, the project focuses on a reproducible, leak-free experimental pipeline comparing **Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost** alongside **Class Weighting**, **SMOTE (applied strictly to training data)**, and **validation-based threshold optimization**.

---

## Project Folder Structure

```text
credit-card-fraud-detection/
├── .streamlit/
│   └── config.toml                # Light theme with blue & grey accents
├── app.py                         # Main Streamlit entrypoint (Home + 6-page navigation)
├── train_model.py                 # CLI script to inspect data, train models, evaluate, save charts
├── requirements.txt               # Python package dependencies
├── README.md                      # Setup and execution guide
├── data/
│   └── creditcard.csv             # Uploaded dataset (never modified or overwritten)
├── models/
│   ├── model_registry.json        # Saved model paths, thresholds, and feature schema
│   ├── *.joblib                   # Primary trained pipelines
│   ├── class_weighted/            # Class-weighted model pipelines
│   └── smote/                     # SMOTE-trained model pipelines
├── results/
│   ├── metrics.json               # Real experimental metrics, ROC/PR curves, split stats
│   ├── sample_transactions.json   # Anonymized hold-out test samples for UI demo
│   ├── sample_bulk_test.csv       # 50-row hold-out test CSV for bulk prediction testing
│   └── charts/                    # 300-DPI Matplotlib/Seaborn figures for report/slides
├── src/
│   ├── config.py                  # Paths, seeds, and metric weights
│   ├── data_loader.py             # CSV auto-detection, validation, and exploratory inspection
│   ├── preprocessing.py           # Deduplication, stratified split, scaling, SMOTE
│   ├── model_training.py          # Model training and pipeline serialization
│   ├── evaluation.py              # Metrics, validation threshold tuning, chart generation
│   ├── prediction.py              # Persisted pipeline loading and single/bulk inference
│   ├── charts.py                  # Interactive Plotly visualizations
│   └── ui_theme.py                # Academic UI styling and project metadata
└── pages/
    ├── 1_Dashboard.py             # Dataset KPIs, simple charts & workflow explanation
    ├── 2_Model_Comparison.py      # 4-model metrics table, ROC/PR curves, confusion matrices
    ├── 3_Prediction.py            # Single transaction + Bulk CSV prediction tabs
    ├── 4_Bulk_Prediction.py       # Standalone bulk CSV prediction page
    ├── 5_About_Project.py         # Problem statement, methodology, algorithms, team & scope
    └── 6_Dataset_Analysis.py      # Class distribution, missing values, duplicates & feature analysis
```

---

## Observed Experimental Results (`creditcard.csv`)

- **Dataset:** `284,807` transactions (`284,315` Legitimate, `492` Fraud = `0.1727%`, `0` missing values, `1,081` exact duplicates removed before splitting -> `283,726` unique rows).
- **Stratified Split (`random_state=42`):** Train = `170,235` (`284` fraud), Validation = `56,745` (`94` fraud), Test = `56,746` (`95` fraud).
- **Best Overall Model:** **XGBoost Classifier (Class-Weighted Learning)** — `PR-AUC = 0.8278`, `F1-Score = 0.8434`, `Recall = 0.7368`, `Precision = 0.9859`, `ROC-AUC = 0.9766` (Composite Score = `0.8143`).

| Strategy | Model | Optimal Thr* | PR-AUC | ROC-AUC | F1-Score | Recall | Precision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Class-Weighted | Logistic Regression | 0.988 | 0.6865 | 0.9646 | 0.6818 | 0.7895 | 0.6000 |
| Class-Weighted | Decision Tree Classifier | 0.949 | 0.5629 | 0.8988 | 0.6635 | 0.7263 | 0.6106 |
| Class-Weighted | Random Forest Classifier | 0.291 | 0.8085 | 0.9331 | 0.8324 | 0.7579 | 0.9231 |
| Class-Weighted | **XGBoost Classifier** | **0.910** | **0.8278** | **0.9766** | **0.8434** | **0.7368** | **0.9859** |
| SMOTE (Train Only) | Logistic Regression | 0.990 | 0.6771 | 0.9572 | 0.6726 | 0.7895 | 0.5859 |
| SMOTE (Train Only) | Decision Tree Classifier | 0.988 | 0.5212 | 0.9015 | 0.6869 | 0.7158 | 0.6602 |
| SMOTE (Train Only) | Random Forest Classifier | 0.806 | 0.8042 | 0.9664 | 0.7901 | 0.6737 | 0.9552 |
| SMOTE (Train Only) | XGBoost Classifier | 0.989 | 0.8090 | 0.9710 | 0.8221 | 0.7053 | 0.9853 |

---

## Installation & Execution Commands

Navigate to the project directory:

```powershell
cd "D:\Minor project\Final Project\credit-card-fraud-detection"
```

1. **Install dependencies** (skip if already installed):
```powershell
python -m pip install -r requirements.txt
```

2. **(Optional) Re-run model training & chart generation**:
```powershell
python train_model.py
```

3. **Launch the Streamlit application**:
```powershell
python -m streamlit run app.py
```

Open the URL printed in the terminal (by default `http://localhost:8501`) in your browser.
