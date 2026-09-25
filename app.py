import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
MODEL_PATH = ROOT / "artifacts" / "decision_tree.joblib"
LOG_PATH = ROOT / "artifacts" / "logistic_regression.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
)

# ---------- Simple professional styling ----------
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .main-title {
        font-size: 2.25rem;
        font-weight: 650;
        color: #1f2937;
        margin-bottom: 0.25rem;
    }
    .subtitle {
        color: #667085;
        margin-bottom: 1.5rem;
    }
    .result-box {
        border: 1px solid #d9dde3;
        border-radius: 8px;
        padding: 18px 20px;
        background: #ffffff;
    }
    .result-label {
        color: #667085;
        font-size: 0.9rem;
    }
    .result-number {
        color: #1f2937;
        font-size: 1.9rem;
        font-weight: 650;
    }
    .legitimate {
        border-left: 5px solid #16a34a;
        background: #f0fdf4;
        color: #166534;
        padding: 12px 15px;
        border-radius: 6px;
        font-weight: 600;
    }
    .fraud {
        border-left: 5px solid #dc2626;
        background: #fef2f2;
        color: #991b1b;
        padding: 12px 15px;
        border-radius: 6px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_logistic():
    return joblib.load(LOG_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------- Load project files ----------
try:
    data = load_data()
    bundle = load_model()
    load_logistic()  # kept available for the comparison section
    metrics = load_metrics()
except Exception as exc:
    st.error(
        "Project files could not be loaded. Check that data/ and artifacts/ "
        "are present in the project folder."
    )
    st.code(str(exc))
    st.stop()


# ---------- Header ----------
st.markdown(
    '<div class="main-title">Credit Card Fraud Detection</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Machine learning based classification of legitimate and potentially fraudulent transactions.</div>',
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
st.sidebar.header("Transaction Demo")
st.sidebar.caption("Choose a transaction by its row number.")

idx = st.sidebar.number_input(
    "Transaction ID",
    min_value=0,
    max_value=len(data) - 1,
    value=0,
    step=1,
)

show_features = st.sidebar.checkbox("Show transaction features")

# ---------- Selected transaction ----------
row = data.iloc[[int(idx)]]
X_row = row.drop(columns=["Class"])

try:
    transformed = bundle["scaler"].transform(X_row)
    score = float(bundle["model"].predict_proba(transformed)[0, 1])
    threshold = float(bundle["threshold"])
except Exception as exc:
    st.error("Prediction could not be generated.")
    st.code(str(exc))
    st.stop()

prediction = score >= threshold

# ---------- Summary ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Transactions", f"{len(data):,}")
c2.metric("Fraud Cases", f"{int(data['Class'].sum()):,}")
c3.metric("Fraud Rate", f"{data['Class'].mean() * 100:.3f}%")
c4.metric("Selected Amount", f"${float(row['Amount'].iloc[0]):,.2f}")

st.markdown("### Transaction Prediction")

left, right = st.columns(2)

with left:
    st.markdown(
        f"""
        <div class="result-box">
            <div class="result-label">Selected Transaction</div>
            <div class="result-number">{int(idx):,}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    st.markdown(
        f"""
        <div class="result-box">
            <div class="result-label">Fraud Probability</div>
            <div class="result-number">{score * 100:.2f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.caption(
    f"Decision threshold: {threshold:.3f} ({threshold * 100:.1f}%)"
)

if prediction:
    st.markdown(
        '<div class="fraud">Potential Fraud — model score is above the decision threshold.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="legitimate">Legitimate — model score is below the decision threshold.</div>',
        unsafe_allow_html=True,
    )

if show_features:
    st.markdown("### Transaction Features")
    st.dataframe(
        row.drop(columns=["Class"]),
        use_container_width=True,
        hide_index=True,
    )

# ---------- Tabs ----------
st.divider()
tab1, tab2, tab3 = st.tabs(
    ["Model Evaluation", "Dataset", "How It Works"]
)

with tab1:
    st.subheader("Decision Tree Performance")

    m = metrics["decision_tree"]
    a, b, c, d = st.columns(4)
    a.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    b.metric("Average Precision", f"{m['average_precision']:.3f}")
    c.metric("Fraud Precision", f"{m['precision']:.3f}")
    d.metric("Fraud Recall", f"{m['recall']:.3f}")

    st.write("Confusion Matrix")
    cm = pd.DataFrame(
        m["cm"],
        index=["Actual Legitimate", "Actual Fraud"],
        columns=["Predicted Legitimate", "Predicted Fraud"],
    )
    st.dataframe(cm, use_container_width=True)

    st.subheader("Baseline Comparison")
    lm = metrics["logistic_regression"]
    comparison = pd.DataFrame(
        {
            "Model": ["Decision Tree", "Logistic Regression"],
            "ROC-AUC": [m["roc_auc"], lm["roc_auc"]],
            "Average Precision": [
                m["average_precision"],
                lm["average_precision"],
            ],
            "Fraud Precision": [m["precision"], lm["precision"]],
            "Fraud Recall": [m["recall"], lm["recall"]],
            "F1": [m["f1"], lm["f1"]],
        }
    ).set_index("Model")

    st.dataframe(
        comparison.style.format("{:.3f}"),
        use_container_width=True,
    )

with tab2:
    st.subheader("Dataset Overview")
    st.write(
        "The dataset contains anonymized numerical features. "
        "V1–V28 are PCA-transformed features; Time and Amount are retained, "
        "and Class is the target."
    )
    st.dataframe(data.head(20), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Project Workflow")
    st.markdown(
        """
        1. Load transaction data.
        2. Separate input features and the Class target.
        3. Split the data using stratification.
        4. Fit StandardScaler on the training data.
        5. Train the Decision Tree classifier.
        6. Generate a fraud probability.
        7. Compare the probability with the decision threshold.
        8. Evaluate the model using ROC-AUC, Average Precision, precision, recall and F1-score.
        """
    )

st.caption(
    "Minor Project — Credit Card Fraud Detection | "
    "Presented by: Aung Ko Myo, Aniket Sundriyal, Ayush Pratap Singh, Saksham"
)