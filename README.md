# Credit Card Fraud Detection

Academic minor project for B.Tech CSE.

## Dataset
Place `creditcard.csv` inside `data/`.
The dataset used in this project contains 284,807 transactions and 492 fraud cases.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

If you replace the dataset, retrain:
```bash
python train_model.py
```

## Project structure
- `app.py` — Streamlit demo dashboard
- `train_model.py` — training/evaluation pipeline
- `data/creditcard.csv` — dataset (not included in the lightweight ZIP)
- `artifacts/` — trained models and metrics
- `assets/` — presentation charts
- `VIVA_QA.md` — viva preparation

## Models
- Decision Tree: primary model
- Logistic Regression: baseline comparison

## Evaluation
Because fraud is highly imbalanced, the project emphasizes ROC-AUC, Average Precision, precision, recall and F1-score rather than accuracy alone.

## Important academic note
The provided starter script used an RBF SVM on the full 284k-row dataset. That can be computationally expensive. This ready-to-demo version uses a Decision Tree plus Logistic Regression baseline so the project can train and run reliably on a normal college laptop.
