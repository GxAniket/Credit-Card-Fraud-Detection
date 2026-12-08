"""Model loading, input validation, and single/bulk transaction inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    METRICS_FILE,
    MODEL_DISPLAY_NAMES,
    REGISTRY_FILE,
    SAMPLES_FILE,
)


class PredictionError(ValueError):
    """Raised when saved models are missing or uploaded prediction data is invalid."""


def load_model_registry(registry_path: Path = REGISTRY_FILE) -> dict[str, Any]:
    """Load saved model registry metadata."""
    if not registry_path.exists():
        raise PredictionError(
            "Model registry not found. Run 'python train_model.py' first to train models "
            "and generate saved artifacts in 'models/'."
        )
    return json.loads(registry_path.read_text(encoding="utf-8"))


def load_metrics_report(metrics_path: Path = METRICS_FILE) -> dict[str, Any] | None:
    """Load saved training and evaluation metrics JSON if available."""
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def load_sample_transactions(samples_path: Path = SAMPLES_FILE) -> dict[str, Any] | None:
    """Load saved feature statistics and anonymized hold-out sample transactions."""
    if not samples_path.exists():
        return None
    return json.loads(samples_path.read_text(encoding="utf-8"))


def load_trained_pipeline(
    model_key: str,
    strategy: str = "class_weighted",
    registry_path: Path = REGISTRY_FILE,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Load a persisted scikit-learn/XGBoost inference pipeline and its metadata."""
    registry = load_model_registry(registry_path)
    strategies = registry.get("strategies", {})
    if strategy not in strategies:
        available = list(strategies.keys())
        raise PredictionError(
            f"Strategy '{strategy}' is not available. Trained strategies: {available}"
        )

    models_map = strategies[strategy]
    if model_key not in models_map:
        raise PredictionError(
            f"Model '{model_key}' not found under strategy '{strategy}'."
        )

    meta = models_map[model_key]
    model_path = Path(meta["model_path"])
    if not model_path.exists():
        raise PredictionError(
            f"Saved model file missing at '{model_path}'. Re-run 'python train_model.py'."
        )

    pipeline = joblib.load(model_path)
    feature_columns = registry["feature_columns"]
    return pipeline, meta, feature_columns


def validate_prediction_dataframe(
    df: pd.DataFrame,
    expected_features: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Validate uploaded DataFrame columns and coerce numeric feature types safely."""
    if df.empty:
        raise PredictionError("The input CSV contains 0 rows.")

    missing_cols = [c for c in expected_features if c not in df.columns]
    if missing_cols:
        raise PredictionError(
            "Uploaded CSV is missing required feature columns: "
            f"{missing_cols}. Expected columns: {expected_features}"
        )

    X_df = df[expected_features].copy()
    non_numeric_issues: list[str] = []
    for col in expected_features:
        if not pd.api.types.is_numeric_dtype(X_df[col]):
            converted = pd.to_numeric(X_df[col], errors="coerce")
            # Fail only if non-empty entries turned into NaN due to non-numeric strings
            bad_mask = X_df[col].notna() & converted.isna()
            if bad_mask.any():
                non_numeric_issues.append(col)
            else:
                X_df[col] = converted

    if non_numeric_issues:
        raise PredictionError(
            f"Non-numeric values found in feature columns: {non_numeric_issues}. "
            "All transaction features must contain numeric values."
        )

    extra_cols = [c for c in df.columns if c not in expected_features]
    return X_df, extra_cols


def _predict_probabilities(pipeline: Any, X_df: pd.DataFrame) -> tuple[np.ndarray, bool]:
    """Return P(Fraud=1) and whether the underlying model natively supports predict_proba."""
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X_df)[:, 1]
        return np.asarray(probs, dtype=float), True
    if hasattr(pipeline, "decision_function"):
        scores = np.asarray(pipeline.decision_function(X_df), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores)), False
    preds = np.asarray(pipeline.predict(X_df), dtype=float)
    return preds, False


def predict_single_transaction(
    transaction_values: dict[str, float],
    model_key: str,
    strategy: str = "class_weighted",
    threshold: float | None = None,
) -> dict[str, Any]:
    """Predict fraud vs legitimate for a single transaction dictionary."""
    pipeline, meta, feature_columns = load_trained_pipeline(model_key, strategy=strategy)

    missing = [c for c in feature_columns if c not in transaction_values]
    if missing:
        raise PredictionError(f"Missing feature inputs: {missing}")

    row_df = pd.DataFrame(
        [{col: float(transaction_values[col]) for col in feature_columns}],
        columns=feature_columns,
    )
    probs, supports_proba = _predict_probabilities(pipeline, row_df)
    fraud_prob = float(probs[0])

    applied_threshold = (
        float(threshold) if threshold is not None else float(meta["optimal_threshold"])
    )
    predicted_class = int(fraud_prob >= applied_threshold)
    prediction_label = "Fraud" if predicted_class == 1 else "Legitimate"

    return {
        "model_key": model_key,
        "model_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
        "strategy": strategy,
        "predicted_class": predicted_class,
        "prediction_label": prediction_label,
        "fraud_probability": fraud_prob,
        "legit_probability": 1.0 - fraud_prob,
        "supports_probability": supports_proba,
        "threshold_used": applied_threshold,
        "optimal_threshold": float(meta["optimal_threshold"]),
    }


def predict_bulk_transactions(
    df: pd.DataFrame,
    model_key: str,
    strategy: str = "class_weighted",
    threshold: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and predict fraud labels and probabilities for an uploaded CSV."""
    pipeline, meta, feature_columns = load_trained_pipeline(model_key, strategy=strategy)
    X_df, extra_cols = validate_prediction_dataframe(df, feature_columns)

    probs, supports_proba = _predict_probabilities(pipeline, X_df)
    applied_threshold = (
        float(threshold) if threshold is not None else float(meta["optimal_threshold"])
    )
    pred_classes = (probs >= applied_threshold).astype(int)
    pred_labels = np.where(pred_classes == 1, "Fraud", "Legitimate")

    result_df = df.copy()
    result_df["Predicted_Class"] = pred_classes
    result_df["Prediction_Label"] = pred_labels
    if supports_proba:
        result_df["Fraud_Probability"] = np.round(probs, 6)

    total_rows = int(len(result_df))
    fraud_count = int(np.sum(pred_classes == 1))
    legit_count = int(total_rows - fraud_count)

    summary: dict[str, Any] = {
        "model_key": model_key,
        "model_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
        "strategy": strategy,
        "threshold_used": applied_threshold,
        "supports_probability": supports_proba,
        "total_transactions": total_rows,
        "predicted_fraud": fraud_count,
        "predicted_legit": legit_count,
        "predicted_fraud_pct": round(fraud_count / max(total_rows, 1) * 100.0, 4),
        "extra_columns_ignored": extra_cols,
        "missing_values_imputed": int(X_df.isnull().sum().sum()),
    }

    # If uploaded CSV also contains ground truth 'Class', report observed validation stats
    if "Class" in df.columns and set(df["Class"].dropna().unique()).issubset({0, 1}):
        from src.evaluation import evaluate_predictions

        valid_mask = df["Class"].notna()
        if valid_mask.any() and df.loc[valid_mask, "Class"].nunique() == 2:
            summary["ground_truth_eval"] = evaluate_predictions(
                df.loc[valid_mask, "Class"].astype(int),
                probs[valid_mask.to_numpy()],
                threshold=applied_threshold,
                include_curves=False,
            )

    return result_df, summary
