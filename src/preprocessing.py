"""Data cleaning, stratified splitting, leak-free preprocessing, and SMOTE resampling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import RANDOM_STATE, TEST_SIZE, VAL_SIZE


def clean_dataset(
    df: pd.DataFrame,
    target_col: str = "Class",
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean a copy of the dataset without modifying the original CSV on disk."""
    cleaned = df.copy()
    initial_rows = int(len(cleaned))

    # Replace infinite numeric values with NaN so median imputer handles them safely
    feature_cols = [c for c in cleaned.columns if c != target_col]
    inf_replaced = int(np.isinf(cleaned[feature_cols].to_numpy(dtype=float)).sum())
    if inf_replaced > 0:
        cleaned[feature_cols] = cleaned[feature_cols].replace([np.inf, -np.inf], np.nan)

    # Drop rows with missing target labels (if any)
    missing_target_rows = int(cleaned[target_col].isnull().sum())
    if missing_target_rows > 0:
        cleaned = cleaned.dropna(subset=[target_col])

    cleaned[target_col] = cleaned[target_col].astype(int)

    # Track and optionally remove exact duplicate records to avoid train/test leakage
    dup_mask = cleaned.duplicated(keep="first")
    duplicates_found = int(dup_mask.sum())
    duplicates_removed = 0
    dup_class_counts = {
        "0": int(cleaned.loc[dup_mask, target_col].eq(0).sum()),
        "1": int(cleaned.loc[dup_mask, target_col].eq(1).sum()),
    }

    if drop_duplicates and duplicates_found > 0:
        cleaned = cleaned.drop_duplicates(keep="first")
        duplicates_removed = duplicates_found

    cleaned = cleaned.reset_index(drop=True)

    final_counts = cleaned[target_col].value_counts().to_dict()
    summary = {
        "initial_rows": initial_rows,
        "missing_target_rows_dropped": missing_target_rows,
        "infinite_values_replaced": inf_replaced,
        "duplicates_found": duplicates_found,
        "duplicates_removed": duplicates_removed,
        "duplicate_by_class": dup_class_counts,
        "final_rows": int(len(cleaned)),
        "final_class_counts": {
            "0": int(final_counts.get(0, 0)),
            "1": int(final_counts.get(1, 0)),
        },
        "final_fraud_percentage": round(
            float(final_counts.get(1, 0)) / max(len(cleaned), 1) * 100.0, 4
        ),
    }
    return cleaned, summary


def split_dataset(
    df: pd.DataFrame,
    target_col: str = "Class",
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Perform stratified Train / Validation / Test splitting to avoid leakage."""
    feature_columns = [c for c in df.columns if c != target_col]
    X = df[feature_columns]
    y = df[target_col].astype(int)

    # Hold out final evaluation test set first
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Split remaining train_val pool into train and validation sets
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=relative_val_size,
        stratify=y_train_val,
        random_state=random_state,
    )

    def _counts(series: pd.Series) -> dict[str, int]:
        vc = series.value_counts().to_dict()
        legit = int(vc.get(0, 0))
        fraud = int(vc.get(1, 0))
        return {
            "total": int(len(series)),
            "legit": legit,
            "fraud": fraud,
            "fraud_pct": round(fraud / max(len(series), 1) * 100.0, 4),
        }

    split_summary = {
        "random_state": random_state,
        "train": _counts(y_train),
        "validation": _counts(y_val),
        "test": _counts(y_test),
    }

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_columns": feature_columns,
        "split_summary": split_summary,
    }


def build_base_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for imputation and robust scaling.

    For the standard credit card dataset, 'Time' and 'Amount' span wide ranges and
    contain skew/outliers, so RobustScaler is applied to them after median imputation,
    while the PCA-derived V1..V28 columns receive median imputation.
    """
    skewed_cols = [c for c in ("Time", "Amount") if c in feature_columns]
    other_cols = [c for c in feature_columns if c not in skewed_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if skewed_cols:
        skewed_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ]
        )
        transformers.append(("skewed_numeric", skewed_pipe, skewed_cols))

    if other_cols:
        other_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )
        if not skewed_cols:
            # Generic numeric dataset fallback: scale all columns robustly
            other_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler()),
                ]
            )
        transformers.append(("other_numeric", other_pipe, other_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _smote_nearest_neighbors_fallback(
    X_train_processed: np.ndarray,
    y_arr: np.ndarray,
    random_state: int,
    sampling_strategy: str | float,
    k_neighbors: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Chawla et al. (2002) SMOTE using scikit-learn NearestNeighbors.

    Used only when imbalanced-learn cannot import due to optional transitive
    dependencies blocked by host Application Control policies.
    """
    X_min = X_train_processed[y_arr == 1]
    n_maj = int(np.sum(y_arr == 0))
    n_min = int(len(X_min))

    if n_min < 2:
        return X_train_processed, y_arr

    if isinstance(sampling_strategy, (int, float)):
        target_min = int(round(float(sampling_strategy) * n_maj))
    else:
        target_min = n_maj

    n_synthetic = max(target_min - n_min, 0)
    if n_synthetic == 0:
        return X_train_processed, y_arr

    k = min(k_neighbors, n_min - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1)
    nn.fit(X_min)
    neighbors = nn.kneighbors(X_min, return_distance=False)[:, 1:]

    rng = np.random.default_rng(random_state)
    base_indices = rng.integers(0, n_min, size=n_synthetic)
    neighbor_choices = rng.integers(0, k, size=n_synthetic)
    chosen_neighbors = neighbors[base_indices, neighbor_choices]
    gaps = rng.random(size=(n_synthetic, 1))

    X_synthetic = X_min[base_indices] + gaps * (X_min[chosen_neighbors] - X_min[base_indices])
    y_synthetic = np.ones(n_synthetic, dtype=int)

    X_resampled = np.vstack([X_train_processed, X_synthetic])
    y_resampled = np.concatenate([y_arr, y_synthetic])
    return X_resampled, y_resampled


def apply_smote_resampling(
    X_train_processed: np.ndarray,
    y_train: pd.Series | np.ndarray,
    random_state: int = RANDOM_STATE,
    sampling_strategy: str | float = "auto",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply SMOTE strictly on training data (never on validation or test sets)."""
    y_arr = np.asarray(y_train, dtype=int)
    before_legit = int(np.sum(y_arr == 0))
    before_fraud = int(np.sum(y_arr == 1))

    try:
        from imblearn.over_sampling import SMOTE

        smote = SMOTE(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )
        X_resampled, y_resampled = smote.fit_resample(X_train_processed, y_arr)
        backend = "imbalanced-learn (SMOTE)"
    except ImportError:
        X_resampled, y_resampled = _smote_nearest_neighbors_fallback(
            X_train_processed=X_train_processed,
            y_arr=y_arr,
            random_state=random_state,
            sampling_strategy=sampling_strategy,
        )
        backend = "scikit-learn NearestNeighbors SMOTE (fallback)"

    after_legit = int(np.sum(y_resampled == 0))
    after_fraud = int(np.sum(y_resampled == 1))

    smote_summary = {
        "backend": backend,
        "sampling_strategy": str(sampling_strategy),
        "random_state": random_state,
        "before": {
            "total": int(len(y_arr)),
            "legit": before_legit,
            "fraud": before_fraud,
        },
        "after": {
            "total": int(len(y_resampled)),
            "legit": after_legit,
            "fraud": after_fraud,
        },
        "synthetic_fraud_samples_generated": int(after_fraud - before_fraud),
    }
    return X_resampled, y_resampled, smote_summary
