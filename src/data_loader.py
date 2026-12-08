"""Dataset discovery, safe loading, schema validation, and exploratory inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_DIR


class DatasetValidationError(ValueError):
    """Raised when no valid credit card fraud CSV dataset is found or schema is invalid."""


def find_dataset_file(data_dir: Path = DATA_DIR) -> Path:
    """Locate a CSV dataset inside the data/ directory without modifying files."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise DatasetValidationError(
            f"Data directory not found at '{data_dir}'. Create the 'data/' folder and "
            "place a CSV transaction dataset (e.g., creditcard.csv) inside it."
        )

    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise DatasetValidationError(
            f"No CSV files found in '{data_dir}'. Please add a credit card transaction "
            "CSV file (such as 'creditcard.csv') containing numeric features and a binary "
            "'Class' column (0 = Legitimate, 1 = Fraud)."
        )

    for candidate in csv_files:
        if candidate.name.lower() == "creditcard.csv":
            return candidate

    if len(csv_files) == 1:
        return csv_files[0]

    names = ", ".join(f.name for f in csv_files)
    raise DatasetValidationError(
        f"Multiple CSV files found in '{data_dir}' ({names}) and none is named "
        "'creditcard.csv'. Keep a single dataset CSV or name the primary dataset "
        "'creditcard.csv'."
    )


def identify_target_column(columns: list[str], preferred: str = "Class") -> str:
    """Identify the fraud label column, preferring 'Class'."""
    if preferred in columns:
        return preferred

    lower_map = {col.strip().lower(): col for col in columns}
    for alias in ("class", "is_fraud", "fraud", "fraud_label", "target"):
        if alias in lower_map:
            return lower_map[alias]

    raise DatasetValidationError(
        "Target label column not found. Expected a binary target column named 'Class' "
        "(where 0 = Legitimate transaction, 1 = Fraudulent transaction), alongside "
        "numeric transaction feature columns (e.g., Time, V1-V28, Amount). "
        f"Found columns: {columns}"
    )


def load_dataset(file_path: Path | str | None = None) -> tuple[pd.DataFrame, Path]:
    """Read the CSV dataset safely in read-only mode."""
    path = Path(file_path) if file_path is not None else find_dataset_file()
    if not path.exists():
        raise DatasetValidationError(f"Dataset file does not exist: '{path}'")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError(f"Dataset file '{path.name}' is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise DatasetValidationError(
            f"Failed to parse CSV file '{path.name}': {exc}"
        ) from exc

    return df, path


def inspect_and_validate_dataset(
    df: pd.DataFrame,
    file_path: Path | None = None,
    preferred_target: str = "Class",
) -> dict[str, Any]:
    """Validate dataset structure and extract summary statistics for reporting."""
    if df.empty or len(df.columns) < 2:
        raise DatasetValidationError(
            "Dataset must contain rows and at least two columns (transaction features and "
            "the binary target column 'Class')."
        )

    columns = list(df.columns)
    target_col = identify_target_column(columns, preferred=preferred_target)
    feature_columns = [c for c in columns if c != target_col]

    if not feature_columns:
        raise DatasetValidationError(
            "No feature columns found aside from the target column. Expected numeric "
            "transaction features (e.g., Time, V1-V28, Amount)."
        )

    non_numeric_features = [
        col for col in feature_columns if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric_features:
        raise DatasetValidationError(
            "All transaction feature columns must be numeric for this ML pipeline. "
            f"Non-numeric feature columns detected: {non_numeric_features}. "
            "Expected numeric columns such as Time, V1-V28, and Amount, plus binary Class."
        )

    target_non_null = df[target_col].dropna()
    if target_non_null.empty:
        raise DatasetValidationError(
            f"Target column '{target_col}' contains only missing values."
        )

    unique_targets = set(pd.unique(target_non_null))
    valid_binary = {0, 1, 0.0, 1.0}
    if not unique_targets.issubset(valid_binary):
        raise DatasetValidationError(
            f"Target column '{target_col}' must contain only binary values 0 (Legitimate) "
            f"and 1 (Fraud). Found unexpected values: {sorted(map(str, unique_targets))}"
        )

    target_series = target_non_null.astype(int)
    class_counts_raw = target_series.value_counts().to_dict()
    legit_count = int(class_counts_raw.get(0, 0))
    fraud_count = int(class_counts_raw.get(1, 0))

    if legit_count == 0 or fraud_count == 0:
        raise DatasetValidationError(
            f"Both classes (0 and 1) must be present in '{target_col}'. "
            f"Found Legitimate={legit_count}, Fraud={fraud_count}."
        )

    total_rows = int(len(df))
    missing_by_col = {
        col: int(cnt) for col, cnt in df.isnull().sum().items() if int(cnt) > 0
    }
    missing_total = int(df.isnull().sum().sum())

    dup_mask = df.duplicated(keep="first")
    duplicate_total = int(dup_mask.sum())
    dup_by_class = {
        "0": int(df.loc[dup_mask, target_col].eq(0).sum()),
        "1": int(df.loc[dup_mask, target_col].eq(1).sum()),
    }

    fraud_pct = float((fraud_count / (legit_count + fraud_count)) * 100.0)
    imbalance_ratio = float(legit_count / fraud_count)

    # Check whether standard ULB creditcard.csv columns are present
    expected_ulb = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    matches_ulb_schema = all(col in feature_columns for col in expected_ulb)

    # Summary statistics for key interpretable columns and numeric features
    summary_cols = [c for c in ("Time", "Amount") if c in feature_columns]
    if not summary_cols:
        summary_cols = feature_columns[:5]

    feature_summary: dict[str, dict[str, float]] = {}
    for col in feature_columns:
        col_data = df[col].dropna()
        feature_summary[col] = {
            "min": float(col_data.min()),
            "median": float(col_data.median()),
            "mean": float(col_data.mean()),
            "std": float(col_data.std(ddof=1)) if len(col_data) > 1 else 0.0,
            "q25": float(col_data.quantile(0.25)),
            "q75": float(col_data.quantile(0.75)),
            "max": float(col_data.max()),
        }

    class_amount_stats: dict[str, dict[str, float]] = {}
    if "Amount" in feature_columns:
        for cls_val, cls_name in ((0, "legitimate"), (1, "fraud")):
            sub = df.loc[df[target_col] == cls_val, "Amount"].dropna()
            class_amount_stats[cls_name] = {
                "count": int(len(sub)),
                "mean": float(sub.mean()),
                "median": float(sub.median()),
                "std": float(sub.std(ddof=1)) if len(sub) > 1 else 0.0,
                "min": float(sub.min()),
                "max": float(sub.max()),
            }

    file_size_mb = (
        round(file_path.stat().st_size / (1024 * 1024), 2)
        if file_path is not None and file_path.exists()
        else None
    )

    return {
        "file_name": file_path.name if file_path is not None else "uploaded_dataset.csv",
        "file_path": str(file_path) if file_path is not None else None,
        "file_size_mb": file_size_mb,
        "n_rows": total_rows,
        "n_columns": int(len(columns)),
        "target_column": target_col,
        "feature_columns": feature_columns,
        "n_features": int(len(feature_columns)),
        "matches_ulb_schema": matches_ulb_schema,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values_total": missing_total,
        "missing_by_column": missing_by_col,
        "duplicate_rows_total": duplicate_total,
        "duplicate_by_class": dup_by_class,
        "class_counts": {"0": legit_count, "1": fraud_count},
        "fraud_percentage": round(fraud_pct, 4),
        "legit_percentage": round(100.0 - fraud_pct, 4),
        "imbalance_ratio": round(imbalance_ratio, 2),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 2),
        "key_columns": summary_cols,
        "feature_summary": feature_summary,
        "class_amount_stats": class_amount_stats,
        "numeric_inf_count": int(np.isinf(df[feature_columns].to_numpy(dtype=float)).sum()),
    }


def load_and_inspect_dataset(
    file_path: Path | str | None = None,
    preferred_target: str = "Class",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convenience wrapper returning the validated DataFrame and inspection report."""
    df, resolved_path = load_dataset(file_path)
    report = inspect_and_validate_dataset(
        df, file_path=resolved_path, preferred_target=preferred_target
    )
    return df, report
