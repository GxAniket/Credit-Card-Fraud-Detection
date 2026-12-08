"""End-to-end training pipeline for multiple ML models and imbalance experiments."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    BULK_SAMPLE_CSV,
    CHARTS_DIR,
    CLASS_WEIGHTED_MODELS_DIR,
    COMPOSITE_WEIGHTS,
    METRICS_FILE,
    MODEL_DISPLAY_NAMES,
    MODEL_ORDER,
    MODELS_DIR,
    RANDOM_STATE,
    REGISTRY_FILE,
    SAMPLES_FILE,
    SMOTE_MODELS_DIR,
    STRATEGY_DISPLAY_NAMES,
    TEST_SIZE,
    VAL_SIZE,
    ensure_directories,
)
from src.data_loader import load_and_inspect_dataset
from src.evaluation import (
    evaluate_predictions,
    generate_all_charts,
    select_best_model,
    select_optimal_threshold,
)
from src.preprocessing import (
    apply_smote_resampling,
    build_base_preprocessor,
    clean_dataset,
    split_dataset,
)


def build_model_estimators(
    strategy: str,
    neg_pos_ratio: float,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Instantiate the four ML estimators configured for the chosen imbalance strategy."""
    use_weights = strategy == "class_weighted"

    lr_clf = LogisticRegression(
        class_weight="balanced" if use_weights else None,
        max_iter=1000,
        solver="lbfgs",
        random_state=random_state,
    )
    # Linear models benefit from zero-mean unit-variance scaling across all features
    lr_estimator = Pipeline([("scaler", StandardScaler()), ("clf", lr_clf)])

    dt_estimator = DecisionTreeClassifier(
        class_weight="balanced" if use_weights else None,
        max_depth=8,
        min_samples_leaf=5,
        random_state=random_state,
    )

    rf_estimator = RandomForestClassifier(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample" if use_weights else None,
        n_jobs=-1,
        random_state=random_state,
    )

    xgb_estimator = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=float(neg_pos_ratio) if use_weights else 1.0,
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
    )

    return {
        "logistic_regression": lr_estimator,
        "decision_tree": dt_estimator,
        "random_forest": rf_estimator,
        "xgboost": xgb_estimator,
    }


def _extract_fraud_probabilities(estimator: Any, X: np.ndarray) -> np.ndarray:
    """Return predicted positive-class (fraud = 1) probabilities."""
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X)
        return np.asarray(probs[:, 1], dtype=float)
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))
    return np.asarray(estimator.predict(X), dtype=float)


def _export_demo_samples(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_columns: list[str],
    feature_summary: dict[str, dict[str, float]],
) -> None:
    """Save genuine anonymized hold-out test samples for UI quick-testing (read-only)."""
    y_arr = y_test.reset_index(drop=True)
    X_reset = X_test.reset_index(drop=True)

    fraud_indices = y_arr[y_arr == 1].index.tolist()
    legit_indices = y_arr[y_arr == 0].index.tolist()

    samples: list[dict[str, Any]] = []
    for idx_pos, raw_idx in enumerate(legit_indices[:2], start=1):
        row = {col: round(float(X_reset.loc[raw_idx, col]), 6) for col in feature_columns}
        samples.append(
            {
                "label": f"Real Test Legitimate #{idx_pos}",
                "actual_class": 0,
                "features": row,
            }
        )
    for idx_pos, raw_idx in enumerate(fraud_indices[:2], start=1):
        row = {col: round(float(X_reset.loc[raw_idx, col]), 6) for col in feature_columns}
        samples.append(
            {
                "label": f"Real Test Fraud #{idx_pos}",
                "actual_class": 1,
                "features": row,
            }
        )

    medians = {
        col: round(float(feature_summary[col]["median"]), 6) for col in feature_columns
    }
    payload = {
        "feature_columns": feature_columns,
        "medians": medians,
        "feature_ranges": {
            col: {
                "min": round(float(feature_summary[col]["min"]), 4),
                "max": round(float(feature_summary[col]["max"]), 4),
                "median": round(float(feature_summary[col]["median"]), 4),
                "q25": round(float(feature_summary[col]["q25"]), 4),
                "q75": round(float(feature_summary[col]["q75"]), 4),
            }
            for col in feature_columns
        },
        "samples": samples,
    }
    SAMPLES_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Export 50 real test transactions (40 legit + 10 fraud) without Class for Bulk CSV demo
    rng = np.random.default_rng(RANDOM_STATE)
    chosen_legit = rng.choice(legit_indices, size=min(40, len(legit_indices)), replace=False)
    chosen_fraud = rng.choice(fraud_indices, size=min(10, len(fraud_indices)), replace=False)
    chosen_idx = np.concatenate([chosen_legit, chosen_fraud])
    rng.shuffle(chosen_idx)
    bulk_df = X_reset.iloc[chosen_idx][feature_columns].copy()
    bulk_df.to_csv(BULK_SAMPLE_CSV, index=False)


def run_training_pipeline(
    dataset_path: Path | str | None = None,
    run_smote_experiment: bool = True,
    smote_sampling_strategy: str | float = "auto",
    drop_duplicates: bool = True,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Execute the full ML workflow: inspect, clean, split, train, tune, evaluate, save."""
    ensure_directories()
    pipeline_start = time.perf_counter()

    print("[1/6] Detecting and inspecting dataset...")
    df_raw, dataset_info = load_and_inspect_dataset(dataset_path)
    target_col = dataset_info["target_column"]
    print(
        f"      Loaded '{dataset_info['file_name']}' -> "
        f"{dataset_info['n_rows']:,} rows x {dataset_info['n_columns']} cols | "
        f"Legit={dataset_info['class_counts']['0']:,}, "
        f"Fraud={dataset_info['class_counts']['1']:,} "
        f"({dataset_info['fraud_percentage']:.4f}%)"
    )

    print("[2/6] Cleaning dataset copy and performing stratified split...")
    df_clean, cleaning_summary = clean_dataset(
        df_raw, target_col=target_col, drop_duplicates=drop_duplicates
    )
    split_data = split_dataset(
        df_clean,
        target_col=target_col,
        test_size=TEST_SIZE,
        val_size=VAL_SIZE,
        random_state=random_state,
    )
    feature_columns: list[str] = split_data["feature_columns"]
    X_train, y_train = split_data["X_train"], split_data["y_train"]
    X_val, y_val = split_data["X_val"], split_data["y_val"]
    X_test, y_test = split_data["X_test"], split_data["y_test"]

    print(
        f"      Split -> Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,} "
        f"(Fraud counts: {split_data['split_summary']['train']['fraud']} / "
        f"{split_data['split_summary']['validation']['fraud']} / "
        f"{split_data['split_summary']['test']['fraud']})"
    )

    print("[3/6] Fitting leak-free preprocessing pipeline on training set...")
    base_preprocessor = build_base_preprocessor(feature_columns)
    X_train_proc = base_preprocessor.fit_transform(X_train)
    X_val_proc = base_preprocessor.transform(X_val)
    X_test_proc = base_preprocessor.transform(X_test)

    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    neg_pos_ratio = float(neg_count / pos_count)

    strategies_to_run: list[str] = ["class_weighted"]
    smote_summary: dict[str, Any] | None = None
    X_train_smote: np.ndarray | None = None
    y_train_smote: np.ndarray | None = None

    if run_smote_experiment:
        print("[4/6] Generating SMOTE training samples (train split only)...")
        X_train_smote, y_train_smote, smote_summary = apply_smote_resampling(
            X_train_proc,
            y_train,
            random_state=random_state,
            sampling_strategy=smote_sampling_strategy,
        )
        print(
            f"      SMOTE -> Before: Legit={smote_summary['before']['legit']:,}, "
            f"Fraud={smote_summary['before']['fraud']:,} | "
            f"After: Legit={smote_summary['after']['legit']:,}, "
            f"Fraud={smote_summary['after']['fraud']:,}"
        )
        strategies_to_run.append("smote")
    else:
        print("[4/6] Skipping SMOTE experiment as requested (--no-smote).")

    print("[5/6] Training models, tuning thresholds on validation set, and evaluating on test set...")
    strategy_results: dict[str, dict[str, Any]] = {}
    raw_curves: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    registry_models: dict[str, dict[str, Any]] = {}

    for strategy in strategies_to_run:
        is_smote = strategy == "smote"
        X_fit = X_train_smote if is_smote and X_train_smote is not None else X_train_proc
        y_fit = y_train_smote if is_smote and y_train_smote is not None else y_train.to_numpy()

        estimators = build_model_estimators(
            strategy=strategy,
            neg_pos_ratio=neg_pos_ratio,
            random_state=random_state,
        )

        strategy_models_out: dict[str, Any] = {}
        strategy_curves_out: dict[str, dict[str, np.ndarray]] = {}
        strategy_dir = SMOTE_MODELS_DIR if is_smote else CLASS_WEIGHTED_MODELS_DIR
        registry_models[strategy] = {}

        for model_key in MODEL_ORDER:
            estimator = estimators[model_key]
            t0 = time.perf_counter()
            estimator.fit(X_fit, y_fit)
            train_seconds = round(time.perf_counter() - t0, 3)

            # Validation threshold optimization (never touches test set)
            y_val_prob = _extract_fraud_probabilities(estimator, X_val_proc)
            val_tuning = select_optimal_threshold(y_val, y_val_prob)
            opt_thr = val_tuning["optimal_threshold"]

            # Hold-out test evaluation at default 0.50 and validation-tuned threshold
            y_test_prob = _extract_fraud_probabilities(estimator, X_test_proc)
            test_default = evaluate_predictions(
                y_test, y_test_prob, threshold=0.50, include_curves=False
            )
            test_tuned = evaluate_predictions(
                y_test, y_test_prob, threshold=opt_thr, include_curves=True
            )

            # Save complete inference pipeline: raw features -> fitted preprocessor -> model
            full_pipeline = Pipeline(
                steps=[
                    ("preprocessor", base_preprocessor),
                    ("model", estimator),
                ]
            )
            model_file = strategy_dir / f"{model_key}.joblib"
            joblib.dump(full_pipeline, model_file, compress=3)

            # Also save primary (class_weighted) pipelines directly inside models/
            if strategy == "class_weighted":
                top_level_file = MODELS_DIR / f"{model_key}.joblib"
                joblib.dump(full_pipeline, top_level_file, compress=3)

            # Store exact full curves for high-DPI PNG charts
            fpr, tpr, _ = roc_curve(y_test, y_test_prob)
            pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_test_prob)
            strategy_curves_out[model_key] = {
                "fpr": fpr,
                "tpr": tpr,
                "pr_recall": pr_rec[::-1],
                "pr_precision": pr_prec[::-1],
            }

            strategy_models_out[model_key] = {
                "model_key": model_key,
                "display_name": MODEL_DISPLAY_NAMES[model_key],
                "strategy": strategy,
                "train_time_seconds": train_seconds,
                "validation_tuning": val_tuning,
                "test_default": test_default,
                "test_tuned": test_tuned,
            }

            registry_models[strategy][model_key] = {
                "display_name": MODEL_DISPLAY_NAMES[model_key],
                "model_path": str(model_file),
                "optimal_threshold": opt_thr,
                "default_threshold": 0.50,
                "test_pr_auc": test_tuned["pr_auc"],
                "test_f1_tuned": test_tuned["f1_score"],
                "test_recall_tuned": test_tuned["recall"],
                "composite_score": test_tuned["composite_score"],
            }

            print(
                f"      [{strategy}] {MODEL_DISPLAY_NAMES[model_key]:<25} | "
                f"Time={train_seconds:>5.2f}s | Thr*={opt_thr:.3f} | "
                f"PR-AUC={test_tuned['pr_auc']:.4f} | ROC-AUC={test_tuned['roc_auc']:.4f} | "
                f"F1={test_tuned['f1_score']:.4f} | Recall={test_tuned['recall']:.4f} | "
                f"Prec={test_tuned['precision']:.4f}"
            )

        best_key = select_best_model(strategy_models_out, eval_key="test_tuned")
        strategy_results[strategy] = {
            "strategy_key": strategy,
            "display_name": STRATEGY_DISPLAY_NAMES[strategy],
            "best_model_key": best_key,
            "best_model_name": MODEL_DISPLAY_NAMES[best_key],
            "models": strategy_models_out,
        }
        raw_curves[strategy] = strategy_curves_out

    # Determine overall best model across all trained strategies
    best_overall_strategy = "class_weighted"
    best_overall_model = strategy_results["class_weighted"]["best_model_key"]
    best_overall_score = strategy_results["class_weighted"]["models"][best_overall_model][
        "test_tuned"
    ]["composite_score"]

    for s_key, s_val in strategy_results.items():
        m_key = s_val["best_model_key"]
        score = s_val["models"][m_key]["test_tuned"]["composite_score"]
        if score > best_overall_score:
            best_overall_score = score
            best_overall_strategy = s_key
            best_overall_model = m_key

    print("[6/6] Generating 300-DPI evaluation charts and saving artifacts...")
    chart_paths = generate_all_charts(
        df_raw=df_raw,
        target_col=target_col,
        strategy_results=strategy_results,
        raw_curves=raw_curves,
        primary_strategy="class_weighted",
        charts_dir=CHARTS_DIR,
    )

    _export_demo_samples(
        X_test=X_test,
        y_test=y_test,
        feature_columns=feature_columns,
        feature_summary=dataset_info["feature_summary"],
    )

    total_duration = round(time.perf_counter() - pipeline_start, 2)
    metrics_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_pipeline_seconds": total_duration,
        "random_state": random_state,
        "primary_strategy": "class_weighted",
        "best_overall": {
            "strategy": best_overall_strategy,
            "strategy_display": STRATEGY_DISPLAY_NAMES[best_overall_strategy],
            "model_key": best_overall_model,
            "model_name": MODEL_DISPLAY_NAMES[best_overall_model],
            "composite_score": best_overall_score,
            "metrics_tuned": strategy_results[best_overall_strategy]["models"][
                best_overall_model
            ]["test_tuned"],
        },
        "selection_criterion": {
            "weights": COMPOSITE_WEIGHTS,
            "explanation": (
                "Selected using Composite Fraud Score = 0.50*PR-AUC + 0.30*F1-Score + 0.20*Recall "
                "on the hold-out test set with validation-tuned probability thresholds. "
                "Accuracy is intentionally excluded from ranking because severe class imbalance "
                "(~99.83% legitimate) allows trivial classifiers to score >99.8% accuracy."
            ),
        },
        "dataset_info": dataset_info,
        "cleaning_summary": cleaning_summary,
        "split_summary": split_data["split_summary"],
        "smote_summary": smote_summary,
        "strategies": strategy_results,
        "chart_paths": chart_paths,
    }

    METRICS_FILE.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    registry_payload = {
        "generated_at_utc": metrics_payload["generated_at_utc"],
        "target_column": target_col,
        "feature_columns": feature_columns,
        "primary_strategy": "class_weighted",
        "best_overall": {
            "strategy": best_overall_strategy,
            "model_key": best_overall_model,
            "model_name": MODEL_DISPLAY_NAMES[best_overall_model],
        },
        "strategies": registry_models,
    }
    REGISTRY_FILE.write_text(json.dumps(registry_payload, indent=2), encoding="utf-8")

    print(
        f"\nCompleted in {total_duration:.2f}s! "
        f"Best Overall Model: {MODEL_DISPLAY_NAMES[best_overall_model]} "
        f"({STRATEGY_DISPLAY_NAMES[best_overall_strategy]}, "
        f"Composite={best_overall_score:.4f})."
    )
    return metrics_payload
