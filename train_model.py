"""CLI entrypoint to run preprocessing, model training, SMOTE experiment, and evaluation."""

from __future__ import annotations

import argparse
import sys

from src.config import RANDOM_STATE
from src.data_loader import DatasetValidationError
from src.model_training import run_training_pipeline


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for reproducible model training."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate Credit Card Fraud Detection ML models."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional explicit path to CSV dataset (auto-detects inside data/ by default).",
    )
    parser.add_argument(
        "--no-smote",
        action="store_true",
        help="Skip the SMOTE oversampling experiment and run only Class-Weighted models.",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep exact duplicate rows instead of deduplicating before splitting.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help=f"Random seed for reproducibility (default: {RANDOM_STATE}).",
    )
    return parser.parse_args()


def main() -> int:
    """Execute the training pipeline and handle dataset validation errors cleanly."""
    args = parse_args()
    try:
        run_training_pipeline(
            dataset_path=args.data_path,
            run_smote_experiment=not args.no_smote,
            drop_duplicates=not args.keep_duplicates,
            random_state=args.seed,
        )
        return 0
    except DatasetValidationError as exc:
        print(f"\n[DATASET ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[TRAINING ERROR] Unexpected failure: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
