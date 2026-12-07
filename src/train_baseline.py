"""Step 2: Random Forest baseline IDS training and evaluation.

Trains baseline Random Forest classifiers for both:
  1. Binary classification (Benign vs Malicious)
  2. Multiclass attack category classification (Label)

Evaluates Accuracy, Precision, Recall, F1, classification reports, and confusion
matrices on the held-out test split.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"


def load_processed_split(split_name: str, feature_names: list[str] | None = None):
    """Load a preprocessed Parquet split and return X, y_multi, y_binary."""
    path = PROCESSED_DIR / f"{split_name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Preprocessed split not found: {path}. Run src/preprocess.py first."
        )
    df = pd.read_parquet(path)
    if feature_names is None:
        feat_path = PROCESSED_DIR / "feature_names.json"
        if feat_path.exists():
            with open(feat_path, "r", encoding="utf-8") as f:
                feature_names = json.load(f)
        else:
            feature_names = [c for c in df.columns if c not in {"Label", "BinaryLabel"}]

    X = df[feature_names].to_numpy(dtype=np.float32)
    y_multi = df["Label"].to_numpy()
    y_binary = df["BinaryLabel"].to_numpy()
    return X, y_multi, y_binary, feature_names


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    """Compute core IDS classification metrics and confusion matrix."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": cm,
        "labels": labels,
    }


def train_rf_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: int | None = 25,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train a balanced Random Forest classifier."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def run_baseline_training() -> dict:
    """Train and evaluate binary and multiclass baseline Random Forest models."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train_multi, y_train_bin, feature_names = load_processed_split("train")
    X_test, y_test_multi, y_test_bin, _ = load_processed_split("test", feature_names)

    print(f"Loaded train={len(X_train):,}, test={len(X_test):,}, features={len(feature_names)}")

    # 1. Binary Baseline IDS (Benign vs Malicious)
    print("\nTraining Binary Random Forest (Benign vs Malicious)...")
    rf_binary = train_rf_model(X_train, y_train_bin, n_estimators=100, max_depth=25, random_state=42)
    y_pred_bin = rf_binary.predict(X_test)
    bin_labels = rf_binary.classes_.tolist()
    bin_eval = evaluate_predictions(y_test_bin, y_pred_bin, bin_labels)

    print("\n========== BINARY BASELINE RESULTS ==========")
    for k, v in bin_eval["metrics"].items():
        print(f"  {k}: {v:.4f}")
    print(classification_report(y_test_bin, y_pred_bin, zero_division=0))

    # 2. Multiclass Baseline IDS (Attack Categories)
    print("\nTraining Multiclass Random Forest (Attack Categories)...")
    rf_multi = train_rf_model(X_train, y_train_multi, n_estimators=100, max_depth=25, random_state=42)
    y_pred_multi = rf_multi.predict(X_test)
    multi_labels = rf_multi.classes_.tolist()
    multi_eval = evaluate_predictions(y_test_multi, y_pred_multi, multi_labels)

    print("\n========== MULTICLASS BASELINE RESULTS ==========")
    for k, v in multi_eval["metrics"].items():
        print(f"  {k}: {v:.4f}")
    print(classification_report(y_test_multi, y_pred_multi, zero_division=0))

    # Save models
    joblib.dump(
        {
            "model": rf_binary,
            "feature_names": feature_names,
            "class_names": bin_labels,
            "task": "binary",
        },
        MODEL_DIR / "baseline_rf_binary.joblib",
    )
    joblib.dump(
        {
            "model": rf_multi,
            "feature_names": feature_names,
            "class_names": multi_labels,
            "task": "multiclass",
        },
        MODEL_DIR / "baseline_rf_multiclass.joblib",
    )

    # Save confusion matrices
    pd.DataFrame(
        bin_eval["confusion_matrix"], index=bin_labels, columns=bin_labels
    ).to_csv(RESULTS_DIR / "baseline_binary_confusion_matrix.csv")

    pd.DataFrame(
        multi_eval["confusion_matrix"], index=multi_labels, columns=multi_labels
    ).to_csv(RESULTS_DIR / "baseline_multiclass_confusion_matrix.csv")

    # Save metrics summary
    summary = {
        "binary": {
            "metrics": bin_eval["metrics"],
            "classes": bin_labels,
            "classification_report": bin_eval["classification_report"],
        },
        "multiclass": {
            "metrics": multi_eval["metrics"],
            "classes": multi_labels,
            "classification_report": multi_eval["classification_report"],
        },
    }
    with open(RESULTS_DIR / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved models to {MODEL_DIR}")
    print(f"Saved metrics to {RESULTS_DIR / 'baseline_metrics.json'}")
    return summary


if __name__ == "__main__":
    run_baseline_training()
