"""Step 1: Dataset preprocessing for Adaptive-IDS.

Loads all 8 CIC-IDS2017 Parquet files from data/raw, handles missing/infinite
values, prepares numeric features along with binary and multiclass labels, and
splits the dataset into train, validation, test, and update sets.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"


def clean_label_text(series: pd.Series) -> pd.Series:
    """Normalize attack label strings and fix encoding replacement chars."""
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.str.replace("\ufffd", "-", regex=False)
    cleaned = cleaned.apply(lambda val: re.sub(r"\s+", " ", val))
    cleaned = cleaned.str.replace(" - ", " - ", regex=False)
    return cleaned


def load_all_parquet_files(raw_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Load and concatenate all Parquet files in raw_dir."""
    parquet_files = sorted(raw_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"No .parquet files found in {raw_dir}. Please place all 8 Parquet files there."
        )

    frames: list[pd.DataFrame] = []
    file_stats: list[dict] = []

    for path in parquet_files:
        df_part = pd.read_parquet(path)
        df_part.columns = df_part.columns.str.strip()
        df_part["SourceFile"] = path.name
        file_stats.append(
            {
                "file": path.name,
                "rows": int(len(df_part)),
                "columns": int(df_part.shape[1] - 1),
            }
        )
        frames.append(df_part)

    combined = pd.concat(frames, ignore_index=True)
    return combined, file_stats


def clean_features_and_labels(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    """Handle missing/infinite values, constant features, and prepare labels."""
    label_candidates = ["Label", "label"]
    label_col = next((c for c in label_candidates if c in df.columns), None)
    if label_col is None:
        raise ValueError("Could not find 'Label' column in combined dataset.")

    initial_rows = len(df)
    missing_label_rows = int(df[label_col].isna().sum())
    df = df.dropna(subset=[label_col]).copy()
    df[label_col] = clean_label_text(df[label_col])
    invalid_label_mask = (df[label_col] == "") | (df[label_col].str.lower() == "nan")
    invalid_label_rows = int(invalid_label_mask.sum())
    df = df.loc[~invalid_label_mask].copy()

    y_multiclass = df[label_col].reset_index(drop=True)
    y_binary = np.where(y_multiclass == "Benign", "Benign", "Malicious")
    y_binary = pd.Series(y_binary, name="BinaryLabel")

    drop_cols = [c for c in [label_col, "SourceFile"] if c in df.columns]
    X = df.drop(columns=drop_cols).select_dtypes(include=[np.number]).copy()

    # Count inf and NaN before cleaning
    raw_values = X.to_numpy(dtype=np.float64, copy=False)
    inf_count = int(np.isinf(raw_values).sum())
    nan_count_before = int(np.isnan(raw_values).sum())

    X = X.replace([np.inf, -np.inf], np.nan)
    nan_after_inf = int(X.isna().sum().sum())

    # Impute missing numeric values using column medians (fallback to 0.0)
    if nan_after_inf > 0:
        medians = X.median(numeric_only=True).fillna(0.0)
        X = X.fillna(medians)

    # Remove constant (zero-variance) features
    nunique = X.nunique(dropna=False)
    constant_cols = nunique[nunique <= 1].index.tolist()
    if constant_cols:
        X = X.drop(columns=constant_cols)

    # Cast to float32 for memory efficiency while preserving precision
    X = X.astype(np.float32).reset_index(drop=True)

    cleaning_stats = {
        "initial_rows": int(initial_rows),
        "rows_after_label_clean": int(len(X)),
        "missing_label_rows_dropped": missing_label_rows,
        "invalid_label_rows_dropped": invalid_label_rows,
        "inf_values_replaced": inf_count,
        "nan_values_before_inf_replace": nan_count_before,
        "total_values_imputed": nan_after_inf,
        "constant_columns_removed": constant_cols,
        "final_feature_count": int(X.shape[1]),
    }
    return X, y_multiclass, y_binary, cleaning_stats


def stratified_downsample(
    X: pd.DataFrame,
    y_multi: pd.Series,
    y_bin: pd.Series,
    max_rows: int | None,
    min_rare_keep: int = 2000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Downsample large majority classes while keeping 100% of rare attack classes."""
    if max_rows is None or len(X) <= max_rows:
        return X, y_multi, y_bin

    rng = np.random.default_rng(random_state)
    counts = y_multi.value_counts()

    keep_indices: list[np.ndarray] = []
    large_classes: list[str] = []

    for cls_name, cnt in counts.items():
        cls_idx = np.flatnonzero((y_multi == cls_name).to_numpy())
        if cnt <= min_rare_keep:
            keep_indices.append(cls_idx)
        else:
            large_classes.append(cls_name)

    kept_so_far = sum(len(arr) for arr in keep_indices)
    remaining_budget = max(max_rows - kept_so_far, len(large_classes) * min_rare_keep)

    large_total = sum(int(counts[c]) for c in large_classes)
    for cls_name in large_classes:
        cls_idx = np.flatnonzero((y_multi == cls_name).to_numpy())
        share = max(
            min_rare_keep,
            int(round(remaining_budget * (len(cls_idx) / max(large_total, 1)))),
        )
        take_n = min(len(cls_idx), share)
        chosen = rng.choice(cls_idx, size=take_n, replace=False)
        keep_indices.append(chosen)

    all_idx = np.concatenate(keep_indices)
    rng.shuffle(all_idx)

    return (
        X.iloc[all_idx].reset_index(drop=True),
        y_multi.iloc[all_idx].reset_index(drop=True),
        y_bin.iloc[all_idx].reset_index(drop=True),
    )


def stratified_four_way_split(
    y_multi: pd.Series,
    ratios: tuple[float, float, float, float] = (0.50, 0.15, 0.20, 0.15),
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Split indices into train, val, test, and update preserving every class."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    rng = np.random.default_rng(random_state)
    split_names = ("train", "val", "test", "update")
    buckets: dict[str, list[np.ndarray]] = {name: [] for name in split_names}

    for cls_name in y_multi.unique():
        cls_idx = np.flatnonzero((y_multi == cls_name).to_numpy())
        rng.shuffle(cls_idx)
        n = len(cls_idx)

        if n >= 4:
            # Allocate at least 1 sample to each split, then distribute remainder
            counts = np.ones(4, dtype=int)
            rem = n - 4
            extra = np.floor(np.array(ratios) * rem).astype(int)
            counts += extra
            leftover = rem - int(counts.sum() - 4)
            for i in range(leftover):
                counts[i % 4] += 1
        else:
            counts = np.zeros(4, dtype=int)
            for i in range(n):
                counts[i] = 1

        start = 0
        for name, c in zip(split_names, counts):
            if c > 0:
                buckets[name].append(cls_idx[start : start + c])
                start += c

    result: dict[str, np.ndarray] = {}
    for name in split_names:
        merged = np.concatenate(buckets[name]) if buckets[name] else np.array([], dtype=int)
        rng.shuffle(merged)
        result[name] = merged
    return result


def save_split_parquet(
    X: pd.DataFrame,
    y_multi: pd.Series,
    y_bin: pd.Series,
    indices: np.ndarray,
    out_path: Path,
) -> dict:
    """Save a split dataframe to Parquet and return summary counts."""
    split_df = X.iloc[indices].copy()
    split_df["Label"] = y_multi.iloc[indices].to_numpy()
    split_df["BinaryLabel"] = y_bin.iloc[indices].to_numpy()
    split_df.to_parquet(out_path, index=False)

    return {
        "rows": int(len(split_df)),
        "binary_distribution": split_df["BinaryLabel"].value_counts().to_dict(),
        "class_distribution": split_df["Label"].value_counts().to_dict(),
    }


def run_preprocessing(max_rows: int | None = 200_000, random_state: int = 42) -> dict:
    """Execute full Step 1 preprocessing pipeline and save artifacts."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading all Parquet files from: {RAW_DIR}")
    raw_df, file_stats = load_all_parquet_files(RAW_DIR)
    print(f"Loaded {len(file_stats)} Parquet files, total raw rows: {len(raw_df):,}")

    X, y_multi, y_bin, cleaning_stats = clean_features_and_labels(raw_df)
    print(
        f"Cleaned features: {X.shape[1]} numeric features, {len(X):,} rows "
        f"(constant cols removed: {len(cleaning_stats['constant_columns_removed'])})"
    )

    if max_rows is not None and len(X) > max_rows:
        print(f"Applying stratified downsample to ~{max_rows:,} rows (preserving rare classes)...")
        X, y_multi, y_bin = stratified_downsample(
            X, y_multi, y_bin, max_rows=max_rows, random_state=random_state
        )
        print(f"Rows after stratified sampling: {len(X):,}")

    splits = stratified_four_way_split(
        y_multi, ratios=(0.50, 0.15, 0.20, 0.15), random_state=random_state
    )

    split_summaries: dict[str, dict] = {}
    for split_name, idx in splits.items():
        out_path = PROCESSED_DIR / f"{split_name}.parquet"
        split_summaries[split_name] = save_split_parquet(X, y_multi, y_bin, idx, out_path)
        print(
            f"Saved {split_name:6s} split -> {out_path.name} ({split_summaries[split_name]['rows']:,} rows)"
        )

    feature_names = X.columns.tolist()
    with open(PROCESSED_DIR / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)

    summary = {
        "raw_files": file_stats,
        "cleaning": cleaning_stats,
        "rows_used_for_splits": int(len(X)),
        "feature_count": len(feature_names),
        "classes": sorted(y_multi.unique().tolist()),
        "splits": split_summaries,
    }
    with open(RESULTS_DIR / "preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nPreprocessing summary saved to: {RESULTS_DIR / 'preprocessing_summary.json'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess 8 CIC-IDS2017 Parquet files.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=200_000,
        help="Target stratified row count (use 0 for full dataset).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    max_rows = None if args.max_rows <= 0 else args.max_rows
    run_preprocessing(max_rows=max_rows, random_state=args.seed)


if __name__ == "__main__":
    main()
