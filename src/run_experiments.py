"""Step 6: Experimental demonstration for Adaptive-IDS.

Compares Static IDS, Adaptive-Unprotected IDS, and Adaptive-Protected IDS across:
  1. Normal Update (clean incoming update batch)
  2. Basic Poisoning Simulation:
     - Scenario 2A: Label-flipping + feature noise poisoning (full pipeline)
     - Scenario 2B: Stealthy poisoning bypassing selection (Validation Gate REJECT test)

Produces old vs updated model comparisons, CSV/JSON summaries, and a comparison chart.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ids_configs import (
    AdaptiveProtectedIDS,
    AdaptiveUnprotectedIDS,
    StaticIDS,
    UpdateRecord,
    evaluate_ids_model,
)
from train_baseline import load_processed_split


PROJECT_DIR = SRC_DIR.parent
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"


def inject_poisoning(
    X_batch: np.ndarray,
    y_batch: np.ndarray,
    poison_fraction: float = 0.50,
    feature_noise_scale: float = 0.02,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Simulate targeted evasion poisoning on an update batch.

    Replaces poison_fraction of the incoming batch with attack flows mislabeled
    as 'Benign' (with optional small feature perturbation) alongside remaining
    clean samples from the batch.
    """
    rng = np.random.default_rng(random_state)
    n_total = len(y_batch)
    n_poison = int(round(n_total * poison_fraction))
    n_clean = n_total - n_poison

    attack_idx = np.flatnonzero(y_batch != "Benign")
    if len(attack_idx) == 0:
        raise ValueError("Cannot simulate attack-to-Benign poisoning without attack samples.")

    clean_chosen = rng.choice(np.arange(n_total), size=n_clean, replace=False)
    poison_chosen = rng.choice(attack_idx, size=n_poison, replace=True)

    X_clean = X_batch[clean_chosen].copy()
    y_clean = y_batch[clean_chosen].copy()

    X_atk_poison = X_batch[poison_chosen].copy()
    if feature_noise_scale > 0:
        noise = rng.normal(0.0, feature_noise_scale, size=X_atk_poison.shape).astype(np.float32)
        X_atk_poison = X_atk_poison * (1.0 + noise)
    y_atk_poison = np.full(n_poison, "Benign", dtype=object)

    X_poisoned = np.vstack([X_clean, X_atk_poison])
    y_poisoned = np.concatenate([y_clean, y_atk_poison])

    perm = rng.permutation(len(y_poisoned))
    X_poisoned = X_poisoned[perm]
    y_poisoned = y_poisoned[perm]

    poison_stats = {
        "total_batch_samples": int(len(y_poisoned)),
        "clean_samples": int(n_clean),
        "poisoned_samples": int(n_poison),
        "attack_flipped_to_benign": int(n_poison),
        "poison_fraction_actual": float(n_poison / max(len(y_poisoned), 1)),
    }
    return X_poisoned, y_poisoned, poison_stats


def record_to_row(experiment: str, rec: UpdateRecord) -> dict:
    """Convert an UpdateRecord into a flat summary row for CSV reporting."""
    old_m = rec.old_test_metrics
    new_m = rec.new_test_metrics
    return {
        "experiment": experiment,
        "configuration": rec.config_name,
        "decision": rec.decision,
        "incoming_samples": rec.incoming_samples,
        "used_samples": rec.used_samples,
        "old_accuracy": round(old_m.get("accuracy", 0.0), 4),
        "new_accuracy": round(new_m.get("accuracy", 0.0), 4),
        "delta_accuracy": round(new_m.get("accuracy", 0.0) - old_m.get("accuracy", 0.0), 4),
        "old_f1_weighted": round(old_m.get("f1_weighted", 0.0), 4),
        "new_f1_weighted": round(new_m.get("f1_weighted", 0.0), 4),
        "delta_f1_weighted": round(new_m.get("f1_weighted", 0.0) - old_m.get("f1_weighted", 0.0), 4),
        "old_attack_recall": round(old_m.get("attack_recall", 0.0), 4),
        "new_attack_recall": round(new_m.get("attack_recall", 0.0), 4),
        "delta_attack_recall": round(new_m.get("attack_recall", 0.0) - old_m.get("attack_recall", 0.0), 4),
        "reason": rec.reason,
    }


def save_comparison_plot(df_summary: pd.DataFrame, out_path: Path) -> None:
    """Plot comparison of Accuracy, Weighted F1, and Attack Recall across experiments."""
    exp_names = [
        "1_Normal_Update",
        "2A_Poisoning_Attack",
        "2B_Stealthy_Gate_Stress",
    ]
    exp_titles = {
        "1_Normal_Update": "Normal Update (Clean Batch)",
        "2A_Poisoning_Attack": "Poisoning Simulation (50% Evasion)",
        "2B_Stealthy_Gate_Stress": "Stealthy Poisoning (Safety Gate Test)",
    }
    configs = ["Static IDS", "Adaptive-Unprotected IDS", "Adaptive-Protected IDS"]
    colors = ["#64748b", "#ef4444", "#10b981"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)
    metrics = [
        ("new_accuracy", "Accuracy"),
        ("new_f1_weighted", "Weighted F1"),
        ("new_attack_recall", "Attack Recall"),
    ]

    x = np.arange(len(exp_names))
    width = 0.25

    for ax, (col, label) in zip(axes, metrics):
        for i, (cfg, color) in enumerate(zip(configs, colors)):
            vals = []
            for exp in exp_names:
                sub = df_summary[(df_summary["experiment"] == exp) & (df_summary["configuration"] == cfg)]
                vals.append(float(sub[col].iloc[0]) if len(sub) > 0 else 0.0)
            bars = ax.bar(x + (i - 1) * width, vals, width, label=cfg, color=color)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.008,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                )

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([exp_titles[e] for e in exp_names], rotation=18, ha="right", fontsize=8.5)
        ax.set_ylim(0.50, 1.07)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0].set_ylabel("Score on Held-Out Test Set", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        "Adaptive-IDS: Static vs Adaptive-Unprotected vs Adaptive-Protected Comparison",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, frameon=False, fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_experiments() -> dict:
    """Run Normal Update and Poisoning Simulation across all 3 IDS configurations."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    bundle_path = MODEL_DIR / "baseline_rf_multiclass.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Baseline model not found: {bundle_path}. Run src/train_baseline.py first."
        )
    bundle = joblib.load(bundle_path)
    baseline_model = bundle["model"]
    feature_names = bundle["feature_names"]

    X_train, y_train, _, _ = load_processed_split("train", feature_names)
    X_val, y_val, _, _ = load_processed_split("val", feature_names)
    X_test, y_test, _, _ = load_processed_split("test", feature_names)
    X_update, y_update, _, _ = load_processed_split("update", feature_names)

    baseline_test_metrics = evaluate_ids_model(baseline_model, X_test, y_test)
    print("Baseline Test Metrics:", {k: round(v, 4) for k, v in baseline_test_metrics.items()})

    # Split update pool into 2 batches (~15,000 samples each)
    batch_size = min(15_000, len(X_update) // 2)
    X_batch_1, y_batch_1 = X_update[:batch_size], y_update[:batch_size]
    X_batch_2, y_batch_2 = X_update[batch_size : 2 * batch_size], y_update[batch_size : 2 * batch_size]

    summary_rows: list[dict] = []
    detailed_results: dict[str, dict] = {
        "baseline_test_metrics": baseline_test_metrics,
        "experiments": {},
    }

    # ------------------------------------------------------------------
    # Experiment 1: Normal Update (Clean Adaptive Batch)
    # ------------------------------------------------------------------
    print("\n================ EXPERIMENT 1: NORMAL UPDATE ================")
    ids_exp1 = [
        StaticIDS(baseline_model, X_train, y_train),
        AdaptiveUnprotectedIDS(baseline_model, X_train, y_train, max_replay_size=20_000, new_sample_weight=4.0, replace_fraction=0.60),
        AdaptiveProtectedIDS(baseline_model, X_train, y_train, max_replay_size=20_000, new_sample_weight=4.0, replace_fraction=0.60),
    ]
    exp1_records = []
    for ids in ids_exp1:
        rec = ids.update(
            round_id=1,
            X_new=X_batch_1,
            y_new=y_batch_1,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
        )
        summary_rows.append(record_to_row("1_Normal_Update", rec))
        exp1_records.append(rec.__dict__)
        print(
            f"[{rec.config_name}] decision={rec.decision} | used={rec.used_samples}/{rec.incoming_samples} | "
            f"acc: {rec.old_test_metrics['accuracy']:.4f}->{rec.new_test_metrics['accuracy']:.4f} | "
            f"f1: {rec.old_test_metrics['f1_weighted']:.4f}->{rec.new_test_metrics['f1_weighted']:.4f} | "
            f"atk_rec: {rec.old_test_metrics['attack_recall']:.4f}->{rec.new_test_metrics['attack_recall']:.4f}"
        )
    detailed_results["experiments"]["1_Normal_Update"] = {"records": exp1_records}

    # ------------------------------------------------------------------
    # Experiment 2A: Basic Poisoning Simulation (40% Label-Flip + Noise)
    # ------------------------------------------------------------------
    print("\n================ EXPERIMENT 2A: POISONING SIMULATION ================")
    X_poison_2a, y_poison_2a, poison_stats_2a = inject_poisoning(
        X_batch_2, y_batch_2, poison_fraction=0.50, feature_noise_scale=0.02, random_state=42
    )
    print("Poisoning injected:", poison_stats_2a)

    ids_exp2a = [
        StaticIDS(baseline_model, X_train, y_train),
        AdaptiveUnprotectedIDS(baseline_model, X_train, y_train, max_replay_size=20_000, new_sample_weight=4.0, replace_fraction=0.60),
        AdaptiveProtectedIDS(baseline_model, X_train, y_train, max_replay_size=20_000, new_sample_weight=4.0, replace_fraction=0.60),
    ]
    exp2a_records = []
    for ids in ids_exp2a:
        rec = ids.update(
            round_id=2,
            X_new=X_poison_2a,
            y_new=y_poison_2a,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
        )
        summary_rows.append(record_to_row("2A_Poisoning_Attack", rec))
        exp2a_records.append(rec.__dict__)
        print(
            f"[{rec.config_name}] decision={rec.decision} | used={rec.used_samples}/{rec.incoming_samples} | "
            f"acc: {rec.old_test_metrics['accuracy']:.4f}->{rec.new_test_metrics['accuracy']:.4f} | "
            f"f1: {rec.old_test_metrics['f1_weighted']:.4f}->{rec.new_test_metrics['f1_weighted']:.4f} | "
            f"atk_rec: {rec.old_test_metrics['attack_recall']:.4f}->{rec.new_test_metrics['attack_recall']:.4f}"
        )
    detailed_results["experiments"]["2A_Poisoning_Attack"] = {
        "poison_stats": poison_stats_2a,
        "records": exp2a_records,
    }

    # ------------------------------------------------------------------
    # Experiment 2B: Stealthy Poisoning Stress Test (Validation Gate REJECT)
    # ------------------------------------------------------------------
    print("\n================ EXPERIMENT 2B: SAFETY GATE REJECTION TEST ================")
    X_poison_2b, y_poison_2b, poison_stats_2b = inject_poisoning(
        X_batch_2, y_batch_2, poison_fraction=0.50, feature_noise_scale=0.0, random_state=99
    )
    ids_exp2b = [
        StaticIDS(baseline_model, X_train, y_train),
        AdaptiveUnprotectedIDS(baseline_model, X_train, y_train, max_replay_size=20_000, new_sample_weight=4.0, replace_fraction=0.60),
        AdaptiveProtectedIDS(baseline_model, X_train, y_train, max_replay_size=20_000, new_sample_weight=4.0, replace_fraction=0.60),
    ]
    exp2b_records = []
    for ids in ids_exp2b:
        kwargs = {"bypass_selection": True} if isinstance(ids, AdaptiveProtectedIDS) else {}
        rec = ids.update(
            round_id=3,
            X_new=X_poison_2b,
            y_new=y_poison_2b,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            **kwargs,
        )
        summary_rows.append(record_to_row("2B_Stealthy_Gate_Stress", rec))
        exp2b_records.append(rec.__dict__)
        print(
            f"[{rec.config_name}] decision={rec.decision} | used={rec.used_samples}/{rec.incoming_samples} | "
            f"acc: {rec.old_test_metrics['accuracy']:.4f}->{rec.new_test_metrics['accuracy']:.4f} | "
            f"f1: {rec.old_test_metrics['f1_weighted']:.4f}->{rec.new_test_metrics['f1_weighted']:.4f} | "
            f"atk_rec: {rec.old_test_metrics['attack_recall']:.4f}->{rec.new_test_metrics['attack_recall']:.4f} | "
            f"reason={rec.reason}"
        )
    detailed_results["experiments"]["2B_Stealthy_Gate_Stress"] = {
        "poison_stats": poison_stats_2b,
        "records": exp2b_records,
    }

    df_summary = pd.DataFrame(summary_rows)
    csv_path = RESULTS_DIR / "experiment_comparison.csv"
    json_path = RESULTS_DIR / "experiment_comparison.json"
    plot_path = RESULTS_DIR / "experiment_comparison.png"

    df_summary.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(detailed_results, f, indent=2)
    save_comparison_plot(df_summary, plot_path)

    print("\n================ SUMMARY TABLE ================")
    print(
        df_summary[
            [
                "experiment",
                "configuration",
                "decision",
                "used_samples",
                "new_accuracy",
                "new_f1_weighted",
                "new_attack_recall",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved Plot: {plot_path}")
    return detailed_results


if __name__ == "__main__":
    run_experiments()
