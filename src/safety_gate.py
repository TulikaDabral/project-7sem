"""Step 5: Sample Selection and Safety Validation Gate for Adaptive-Protected IDS.

Implements:
  1. Confidence-based sample selection (probability + margin thresholding)
  2. Class representation balancing (preventing majority class dominance)
  3. Consistency check (Random Forest tree-vote agreement, prediction-label
     consistency, and trusted class feature-profile check)
  4. Safety validation on clean validation set (old vs candidate model comparison
     and explicit ACCEPT / REJECT decision)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


@dataclass
class SampleSelectionReport:
    total_incoming: int
    passed_confidence: int
    passed_consistency: int
    selected_after_balancing: int
    class_counts_selected: dict[str, int]
    rejected_low_confidence: int
    rejected_inconsistent: int


@dataclass
class SafetyValidationReport:
    decision: str  # "ACCEPT" or "REJECT"
    reason: str
    old_val_metrics: dict[str, float]
    candidate_val_metrics: dict[str, float]
    deltas: dict[str, float]
    thresholds: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


def compute_trusted_class_profiles(
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    max_per_class: int = 2000,
    random_state: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute per-class mean and std from trusted reference data."""
    rng = np.random.default_rng(random_state)
    profiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cls in np.unique(y_ref):
        idx = np.flatnonzero(y_ref == cls)
        if len(idx) > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False)
        X_cls = X_ref[idx].astype(np.float64)
        mean = X_cls.mean(axis=0)
        std = X_cls.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        profiles[str(cls)] = (mean, std)
    return profiles


def select_confident_samples(
    model: RandomForestClassifier,
    X_new: np.ndarray,
    conf_threshold: float = 0.80,
    margin_threshold: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select samples where the model has high confidence and clear margin."""
    probs = model.predict_proba(X_new)
    classes = model.classes_
    pred_idx = np.argmax(probs, axis=1)
    y_pred = classes[pred_idx]
    max_prob = probs[np.arange(len(probs)), pred_idx]

    if probs.shape[1] >= 2:
        sorted_probs = np.sort(probs, axis=1)
        margin = sorted_probs[:, -1] - sorted_probs[:, -2]
    else:
        margin = np.ones_like(max_prob)

    mask = (max_prob >= conf_threshold) & (margin >= margin_threshold)
    return mask, y_pred, max_prob


def compute_tree_agreement(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """Measure fraction of RF decision trees that agree with the majority class."""
    if len(X) == 0:
        return np.array([], dtype=float)
    # Each estimator predicts class index in 0..n_classes-1
    tree_preds = np.array([est.predict(X) for est in model.estimators_])  # (n_trees, n_samples)
    n_trees = tree_preds.shape[0]
    agreement = np.zeros(X.shape[0], dtype=float)
    for i in range(X.shape[0]):
        _, counts = np.unique(tree_preds[:, i], return_counts=True)
        agreement[i] = counts.max() / n_trees
    return agreement


def check_consistency(
    model: RandomForestClassifier,
    X_cand: np.ndarray,
    y_pred_cand: np.ndarray,
    y_incoming: np.ndarray | None,
    trusted_profiles: dict[str, tuple[np.ndarray, np.ndarray]],
    min_tree_agreement: float = 0.70,
    max_mean_zscore: float = 5.0,
) -> np.ndarray:
    """Check label consistency, RF tree agreement, and feature-profile consistency."""
    n = len(X_cand)
    if n == 0:
        return np.zeros(0, dtype=bool)

    consistent = np.ones(n, dtype=bool)

    # 1. If incoming labels are provided, reject direct contradiction with model prediction
    if y_incoming is not None:
        consistent &= (y_incoming == y_pred_cand)

    # 2. Tree-ensemble vote agreement check
    agreement = compute_tree_agreement(model, X_cand)
    consistent &= (agreement >= min_tree_agreement)

    # 3. Feature distribution consistency against trusted class profile
    for i in range(n):
        if not consistent[i]:
            continue
        cls_key = str(y_pred_cand[i])
        if cls_key not in trusted_profiles:
            continue
        mean, std = trusted_profiles[cls_key]
        z = np.abs((X_cand[i].astype(np.float64) - mean) / std)
        # Check average z-score across features to filter corrupted/adversarial outliers
        if float(np.mean(z)) > max_mean_zscore:
            consistent[i] = False

    return consistent


def balance_class_representation(
    indices: np.ndarray,
    y_labels: np.ndarray,
    confidences: np.ndarray,
    max_per_class: int = 800,
    max_majority_share: float = 0.55,
) -> np.ndarray:
    """Balance selected samples across classes to prevent Benign flooding."""
    if len(indices) == 0:
        return indices

    selected_by_cls: dict[str, np.ndarray] = {}
    for cls in np.unique(y_labels):
        cls_pos = np.flatnonzero(y_labels == cls)
        # Keep highest-confidence samples for each class up to max_per_class
        order = np.argsort(-confidences[cls_pos])
        cls_pos = cls_pos[order[:max_per_class]]
        selected_by_cls[str(cls)] = indices[cls_pos]

    # Cap any single dominant class (e.g. Benign) relative to minority classes
    non_benign_total = sum(
        len(v) for k, v in selected_by_cls.items() if k != "Benign"
    )
    if "Benign" in selected_by_cls and non_benign_total > 0:
        max_benign = max(
            100,
            int((max_majority_share / (1.0 - max_majority_share)) * non_benign_total),
        )
        if len(selected_by_cls["Benign"]) > max_benign:
            selected_by_cls["Benign"] = selected_by_cls["Benign"][:max_benign]

    final_indices = np.concatenate(list(selected_by_cls.values()))
    return np.sort(final_indices)


def select_safe_update_samples(
    model: RandomForestClassifier,
    X_new: np.ndarray,
    y_incoming: np.ndarray | None,
    trusted_profiles: dict[str, tuple[np.ndarray, np.ndarray]],
    conf_threshold: float = 0.80,
    margin_threshold: float = 0.25,
    min_tree_agreement: float = 0.70,
    max_mean_zscore: float = 5.0,
    max_per_class: int = 800,
) -> tuple[np.ndarray, np.ndarray, SampleSelectionReport]:
    """Run full 3-stage sample selection: confidence -> consistency -> class balance."""
    total = len(X_new)
    conf_mask, y_pred, max_prob = select_confident_samples(
        model, X_new, conf_threshold=conf_threshold, margin_threshold=margin_threshold
    )
    conf_indices = np.flatnonzero(conf_mask)
    passed_conf = len(conf_indices)

    if passed_conf == 0:
        report = SampleSelectionReport(
            total_incoming=total,
            passed_confidence=0,
            passed_consistency=0,
            selected_after_balancing=0,
            class_counts_selected={},
            rejected_low_confidence=total,
            rejected_inconsistent=0,
        )
        return np.empty((0, X_new.shape[1]), dtype=X_new.dtype), np.empty(0, dtype=object), report

    X_conf = X_new[conf_indices]
    y_pred_conf = y_pred[conf_indices]
    y_inc_conf = y_incoming[conf_indices] if y_incoming is not None else None

    cons_mask = check_consistency(
        model=model,
        X_cand=X_conf,
        y_pred_cand=y_pred_conf,
        y_incoming=y_inc_conf,
        trusted_profiles=trusted_profiles,
        min_tree_agreement=min_tree_agreement,
        max_mean_zscore=max_mean_zscore,
    )
    cons_indices = conf_indices[cons_mask]
    passed_cons = len(cons_indices)

    if passed_cons == 0:
        report = SampleSelectionReport(
            total_incoming=total,
            passed_confidence=passed_conf,
            passed_consistency=0,
            selected_after_balancing=0,
            class_counts_selected={},
            rejected_low_confidence=total - passed_conf,
            rejected_inconsistent=passed_conf,
        )
        return np.empty((0, X_new.shape[1]), dtype=X_new.dtype), np.empty(0, dtype=object), report

    y_final_labels = y_incoming[cons_indices] if y_incoming is not None else y_pred[cons_indices]
    balanced_indices = balance_class_representation(
        indices=cons_indices,
        y_labels=y_final_labels,
        confidences=max_prob[cons_indices],
        max_per_class=max_per_class,
    )

    X_selected = X_new[balanced_indices]
    y_selected = y_incoming[balanced_indices] if y_incoming is not None else y_pred[balanced_indices]

    uniq, cnts = np.unique(y_selected, return_counts=True)
    cls_counts = {str(k): int(v) for k, v in zip(uniq, cnts)}

    report = SampleSelectionReport(
        total_incoming=total,
        passed_confidence=passed_conf,
        passed_consistency=passed_cons,
        selected_after_balancing=len(balanced_indices),
        class_counts_selected=cls_counts,
        rejected_low_confidence=total - passed_conf,
        rejected_inconsistent=passed_conf - passed_cons,
    )
    return X_selected, y_selected, report


def _compute_validation_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute validation metrics including attack detection recall."""
    is_attack_true = (y_true != "Benign")
    is_attack_pred = (y_pred != "Benign")

    return {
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
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "attack_recall": float(
            recall_score(is_attack_true, is_attack_pred, zero_division=0)
        ),
        "attack_precision": float(
            precision_score(is_attack_true, is_attack_pred, zero_division=0)
        ),
    }


def validate_candidate_model(
    old_model: RandomForestClassifier,
    candidate_model: RandomForestClassifier,
    X_val: np.ndarray,
    y_val: np.ndarray,
    max_acc_drop: float = 0.005,
    max_f1_drop: float = 0.005,
    max_attack_recall_drop: float = 0.01,
) -> SafetyValidationReport:
    """Test candidate model on clean validation set and decide ACCEPT or REJECT."""
    y_old_pred = old_model.predict(X_val)
    y_cand_pred = candidate_model.predict(X_val)

    old_m = _compute_validation_metrics(y_val, y_old_pred)
    cand_m = _compute_validation_metrics(y_val, y_cand_pred)

    deltas = {k: float(cand_m[k] - old_m[k]) for k in old_m}
    thresholds = {
        "max_acc_drop": max_acc_drop,
        "max_f1_drop": max_f1_drop,
        "max_attack_recall_drop": max_attack_recall_drop,
    }

    reasons: list[str] = []
    if deltas["accuracy"] < -max_acc_drop:
        reasons.append(f"accuracy dropped by {-deltas['accuracy']:.4f} (> {max_acc_drop})")
    if deltas["f1_weighted"] < -max_f1_drop:
        reasons.append(f"f1_weighted dropped by {-deltas['f1_weighted']:.4f} (> {max_f1_drop})")
    if deltas["attack_recall"] < -max_attack_recall_drop:
        reasons.append(
            f"attack_recall dropped by {-deltas['attack_recall']:.4f} (> {max_attack_recall_drop})"
        )

    if reasons:
        decision = "REJECT"
        reason = "; ".join(reasons)
    else:
        decision = "ACCEPT"
        reason = "Candidate model passed all validation safety thresholds."

    return SafetyValidationReport(
        decision=decision,
        reason=reason,
        old_val_metrics=old_m,
        candidate_val_metrics=cand_m,
        deltas=deltas,
        thresholds=thresholds,
    )
