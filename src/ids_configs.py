"""Steps 3 & 4: Three IDS configurations and adaptive update mechanism.

Defines:
  1. StaticIDS: Frozen baseline Random Forest (never updates)
  2. AdaptiveUnprotectedIDS: Updates blindly on incoming batches without filtering or validation
  3. AdaptiveProtectedIDS: Uses 3-stage sample selection + validation-set safety gate
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from safety_gate import (
    SafetyValidationReport,
    SampleSelectionReport,
    compute_trusted_class_profiles,
    select_safe_update_samples,
    validate_candidate_model,
)


def evaluate_ids_model(
    model: RandomForestClassifier,
    X: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, float]:
    """Evaluate an IDS model and return core classification + attack-detection metrics."""
    y_pred = model.predict(X)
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


def stratified_subsample(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a class-balanced replay buffer of up to max_samples rows."""
    if len(X) <= max_samples:
        return X.copy(), y.copy()

    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    chosen_idx: list[np.ndarray] = []

    total = len(y)
    for cls, cnt in zip(classes, counts):
        cls_idx = np.flatnonzero(y == cls)
        take = max(min(len(cls_idx), 10), int(round(max_samples * (cnt / total))))
        take = min(len(cls_idx), take)
        chosen_idx.append(rng.choice(cls_idx, size=take, replace=False))

    idx = np.concatenate(chosen_idx)
    if len(idx) > max_samples:
        idx = rng.choice(idx, size=max_samples, replace=False)
    rng.shuffle(idx)
    return X[idx].copy(), y[idx].copy()


def fit_adaptive_rf(
    old_model: RandomForestClassifier,
    X_replay: np.ndarray,
    y_replay: np.ndarray,
    X_new: np.ndarray,
    y_new: np.ndarray,
    replace_fraction: float = 0.60,
    new_sample_weight: float = 4.0,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Adapt an existing Random Forest by replacing a fraction of trees with
    new trees trained on stratified replay + incoming update samples."""
    X_combined = np.vstack([X_replay, X_new])
    y_combined = np.concatenate([y_replay, y_new])
    weights = np.concatenate([
        np.ones(len(X_replay), dtype=np.float32),
        np.full(len(X_new), new_sample_weight, dtype=np.float32),
    ])

    total_trees = len(old_model.estimators_)
    n_new_trees = max(10, int(round(total_trees * replace_fraction)))
    n_keep_trees = max(0, total_trees - n_new_trees)

    new_forest = RandomForestClassifier(
        n_estimators=n_new_trees,
        max_depth=old_model.max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    new_forest.fit(X_combined, y_combined, sample_weight=weights)

    if not np.array_equal(old_model.classes_, new_forest.classes_):
        return new_forest

    adapted = deepcopy(old_model)
    # Shuffle old estimators deterministically and retain n_keep_trees + add new trees
    rng = np.random.default_rng(random_state)
    keep_idx = rng.choice(total_trees, size=n_keep_trees, replace=False) if n_keep_trees > 0 else np.array([], dtype=int)
    kept_estimators = [deepcopy(old_model.estimators_[i]) for i in keep_idx]
    adapted.estimators_ = kept_estimators + list(new_forest.estimators_)
    adapted.n_estimators = len(adapted.estimators_)
    return adapted


@dataclass
class UpdateRecord:
    round_id: int
    config_name: str
    decision: str
    reason: str
    incoming_samples: int
    used_samples: int
    selection_report: dict | None = None
    validation_report: dict | None = None
    old_test_metrics: dict[str, float] = field(default_factory=dict)
    new_test_metrics: dict[str, float] = field(default_factory=dict)


class BaseIDS:
    """Common interface for Static, Adaptive-Unprotected, and Adaptive-Protected IDS."""

    def __init__(
        self,
        name: str,
        baseline_model: RandomForestClassifier,
        X_replay: np.ndarray,
        y_replay: np.ndarray,
        max_replay_size: int = 20_000,
        new_sample_weight: float = 4.0,
        replace_fraction: float = 0.60,
        random_state: int = 42,
    ) -> None:
        self.name = name
        self.model = deepcopy(baseline_model)
        self.max_replay_size = max_replay_size
        self.new_sample_weight = new_sample_weight
        self.replace_fraction = replace_fraction
        self.random_state = random_state
        self.X_replay, self.y_replay = stratified_subsample(
            X_replay, y_replay, max_samples=max_replay_size, random_state=random_state
        )
        self.history: list[UpdateRecord] = []

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
        return evaluate_ids_model(self.model, X, y_true)


class StaticIDS(BaseIDS):
    """Configuration 1: Frozen baseline IDS that ignores incoming update batches."""

    def __init__(
        self,
        baseline_model: RandomForestClassifier,
        X_replay: np.ndarray,
        y_replay: np.ndarray,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            name="Static IDS",
            baseline_model=baseline_model,
            X_replay=X_replay,
            y_replay=y_replay,
            random_state=random_state,
        )

    def update(
        self,
        round_id: int,
        X_new: np.ndarray,
        y_new: np.ndarray | None = None,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        X_test: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
    ) -> UpdateRecord:
        metrics = self.evaluate(X_test, y_test) if (X_test is not None and y_test is not None) else {}
        rec = UpdateRecord(
            round_id=round_id,
            config_name=self.name,
            decision="SKIPPED",
            reason="Static IDS keeps baseline weights frozen; updates are disabled.",
            incoming_samples=len(X_new),
            used_samples=0,
            old_test_metrics=metrics,
            new_test_metrics=metrics,
        )
        self.history.append(rec)
        return rec


class AdaptiveUnprotectedIDS(BaseIDS):
    """Configuration 2: Adaptive IDS without sample selection or validation gate."""

    def __init__(
        self,
        baseline_model: RandomForestClassifier,
        X_replay: np.ndarray,
        y_replay: np.ndarray,
        max_replay_size: int = 20_000,
        new_sample_weight: float = 4.0,
        replace_fraction: float = 0.60,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            name="Adaptive-Unprotected IDS",
            baseline_model=baseline_model,
            X_replay=X_replay,
            y_replay=y_replay,
            max_replay_size=max_replay_size,
            new_sample_weight=new_sample_weight,
            replace_fraction=replace_fraction,
            random_state=random_state,
        )

    def update(
        self,
        round_id: int,
        X_new: np.ndarray,
        y_new: np.ndarray | None = None,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        X_test: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
    ) -> UpdateRecord:
        old_test = self.evaluate(X_test, y_test) if (X_test is not None and y_test is not None) else {}

        # If no incoming labels are supplied, use self-predicted pseudo-labels blindly
        y_batch = self.model.predict(X_new) if y_new is None else y_new

        self.model = fit_adaptive_rf(
            old_model=self.model,
            X_replay=self.X_replay,
            y_replay=self.y_replay,
            X_new=X_new,
            y_new=y_batch,
            replace_fraction=self.replace_fraction,
            new_sample_weight=self.new_sample_weight,
            random_state=self.random_state + round_id,
        )
        X_combined = np.vstack([self.X_replay, X_new])
        y_combined = np.concatenate([self.y_replay, y_batch])
        self.X_replay, self.y_replay = stratified_subsample(
            X_combined,
            y_combined,
            max_samples=self.max_replay_size,
            random_state=self.random_state + round_id,
        )

        new_test = self.evaluate(X_test, y_test) if (X_test is not None and y_test is not None) else {}
        rec = UpdateRecord(
            round_id=round_id,
            config_name=self.name,
            decision="ACCEPT",
            reason="Unprotected adaptive update accepted blindly without filtering or validation.",
            incoming_samples=len(X_new),
            used_samples=len(X_new),
            old_test_metrics=old_test,
            new_test_metrics=new_test,
        )
        self.history.append(rec)
        return rec


class AdaptiveProtectedIDS(BaseIDS):
    """Configuration 3: Adaptive IDS with sample selection + validation-set safety gate."""

    def __init__(
        self,
        baseline_model: RandomForestClassifier,
        X_replay: np.ndarray,
        y_replay: np.ndarray,
        max_replay_size: int = 20_000,
        new_sample_weight: float = 4.0,
        replace_fraction: float = 0.60,
        conf_threshold: float = 0.80,
        margin_threshold: float = 0.25,
        min_tree_agreement: float = 0.70,
        max_mean_zscore: float = 5.0,
        max_per_class: int = 800,
        max_acc_drop: float = 0.005,
        max_f1_drop: float = 0.005,
        max_attack_recall_drop: float = 0.01,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            name="Adaptive-Protected IDS",
            baseline_model=baseline_model,
            X_replay=X_replay,
            y_replay=y_replay,
            max_replay_size=max_replay_size,
            new_sample_weight=new_sample_weight,
            replace_fraction=replace_fraction,
            random_state=random_state,
        )
        self.conf_threshold = conf_threshold
        self.margin_threshold = margin_threshold
        self.min_tree_agreement = min_tree_agreement
        self.max_mean_zscore = max_mean_zscore
        self.max_per_class = max_per_class
        self.max_acc_drop = max_acc_drop
        self.max_f1_drop = max_f1_drop
        self.max_attack_recall_drop = max_attack_recall_drop
        self.trusted_profiles = compute_trusted_class_profiles(
            self.X_replay, self.y_replay, random_state=random_state
        )

    def update(
        self,
        round_id: int,
        X_new: np.ndarray,
        y_new: np.ndarray | None = None,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        X_test: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
        bypass_selection: bool = False,
    ) -> UpdateRecord:
        if X_val is None or y_val is None:
            raise ValueError("AdaptiveProtectedIDS requires a clean validation set (X_val, y_val).")

        old_test = self.evaluate(X_test, y_test) if (X_test is not None and y_test is not None) else {}

        if bypass_selection:
            # Used for stress-testing the Validation Gate directly when stealthy poisoning bypasses selection
            X_sel = X_new
            y_sel = self.model.predict(X_new) if y_new is None else y_new
            sel_report = SampleSelectionReport(
                total_incoming=len(X_new),
                passed_confidence=len(X_new),
                passed_consistency=len(X_new),
                selected_after_balancing=len(X_new),
                class_counts_selected={},
                rejected_low_confidence=0,
                rejected_inconsistent=0,
            )
        else:
            X_sel, y_sel, sel_report = select_safe_update_samples(
                model=self.model,
                X_new=X_new,
                y_incoming=y_new,
                trusted_profiles=self.trusted_profiles,
                conf_threshold=self.conf_threshold,
                margin_threshold=self.margin_threshold,
                min_tree_agreement=self.min_tree_agreement,
                max_mean_zscore=self.max_mean_zscore,
                max_per_class=self.max_per_class,
            )

        if len(X_sel) == 0:
            rec = UpdateRecord(
                round_id=round_id,
                config_name=self.name,
                decision="REJECT",
                reason="No incoming samples passed confidence and consistency selection filters.",
                incoming_samples=len(X_new),
                used_samples=0,
                selection_report=sel_report.__dict__,
                validation_report=None,
                old_test_metrics=old_test,
                new_test_metrics=old_test,
            )
            self.history.append(rec)
            return rec

        candidate_model = fit_adaptive_rf(
            old_model=self.model,
            X_replay=self.X_replay,
            y_replay=self.y_replay,
            X_new=X_sel,
            y_new=y_sel,
            replace_fraction=self.replace_fraction,
            new_sample_weight=self.new_sample_weight,
            random_state=self.random_state + round_id,
        )
        X_cand_train = np.vstack([self.X_replay, X_sel])
        y_cand_train = np.concatenate([self.y_replay, y_sel])

        val_report: SafetyValidationReport = validate_candidate_model(
            old_model=self.model,
            candidate_model=candidate_model,
            X_val=X_val,
            y_val=y_val,
            max_acc_drop=self.max_acc_drop,
            max_f1_drop=self.max_f1_drop,
            max_attack_recall_drop=self.max_attack_recall_drop,
        )

        if val_report.decision == "ACCEPT":
            self.model = candidate_model
            self.X_replay, self.y_replay = stratified_subsample(
                X_cand_train,
                y_cand_train,
                max_samples=self.max_replay_size,
                random_state=self.random_state + round_id,
            )
            self.trusted_profiles = compute_trusted_class_profiles(
                self.X_replay, self.y_replay, random_state=self.random_state + round_id
            )
            used = len(X_sel)
        else:
            used = 0

        new_test = self.evaluate(X_test, y_test) if (X_test is not None and y_test is not None) else {}
        rec = UpdateRecord(
            round_id=round_id,
            config_name=self.name,
            decision=val_report.decision,
            reason=val_report.reason,
            incoming_samples=len(X_new),
            used_samples=used,
            selection_report=sel_report.__dict__,
            validation_report=val_report.to_dict(),
            old_test_metrics=old_test,
            new_test_metrics=new_test,
        )
        self.history.append(rec)
        return rec
