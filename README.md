# Adaptive-IDS (Base Working Prototype)

A working base implementation of an **Adaptive Intrusion Detection System (IDS)** using Random Forest on the 8 CIC-IDS2017 Parquet files, comparing **Static IDS**, **Adaptive-Unprotected IDS**, and **Adaptive-Protected IDS** with sample selection and validation-based safety gating.

## Implemented Pipeline (6 Core Steps)

1. **Dataset Preprocessing (`src/preprocess.py`)**
   - Loads all 8 Parquet files from `data/raw/` (2,313,810 total rows).
   - Cleans label text, handles missing/infinite values, removes 8 constant columns (leaving 69 numeric features), and prepares both `BinaryLabel` (`Benign` vs `Malicious`) and multiclass `Label` (15 classes).
   - Performs stratified sampling (`207,468` rows preserving 100% of rare attack classes) and creates 4 stratified splits in `data/processed/`:
     - `train.parquet` (103,732 rows)
     - `val.parquet` (31,125 rows)
     - `test.parquet` (41,492 rows)
     - `update.parquet` (31,119 rows)

2. **Random Forest Baseline IDS (`src/train_baseline.py`)**
   - Trains both a Binary Random Forest (`Benign` vs `Malicious`) and a Multiclass Random Forest (attack categories).
   - Computes Accuracy, Precision, Recall, F1 (weighted & macro), classification reports, and confusion matrices.
   - Saves models in `models/` and metrics in `results/baseline_metrics.json`.

3. **Three IDS Configurations (`src/ids_configs.py`)**
   - `StaticIDS`: Keeps the baseline Random Forest frozen across incoming updates.
   - `AdaptiveUnprotectedIDS`: Updates the Random Forest directly on incoming batches without sample filtering or validation checks.
   - `AdaptiveProtectedIDS`: Applies 3-stage sample selection and a validation-set safety gate before accepting any model update.

4. **Adaptive Update Mechanism (`src/ids_configs.py`)**
   - Introduces new sample batches from `update.parquet`, updates the Random Forest ensemble via incremental tree replacement over a stratified replay buffer + incoming samples, and logs old vs updated test metrics.

5. **Sample Selection + Safety Validation (`src/safety_gate.py`)**
   - **Confidence-based selection**: Probability and top-2 margin thresholding.
   - **Class representation**: Caps per-class and majority-class dominance.
   - **Consistency check**: Verifies incoming label agreement, Random Forest tree-vote agreement, and trusted class feature-profile z-score bounds.
   - **Safety validation gate**: Tests the candidate model against the current model on clean `val.parquet` and outputs an explicit `ACCEPT` or `REJECT` decision.

6. **Experimental Demonstration (`src/run_experiments.py`)**
   - Runs **Normal Update** (clean incoming batch), **Poisoning Simulation** (50% targeted attack-to-Benign evasion poisoning), and **Stealthy Gate Stress Test** (poisoned candidate reaching the validation gate).
   - Saves comparison tables (`results/experiment_comparison.csv`, `results/experiment_comparison.json`) and chart (`results/experiment_comparison.png`).

## How to Run

```bash
pip install -r requirements.txt
python src/preprocess.py
python src/train_baseline.py
python src/run_experiments.py
```
