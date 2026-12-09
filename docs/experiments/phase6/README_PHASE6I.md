# Phase 6I — BA threshold selection / F1 validation assessment

## Experimental question

Across the **same seven model configurations** and the **same five `last_causal3` chronological folds** from Phases 6F–6H, how do **validation F1** and **held-out test F1** compare when *every* anomaly threshold has been selected by **maximizing validation Balanced Accuracy**?

**Critical protocol:** training-only fitting → BA-optimized validation cutoff (tie: smallest score) → validation F1 **measured at that frozen BA-selected cutoff** → same cutoff on held-out test. **F1 never selects the anomaly cutoff.** GMM K still comes from training BIC; historical LSTM checkpoints are preserved.

- 7 configurations: `zscore`, `training_median` (canonical original Phase 6F), `isolation_forest`, `one_class_svm` (5k training cap), `arima_garch` (compact), `lstm_mae` (25 saved seed/fold runs), `lstm_gmm` (25 saved paired seed/fold runs).
- No LSTM retraining, no GMM refitting, no ARIMA fitting. The script **does reconstruct three classical estimators** (Z-score, Isolation Forest and OCSVM) using the exact previously frozen recipes to recover missing validation scores. It cross-checks their BA thresholds and test confusion and ranking metrics against the historical Phase 6F reports before returning any result.
- ARIMA-GARCH reuses aligned validation/test CSVs and verifies source fingerprints. The canonical training-median validation F1 comes from its original saved **validation confusion matrix**, not invented score arrays.
- The primary output is the newly produced **validation F1 at BA threshold** and its generalization gap against the held-out test F1. The model-family validation-F1 winner per fold is explicitly **exploratory**, not a new F1 threshold optimization or a prospectively defined nested model-selection protocol.

## Installation (WSL)

From your `datasci2-thesis` repo root, extract the ZIP **directly into the repo root**, preserving the `tests/` directory. It adds:

```
phase6i_validation_f1.py
phase6i_fairness_v12_frozen.py
README_PHASE6I.md
tests/test_phase6i_validation_f1.py
```

`phase6i_fairness_v12_frozen.py` is an isolated, unmodified snapshot of the same Phase 6F baseline code used in the completed fairness experiment. **It does not replace the existing `src/experiments/phase6/baseline_fairness.py`.**

Requirements: activate the original `(lgmma-phase6-gpu)` environment, including `numpy`, `pandas`, `scikit-learn`, `scipy`, `pyarrow` and `pytest`. No training dependencies are needed unless your installed baseline helper imports them (this snapshot does not).

## Commands

**1 — Regression tests**

```bash
python -m pytest -q tests/test_phase6i_validation_f1.py
```

**2 — Full manifest and path preflight (no fits or outputs)**

```bash
python phase6i_validation_f1.py --preflight
```

**3 — Fold 1 single-seed smoke (will reconstruct baseline scores, so costs CPU time)**

```bash
python phase6i_validation_f1.py --run --folds 1 --seeds 42 --out reproduction/phase6/phase6i_smoke_fold1_seed42_01
```

**4 — Full five folds and five neural seeds**

```bash
python phase6i_validation_f1.py --run --out reproduction/phase6/phase6i_ba_threshold_f1_validation_01
```

**5 — Archive report-only outputs**

```bash
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
root=Path('reproduction/phase6/phase6i_ba_threshold_f1_validation_01')
assert root.is_dir() and not (root/'INCOMPLETE_RUN.txt').exists(), 'Missing or incomplete 6I results'
out=Path('phase6i_ba_threshold_f1_validation_01.zip')
with ZipFile(out,'w',ZIP_DEFLATED) as z:
    for f in sorted(root.rglob('*')):
        if f.is_file(): z.write(f,f.relative_to(root.parent))
print('Created:',out)
PY
```

Upload that final report ZIP for interpretation and Phase 6H comparison.

If the smoke output folder exists already, use a new suffix `_02`; **no existing output directory is overwritten**. Preflight checks existence; full run additionally enforces SHA-256 source/labels/tensors/MAE/score archive hashes, exact BA threshold parity and recalculated held-out metric parity. Failures stop the run with an `INCOMPLETE_RUN.txt` marker. Never bypass the checks to force a desired result.

## Expected outputs

- `per_run_validation_and_test_metrics.csv` — 5 classical baseline records/fold, 5 MAE seed records/fold, 5 hybrid GMM seed records/fold (75 records in complete run; 25+50).
- `fold_mean_validation_and_test_metrics.csv` — seven configurations × five folds = 35 rows.
- `seven_model_validation_F1_comparison.csv` — 7 rows: validation F1, test F1, F1 gap, test BA, ROC-AUC, Average Precision.
- `exploratory_validation_F1_family_leaders.csv` — single fold-level diagnostic winner by validation F1 (not a new fitted model).
- `PHASE6I_RESULTS.md` — a narrative table, provenance, and limitations.
- `phase6i_summary.json` — input hashes, model/fold coverage, full versus subset status.

## Caveats

- Selecting the BA threshold and evaluating F1 **on the same validation partition** means validation F1 is a descriptive/tuning-stage performance measure, **not an unbiased estimate of generalization**. Only the chronological test fold assesses out-of-sample performance.
- Phase 6H already provides the held-out test F1 under BA selection. Phase 6I principally **adds validation-F1 assessment and parity replay**; do not present it as independent new evidence from previously unseen test data.
- Training-median ROC-AUC/AP on validation are unknown in the canonical report (no score arrays); the script does not impute them.
- Fold data are temporally dependent; seeds aren't independent chronological replicates. No iid p-values or confidence intervals are claimed.
- One-Class SVM 5,000-sample training cap, compact ARIMA four-order search, GARCH max-window scoring, and proxy-label limitations must be disclosed.
- Using F1 **to choose GARCH hyperparameters or LSTM training checkpoints** would require a different experiment with explicit predeclared selection rules, and is not done here.

**Never replace original Phase 6F/G/H reports with these results.**
