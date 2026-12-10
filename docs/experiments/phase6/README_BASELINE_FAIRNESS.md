# LGMMA-X Phase 6F — Baseline Fairness v1.2 (Canonical Median Parity Fix)

## Why v1.2 exists

The `baseline_fairness_smoke_02` runner completed successfully but its independently implemented training-median model differed slightly from the original fold_01 Phase 6F reference:

| Metric | Original `walkforward_runs_01/fold_01/median/metrics.json` | v1.1 independent median implementation |
|---|---:|---:|
| Balanced Accuracy | 0.6326222640003984 | 0.6370735590908585 |
| ROC-AUC | 0.7861052325642504 | 0.7853177027710234 |
| Average Precision | 0.24183950052230102 | 0.24150382641977167 |

The original `run_walkforward.py` explicitly calls `src.experiments.phase6.median_baseline`; the v1.1 fairness runner instead computed medians across the individually scaled **training rows**. The original baseline's saved `feature_medians` are nonzero, strongly indicating a different reference population such as overlapping training windows. The exact original median implementation is in `src/experiments/phase6/median_baseline.py`, which was **not supplied**, so the precise calculation remains to be confirmed against that source.

The original archived threshold-selection tie rule is **smallest score attaining maximum validation Balanced Accuracy**. The independent v1.1 fairness runner used a different tie rule (fewest predicted positives). Both differences undermine direct numerical parity.

## What v1.2 changes

1. **No second implementation of the production median baseline:** For real Phase 6F runs, the runner **reuses** the original `reproduction/phase6/walkforward_runs_01/fold_XX/median/metrics.json`, validating protocol, model name, SHA-256 hashes of all three prepared tensors and both label files, fold counts, confusion matrix, BA calibration, and threshold tie rule. This prevents the original study's baseline from being silently replaced by a different baseline. **It doesn't synthesize median predictions or score arrays** because the canonical `metrics.json` does not contain those arrays.
2. **Uniform BA tie policy for newly fitted models:** Sweeps validation scores and chooses the **smallest exact** score attaining maximal Balanced Accuracy. Other held-out metrics are reported, not optimized. ROC-AUC and Average Precision use continuous test scores.
3. **Exact prepared-fold tensor verification:** For real Phase 6F data, each model's three `X_*.npy` tensors and `*_labels.csv` must match the saved fold manifest's SHA-256. The runner independently recreates windows/labels from the corrected source, compares tensor values within 1e-6, labels exactly and validation/test endpoint timestamp order exactly, then **uses the original saved arrays** when fitting/scoring other models. A true mismatch raises an error.
4. **Regression tests:** 15 passed locally, including the actual fold_01 saved median report, original BA threshold tie rule, and tampered tensor rejection; synthetic end-to-end tests remain CPU-only. **This is not yet a real-data run with v1.2.**

## Installation

Extract into your `datasci2-thesis/` repository root, replacing only:

- `src/experiments/phase6/baseline_fairness.py`
- `tests/test_phase6_baseline_fairness.py`

The `reference/` files are only snapshots used by tests. **Do not replace any original Phase 6F manifest, seed checkpoint, archived median report, or output report.**

## First: run smoke test in WSL/Linux

```bash
python -m pytest -q tests/test_phase6_baseline_fairness.py
python src/experiments/phase6/baseline_fairness.py --preflight
python src/experiments/phase6/baseline_fairness.py --run --folds 1 --models zscore training_median --out reproduction/phase6/baseline_fairness_smoke_03
```

The script should print `WROTE 2 fold/model results` after validating prepared arrays. If it fails, **do not bypass guards**. Submit the exact error and we will reconcile the actual prepared arrays.

### Parity check

Inspect the copied canonical median metrics and the updated Z-score results:

```bash
python - <<'PY'
import json
from pathlib import Path
p=Path('reproduction/phase6/baseline_fairness_smoke_03/fold_01')
for name in ('training_median','zscore'):
    d=json.loads((p/f'{name}.json').read_text())
    print(name,'validation threshold',d['threshold_selection']['threshold'])
    print('test:',{k:d['test_metrics'][k] for k in ('balanced_accuracy','f1','roc_auc','average_precision')})
    print('provenance:',d['recipe'].get('fit'))
PY
```

**Expected canonical median:** validation threshold `0.7264121700749023`, test Balanced Accuracy `0.6326222640003984`, ROC-AUC `0.7861052325642504`, Average Precision `0.24183950052230102`. Any mismatch is a *failed parity check*.

Unlike the independent median scoring in v1.1, the canonical median row will **not** create a `training_median_test_predictions.npz`, because original `metrics.json` provides metrics, not raw scores. The Z-score row *will* generate `zscore_test_predictions.npz`.

## After smoke test succeeds

Run the corrected light Z-score and median baselines on all five folds into **a new output**:

```bash
python src/experiments/phase6/baseline_fairness.py --run --folds 1 2 3 4 5 --models zscore training_median --out reproduction/phase6/baseline_fairness_zscore_median_01
```

Then consider Isolation Forest and One-Class SVM, noting that the OCSVM currently samples a **training-only 5,000-sequence subset**, which is computationally tractable but not a full-fitting-equivalent comparison. Keep the original Exp04/`original_any60` numbers separate from all Phase 6F `last_causal3` results.

### What is NOT done

- v1.2 has **not** been executed against the user's complete `xauusd_5m_processed_corrected.parquet` or actual saved 5-fold arrays within the sandbox. This requires the user's local repo. A passing smoke test is required before any claim of numerical parity.
- Exact median method provenance beyond its saved report requires reviewing the original `median_baseline.py`, `shared_threshold.py`, and optionally the saved continuous median score arrays.
- ARIMA–GARCH is *not* fitted by this script; external scores require separate methodological/provenance audits. The historical six-model original-any60 comparison cannot be mixed with the new causal fold comparison.
- No significance claims, trading claims or externally verified anomaly-label claims are added.

## Tests run locally

```
python -m pytest -q tests/test_phase6_baseline_fairness.py
15 passed
python src/experiments/phase6/baseline_fairness.py --manifest reference/walkforward_design_manifest.json --preflight
VALIDATED Phase 6F manifest: protocol=last_causal3, folds=5
```
