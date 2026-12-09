# Phase 6G — 1D GMM contribution test against frozen Phase 6F runs

This is a new research experiment. It **never** modifies prior LSTM checkpoints, Phase 6F records, or prepared arrays. Only a new `--out` directory is written.

## Requirements

Python environment with `numpy`, `pandas`, `scikit-learn`, `pytest` (for tests); existing WSL `lgmma-phase6-gpu` should already meet these requirements.

## Setup

Extract ZIP into the `datasci2-thesis` root. New files:

- `phase6_gmm_ablation.py`
- `tests/test_phase6_gmm_ablation.py`
- `README_PHASE6G.md`

Nothing should be overwritten from earlier phases.

## Test and preflight

```bash
python -m pytest -q tests/test_phase6_gmm_ablation.py
python phase6_gmm_ablation.py --preflight --folds 1 --seeds 42
```

## Fold 1, seed 42 smoke test

```bash
python phase6_gmm_ablation.py --run --folds 1 --seeds 42 --out reproduction/phase6/phase6g_smoke_fold1_seed42_01
```

Expected: raw-MAE parity with the archived Phase 6F fold report, one selected BIC-optimal GMM K, and paired held-out metrics. Numerical fitting/convergence still needs verification on user's actual dataset. Review `fold_01/seed_42.json` and the diagnostic output before proceeding.

## Full 25-model evaluation

```bash
python phase6_gmm_ablation.py --run --folds 1 2 3 4 5 --seeds 42 123 456 789 2026 --out reproduction/phase6/phase6g_gmm_25runs_01
```

Each fold/seed records `seed_XXX.json` and `seed_XXX_scores.npz` (original raw MAE and fitted GMM NLL; validation and test). A full summary and CSV tables are emitted at output root. Any existing output directory is refused; create a fresh `_02` directory for reruns.

## Method

- Source arrays: saved train, validation and held-out MAE per seed from `walkforward_runs_01`.
- Training-only fit of 1D `GaussianMixture(K=2..5, covariance_type=full, n_init=10, random_state=42)`.
- Training-only centering/scaling of 1D MAE prior to GMM; this avoids sklearn's absolute covariance regularizer overwhelming small reconstruction-error variances. The transformation does not change within-fold ranking or selected K compared with an ideal unregularized density fit (but the regularized fit may differ numerically).
- K selected by the **training** BIC only; **validation** proxy labels select maximum Balanced Accuracy threshold using the same exact candidate and tie policy as Phase 6F fairness runner.
- Test partition is reserved for held-out metrics. Raw-MAE results must reproduce original archived Phase 6F fold-seed metrics before a GMM comparison is emitted.
- Results are paired comparisons, `GMM minus raw MAE`; summarize each fold across seeds, then five fold-level descriptive means. Seeds and overlapping windows are not independent experimental replicates; do not claim inferential significance from n=25.
- Only **1D GMM** is tested. A 7D feature-wise MAE ablation is separate and cannot be derived from scalar reconstruction errors.
- No claims about future forecasting, trading performance, or true market-event labels.

## Missing input error

Defaults assume `reproduction/phase6/walkforward_prepared_01` and `reproduction/phase6/walkforward_runs_01`. Override with `--prepared ... --runs ...` if your local layout differs.

## Caution

If GMM increases density anomaly scores for unusually *small* reconstruction errors, ROC-AUC/AP can be worse than raw-MAE ranking: negative log-density is not mathematically monotonic in MAE. This is a legitimate ablation result rather than necessarily a bug.
