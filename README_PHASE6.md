# LGMMA-X Phase 6 — starter patch (isolated from frozen results)

**Status:** Source reviewed and 4 synthetic Phase 6 tests passed; scientific experiments **not run**. Python syntax compiled. TensorFlow training has **not** been executed in this review environment because TensorFlow is not installed and no market data were supplied.

## Files in this ZIP

- `src/experiments/phase6/label_protocols.py` — three label protocol diagnostics; strict sequence/timestamp alignment and 5-minute gap checks.
- `src/experiments/phase6/label_audit.py` — training-only fixed cutoffs; prevalence by train/validation/test; writes auditable manifest and sequence-level labels.
- `src/experiments/phase6/shared_threshold.py` — one higher-is-anomalous, validation-balanced-accuracy, `>=` policy using existing `src/modeling/verified` functions.
- `src/experiments/phase6/median_baseline.py` — training-median reconstruction errors on existing *scaled* 60x7 sequences; compare against validation/test proxy labels.
- `src/experiments/phase6/multiseed_train.py` — new LSTM checkpoints with seeds `11,23,42,57,101`, history JSON, training/validation/test MAE; saves weights and SHA-256 evidence.
- `tests/test_phase6_contracts.py` — four synthetic tests, not dependent on TensorFlow.

## Dependencies

Use the project's existing Python environment. Requires NumPy, pandas, scikit-learn, and a Parquet engine (`pyarrow` or `fastparquet`) for the label audit. TensorFlow is additionally required for five-seed training. The review container did not have `pyarrow` or TensorFlow, so the complete data/TF runs were not executed here.

## Safe installation

From the repository root, on branch `feature/phase6-experimental-revalidation`, **merge** the patch's `src/` and `tests/` into the repository. Do **not** replace the existing `src/modeling`, `src/baseline`, or `src/airflow/phase5f2` folders. The patch only adds files under `src/experiments/` and `tests/test_phase6_contracts.py`.

To check branch and files after extraction:

```powershell
git branch --show-current
git status --short
python -m unittest discover -s tests -p 'test_phase6_contracts.py' -v
```

If the test environment's Python differs from the Jupyter kernel, use the activated project's virtualenv Python instead.

## 6A: Run three-way label audit first

Expected *unscaled* split input files and sequence metadata from the existing LGMMA-X pipeline:

```powershell
python -m src.experiments.phase6.label_audit `
  --train src/modeling/data/split/train.parquet `
  --validation src/modeling/data/split/validation.parquet `
  --test src/modeling/data/split/test.parquet `
  --train-metadata src/modeling/data/sequence_metadata/train_sequence_metadata.parquet `
  --validation-metadata src/modeling/data/sequence_metadata/validation_sequence_metadata.parquet `
  --test-metadata src/modeling/data/sequence_metadata/test_sequence_metadata.parquet `
  --output reproduction/phase6/label_audit_run01
```

Outputs: `train_labels.csv`, `validation_labels.csv`, `test_labels.csv`, `prevalence.csv`, `manifest.json`.

**Interpret carefully:** `original_any60` reproduces the historical four-rule *definition* on split-bounded candles, but need not reproduce older labels bit-for-bit if the original artifacts were calculated with different preprocessing or time boundaries. `last_causal3` excludes retrospective flash; `at_least2_causal3` is a sensitivity analysis, not a validated independent ground truth. All three still use price-derived criteria, overlapping 60-candle inputs, and are thus not independent labels. Causality of all engineered input features still requires source review of `src/pipeline/`.

## 6C: Training-median baseline (after labels)

```powershell
python -m src.experiments.phase6.median_baseline `
  --train src/modeling/data/sequences/X_train.npy `
  --validation src/modeling/data/sequences/X_validation.npy `
  --test src/modeling/data/sequences/X_test.npy `
  --validation-labels reproduction/phase6/label_audit_run01/validation_labels.csv `
  --test-labels reproduction/phase6/label_audit_run01/test_labels.csv `
  --protocol last_causal3 `
  --output reproduction/phase6/median_baseline_run01
```

This uses per-feature medians fitted on *training sequences only*. Before interpreting, verify that existing `X_*.npy` arrays align with the rebuilt splits and metadata. **If the ingestion correction changes the input row counts or sequence IDs, regenerate all three arrays first** in a new Phase 6 output directory instead of mixing old arrays and new labels.

## 6B: Fresh LSTM training (after ingestion audit and frozen protocol)

```powershell
python -m src.experiments.phase6.multiseed_train `
  --train src/modeling/data/sequences/X_train.npy `
  --validation src/modeling/data/sequences/X_validation.npy `
  --test src/modeling/data/sequences/X_test.npy `
  --seeds 11,23,42,57,101 `
  --epochs 100 --patience 10 --batch-size 64 `
  --output reproduction/phase6/lstm_5seeds_run01
```

For a one-seed smoke run, use `--seeds 42` and a *different output directory*. Training must run under an environment with compatible TensorFlow and architecture code. Outputs per seed: best checkpoint weights (`best.weights.h5`), `history.json`, train/validation/test MAE arrays, and `summary.json`. The model checkpoint is **new training evidence**, not an authentication of the original Exp04 training history.

## Research safeguards

1. Verify original CSV loader and feature engineering first; `src/pipeline/` is not in the audit ZIP. One-row loss cannot be confirmed here.
2. The original source's `train.py` records only seed 42 and prints training loss without persisting history.
3. Original `src/baseline/statistical/zscore.py` selects from 2.5, 3.0, 3.5 based primarily on validation F1 and compares `scores > threshold`; isolation forest / OCSVM instead maximize validation balanced accuracy with `>=`. ARIMA-GARCH has another restricted candidate threshold list. Phase 6 must apply one policy to all models.
4. The original `proxy_labels.py` has an O(number of windows × number of candles) timestamp scan; the new label variant audit uses indexed segment endpoints instead. It still strictly verifies matching windows.
5. The flash-movement criterion requires future close values (2 + 4 five-minute candles). It is **retrospective** and not a causal detection reference.
6. `src/modeling/verified/` and `src/airflow/phase5f2/` must remain untouched.
7. Threshold calibration uses validation labels; do not tune models or protocols based on held-out test metrics.
8. Label-positive rates and baseline results remain **unknown** until run on your full datasets.
9. Never call a price-derived proxy label independently verified financial ground truth.
10. If your data or code are under institutional restrictions, do not upload the underlying source datasets without reviewing permissions.

## Remaining work before a full Phase 6 claim

- Inspect `src/pipeline/load.py` and feature-engineering modules and reconcile original CSV rows.
- Select a scientifically justified evaluation protocol; consider event-level or temporally disjoint held-out evaluation, not merely lower-prevalence relabeling.
- Rebuild every baseline score under that protocol; integrate seed-wise GMM / MAE ablations and a random-weight LSTM control.
- Add walk-forward folds, block bootstrap and uncertainty reporting.
- Add a separate Airflow Phase 6 DAG **after** the individual scripts run successfully.
- Write response-to-reviewer table mapping each comment to experiment, output and revised paper page.
