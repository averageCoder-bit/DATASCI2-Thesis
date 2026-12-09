# Phase 6J v1.1 — Reconstruction-Parity Compatibility Fix

## Why the first smoke test failed

The original `src/experiments/phase6/multiseed_train.py::recon_mae` computed the saved scalar MAE with:

```python
batch = np.asarray(sequences[i:i+batch_size], dtype=np.float32)
reconstructed = model.predict(batch, batch_size=batch_size, verbose=0)
mae = np.mean(np.abs(batch-reconstructed), axis=(1,2))
```

Phase 6F `run_manifest.json` for all five fold/seed-42 archived evidence items records `hyperparameters.batch_size = 64`. The Phase 6J v1.0 runner erroneously defaulted to batch size **256** and subtracted after casting arrays to float64; the latter was not the exact historical calculation. The screenshot shows a maximum absolute MAE discrepancy ~0.00233959 on Fold 1 / Seed 42 train sequences.

v1.1 selects the **archived run's own batch size** automatically and mirrors the **float32 input/prediction/error arithmetic**. It rejects an explicit batch override that differs from the archived value. It does *not* increase parity tolerance, change GMM selection, change evaluation, or retrain the LSTM.

**This is a compatibility fix, not yet empirically verified against your local GPU/checkpoints.** If parity still fails, do not increase the tolerance. Investigate TF/cuDNN/runtime differences or checkpoint architecture and supply the next traceback.

## Safe replacement

Extract into the repository root, overwriting only the two Phase 6J helper filenames if they already exist:

```
phase6j_vector_gmm.py       # revised script
phase6j_reference_6g.py     # unchanged matching reference
README_PHASE6J_v1_1.md
 tests/test_phase6j_vector_gmm.py
 tests/test_phase6g_reference.py
```

The `reproduction/phase6` source artifacts remain untouched. Version v1.0's **incomplete smoke output folder** should be kept for troubleshooting or archived later; do **not** resume it with v1.1 because configuration and implementation changed.

```bash
cd '/mnt/c/Users/Kyle Eva/Downloads/datasci2-thesis'
python -m pytest -q tests/test_phase6j_vector_gmm.py tests/test_phase6g_reference.py
python phase6j_vector_gmm.py --preflight --folds 1 --seeds 42
python phase6j_vector_gmm.py --run --folds 1 --seeds 42 \
  --out reproduction/phase6/phase6j_7d_smoke_fold1_seed42_v1_1
```

The smoke test should report `replaying original Phase 6F batch_size=64`, then MAE parity checks on **train**, **validation**, and **test**, followed by GMM fitting if all three pass.

Run all 25 only **after** that completes:

```bash
python phase6j_vector_gmm.py --run \
  --out reproduction/phase6/phase6j_7d_25runs_v1_1
```

Use `--resume` only on a partially completed **v1.1** output folder with an identical configuration and script. Expect TensorFlow informational messages about oneDNN/GPU; those messages are not in themselves an error.

## What if parity still fails?

Do not average away the mismatch or change `--mae-atol/--mae-rtol`. Confirm the local TF version matches the original manifests (`2.20.0` in the saved Phase 7 evidence), and capture the `replaying original Phase 6F batch_size=...` line and full `7D-to-scalar MAE parity` error. More targeted reproducibility diagnostics may then be necessary (same checkpoint, original `recon_mae`, runtime/backend, shape, deterministic kernel options).

## Scientific design unchanged

Five chronological folds × five seeds; seven time-averaged per-feature reconstruction errors; training-only StandardScaler; full-covariance 7D GMM with K=1..10 selected by training BIC; classification cutoff by validation BA; primary held-out evaluation ROC-AUC and BA. No test-label influence on fitted GMM or threshold selection.
