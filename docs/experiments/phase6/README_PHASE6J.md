# Phase 6J — Final 7D GMM walk-forward ablation (v1.0)

**Purpose:** Test whether using **seven feature-wise reconstruction errors** instead of **one scalar mean absolute error** improves the Gaussian Mixture Model contribution to LGMMA-X. This is the final controlled 7D follow-up against the already completed Phase 6F/6G runs.

**Status:** Implementation + synthetic/regression tests verified; **the 25-fold/seed empirical run has NOT been executed in this package** because the user's locally frozen LSTM checkpoints and prepared tensor files are not available in the package. Do not cite any unobserved 7D results.

## 1. Exact research design

- Five expanding chronological folds from `walkforward_prepared_01`, five neural seeds (42, 123, 456, 789, 2026).
- Reuses each fold's **frozen** LSTM model `best.weights.h5`; does **not** train the neural network again.
- Original neural architecture: `src.modeling.architecture.autoencoder.LSTMAutoencoder`, configured using each saved `run_manifest.json` (`hidden_units=128`, `latent_dim=32`, `dropout=0.1`, sequence length 60, feature count 7 in the recorded Phase 6F run).
- From each reconstructed sequence of shape `(60,7)`, compute **seven feature-wise MAEs**, `mean(abs(X - reconstruction), axis=timesteps)`, giving one `(7,)` vector per sequence.
- **Critical integrity check:** the arithmetic mean of each 7D vector must reproduce the original archived per-sequence raw MAE from Phase 6F to the declared numerical tolerance, for all **train, validation and test** partitions. Refuse to continue otherwise.
- Fit `StandardScaler` on **training 7D errors only**, transform validation/test using the same scaler.
- Fit full-covariance 7D `GaussianMixture`; test K **1–10**, `n_init=2`, `max_iter=200`, `reg_covar=1e-5`, random state 42. Select **minimum converged training BIC** only. This matches the earlier 7D exploratory recipe rather than tuning based on observed test results.
- Convert 7D errors to anomaly scores via **negative GMM log density**. Pick each classification threshold by **maximizing validation Balanced Accuracy**, using the archived Phase 6G candidate/tie policy. Apply the frozen threshold to held-out test scores. **Test labels are not used for fitting, BIC, or threshold selection.**
- Compare held-out ROC-AUC and BA (primary), AP, F1, precision, and recall (secondary) against **the identical frozen raw LSTM MAE and original Phase 6G 1D GMM**. Aggregate arithmetic means **first across five seeds per fold, then across five folds**. Report the number of folds in which 7D improves over each comparator.

**Note on evaluation:** The vector score is not guaranteed to improve either ROC-AUC or BA: GMM negative log density can assign a high anomaly score to unusually *small* as well as large reconstruction errors. This experiment is **exploratory** because the 1D results were previously inspected. It does not establish independent, externally verified real-market anomaly detection, and the 25 overlapping-window seed/fold evaluations are not 25 independent replicates.

## 2. Installation

Extract the ZIP **into the `datasci2-thesis` root**, preserving the paths:

```text
phase6j_vector_gmm.py
phase6j_reference_6g.py        # isolated, byte-equivalent copy of the prior 6G helper
README_PHASE6J.md
tests/test_phase6j_vector_gmm.py
tests/test_phase6g_reference.py
```

All filenames are new; **do not replace the existing** `phase6_gmm_ablation.py`, Phase 6F/6G reports, checkpoints, or datasets.

From WSL:

```bash
cd '/mnt/c/Users/Kyle Eva/Downloads/datasci2-thesis'
# Activate the existing lgmma-phase6-gpu Python environment first.
python -m pytest -q tests/test_phase6j_vector_gmm.py tests/test_phase6g_reference.py
```

Uses the already-installed `numpy`, `pandas`, `scikit-learn`, and **TensorFlow for frozen checkpoint inference**. `pytest` is used for tests. For the complete run, the repo must contain:

```text
reproduction/phase6/walkforward_prepared_01/
reproduction/phase6/walkforward_runs_01/
reproduction/phase6/phase6g_gmm_25runs_01/
src/modeling/architecture/{autoencoder,encoder,decoder}.py
```

If these locations differ, use `--prepared`, `--runs`, `--scalar` with **paths to your original data**, never copies from mismatched runs.

## 3. Execution steps

**A — Verify the exact original files first (read-only):**

```bash
python phase6j_vector_gmm.py --preflight --folds 1 --seeds 42
```

If the single-pair preflight passes, verify all available folds/seeds:

```bash
python phase6j_vector_gmm.py --preflight
```

The preflight checks manifests, hashes, training provenance, original raw MAE test-metric parity, and 1D GMM report provenance. It **does not** yet load LSTM weights or generate 7D vectors; those are checked during the following smoke run.

**B — One-pair smoke test using the full intended GMM component search:**

```bash
python phase6j_vector_gmm.py --run --folds 1 --seeds 42 \
  --out reproduction/phase6/phase6j_7d_smoke_fold1_seed42_01
```

Before proceeding, verify the terminal printed passed **7D-to-archived MAE parity** for `train`, `validation`, and `test`, selected K, and held-out deltas. If the architecture source changed since checkpoint creation, `.load_weights()` or MAE parity will fail. **Do not disable parity checks or use another network solely to make the test run.**

**C — Full 25-run experiment (NEW output directory):**

```bash
python phase6j_vector_gmm.py --run \
  --out reproduction/phase6/phase6j_7d_25runs_01
```

The 7D GMM may take substantial computation due to **25 training-only K searches over full training vectors**; it also reconstructs train/validation/test vectors for each frozen checkpoint. It uses no additional LSTM training, but inference and GMM fitting still require resources.

**D — Resume an interrupted run, without refitting verified completed pairs:**

```bash
python phase6j_vector_gmm.py --run --resume \
  --out reproduction/phase6/phase6j_7d_25runs_01
```

Resume requires the **same** source directories, script hashes, seed/fold selection and model/GMM settings. It checks hashes of already saved per-pair files and validates any cached vectors against the original scalar MAE. An `INCOMPLETE_RUN.txt` marker remains until every requested fold/seed report and aggregate is completed. Never cite an output folder with this marker.

## 4. Model-factory fallback

Normally **do not specify `--factory`**: the runner reconstructs the real Phase 6F `LSTMAutoencoder` using hyperparameters in the saved run manifest. It loads the archived `.weights.h5` and rejects a mismatch.

If your local Phase 6F architecture was renamed, inspect the original `src/modeling/architecture/autoencoder.py` and supply a compatible zero-argument or shape-parameterized builder with:

```bash
python phase6j_vector_gmm.py --run --folds 1 --seeds 42 \
  --factory some_module:original_checkpoint_compatible_builder \
  --out reproduction/phase6/phase6j_7d_adapter_smoke_01
```

A factory must return the **exact architecture trained in Phase 6F**, not a hypothetical equivalent. The archived scalar MAE parity check must pass; the factory cannot choose a model based on test outcomes. Avoid a custom factory if the standard original source is available.

## 5. Output structure

```text
reproduction/phase6/phase6j_7d_25runs_01/
├── run_configuration.json
├── INCOMPLETE_RUN.txt                 # REMOVED on successful completion
├── fold_01/
│   ├── seed_42_7d_vectors.npz         # train, validation, test feature errors + provenance
│   ├── seed_42_7d_fit_parameters.npz  # train-fitted scaler + GMM numerical parameters
│   ├── seed_42_7d_scores.npz          # validation/test NLL scores
│   └── seed_42.json                   # hashes, BIC candidates, thresholds, test metrics, parity
├── ... fold_02–fold_05 ...
├── per_seed_metrics.csv
├── fold_mean_metrics.csv
└── phase6j_summary.json
```

For manuscript interpretation, report **ROC-AUC, BA**, AP, F1, precision and recall for **raw MAE / 1D GMM / 7D GMM**, all on identical folds/seeds. Include the fold-by-fold deltas, selected K values, and note whether improvement was concentrated in a single fold. A result favorable to 7D is not evidence that the already-inspected test sets can serve as a pristine prospective architecture-selection benchmark.

## 6. Package report-only results to share

This excludes large per-sequence reconstructed vectors and scores, but preserves run configuration, BIC selections, parity diagnostics, seed results and aggregate tables.

```bash
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
root = Path('reproduction/phase6/phase6j_7d_25runs_01')
assert (root/'phase6j_summary.json').is_file(), 'No Phase 6J final summary'
assert not (root/'INCOMPLETE_RUN.txt').exists(), 'Phase 6J incomplete'
output = Path('phase6j_7d_25runs_01_reports.zip')
assert not output.exists(), 'Refusing to overwrite report ZIP'
with ZipFile(output, 'w', ZIP_DEFLATED, compresslevel=9) as archive:
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix in ('.json', '.csv'):
            archive.write(path, path.relative_to(root.parent))
print('Created:', output)
PY
```

Send the report-only ZIP for a verified 1D-versus-7D comparison and manuscript amendments. Keep the full `.npz` evidence locally for reproducibility.

## 7. Scientific interpretation guardrails

1. **Primary evaluation:** test ROC-AUC and test Balanced Accuracy, not ROC-AUC-based threshold selection; choose threshold on validation BA only.
2. **Score and labels:** proxy `last_causal3` determines the binary sequence target from the last candle; both 1D and 7D score a **whole 60×7 sequence** based on reconstruction errors.
3. **Training vs randomness:** folds are chronological; seeds are repeated neural initializations within identical fold partitions.
4. **Pre-existing exploratory testing:** single-split 7D GMM (K 1–10 and 1–20) was already explored; this follow-up is reported transparently as exploratory, not secretly rebranded as new confirmatory evidence.
5. **Result may be negative:** GMM should be retained in the final architectural claim only when contribution is substantiated, not simply to preserve the acronym.
6. **No implied cleanup:** this runner writes only inside the new `--out` folder. It never deletes or edits Phase 6F, Phase 6G, or saved checkpoints.
