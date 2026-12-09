# LGMMA-X — Phase 6E: Seven-dimensional reconstruction-error GMM

**Purpose:** Determine whether a **multivariate** density estimator provides discrimination beyond (i) direct scalar LSTM MAE and (ii) the **historical scalar-error GMM**. Uses the five **already-trained** LSTMs only; no new neural-network training.

## Design — what the dimensions mean

For each sequence `i` of shape `(60,7)` and engineered feature `j`:

`e[i,j] = mean_{t=1..60} |X[i,t,j] - X_hat[i,t,j]|`.

The `(N,7)` vector represents **feature-wise reconstruction errors**, *not* the seven raw feature values and *not* seven separate anomaly labels. These errors use the corrected sequence arrays and the saved Phase 6B checkpoints.

**Methods** on the same five seeds, held-out data and `last_causal3` label protocol:

1. Direct scalar reconstruction MAE (Phase 6C, archived control).
2. One-dimensional GMM negative log-density (Phase 6D, archived control).
3. Seven-dimensional **one-component full-covariance Gaussian** NLL (simple multivariate control; ordering equals regularized Mahalanobis distance).
4. Seven-dimensional **BIC-selected full-covariance Gaussian mixture** NLL (main new treatment).

Each density model is fitted on TRAIN only. A `StandardScaler` is fitted on TRAIN 7D errors only and applied unchanged to validation/test. For the GMM, `K=1..10`, training BIC chooses K (lowest K wins ties), `reg_covar=1e-5`, `n_init=2`, `max_iter=200`; these settings are frozen before looking at test results. No validation labels are used for selecting K. For each method, thresholds are selected by validation balanced accuracy as before, then applied to test. Higher NLL means more anomalous, though NLL is not guaranteed monotone in overall MAE.

**Statistical interpretation:** The five-seed SD measures initialization variability only. Overlapping XAU/USD sequences and price-derived proxy labels prevent treating this SD as a confidence interval for unseen market periods. Evaluate across walk-forward folds later.

## Installation (WSL2 Ubuntu from repo root)

Download `LGMMA-X_Phase6E_7D_GMM.zip` into the parent directory `Downloads/`, then:

```bash
python -m zipfile -e "../LGMMA-X_Phase6E_7D_GMM.zip" .
python -m pip install numpy pandas scipy scikit-learn
python -m unittest discover -s tests -p 'test_phase6_feature_gmm_7d.py' -v
```

### Step A — extract seven feature-wise errors (RTX 4050 inference, not training)

```bash
python -m src.experiments.phase6.extract_feature_errors_7d \
  --runs './reproduction/phase6/lstm_five_seeds_01' \
  --sequences './reproduction/phase6/corrected_dataset_01/sequences' \
  --comparison-json './reproduction/phase6/lstm_vs_median_last_causal3_01/comparison_summary.json' \
  --batch-size 64 \
  --output './reproduction/phase6/feature_errors_7d_01'
```

For every seed and split the extractor re-runs the exact archived LSTM architecture, checks weights and sequence SHA-256 values, and verifies that recomputed scalar MAE matches the prior 1D `.npy` within numerical tolerance (`atol=2e-5, rtol=1e-5`). It writes `*_error_7d.npy`, per-seed reports, and a central SHA-256 manifest. **Existing checkpoints and scalar score files are never modified.** If any check fails, stop and inspect rather than substituting a different checkpoint.

### Step B — fit and evaluate full-covariance 7D density estimators

```bash
python -m src.experiments.phase6.evaluate_gmm_7d \
  --runs './reproduction/phase6/lstm_five_seeds_01' \
  --sequences './reproduction/phase6/corrected_dataset_01/sequences' \
  --feature-errors './reproduction/phase6/feature_errors_7d_01' \
  --comparison-json './reproduction/phase6/lstm_vs_median_last_causal3_01/comparison_summary.json' \
  --scalar-gmm-json './reproduction/phase6/gmm_ablation_last_causal3_01/gmm_ablation_summary.json' \
  --validation-labels './reproduction/phase6/label_audit_01/validation_labels.csv' \
  --test-labels './reproduction/phase6/label_audit_01/test_labels.csv' \
  --protocol last_causal3 \
  --max-components 10 \
  --output './reproduction/phase6/gmm_7d_last_causal3_01'
```

A GMM with seven dimensions and full covariance is more expensive to fit than the scalar GMM; this fitting uses scikit-learn CPU by default. Nothing retrains the LSTM.

### Step C — check the results

```bash
cat reproduction/phase6/gmm_7d_last_causal3_01/phase6e_summary.json
cat reproduction/phase6/gmm_7d_last_causal3_01/per_seed_7d_comparison.csv
cat reproduction/phase6/gmm_7d_last_causal3_01/training_bic_7d.csv
```

Generated: per-seed raw 7D GMM/1-Gaussian validation and test NLL score arrays, scaler and GMM parameters, row-level CSV, BIC table, frozen-hash provenance manifest and aggregate five-seed summary. New output directories must be empty.

## Interpretation safeguards

- A lower training BIC does **not** imply better held-out anomaly ranking.
- If optimal K lands at the upper bound, report that the searched range did not establish a global optimal number of components.
- If the 7D GMM improves AP/ROC-AUC but not calibrated F1, describe both facts; do not tune parameters to maximize the already-observed test set.
- A 7D GMM improvement cannot uniquely be attributed to mixture complexity unless it beats the **one-component** 7D Gaussian too.
- Do not claim future-event prediction, causal anomaly detection, market profitability, or independently verified labels.
- No edits to the original thesis checkpoint or original 70:15:15 split; walk-forward is a separate subsequent experiment.
