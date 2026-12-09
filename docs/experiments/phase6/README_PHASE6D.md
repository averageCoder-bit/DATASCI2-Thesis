# Phase 6D — Five-seed direct MAE versus scalar GMM negative log-density

### Purpose

Investigate whether fitting a scalar Gaussian mixture on each trained LSTM's training reconstruction errors improves detection relative to directly ranking sequence MAE. The five LSTM checkpoints are frozen and NOT retrained or modified.

### Install

From Ubuntu WSL2 with your `lgmma-phase6-gpu` virtual environment activated and your repo root as the current working directory:

```bash
python -m zipfile -e "../LGMMA-X_Phase6D_GMM_Ablation.zip" .
python -m pip install pandas scipy scikit-learn
python -m unittest discover -s tests -p 'test_phase6_gmm_ablation.py' -v
```

### Run

```bash
python -m src.experiments.phase6.gmm_ablation \
 --runs './reproduction/phase6/lstm_five_seeds_01' \
 --sequences './reproduction/phase6/corrected_dataset_01/sequences' \
 --comparison-json './reproduction/phase6/lstm_vs_median_last_causal3_01/comparison_summary.json' \
 --validation-labels './reproduction/phase6/label_audit_01/validation_labels.csv' \
 --test-labels './reproduction/phase6/label_audit_01/test_labels.csv' \
 --protocol last_causal3 \
 --max-components 10 \
 --output './reproduction/phase6/gmm_ablation_last_causal3_01'
```

### Inspect

```bash
cat reproduction/phase6/gmm_ablation_last_causal3_01/gmm_ablation_summary.json
column -s, -t reproduction/phase6/gmm_ablation_last_causal3_01/per_seed_gmm_ablation.csv | less -S
```

### Outputs

- `gmm_ablation_summary.json`: mean/SD and per-seed comparisons, thresholds, model parameters metadata, hashes.
- `per_seed_gmm_ablation.csv`: six test metrics for direct MAE and GMM NLL per seed, as well as deltas.
- `training_bic_by_seed.csv`: BIC/AIC results for every candidate K and seed.
- `seed_<seed>/report.json`, `gmm_parameters.npz`, `validation_gmm_nll.npy`, `test_gmm_nll.npy`: per-seed outputs.

### Research safeguards

- GMM parameters and number of components are fitted/chosen on TRAIN reconstruction MAE only; labels aren't used for GMM fitting.
- Validation labels select a balanced-accuracy-optimal decision threshold separately for each score. Test labels only assess performance.
- Direct-MAE test results and thresholds are recalculated and compared against the Phase 6C evaluation, to prevent accidental changes to the baseline.
- SHA-256 input checks ensure the LSTM models, MAE arrays, labels, and data are the same as Phase 6C.
- The score `-log p(MAE)` can be **nonmonotonic** in MAE. High scores may occur for unusually low as well as high reconstruction errors. This is an inherent behavior of density scoring and needs interpretation.
- If BIC selects K=10, that is a search-boundary minimum, not proof that K=10 is globally optimal.
- Repeated-seed SD is NOT a dependence-corrected confidence interval; overlapping windows and proxy labels remain major limitations.
- `original_any60` and `at_least2_causal3` are eligible for separate, documented sensitivity evaluations; do not pick protocols based on test scores.
