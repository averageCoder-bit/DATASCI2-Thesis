Phase 6C — LSTM direct-MAE vs. training-median comparison
==========================================================

Extract into the repository root. Existing files are NOT replaced: this patch adds
src/experiments/phase6/compare_lstm_median.py and tests/test_phase6_comparison.py.

In WSL2 with the GPU virtual environment active:

python -m pip install pandas scikit-learn
python -m unittest discover -s tests -p 'test_phase6_comparison.py' -v

python -m src.experiments.phase6.compare_lstm_median \
  --runs './reproduction/phase6/lstm_five_seeds_01' \
  --sequences './reproduction/phase6/corrected_dataset_01/sequences' \
  --validation-labels './reproduction/phase6/label_audit_01/validation_labels.csv' \
  --test-labels './reproduction/phase6/label_audit_01/test_labels.csv' \
  --baseline-json './reproduction/phase6/median_last_causal3_01/metrics.json' \
  --protocol last_causal3 \
  --output './reproduction/phase6/lstm_vs_median_last_causal3_01'

Outputs:
- lstm_per_seed_metrics.csv: raw per-seed test metric rows and provenance
- comparison_summary.json: means/sample SD, baseline deltas, thresholds and file checksums

No LSTM retraining. This uses the existing shared validation-only threshold rule.
Do not select a seed based on test metrics. All five seeds are reported.
The original 'last_causal3' label definitions remain proxy references, not verified ground truth.
