# LGMMA-X — Final ROC-AUC + Balanced Accuracy Baseline Reporter (v1.0)

This is a **reporting and verification script**, not a new experiment. It audits the
**existing Phase 6I** seven-model results and the **completed Phase 6J** 7D-GMM
ablation, then regenerates the final results tables and primary-metric figures.
It does not train, refit, recalibrate, or modify the original results.

## What it verifies

1. Phase 6I is complete: five chronological folds and all seven configurations.
2. All 75 per-run Phase 6I records exist: five classical baselines per fold,
   plus five LSTM-MAE and five LSTM-GMM seeds per fold.
3. All rows record **validation BA** threshold selection, not F1 selection;
   validation BA tie policy is the same across model families.
4. Confusion-count arithmetic reproduces reported precision, recall, F1,
   and balanced accuracy, and ROC-AUC/AP values lie in [0,1].
5. Recomputed equal-weight fold–seed summaries match original Phase 6I
   fold and seven-model CSVs (without pooling prediction counts).
6. Test/validation label counts match across model families within each fold.
7. The Phase 6J completed summary and per-fold 1D/raw comparison match the
   Phase 6I fold metrics, the seven-dimensional scores, reported deltas,
   and fold-improvement counts.
8. Source CSV/JSON SHA-256 hashes are saved alongside the output report.

**Important scope:** the runner does NOT recompute ROC-AUC or AP from raw
per-sequence scores, since the input Phase 6I reporting CSVs do not contain
them. The previously verified Phase 6I results remain the source. An external
reproduction release should include the raw scores and proxy labels.

## Running under WSL from your repo root

Extract `final_baseline_report.py` and the `tests/` directory into
`/mnt/c/Users/Kyle Eva/Downloads/datasci2-thesis`.

```bash
cd '/mnt/c/Users/Kyle Eva/Downloads/datasci2-thesis'

python -m pytest -q tests/test_final_baseline_report.py

# Verify existing Phase 6I + 6J source artifacts without writing outputs
python final_baseline_report.py --preflight \
  --out reproduction/phase7/final_baseline_metrics_01

# Generate one complete, new report folder
python final_baseline_report.py \
  --out reproduction/phase7/final_baseline_metrics_01
```

Default input folders:

- `reproduction/phase6/phase6i_ba_threshold_f1_validation_01/`
- `reproduction/phase6/phase6j_7d_25runs_01/`

The script **refuses to overwrite an existing output folder**. Choose a new
suffix (e.g. `_02`) for reruns. If your folders are somewhere else, pass
`--phase6i /path/to/phase6i` and `--phase6j /path/to/phase6j`.

Optionally, use `--baseline-only` if only the seven-model report is needed.
That does not include the 7D ablation.

## Outputs

- `FINAL_BASELINE_EVALUATION.md`: thesis-oriented comparison and limitations.
- `seven_model_primary_and_secondary_metrics.csv`: final fold macro averages.
- `seven_model_fold_level_metrics.csv`: 35 fold-level rows.
- `fold_proxy_positive_rates.csv`: fold-level validation/test prevalence.
- `gmm_1d_7d_fold_ablation.csv`: Phase 6J per-fold values.
- `seven_models_plus_7d_ablation.csv`: combined research summary, **not** an
  eight-model leaderboard.
- `primary_roc_auc.png`: chart of primary ROC-AUC values.
- `primary_balanced_accuracy.png`: chart of primary BA values.
- `source_sha256.json`: input-file hashes.

## Interpretation rules

- **ROC-AUC**: threshold-independent evaluation using continuous test scores.
- **BA**: threshold-dependent evaluation using the already-frozen, maximum-
  validation-BA cutoff. ROC-AUC itself does not choose that cutoff.
- **AP / F1 / precision / recall**: supporting metrics, all retained in report.
- Mean per fold over neural seeds, then mean over the five chronological
  folds. The 25 runs are **not** 25 independent market periods.
- Phase 6J was an exploratory follow-up after examining 1D GMM test results.
  Do **not** claim a prospective, untouched test decision justifying 1D as
  statistically better than 7D; report the observed pattern and caveats.
- The study evaluates agreement with feature-derived proxy labels, not
  independently established market anomalies.
- Do not treat the original Exp04's `original_any60` 87.02% F1 as directly
  comparable to the new `last_causal3` fold-macro results.

## Tests

The bundled tests cover correct Phase 6I values, invalid threshold selection,
corrupted confusion counts, duplicate rows, Phase 6J report structure, and
inconsistent Phase 6J summaries. The 6J test creates synthetic values for
schema validation only; **it does not claim scientific 7D results**.
