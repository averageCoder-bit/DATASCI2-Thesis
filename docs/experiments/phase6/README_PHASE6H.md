# LGMMA-X Phase 6H — final reproducibility and descriptive statistical audit

This package audits the **already completed** Phase 6F (25 trained LSTM checkpoints, chronological walk-forward), Phase 6G (25 paired raw-MAE vs 1D-GMM evaluations), and the five-fold baseline reports (Z-score, canonical training median, Isolation Forest, capped One-Class SVM, compact ARIMA–GARCH).

**It does not retrain neural networks, re-fit GMMs or any baseline estimators, change thesis documents, or overwrite previous experiments.** It only reads existing artifacts and writes a new report directory.

## Install

Extract just the supplied `phase6h_audit.py`, `tests/test_phase6h_audit.py`, and this README into the root of `datasci2-thesis`, retaining the `tests/` folder. **Keep your existing `phase6_gmm_ablation.py` from Phase 6G.**

Activate `lgmma-phase6-gpu` in WSL. Dependencies already used by Phase 6G are NumPy, SciPy, pandas, scikit-learn, and pytest. The new audit does not depend on TensorFlow for inference; it checks files saved by the completed training processes.

## Execute

### 1. Run unit and corruption-detection tests

```bash
python -m pytest -q tests/test_phase6h_audit.py
```

Expected for this package: **21 passed**.

### 2. Preflight the complete 25/25 score-level audit

```bash
python phase6h_audit.py --preflight
```

This is read-only. It validates the saved Phase 6F design tensors and chronological labels, 25 checkpoint hashes and MAE file hashes, all 25 Phase 6G NPZ score archives, validation threshold policies, independent test scores and confusion matrices, and the canonical baseline reports. **It may read substantial files over `/mnt/c`**, but it does not fit models.

### 3. Produce the final report set in a fresh directory

```bash
python phase6h_audit.py --run --out reproduction/phase6/phase6h_final_score_audit_01
```

If a saved directory exists already, choose `_02` instead. The tool **refuses to overwrite** an existing directory.

### 4. Review the results

```bash
cat reproduction/phase6/phase6h_final_score_audit_01/CHAPTER_IV_V_RESULTS_DRAFT.md
```

For sharing the result, archive the report files with the Python standard library (no `zip` executable necessary):

```bash
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
root = Path('reproduction/phase6/phase6h_final_score_audit_01')
out = Path('phase6h_final_score_audit_01.zip')
assert root.is_dir() and not (root/'INCOMPLETE_AUDIT.txt').exists()
with ZipFile(out, 'w', ZIP_DEFLATED) as z:
    for f in root.rglob('*'):
        if f.is_file(): z.write(f, f.relative_to(root.parent))
print('Created', out)
PY
```

## Output files

| File | Purpose |
|---|---|
| `gmm_score_level_audit_25.csv` | Only created in full mode. Per-seed SHA check, score-to-original-MAE parity, threshold & metric replay, prediction flips, Spearman rank correlation. |
| `gmm_per_seed_metrics_verified.csv` | All 25 paired model metrics, validated against both report JSON and original Phase 6F fold mean. |
| `gmm_selected_K_and_BIC.csv` | K=2..5 training BIC for each fitted seed, selected K, upper-bound selection flags. |
| `gmm_fold_paired_deltas.csv` | Fold means across seeds and paired GMM-minus-MAE deltas for all six metrics. |
| `all_models_fold_metrics.csv` | Five chronological fold results for **seven** configurations including full 1D hybrid. |
| `all_models_five_fold_means.csv` | Unweighted fold averages for seven configurations. |
| `descriptive_model_vs_lstm_fold_deltas.csv` | Pairwise fold-level mean differences, sample SD, sign counts, leave-one-fold-out (LOFO) ranges. |
| `phase6h_summary.json` | Machine-readable results and audit tier. |
| `input_fingerprints.json` | SHA-256 of original report sources and this audit code. |
| `CHAPTER_IV_V_RESULTS_DRAFT.md` | Manuscript-ready descriptive tables, interpretation boundaries, and limitations. **Review wording with adviser before publication.** |

## Separate report-only mode — lower evidence tier

When only archived JSON/CSV reports are available, you can execute:

```bash
python phase6h_audit.py --report-only --run --out reproduction/phase6/phase6h_report_only_01
```

This validates report arithmetic and cross-report consistency but **cannot** claim to have independently reproduced ROC-AUC/AP from the archived score arrays. It outputs an explicitly labelled `report_only` status and **does not produce** `gmm_score_level_audit_25.csv`.

The ZIPs already uploaded to ChatGPT were used to create a separate **report-level preview**. Do not mistake that preview for a complete score-level audit until the local command above passes.

## Default paths

- Phase 6G: `reproduction/phase6/phase6g_gmm_25runs_01`
- Saved Phase 6F design: `reproduction/phase6/walkforward_prepared_01`
- Saved LSTM runs: `reproduction/phase6/walkforward_runs_01`
- Canonical five-fold LSTM summary: `reproduction/phase6/walkforward_report_final_25runs/walkforward_summary.json`
- Z-score and median: `reproduction/phase6/baseline_fairness_zscore_median_5folds_01`
- Isolation Forest: `reproduction/phase6/baseline_fairness_iforest_5folds_01`
- One-Class SVM: `reproduction/phase6/baseline_fairness_ocsvm_5folds_01`
- Compact ARIMA–GARCH: `reproduction/phase6/baseline_fairness_arima_garch_compact_5folds_01`

If your filenames differ, use `--help` to see the corresponding CLI path overrides. `--preflight` and `--run` are mutually exclusive. Without `--report-only`, full score verification is enforced.

## Valid scientific interpretation

* The five chronological test folds are the primary descriptive comparison units; each LSTM/GMM fold is the average of five random-seed runs. Treating the 25 overlapping evaluations as 25 independent observations would be invalid.
* Each metric's fold-level sample SD, range, and leave-one-fold-out summary describe variability/sensitivity, **not inferential 95% confidence intervals**. No p-values are reported because temporal dependence and small number of chronological folds invalidate naive iid inference.
* The dataset's `last_causal3` labels are **proxy labels**, not independent ground truth.
* `training_median` uses the canonical saved Phase 6F report and is not refitted. Baseline score arrays and model fits are not independently reproduced by this tool.
* One-Class SVM is capped to 5,000 training sequences; ARIMA–GARCH uses a **four-candidate compact ARIMA** selection, not the original 108-candidate selection. Do not describe them as equally tuned against all other models.
* The original ARIMA–GARCH maximum-of-60-candles score must be disclosed alongside the final-candle proxy-label target.
* All 25 Phase 6G mixtures selecting **K=5** (the highest candidate) means the 2–5 search bound is active. Do not call K=5 globally optimal.
* Phase 6E's **7D error-vector experiment** used a distinct single split and must be discussed as **separate supporting evidence**, not pooled with the five chronological folds (see the optional historical context appendix shipped with this package).
* Changes in ROC-AUC/AP can occur even with zero classification flips. Ranking, binary-threshold, and density-interpretation claims must be separated.

## Fail-closed behavior

Errors on mismatched counts, protocol, source fingerprints, fold coverage, threshold policy, GMM K/BIC choice, original MAE bytes, checkpoint SHA, score SHA, replayed test metrics, or missing score files stop execution with a nonzero exit code. The code never silently replaces a missing score with a stored metric. On output-generation failure, an `INCOMPLETE_AUDIT.txt` marker remains.

**Reproducibility chain:** `Phase6F prepared manifest → 25 LSTM checkpoint + train/val/test MAE sets → Phase6G 25 GMM fits + archived NPZ scores → Phase6H score replay + fold-aware descriptive reports`.
