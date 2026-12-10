# LGMMA-X Phase 7 — Paired Moving-Block Bootstrap, v1.2

**Status:** source-compatible implementation + synthetic tests; the 25 real fold/seed artifacts are on the researcher's local WSL machine and **must pass v1.2 preflight before analysis**. Do not report bootstrap confidence intervals until local real-data checks and runs pass.

## Prior v1.1 correction to provenance checks

The v1.0 kit compared Phase 6J `scalar_source_sha256` (the **Phase 6G run JSON report**) against the Phase 6G NPZ score file, producing a false blocker. The subsequent revisions validate the 1D NPZ against Phase 6G `score_archive_sha256` and separately validates the Phase 6G JSON report against Phase 6J `scalar_source_sha256`. No archived experiment is altered or rehashed in place. Synthetic regression tests check both hash roles, their corruption detection, and metric parity.

## v1.2 critical timestamp-unit and bootstrap-geometry correction

**Do not cite any v1.1 bootstrap intervals.** A real-data smoke run showed `segments=n` (every test observation treated as a single timestamp run). This means the L=60 analysis was effectively independent-observation resampling, **not a valid moving-block bootstrap**, despite the 9 tests passing. In pandas 3.x, `.array.asi8` of datetime64[us, UTC] is in **microseconds**, whereas the original code compared to 5-minute **nanoseconds**. v1.2 explicitly calls `.as_unit('ns')` before detecting 5-minute continuity.

A new fail-closed geometry preflight checks that true runs exist; every requested block length must have valid contiguous starts and at least half the fold's observations in runs sufficiently long to support that nominal block. The console prints the number of runs, longest run, singleton count, and supporting mass for each block length. This 50% policy is a conservative guard against mislabeled block lengths, not a theoretical guarantee of interval calibration. If a requested length is unsupported, select an empirically supportable shorter length and explain the sensitivity. **Do not edit frozen timestamp CSVs or bypass the check.**

Three new tests explicitly cover pandas microsecond timestamps, accidental singleton segmentation, and unsupported block lengths.

## Why this exists

Sir Gernale's **major Comments #10 and #21** specifically criticize interpreting 10 correlated chronological blocks as 10 independent observations and choosing a paired t-test versus Wilcoxon after Shapiro–Wilk. The requested replacement is a **moving-block bootstrap** with uncertainty intervals, including differences in ROC-AUC and balanced accuracy. The current revised five-fold results are point estimates, not uncertainty intervals.

This is the **first, focused comparison** needed to test the GMM contribution:

- `raw_mae`: frozen original per-sequence LSTM reconstruction MAE.
- `gmm_1d`: frozen 1D GMM negative-log-density scores.
- `gmm_7d`: frozen 7D GMM negative-log-density scores (exploratory follow-up).

Three paired comparisons are reported: **1D−raw**, **7D−1D**, and **7D−raw**.

**The remaining five conventional model configurations are NOT included in v1.2.** Their per-sequence scores must be exported and provenance-checked before a complete seven-model inferential comparison is possible. In particular the original training-median baseline has metrics but **not archived test scores**; never fake those scores or compute bogus CIs from its summary metrics.

## What it does

- Validates the **actual source SHA-256** for five test-label CSVs, 25 original scalar-GMM score `.npz` files, and 25 7D score `.npz` files (and their run report identities).
- Checks the exact `last_causal3` labels, their sequence IDs, ordered final-candle timestamps and fold-positive counts.
- Recalculates the frozen **test ROC-AUC and balanced accuracy** from the per-sequence scores and existing validation-selected thresholds, rejecting any mismatch with the saved Phase 6G and 6J reports.
- Keeps each validation-selected threshold **fixed** throughout resampling. No refitting, retraining, model selection, or threshold optimization is performed.
- Draws *paired, noncircular contiguous blocks* of test sequences, **without crossing five-minute timestamp gaps**, using the same sampled indices for each of the five neural seeds and all three scoring methods within a fold.
- Recomputes the ROC-AUC and BA on each resampled test sequence, averages **five seeds within each fold**, then takes the **equal-weight mean of the five folds**, consistent with the frozen primary report.
- Produces **95% percentile bootstrap intervals** for model metrics and *paired differences*. No t-test, Wilcoxon, Shapiro–Wilk, Holm-Bonferroni p-values or `Reject? Yes` judgments.
- Runs **block-length sensitivity** at 60, 120 and 240 sequences by default. These are preselected illustrative choices, not proven optimal. In short contiguous timestamp segments, a block may be shorter than the requested length.
- Saves source hashes, experiment settings, conditional uncertainty disclaimers, fold points and optional replicate arrays in a new output directory; **refuses to overwrite** it and leaves frozen artifacts unchanged.

## Installation / WSL commands

Place the ZIP in Windows Downloads (next to `datasci2-thesis`), then run from the existing active `(lgmma-phase6-gpu)` WSL session:

```bash
cd '/mnt/c/Users/Kyle Eva/Downloads/datasci2-thesis'
python -m zipfile -e \
  ../LGMMA_X_Phase7_Moving_Block_Bootstrap_Kit_v1_2.zip \
  ../lgmma-x-offline-archive/phase7-bootstrap-kit-v1_2
KIT=../lgmma-x-offline-archive/phase7-bootstrap-kit-v1_2/lgmma_phase7_bootstrap_v1_2
python -m pytest -q "$KIT/test_phase7_moving_block_bootstrap.py"
python "$KIT/phase7_moving_block_bootstrap.py" --root . --preflight
```

Expected preflight: five `PASS fold_XX` lines followed by `ARCHIVED SCORE/THRESHOLD/METRIC PREFLIGHT PASS`, with the three model metric pairs agreeing (up to stored precision) with the final reported scores: raw ~83.5448% ROC-AUC / 71.6763% BA; 1D ~83.3267% / 72.9157%; 7D ~82.5022% / 72.9033%. **Do not proceed if any mismatch appears.**

Then create a small **new**, non-destructive smoke analysis:

```bash
OUT=../lgmma-x-offline-archive/audit-reports/phase7_bootstrap_smoke_v1_2
python "$KIT/phase7_moving_block_bootstrap.py" --root . \
  --blocks 60 --replicates 100 --random-seed 20261209 \
  --run --out "$OUT"
```

After inspecting the results, run the final block-length sensitivity analysis in another **new** output folder:

```bash
OUT=../lgmma-x-offline-archive/audit-reports/phase7_bootstrap_final_v1_2
python "$KIT/phase7_moving_block_bootstrap.py" --root . \
  --blocks 60 120 240 --replicates 1000 --random-seed 20261209 \
  --run --out "$OUT"
```

Do not rerun a completed output path; the tool refuses overwrite. Choose a new suffix if needed.

## Output

- `per_fold_points.csv` — five fold-specific mean-of-five-seed ROC-AUC / BA values for each of three scoring variants.
- `model_confidence_intervals.csv` — point estimates and conditional 95% intervals per block length / metric / model.
- `paired_difference_confidence_intervals.csv` — 1D−raw, 7D−1D, 7D−raw, point delta and conditional interval. Differences are in **unit proportions** (multiply by 100 for percentage points).
- `bootstrap_replicates.npz` — equal-weight fold aggregated resampling scores, keyed by block length, with shape `(replicates, 3 models, 2 metrics)`.
- `bootstrap_manifest.json` — protocol, random seed, hashes, source-provenance inventory and limitations.
- `INCOMPLETE_RUN.txt` — remains on abnormal termination, and must not be cited as a finished experiment.

## Scientific interpretation (mandatory)

1. The intervals quantify **conditional empirical uncertainty under within-fold temporal resampling of the observed historical test periods, given fixed trained models**. They are not independent-market confidence intervals, causal effects, or guarantees of performance in future data.
2. Overlapping 60-candle sequences introduce strong serial dependence, and one dataset supplied all five fold test periods; contiguous block resampling approximates but cannot eliminate that dependence. Later training periods reuse observations from earlier fold testing, as permitted by expanding walk-forward evaluation.
3. Resampling **does not** treat the 25 seeds as 25 independent market experiments. It uses the **same block of test indices across all seeds and scoring methods for each fold**, averages within fold, then equally averages folds.
4. **All validation-BA thresholds stay frozen.** Binary classifications are recalculated only because bootstrap draws different test sequences, not because the decision threshold is retuned.
5. The 7D model was developed after earlier 1D results were seen; the 7D comparisons are therefore **exploratory** regardless of the resulting interval endpoints.
6. Positive labels come from price features overlapping the model inputs; bootstrap inference **cannot fix label circularity or supply external anomaly ground truth**.
7. Model-score and metric parity guards verify the same observed scores but do **not** replace the independent 25-checkpoint inference replay already completed under Comment #31.
8. Block-size sensitivity must be discussed. A CI excluding 0 for one length and including it for another is unstable evidence, not a clean rejection. Do not present adjusted p-values or declarations of 'statistical significance' based solely on this exploratory post-hoc analysis.
9. The original seven-model table is descriptive; do not claim bootstrap-tested superiority over One-Class SVM or Z-score until their aligned score arrays are incorporated and verified under the same design.

## Future extension

Use the Phase 6I baseline recipe and alignment logic to create **read-only, SHA-verified, per-sequence score exports for One-Class SVM, Z-score, Isolation Forest, ARIMA–GARCH, and training median** (not merely summary metrics), checking score-level parity to the existing final aggregate table before extending paired comparisons. Baseline score generation must be clearly labeled as source-recomputation when archived arrays were never retained. For the median, verify exact scoring and threshold parity rather than guessing or fabricating predictions. Then rerun the same bootstrap across the complete model set.
