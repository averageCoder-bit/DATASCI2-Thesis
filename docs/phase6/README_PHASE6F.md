# LGMMA-X Phase 6F — Expanding-window walk-forward evaluation

## Purpose / status

Reproducible **five-fold** chronological evaluation addressing Prof. Gernale's expanding-fold / recalculated-proxy-threshold suggestion. This patch is **new code**, tested on synthetic data and unit tests, **not yet run on your actual XAU/USD data**. Frozen Phase 6A–6E artifacts must not be overwritten.

Primary and predeclared evaluation: LSTM-AE with **direct sequence reconstruction MAE** against the **training-median reconstruction baseline**, both evaluated against `last_causal3` proxy labels. The scalar/7D GMM comparisons remain separate exploratory results. If included in walk-forward later, specify the added comparisons as secondary and don't choose configurations by inspecting walk-forward test metrics.

## Five-fold design

All cutoffs are in the **chronologically ordered corrected processed candle rows**, not calendar quarters. For 188,338 corrected rows, the exact cutoffs are computed as `int(n*fraction)` and preserved in each fold's manifest.

| Fold | Training rows | Validation rows | Test rows |
|:--:|:--|:--|:--|
| 1 | earliest 0–40% | 40–50% | 50–60% |
| 2 | earliest 0–50% | 50–60% | 60–70% |
| 3 | earliest 0–60% | 60–70% | 70–80% |
| 4 | earliest 0–70% | 70–80% | 80–90% |
| 5 | earliest 0–80% | 80–90% | 90–100% |

* Each fold's 60-candle windows are built **inside that partition only**. No windows cross training/validation/test boundaries or gaps in the 5-minute data. At partition boundaries, up to 59 candles of possible windows are dropped to avoid cross-boundary windows. Those lost windows are expected.
* **New RobustScaler** fitted only on that fold's training candles; used to scale the validation/test candles.
* Proxy cutoffs for extreme return, range expansion, and volatility burst (and historical flash threshold for parity) are **derived anew from that fold's unscaled training candles only**. Labels for the primary test use only **the last candle** and three causal criteria; no forward-looking flash outcomes.
* LSTM weights are freshly initialized and trained **within each fold** (max 100 epochs, early stopping patience 10, batch 64). The best weights and per-split scores are retained. **No reuse of Phase 6B final weights**: those weights have seen observations in future periods relative to early folds.
* Model threshold calibrated to maximum validation balanced accuracy only, then frozen for the later test interval. Same procedure applies to median and LSTM.
* All folds share the predefined feature set, preprocessing method, architecture, optimization and metrics. Avoid tuning to observed walk-forward test scores.
* Training/validation/test in each fold are ordered, but earlier fold test data will legitimately become later fold validation/training data. Cross-fold test intervals themselves are disjoint. Price dynamics and overlapping sequences within a fold remain dependent; do **not** report independent-observation p-values from the number of sequences or seeds.
* Source feature engineering of the corrected processed parquet was verified to use trailing returns/12-candle rolling features in the original pipeline; audit this assumption again if upstream processing changes. **Time-zone labeling requires verification** because the raw source may contain naive timestamps.

## 0. Dependencies and environment

Run within your Ubuntu/WSL2 terminal from `datasci2-thesis` with `(lgmma-phase6-gpu)` activated. The patch assumes the earlier Phase 6A scripts (`ingestion_audit.py`, `build_corrected_dataset.py`), `median_baseline.py`, `multiseed_train.py`, and common architecture/evaluation modules are present. Do **not** replace these earlier scripts with older copies.

```bash
python -m pip install pandas numpy scipy scikit-learn pyarrow joblib
```

PyArrow is needed for parquet I/O. TensorFlow with CUDA was already installed and GPU-tested in WSL2.

## 1. Extract patch and test

Place `LGMMA-X_Phase6F_WalkForward.zip` in Windows Downloads (one directory above the repo root); in WSL2:

```bash
python -m zipfile -e "../LGMMA-X_Phase6F_WalkForward.zip" .
python -m unittest discover -s tests -p 'test_phase6_walkforward.py' -v
```

## 2. Prepare five independent fold data packages — no model training

```bash
python -m src.experiments.phase6.prepare_walkforward \
  --processed './reproduction/phase6/corrected_dataset_01/xauusd_5m_processed_corrected.parquet' \
  --source-manifest './reproduction/phase6/corrected_dataset_01/dataset_manifest.json' \
  --output './reproduction/phase6/walkforward_prepared_01'
```

The preparer verifies the corrected processed file's original Phase 6A SHA-256 before starting, preserves fold-specific timestamps and SHA-256 hashes, creates gap-aware sequences, label CSVs, training scalers, and proxy thresholds. Source and earlier experimental files are read-only. **Preparation can be resource intensive: five overlapping training histories are materialized.**

Inspect the source/checkpoint guardrails:

```bash
python - <<'PY'
import json
p='reproduction/phase6/walkforward_prepared_01/walkforward_design_manifest.json'
d=json.load(open(p))
for fold in d['folds']:
    print(fold['fold_id'],
          {s:(fold['parts'][s]['sequences'], fold['parts'][s]['proxy_prevalence'])
           for s in ['train','validation','test']})
PY
```

## 3. Pilot one fold with one fixed seed (GPU) — recommended

```bash
python -m src.experiments.phase6.run_walkforward \
  --prepared './reproduction/phase6/walkforward_prepared_01' \
  --folds 1 \
  --seeds 42 \
  --epochs 100 --patience 10 --batch-size 64 \
  --output './reproduction/phase6/walkforward_runs_01'
```

This trains **one fresh LSTM** and median baseline for fold 1 and records test metrics. No walk-forward claims from this single fold.

## 4. Complete all five folds with the same fixed seed

After the pilot succeeds, execute the same command with `--folds all --resume` and same output:

```bash
python -m src.experiments.phase6.run_walkforward \
  --prepared './reproduction/phase6/walkforward_prepared_01' \
  --folds all \
  --seeds 42 \
  --epochs 100 --patience 10 --batch-size 64 \
  --output './reproduction/phase6/walkforward_runs_01' \
  --resume
```

The script verifies completed seed weights, run manifest, and saved score shapes before skipping them, so if fold 1 completed it isn't retrained. If interruption occurs *during* a seed, that specific incomplete `run_seed_N` directory must be backed up/moved out of the output tree before restart; never delete or change a completed run. If WSL training is already active, do not run another copy concurrently.

**Optional, predeclared robustness extension:** To test all five seeds in all five folds, rerun the runner with `--seeds '42,123,456,789,2026' --folds all --resume` and same hyperparameters/output. Existing seed-42 checkpoints are verified and reused. This adds up to twenty independent trainings; the procedure is a robustness extension, not required just to run the initial five-fold analysis. Define this plan **before** treating the fold test results as a model selection signal.

## 5. Report results once requested folds are complete

```bash
python -m src.experiments.phase6.report_walkforward \
  --runs './reproduction/phase6/walkforward_runs_01' \
  --folds all \
  --output './reproduction/phase6/walkforward_report_01'
cat reproduction/phase6/walkforward_report_01/fold_metrics.csv
```

Reporting aggregates per fold first (averaging across seeds if >1), then shows the descriptive mean and sample SD of **fold-level** LSTM-minus-median deltas; it also counts folds in which LSTM is better. It does not misrepresent 25 seed/fold runs as 25 independent market samples.

## 6. What's deliberately NOT in this initial Phase 6F patch

* 7D/32D GMM fitting, VARIMA, ARIMA-GARCH, explicit trading recommendations, or deployment changes: these are separate objectives requiring a predeclared comparison protocol.
* No automatic Airflow orchestration yet; the CLI workflow and provenance should be validated first, then wrapped into an Airflow DAG as a later step.
* No pooled trade/event significance claims from overlapping 60-candle windows; use dependence-aware methods if required.
* No assertion of prospective live-trading validity from retrospective price-derived proxy labels.

## Test evidence

* Six Phase 6F guardrail unit tests passed locally.
* Synthetic-data preparation smoke test passed for all five folds, checking sequence/label shapes and alignment. The smoke test used pickle-backed DataFrames because the tool environment lacks a parquet engine; actual parquet execution is to be verified in the user's WSL2 environment.
* A stubbed-training synthetic integration test passed for median evaluation, fold reports, and fold-level aggregation. **No actual new TensorFlow training was executed in the authoring environment**; real GPU runs are completed on the user's system.
