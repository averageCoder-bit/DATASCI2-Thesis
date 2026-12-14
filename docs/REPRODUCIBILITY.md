# Reproducibility and provenance

> **Historical release status (2026-12-10):** The revised Phase 6/7 source, report tooling, bootstrap v1.2 source, and selected summary reports are available or being staged. An independently tested, complete public artifact bundle has **not** been established. A fresh source-only clone cannot reproduce all published numerical results. Distinguish executed local checks from independent reruns.

## Published five-fold summary evidence

The [README report-level reproduction workflow](../README.md#regenerate-the-final-report-from-a-source-checkout) uses the six original Phase 6I/6J report inputs now provided under `results/phase6/phase6i/` and `results/phase6/phase6j/`. The [final report](../results/phase7/final_baseline_metrics_01/FINAL_BASELINE_EVALUATION.md) and its CSV outputs are available under `results/phase7/final_baseline_metrics_01/`. The original source hashes refer to the prior local `reproduction/phase6/` paths; the published inputs preserve the original bytes. This is report regeneration, not independent re-inference, bootstrap regeneration, or retraining. The broader local workflows below still require the matching authorized artifacts.

## Reproduction levels and experimental tracks

| Track | Source and purpose | Verified capability | What remains unverified |
| --- | --- | --- | --- |
| **Revised Phase 6/7 (primary)** | Five expanding chronological folds, 60 × 7 windows, final-candle `last_causal3` proxy, 25 LSTM-AE fits, seven configurations | Local frozen-report preflight and selected report checks; archived seven-configuration summary | Fresh-clone score replay or fresh training from authorized artifacts |
| **Phase 7 bootstrap v1.2** | Paired, segment-aware moving-block bootstrap of raw MAE, 1D GMM and exploratory 7D GMM | 12 tests passed; all five folds passed score/threshold/metric and geometry preflight; archived final result manifest inspected | Independently regenerated final 2,000-replicate arrays have not been compared byte-for-byte |
| **Phase 8 (supplementary)** | GMM K sensitivity, untrained-weight control, synthetic interventions, timestamp alignment, selected efficiency benchmarks | Full output directories preserved and copied without file differences | Original execution scripts not yet located or independently rerun; some checks are sampled |
| **Exp04 (historical)** | Original single-split `original_any60` four-criterion retrospective protocol and Airflow Phase 5F.2 | Historical frozen checkpoint inference and source parity as described below | Original training provenance; not comparable with revised Phase 6/7 results |

The seven-model Phase 6/7 comparison is **descriptive**; the bootstrap covers only three neural scoring variants, not the full seven-model leaderboard. Do not present archived Exp04's much higher proxy precision or F1 as a current result. Both label protocols use price-derived proxies, not independently adjudicated market events.

## Source-only setup (does not reproduce the numeric experiment by itself)

From the repository root, after installing an environment compatible with `requirements.txt` and the project-specific dependencies:

```bash
python -m pytest -q tests/test_phase6j_vector_gmm.py tests/test_final_baseline_report.py tests/test_phase7_collect_evidence.py
python -m pytest -q scripts/phase7_bootstrap/test_phase7_moving_block_bootstrap.py
```

The bootstrap test suite reported **12 passed** on 2026-12-10 in the researcher's `lgmma-phase6-gpu` Python venv. This is an existing local result, **not a claimed fresh-clone verification**. Verify dependency versions on the target machine; the historical Airflow environment versions below do not necessarily describe the revised pipeline environment.

## Revised Phase 6/7 frozen report and bootstrap reproduction

To replay these analyses, restore the matching, authorized `reproduction/phase6/` artifact tree **at the exact repository-relative paths recorded by the frozen reports and SHA-256 manifest**. Required materials include walk-forward fold metadata and final-candle labels, 25 fold/seed training records and appropriate checkpoints/preprocessing objects as needed for the requested replay, Phase 6G scalar-GMM reports and score archives, Phase 6J 7D reports and score archives, and Phase 6I validation cutoffs and final seven-model summaries. Different reproduction levels need different input subsets; report replay from frozen scores is **not** retraining or independent re-inference.

Read-only report checks (matching artifacts required):

```bash
python final_baseline_report.py --root . --preflight --out reproduction/phase7/final_baseline_metrics_01
python phase7_collect_evidence.py --repo-root . --preflight
```

The stored bootstrap's validated preflight, **run without writing outputs**:

```bash
python scripts/phase7_bootstrap/phase7_moving_block_bootstrap.py \
  --root . --blocks 30 60 120 --replicates 2000 \
  --random-seed 20261209 --preflight
```

On 2026-12-10, the local preflight printed `ARCHIVED SCORE/THRESHOLD/METRIC PREFLIGHT PASS`, with all five folds verified. It reconciled these equal-fold values (ROC-AUC / BA): raw MAE **83.544817% / 71.676300%**; 1D GMM **83.326688% / 72.915696%**; exploratory 7D GMM **82.502205% / 72.903318%**.

To independently generate bootstrap replicates **only when the frozen inputs are available**, use a *new*, nonexisting output directory:

```bash
python scripts/phase7_bootstrap/phase7_moving_block_bootstrap.py \
  --root . --blocks 30 60 120 --replicates 2000 \
  --random-seed 20261209 --run \
  --out reproduction/phase7/bootstrap_independent_replay_01
```

The archived result is stored as `results/phase7/bootstrap_final_v1_2/` (summary CSVs and manifest) with the corresponding `bootstrap_replicates.npz` held separately if excluded by `.gitignore`. The manifest reports 2,000 replicates, blocks 30/60/120, seed 20261209, five folds, 95% percentile intervals, frozen validation-BA thresholds, and zero redraws. Hash-check the authorized raw-score and label sources before interpreting replay parity.

For 1D GMM minus raw MAE, the archived point differences are **−0.2181 percentage points ROC-AUC** and **+1.2394 percentage points BA**. The three block-length intervals are descriptive, conditional on the fixed trained models and observed historical periods; overlapping windows, one historical series, reuse of training periods, and proxy/feature overlap constrain external interpretation. No confirmatory p-value or model-superiority declaration is supported.

## Phase 8 archived supplementary evidence

The copied evidence folder `LGMMA-X_Phase8_Handover_Evidence/` contains archived result directories: `phase8_bic_K1_to_15`, `phase8_untrained_full`, `phase8_injection_full`, `phase8_timezone_check_v3`, and `phase8_efficiency_three_folds`. The local copy was checked with `diff -qr` and measured approximately 7.9 MB. The execution sources have **not** been recovered, so these reports are archived evidence, **not a promised runnable Phase 8 reproduction**.

- The expanded training-only GMM BIC comparison examined **K=1..15**, adding K=11..15 to a prior K=1..10 exploration, without refitting the primary held-out classifier using newly selected counts.
- The untrained-weight control examined five folds and five seeds, with trained-model MAE as reference.
- Controlled OHLC endpoint interventions used four specified jump/wick scenarios, 64 locations per fold, and a fixed random seed; these are synthetic interventions, not verified market anomalies.
- The timing experiment covered folds 1, 3 and 5, seed 42, and selected batch sizes, not all seven model configurations.
- Timestamp checks sampled another data source and are not full history validation.

**Do not conflate GMM recipes:** the Phase 8 efficiency context specifies K=2..5 for its benchmark, whereas a separate BIC sensitivity context explores K=1..15. The primary Phase 6/7 mixture search must be verified directly against frozen run configurations before assigning a single definitive K range to the published model evaluation. Some older notebook descriptions refer to K=2..5.

## Airflow and release hygiene

Airflow DAGs and Compose configuration are retained under `src/airflow/` for the original historical pipelines and Phase 5F.2 frozen inference. **Airflow is not a documented requirement for revised Phase 6/7 execution**; do not claim that the revised workflow is fully Airflow-orchestrated unless a tested DAG exists.

Exclude `src/airflow/.env`, generated `src/airflow/config/airflow.cfg`, `src/airflow/phase5f2/state/`, runtime logs, keys, local machine paths and protected datasets from public release. Review Compose environment variables and mounted paths before distribution. The 2026-12-09 local artifact inventory includes private filesystem paths and is not publication-ready without sanitization. Confirm third-party dataset license before distributing raw or processed market data.

## Historical Exp04 provenance (preserved verbatim from prior guide)

## What has been verified

- **2026-11-23 Airflow Phase 5F.2:** `PASS_INFERENCE_ONLY` using preserved Exp04 weights, a hash-verified scaler and input arrays, independently computed reconstruction errors, GMM selection, validation calibration, and held-out testing.
- **2026-11-23 consolidated-source parity:** `PASS_FULL_SOURCE_PARITY` printed by `scripts/check_source_parity.py`, with all **145,071 MAEs exact**, K=5, validation threshold approximately `-0.272927805749313`, and the same test metrics. Its JSON output path was read-only; a local transcription was saved from terminal output. Retain the original Airflow reports and output capture as separate supporting evidence.
- **Phase 5G notebooks:** both canonical comparative and statistical notebooks executed and produced outputs; Notebook 02 reports exploratory chronological-block comparisons, not independent validation.

## Required frozen inputs (not included in the public source repository)

A reproducible frozen run needs an internally consistent snapshot of:

1. Historical XAU/USD M5 source/export, gap segmentation, processed features and chronological split metadata.
2. Frozen training-fitted RobustScaler and seven-feature ordering.
3. `X_train.npy`, `X_validation.npy`, and `X_test.npy` (60 × 7 windows), with corresponding sequence metadata.
4. Preserved Exp04 LSTM autoencoder checkpoint and its expected architecture SHA-256.
5. Frozen reconstruction-error arrays and their hashes (or a verified method to regenerate them).
6. GMM fitting configuration, validation proxy labels, training-derived proxy cutoffs, threshold, and held-out test proxy labels.
7. Verified runner manifests and reference reports.

The source-only repository is **not a self-contained dataset/model release**. Refer to the experiment manifests and any separately authorized data/model distribution before running the reference replay. Never download arbitrary model weights based only on matching filenames.

## Results must remain tied to one experiment track

| Track | GMM threshold | F1 | Balanced accuracy |
| --- | ---: | ---: | ---: |
| November 23 preserved-checkpoint replay | −0.272927805749313 | 87.02% | 83.24% |
| Archived manuscript result (unreconciled) | 0.7242016196 | 88.22% | 85.58% |

Do not mix the metrics, hashes, thresholds, or models from these tracks. Resolving the discrepancy requires source-level and artifact provenance, **not** simply changing the threshold in a README or notebook.

## Controls

- Train-only transformations and proxy cutoffs must not use validation or test observations.
- The validation threshold must be selected before held-out evaluation.
- Proxy-label criteria are retrospective *operational definitions*, not independent event labels.
- With stride-1 overlapping windows and 60-candle sequence labels, sample independence is not established.
- The flash-style shock/reversal proxy uses later closes and cannot be described as a real-time event alert.
- Pinned Phase 5F.2 environment (observed): TensorFlow `2.20.0`, Keras `3.11.3`, scikit-learn `1.8.0`, NumPy `2.3.2`. GMM inputs must be converted to float64 for fit and scoring parity.
- Locally generated Airflow `state/` (DB, logs, passwords) must not be committed or shared.
- The original training procedure has **not** been independently reproduced from scratch, and the baseline statistical analysis is exploratory.

## Reproduction code entrypoints

- `lgmma_verified_runner.py` — frozen-input preflight, replay, verification gate.
- `audit_lgmma_phase5d.py` — underlying audited Phase 5D replay, called from the runner.
- `src/airflow/phase5f2/verified_dags/lgmma_x_verified_reproduction.py` — verified Airflow DAG.
- `src/modeling/verified/` — import-safe reusable functions.
- `scripts/check_source_parity.py` — checks consolidated source against frozen arrays and model.
- `tests/test_proxy_contracts.py` and `tests/test_verified_source.py` — fast functional tests.

The repository owner should verify the complete import chain and sanitize source/configuration files before staging. Root-level historical audit scripts and legacy DAGs may have hardcoded paths and are not automatically release-grade.
