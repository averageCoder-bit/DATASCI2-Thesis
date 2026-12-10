# LGMMA-X

**LGMMA-X: A Comparative Evaluation of LSTM Autoencoder and Gaussian Mixture Model Scoring for Historical Five-Minute XAU/USD Anomaly Detection**

LGMMA-X is an undergraduate computer-science research project comparing LSTM-autoencoder reconstruction-error scoring, Gaussian-mixture density scoring, and conventional baselines on **historical five-minute XAU/USD candlestick data**. The primary experiment compares **LSTM-AE + one-dimensional GMM** scoring against raw LSTM-AE reconstruction MAE and five additional configurations. A **seven-dimensional (7D) feature-error GMM** is evaluated separately as an exploratory scoring ablation.

> **Research use only.** Models are evaluated against **price-derived statistical proxy labels**, not independently adjudicated market anomalies. Outputs do not constitute trading signals, investment recommendations, or evidence that an unusual market pattern has a particular economic cause.

## Experimental tracks

| Track                           | Scope                                                                                                                                                               | Interpretation                                                                           |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| **Revised Phase 6/7 (primary)** | Five expanding chronological folds; `last_causal3` labels; seven configurations; validation-calibrated thresholds; fold/seed aggregation and moving-block bootstrap | Authoritative results for the revised manuscript                                         |
| **Phase 8 (supplementary)**     | Expanded GMM component search, untrained-weight control, controlled synthetic interventions, sampled timestamp alignment checks, and limited computational timings  | Sensitivity and implementation evidence, not a replacement for the primary leaderboard   |
| **Exp04 (historical archive)**  | Original single-split, four-criterion retrospective `original_any60` reference, frozen-checkpoint replay, and exploratory ten-block comparisons                     | Preserve for traceability; **do not** combine its metrics with revised Phase 6/7 metrics |

## Revised Phase 6/7 experimental protocol

1. **Input and features.** Parse five-minute OHLC observations with the correct **headerless CSV** schema, validate timestamps, and segment discontinuities. Derive seven numerical inputs: log return, candle range percentage, body percentage, upper- and lower-wick percentages, 12-return rolling volatility, and 12-return rolling mean. Raw OHLC data support feature construction and retrospective labeling; the network receives engineered features.
2. **Chronological evaluation.** Create **five expanding train/validation/test folds**. Fit `RobustScaler` on the training partition of each fold only; apply that scaler unchanged to validation and test. Construct gap-aware, partition-safe **60-candle × 7-feature** windows.
3. **Proxy-label contract.** `last_causal3` labels each sequence from **its last candle only**, using training-derived extreme-return, range-expansion, or volatility-burst criteria. Earlier candles supply input context but cannot independently set the sequence label. These are internally defined price-based proxies, **not external ground truth**.
4. **Neural fits and scores.** Train the LSTM autoencoder with seeds **42, 123, 456, 789, and 2026** in each fold (**25 training runs**). Compare direct sequence-level reconstruction mean absolute error (MAE) with a separately training-fitted **1D GMM negative log-density** score on MAE. The primary implementation's GMM candidate range is documented as **K = 1–10**, selected by training-only BIC; verify against its frozen configuration before publishing a release tag. The documented AE uses 128 hidden units and a 32-dimensional latent representation, not a proven optimal architecture.
5. **Five comparison configurations.** Z-score, One-Class SVM, Isolation Forest, training-median reconstruction, and compact ARIMA–GARCH are assessed under aligned chronological folds and score/threshold rules. Thus, the primary leaderboard contains **seven configurations** (two AE scoring variants plus five comparisons).
6. **Thresholds and metrics.** Select each binary score cutoff on validation data by maximum **balanced accuracy (BA)**, freeze it, and evaluate on held-out test sequences without recalibration. Primary metrics are **test ROC-AUC and BA**; precision, recall, F1 and average precision (AP) are additional outcomes.
7. **Aggregation and uncertainty.** Aggregate five neural seeds within each fold and report the equal-weight mean across the five folds. The 25 runs are **not 25 independent financial periods**. Segment-aware paired moving-block bootstrap analysis uses **2,000 resamples** and nominal block lengths **30, 60 and 120**; intervals are conditional on fixed model scores and the observed historical periods.

## Primary seven-configuration results

Equal-fold mean performance for the revised held-out **`last_causal3`** task:

| Configuration                  |      ROC-AUC | Balanced accuracy |
| :----------------------------- | -----------: | ----------------: |
| **One-Class SVM**              | **85.0720%** |      **75.8461%** |
| Z-score                        |     85.0268% |          75.2621% |
| LSTM-AE (raw MAE)              |     83.5448% |          71.6763% |
| LSTM-AE + 1D GMM               |     83.3267% |          72.9157% |
| Isolation Forest               |     83.1468% |          71.3900% |
| Training-median reconstruction |     82.4788% |          70.7721% |
| ARIMA–GARCH                    |     73.8354% |          65.1084% |

**Interpretation.** One-Class SVM led the seven configurations on mean ROC-AUC and BA, while Z-score led macro-F1. The 1D GMM scored **0.2181 percentage points lower in ROC-AUC** and **1.2394 percentage points higher in BA** than raw reconstruction MAE; the BA difference was driven mainly by Fold 1. Revised test proxy-positive prevalence ranged from **3.91% to 14.92%** across folds. The GMM stage therefore did **not consistently improve discrimination**, and stronger proxy agreement by simpler baselines must not be confused with independently verified financial-event detection.

**Exploratory 7D GMM ablation.** ROC-AUC was **82.5022%** and BA was **72.9033%**. This alternative models seven feature-wise reconstruction errors with training-fitted scaling and mixture selection. It is **not included as an eighth configuration** on the prespecified primary leaderboard and did not improve either primary metric relative to the scalar 1D GMM. The follow-up was exploratory rather than confirmatory.

## Phase 8 supplementary analyses

Phase 8 examined additional assumptions and implementation behavior without replacing the Phase 6/7 primary results:

- **Expanded GMM BIC sensitivity:** a supplementary training-only component search over **K = 1–15** favored higher component counts in the examined fits. The primary held-out classification was **not rerun** using these newly selected counts.
- **Untrained-weight AE control:** compared trained reconstruction behavior with a control using untrained weights; this does not establish independently labeled anomaly detection.
- **Controlled synthetic interventions:** measured responsiveness to injected disturbances. Synthetic perturbations are not validated historical market events.
- **Timestamp-alignment audit:** compared selected records with a separately retrieved data source; sampled agreement does not verify the full history or establish an independent provider-wide replication.
- **Limited computational benchmark:** measured selected AE/GMM processing costs, **not a standardized training/inference ranking of all seven configurations**.

## Historical Exp04 — archived, not primary

The previous Exp04 pipeline used a **single chronological 70/15/15 partition** and a **four-criterion retrospective `original_any60` proxy**: a window could be positive when _any_ of its 60 candles triggered a criterion, including a flash-style reference with future-close information. The frozen inference replay reported approximately **96.59% precision, 87.02% F1, 83.24% BA, and 91.48% ROC-AUC** under that historical protocol. Historical ten-block paired statistics are exploratory rather than confirmatory.

Exp04's event prevalence, labeling rule, threshold provenance and evaluation design differ from revised Phase 6/7. **Do not compare their metrics as evidence of a controlled model improvement.** Replaying the preserved checkpoint does not independently reproduce original training or checkpoint selection. The original historical training/selection records remain incomplete.

## Repository layout

The local project retains original executable paths so that imports and verified scripts remain consistent:

```text
src/
  pipeline/                 OHLC ingestion and feature engineering
  modeling/                 LSTM architecture, preprocessing, scoring, evaluation
  baseline/                 statistical and machine-learning baselines
  experiments/phase6/       revised experimental implementations
  airflow/                  historical DAGs and orchestration
  notebooks/                earlier analysis notebooks
scripts/                    utilities and compatibility scripts, where present
tests/                      tests and small fixtures
notebooks/                  final review and diagram notebooks
docs/
  REPRODUCIBILITY.md
  experiments/phase6/       method and implementation notes
  experiments/phase7/       report and collector documentation
figures/                    figures where tracked locally
reproduction/               frozen run artifacts in the local workspace
```

Legacy scripts at the repository root may be retained intentionally for compatibility and artifact hashes. **A local folder's existence does not mean the corresponding files have been published to GitHub `main`.** The revision and artifacts must be checked against a matching commit before a release is announced.

## Run and verify locally

Clone and prepare a source-only environment (Windows PowerShell):

```powershell
git clone https://github.com/averageCoder-bit/DATASCI2-Thesis.git
cd DATASCI2-Thesis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For a **local checkout that also contains the matching frozen Phase 6I/6J artifacts**, from the project root in an already configured environment:

```bash
python -m pytest -q \
  tests/test_phase6j_vector_gmm.py \
  tests/test_final_baseline_report.py \
  tests/test_phase7_collect_evidence.py

python final_baseline_report.py --root . --preflight \
  --out reproduction/phase7/final_baseline_metrics_01

python phase7_collect_evidence.py --repo-root . --preflight
```

To write a **new** report folder without overwriting the canonical output, choose a fresh destination:

```bash
python final_baseline_report.py --root . \
  --out reproduction/phase7/final_baseline_metrics_new_01
```

The report-level inputs used by the documented local workflow are:

- `reproduction/phase6/phase6i_ba_threshold_f1_validation_01/`
- `reproduction/phase6/phase6j_7d_25runs_01/`

The corresponding report path is `reproduction/phase7/final_baseline_metrics_01/`. Consult [`docs/experiments/phase7/README_FINAL_BASELINE_REPORT.md`](docs/experiments/phase7/README_FINAL_BASELINE_REPORT.md) and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for artifact requirements and execution details. These commands **are not guaranteed to work from a source-only public clone**.

**Verification scope (local, December 9, 2026).** The documented release gate regenerated reports from frozen experimental records, matched six published outputs and their source hashes, confirmed 25 checkpoint files, passed 28 focused tests, and passed 211 evidence-collector preflight checks. That verification **did not** retrain the 25 networks or recompute every raw-sequence prediction. The collector checks apply to the evidence set configured at the time; completeness of a future external release must be assessed separately.

## Reproducibility and sharing limits

A source checkout alone is **not a full numerical reproduction bundle**. Dataset-derived arrays, checkpoints, scalers, selected GMMs, per-sequence score/label/timestamp records and manifests may be excluded from Git because of size, licensing or sharing restrictions. **Public availability of a complete artifact package has not been established.** A separately authorized release should include file hashes, a clear version identifier, data access terms and exact replay instructions, without mixing Exp04 and Phase 6/7 artifacts.

Important open limitations include overlapping price-derived input/proxy features; incomplete event-level and externally adjudicated anomaly evaluation; an unexecuted systematic LSTM architecture-sensitivity grid; incomplete historical Exp04 training and cutoff-selection provenance; limited cross-provider data validation; and the absence of an all-seven-model, common-workload efficiency benchmark. Conditional bootstrap intervals do not establish generalization to unseen markets or independent periods.

## Attribution

This is collaborative undergraduate thesis work. Credit the research team and the approved manuscript when reusing the implementation or reported findings. No production trading or financial decision-making suitability is asserted.
