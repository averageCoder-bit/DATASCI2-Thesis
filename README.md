# LGMMA-X

**Anomaly Detection and Probabilistic Interpretation of High-Frequency XAU/USD Using an LSTM Autoencoder and Gaussian Mixture Model**

LGMMA-X is an undergraduate computer-science research project evaluating whether LSTM-autoencoder reconstruction errors and Gaussian-mixture density scoring identify unusual patterns in **historical, five-minute XAU/USD candlestick data**. The study compares a **1D LSTM-AE + GMM** against a raw-reconstruction-error LSTM-AE and five conventional baseline configurations. A **7D feature-error GMM** is assessed separately as an exploratory ablation.

> **Research use only.** Scores are evaluated against **feature-derived proxy labels**, not independently adjudicated market anomalies. These results are not trading signals, trading recommendations, or evidence that an anomalous pattern has a particular economic cause.

## Final experimental protocol (revised Phase 6/7)

1. **Input and feature construction:** Validate chronological five-minute OHLC data, identify gaps and prevent sequences from crossing gaps. Derive seven inputs: log return, candle range percentage, body percentage, upper-wick percentage, lower-wick percentage, 12-return rolling volatility, and 12-return rolling mean return. Raw prices are retained for engineering and proxy labeling; the model uses the seven engineered features.
2. **Walk-forward evaluation:** Use **five expanding chronological folds** with disjoint train/validation/test portions within each fold. Fit the `RobustScaler` using training data **only**, separately for each fold. Each sequence contains **60 candles × 7 features**.
3. **Proxy-label contract:** `last_causal3` labels a 60-candle sequence using **only its final candle**, based on extreme return, range expansion, or volatility burst criteria. The other 59 candles supply model context but do not independently turn the sequence label positive. This is a feature-derived proxy, not external ground truth.
4. **Neural experiments:** Train the LSTM autoencoder independently with seeds **42, 123, 456, 789, 2026** for each fold (**25 checkpoints**). Compare (a) raw sequence-level mean absolute reconstruction error (MAE) and (b) a training-fitted **1D GMM** on that MAE, with the component count selected by training-data BIC over **K = 1–10**.
5. **Baselines:** Compare Z-score, One-Class SVM, Isolation Forest, a training-median reconstruction baseline, and ARIMA–GARCH under the common fold and validation protocol.
6. **Threshold and metrics:** Select the classification threshold **from validation data only** by maximum balanced accuracy (BA), freeze it, then evaluate on test data. Primary endpoints are **test ROC-AUC** (continuous-score ranking) and **test BA** (frozen-threshold classification). Precision, recall, F1, and average precision are secondary.
7. **Aggregation:** Average the five neural seeds within each fold, then report the **equal-weight mean across five folds**. The 25 neural runs do not represent 25 independent financial periods. Conventional baselines are evaluated per fold.

The original single-split Exp04 evaluation used a materially different `original_any60` proxy and is retained **only as historical evidence**. Its F1 and precision values are **not** final revised results and are not directly comparable to the figures below.

## Final seven-configuration comparison

Five-fold macro-average held-out results, reconstructed from the frozen Phase 6I/Phase 6J reporting records:

| Model configuration | ROC-AUC | Balanced accuracy |
|:--|--:|--:|
| One-Class SVM | **85.0720%** | **75.8461%** |
| Z-score | 85.0268% | 75.2621% |
| LSTM-AE (raw MAE) | 83.5448% | 71.6763% |
| LSTM-AE + 1D GMM | 83.3267% | 72.9157% |
| Isolation Forest | 83.1468% | 71.3900% |
| Training-median baseline | 82.4788% | 70.7721% |
| ARIMA–GARCH | 73.8354% | 65.1084% |

**Exploratory 7D GMM ablation:** ROC-AUC **82.5022%**, BA **72.9033%**. This uses the seven per-feature reconstruction errors, with training-fitted scaling and GMM selection; it is **not an eighth independent model family** on the main leaderboard. The scalar 1D GMM achieves slightly higher aggregate BA than raw MAE but slightly lower ROC-AUC. The 7D alternative does not improve either primary metric relative to the scalar GMM. The 7D experiment was conducted after inspecting the 1D results and is reported as exploratory, not confirmatory.

**Interpretive limits:** Baselines such as One-Class SVM and Z-score outperformed the hybrid on both primary mean metrics. Since the proxy criteria are constructed from engineered price features, the measured ranking is agreement with an internally defined proxy rather than independent market-event detection. Chronological folds, overlapping windows, and multiple neural seeds do not establish IID samples; no general statistical-superiority claim is warranted from these summary numbers alone.

## Repository layout

```text
src/
  pipeline/                    historical ingestion, feature engineering
  modeling/                    LSTM architecture, scaling, sequence and scoring code
  baseline/                    classical and statistical baselines
  experiments/phase6/          revised experiment implementations
  airflow/                     historical orchestration and DAGs
  notebooks/                   earlier analysis notebooks
scripts/                       compatibility and verification utilities
tests/                         model, experiment and reporting tests
notebooks/
  LGMMA_X_Phase7_Final_Review.ipynb
docs/
  REPRODUCIBILITY.md
  experiments/phase6/          method-specific source notes
  experiments/phase7/          evidence-collector and reporter documentation
figures/ or phase7_figures/     locally generated figures (where available)
reproduction/                  local frozen experimental artifacts (Git-ignored)
```

Some legacy root-level experiment runners remain at their **original paths** to preserve compatibility with imports, tested invocations, and archived source hashes. Their locations are intentional, not an indication that the revised work is unfinished.

## Reproduce the frozen report-level comparison

For a **local copy that already contains matching Phase 6I and Phase 6J artifacts**, run from the repository root in a prepared Python environment:

```bash
python -m pytest -q \
  tests/test_phase6j_vector_gmm.py \
  tests/test_final_baseline_report.py \
  tests/test_phase7_collect_evidence.py

python final_baseline_report.py --root . --preflight \
  --out reproduction/phase7/final_baseline_metrics_01

python phase7_collect_evidence.py --repo-root . --preflight
```

To generate a **new, non-overwriting** report folder, choose a destination that does not already exist:

```bash
python final_baseline_report.py --root . \
  --out reproduction/phase7/final_baseline_metrics_new_01
```

The reporting inputs are:

- `reproduction/phase6/phase6i_ba_threshold_f1_validation_01/`
- `reproduction/phase6/phase6j_7d_25runs_01/`

The canonical generated report is under `reproduction/phase7/final_baseline_metrics_01/` and contains seven-model summaries, 35 fold-level records, fold prevalence, the five-fold 1D-vs-7D ablation, figures, and source hashes. Detailed reporter instructions are in [`docs/experiments/phase7/README_FINAL_BASELINE_REPORT.md`](docs/experiments/phase7/README_FINAL_BASELINE_REPORT.md). Phase-specific methods are documented under [`docs/experiments/phase6/`](docs/experiments/phase6/).

**Verification scope:** The December 9, 2026 local release gate regenerated reports from **frozen experiment records**, matched six published outputs and source hashes, verified presence of 25 checkpoint files, passed 28 focused tests, and passed 211 evidence-collector preflight checks. It did **not** independently retrain the 25 networks or recompute every raw sequence prediction. The 211 checks validate the collector's **currently configured** evidence set; the final public artifact package must additionally include Phase 6J and the final Phase 7 outputs.

## Reproducibility artifacts and availability

A source-only clone is **insufficient** for full numerical reproduction. The frozen dataset-derived arrays, trained fold/seed checkpoints, scalers, fitted scorers, per-sequence scores, proxy labels/timestamps, and hash manifests are not included in ordinary Git history. Their public release/alternative access method **has not yet been established**; do not interpret the availability of this repository as proof that all experimental artifacts are downloadable.

Before announcing an externally reproducible release, publish a versioned, access-controlled-as-needed artifact bundle (subject to source-data licensing and privacy requirements) with a manifest and clear replay procedure. The README and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) should then link to its exact release identifier. Do not mix Exp04 data and revised walk-forward artifacts.

## Historical versus revised results

The original Exp04 inference replay produced approximately **96.59% precision**, **87.02% F1**, **83.24% BA**, and **91.48% ROC-AUC** against an `original_any60` proxy in a single split. This is retained for historical audit only. The revised five-fold `last_causal3` results above are the current study findings; changes in labeling, prevalence, sampling, and evaluation protocol prohibit a simple like-for-like performance comparison.

## Attribution

Undergraduate collaborative research project. Refer to the accompanying thesis and source documentation for research credits and method details. No investment, trading, or production anomaly-detection suitability is established by this evaluation.
