# Phase 6F — ARIMA–GARCH source-anchored walk-forward fitting

## Scope and provenance

This package adds a **new Phase 6F fitted experiment** using the historical implementation at:

`https://github.com/averageCoder-bit/DATASCI2-Thesis/blob/main/src/baseline/traditional/arima_garch.py`

Original Git blob SHA: `0d815f8386d165e859fce161cf71de038d68b6ad` (captured during this audit).

The source defines a train-return ARIMA mean model, train-residual GARCH conditional volatility, one-step-ahead residual updates using `.append(..., refit=False)`, and nonnegative per-candle `abs(residual) / sigma`. Original aggregation was the **maximum within each 60-candle contiguous sequence**. Historical model order: ARIMA(1,0,0) and GARCH(1,1), selected previously on a different training/validation split. This new runner does NOT change historical Exp04 results.

The runner fits **one independent econometric model per chronological Phase 6F fold** and writes validation/test score files compatible with `baseline_fairness.py` v1.2 external model interface. Thresholds and GARCH configurations are selected by **validation Balanced Accuracy**, with the smaller threshold winning exact ties. Test labels are never used to choose models or thresholds.

## Critical experimental modes

* `fixed`: ARIMA(1,0,0) + GARCH(1,1) (historical selected structure). **Smoke test / diagnostic only.** These parameters originated in an earlier experiment and the new fold evaluation is not an independently selected five-fold experiment. Use to confirm causal scoring, memory and alignment work; do not treat as the definitive model-selection result.
* `compact`: **four predeclared ARIMA orders** (`(0,0,0)`, `(1,0,0)`, `(0,0,1)`, `(1,0,1)`), ranked by **training BIC**, with training AIC tie-break. Then fit GARCH `(1,1)`, `(1,2)`, `(2,1)` on the training residuals; select the configuration/calibration cutoff on validation Balanced Accuracy. A **reduced-grid Phase 6F experiment**, not identical to the archived 108-order search. This is the practical default for an explicitly labelled, fully retrained five-fold comparison.
* `full`: all 108 historical ARIMA `(p,d,q)` candidates (p=0..5,d=0..2,q=0..5) ranked by training BIC, then all three GARCH configurations selected on validation Balanced Accuracy. **Warning:** very expensive with 58k–116k train sequences, and more candle rows. Run only after independently benchmarking the candidate-search cost.

The fitted runner requires `statsmodels`, `arch`, `numpy`, `pandas`, `scikit-learn`, `pyarrow` in the **same active WSL environment**. `pytest` is needed for tests.

```bash
python -m pip install statsmodels arch pyarrow
python -m pytest -q tests/test_phase6_arima_garch_bridge.py tests/test_phase6_arima_garch_fit.py
```

## Commands (from the datasci2-thesis repository root in WSL)

**1. Verify immutable source arrays, split hashes, labels and sequence endpoints (safe/no fitting):**

```bash
python phase6_arima_garch_fit.py --preflight --folds 1
```

**2. Fit/smoke ARIMA(1,0,0)-GARCH(1,1) on Fold 1 ONLY:**

```bash
python phase6_arima_garch_fit.py --run --search-mode fixed --folds 1 --out reproduction/phase6/arima_garch_fixed_smoke_01
```

**3. After reviewing the smoke outputs, run an independently selected COMPACT-grid Fold 1:**

```bash
python phase6_arima_garch_fit.py --run --search-mode compact --folds 1 --out reproduction/phase6/arima_garch_compact_fold1_01
```

**4. After verifying Fold 1, proceed with all five folds using a fresh output path:**

```bash
python phase6_arima_garch_fit.py --run --search-mode compact --folds 1 2 3 4 5 --out reproduction/phase6/arima_garch_compact_5folds_01
```

**5. Calibrate and evaluate using the existing Phase 6 fairness runner, NEW result path:**

```bash
python src/experiments/phase6/baseline_fairness.py --run --folds 1 --models arima_garch --external-scores-root reproduction/phase6/arima_garch_compact_fold1_01 --out reproduction/phase6/baseline_fairness_arima_garch_compact_smoke_01
```

For the five-fold outputs, replace `--folds 1` with `--folds 1 2 3 4 5` and `--external-scores-root` with `reproduction/phase6/arima_garch_compact_5folds_01`, and use a fresh `--out` directory.

## Output contract

The fitted runner produces:

```
reproduction/phase6/arima_garch_compact_fold1_01/
  fold_01/
    arima_garch_validation.csv    # end_timestamp,score
    arima_garch_test.csv          # end_timestamp,score
    arima_garch_provenance.json   # source SHA, orders, candidate metrics, input/output hashes, versions, fit time
```

Every output is checked against the exact Phase 6F prepared split, segment and **sequence endpoint**. The model-fitting code is traced to the inspected original GitHub implementation. Numerical fitted outputs, runtime and convergence are **not yet empirically validated on the user's 5-fold dataset**; local synthetic tests validate only guards, threshold selection and autoregressive GARCH causality rules.

## Important limitations and anti-leakage controls

* ARIMA coefficients and GARCH parameters are fitted on train only. ARIMA one-step prediction state advances using prior observed validation/test returns with `refit=False` (no parameter change). The GARCH conditional variance for each candle uses **earlier** residuals and variances, before consuming that candle's current residual.
* The ARIMA/GARCH state treats disjoint observed trading segments as sequential without explicit gap resets, consistent with the original implementation. The 60-candle anomaly-score aggregation **does not cross gaps**. Declare this state-continuity approximation and consider a sensitivity study if material.
* The original max-of-60 anomaly score is an **any-candle** statistic, whereas `last_causal3` labels the **final candle**. That mismatch may reduce apparent performance. Do not silently change scoring to last-candle; a separate, labelled sensitivity analysis can study it.
* A validation BA-selected GARCH configuration and threshold can overfit to proxy labels; the test set remains untouched until selection has been frozen.
* Data are historical 5-minute XAU/USD proxies, not externally annotated anomalies. No predictive trading or financial utility claim is warranted.
* Nonconvergence, missing dependencies, missing expected files, and pre-existing output paths fail closed. A failed multi-fold run leaves a **partial directory**; never use it as a final report or rerun over it. Start a new output directory after addressing the cause.
* GitHub `main` may change; the recorded Git blob SHA identifies the source inspected at preparation time.
