> **Update:** This original bridge-only README is retained for provenance. A separate, source-anchored fitted runner is now included as `phase6_arima_garch_fit.py`. See `README_ARIMA_GARCH_FITTING_PHASE6.md` for runnable steps.

# LGMMA-X Phase 6F — ARIMA–GARCH source-audited fitting and score export

## Provenance and limits

The original GitHub source was inspected directly at:

`https://github.com/averageCoder-bit/DATASCI2-Thesis/blob/main/src/baseline/traditional/arima_garch.py`

Git blob SHA: `0d815f8386d165e859fce161cf71de038d68b6ad`

Original approach: BIC-selected ARIMA from `(p=0..5,d=0..2,q=0..5)` (108 candidates), GARCH candidates `(1,1),(1,2),(2,1)` selected by validation Balanced Accuracy; ARIMA residuals filtered through validation before test, fixed model parameters; GARCH trained on 100-scaled training residuals, forward one-step conditional variance, `|epsilon|/sigma` per candle, **maximum score within each valid 60-candle window**. The historical threshold candidates were `{2,2.5,3,3.5,4}`.

Phase 6F changes: new 5 chronological folds and `last_causal3` labels, exact **maximum validation Balanced Accuracy over all observed score cutoffs**, with tie going to the smallest cutoff, to match the other Phase 6F baselines. Full mode checks ARIMA optimizer convergence (original code used an overly permissive True flag). Full mode fits differentiated ARIMA using trend='n' when d>0 (original `fit_selected_arima` unconditionally used trend='c'). This is a **new Phase 6F evaluation**, not a byte-for-byte rerun of the old experiment.

The experimental source data (large parquet files) is **not provided with this ZIP**. The script works on the user's existing prepared Phase 6F directory and never overwrites Exp04. **Only 12 unit tests against synthetic inputs have been run here; a real data fit has not been run or verified.**

## Files

- `phase6_arima_garch_fit.py`: actual full/fixed ARIMA–GARCH fitting and causal score export.
- `phase6_arima_garch_bridge.py`: strict per-candle score to sequence aggregation, SHA/timestamp/segment checks, and optional source inventory.
- `tests/`: synthetic regression and alignment tests.

## Setup in WSL

Unzip all files **into the repository root** (e.g. `~/.../datasci2-thesis`) so that the scripts are next to the `src/` folder.

```bash
python -m pip install statsmodels arch pyarrow
python -m pytest -q tests/test_phase6_arima_garch_bridge.py tests/test_phase6_arima_garch_fit.py
python phase6_arima_garch_fit.py --preflight --folds 1
```

If the preflight finds any hash, boundary, or prepared tensor mismatch, **do not fit**. Diagnose first.

## Quick one-fold smoke test (fixed historical order)

```bash
python phase6_arima_garch_fit.py --run \
  --folds 1 --search-mode fixed \
  --out reproduction/phase6/arima_garch_scores_smoke_01
```

In `fixed` mode, use ARIMA(1,0,0)/GARCH(1,1) fitted on **fold-local training returns** and generate strictly forward-filtered validation/test scores. No 108-candidate search is performed. This deliberately checks the pipeline faster. **It is exploratory, not the final full-search model selection protocol**. Those model orders were selected in a historical dataset and may not be independent of the new fold test periods; don't treat this as independent Phase 6F model selection.

Successful exports:

```
reproduction/phase6/arima_garch_scores_smoke_01/fold_01/arima_garch_validation.csv
reproduction/phase6/arima_garch_scores_smoke_01/fold_01/arima_garch_test.csv
reproduction/phase6/arima_garch_scores_smoke_01/fold_01/arima_garch_provenance.json
```

Then use the **existing Phase 6F fairness runner** to calibrate and evaluate the exported scores exactly as with other baselines:

```bash
python src/experiments/phase6/baseline_fairness.py --run \
  --folds 1 --models arima_garch \
  --external-scores-root reproduction/phase6/arima_garch_scores_smoke_01 \
  --out reproduction/phase6/baseline_fairness_arima_garch_smoke_01
```

The main fairness runner independently checks saved Phase 6F arrays, endpoint alignment, and exact BA threshold selection. The local fitting script **does not itself write baseline classification metrics** and does not use test labels during selection.

## The full research run (once smoke is audited)

```bash
python phase6_arima_garch_fit.py --preflight --folds 1 2 3 4 5
python phase6_arima_garch_fit.py --run \
  --folds 1 2 3 4 5 --search-mode full \
  --out reproduction/phase6/arima_garch_scores_full_01
```

**CAUTION:** Full mode fits up to **108 ARIMA candidates per fold × five folds** plus GARCH fits. Statsmodels maximum-likelihood ARIMA on >75k observations can be very slow and memory-intensive. Monitor system resources and do not run the full grid until the Fold 1 smoke has passed. For a safer first selection experiment, run `--folds 1 --search-mode full` with a different fresh `--out` directory; then decide whether to run the remainder. This script intentionally refuses to overwrite or reuse output directories. Failed runs may leave partial directories; do not report those as final.

When full five-fold scores exist:

```bash
python src/experiments/phase6/baseline_fairness.py --run \
  --folds 1 2 3 4 5 --models arima_garch \
  --external-scores-root reproduction/phase6/arima_garch_scores_full_01 \
  --out reproduction/phase6/baseline_fairness_arima_garch_5folds_01
```

## Methodological safeguards and caveats

1. ARIMA is trained only on fold training `log_return`; selecting ARIMA orders from train BIC (`full` mode) and GARCH configurations from validation BA follows the historical search design. Test labels are never used to select models or cutoffs.
2. `append(..., refit=False)` uses already observed prices to advance state **without changing coefficients**. GARCH variance for each held-out observation is calculated from earlier residuals and volatilities only.
3. Train/validation/test split file hashes are checked against each frozen fold. Validation/test metadata, sequence tensor, and label hashes are verified; each score is matched by candle timestamp and `segment_id` before rolling max aggregation.
4. The ARIMA/GARCH model still regards the observed return sequence as one time series **across calendar/market gaps**, as the historical implementation did. Sequence aggregation never crosses a gap. Explicit market-gap state-reset sensitivity would be a separate experiment.
5. The historical **maximum-of-60-candles** score may be misaligned with new **last-candle** `last_causal3` proxy labels. Preserve historical score definition in the main comparison but disclose this mismatch; endpoint-only sensitivity can be conducted separately if predeclared.
6. Full 108 ARIMA search over high-frequency data is computationally costly; model-order search selection and training-resource budgets differ from simpler baselines. Avoid assuming results are statistically significant across only five dependent market regimes.
7. Original historical threshold selection used a coarse numeric grid and BA/F1 tie-breaks; Phase 6F uses the *same exact BA calibration* as every other baseline and must NOT reuse the old threshold.
8. No code is pushed to GitHub by these tools. All newly created files are local/downloadable.
