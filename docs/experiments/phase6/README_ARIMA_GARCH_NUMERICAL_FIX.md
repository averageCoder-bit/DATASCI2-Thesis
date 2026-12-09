# Phase 6F ARIMA–GARCH v1.1 numerical convergence patch

**Scope:** Replace `phase6_arima_garch_fit.py` and `tests/test_phase6_arima_garch_fit.py` with these two files. `phase6_arima_garch_bridge.py` is unchanged and included only to support standalone test execution. The previous `--out reproduction/phase6/arima_garch_fixed_smoke_01` attempt is incomplete; do not overwrite it.

## Why it failed

Statsmodels ARIMA on unscaled intraday log returns can report `mle_retvals['converged'] == False` due to small variance and optimizer conditioning. v1.0 correctly rejected the failed fit. A skipped test before installing the `arch` library was also resolved in the user's environment.

## Patch method

- Determine numeric scaling factor **only from training returns**: `factor = 1 / std(train_log_returns)`.
- Fit/select ARIMA on scaled training returns; give L-BFGS optimizer up to 500 iterations.
- Feed scaled validation/test observations into the **fixed-parameter sequential ARIMA filter**; convert all ARIMA innovations back to original log-return units by dividing by the training-derived factor.
- Fit/forecast GARCH on the restored residuals in the original percentage-rescaling space; original standardized residual scores and max-of-60 sequence scoring remain unchanged.
- Reject a nonconverged/nonfinite fit; do not suppress the convergence guard.
- Record the scale, source, and fits in provenance.

## Steps

In activated WSL venv, from the thesis repo root:

```bash
python -m pytest -q tests/test_phase6_arima_garch_bridge.py tests/test_phase6_arima_garch_fit.py
python phase6_arima_garch_fit.py --preflight --folds 1
python phase6_arima_garch_fit.py --run --search-mode fixed --folds 1 --out reproduction/phase6/arima_garch_fixed_smoke_02
```

`_02` is a new output directory, avoiding the incomplete `_01`. Do **not** run this new fixed-mode result as the final cross-fold comparison without independent train-only ARIMA selection. Once it works, test `--search-mode compact` with a fresh output directory and inspect the model-selection and GARCH audit.

If the scaled ARIMA still fails, share the updated traceback and the printed scale. Diagnose optimization and data distribution rather than treating nonconvergence as a pass.
