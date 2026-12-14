# LGMMA-X — Final primary-metric baseline comparison

**Protocol:** `last_causal3`; five chronological expanding folds; BA-selected validation threshold for each model/run; unchanged threshold for held-out test.
**Primary test metrics:** ROC-AUC (continuous-score ranking) and Balanced Accuracy (binary classification at frozen cutoff).
**Aggregation:** average seeds within each fold first, then average the five fold means equally; do not pool folds or claim that 25 seeds are independent datasets.

## Seven-model comparison (primary metrics first)

| Model | Test ROC-AUC | Test BA | Test AP | Test F1 | Test Precision | Test Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One-Class SVM | 85.07% | 75.85% | 44.71% | 34.59% | 22.59% | 80.09% |
| Z-score | 85.03% | 75.26% | 40.64% | 35.16% | 23.40% | 78.05% |
| LSTM-AE (raw MAE) | 83.54% | 71.68% | 43.25% | 31.63% | 20.78% | 77.98% |
| LSTM-AE + 1D GMM | 83.33% | 72.92% | 43.24% | 32.38% | 21.26% | 76.19% |
| Isolation Forest | 83.15% | 71.39% | 42.14% | 31.23% | 20.54% | 74.78% |
| Training-median baseline | 82.48% | 70.77% | 41.54% | 30.90% | 20.19% | 76.77% |
| ARIMA–GARCH | 73.84% | 65.11% | 21.81% | 23.53% | 15.29% | 67.88% |

**Interpretation:** One-Class SVM leads both primary metrics; Z-score is close behind and leads F1. Higher primary metrics are not proof of independently verified market anomalies because the labels are price-derived proxies.

## Model-specific threshold selection versus metric reporting

- Fit each model on its chronological training partition only.
- Select its cutoff by maximum **validation BA** (the archived tie rule selects the smallest tied anomaly score).
- Freeze the cutoff before test. ROC-AUC is computed from **continuous test scores** and does not use that cutoff.
- F1, precision, recall and BA are evaluated with the frozen cutoff; AP is computed from continuous test scores.
- The script recomputes confusion-derived BA, F1, precision and recall from Phase 6I report counts and verifies reported ROC-AUC/AP values are in range; it does **not independently recompute ROC-AUC/AP from per-sequence scores**.

## Per-fold proxy-positive prevalence

Prevalence affects precision, F1 and average precision. Validation/test label counts are identical across the model configurations within each fold.

| Fold | Validation proxy-positive | Test proxy-positive |
| --- | ---: | ---: |
| fold_01 | 2.14% | 6.73% |
| fold_02 | 7.08% | 6.50% |
| fold_03 | 5.34% | 14.09% |
| fold_04 | 13.19% | 14.92% |
| fold_05 | 8.60% | 3.91% |

## Per-fold performance — the two primary metrics

### ROC-AUC

| Fold | Z-score | Training-median baseline | Isolation Forest | One-Class SVM | ARIMA–GARCH | LSTM-AE (raw MAE) | LSTM-AE + 1D GMM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fold_01 | 81.20% | 78.61% | 79.65% | 81.11% | 72.00% | 79.43% | 79.34% |
| fold_02 | 89.60% | 88.34% | 88.82% | 88.76% | 80.30% | 88.79% | 87.80% |
| fold_03 | 89.30% | 88.09% | 88.87% | 89.71% | 65.40% | 88.55% | 88.54% |
| fold_04 | 82.52% | 81.96% | 82.48% | 83.90% | 72.59% | 82.74% | 82.74% |
| fold_05 | 82.51% | 75.39% | 75.91% | 81.88% | 78.88% | 78.21% | 78.21% |

### Balanced Accuracy

| Fold | Z-score | Training-median baseline | Isolation Forest | One-Class SVM | ARIMA–GARCH | LSTM-AE (raw MAE) | LSTM-AE + 1D GMM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fold_01 | 71.45% | 63.26% | 68.37% | 71.62% | 61.23% | 62.99% | 69.14% |
| fold_02 | 81.89% | 78.82% | 79.76% | 82.11% | 70.82% | 79.69% | 79.65% |
| fold_03 | 77.15% | 72.62% | 72.16% | 78.24% | 60.51% | 73.71% | 73.80% |
| fold_04 | 75.50% | 74.03% | 74.07% | 75.30% | 63.84% | 74.62% | 74.62% |
| fold_05 | 70.32% | 65.13% | 62.59% | 71.96% | 69.14% | 67.38% | 67.38% |

## Density-scoring ablation — supplementary, not an eighth independent baseline

| Configuration | Test ROC-AUC | Test BA | Test AP | Test F1 |
| --- | ---: | ---: | ---: | ---: |
| LSTM-AE (raw MAE) | 83.54% | 71.68% | 43.25% | 31.63% |
| LSTM-AE + 1D GMM | 83.33% | 72.92% | 43.24% | 32.38% |
| LSTM-AE + 7D GMM | 82.50% | 72.90% | 41.52% | 32.47% |

**7D model-selection boundary:** K=10 selected in 23/25 runs. Report this as a limitation rather than optimizing K using test results.

**Interpretation:** 7D GMM did not improve ROC-AUC over 1D GMM on any of the five folds; mean BA was essentially tied. This was a follow-up exploratory ablation after inspecting the 1D test results, not a pristine new held-out model-selection exercise.

## 7D GMM: paired per-fold differences against 1D

| Fold | Δ ROC-AUC (percentage points) | Δ BA (percentage points) |
| --- | ---: | ---: |
| fold_01 | -1.03950 | -1.76694 |
| fold_02 | -0.12175 | 0.08142 |
| fold_03 | -0.76222 | 1.34241 |
| fold_04 | -1.44628 | -1.35639 |
| fold_05 | -0.75267 | 1.63761 |


## Limitations and manuscript use

- The labels are calculated from market features also used by the models (label circularity). The study compares agreement with proxy conditions rather than external market-event detection.
- Folds use overlapping historical sequences; neither windows nor seed repetitions are IID samples. No significance claims or naive standard errors are calculated.
- F1/AP are influenced by positive prevalence; report each fold’s positive rate alongside the main results.
- Avoid replacing original experimental records. The original Exp04 is historical and not directly numerically comparable to `last_causal3` walk-forward experiments.
- Model choice and title are research decisions; this report ranks existing frozen configurations only. Do not retrospectively assert that choosing 1D GMM based on test results was an independently held-out validation decision.

## Source SHA-256 fingerprints

- `reproduction/phase6/phase6i_ba_threshold_f1_validation_01/fold_mean_validation_and_test_metrics.csv`: `b31c724e1d639a7018b20c2256e9dddb563e8982ed6a393712a1b661120bbd2d`
- `reproduction/phase6/phase6i_ba_threshold_f1_validation_01/per_run_validation_and_test_metrics.csv`: `091527c6c4ccbfad6500e20c2969f971232f232d2f5cc0e31b49bd64aa5c367e`
- `reproduction/phase6/phase6i_ba_threshold_f1_validation_01/phase6i_summary.json`: `ca6fd2d38fceba6393a9a95cfa67704721cbb545e0bba5838eefa33fffa16f1f`
- `reproduction/phase6/phase6i_ba_threshold_f1_validation_01/seven_model_validation_F1_comparison.csv`: `270f1741d3f7db9e09fa68d16d8ac8448c376756258f6c6516e26127f39432f8`
- `reproduction/phase6/phase6j_7d_25runs_01/fold_mean_metrics.csv`: `95edbbd4a86f3736790f5e55b0bca18cd109b524c80a54f177922de8c55b11a1`
- `reproduction/phase6/phase6j_7d_25runs_01/phase6j_summary.json`: `3120a5650e279003254a2140cfc267f859f961c9fc5decfe550ed4635d1807c6`
