# Historical Phase 6E 7D comparison — separate context (NOT pooled into Phase 6H)

**Source:** `phase6_results_review.zip` supplied earlier; files `phase6e_summary.json` and `per_seed_7d_comparison.csv`.

**Evaluation design:** one single historical split, 5 seeds, not the later 5 chronological Phase 6F/6G folds. Both use the `last_causal3` proxy criterion, but their sample partitions and experimental scope differ.

Test sequences: **21,749**; training: **101,620**; validation: **21,702**.

| Historical score variant | Balanced Accuracy | ROC-AUC | Average Precision |
|---|---:|---:|---:|
| Raw LSTM-MAE | 66.51% | 77.06% | 24.79% |
| Scalar GMM | 66.51% | 77.05% | 24.53% |
| 7D Gaussian | 64.71% | 74.60% | 22.77% |
| 7D GMM | 65.31% | 75.50% | 23.05% |

The historical single-split results do **not** establish a predictive advantage of the 7D GMM over raw MAE on those three metrics. These values should not be combined in the Phase 6H five-fold means or treated as additional independent folds.

Both GMM variants yield density-based scores, but such scores do not automatically confer calibrated anomaly probabilities or causal explanations.

This archived data is report-level supporting evidence only; Phase 6H full score audit checks the later **1D** five-fold score archives and does not replay this 7D single-split experiment.
