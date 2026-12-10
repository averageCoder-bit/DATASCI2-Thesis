# Phase 6 code audit (based on `phase6_source_audit.zip`)

- ZIP inventory: 59 archive entries including source, directory entries and tests. No raw market data, checkpoints, `src/pipeline` preprocessing, Docker configurations or original manuscript artifacts.
- `src/modeling/evaluation/proxy_labels.py` lines 279–348: 60-step any-positive aggregation; four price-derived rule flags.
- `src/modeling/evaluation/proxy_labels.py` lines 114–186: flash-movement rule depends on six future 5-minute candles (2 initial shock + 4 for retracement). Not real-time-causal.
- `src/modeling/evaluation/proxy_labels.py` lines 190–276: training-derived fixed 3-sigma / 99th-percentile cutoffs; carefully retain split boundaries.
- `src/modeling/evaluation/proxy_labels.py` lines 299–348 and 407–445: repeated full-frame mask for every sequence; a likely performance bottleneck for 100k+ sequences.
- `src/modeling/train.py`: seed 42; hidden_units 128, latent_dim 32, dropout 0.10; early stopping on validation MAE but no persisted epoch history or per-seed checkpoint manifest.
- `src/modeling/sequence.py`: 60 x 7 windows constructed per `segment_id`; no cross-segment windows.
- `src/modeling/scaling.py`: RobustScaler fitted on training split only, as required.
- `src/modeling/scoring/gmm.py`: GMM K=2..5; fixed random_state 42, n_init=10, select minimum training BIC.
- `src/modeling/verified/calibration.py`: efficient O(n log n) validation-balanced-accuracy threshold selection and fixed `>=` prediction rule. Suitable for Phase 6 after score-orientation checks.
- `src/baseline/statistical/zscore.py`: thresholds [2.5, 3.0, 3.5], F1 then AP tie-break, and strict `>` classification; differs from BA/`>=` used in other baselines.
- `src/baseline/traditional/arima_garch.py`: separate threshold candidate list with BA then F1 tie break; to be replaced in Phase 6 comparison without altering frozen results.
- `src/modeling/verified/evaluation.py`: ID-validated proxy label alignment; reusable.
- `tests/test_proxy_contracts.py`: existing 4 tests establish retrospective flash and any-positive rule behavior.
- `src/airflow/dags/lgmma_x_training_dag.py`: executes `src/pipeline/load.py`, then splitting, scaling, windowing, training, reconstruction and GMM. `src/pipeline` is missing from uploaded archive.

**No empirical claims:** Code inspection cannot establish actual proxy prevalence, corrected row count, expected improvements, fresh seed variance or professor approval. Those require data and running experiments.
