# Phase 6A — Corrected Dataset, Sequences, and Label Prevalence

The preceding read-only audit established that the raw six-column XAU/USD CSV
has no header and the legacy `read_csv` call discarded the first observation.
The corrected feature output contains 188,338 rows versus 188,337 archived.
Existing shared timestamps and features were reconciled within 1e-9.

## Running this patch in the project repository

The Phase 6 Starter Patch and Phase 6A Ingestion Audit Patch must already be
installed. The existing model and data paths are never modified by the builder.
Use the active project Python environment with pandas, numpy, scikit-learn,
joblib, and pyarrow installed.

```powershell
python -m unittest discover -s tests -p "test_phase6_dataset_build.py" -v

python -m src.experiments.phase6.build_corrected_dataset `
  --raw ".\src\pipeline\data\raw\xauusd_m5_raw.csv" `
  --archived-processed ".\src\pipeline\data\processed\xauusd_5m_processed.parquet" `
  --audit-report ".\reproduction\phase6\ingestion_audit_01\ingestion_report.json" `
  --output ".\reproduction\phase6\corrected_dataset_01"

Get-Content ".\reproduction\phase6\corrected_dataset_01\dataset_manifest.json"
```

The script aborts if source SHA-256 digests differ from the prior audit, if
other historical observations or features change, if timestamps are irregular,
or if any partition lacks valid 60-step windows. Outputs must be directed to a
new empty directory.

### Expected output paths

```
reproduction/phase6/corrected_dataset_01/
  dataset_manifest.json
  xauusd_5m_processed_corrected.parquet
  modeling/robust_scaler.joblib
  splits/train.parquet
  splits/validation.parquet
  splits/test.parquet
  scaled/train_scaled.parquet
  scaled/validation_scaled.parquet
  scaled/test_scaled.parquet
  sequences/X_train.npy
  sequences/X_validation.npy
  sequences/X_test.npy
  sequence_metadata/train_sequence_metadata.parquet
  sequence_metadata/validation_sequence_metadata.parquet
  sequence_metadata/test_sequence_metadata.parquet
```

## Next: label prevalence audit

Labels must be generated from **unscaled** splits with *training-only* cutoffs,
with metadata generated from the same corrected dataset:

```powershell
python -m src.experiments.phase6.label_audit `
  --train ".\reproduction\phase6\corrected_dataset_01\splits\train.parquet" `
  --validation ".\reproduction\phase6\corrected_dataset_01\splits\validation.parquet" `
  --test ".\reproduction\phase6\corrected_dataset_01\splits\test.parquet" `
  --train-metadata ".\reproduction\phase6\corrected_dataset_01\sequence_metadata\train_sequence_metadata.parquet" `
  --validation-metadata ".\reproduction\phase6\corrected_dataset_01\sequence_metadata\validation_sequence_metadata.parquet" `
  --test-metadata ".\reproduction\phase6\corrected_dataset_01\sequence_metadata\test_sequence_metadata.parquet" `
  --output ".\reproduction\phase6\label_audit_01"

Import-Csv ".\reproduction\phase6\label_audit_01\prevalence.csv" |
  Format-Table -AutoSize
```

The original `original_any60` rule is retrospective (flash labels can depend on
future prices) and subject to inflated prevalence from overlapping 60-step
windows. The `last_causal3` and `at_least2_causal3` protocols are *sensitivity
analyses*, not expert-verified anomaly ground truth. Do not compare models using
different label protocols as if the test targets were identical.

## Guardrails

- `src/pipeline/data/processed/`, archived scaler, trained checkpoints, and
  Phase 5 experimental outputs remain **read-only**.
- Confirm chronological sequence boundaries and alignment before model fitting.
- The data-preparation stage does **not** retrain the LSTM or validate a model.
- Do not stage raw CSV, checkpoints, `.npy` sequences, or large output directories
  without reviewing repository ignore rules. Prefer committing code, tests,
  manifests with sanitized file paths, and summary statistics.
