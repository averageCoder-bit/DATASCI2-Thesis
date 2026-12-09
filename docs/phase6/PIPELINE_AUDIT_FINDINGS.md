# Phase 6A: Historical ingestion and preprocessing audit

Based on `phase6_pipeline_audit.zip`, inspected on 2026-12-07.

## Confirmed source-code risks

1. `src/pipeline/extract.py` calls `pd.read_csv(path)` without specifying `header=None`. If the actual CSV is **headerless**, pandas treats the first OHLC observation as the header and drops it. If it contains a genuine header, that is not a bug. **The raw CSV was not uploaded and the possibility remains unverified.** The new `ingestion_audit.py` determines which case applies on the user's machine.
2. `src/pipeline/load.py` writes to `data/processed/...` relative to current working directory, while `src/modeling/split.py` loads from `src/pipeline/data/processed/...` relative to the module. Different invocation directories can create silent stale-input mismatches. Do not overwrite archived files to repair this. Use explicit absolute paths in future Phase 6 code.
3. `src/pipeline/transform.py` creates continuous-segment IDs only for `Date.diff() > 5 minutes`; decreasing, duplicated, and sub-five-minute intervals are not caught. It does not explicitly sort and validate timestamps. `src/modeling/sequence.py` sorts *within* segments but does not assert every adjacent step in a generated window is five minutes.
4. `src/modeling/split.py` first computes engineered features on the *full chronological history* and then splits observations 70/15/15. Because the rolling features use only previous observations, this is not by itself future leakage, but the evaluation protocol should state that the first features of later partitions can depend on earlier observations. Scaling is fitted on training rows only in `scaling.py`.
5. `sequence.py` rebuilds metadata aligned by local sequential `sequence_id`; Phase 6 must check timestamp continuity, ordering, and hash parity with `.npy` before reusing saved arrays or labels.
6. The ZIP includes a processed Parquet file (~17.7 MB) but not the original CSV, split Parquets, sequence arrays, or metadata. Therefore it is not sufficient to confirm first-row loss, labels, or exact model performance on this machine.
7. The supplied `requirements.txt` is UTF-16 encoded. For reproducibility, prefer a curated UTF-8 Phase 6 requirements file rather than blindly installing the full original freeze.

## Safe next run (Windows PowerShell at repo root)

Locate the raw CSV:

```powershell
Get-ChildItem . -Recurse -File -Filter xauusd_m5_raw.csv | Select-Object FullName
```

With it, run (update `--raw` if necessary):

```powershell
python -m src.experiments.phase6.ingestion_audit `
  --processed .\src\pipeline\data\processed\xauusd_5m_processed.parquet `
  --raw .\data\raw\xauusd_m5_raw.csv `
  --output .\reproduction\phase6\ingestion_audit_01
```

If no raw CSV is found, omit `--raw` and the script will still audit original data partition and window continuity but **cannot** determine whether a first row was dropped.

This script writes only to the provided new output directory and never modifies model checkpoints, original dataset Parquets, or prior evaluation results.

## Verification decision

- `csv_probe.first_row_kind == "data"`: confirms headerless file and the old `pd.read_csv` default discards an observation.
- `correct_header_handling_recreation` and `default_header_handling_recreation`: show which reconstruction matches the archived processed timestamps and numeric features. If neither matches, investigate alternative raw versions and unrecorded transformations before declaring a correction.
- `historical_partition_window_audit` includes actual window counts and the number crossing non-five-minute steps. These counts must match saved `X_*.npy` and metadata before starting five-seed training.
- If anything disagrees with the frozen historical experiment, document the divergence; never replace the frozen artifacts in place.
