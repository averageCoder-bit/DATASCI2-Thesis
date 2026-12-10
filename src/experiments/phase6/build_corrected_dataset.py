"""Phase 6A corrected 5-minute XAU/USD dataset builder.

Rebuilds headerless CSV ingestion, original engineered features, chronological
70/15/15 partitions, train-only RobustScaler, gap-aware 60x7 windows, and exact
sequence metadata. All artifacts go to a NEW output directory; legacy datasets
are read-only. Requires a matching, completed Phase 6A ingestion audit.

Usage: python -m src.experiments.phase6.build_corrected_dataset --raw ...
       --archived-processed ... --audit-report ... --output ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from sklearn.preprocessing import RobustScaler

from .ingestion_audit import (
    FEATURE_COLUMNS, FREQUENCY, SEQUENCE_LENGTH, compare_recreation,
    detect_csv_header, read_raw, recreate_original_transform, sha256,
    split_and_window_audit, validate_ohlc,
)

BLOCKING_QUALITY_KEYS = (
    'duplicate_timestamps', 'decreasing_timestamp_steps', 'zero_timestamp_steps',
    'sub_5_min_positive_steps', 'close_nonpositive', 'low_nonpositive',
    'high_below_open_or_close', 'low_above_open_or_close', 'high_below_low',
    'nonfinite_ohlc',
)


def check_audit(report: dict, raw: Path, archived: Path) -> None:
    """Fail closed if sources changed since the independent read-only audit."""
    if report.get('purpose') != 'read_only_source_data_reconciliation':
        raise ValueError('An independent ingestion audit report is required')
    if report.get('csv_probe', {}).get('first_row_kind') != 'data':
        raise ValueError('Expected confirmed headerless CSV from the audited run')
    if report.get('raw_sha256') != sha256(raw):
        raise ValueError('Raw CSV differs from the audited source SHA-256')
    if report.get('processed_sha256') != sha256(archived):
        raise ValueError('Archived processed file differs from audited SHA-256')
    expected = report.get('correct_header_handling_recreation', {})
    if expected.get('status') != 'compared' or expected.get('recreated_only_timestamps') != 1 or expected.get('archived_only_timestamps') != 0:
        raise ValueError('Audit did not establish a single recovered observation')
    if any(report.get('raw_quality', {}).get(k, -1) != 0 for k in BLOCKING_QUALITY_KEYS):
        raise ValueError('Audited raw data has blocking timestamp or OHLC issues')


def chronological_split(processed: pd.DataFrame) -> dict[str, pd.DataFrame]:
    data = processed.sort_values('Date', kind='stable').reset_index(drop=True)
    n = len(data)
    cut1, cut2 = int(n * .70), int(n * .85)
    if not (0 < cut1 < cut2 < n):
        raise ValueError('Dataset too small for chronological 70/15/15 partition')
    result = {
        'train': data.iloc[:cut1].copy(),
        'validation': data.iloc[cut1:cut2].copy(),
        'test': data.iloc[cut2:].copy(),
    }
    if not (result['train']['Date'].max() < result['validation']['Date'].min() < result['test']['Date'].min()):
        raise ValueError('Chronological partitions overlap')
    return result


def window_segments(df: pd.DataFrame, length: int = SEQUENCE_LENGTH):
    """Yield only contiguous windows; never cross partitions or timestamp gaps."""
    sequence_id = 0
    for segment_id, segment in df.groupby('segment_id', sort=False):
        part = segment.sort_values('Date', kind='stable').reset_index(drop=True)
        dates = pd.to_datetime(part['Date'])
        if dates.duplicated().any():
            raise ValueError(f'Duplicate timestamps in segment {segment_id}')
        if len(part) > 1 and dates.diff().iloc[1:].ne(FREQUENCY).any():
            raise ValueError(f'Non-five-minute interval in segment {segment_id}')
        n_windows = max(0, len(part) - length + 1)
        if n_windows:
            yield segment_id, part, n_windows


def count_windows(df: pd.DataFrame, length: int = SEQUENCE_LENGTH) -> int:
    return sum(count for _, _, count in window_segments(df, length))


def save_sequences(part: pd.DataFrame, dest: Path, length: int = SEQUENCE_LENGTH) -> tuple[int, list[dict]]:
    """Write float32 .npy using a disk-backed memory map, plus aligned metadata."""
    total = count_windows(part, length)
    if total < 1:
        raise ValueError(f'Partition yields no valid {length}-step sequences: {dest}')
    out = open_memmap(dest, mode='w+', dtype=np.float32, shape=(total, length, len(FEATURE_COLUMNS)))
    records = []
    index = 0
    for segment_id, seg, n_windows in window_segments(part, length):
        values = seg[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        dates = seg['Date'].to_numpy()
        for i in range(n_windows):
            out[index] = values[i:i + length]
            records.append({
                'sequence_id': index, 'segment_id': segment_id,
                'start_timestamp': dates[i], 'end_timestamp': dates[i+length-1],
                'num_candles': length,
            })
            index += 1
    out.flush()
    del out
    if index != total:
        raise AssertionError(f'Expected {total} windows but wrote {index}')
    return total, records


def build(raw_path: Path, archived_path: Path, audit_report: Path, output: Path) -> dict:
    raw_path, archived_path, audit_report, output = (
        raw_path.resolve(), archived_path.resolve(), audit_report.resolve(), output.resolve())
    if not all(p.is_file() for p in (raw_path, archived_path, audit_report)):
        raise FileNotFoundError('Raw CSV, archived parquet and ingestion audit JSON are required')
    for source in (raw_path, archived_path, audit_report):
        if source == output or output in source.parents:
            raise ValueError('Output must not contain or overwrite any input')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output is nonempty; refusing to overwrite: {output}')
    report = json.loads(audit_report.read_text(encoding='utf-8'))
    check_audit(report, raw_path, archived_path)

    probe = detect_csv_header(raw_path)
    if probe['first_row_kind'] != 'data':
        raise ValueError('Expected headerless CSV with a first data observation')
    raw = read_raw(raw_path, 'data')
    quality = validate_ohlc(raw)
    bad = [k for k in BLOCKING_QUALITY_KEYS if quality[k]]
    if bad:
        raise ValueError(f'Raw input fails quality checks: {bad}')
    processed = recreate_original_transform(raw)
    archived = pd.read_parquet(archived_path)
    if len(processed) != len(archived) + 1:
        raise ValueError('Corrected processing must recover exactly one observation')
    parity = compare_recreation(processed, archived)
    if parity.get('recreated_only_timestamps') != 1 or parity.get('archived_only_timestamps') != 0:
        raise ValueError('Unexpected difference between corrected and archived timestamps')
    mismatches = [key for key, val in parity.items() if key.endswith('_n_mismatch_at_1e-9') and val != 0]
    if mismatches:
        raise ValueError(f'Unexpected historical feature mismatch: {mismatches}')
    splits = chronological_split(processed)
    expected = report.get('corrected_prospective_split_sizes', {})
    if any(len(splits[name]) != expected.get(name) for name in splits):
        raise ValueError('Partition sizes differ from independent audit')
    audits = split_and_window_audit(processed)
    if any(row['windows_with_at_least_one_non_5min_step'] for row in audits):
        raise ValueError('Invalid window detected in corrected chronological partitions')
    if any(row['valid_contiguous_5min_windows'] < 1 for row in audits):
        raise ValueError('At least one chronological partition has no valid windows')

    # From this point forward, only the new Phase 6 output directory is writable.
    (output / 'splits').mkdir(parents=True, exist_ok=True)
    (output / 'scaled').mkdir(parents=True, exist_ok=True)
    (output / 'sequences').mkdir(parents=True, exist_ok=True)
    (output / 'sequence_metadata').mkdir(parents=True, exist_ok=True)
    (output / 'modeling').mkdir(parents=True, exist_ok=True)
    processed_path = output / 'xauusd_5m_processed_corrected.parquet'
    processed.to_parquet(processed_path, index=False)
    for name, part in splits.items():
        part.to_parquet(output / 'splits' / f'{name}.parquet', index=False)

    scaler = RobustScaler()
    scaler.fit(splits['train'][list(FEATURE_COLUMNS)])
    joblib.dump(scaler, output / 'modeling' / 'robust_scaler.joblib')
    counts = {}
    for name, part in splits.items():
        scaled = part.copy()
        scaled.loc[:, list(FEATURE_COLUMNS)] = scaler.transform(part[list(FEATURE_COLUMNS)])
        if not np.isfinite(scaled[list(FEATURE_COLUMNS)].to_numpy()).all():
            raise ValueError(f'Scaled {name} contains non-finite values')
        scaled.to_parquet(output / 'scaled' / f'{name}_scaled.parquet', index=False)
        count, records = save_sequences(scaled, output / 'sequences' / f'X_{name}.npy')
        pd.DataFrame(records).to_parquet(
            output / 'sequence_metadata' / f'{name}_sequence_metadata.parquet', index=False)
        expected_count = next(item for item in audits if item['partition'] == name)['valid_contiguous_5min_windows']
        if count != expected_count:
            raise AssertionError(f'{name} windows mismatch {count} != {expected_count}')
        counts[name] = {'rows': int(len(part)), 'windows': count, 'first_timestamp': str(part.Date.iloc[0]), 'last_timestamp': str(part.Date.iloc[-1])}

    manifest = {
        'phase': '6A', 'status': 'corrected_source_dataset_not_yet_model_evaluation',
        'source_raw_sha256': sha256(raw_path),
        'source_archived_processed_sha256': sha256(archived_path),
        'independent_ingestion_audit_sha256': sha256(audit_report),
        'corrected_processed_sha256': sha256(processed_path),
        'row_count_raw': len(raw), 'row_count_corrected_processed': len(processed),
        'row_count_archived_processed': len(archived),
        'comparison': parity, 'splits': counts,
        'features': list(FEATURE_COLUMNS), 'sequence_length': SEQUENCE_LENGTH,
        'scaler': 'RobustScaler fit exclusively on corrected train split',
        'caveat': 'Label comparisons and any newly trained models must use only this dataset and its aligned sequence metadata.'
    }
    (output / 'dataset_manifest.json').write_text(
        json.dumps(manifest, indent=2, default=str), encoding='utf-8')
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--archived-processed', required=True, type=Path)
    parser.add_argument('--audit-report', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    manifest = build(args.raw, args.archived_processed, args.audit_report, args.output)
    print(json.dumps({'status': manifest['status'], 'splits': manifest['splits']}, indent=2))
    print('Phase 6 corrected dataset saved:', args.output.resolve())


if __name__ == '__main__':
    main()
