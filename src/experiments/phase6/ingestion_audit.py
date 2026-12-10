"""Read-only Phase 6A audit of raw ingestion, archived processing and windows.

Does NOT rewrite historical artifacts or silently correct time indices.

Examples:
  python -m src.experiments.phase6.ingestion_audit \
    --processed src/pipeline/data/processed/xauusd_5m_processed.parquet \
    --raw data/raw/xauusd_m5_raw.csv \
    --output reproduction/phase6/ingestion_audit_01

Use only processed input if raw CSV cannot be found. Audit status does not
constitute scientific verification unless both source and archive are compared.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = ("Date", "Open", "High", "Low", "Close", "Volume")
FEATURE_COLUMNS = (
    "log_return", "range_pct", "body_pct", "upper_wick_pct",
    "lower_wick_pct", "rolling_volatility", "rolling_mean_return",
)
FREQUENCY = pd.Timedelta(minutes=5)
SEQUENCE_LENGTH = 60


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def detect_csv_header(path: Path) -> dict:
    """Differentiate an OHLC row from a real header; refuse unknown formats."""
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        rows = csv.reader(stream)
        first = next((line for line in rows if any(c.strip() for c in line)), None)
    if first is None:
        raise ValueError('Raw CSV has no nonempty rows')
    first = [value.strip() for value in first]
    if len(first) != len(EXPECTED_COLUMNS):
        raise ValueError(f'Expected six CSV fields, got {len(first)} (delimiter/format mismatch?)')
    if [x.lower() for x in first] == [x.lower() for x in EXPECTED_COLUMNS]:
        kind = 'header'
    else:
        date = pd.to_datetime(pd.Series([first[0]]), errors='coerce').iloc[0]
        nums = pd.to_numeric(pd.Series(first[1:5]), errors='coerce')
        kind = 'data' if pd.notna(date) and nums.notna().all() else 'unknown'
    return {'first_row':first, 'first_row_kind':kind,
            'legacy_default_read_csv_discards_first_observation':kind=='data'}


def read_raw(path: Path, first_row_kind: str) -> pd.DataFrame:
    if first_row_kind not in {'header','data'}:
        raise ValueError('Unknown CSV first-row format; manual review required')
    df = pd.read_csv(path, header=(0 if first_row_kind == 'header' else None),
                     names=list(EXPECTED_COLUMNS), encoding='utf-8-sig')
    df['Date'] = pd.to_datetime(df['Date'], errors='raise')
    for name in EXPECTED_COLUMNS[1:]:
        df[name] = pd.to_numeric(df[name],errors='raise')
    if df[list(EXPECTED_COLUMNS[:5])].isna().any().any():
        raise ValueError('Raw CSV includes missing OHLC/timestamps')
    return df


def validate_ohlc(raw: pd.DataFrame) -> dict:
    dt = raw['Date']
    delta = dt.diff()
    return {
        'rows':int(len(raw)), 'first_timestamp':str(dt.iloc[0]),
        'last_timestamp':str(dt.iloc[-1]),
        'duplicate_timestamps':int(dt.duplicated().sum()),
        'decreasing_timestamp_steps':int((delta < pd.Timedelta(0)).sum()),
        'zero_timestamp_steps':int((delta == pd.Timedelta(0)).sum()),
        'sub_5_min_positive_steps':int(((delta > pd.Timedelta(0)) & (delta < FREQUENCY)).sum()),
        'gap_steps_over_5_min':int((delta > FREQUENCY).sum()),
        'close_nonpositive':int((raw['Close']<=0).sum()),
        'low_nonpositive':int((raw['Low']<=0).sum()),
        'high_below_open_or_close':int((raw['High'] < raw[['Open','Close']].max(axis=1)).sum()),
        'low_above_open_or_close':int((raw['Low'] > raw[['Open','Close']].min(axis=1)).sum()),
        'high_below_low':int((raw['High'] < raw['Low']).sum()),
        'nonfinite_ohlc':int((~np.isfinite(raw[['Open','High','Low','Close']].to_numpy(dtype=float))).any(axis=1).sum()),
    }


def recreate_original_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce source transform.py for counterfactual comparison, not a fix."""
    data = df.loc[:,['Date','Open','High','Low','Close']].copy()
    gaps = data['Date'].diff() > FREQUENCY
    data['segment_id'] = gaps.cumsum()
    data['log_return'] = data.groupby('segment_id')['Close'].transform(
        lambda x: np.log(x / x.shift(1)))
    data['range_pct'] = (data['High']-data['Low']) / data['Close']
    data['body_pct'] = (data['Close']-data['Open']).abs() / data['Close']
    data['upper_wick_pct'] = (
        data['High'] - data[['Open','Close']].max(axis=1)) / data['Close']
    data['lower_wick_pct'] = (
        data[['Open','Close']].min(axis=1) - data['Low']) / data['Close']
    data['rolling_volatility'] = (
        data.groupby('segment_id')['log_return']
        .rolling(window=12).std().reset_index(level=0,drop=True))
    data['rolling_mean_return'] = (
        data.groupby('segment_id')['log_return']
        .rolling(window=12).mean().reset_index(level=0,drop=True))
    return data.dropna(subset=list(FEATURE_COLUMNS)).reset_index(drop=True)


def bad_window_count(dates: pd.Series, length: int = SEQUENCE_LENGTH) -> tuple[int,int]:
    """Exact number of contiguous-row windows spanning at least one bad edge."""
    size = len(dates)
    windows = max(0,size-length+1)
    if windows==0:
        return 0,0
    edge_bad = dates.diff().iloc[1:].ne(FREQUENCY).to_numpy(dtype=np.int64)
    counts = np.r_[0, np.cumsum(edge_bad)]
    # window start s, end s+L-1 => edge indices s through s+L-2
    s = np.arange(windows)
    nonfive = counts[s+length-1] - counts[s]
    return int(windows), int(np.count_nonzero(nonfive))


def split_and_window_audit(processed: pd.DataFrame):
    data = processed.sort_values('Date',kind='stable').reset_index(drop=True)
    n=len(data)
    partitions={'train':data.iloc[:int(n*.70)].copy(),
                'validation':data.iloc[int(n*.70):int(n*.85)].copy(),
                'test':data.iloc[int(n*.85):].copy()}
    reports=[]
    for name, part in partitions.items():
        total=invalid=0
        for _, segment in part.groupby('segment_id',sort=False):
            sorted_segment=segment.sort_values('Date',kind='stable')
            count,bad=bad_window_count(sorted_segment['Date'].reset_index(drop=True))
            total+=count
            invalid+=bad
        reports.append({'partition':name,'rows':len(part),
                        'first_timestamp':str(part.Date.iloc[0]),
                        'last_timestamp':str(part.Date.iloc[-1]),
                        'n_segments':int(part.segment_id.nunique()),
                        'windows_according_to_original_sequence_py':int(total),
                        'windows_with_at_least_one_non_5min_step':int(invalid),
                        'valid_contiguous_5min_windows':int(total-invalid),
                        'duplicate_timestamps':int(part.Date.duplicated().sum())})
    return reports


def compare_recreation(recreated:pd.DataFrame, archived:pd.DataFrame) -> dict:
    if recreated.Date.duplicated().any() or archived.Date.duplicated().any():
        return {'status':'duplicate_timestamps_cannot_align'}
    a = archived.set_index('Date')
    b = recreated.set_index('Date')
    common = a.index.intersection(b.index)
    metrics={'status':'compared','recreated_rows':len(recreated),
             'archived_rows':len(archived),'shared_timestamps':len(common),
             'recreated_only_timestamps':int((~b.index.isin(a.index)).sum()),
             'archived_only_timestamps':int((~a.index.isin(b.index)).sum())}
    for col in ['Open','High','Low','Close','segment_id',*FEATURE_COLUMNS]:
        if col in a.columns and col in b.columns:
            v1=pd.to_numeric(a.loc[common,col],errors='raise').to_numpy(dtype=float)
            v2=pd.to_numeric(b.loc[common,col],errors='raise').to_numpy(dtype=float)
            diff=np.abs(v1-v2)
            metrics[f'{col}_max_abs_diff']=float(np.max(diff)) if len(diff) else None
            metrics[f'{col}_n_mismatch_at_1e-9']=int((diff>1e-9).sum())
    return metrics


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed',required=True,type=Path)
    p.add_argument('--raw',type=Path,help='Actual original CSV; without this, cannot verify first-row loss')
    p.add_argument('--output',required=True,type=Path,help='Must be new or empty; never overwritten')
    args=p.parse_args()
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()):
        p.error(f'Output directory is not empty: {out}')
    processed_path=args.processed.resolve()
    if not processed_path.is_file():
        p.error(f'Processed archive not found: {processed_path}')
    try:
        processed=pd.read_parquet(processed_path)
    except ImportError as exc:
        p.error('Parquet requires pyarrow or fastparquet installed in your project venv: '+str(exc))
    needed={'Date','segment_id',*FEATURE_COLUMNS,'Open','High','Low','Close'}
    if not needed.issubset(processed.columns):
        p.error('Processed archive missing columns: '+str(sorted(needed-set(processed.columns))))
    processed=processed.copy()
    processed['Date']=pd.to_datetime(processed['Date'],errors='raise')
    if len(processed)==0:
        p.error('Processed archive is empty')
    report={'phase':'6A', 'purpose':'read_only_source_data_reconciliation',
            'processed_path':str(processed_path),'processed_sha256':sha256(processed_path),
            'processed_rows':int(len(processed)),
            'processed_duplicate_timestamps':int(processed.Date.duplicated().sum()),
            'processed_date_order_nonmonotonic':bool(not processed.Date.is_monotonic_increasing),
            'warnings':['No source files, historical data or checkpoints were modified.']}
    split_reports=split_and_window_audit(processed)
    report['historical_partition_window_audit']=split_reports
    if args.raw:
        raw_path=args.raw.resolve()
        if not raw_path.is_file():
            p.error(f'Raw CSV not found: {raw_path}')
        probe=detect_csv_header(raw_path)
        report['raw_path']=str(raw_path)
        report['raw_sha256']=sha256(raw_path)
        report['csv_probe']=probe
        if probe['first_row_kind']=='unknown':
            report['warnings'].append('Unknown header format: do not assume first record was dropped.')
        else:
            raw=read_raw(raw_path,probe['first_row_kind'])
            report['raw_quality']=validate_ohlc(raw)
            blocking=['duplicate_timestamps','decreasing_timestamp_steps',
                      'zero_timestamp_steps','sub_5_min_positive_steps',
                      'close_nonpositive','low_nonpositive','high_below_open_or_close',
                      'low_above_open_or_close','high_below_low','nonfinite_ohlc']
            bad=[key for key in blocking if report['raw_quality'][key]]
            if bad:
                report['warnings'].append('Raw OHLC quality issue(s); no recreated features: '+','.join(bad))
            else:
                comparison=recreate_original_transform(raw)
                report['correct_header_handling_recreation']=compare_recreation(comparison,processed)
                if probe['first_row_kind']=='data':
                    legacy=raw.iloc[1:].reset_index(drop=True)
                    report['default_header_handling_recreation']=compare_recreation(
                        recreate_original_transform(legacy),processed)
                report['corrected_prospective_split_sizes']={
                    'train':int(len(comparison)*.70),
                    'validation':int(len(comparison)*.85)-int(len(comparison)*.70),
                    'test':len(comparison)-int(len(comparison)*.85)}
    else:
        report['warnings'].append('Raw CSV absent: first-row ingestion discrepancy UNVERIFIED.')
    out.mkdir(parents=True,exist_ok=True)
    (out/'ingestion_report.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
    pd.DataFrame(split_reports).to_csv(out/'partition_window_audit.csv',index=False)
    print(json.dumps(report,indent=2,default=str))
    print('Saved read-only audit:',out)

if __name__=='__main__':
    main()
