"""Phase 6 diagnostic labels. No test-based training or threshold tuning.

Variant semantics:
 original_any60: any of four historically defined flags within 60 candles,
 last_causal3: only the last candle's three non-forward-looking price flags,
 at_least2_causal3: >=2 flagged candles in the 60-candle window.
 The last two are *sensitivity analyses*, not independently validated labels.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

LENGTH = 60
REQUIRED_FLAGS = (
    'extreme_return', 'range_expansion', 'volatility_burst', 'flash_movement'
)
CAUSAL_FLAGS = REQUIRED_FLAGS[:3]


def sequence_label_variants(labeled: pd.DataFrame, metadata: pd.DataFrame,
                            length: int = LENGTH) -> pd.DataFrame:
    required = {'segment_id', 'Date', *REQUIRED_FLAGS}
    missing = required - set(labeled.columns)
    if missing:
        raise ValueError(f'Flag data missing columns: {sorted(missing)}')
    required_meta = {'sequence_id', 'segment_id', 'start_timestamp', 'end_timestamp'}
    missing_meta = required_meta - set(metadata.columns)
    if missing_meta:
        raise ValueError(f'Metadata missing columns: {sorted(missing_meta)}')
    if metadata.sequence_id.isna().any() or metadata.sequence_id.duplicated().any():
        raise ValueError('Sequence IDs must be unique and nonmissing')

    df = labeled.copy()
    df['Date'] = pd.to_datetime(df['Date'], utc=True)
    df = df.sort_values(['segment_id', 'Date'], kind='stable')
    if df.duplicated(['segment_id', 'Date']).any():
        raise ValueError('Duplicate timestamps in a continuous segment')
    for name in REQUIRED_FLAGS:
        if df[name].isna().any() or not df[name].isin([True, False, 0, 1]).all():
            raise ValueError(f'{name} must be a complete Boolean column')

    groups = {}
    for key, group in df.groupby('segment_id', sort=False):
        group = group.reset_index(drop=True)
        times = group['Date']
        index = {stamp: pos for pos, stamp in enumerate(times)}
        groups[key] = (group, index)
    results = []
    for entry in metadata.itertuples(index=False):
        if entry.segment_id not in groups:
            raise ValueError(f'Missing segment {entry.segment_id} for sequence {entry.sequence_id}')
        group, index = groups[entry.segment_id]
        start = pd.to_datetime(entry.start_timestamp, utc=True)
        end = pd.to_datetime(entry.end_timestamp, utc=True)
        if start not in index or end not in index:
            raise ValueError(f'Missing endpoint for sequence {entry.sequence_id}')
        a, b = index[start], index[end]
        if b - a + 1 != length:
            raise ValueError(f'Sequence {entry.sequence_id} has {b-a+1} rows, expected {length}')
        window = group.iloc[a:b + 1]
        if not (window.Date.diff().dropna() == pd.Timedelta(minutes=5)).all():
            raise ValueError(f'Sequence {entry.sequence_id} contains timestamp gaps')
        historical = window.loc[:, REQUIRED_FLAGS].to_numpy(dtype=bool)
        causal = window.loc[:, CAUSAL_FLAGS].any(axis=1).to_numpy(dtype=bool)
        results.append({
            'sequence_id': entry.sequence_id,
            'segment_id': entry.segment_id,
            'start_timestamp': start,
            'end_timestamp': end,
            'original_any60': int(historical.any()),
            'last_causal3': int(causal[-1]),
            'at_least2_causal3': int(causal.sum() >= 2),
            'causal_flagged_candles': int(causal.sum()),
            'historical_flagged_candles': int(historical.any(axis=1).sum()),
            'flash_any60': int(historical[:, 3].any()),
        })
    result = pd.DataFrame.from_records(results)
    return result.sort_values('sequence_id').reset_index(drop=True)
