"""Phase 6F: immutable five-fold expanding chronological walk-forward dataset preparation.

Runs against Phase 6A corrected processed parquet, not historical pre-scaled arrays.
Every fold creates a fresh training-only RobustScaler and proxy thresholds; no
60-step sequence spans a partition, segment gap, or time boundary.
Primary label is last_causal3 (last candle; no future-dependent flash flag).
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from .build_corrected_dataset import save_sequences, count_windows
from .ingestion_audit import FEATURE_COLUMNS
from src.modeling.evaluation.proxy_labels import (calculate_flash_movement, derive_thresholds)

SPLITS = ('train', 'validation', 'test')
LENGTH = 60
PROTOCOL = 'last_causal3'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fold_bounds(n: int, n_folds: int = 5, initial_train: float = .4,
                validation: float = .1, test: float = .1) -> list[dict]:
    """Predeclared expanding 40/10/10 → 80/10/10, 10%-step folds.

    Test intervals are consecutive disjoint regions covering final 50% of data.
    """
    if n_folds != 5 or not (abs(initial_train - .4) < 1e-12 and
                                abs(validation - .1) < 1e-12 and abs(test - .1) < 1e-12):
        raise ValueError('The Phase 6F preregistered design is five fixed 40%+10% folds')
    bounds = []
    for i in range(n_folds):
        a = int(n * (initial_train + i * test))
        b = int(n * (initial_train + validation + i * test))
        c = n if i == n_folds - 1 else int(n * (initial_train + validation + (i + 1) * test))
        if not 0 < a < b < c <= n:
            raise ValueError('Insufficient observations for fold partitioning')
        row = {'fold': i + 1, 'train': [0, a], 'validation': [a, b], 'test': [b, c]}
        bounds.append(row)
    if any(bounds[i]['test'][1] != bounds[i+1]['test'][0] for i in range(n_folds-1)):
        raise AssertionError('Walk-forward test intervals must be disjoint and adjacent')
    if bounds[-1]['test'][1] != n:
        raise AssertionError('Final test fold must end at last observation')
    return bounds


def assert_chronological(partitions: dict[str, pd.DataFrame]) -> None:
    for key in SPLITS:
        frame = partitions[key]
        if frame.empty or frame['Date'].isna().any():
            raise ValueError(f'Empty or invalid {key} timestamps')
        if not frame['Date'].is_monotonic_increasing or frame['Date'].duplicated().any():
            raise ValueError(f'{key}: timestamps not strictly increasing')
        if not np.isfinite(frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)).all():
            raise ValueError(f'{key}: nonfinite engineered features')
    if not (partitions['train'].Date.max() < partitions['validation'].Date.min()
            < partitions['test'].Date.min()):
        raise ValueError('Chronological partition leakage')


def label_last_causal3(frame: pd.DataFrame, metadata: pd.DataFrame,
                       thresholds: dict) -> pd.DataFrame:
    """Exact last-candle three-criterion label, aligned by segment and timestamp.

    Uses no future observations and exactly the comparison operators used by
    src.modeling.evaluation.proxy_labels.apply_timestep_labels.
    """
    required = {'Date','segment_id','log_return','range_pct','rolling_volatility'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Label source columns missing: {sorted(required-set(frame.columns))}')
    if metadata.empty or not {'sequence_id','segment_id','end_timestamp'}.issubset(metadata.columns):
        raise ValueError('Missing aligned sequence metadata')
    last = frame[['Date','segment_id','log_return','range_pct','rolling_volatility']].copy()
    last['Date'] = pd.to_datetime(last['Date'],utc=True)
    if last.duplicated(['segment_id','Date']).any():
        raise ValueError('Duplicate candle endpoint')
    last['last_causal3'] = (
        (last['log_return'].abs() > thresholds['extreme_return']) |
        (last['range_pct'] > thresholds['range_expansion']) |
        (last['rolling_volatility'] > thresholds['volatility_burst'])
    ).astype(np.int8)
    aligned = metadata[['sequence_id','segment_id','end_timestamp']].copy()
    aligned['end_timestamp'] = pd.to_datetime(aligned['end_timestamp'],utc=True)
    merged = aligned.merge(last[['segment_id','Date','last_causal3']],
                           left_on=['segment_id','end_timestamp'], right_on=['segment_id','Date'],
                           how='left',sort=False,validate='many_to_one',indicator=True)
    if not (merged['_merge'] == 'both').all() or merged['last_causal3'].isna().any():
        raise ValueError('Unmatched metadata endpoints in label alignment')
    merged = merged.sort_values('sequence_id',kind='stable')
    if not np.array_equal(merged['sequence_id'].to_numpy(),np.arange(len(merged))):
        raise ValueError('Sequence IDs not ordered 0..N-1')
    return merged[['sequence_id','segment_id','end_timestamp','last_causal3']].reset_index(drop=True)


def check_prior_manifest(source: Path, manifest_path: Path) -> dict:
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('phase')!='6A' or manifest.get('status')!='corrected_source_dataset_not_yet_model_evaluation':
        raise ValueError('Expected verified Phase 6A corrected dataset manifest')
    if manifest.get('corrected_processed_sha256')!=sha256(source):
        raise ValueError('Corrected source parquet does not match Phase 6A SHA-256')
    if list(manifest.get('features', []))!=list(FEATURE_COLUMNS) or manifest.get('sequence_length')!=60:
        raise ValueError('Unexpected archived feature/window contract')
    return manifest


def prepare(source: Path, source_manifest: Path, output: Path) -> dict:
    source, source_manifest, output = source.resolve(), source_manifest.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing nonempty output directory: {output}')
    if source == output or output in source.parents or output in source_manifest.parents:
        raise ValueError('Output may not overwrite source files')
    archive = check_prior_manifest(source,source_manifest)
    data = pd.read_parquet(source).sort_values('Date',kind='stable').reset_index(drop=True)
    data['Date']=pd.to_datetime(data['Date'],utc=True)
    if data['Date'].duplicated().any() or not data['Date'].is_monotonic_increasing:
        raise ValueError('Corrected processed data timestamps invalid')
    if len(data)!=archive['row_count_corrected_processed']:
        raise ValueError('Corrected processed dataset has unexpected row count')
    needed=set(FEATURE_COLUMNS)|{'Close','segment_id','Date','range_pct','log_return','rolling_volatility'}
    if not needed.issubset(data.columns):
        raise ValueError(f'Missing required processed fields: {sorted(needed-set(data.columns))}')
    boundaries=fold_bounds(len(data))
    # Fail closed before writing; all folds must contain valid 60-step windows.
    for boundary in boundaries:
        parts={s:data.iloc[slice(*boundary[s])].copy() for s in SPLITS}
        assert_chronological(parts)
        if any(count_windows(parts[s]) < 1 for s in SPLITS):
            raise ValueError(f'Fold {boundary["fold"]}: empty gap-aware sequence partition')
    output.mkdir(parents=True,exist_ok=True)
    fold_manifest=[]
    for boundary in boundaries:
        fold_id=f'fold_{boundary["fold"]:02d}'
        base=output/fold_id
        for folder in ('splits','sequences','metadata','models','labels'):
            (base/folder).mkdir(parents=True,exist_ok=False)
        parts={s:data.iloc[slice(*boundary[s])].copy() for s in SPLITS}
        # Scaler is independent for every fold; NEVER reuse Phase 6A global scaler.
        scaler=RobustScaler().fit(parts['train'][list(FEATURE_COLUMNS)])
        joblib.dump(scaler,base/'models'/'train_scaler.joblib')
        # Original proxy thresholds: train only; flash is computed within train
        # partition solely to maintain parity with derive_thresholds().
        train_flash=calculate_flash_movement(parts['train'].sort_values(['segment_id','Date']).reset_index(drop=True))
        thresholds=derive_thresholds(train_flash)
        if not all(np.isfinite(v) for v in thresholds.values()):
            raise ValueError(f'{fold_id}: nonfinite training-derived thresholds')
        summaries={}
        for split,part in parts.items():
            part.to_parquet(base/'splits'/f'{split}.parquet',index=False)
            scaled=part.copy()
            scaled[list(FEATURE_COLUMNS)] = scaler.transform(part[list(FEATURE_COLUMNS)])
            n_windows,records=save_sequences(scaled,base/'sequences'/f'X_{split}.npy',LENGTH)
            meta=pd.DataFrame.from_records(records)
            meta.to_parquet(base/'metadata'/f'{split}_sequence_metadata.parquet',index=False)
            labels=label_last_causal3(part,meta,thresholds)
            labels.to_csv(base/'labels'/f'{split}_labels.csv',index=False)
            if n_windows!=len(meta) or n_windows!=len(labels):
                raise AssertionError('Sequence / label alignment mismatch')
            summaries[split]={
                'row_bounds':boundary[split], 'rows':len(part), 'sequences':n_windows,
                'start':str(part['Date'].iloc[0]), 'end':str(part['Date'].iloc[-1]),
                'proxy_positive':int(labels['last_causal3'].sum()),
                'proxy_prevalence':float(labels['last_causal3'].mean()),
                'sequence_sha256':sha256(base/'sequences'/f'X_{split}.npy'),
                'label_sha256':sha256(base/'labels'/f'{split}_labels.csv'),
                'split_sha256':sha256(base/'splits'/f'{split}.parquet')}
        fold_info={'fold':boundary['fold'],'fold_id':fold_id,'parts':summaries,
                   'train_proxy_thresholds':thresholds,
                   'scaler_sha256':sha256(base/'models'/'train_scaler.joblib')}
        (base/'fold_manifest.json').write_text(json.dumps(fold_info,indent=2),encoding='utf-8')
        fold_manifest.append(fold_info)
        print(f'{fold_id}: '+' '.join(f'{s}={summaries[s]["sequences"]:,}' for s in SPLITS),flush=True)
    report={
      'phase':'6F', 'status':'prepared_not_evaluated', 'protocol':PROTOCOL,
      'design':'5 expanding folds: train 40/50/60/70/80 percent, validation next 10 percent, test next 10 percent',
      'source_processed':str(source), 'source_sha256':sha256(source),
      'phase6a_manifest_sha256':sha256(source_manifest),
      'features':list(FEATURE_COLUMNS), 'sequence_length':LENGTH,
      'folds':fold_manifest,
      'limitations':['Original raw-to-engineered transformation assumed causal: log returns and trailing rolling features.',
                     'Consecutive fold test periods are disjoint; windows within a fold overlap.',
                     'Future folds may train on periods previously used as earlier fold tests (valid expanding walk-forward).',
                     'Labels are heuristic proxies, not independently verified market events.',
                     'Selected 7D GMM results from earlier test period are exploratory and not used to choose this design.']
    }
    (output/'walkforward_design_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed',type=Path,required=True,help='Phase6A corrected processed parquet')
    p.add_argument('--source-manifest',type=Path,required=True,help='Phase6A dataset_manifest.json')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    report=prepare(a.processed,a.source_manifest,a.output)
    print('Prepared',len(report['folds']),'walk-forward folds at',a.output.resolve())

if __name__=='__main__':
    main()
