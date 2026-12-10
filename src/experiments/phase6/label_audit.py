"""Audit historical and alternate sequence label prevalence with training-only cutoffs.

Inputs are *unscaled* split files produced by src/modeling/split.py.
Requires matching sequence_metadata parquet files created by src/modeling/sequence.py.
Does not overwrite legacy labels or any frozen experiment.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np
from src.modeling.evaluation.proxy_labels import (
    calculate_flash_movement, derive_thresholds, apply_timestep_labels
)
from .label_protocols import sequence_label_variants


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fd:
        for block in iter(lambda: fd.read(2 ** 20), b''):
            h.update(block)
    return h.hexdigest()


def get_split(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    needed = {'Date','Close','segment_id','log_return','range_pct','rolling_volatility'}
    if not needed.issubset(frame.columns):
        raise ValueError(f'{path} missing {sorted(needed - set(frame.columns))}')
    frame['Date'] = pd.to_datetime(frame['Date'], utc=True)
    if frame.duplicated(['segment_id', 'Date']).any():
        raise ValueError(f'Duplicate segment timestamps in {path}')
    # Flash outcomes may not cross split boundaries, even if segment IDs are shared.
    return calculate_flash_movement(frame.sort_values(['segment_id', 'Date']).reset_index(drop=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ('train', 'validation', 'test'):
        parser.add_argument(f'--{split}', type=Path, required=True,
                            help=f'{split} unscaled parquet split')
        parser.add_argument(f'--{split}-metadata', type=Path, required=True,
                            help=f'{split} sequence metadata parquet')
    parser.add_argument('--output', type=Path, required=True,
                        help='New empty directory. Refuses overwrite.')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f'Output directory is not empty: {output}')
    paths = {s: getattr(args,s).resolve() for s in ('train','validation','test')}
    meta_paths = {s: getattr(args,f'{s}_metadata').resolve() for s in paths}
    splits = {s:get_split(path) for s,path in paths.items()}
    thresholds = derive_thresholds(splits['train'])
    if not all(np.isfinite(value) for value in thresholds.values()):
        raise ValueError('Training-derived thresholds must all be finite')
    labels = {s:apply_timestep_labels(frame,thresholds) for s,frame in splits.items()}
    all_prevalence = []
    output.mkdir(parents=True,exist_ok=True)
    for s in splits:
        meta = pd.read_parquet(meta_paths[s])
        variants = sequence_label_variants(labels[s],meta)
        # sequence_id alignment with X_{split}.npy is validated downstream.
        variants.to_csv(output / f'{s}_labels.csv',index=False)
        n = len(variants)
        for name in ('original_any60','last_causal3','at_least2_causal3'):
            all_prevalence.append({
                'partition':s,'protocol':name,'n_sequences':n,
                'positive':int(variants[name].sum()),
                'prevalence':float(variants[name].mean()) if n else None
            })
    pd.DataFrame(all_prevalence).to_csv(output/'prevalence.csv',index=False)
    manifest = {
        'description':'Phase6 alternative proxy-label audit; original_any60 is historical reference',
        'thresholds_training_only':thresholds,
        'splits':{k:{'path':str(v),'sha256':digest(v),'rows':len(splits[k])} for k,v in paths.items()},
        'metadata':{k:{'path':str(v),'sha256':digest(v)} for k,v in meta_paths.items()},
        'protocols':{
            'original_any60':'any of four criteria within 60; retrospective flash uses future data',
            'last_causal3':'last-candle OR of extreme-return/range/volatility flags; no flash',
            'at_least2_causal3':'at least 2 flagged candles in window; no flash; sensitivity only'
        },
        'warning':'These proxy labels are not independently annotated ground truth.'
    }
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,default=str),encoding='utf-8')
    print(pd.DataFrame(all_prevalence).to_string(index=False))
    print('Wrote',output)

if __name__ == '__main__':
    main()
