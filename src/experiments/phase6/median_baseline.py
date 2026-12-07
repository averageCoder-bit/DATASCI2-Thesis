"""Training-median reconstruction baseline under a consistent threshold policy.

Read-only inputs: precomputed 60x7 scaled sequences and Phase6 audit labels.
The median is fitted on training sequences *only*. No learned LSTM or GMM.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .shared_threshold import calibrate_and_evaluate


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(2 ** 20), b''):
            h.update(part)
    return h.hexdigest()


def aligned_labels(path: Path, expected: int, protocol: str) -> np.ndarray:
    labels = pd.read_csv(path)
    if 'sequence_id' not in labels or protocol not in labels:
        raise ValueError('Missing sequence_id/protocol labels')
    if len(labels) != expected or not np.array_equal(
        labels['sequence_id'].to_numpy(),np.arange(expected)
    ):
        raise ValueError('Labels must match the ordered sequence_id 0..N-1')
    y = labels[protocol].to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Labels must be 0/1')
    return y.astype(np.int8)


def median_mae(sequences: np.ndarray, feature_medians: np.ndarray,
               batch_size: int = 4096) -> np.ndarray:
    if sequences.ndim != 3 or feature_medians.shape != (sequences.shape[2],):
        raise ValueError('Expected [N,T,F] sequences and [F] medians')
    output = np.empty(len(sequences), dtype=np.float64)
    for pos in range(0,len(sequences),batch_size):
        piece = np.asarray(sequences[pos:pos+batch_size],dtype=np.float64)
        if not np.isfinite(piece).all():
            raise ValueError('Non-finite sequence features')
        output[pos:pos+batch_size] = np.abs(
            piece-feature_medians[None,None,:]
        ).mean(axis=(1,2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for s in ('train','validation','test'):
        parser.add_argument(f'--{s}',type=Path,required=True,help=f'X_{s}.npy')
    parser.add_argument('--validation-labels',type=Path,required=True)
    parser.add_argument('--test-labels',type=Path,required=True)
    parser.add_argument('--protocol',choices=('original_any60','last_causal3','at_least2_causal3'),
                        default='last_causal3')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f'Output directory not empty: {output}')
    paths = {s:getattr(args,s).resolve() for s in ('train','validation','test')}
    arrays = {s:np.load(p,mmap_mode='r',allow_pickle=False) for s,p in paths.items()}
    for split, arr in arrays.items():
        if arr.ndim != 3 or arr.shape[1:] != (60,7) or len(arr)==0:
            raise ValueError(f'{split}: expected nonempty N,60,7 array')
    if not np.isfinite(arrays['train']).all():
        raise ValueError('Training data are not finite')
    # Value-level reference ignores temporal order by design.
    medians = np.median(arrays['train'],axis=(0,1)).astype(np.float64)
    val_scores=median_mae(arrays['validation'],medians)
    test_scores=median_mae(arrays['test'],medians)
    val_y=aligned_labels(args.validation_labels,len(val_scores),args.protocol)
    test_y=aligned_labels(args.test_labels,len(test_scores),args.protocol)
    report=calibrate_and_evaluate(val_scores,val_y,test_scores,test_y)
    report.update({'model':'per_feature_training_median_reconstruction',
                   'protocol':args.protocol,'feature_medians':medians.tolist(),
                   'n_train':len(arrays['train']),
                   'n_validation':len(val_scores),'n_test':len(test_scores),
                   'inputs_sha256':{k:sha256(v) for k,v in paths.items()},
                   'validation_labels_sha256':sha256(args.validation_labels),
                   'test_labels_sha256':sha256(args.test_labels)})
    output.mkdir(parents=True,exist_ok=True)
    np.save(output/'validation_mae.npy',val_scores)
    np.save(output/'test_mae.npy',test_scores)
    (output/'metrics.json').write_text(json.dumps(report,indent=2,default=float),encoding='utf-8')
    print(json.dumps(report['test_metrics'],indent=2))

if __name__=='__main__':
    main()
