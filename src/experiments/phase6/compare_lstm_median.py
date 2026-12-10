"""Phase 6C: evaluate five frozen LSTM-AE MAE arrays vs training-median baseline.

Requires only local outputs. No training and no updates to frozen checkpoint files.
Thresholds are selected per model using validation labels; held-out test labels are
never consulted for selecting thresholds or hyperparameters.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .median_baseline import aligned_labels
from .shared_threshold import calibrate_and_evaluate

METRICS = ('precision','recall','f1','balanced_accuracy','roc_auc','average_precision')

def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()

def score_array(path:Path, expected:int)->np.ndarray:
    scores=np.load(path,allow_pickle=False,mmap_mode='r')
    if scores.ndim != 1 or scores.shape[0]!=expected:
        raise ValueError(f'{path}: expected ({expected},) score array, got {scores.shape}')
    values=np.asarray(scores, dtype=np.float64)
    if not np.isfinite(values).all() or (values<0).any():
        raise ValueError(f'{path}: invalid reconstruction MAE scores')
    return values

def aggregate(rows:list[dict])->dict:
    if len(rows)<2:
        raise ValueError('At least two independently initialized seeds are needed for sample SD')
    return {metric:{'mean':float(np.mean([r[metric] for r in rows])),
                    'sample_sd':float(np.std([r[metric] for r in rows], ddof=1)),
                    'n_seeds':len(rows)} for metric in METRICS}

def main()->None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True, help='Directory from multiseed_train')
    p.add_argument('--sequences', type=Path, required=True, help='Directory with X_train/validation/test.npy')
    p.add_argument('--validation-labels', type=Path, required=True)
    p.add_argument('--test-labels', type=Path, required=True)
    p.add_argument('--baseline-json', type=Path, required=True)
    p.add_argument('--protocol',choices=('original_any60','last_causal3','at_least2_causal3'),default='last_causal3')
    p.add_argument('--output', type=Path, required=True)
    args=p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error(f'Output directory is not empty: {args.output}')
    manifest_path=args.runs/'run_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    seeds=manifest['seeds']
    if len(seeds)!=5 or len(set(seeds))!=5:
        raise ValueError(f'Expected exactly five distinct seeds, found {seeds}')
    split_lengths={}
    input_hashes={}
    for split in ('train','validation','test'):
        path=args.sequences/f'X_{split}.npy'
        data=np.load(path,mmap_mode='r',allow_pickle=False)
        if data.ndim!=3 or data.shape[1:]!=(60,7):
            raise ValueError(f'Unexpected {split} sequence shape: {data.shape}')
        split_lengths[split]=len(data)
        input_hashes[split]=sha256(path)
        if input_hashes[split]!=manifest['input_sha256'][split]:
            raise ValueError(f'{split} sequences differ from original five-seed training manifest')
    vl=aligned_labels(args.validation_labels,split_lengths['validation'],args.protocol)
    tl=aligned_labels(args.test_labels,split_lengths['test'],args.protocol)
    if len(set(vl))!=2 or len(set(tl))!=2:
        raise ValueError('Both validation and test labels must contain both classes')
    label_hashes={'validation':sha256(args.validation_labels),'test':sha256(args.test_labels)}
    if label_hashes['validation']==label_hashes['test']:
        raise ValueError('Validation and test label files have identical hashes; investigate inputs')

    baseline=json.loads(args.baseline_json.read_text(encoding='utf-8'))
    if baseline.get('protocol')!=args.protocol or baseline.get('model')!='per_feature_training_median_reconstruction':
        raise ValueError('Baseline model or evaluation protocol mismatch')
    if baseline.get('inputs_sha256')!=input_hashes:
        raise ValueError('Baseline was generated on a different input sequence set')
    warnings=[]
    for split in ('validation','test'):
        if baseline.get(f'{split}_labels_sha256')!=label_hashes[split]:
            warnings.append(f'Baseline metadata label checksum mismatch: {split}. Verify baseline metrics provenance.')

    rows=[]
    details={}
    for seed in seeds:
        folder=args.runs/f'seed_{seed}'
        summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        if int(summary['seed'])!=seed:
            raise ValueError(f'Seed metadata mismatch for {folder}')
        if sha256(folder/'best.weights.h5')!=summary['best_checkpoint_sha256']:
            raise ValueError(f'Checkpoint sha256 changed for seed {seed}')
        v=score_array(folder/'validation_mae.npy',len(vl))
        t=score_array(folder/'test_mae.npy',len(tl))
        record=calibrate_and_evaluate(v,vl,t,tl)
        m=record['test_metrics']
        rows.append({'seed':seed,'threshold':record['selection']['threshold'],
                     'validation_balanced_accuracy':record['selection']['balanced_accuracy'],
                     'best_epoch':summary['best_epoch'],
                     **{metric:float(m[metric]) for metric in METRICS},
                     **{key:int(m[key]) for key in ('TP','TN','FP','FN')},
                     'checkpoint_sha256':summary['best_checkpoint_sha256']})
        details[str(seed)]={'selection':record['selection'],'test_metrics':m,
                     'validation_mae_sha256':sha256(folder/'validation_mae.npy'),
                     'test_mae_sha256':sha256(folder/'test_mae.npy')}
    stats=aggregate(rows)
    base_metrics=baseline['test_metrics']
    comparison={metric:{'median_baseline':float(base_metrics[metric]),
                        'lstm_mean':stats[metric]['mean'],
                        'mean_minus_median':stats[metric]['mean']-float(base_metrics[metric])} for metric in METRICS}
    report={'protocol':args.protocol,'n_test':len(tl),'n_validation':len(vl),
            'test_proxy_positive':int(tl.sum()),'seeds':seeds,
            'aggregate':stats,'comparison_to_training_median':comparison,
            'input_hashes':input_hashes,'label_hashes':label_hashes,
            'warnings':warnings,
            'interpretation_note':'Five-seed SD is initialization variability, not a temporally independent confidence interval; no inference of causal or trading utility.',
            'per_seed':details}
    args.output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output/'lstm_per_seed_metrics.csv',index=False)
    (args.output/'comparison_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(pd.DataFrame(rows)[['seed','best_epoch',*METRICS]].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nMean +/- sample SD across seeds versus median baseline:')
    for metric in METRICS:
        print(f"{metric:18s} LSTM {stats[metric]['mean']:.4f} +/- {stats[metric]['sample_sd']:.4f} | median {base_metrics[metric]:.4f}")
    for warning in warnings:
        print('PROVENANCE WARNING:',warning)
    print('\nSaved:',args.output)

if __name__=='__main__':
    main()
