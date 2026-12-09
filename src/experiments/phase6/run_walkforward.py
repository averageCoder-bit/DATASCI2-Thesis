"""Phase 6F: independently train and evaluate direct LSTM MAE vs median in each fold.

Supports restarting after an interruption without overwriting COMPLETE training runs.
Partially written seed runs fail closed; rename/move the specific incomplete run.
The test partition is never used for fit, early stopping, or decision calibration.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

from .median_baseline import aligned_labels
from .shared_threshold import calibrate_and_evaluate
from .prepare_walkforward import sha256

METRICS = ('precision','recall','f1','balanced_accuracy','roc_auc','average_precision')
SPLITS = ('train','validation','test')


def parse_seeds(value: str) -> list[int]:
    try:
        seeds=[int(v.strip()) for v in value.split(',')]
    except ValueError as exc:
        raise ValueError('Seeds must be comma-separated integers') from exc
    if not seeds or len(seeds)!=len(set(seeds)) or any(s<0 for s in seeds):
        raise ValueError('Seeds must be distinct nonnegative integers')
    return seeds


def parse_folds(value: str) -> list[int]:
    if value.lower()=='all':
        return list(range(1,6))
    try:
        values=[int(v.strip()) for v in value.split(',')]
    except ValueError as exc:
        raise ValueError('Folds must be all or comma-separated numbers 1..5') from exc
    if not values or len(set(values))!=len(values) or any(not 1<=i<=5 for i in values):
        raise ValueError('Folds must be distinct integers from 1 to 5')
    return sorted(values)


def load_json(path:Path)->dict:
    return json.loads(path.read_text(encoding='utf-8'))


def run_module(module: str, arguments: list[str]) -> None:
    cmd=[sys.executable,'-m',module,*arguments]
    print('RUN:', ' '.join(cmd),flush=True)
    subprocess.run(cmd,check=True)


def complete_training(training_dir: Path, seed: int, parts: dict, params: dict) -> bool:
    if not training_dir.exists():
        return False
    source=training_dir/'run_manifest.json'
    final=training_dir/'all_seeds_summary.json'
    model=training_dir/f'seed_{seed}'
    required=[source,final,model/'summary.json',model/'history.json',model/'best.weights.h5',
              *(model/f'{s}_mae.npy' for s in SPLITS)]
    if not all(p.is_file() for p in required):
        raise RuntimeError(f'Interrupted run: {training_dir}. Move the incomplete folder to a backup location before rerunning this seed.')
    manifest=load_json(source)
    if manifest.get('seeds')!=[seed]:
        raise ValueError(f'{training_dir}: seed mismatch')
    hyper=manifest.get('hyperparameters',{})
    if (hyper.get('max_epochs')!=params['epochs'] or hyper.get('early_stopping_patience')!=params['patience']
            or hyper.get('batch_size')!=params['batch_size']):
        raise ValueError(f'{training_dir}: training hyperparameters differ')
    if manifest.get('input_sha256')!={s:parts[s]['sequence_sha256'] for s in SPLITS}:
        raise ValueError(f'{training_dir}: fold data differs from saved training')
    summary=load_json(model/'summary.json')
    all_seeds=load_json(final)
    if (summary['seed']!=seed or len(all_seeds)!=1 or all_seeds[0]!=summary
            or sha256(model/'best.weights.h5')!=summary['best_checkpoint_sha256']):
        raise ValueError(f'{training_dir}: model provenance mismatch')
    for s in SPLITS:
        arr=np.load(model/f'{s}_mae.npy',mmap_mode='r',allow_pickle=False)
        if arr.shape!=(parts[s]['sequences'],) or not np.isfinite(arr).all():
            raise ValueError(f'{training_dir}: invalid {s} reconstruction scores')
    return True


def prepare_run_config(output: Path, prepared: Path, params: dict, resume: bool)->None:
    existing=output/'run_config.json'
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f'Output is not empty: {output}. Use --resume for existing matching run.')
    if existing.exists():
        prior=load_json(existing)
        if prior!=params:
            raise ValueError('Existing configuration differs: do not mix folds or hyperparameters')
    elif output.exists() and any(output.iterdir()):
        raise ValueError('Cannot resume unrecognized nonempty directory')
    output.mkdir(parents=True,exist_ok=True)
    if not existing.exists():
        existing.write_text(json.dumps(params,indent=2),encoding='utf-8')


def run_one_fold(prepared:Path, output:Path, fold:int, seeds:list[int],params:dict) -> dict:
    ident=f'fold_{fold:02d}'
    source=prepared/ident
    folder=output/ident
    fold_manifest_path=source/'fold_manifest.json'
    info=load_json(fold_manifest_path)
    if info['fold']!=fold:
        raise ValueError('Fold ID/manifest mismatch')
    parts=info['parts']
    arrays={s:source/'sequences'/f'X_{s}.npy' for s in SPLITS}
    labels={s:source/'labels'/f'{s}_labels.csv' for s in SPLITS}
    for s in SPLITS:
        if sha256(arrays[s])!=parts[s]['sequence_sha256'] or sha256(labels[s])!=parts[s]['label_sha256']:
            raise ValueError(f'{ident}: source sequence or label changed')
    for s in ('validation','test'):
        y=aligned_labels(labels[s],parts[s]['sequences'],'last_causal3')
        if not np.array_equal(np.unique(y),[0,1]):
            raise ValueError(f'{ident}: {s} proxy labels must contain both 0 and 1')
    folder.mkdir(parents=True,exist_ok=True)
    baseline_dir=folder/'median'
    if baseline_dir.exists():
        median_path=baseline_dir/'metrics.json'
        if not median_path.is_file():
            raise RuntimeError(f'{ident}: incomplete baseline; move that folder to a backup before retry')
        baseline=load_json(median_path)
        if baseline['inputs_sha256']!={s:parts[s]['sequence_sha256'] for s in SPLITS}:
            raise ValueError(f'{ident}: baseline was computed with different input arrays')
        if any(baseline.get(f'{s}_labels_sha256')!=parts[s]['label_sha256'] for s in ('validation','test')):
            raise ValueError(f'{ident}: baseline labels do not match original fold')
    else:
        run_module('src.experiments.phase6.median_baseline',[
            *[item for s in SPLITS for item in (f'--{s}',str(arrays[s]))],
            '--validation-labels',str(labels['validation']), '--test-labels',str(labels['test']),
            '--protocol','last_causal3','--output',str(baseline_dir)])
        baseline=load_json(baseline_dir/'metrics.json')
    val_y=aligned_labels(labels['validation'],parts['validation']['sequences'],'last_causal3')
    test_y=aligned_labels(labels['test'],parts['test']['sequences'],'last_causal3')
    rows=[]
    for seed in seeds:
        training=folder/'trainings'/f'run_seed_{seed}'
        if not complete_training(training,seed,parts,params):
            training.parent.mkdir(parents=True,exist_ok=True)
            run_module('src.experiments.phase6.multiseed_train',[
                *[item for s in SPLITS for item in (f'--{s}',str(arrays[s]))],
                '--seeds',str(seed),'--epochs',str(params['epochs']),
                '--patience',str(params['patience']),'--batch-size',str(params['batch_size']),
                '--output',str(training)])
        # Verify even freshly completed files before evaluation.
        if not complete_training(training,seed,parts,params):
            raise RuntimeError('Run did not write complete artifacts')
        sub=training/f'seed_{seed}'
        val=np.load(sub/'validation_mae.npy',allow_pickle=False)
        test=np.load(sub/'test_mae.npy',allow_pickle=False)
        result=calibrate_and_evaluate(val,val_y,test,test_y)
        m=result['test_metrics']
        row={'fold':fold,'seed':seed,'n_test':len(test_y),'test_prevalence':float(test_y.mean()),
             'best_epoch':int(load_json(sub/'summary.json')['best_epoch']),
             'selection_threshold':float(result['selection']['threshold']),
             **{f'lstm_{key}':float(m[key]) for key in METRICS},
             **{f'median_{key}':float(baseline['test_metrics'][key]) for key in METRICS},
             **{f'delta_{key}':float(m[key]-baseline['test_metrics'][key]) for key in METRICS},
             'checkpoint_sha256':sha256(sub/'best.weights.h5')}
        rows.append(row)
    report={'phase':'6F','fold':fold,'protocol':'last_causal3',
        'fold_manifest_sha256':sha256(fold_manifest_path),'seeds':seeds,
        'baseline':baseline['test_metrics'],'per_seed':rows,
        'test_n':int(len(test_y)),'test_positive':int(test_y.sum()),
        'warnings':['One historical expanding fold; overlapping 60-step windows within each fold.',
                    'Proxy labels are heuristics, not externally annotated ground truth.']}
    (folder/'fold_evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (folder/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'{ident}: '+ ' '.join(f'seed{r["seed"]}: AUC {r["lstm_roc_auc"]:.4f} vs median {r["median_roc_auc"]:.4f}' for r in rows),flush=True)
    return report


def main()->None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--folds',default='all',help='all or 1,2,...,5')
    p.add_argument('--seeds',default='42',help='one or more comma-separated distinct seeds')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--resume',action='store_true',help='Skip verified completed seed runs, allowing more seeds')
    a=p.parse_args()
    seeds=parse_seeds(a.seeds); folds=parse_folds(a.folds)
    if min(a.epochs,a.patience,a.batch_size)<1:
        p.error('Epochs, patience and batch size must be positive')
    prepared=a.prepared.resolve(); output=a.output.resolve()
    design_path=prepared/'walkforward_design_manifest.json'
    design=load_json(design_path)
    if design.get('phase')!='6F' or len(design.get('folds',[]))!=5 or design.get('protocol')!='last_causal3':
        raise ValueError('Unrecognized or incomplete five-fold prepared design')
    if output==prepared or output in prepared.parents or prepared in output.parents:
        raise ValueError('Evaluation outputs must be separate from prepared dataset')
    params={'prepared_design_sha256':sha256(design_path),'epochs':a.epochs,'patience':a.patience,
            'batch_size':a.batch_size,'architecture':'same as phase6B: 128/32/.1, Adam 1e-3, MAE'}
    prepare_run_config(output,prepared,params,a.resume)
    for fold in folds:
        run_one_fold(prepared,output,fold,seeds,params)
    print('Finished requested folds; generate summary with report_walkforward.py',flush=True)

if __name__=='__main__':
    main()
