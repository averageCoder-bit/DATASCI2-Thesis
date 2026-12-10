#!/usr/bin/env python3
"""Paired, segment-aware moving-block bootstrap for frozen LGMMA-X Phase 6G/6J scores.

Read-only for the thesis repository; writes a NEW output directory only in --run.
Validation BA cutoffs from archived reports are applied unchanged to bootstrap test
samples. No model training, refitting, threshold reselection, or test tuning.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEEDS=(42,123,456,789,2026)
MODELS=('raw_mae','gmm_1d','gmm_7d')
PAIRS=(('gmm_1d','raw_mae'),('gmm_7d','gmm_1d'),('gmm_7d','raw_mae'))
METRICS=('roc_auc','balanced_accuracy')
BASE=Path('reproduction/phase6')

class IntegrityError(RuntimeError):
    pass

def require(condition: Any, message: str) -> None:
    if not condition: raise IntegrityError(message)

def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def read_json(path: Path) -> dict:
    require(path.is_file(),f'Missing required source: {path}')
    obj=json.loads(path.read_text(encoding='utf-8'))
    require(isinstance(obj,dict),f'Expected JSON object: {path}')
    return obj

def read_npz_array(path:Path,key:str,expected:int) -> np.ndarray:
    require(path.is_file(),f'Missing NPZ: {path}')
    with np.load(path,allow_pickle=False) as z:
        require(key in z, f'{path}: missing NPZ key {key}')
        arr=np.asarray(z[key],dtype=np.float64).copy()
    require(arr.ndim==1 and len(arr)==expected and np.isfinite(arr).all(),
            f'{path}:{key} invalid shape or nonfinite values')
    return arr

def metrics(y:np.ndarray,s:np.ndarray,threshold:float,indices:np.ndarray|None=None)->np.ndarray:
    if indices is not None:
        y=y[indices];s=s[indices]
    npos=int(y.sum());nneg=int(len(y)-npos)
    require(npos>0 and nneg>0,'Bootstrap sample lacks at least one proxy-positive or proxy-negative')
    pred=s>=threshold
    recall=float(np.count_nonzero(pred & (y==1))/npos)
    specificity=float(np.count_nonzero((~pred) & (y==0))/nneg)
    return np.array((float(roc_auc_score(y,s)),(recall+specificity)/2),dtype=np.float64)

def check_saved(actual:np.ndarray,record:dict,label:str)->None:
    for key,v in zip(METRICS,actual):
        require(key in record and math.isfinite(float(record[key])) and
                math.isclose(float(v),float(record[key]),rel_tol=0,abs_tol=2e-9),
                f'{label}: archived test metric {key} differs: recomputed={v} archived={record.get(key)}')

def segment_bounds(timestamp:pd.Series)->list[tuple[int,int]]:
    # A new run starts whenever consecutive final-candle timestamps differ by
    # anything other than 5 minutes. Never construct a bootstrap block across a gap.
    # Pandas >=3 often parses ISO8601 timestamps as datetime64[us, UTC].
    # DatetimeArray.asi8 then returns *microsecond* integers, not nanoseconds.
    # Always normalize the unit before comparing against a 5-minute ns delta.
    # Without this, every valid row is misclassified as a separate segment,
    # silently degenerating the moving-block bootstrap to iid resampling.
    t=timestamp.array.as_unit('ns').asi8
    require(len(t)>1,'Insufficient timestamps')
    dt=np.diff(t)
    require(np.all(dt>0),'Duplicate or unordered timestamps')
    boundaries=np.r_[0,np.flatnonzero(dt!=5*60*1_000_000_000)+1,len(t)]
    return [(int(a),int(b)) for a,b in zip(boundaries[:-1],boundaries[1:])]


def validate_block_geometry(fold:dict, block_lengths:list[int]|tuple[int,...])->dict:
    """Fail closed for nominal block sizes not supported by actual time continuity."""
    lengths=np.asarray([b-a for a,b in fold['segments']],dtype=np.int64)
    n=int(fold['n'])
    require(len(lengths)>0 and int(lengths.sum())==n,
            f"{fold['fold']}: timestamp segments do not partition the test set")
    mx=int(lengths.max())
    require(mx>=2 and len(lengths)<n,
            f"{fold['fold']}: all test sequences became one-point segments; check datetime units and real timestamp spacing")
    detail={'n_segments':int(len(lengths)),'max_segment':mx,
            'singleton_count':int(np.count_nonzero(lengths==1)),
            'segment_length_median':float(np.median(lengths)), 'block_support':{}}
    for b in block_lengths:
        eligible_mass=float(lengths[lengths>=b].sum()/n)
        eligible_starts=int(np.maximum(lengths-b+1,0).sum())
        detail['block_support'][str(b)]={'eligible_starts':eligible_starts,
                                       'fraction_observations_in_full_length_segments':eligible_mass}
        require(eligible_starts>0,
                f"{fold['fold']}: requested L={b} has no valid contiguous {b}-sequence block; "
                f"longest run={mx}. Choose supported block lengths or inspect real gaps.")
        # The sampler can draw shorter runs; reject experiments where a majority
        # of mass cannot support the advertised nominal block length.
        require(eligible_mass>=0.5,
                f"{fold['fold']}: requested L={b} would sample shortened blocks too often "
                f"(only {eligible_mass:.1%} of observations lie in >=L segments). "
                'Choose a smaller L and document sensitivity.')
    return detail

def load_fold(root:Path,fold:int,seeds:tuple[int,...],design:dict)->dict:
    fd=f'fold_{fold:02d}'
    f=design['folds'][fold-1]
    require(f['fold_id']==fd, f'{fd}: design fold identity mismatched')
    p=root/BASE/'walkforward_prepared_01'/fd/'labels'/'test_labels.csv'
    require(digest(p)==f['parts']['test']['label_sha256'],f'{p}: label SHA-256 mismatch')
    df=pd.read_csv(p)
    require({'last_causal3','end_timestamp','sequence_id'}.issubset(df.columns),f'{p}: wrong label schema')
    require(len(df)==int(f['parts']['test']['sequences']),f'{p}: test count mismatch')
    require(np.array_equal(df['sequence_id'].to_numpy(),np.arange(len(df))),f'{p}: wrong sequence order')
    y=df['last_causal3'].to_numpy()
    require(np.all(np.isin(y,[0,1])),f'{p}: nonbinary proxy labels')
    y=np.asarray(y,dtype=np.int8)
    require(int(y.sum())==int(f['parts']['test']['proxy_positive']),f'{p}: positive-count mismatch')
    time=pd.to_datetime(df['end_timestamp'],utc=True,errors='raise')
    require(not time.isna().any(),f'{p}: missing timestamps')
    seg=segment_bounds(time)
    scores={name:[] for name in MODELS}
    thresholds={name:[] for name in MODELS}
    file_hashes={str(p.relative_to(root)):digest(p)}
    for seed in seeds:
        gp=root/BASE/'phase6g_gmm_25runs_01'/fd/f'seed_{seed}.json'
        sp=root/BASE/'phase6g_gmm_25runs_01'/fd/f'seed_{seed}_scores.npz'
        jp=root/BASE/'phase6j_7d_25runs_01'/fd/f'seed_{seed}.json'
        npz=root/BASE/'phase6j_7d_25runs_01'/fd/f'seed_{seed}_7d_scores.npz'
        g=read_json(gp);j=read_json(jp)
        require(g.get('phase')=='6G' and j.get('phase')=='6J' and
                g.get('protocol')=='last_causal3' and j.get('protocol')=='last_causal3' and
                g.get('fold')==fd and j.get('fold')==fd and
                int(g.get('seed',-1))==seed and int(j.get('seed',-1))==seed,
                f'{fd}/seed_{seed}: source identity/protocol mismatch')
        # Phase 6G's score_archive_sha256 identifies the NPZ score archive.
        # Phase 6J's scalar_source_sha256 instead identifies Phase 6G's JSON
        # run report (check_scalar_reference returns the JSON path, not NPZ).
        # Validate each against the file it actually fingerprints.
        require(digest(sp)==g['score_archive_sha256'],
                f'{fd}/seed_{seed}: Phase 6G 1D score NPZ SHA mismatch')
        require(digest(gp)==j['scalar_source_sha256'],
                f'{fd}/seed_{seed}: Phase 6J scalar-source JSON SHA mismatch')
        require(digest(npz)==j['artifacts_sha256'][npz.name],
                f'{fd}/seed_{seed}: 7D GMM score SHA mismatch')
        data={
            'raw_mae':(sp,'test_raw_MAE',g['raw_MAE']['threshold_selection'],g['raw_MAE']['test_metrics']),
            'gmm_1d':(sp,'test_gmm_nll',g['GMM']['threshold_selection'],g['GMM']['test_metrics']),
            'gmm_7d':(npz,'test_7d_nll',j['vector_7d']['selection'],j['vector_7d']['test_metrics']),
        }
        for name,(source,key,selection,record) in data.items():
            require('threshold' in selection and np.isfinite(float(selection['threshold'])),
                    f'{fd}/seed_{seed}/{name}: no finite frozen validation threshold')
            score=read_npz_array(source,key,len(y))
            threshold=float(selection['threshold'])
            point=metrics(y,score,threshold)
            check_saved(point,record,f'{fd}/seed_{seed}/{name}')
            scores[name].append(score)
            thresholds[name].append(threshold)
        for pp in (gp,sp,jp,npz):file_hashes[str(pp.relative_to(root))]=digest(pp)
    return {'fold':fd,'y':y,'scores':{m:np.stack(scores[m]) for m in MODELS},
            'thresholds':{m:np.asarray(thresholds[m]) for m in MODELS},
            'segments':seg,'file_hashes':file_hashes,
            'positive_rate':float(y.mean()), 'n':len(y)}

def sample_segment_aware_blocks(rng:np.random.Generator,segments:list[tuple[int,int]], n:int,block_len:int)->np.ndarray:
    """Sample paired non-circular contiguous blocks, never crossing a true gap.

    Select source segments length-weighted, then a uniform admissible start.
    If a segment is shorter than the requested block, take its whole span.
    Trim only the final assembled block to n observations.
    """
    lens=np.array([b-a for a,b in segments],dtype=np.float64)
    require(np.all(lens>0) and int(lens.sum())==n,'Segments do not partition fold exactly')
    cdf=np.cumsum(lens)/lens.sum()
    chunks=[];used=0
    while used<n:
        choice=int(np.searchsorted(cdf,rng.random(),side='right'))
        a,b=segments[choice]
        block=min(block_len,b-a)
        start=int(rng.integers(a,b-block+1)) if b-a>block else a
        take=min(block,n-used)
        chunks.append(np.arange(start,start+take,dtype=np.int32))
        used+=take
    return np.concatenate(chunks)

def evaluate_fold(fd:dict,idx:np.ndarray|None)->np.ndarray:
    y=fd['y']
    results=np.empty((len(MODELS),len(METRICS)),dtype=np.float64)
    for m,name in enumerate(MODELS):
        vals=[metrics(y,s,float(th),idx) for s,th in zip(fd['scores'][name],fd['thresholds'][name])]
        results[m]=np.mean(vals,axis=0)
    return results

def bootstrap(folds:list[dict],block_len:int,replicates:int,seed:int)->tuple[np.ndarray,np.ndarray,int]:
    rng=np.random.default_rng(seed)
    original=np.mean([evaluate_fold(fd,None) for fd in folds],axis=0)
    out=np.empty((replicates,len(MODELS),len(METRICS)),dtype=np.float64)
    total_redraw=0
    for b in range(replicates):
        fold_metrics=[]
        for fd in folds:
            for attempt in range(100):
                idx=sample_segment_aware_blocks(rng,fd['segments'],fd['n'],block_len)
                if 0 < int(fd['y'][idx].sum()) < len(idx):break
            else:raise IntegrityError(f"{fd['fold']}: too few proxy-positive/negative labels in bootstrap blocks")
            total_redraw+=attempt
            fold_metrics.append(evaluate_fold(fd,idx))
        out[b]=np.mean(fold_metrics,axis=0)
    return original,out,total_redraw

def write_csv(path:Path,rows:list[dict])->None:
    require(bool(rows),f'No CSV rows for {path}')
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def summaries(original:np.ndarray,samples:np.ndarray,block_len:int,replicates:int)->tuple[list[dict],list[dict]]:
    mod_rows=[];pair_rows=[]
    for i,m in enumerate(MODELS):
        for k,metric in enumerate(METRICS):
            ci=np.quantile(samples[:,i,k],[.025,.975])
            mod_rows.append(dict(block_length=block_len,n_bootstrap=replicates,model=m,metric=metric,
                                 point=float(original[i,k]),ci_2_5=float(ci[0]),ci_97_5=float(ci[1])))
    for a,b in PAIRS:
        ia=MODELS.index(a);ib=MODELS.index(b)
        for k,metric in enumerate(METRICS):
            delta=float(original[ia,k]-original[ib,k]); dif=samples[:,ia,k]-samples[:,ib,k]
            ci=np.quantile(dif,[.025,.975])
            pair_rows.append(dict(block_length=block_len,n_bootstrap=replicates,comparison=f'{a}_minus_{b}',
                                  metric=metric,point_difference=delta,ci_2_5=float(ci[0]),ci_97_5=float(ci[1]),
                                  interval_note='Descriptive interval; no confirmatory rejection decision'))
    return mod_rows,pair_rows

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('.'))
    ap.add_argument('--folds',type=int,nargs='+',default=[1,2,3,4,5])
    ap.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    ap.add_argument('--blocks',type=int,nargs='+',default=[60,120,240])
    ap.add_argument('--replicates',type=int,default=1000)
    ap.add_argument('--random-seed',type=int,default=20261209)
    ap.add_argument('--out',type=Path)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--run',action='store_true')
    args=ap.parse_args(argv)
    require(args.folds and len(set(args.folds))==len(args.folds) and set(args.folds).issubset(range(1,6)),
            'Select unique folds in 1..5')
    require(args.seeds and len(set(args.seeds))==len(args.seeds) and set(args.seeds).issubset(SEEDS),
            'Select distinct documented neural seeds')
    require(args.blocks and len(set(args.blocks))==len(args.blocks) and all(x>=2 for x in args.blocks),
            'Block lengths must be unique integers >=2')
    require(args.replicates>=20,'Use at least 20 bootstrap replicates (1000+ recommended)')
    root=args.root.resolve()
    design_path=root/BASE/'walkforward_prepared_01'/'walkforward_design_manifest.json'
    design=read_json(design_path)
    require(design.get('protocol')=='last_causal3' and len(design.get('folds',[]))==5,
            'Unexpected protocol or design: expected five last_causal3 folds')
    folds=[]
    for f in args.folds:
        item=load_fold(root,f,tuple(args.seeds),design)
        folds.append(item)
        print(f"PASS {item['fold']} n={item['n']} positive={item['positive_rate']:.4%} "
              f"segments={len(item['segments'])} neural_seeds={len(args.seeds)}; 3 scores × 2 metrics match frozen records",flush=True)
    geometry=[]
    for fd in folds:
        info=validate_block_geometry(fd,args.blocks)
        geometry.append({'fold':fd['fold'], **info})
        print(f"GEOMETRY {fd['fold']} segments={info['n_segments']} "
              f"max_run={info['max_segment']} singletons={info['singleton_count']} "
              f"full_block_mass=" + ','.join(f"L{b}:{info['block_support'][str(b)]['fraction_observations_in_full_length_segments']:.1%}" for b in args.blocks), flush=True)
    original=np.mean([evaluate_fold(fd,None) for fd in folds],axis=0)
    print('ARCHIVED SCORE/THRESHOLD/METRIC PREFLIGHT PASS',flush=True)
    for name,row in zip(MODELS,original):
        print(f'  {name:<9} ROC-AUC={row[0]*100:.6f}% BA={row[1]*100:.6f}%',flush=True)
    if args.preflight:
        print('PREFLIGHT ONLY: no bootstrap run; no outputs written')
        return 0
    require(args.out is not None,'--run requires --out pointing to a NEW output directory')
    out=args.out.resolve()
    require(not out.exists(),'Refusing to overwrite existing output directory: '+str(out))
    require(not str(out).startswith(str((root/BASE).resolve())+os.sep) and out != root,
            'Write bootstrap results outside frozen reproduction/phase6 and repository root')
    out.mkdir(parents=True,exist_ok=False)
    (out/'INCOMPLETE_RUN.txt').write_text('Not yet complete; do not cite these results.\n',encoding='utf-8')
    meta={'method':'paired_segment_aware_non_circular_moving_block_bootstrap',
          'protocol':'last_causal3','test_thresholds':'frozen_validation_balanced_accuracy',
          'primary_metrics':list(METRICS),'model_scoring':list(MODELS),
          'comparisons':[f'{a}_minus_{b}' for a,b in PAIRS],
          'aggregation':'mean_seed_within_fold_then_equal_mean_folds',
          'uncertainty_scope':'conditional_on_frozen_trained_models_and_observed_historical_fold_periods',
          'interval':'percentile_95_percent','replicates':args.replicates,
          'block_lengths':args.blocks,'random_seed':args.random_seed,
          'folds':args.folds,'seeds':args.seeds,
          'fold_metadata':[{k:v for k,v in fd.items() if k in ('fold','n','positive_rate')}|
                           info for fd,info in zip(folds,geometry)],
          'source_sha256':{str(design_path.relative_to(root)):digest(design_path)}|
                         {p:h for fd in folds for p,h in fd['file_hashes'].items()},
          'interpretation':'Descriptive paired bootstrap uncertainty, not prospective causal or independent-market confidence. No p-value/rejection claims.',
          'limitations':['All sequences overlap within contiguous segments; finite blocks approximate dependence.',
                         'Fold training periods overlap and folds come from one historical series.',
                         'Seeds condition on frozen models; new training uncertainty is not resampled.',
                         'No external event labels; proxy labels overlap model features.',
                         'The 7D ablation is exploratory and inspected after 1D results.',
                         'Block lengths are sensitivity analyses, not inferred optimal choices.']}
    all_models=[];all_diffs=[];per_fold=[];repl={}
    for fd in folds:
        point=evaluate_fold(fd,None)
        for m,name in enumerate(MODELS):
            per_fold.append({'fold':fd['fold'],'model':name,'n_test':fd['n'],
                             'proxy_prevalence':fd['positive_rate'],'n_seeds':len(args.seeds),
                             'roc_auc':point[m,0],'balanced_accuracy':point[m,1]})
    for block in args.blocks:
        print(f'BOOTSTRAP block_length={block} replicates={args.replicates}',flush=True)
        point,reps,redraw=bootstrap(folds,block,args.replicates,args.random_seed+block)
        mod,diffs=summaries(point,reps,block,args.replicates)
        all_models.extend(mod);all_diffs.extend(diffs)
        repl[f'block_{block}']=reps
        meta.setdefault('redraw_counts',{})[str(block)]=redraw
    write_csv(out/'per_fold_points.csv',per_fold)
    write_csv(out/'model_confidence_intervals.csv',all_models)
    write_csv(out/'paired_difference_confidence_intervals.csv',all_diffs)
    np.savez_compressed(out/'bootstrap_replicates.npz',**repl)
    (out/'bootstrap_manifest.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (out/'INCOMPLETE_RUN.txt').unlink()
    print(f'COMPLETE: conditional paired block-bootstrap analysis at {out}',flush=True)
    for row in all_diffs:
        print(f"  L={row['block_length']} {row['comparison']} {row['metric']} "
              f"delta={100*row['point_difference']:+.4f}pp 95% CI=[{100*row['ci_2_5']:+.4f},{100*row['ci_97_5']:+.4f}]pp")
    return 0

if __name__=='__main__':
    try: raise SystemExit(main())
    except (IntegrityError,KeyError,ValueError,FileNotFoundError) as exc:
        raise SystemExit(f'BLOCKED: {exc}')
