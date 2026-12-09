"""Aggregate Phase 6F fold metrics without treating overlapping windows/seeds as independent.

One fold-level delta per model metric: mean difference across seeds in that fold.
Then compute descriptive mean and sample SD across chronological test folds.
No significance test is calculated from five dependent market regimes.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from .prepare_walkforward import sha256
from .run_walkforward import METRICS, load_json, parse_folds


def summarize(fold_reports:list[dict]) -> dict:
    if not fold_reports:
        raise ValueError('At least one fold report required')
    fold_ids=[int(r['fold']) for r in fold_reports]
    if fold_ids!=sorted(set(fold_ids)):
        raise ValueError('Fold reports must be sorted, distinct')
    rows=[]
    for r in fold_reports:
        seedrows=r.get('per_seed',[])
        if not seedrows:
            raise ValueError('Fold missing seed metrics')
        if [x['seed'] for x in seedrows]!=r['seeds']:
            raise ValueError('Seed list mismatch within fold')
        metrics={'fold':r['fold'],'test_n':r['test_n'],
                 'proxy_prevalence':r['test_positive']/r['test_n'],
                 'n_seeds':len(seedrows)}
        for m in METRICS:
            metrics[f'lstm_{m}']=float(np.mean([x[f'lstm_{m}'] for x in seedrows]))
            metrics[f'median_{m}']=float(r['baseline'][m])
            metrics[f'delta_{m}']=float(np.mean([x[f'delta_{m}'] for x in seedrows]))
            if not np.isclose(metrics[f'lstm_{m}']-metrics[f'median_{m}'],metrics[f'delta_{m}'],atol=1e-10):
                raise ValueError(f'Inconsistent {m} contrast in fold {r["fold"]}')
        rows.append(metrics)
    aggregated={}
    for m in METRICS:
        values=[r[f'delta_{m}'] for r in rows]
        aggregated[m]={
            'mean_fold_delta':float(np.mean(values)),
            'sample_sd_across_folds':float(np.std(values,ddof=1)) if len(values)>1 else None,
            'folds_lstm_better':int(sum(v>0 for v in values)),
            'n_folds':len(values)}
    return {'phase':'6F','protocol':'last_causal3','n_folds':len(rows),
            'fold_summary':rows,'aggregate_fold_deltas':aggregated,
            'interpretation':'Descriptive fold deltas. Same market time series, overlapping windows, shared historical training data; not independent-sample confidence intervals.',
            'cautions':['No claims of trading utility or independently validated anomalies.',
                        'Any baseline/model choice after inspecting older held-out test metrics is exploratory.',
                        'Repeated folds and random seeds are not independent observations.',
                        'Original precomputed features must have been engineered without future lookahead.']}


def main()->None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',required=True,type=Path,help='Output root from run_walkforward')
    p.add_argument('--folds',default='all',help='all or 1,...,5; select completed folds')
    p.add_argument('--output',required=True,type=Path,help='New empty reporting directory')
    a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        p.error('New empty output directory required')
    ids=parse_folds(a.folds)
    source=a.runs.resolve()
    cfg=load_json(source/'run_config.json')
    reports=[]; hashes={}
    for fold in ids:
        path=source/f'fold_{fold:02d}'/'fold_evaluation.json'
        report=load_json(path)
        if report['fold']!=fold or report['protocol']!='last_causal3':
            raise ValueError('Unexpected fold report')
        reports.append(report); hashes[str(fold)]=sha256(path)
    summary=summarize(reports)
    summary['run_config']=cfg
    summary['input_fold_report_sha256']=hashes
    output=a.output.resolve();output.mkdir(parents=True,exist_ok=True)
    (output/'walkforward_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (output/'fold_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary['fold_summary'][0]));writer.writeheader();writer.writerows(summary['fold_summary'])
    print('WALK-FORWARD FOLD-LEVEL RESULTS')
    for r in summary['fold_summary']:
        print(f'Fold {r["fold"]}: n={r["test_n"]} prevalence={r["proxy_prevalence"]:.3f} '
              f'LSTM AUC={r["lstm_roc_auc"]:.4f} median AUC={r["median_roc_auc"]:.4f} '
              f'delta={r["delta_roc_auc"]:+.4f}')
    print('\nDESCRIPTIVE AVERAGE FOLD DELTAS')
    for metric,info in summary['aggregate_fold_deltas'].items():
        print(f'{metric:20} delta={info["mean_fold_delta"]:+.4f} '
              f'folds better={info["folds_lstm_better"]}/{info["n_folds"]}')
    print('Saved',output)

if __name__=='__main__':
    main()
