#!/usr/bin/env python3
"""Phase 7: audit and summarize already-frozen LGMMA-X seven-model evaluations.

READ ONLY for source artifacts. Never refits a model, optimizes a threshold,
or uses held-out test labels for model selection. Recomputes summary tables
from original Phase 6I per-run metrics and cross-checks Phase 6J 7D ablation.

Run from repository root:
  python final_baseline_report.py --out reproduction/phase7/final_baseline_metrics_01

Optional baseline-only mode (no Phase 6J file required):
  python final_baseline_report.py --baseline-only --out reproduction/phase7/baselines_only_01
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

BASELINES = ('zscore', 'training_median', 'isolation_forest', 'one_class_svm', 'arima_garch')
MODELS = (*BASELINES, 'lstm_mae', 'lstm_gmm')
METRICS = ('roc_auc', 'balanced_accuracy', 'average_precision', 'f1', 'precision', 'recall')
DISPLAY = {
    'zscore': 'Z-score', 'training_median': 'Training-median baseline',
    'isolation_forest': 'Isolation Forest', 'one_class_svm': 'One-Class SVM',
    'arima_garch': 'ARIMA–GARCH', 'lstm_mae': 'LSTM-AE (raw MAE)',
    'lstm_gmm': 'LSTM-AE + 1D GMM', 'lstm_gmm_7d': 'LSTM-AE + 7D GMM',
}
FOLDS = tuple(f'fold_{x:02d}' for x in range(1, 6))
SEEDS = {42, 123, 456, 789, 2026}
EXPECTED_COUNT = {m: (5 if m.startswith('lstm_') else 1) for m in MODELS}


class AuditError(RuntimeError):
    pass


def require(condition, message):
    if not bool(condition):
        raise AuditError(message)


def read_table(path: Path) -> pd.DataFrame:
    require(path.is_file(), f'Missing source CSV: {path}')
    return pd.read_csv(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def numerical_close(actual, expected, context, *, atol=1e-10):
    a, e = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.shape == e.shape, f'{context}: shapes differ {a.shape} vs {e.shape}')
    require(np.allclose(a, e, rtol=0, atol=atol, equal_nan=False),
            f'{context}: numerical mismatch (max abs delta {np.max(np.abs(a-e)):.8g})')


def verify_confusion_metrics(per: pd.DataFrame):
    for split in ('validation', 'test'):
        for k in ('tp', 'tn', 'fp', 'fn', 'f1', 'balanced_accuracy', 'precision', 'recall', 'roc_auc', 'average_precision'):
            require(f'{split}_{k}' in per.columns, f'Missing column {split}_{k}')
        for _, r in per.iterrows():
            p = r['model']; f = r['fold']; n = r['seed']
            tag = f'{f}/{p}/seed={n} {split}'
            tp, tn, fp, fn = [int(r[f'{split}_{k}']) for k in ('tp','tn','fp','fn')]
            require(min(tp, tn, fp, fn) >= 0, f'Negative confusion count: {tag}')
            require(tp + fn > 0 and tn + fp > 0, f'Single-class sample invalid BA: {tag}')
            pr = tp / (tp + fp) if tp + fp else 0.0
            re = tp / (tp + fn)
            f1 = 2 * pr * re / (pr + re) if pr + re else 0.0
            ba = 0.5 * (re + tn / (tn + fp))
            numerical_close([pr, re, f1, ba], [r[f'{split}_{x}'] for x in ('precision','recall','f1','balanced_accuracy')], tag, atol=1e-10)
            for name in ('roc_auc','average_precision'):
                v = float(r[f'{split}_{name}'])
                # Training median deliberately has missing validation ranking metrics in Phase 6I
                if np.isnan(v) and split == 'validation' and p == 'training_median':
                    continue
                require(np.isfinite(v) and 0 <= v <= 1, f'Invalid {split}_{name}: {tag}')
            require(int(r[f'{split}_n']) == tp + tn + fp + fn, f'Incorrect n: {tag}')
            require(int(r[f'{split}_positives']) == tp + fn, f'Incorrect positive count: {tag}')


def load_phase6i(folder: Path):
    files = {
        'per': folder / 'per_run_validation_and_test_metrics.csv',
        'fold': folder / 'fold_mean_validation_and_test_metrics.csv',
        'summary': folder / 'phase6i_summary.json',
        'seven': folder / 'seven_model_validation_F1_comparison.csv',
    }
    for p in files.values():
        require(p.is_file(), f'Missing Phase 6I source: {p}')
    status = json.loads(files['summary'].read_text(encoding='utf-8'))
    require(status.get('status') == 'completed_full', 'Phase 6I is not marked completed_full')
    require(status.get('protocol') == 'last_causal3', 'Wrong Phase 6I label protocol')
    require(status.get('threshold_selection') == 'maximize_validation_balanced_accuracy', 'Wrong selection rule')
    require(status.get('tie_policy') == 'smallest_exact_score_attaining_max_BA', 'Unexpected BA tie rule')
    require(set(status.get('models', [])) == set(MODELS), 'Unexpected model family list')
    require(status.get('folds') == [1, 2, 3, 4, 5], 'Unexpected historical folds')
    require(set(status.get('seeds', [])) == SEEDS, 'Unexpected random seeds')
    per, reported_fold, seven = [read_table(files[k]) for k in ('per','fold','seven')]
    require(len(per) == 75, f'Expected 75 Phase 6I records; found {len(per)}')
    require(len(reported_fold) == 35, f'Expected 35 fold means; found {len(reported_fold)}')
    require(len(seven) == 7, f'Expected seven model summaries; found {len(seven)}')
    require(set(per['fold']) == set(FOLDS), 'Unexpected folds in Phase 6I')
    require(set(per['model']) == set(MODELS), 'Unexpected models in Phase 6I')
    require(per['selection_rule'].eq('maximize_validation_BA').all(), 'Non-BA threshold selection detected')
    require(per['tie_rule'].eq('smallest_score_on_exact_BA_tie').all(), 'Inconsistent tie rule')
    require(per['validation_F1_role'].eq('assessed_only_not_threshold_optimized').all(), 'Validation F1 used as cutoff criterion')
    require(per['threshold'].notna().all(), 'Missing validation-selected threshold')
    verify_confusion_metrics(per)
    # Every model within one fold must be evaluated on identical validation/test labels.
    for split in ('validation','test'):
        for field in ('n','positives'):
            require(per.groupby('fold')[f'{split}_{field}'].nunique().eq(1).all(),
                    f'{split} {field} differs across models within a fold')
    duplicates = per.assign(
        seed_key=per['seed'].astype(object).fillna('classical')
    ).duplicated(['fold', 'model', 'seed_key'])
    require(not duplicates.any(), 'Duplicate Phase 6I fold/model/seed')
    for fold in FOLDS:
        for m in MODELS:
            rows = per[(per['fold']==fold) & (per['model']==m)]
            require(len(rows) == EXPECTED_COUNT[m], f'Invalid run count for {fold} {m}: {len(rows)}')
            if m.startswith('lstm_'):
                require(set(rows['seed'].astype(int)) == SEEDS, f'Invalid seeds for {fold}/{m}')
            else:
                require(rows['seed'].isna().all(), f'Classical baseline unexpectedly seeded: {fold}/{m}')
    # Recompute fold means before the overall mean; no pooling and no treating seeds as independent folds.
    agg = per.groupby(['fold','model'],as_index=False).agg(
        **{f'test_{m}':(f'test_{m}','mean') for m in METRICS},
        n_seed_replicates=('test_f1','size'))
    require(set(map(tuple,agg[['fold','model']].to_numpy()))==set(map(tuple,reported_fold[['fold','model']].to_numpy())), 'Fold/model coverage mismatch')
    joined=agg.merge(reported_fold,on=['fold','model'],suffixes=('_recomputed','_reported'),validate='one_to_one')
    for m in METRICS:
        numerical_close(joined[f'test_{m}_recomputed'],joined[f'test_{m}_reported'],f'Phase 6I fold {m}',atol=1e-11)
    numerical_close(joined['n_seed_replicates_recomputed'],joined['n_seed_replicates_reported'],'seed replicate counts')
    overall=agg.groupby('model',as_index=False)[[f'test_{m}' for m in METRICS]].mean()
    require(set(seven['model']) == set(MODELS),'Seven-model summary mismatch')
    merged=overall.merge(seven,on='model',validate='one_to_one')
    for m in METRICS:
        s=f'mean_test_{m.upper()}' if m=='f1' else f'mean_test_{m}'
        numerical_close(merged[f'test_{m}'],merged[s],f'Published Phase 6I seven-model {m}',atol=1e-11)
    overall['display_name']=overall['model'].map(DISPLAY)
    overall=overall.sort_values('test_roc_auc',ascending=False).reset_index(drop=True)
    return overall,agg,files


def load_phase6j(folder: Path, fold6i: pd.DataFrame):
    files={'fold':folder/'fold_mean_metrics.csv','summary':folder/'phase6j_summary.json'}
    for p in files.values():require(p.is_file(),f'Missing Phase 6J source: {p}')
    status=json.loads(files['summary'].read_text(encoding='utf-8'))
    require(status.get('status')=='COMPLETE_25_RUN','Phase 6J not complete')
    require(status.get('protocol')=='last_causal3','Phase 6J proxy protocol mismatch')
    require(status.get('threshold_selection')=='validation_balanced_accuracy_only','Phase 6J selection mismatch')
    require(status.get('n_seed_fold_pairs')==25 and status.get('n_folds')==5 and status.get('n_seeds_per_fold')==5,'Phase 6J coverage mismatch')
    require(set(status.get('primary_test_metrics',[]))=={'roc_auc','balanced_accuracy'},'Phase 6J metric roles unexpected')
    require(sum(int(v) for v in status.get('selected_7d_K_counts',{}).values()) == 25,'Phase 6J K counts incomplete')
    df=read_table(files['fold'])
    require(len(df)==5 and set(df['fold'])==set(FOLDS),'Phase 6J missing folds')
    require(df['n_seeds'].eq(5).all(),'Phase 6J missing seed(s)')
    for m in METRICS:
        for label in ('raw','1d','7d'):
            require(f'{label}_{m}' in df.columns,f'Phase 6J missing {label}_{m}')
        for delta,base in [('delta_7d_minus_raw','raw'),('delta_7d_minus_1d','1d')]:
            numerical_close(df[f'{delta}_{m}'],df[f'7d_{m}']-df[f'{base}_{m}'],f'Phase 6J delta {delta} {m}',atol=1e-11)
        for label,p6model in [('raw','lstm_mae'),('1d','lstm_gmm')]:
            src=fold6i[fold6i['model']==p6model][['fold',f'test_{m}']].rename(columns={f'test_{m}':'expected'})
            joined=df[['fold',f'{label}_{m}']].merge(src,on='fold',validate='one_to_one')
            numerical_close(joined[f'{label}_{m}'],joined['expected'],f'6I/6J parity: {label} {m}',atol=2e-6)
        doc=status['overall_fold_macro'][m]
        for label,key in [('raw','raw_mean'),('1d','scalar_1d_mean'),('7d','vector_7d_mean')]:
            numerical_close([df[f'{label}_{m}'].mean()],[doc[key]],f'Phase 6J overall {label} {m}',atol=1e-11)
        for label,base in [('1d','1d'),('raw','raw')]:
            d=df[f'7d_{m}']-df[f'{label}_{m}']
            numerical_close([d.mean()],[doc[f'delta_7d_minus_{base}_mean']],f'Phase 6J mean delta {label} {m}',atol=1e-11)
            require(int((d>0).sum())==int(doc[f'folds_7d_beats_{base}']),f'Phase 6J improvement count mismatch: {m}/{label}')
    row={'model':'lstm_gmm_7d','display_name':DISPLAY['lstm_gmm_7d']}
    row.update({f'test_{m}':float(df[f'7d_{m}'].mean()) for m in METRICS})
    return df,pd.DataFrame([row]),files,status


def md_table(df, headings, columns, percentage=True):
    lines=['| '+' | '.join(headings)+' |','| '+' | '.join(['---' if i==0 else '---:' for i in range(len(headings))])+' |']
    for _,r in df.iterrows():
        vals=[str(r[columns[0]])]
        for c in columns[1:]:
            v=r[c]
            vals.append(f'{v*100:.2f}%' if percentage else f'{v:.5f}')
        lines.append('| '+' | '.join(vals)+' |')
    return '\n'.join(lines)


def report_markdown(main: pd.DataFrame,fold: pd.DataFrame, prevalence: pd.DataFrame, source_hashes: dict, add7=None, df7=None,status7=None):
    lines=[
        '# LGMMA-X — Final primary-metric baseline comparison',
        '',
        '**Protocol:** `last_causal3`; five chronological expanding folds; BA-selected validation threshold for each model/run; unchanged threshold for held-out test.',
        '**Primary test metrics:** ROC-AUC (continuous-score ranking) and Balanced Accuracy (binary classification at frozen cutoff).',
        '**Aggregation:** average seeds within each fold first, then average the five fold means equally; do not pool folds or claim that 25 seeds are independent datasets.',
        '',
        '## Seven-model comparison (primary metrics first)',
        '',
        md_table(main,['Model','Test ROC-AUC','Test BA','Test AP','Test F1','Test Precision','Test Recall'],
                 ['display_name','test_roc_auc','test_balanced_accuracy','test_average_precision','test_f1','test_precision','test_recall']),
        '',
        '**Interpretation:** One-Class SVM leads both primary metrics; Z-score is close behind and leads F1. Higher primary metrics are not proof of independently verified market anomalies because the labels are price-derived proxies.',
        '',
        '## Model-specific threshold selection versus metric reporting',
        '',
        '- Fit each model on its chronological training partition only.',
        '- Select its cutoff by maximum **validation BA** (the archived tie rule selects the smallest tied anomaly score).',
        '- Freeze the cutoff before test. ROC-AUC is computed from **continuous test scores** and does not use that cutoff.',
        '- F1, precision, recall and BA are evaluated with the frozen cutoff; AP is computed from continuous test scores.',
        '- The script recomputes confusion-derived BA, F1, precision and recall from Phase 6I report counts and verifies reported ROC-AUC/AP values are in range; it does **not independently recompute ROC-AUC/AP from per-sequence scores**.',
        '',
        '## Per-fold proxy-positive prevalence',
        '',
        'Prevalence affects precision, F1 and average precision. Validation/test label counts are identical across the model configurations within each fold.',
        '',
        md_table(prevalence, ['Fold', 'Validation proxy-positive', 'Test proxy-positive'],
                 ['fold','validation_positive_rate','test_positive_rate']),
        '',
        '## Per-fold performance — the two primary metrics',
        '',
    ]
    piv=fold.pivot(index='fold',columns='model',values='test_roc_auc').reindex(columns=list(MODELS))
    for metric,label in [('roc_auc','ROC-AUC'),('balanced_accuracy','Balanced Accuracy')]:
        piv=fold.pivot(index='fold',columns='model',values=f'test_{metric}').reindex(index=FOLDS,columns=list(MODELS))
        lines.append('### '+label)
        lines.append('')
        lines.append(md_table(piv.reset_index().rename(columns={'fold':'Fold'}),['Fold']+[DISPLAY[m] for m in MODELS],['Fold']+list(MODELS)))
        lines.append('')
    if add7 is not None:
        compare=pd.concat([main[main.model.isin(['lstm_mae','lstm_gmm'])],add7],ignore_index=True).sort_values('test_roc_auc',ascending=False)
        lines.extend(['## Density-scoring ablation — supplementary, not an eighth independent baseline','',
            md_table(compare,['Configuration','Test ROC-AUC','Test BA','Test AP','Test F1'],
                     ['display_name','test_roc_auc','test_balanced_accuracy','test_average_precision','test_f1']),
            '',
            f"**7D model-selection boundary:** K=10 selected in {status7['selected_7d_K_counts'].get('10',0)}/25 runs. Report this as a limitation rather than optimizing K using test results.",
            '',
            '**Interpretation:** 7D GMM did not improve ROC-AUC over 1D GMM on any of the five folds; mean BA was essentially tied. This was a follow-up exploratory ablation after inspecting the 1D test results, not a pristine new held-out model-selection exercise.',
            '',
            '## 7D GMM: paired per-fold differences against 1D',
            '',
        ])
        rows=df7[['fold','delta_7d_minus_1d_roc_auc','delta_7d_minus_1d_balanced_accuracy']].copy()
        rows['delta_7d_minus_1d_roc_auc']*=100
        rows['delta_7d_minus_1d_balanced_accuracy']*=100
        lines.append(md_table(rows,['Fold','Δ ROC-AUC (percentage points)','Δ BA (percentage points)'],
                    ['fold','delta_7d_minus_1d_roc_auc','delta_7d_minus_1d_balanced_accuracy'],percentage=False))
        lines.extend(['',''])
    lines.extend(['## Limitations and manuscript use','',
        '- The labels are calculated from market features also used by the models (label circularity). The study compares agreement with proxy conditions rather than external market-event detection.',
        '- Folds use overlapping historical sequences; neither windows nor seed repetitions are IID samples. No significance claims or naive standard errors are calculated.',
        '- F1/AP are influenced by positive prevalence; report each fold’s positive rate alongside the main results.',
        '- Avoid replacing original experimental records. The original Exp04 is historical and not directly numerically comparable to `last_causal3` walk-forward experiments.',
        '- Model choice and title are research decisions; this report ranks existing frozen configurations only. Do not retrospectively assert that choosing 1D GMM based on test results was an independently held-out validation decision.',
        '',
        '## Source SHA-256 fingerprints',''
    ])
    for name,val in sorted(source_hashes.items()):lines.append(f'- `{name}`: `{val}`')
    lines.append('')
    return '\n'.join(lines)


def charts(data: pd.DataFrame, target: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric,name in (('roc_auc','ROC-AUC'),('balanced_accuracy','Balanced Accuracy')):
        df=data.sort_values(f'test_{metric}',ascending=True)
        fig,ax=plt.subplots(figsize=(10,5.5))
        vals=100*df[f'test_{metric}'].values
        ax.barh(df['display_name'],vals)
        ax.set_xlim(0,100)
        ax.set_xlabel(f'Mean held-out {name} (%)')
        ax.set_title(f'Five-fold walk-forward — {name}')
        for y,v in enumerate(vals):ax.text(min(v+1,96),y,f'{v:.2f}%',va='center',fontsize=9)
        fig.tight_layout()
        fig.savefig(target/f'primary_{metric}.png',dpi=180)
        plt.close(fig)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('.'),help='Repository root')
    ap.add_argument('--phase6i',type=Path,help='Override Phase 6I output directory')
    ap.add_argument('--phase6j',type=Path,help='Override Phase 6J output directory')
    ap.add_argument('--out',type=Path,required=True,help='New output directory (must not exist)')
    ap.add_argument('--baseline-only',action='store_true',help='Skip Phase 6J 7D ablation comparison')
    ap.add_argument('--preflight',action='store_true',help='Verify sources but write nothing')
    args=ap.parse_args(argv)
    root=args.root.expanduser().resolve()
    phase6i=(args.phase6i or root/'reproduction/phase6/phase6i_ba_threshold_f1_validation_01').resolve()
    phase6j=(args.phase6j or root/'reproduction/phase6/phase6j_7d_25runs_01').resolve()
    out=(args.out if args.out.is_absolute() else root/args.out).resolve()
    require(not out.exists(),f'Output directory already exists; refusing overwrite: {out}')
    main_table,fold,src=load_phase6i(phase6i)
    per=read_table(src['per'])
    prevalence=per.groupby('fold',as_index=False)[
        ['validation_n','validation_positives','test_n','test_positives']
    ].first().sort_values('fold')
    prevalence['validation_positive_rate']=prevalence['validation_positives']/prevalence['validation_n']
    prevalence['test_positive_rate']=prevalence['test_positives']/prevalence['test_n']
    add7=df7=status7=None
    if not args.baseline_only:
        df7,add7,src7,status7=load_phase6j(phase6j,fold)
        src.update({f'phase6j_{k}':v for k,v in src7.items()})
    fingerprints={str(p.relative_to(root)) if p.is_relative_to(root) else str(p):sha256(p) for p in src.values()}
    print('PHASE 7 BASELINE REPORT — source checks PASSED')
    print('Seven models, 5 chronological folds; validation BA threshold frozen; primary test ROC-AUC and BA')
    print(main_table[['display_name','test_roc_auc','test_balanced_accuracy']].to_string(index=False,float_format=lambda v:f'{v*100:.4f}%'))
    if add7 is not None:
        print('7D ablation: ROC-AUC',f'{float(add7.test_roc_auc.iloc[0])*100:.4f}%',
              'BA',f'{float(add7.test_balanced_accuracy.iloc[0])*100:.4f}%')
    if args.preflight:
        print('PREFLIGHT PASS: no outputs created');return 0
    out.mkdir(parents=True,exist_ok=False)
    main_table.to_csv(out/'seven_model_primary_and_secondary_metrics.csv',index=False,float_format='%.16g')
    fold.to_csv(out/'seven_model_fold_level_metrics.csv',index=False,float_format='%.16g')
    prevalence.to_csv(out/'fold_proxy_positive_rates.csv',index=False,float_format='%.16g')
    if df7 is not None:
        df7.to_csv(out/'gmm_1d_7d_fold_ablation.csv',index=False,float_format='%.16g')
        pd.concat([main_table,add7],ignore_index=True).to_csv(out/'seven_models_plus_7d_ablation.csv',index=False,float_format='%.16g')
    md=report_markdown(main_table,fold,prevalence,fingerprints,add7,df7,status7)
    (out/'FINAL_BASELINE_EVALUATION.md').write_text(md,encoding='utf-8')
    (out/'source_sha256.json').write_text(json.dumps(fingerprints,indent=2)+'\n',encoding='utf-8')
    charts(main_table,out)
    print('SAVED:',out)
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except AuditError as e:
        print(f'STOP — verification failed: {e}',file=sys.stderr)
        sys.exit(2)
