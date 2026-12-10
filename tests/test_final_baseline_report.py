from __future__ import annotations
import json
from pathlib import Path
import shutil
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from final_baseline_report import load_phase6i, load_phase6j, main, AuditError, METRICS

HERE=Path(__file__).parent
SRC=HERE/'fixtures'/'phase6i'


def copy_p6i(tmp_path):
    p=tmp_path/'phase6i'
    shutil.copytree(SRC,p)
    return p


def synthetic_6j(tmp_path,fold):
    p=tmp_path/'phase6j';p.mkdir()
    rows=[]
    for f in sorted(fold.fold.unique()):
        row={'fold':f,'n_seeds':5}
        for m in METRICS:
            raw=float(fold[(fold.fold==f)&(fold.model=='lstm_mae')][f'test_{m}'].iloc[0])
            one=float(fold[(fold.fold==f)&(fold.model=='lstm_gmm')][f'test_{m}'].iloc[0])
            seven=one-0.007 if m in ('roc_auc','average_precision') else one+0.001
            row[f'raw_{m}']=raw
            row[f'1d_{m}']=one
            row[f'7d_{m}']=seven
            row[f'delta_7d_minus_raw_{m}']=seven-raw
            row[f'delta_7d_minus_1d_{m}']=seven-one
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(p/'fold_mean_metrics.csv',index=False)
    out={'phase':'6J','status':'COMPLETE_25_RUN','protocol':'last_causal3',
        'n_seed_fold_pairs':25,'n_folds':5,'n_seeds_per_fold':5,
        'threshold_selection':'validation_balanced_accuracy_only',
        'primary_test_metrics':['roc_auc','balanced_accuracy'],
        'selected_7d_K_counts':{'10':23,'9':2},'overall_fold_macro':{}}
    for m in METRICS:
        a=df[f'raw_{m}']; b=df[f'1d_{m}']; c=df[f'7d_{m}']
        out['overall_fold_macro'][m]={
            'raw_mean':a.mean(),'scalar_1d_mean':b.mean(),'vector_7d_mean':c.mean(),
            'delta_7d_minus_1d_mean':(c-b).mean(),
            'delta_7d_minus_raw_mean':(c-a).mean(),
            'folds_7d_beats_1d':int((c>b).sum()),
            'folds_7d_beats_raw':int((c>a).sum())}
    (p/'phase6j_summary.json').write_text(json.dumps(out))
    return p


def test_valid_phase6i():
    allm, fold, _=load_phase6i(SRC)
    assert len(allm)==7 and len(fold)==35
    assert allm.iloc[0]['model']=='one_class_svm'
    assert abs(float(allm.iloc[0].test_roc_auc)-0.8507199035906176)<1e-12


def test_bad_threshold_selection_stops(tmp_path):
    p=copy_p6i(tmp_path)
    x=pd.read_csv(p/'per_run_validation_and_test_metrics.csv')
    x.loc[0,'selection_rule']='maximize_validation_F1'
    x.to_csv(p/'per_run_validation_and_test_metrics.csv',index=False)
    with pytest.raises(AuditError,match='threshold selection'):
        load_phase6i(p)


def test_confusion_tampering_stops(tmp_path):
    p=copy_p6i(tmp_path)
    x=pd.read_csv(p/'per_run_validation_and_test_metrics.csv')
    x.loc[0,'test_tp']=int(x.loc[0,'test_tp'])+1
    x.to_csv(p/'per_run_validation_and_test_metrics.csv',index=False)
    with pytest.raises(AuditError):load_phase6i(p)


def test_duplicate_row_stops(tmp_path):
    p=copy_p6i(tmp_path)
    x=pd.read_csv(p/'per_run_validation_and_test_metrics.csv')
    x=pd.concat([x,x.iloc[:1]],ignore_index=True)
    x.to_csv(p/'per_run_validation_and_test_metrics.csv',index=False)
    with pytest.raises(AuditError,match='75'):load_phase6i(p)


def test_synthetic_7d_schema_and_report(tmp_path):
    p6i=copy_p6i(tmp_path)
    _,fold,_=load_phase6i(p6i)
    p6j=synthetic_6j(tmp_path,fold)
    df7,ablation,_,meta=load_phase6j(p6j,fold)
    assert len(df7)==5
    assert abs(float(ablation.test_roc_auc.iloc[0])-float(fold[fold.model=='lstm_gmm'].test_roc_auc.mean())+0.007)<1e-12
    output=tmp_path/'final_output'
    assert main(['--root',str(tmp_path),'--phase6i',str(p6i),'--phase6j',str(p6j),'--out',str(output)])==0
    for f in ('FINAL_BASELINE_EVALUATION.md','seven_model_primary_and_secondary_metrics.csv',
              'gmm_1d_7d_fold_ablation.csv','seven_models_plus_7d_ablation.csv',
              'primary_roc_auc.png','primary_balanced_accuracy.png','fold_proxy_positive_rates.csv'):
        assert (output/f).is_file(),f
    with pytest.raises(AuditError,match='already exists'):
        main(['--root',str(tmp_path),'--phase6i',str(p6i),'--phase6j',str(p6j),'--out',str(output)])


def test_wrong_7d_summary_stops(tmp_path):
    p6i=copy_p6i(tmp_path)
    _,fold,_=load_phase6i(p6i)
    p6j=synthetic_6j(tmp_path,fold)
    path=p6j/'phase6j_summary.json'
    data=json.loads(path.read_text())
    data['overall_fold_macro']['roc_auc']['vector_7d_mean']+=0.1
    path.write_text(json.dumps(data))
    with pytest.raises(AuditError,match='overall'):
        load_phase6j(p6j,fold)
