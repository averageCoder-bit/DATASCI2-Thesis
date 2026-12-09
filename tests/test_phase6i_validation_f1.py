"""CPU-only Phase 6I regression / provenance / corruption tests."""
from pathlib import Path
import json
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import phase6i_validation_f1 as phase
import phase6i_fairness_v12_frozen as fair

REF=Path(__file__).resolve().parents[1]/'reference'


def sample():
    yv=np.array([0,0,0,0,1,1,1,1],dtype=np.int8)
    sv=np.array([.1,.2,.3,.8,.35,.4,.6,.7])
    yt=np.array([0,0,0,1,1,1],dtype=np.int8)
    st=np.array([.1,.9,.2,.4,.5,.8])
    cut=fair.select_balanced_accuracy_threshold(yv,sv)
    return yv,sv,yt,st,cut


def record(yv,sv,yt,st):
    selection=fair.select_balanced_accuracy_threshold(yv,sv)
    return {'threshold_selection':selection,'test_metrics':fair.evaluate(yt,st,selection['threshold'])}


def test_ba_selection_different_from_max_f1_on_valid():
    y=np.array([0,0,0,0,0,0,0,0,0,0,1,1],dtype=np.int8)
    s=np.array([.05,.10,.12,.15,.19,.2,.25,.3,.35,.4,.11,.32])
    selected=fair.select_balanced_accuracy_threshold(y,s)
    scores=np.unique(s)
    fs=[fair.evaluate(y,s,float(t))['f1'] for t in scores]
    assert selected['threshold'] in scores
    assert max(fs)>0
    # Validation F1 is computed but never used by the BA selector.
    assert phase.eval_pair(y,y,s,s,record(y,s,y,s),'synthetic')[0]['threshold']==selected['threshold']


def test_replayed_cutoff_and_confusion():
    yv,sv,yt,st,cut=sample()
    sel,v,t=phase.eval_pair(yv,yt,sv,st,record(yv,sv,yt,st),'test')
    assert sel==cut
    assert v['f1']==fair.evaluate(yv,sv,sel['threshold'])['f1']
    assert sum(t[k] for k in phase.COUNTS)==len(yt)


def test_threshold_tamper_refused():
    yv,sv,yt,st,_=sample()
    archive=record(yv,sv,yt,st)
    archive['threshold_selection']['threshold']+=0.03
    with pytest.raises(phase.AuditFailure,match='BA_threshold'):
        phase.eval_pair(yv,yt,sv,st,archive,'tampered')


def test_metrics_tamper_refused():
    yv,sv,yt,st,_=sample()
    archive=record(yv,sv,yt,st)
    archive['test_metrics']['fp']+=1
    with pytest.raises(phase.AuditFailure,match='confusion'):
        phase.eval_pair(yv,yt,sv,st,archive,'tampered')


def test_wrong_objective_refused():
    yv,sv,yt,st,_=sample()
    archive=record(yv,sv,yt,st)
    archive['threshold_selection']['selection_objective']='max_validation_F1'
    with pytest.raises(phase.AuditFailure,match='NOT validation BA'):
        phase.eval_pair(yv,yt,sv,st,archive,'wrong')


def test_wrong_tie_break_refused():
    yv,sv,yt,st,_=sample()
    archive=record(yv,sv,yt,st)
    archive['threshold_selection']['tie_break']='largest_threshold'
    with pytest.raises(phase.AuditFailure,match='tie policy'):
        phase.eval_pair(yv,yt,sv,st,archive,'wrong')


def test_median_frozen_validation_counts(tmp_path):
    manifest=json.loads((REF/'walkforward_design_manifest.json').read_text())
    archived=json.loads((REF/'fold_01_training_median.json').read_text())
    p=tmp_path/phase.PREFIX/'walkforward_runs_01'/'fold_01'/'median'/'metrics.json'
    p.parent.mkdir(parents=True)
    p.write_bytes((REF/'fold_01_original_median_metrics.json').read_bytes())
    y=np.r_[np.ones(309,dtype=np.int8),np.zeros(14444-309,dtype=np.int8)]
    row=phase.median_one(tmp_path,1,archived,manifest,{'validation':(y,None)})
    assert np.isclose(row['validation_f1'],0.09062621548035783)
    assert np.isclose(row['validation_balanced_accuracy'],0.7143059929505473)
    assert row['validation_roc_auc'] is None
    assert row['test_f1']==pytest.approx(0.1653052261747914)


def test_median_sha_tamper_refused(tmp_path):
    manifest=json.loads((REF/'walkforward_design_manifest.json').read_text())
    archived=json.loads((REF/'fold_01_training_median.json').read_text())
    d=json.loads((REF/'fold_01_original_median_metrics.json').read_text())
    d['inputs_sha256']['train']='0'*64
    p=tmp_path/phase.PREFIX/'walkforward_runs_01'/'fold_01'/'median'/'metrics.json'
    p.parent.mkdir(parents=True);p.write_text(json.dumps(d))
    y=np.r_[np.ones(309,dtype=np.int8),np.zeros(14135,dtype=np.int8)]
    with pytest.raises(phase.AuditFailure,match='input SHA mismatch'):
        phase.median_one(tmp_path,1,archived,manifest,{'validation':(y,None)})


def test_fold_aggregation_one_seed():
    yv,sv,yt,st,sel=sample()
    v=fair.evaluate(yv,sv,sel['threshold']);t=fair.evaluate(yt,st,sel['threshold'])
    rows=[phase.as_row(f,'training_median',None,sel,v,t,'synthetic') for f in (1,2,3,4,5)]
    fold,summary,winners=phase.summarize(rows,list(phase.FOLDS),list(phase.SEEDS),['training_median'])
    assert len(fold)==5 and len(summary)==1 and len(winners)==5
    assert summary[0]['mean_validation_F1']==pytest.approx(v['f1'])
    assert summary[0]['mean_test_F1']==pytest.approx(t['f1'])


def test_fold_aggregation_average_seeds_before_folds():
    yv,sv,yt,st,sel=sample()
    v=fair.evaluate(yv,sv,sel['threshold']);t=fair.evaluate(yt,st,sel['threshold'])
    rows=[phase.as_row(f,'lstm_gmm',seed,sel,v,t,'synthetic') for f in (1,2,3,4,5) for seed in phase.SEEDS]
    fold,summary,winners=phase.summarize(rows,list(phase.FOLDS),list(phase.SEEDS),['lstm_gmm'])
    assert len(fold)==5 and all(x['n_seed_replicates']==5 for x in fold)
    assert summary[0]['mean_validation_F1']==pytest.approx(v['f1'])
    assert len(winners)==5


def test_markdown_says_ba_selection():
    mock={'model':'lstm_gmm','mean_validation_F1':.4,'mean_test_F1':.3,
          'mean_test_balanced_accuracy':.7,'mean_test_roc_auc':.8,'mean_test_average_precision':.3}
    s=phase.make_markdown([mock],[],False)
    assert 'validation Balanced Accuracy' in s
    assert 'Validation F1 is NOT used' in s
    assert 'PARTIAL' in s


def test_preflight_manifest_reference():
    manifest=json.loads((REF/'walkforward_design_manifest.json').read_text())
    fair.manifest_check(manifest)
    assert manifest['protocol']=='last_causal3'


def test_duplicate_fold_selection_guard():
    with pytest.raises(phase.AuditFailure,match='unique chronological folds'):
        phase.cli(['--folds','1','1','--preflight'])


def test_unrecognized_seed_guard():
    with pytest.raises(phase.AuditFailure,match='pre-existing neural seeds'):
        phase.cli(['--seeds','999','--preflight'])
