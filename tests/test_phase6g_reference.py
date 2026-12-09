from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import phase6j_reference_6g as s


def test_balanced_accuracy_cutoff():
    y=np.array([0,0,1,1],dtype=int)
    scores=np.array([0.,1.,2.,3.])
    r=s.choose_threshold(y,scores)
    assert r['threshold']==2.
    assert r['validation_balanced_accuracy']==1.
    assert r['candidate_count']==5


def test_all_negative_candidate():
    y=np.array([1,1,0,0]); scores=np.array([0.,0.2,0.8,1.])
    r=s.choose_threshold(y,scores)
    assert r['validation_balanced_accuracy']>=.5
    assert r['validation_predicted_positives']==len(y)  # BA ties choose smallest cutoff


def test_tie_prefers_smallest():
    y=np.array([0,1,0,1]); scores=np.array([0.,0.,1.,1.])
    r=s.choose_threshold(y,scores)
    assert r['threshold']==0.0


def test_score_evaluation():
    r=s.test_metrics(np.array([0,0,1,1]),np.array([0.,1.,2.,3.]),2.)
    assert (r['tp'],r['tn'],r['fp'],r['fn'])==(2,2,0,0)
    assert all(r[k]==1. for k in s.METRICS)


def test_bad_classes_rejected():
    with pytest.raises(s.AuditError): s.choose_threshold(np.array([1,1]),np.array([.2,.3]))
    with pytest.raises(s.AuditError): s.test_metrics(np.array([1,1]),np.array([.2,.3]),.25)


def test_nonfinite_rejected():
    with pytest.raises(s.AuditError): s.choose_threshold(np.array([0,1]),np.array([1.,float('nan')]))
    with pytest.raises(s.AuditError): s.test_metrics(np.array([0,1]),np.array([float('inf'),1.]),1.)


def test_array_validation(tmp_path):
    f=tmp_path/'mae.npy';np.save(f,[0.,.1,.2]);assert s.verify_array(f,3).shape==(3,)
    with pytest.raises(s.AuditError):s.verify_array(f,4)
    np.save(f,[-1.,.1,.2])
    with pytest.raises(s.AuditError):s.verify_array(f,3)


def test_label_validation(tmp_path):
    import pandas as pd
    f=tmp_path/'labels.csv'
    pd.DataFrame({'sequence_id':[0,1,2],s.PROTOCOL:[1,0,1],
                  'end_timestamp':pd.date_range('2024-01-01',periods=3,freq='5min',tz='UTC')}).to_csv(f,index=False)
    assert s.load_labels(f,3,2).tolist()==[1,0,1]
    with pytest.raises(s.AuditError): s.load_labels(f,3,1)


def test_realistic_gmm_input():
    rng=np.random.default_rng(5)
    train=np.r_[rng.normal(1,.2,150),rng.normal(3,.35,150)]
    val=np.array([1.,2.,3.,4.]);test=np.array([1.,2.5,3.1,4.])
    info,sv,st=s.fit_gmm(train,val,test,n_init=1)
    assert info['best_K'] in range(2,6)
    assert len(info['candidates'])==4
    assert np.isfinite(sv).all() and len(st)==4
    assert info['standardized_train_only'] is True


def test_zero_variance_fails():
    with pytest.raises(s.AuditError): s.fit_gmm(np.ones(50),np.ones(3),np.ones(3),n_init=1)


def test_raw_parity_guard():
    example={m:.7 for m in s.METRICS}
    prior={'lstm_'+m:.7 for m in s.METRICS}
    s.assert_raw_mae_parity(example,prior)
    prior['lstm_roc_auc']=.5
    with pytest.raises(s.AuditError):s.assert_raw_mae_parity(example,prior)


def test_fold_summary_seeds_are_not_independent():
    rows=[dict({'fold': f'fold_{i:02d}'}, **{'delta_'+m:float(i) for m in s.METRICS}, **{'raw_'+m:float(i) for m in s.METRICS}, **{'gmm_'+m:float(i) for m in s.METRICS})
          for i in [1,2,3,4,5]]
    res=s.build_summary(rows,[1,2,3,4,5],[42],{'source_sha256':'f'*64})
    assert res['summary']['balanced_accuracy']['mean_fold_delta']==3.
    assert res['status']=='partial_experimental_run'


def test_end_to_end_artifact_loading_and_gmm(tmp_path):
    import pandas as pd
    rng=np.random.default_rng(59)
    prepared=tmp_path/'prepared'; runs=tmp_path/'runs'; out=tmp_path/'results'
    base=prepared/'fold_01'; sub=runs/'fold_01'/'trainings'/'run_seed_42'/'seed_42'
    (base/'sequences').mkdir(parents=True);(base/'labels').mkdir(parents=True);sub.mkdir(parents=True)
    counts={'train':400,'validation':36,'test':36}
    info={'fold':1,'fold_id':'fold_01','parts':{}}
    scores={}
    for split,n in counts.items():
        # Full, nonnegative MAE values with realistic shape and distribution.
        a=np.abs(rng.normal(.008,.002,n));scores[split]=a
        np.save(sub/f'{split}_mae.npy',a)
        p=base/'sequences'/f'X_{split}.npy'; np.save(p,rng.normal(size=(n,60,7)).astype('float32'))
        ys=(np.arange(n)%6==0).astype(int)
        lp=base/'labels'/f'{split}_labels.csv'
        pd.DataFrame({'sequence_id':np.arange(n),
                      'end_timestamp':pd.date_range('2024-01-01',periods=n,freq='5min',tz='UTC'),
                      s.PROTOCOL:ys}).to_csv(lp,index=False)
        info['parts'][split]={'sequences':n,'proxy_positive':int(ys.sum()),
              'sequence_sha256':s.digest(p),'label_sha256':s.digest(lp)}
    (base/'fold_manifest.json').write_text(__import__('json').dumps(info))
    design={'phase':'6F','protocol':s.PROTOCOL,'source_sha256':'f'*64,'folds':[info]}
    model_hash_src=sub/'best.weights.h5';model_hash_src.write_bytes(b'test-checkpoint')
    checkpoint_sha=s.digest(model_hash_src)
    (sub/'summary.json').write_text(__import__('json').dumps({'seed':42,'best_checkpoint_sha256':checkpoint_sha}))
    run_dir=sub.parent
    (run_dir/'run_manifest.json').write_text(__import__('json').dumps({'seeds':[42],
       'input_sha256':{split:info['parts'][split]['sequence_sha256'] for split in s.SPLITS}}))
    labels=s.load_labels(base/'labels'/'validation_labels.csv',36,6)
    test=s.load_labels(base/'labels'/'test_labels.csv',36,6)
    raw_t=s.choose_threshold(labels,scores['validation'])['threshold']
    raw=s.test_metrics(test,scores['test'],raw_t)
    (runs/'fold_01'/'fold_evaluation.json').write_text(__import__('json').dumps({
        'protocol':s.PROTOCOL,'fold':1,
        'per_seed':[{'seed':42,**{'lstm_'+m:raw[m] for m in s.METRICS}}]}))
    loaded=s.verify_fold(prepared,runs,design,1,[42])
    rows=s.analyze_fold(loaded,n_init=1,output=out)
    assert len(rows)==1
    result=s.load_json(out/'seed_42.json')
    assert result['raw_MAE']['test_metrics']['roc_auc']==raw['roc_auc']
    assert len(result['GMM']['recipe']['candidates'])==4
    assert (out/'seed_42_scores.npz').exists()
    # A changed training checkpoint should fail before fitting.
    model_hash_src.write_bytes(b'changed')
    with pytest.raises(s.AuditError, match='checkpoint SHA'):
        s.verify_fold(prepared,runs,design,1,[42])
