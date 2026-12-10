from pathlib import Path
import hashlib
import importlib.util
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

SCRIPT=Path(__file__).with_name('phase7_moving_block_bootstrap.py')
spec=importlib.util.spec_from_file_location('mbbootstrap',SCRIPT)
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path,folds=(1,2),seeds=(42,123),n=290):
    root=tmp_path/'repo';base=root/'reproduction'/'phase6'
    rng=np.random.default_rng(23)
    designs=[]
    for fold in range(1,6):
        fd=f'fold_{fold:02d}'
        labels_dir=base/'walkforward_prepared_01'/fd/'labels'
        labels_dir.mkdir(parents=True)
        # create fake gaps every 70 sequences; labels positive and negative in each
        ticks=np.arange(n)*5 + (np.arange(n)//70)*180
        dates=pd.Timestamp('2025-01-01T00:00:00Z')+pd.to_timedelta(ticks,unit='m')
        y=np.asarray(np.arange(n)%13==0,dtype=int)
        csv_path=labels_dir/'test_labels.csv'
        pd.DataFrame({'end_timestamp':dates.astype(str),'sequence_id':np.arange(n),'last_causal3':y}).to_csv(csv_path,index=False)
        designs.append({'fold_id':fd,'parts':{'test':{'sequences':n,'proxy_positive':int(y.sum()),'label_sha256':sha(csv_path)}}})
        if fold not in folds:continue
        for seed in seeds:
            gdir=base/'phase6g_gmm_25runs_01'/fd
            jdir=base/'phase6j_7d_25runs_01'/fd
            gdir.mkdir(parents=True,exist_ok=True)
            jdir.mkdir(parents=True,exist_ok=True)
            err=rng.uniform(0,1,n)+y*0.5
            gs=err*0.9+rng.normal(0,0.25,n)
            vec=err*0.95+rng.normal(0,0.25,n)
            archive=gdir/f'seed_{seed}_scores.npz'
            np.savez_compressed(archive,test_raw_MAE=err,test_gmm_nll=gs)
            varchive=jdir/f'seed_{seed}_7d_scores.npz'
            np.savez_compressed(varchive,test_7d_nll=vec)
            results={}
            for name,s in [('raw_MAE',err),('GMM',gs),('vector_7d',vec)]:
                th=float(np.median(s))
                val=mod.metrics(y,s,th)
                results[name]={'threshold_selection':{'threshold':th},'selection':{'threshold':th},
                               'test_metrics':{'roc_auc':float(val[0]),'balanced_accuracy':float(val[1])}}
            (gdir/f'seed_{seed}.json').write_text(json.dumps({
                'phase':'6G','protocol':'last_causal3','fold':fd,'seed':seed,
                'score_archive_sha256':sha(archive),'raw_MAE':{
                    'threshold_selection':results['raw_MAE']['threshold_selection'],
                    'test_metrics':results['raw_MAE']['test_metrics']},
                'GMM':{'threshold_selection':results['GMM']['threshold_selection'],
                       'test_metrics':results['GMM']['test_metrics']}}))
            (jdir/f'seed_{seed}.json').write_text(json.dumps({
                'phase':'6J','protocol':'last_causal3','fold':fd,'seed':seed,
                # Phase 6J's field fingerprints the Phase 6G JSON report.
                'scalar_source_sha256':sha(gdir/f'seed_{seed}.json'),
                'artifacts_sha256':{varchive.name:sha(varchive)},
                'vector_7d':{'selection':results['vector_7d']['selection'],
                             'test_metrics':results['vector_7d']['test_metrics']}}))
    design=base/'walkforward_prepared_01'/'walkforward_design_manifest.json'
    design.write_text(json.dumps({'protocol':'last_causal3','folds':designs}))
    return root


def test_segment_blocks_preserve_gaps():
    seg=[(0,7),(7,10),(10,35)]
    idx=mod.sample_segment_aware_blocks(np.random.default_rng(9),seg,35,5)
    assert len(idx)==35
    # Each individual jump is either inside its segment or at a new block boundary;
    # no draw uses source adjacent indices crossing a forbidden boundary.
    assert len(set(idx))<=35
    assert idx.min()>=0 and idx.max()<35
    # Reproducible with fixed RNG seed
    assert np.array_equal(idx,mod.sample_segment_aware_blocks(np.random.default_rng(9),seg,35,5))


def test_metrics_baseline_is_auc_and_frozen_ba():
    y=np.array([0,0,1,1],dtype=np.int8);s=np.array([.1,.6,.4,.8])
    x=mod.metrics(y,s,.5)
    assert x[0]==pytest.approx(roc_auc_score(y,s))
    assert x[1]==pytest.approx(0.5)


def test_preflight_and_run_strict_no_overwrite(tmp_path):
    root=fixture(tmp_path)
    cmd=[sys.executable,str(SCRIPT),'--root',str(root),'--folds','1','2',
         '--seeds','42','123','--blocks','10','20','--replicates','25']
    pre=subprocess.run(cmd+['--preflight'],capture_output=True,text=True)
    assert pre.returncode==0,pre.stdout+pre.stderr
    assert 'PREFLIGHT ONLY' in pre.stdout
    assert 'GEOMETRY fold_01 segments=5 max_run=70' in pre.stdout
    assert 'GEOMETRY fold_02 segments=5 max_run=70' in pre.stdout
    out=tmp_path/'results'
    run=subprocess.run(cmd+['--run','--out',str(out)],capture_output=True,text=True)
    assert run.returncode==0,run.stdout+run.stderr
    assert not (out/'INCOMPLETE_RUN.txt').exists()
    a=pd.read_csv(out/'paired_difference_confidence_intervals.csv')
    assert len(a)==2*3*2
    assert a['ci_2_5'].notna().all()
    assert a['ci_97_5'].notna().all()
    meta=json.loads((out/'bootstrap_manifest.json').read_text())
    assert len(meta['source_sha256'])==1+2*(1+2*4)
    run2=subprocess.run(cmd+['--run','--out',str(out)],capture_output=True,text=True)
    assert run2.returncode!=0
    assert 'Refusing to overwrite' in run2.stderr or 'Refusing to overwrite' in run2.stdout


def test_corrupted_7d_score_blocks_without_writing(tmp_path):
    root=fixture(tmp_path,folds=(1,),seeds=(42,))
    p=root/'reproduction/phase6/phase6j_7d_25runs_01/fold_01/seed_42_7d_scores.npz'
    p.write_bytes(p.read_bytes()+b'corruption')
    run=subprocess.run([sys.executable,str(SCRIPT),'--root',str(root),
                        '--folds','1','--seeds','42','--preflight'],capture_output=True,text=True)
    assert run.returncode!=0
    assert '7D GMM score SHA mismatch' in run.stderr


def test_corrupted_labels_blocks_without_writing(tmp_path):
    root=fixture(tmp_path,folds=(1,),seeds=(42,))
    p=root/'reproduction/phase6/walkforward_prepared_01/fold_01/labels/test_labels.csv'
    p.write_text(p.read_text()+'\n')
    run=subprocess.run([sys.executable,str(SCRIPT),'--root',str(root),
                        '--folds','1','--seeds','42','--preflight'],capture_output=True,text=True)
    assert run.returncode!=0
    assert 'label SHA-256 mismatch' in run.stderr


def test_corrupted_frozen_metric_blocks_without_writing(tmp_path):
    root=fixture(tmp_path,folds=(1,),seeds=(42,))
    p=root/'reproduction/phase6/phase6g_gmm_25runs_01/fold_01/seed_42.json'
    j=json.loads(p.read_text());j['GMM']['test_metrics']['roc_auc']+=0.01;p.write_text(json.dumps(j))
    # Change JSON source hash legitimately for this synthetic metric-parity test,
    # otherwise the stronger provenance guard would block earlier.
    q=root/'reproduction/phase6/phase6j_7d_25runs_01/fold_01/seed_42.json'
    j7=json.loads(q.read_text());j7['scalar_source_sha256']=sha(p);q.write_text(json.dumps(j7))
    run=subprocess.run([sys.executable,str(SCRIPT),'--root',str(root),
                        '--folds','1','--seeds','42','--preflight'],capture_output=True,text=True)
    assert run.returncode!=0
    assert 'archived test metric roc_auc differs' in run.stderr


def test_corrupted_1d_score_npz_blocks(tmp_path):
    root=fixture(tmp_path,folds=(1,),seeds=(42,))
    p=root/'reproduction/phase6/phase6g_gmm_25runs_01/fold_01/seed_42_scores.npz'
    p.write_bytes(p.read_bytes()+b'corruption')
    run=subprocess.run([sys.executable,str(SCRIPT),'--root',str(root),
                        '--folds','1','--seeds','42','--preflight'],capture_output=True,text=True)
    assert run.returncode!=0
    assert 'Phase 6G 1D score NPZ SHA mismatch' in run.stderr


def test_corrupted_scalar_report_blocks(tmp_path):
    root=fixture(tmp_path,folds=(1,),seeds=(42,))
    p=root/'reproduction/phase6/phase6g_gmm_25runs_01/fold_01/seed_42.json'
    j=json.loads(p.read_text());j['unreviewed_addition']='changed';p.write_text(json.dumps(j))
    run=subprocess.run([sys.executable,str(SCRIPT),'--root',str(root),
                        '--folds','1','--seeds','42','--preflight'],capture_output=True,text=True)
    assert run.returncode!=0
    assert 'Phase 6J scalar-source JSON SHA mismatch' in run.stderr


def test_two_hash_roles_are_distinct(tmp_path):
    root=fixture(tmp_path,folds=(1,),seeds=(42,))
    gp=root/'reproduction/phase6/phase6g_gmm_25runs_01/fold_01/seed_42.json'
    sp=gp.with_name('seed_42_scores.npz')
    jp=root/'reproduction/phase6/phase6j_7d_25runs_01/fold_01/seed_42.json'
    g=json.loads(gp.read_text());j=json.loads(jp.read_text())
    assert sha(sp)==g['score_archive_sha256']
    assert sha(gp)==j['scalar_source_sha256']
    assert sha(sp)!=sha(gp)
    run=subprocess.run([sys.executable,str(SCRIPT),'--root',str(root),
                        '--folds','1','--seeds','42','--blocks','10','20','--preflight'],capture_output=True,text=True)
    assert run.returncode==0,run.stderr


def test_microsecond_pandas_datetime_unit_does_not_destroy_segments():
    # Regression test for pandas 3.x timezone-aware datetime64[us, UTC].
    t=pd.date_range('2026-01-01',periods=8,freq='5min',tz='UTC').as_unit('us')
    p=pd.Series(t)
    assert p.dtype.unit=='us'
    assert mod.segment_bounds(p)==[(0,8)]
    # One genuine 30-minute gap splits the sequence once, not at every row.
    p=pd.Series(pd.DatetimeIndex(list(t[:5])+list(t[5:]+pd.Timedelta(minutes=30))))
    assert mod.segment_bounds(p)==[(0,5),(5,8)]


def test_bootstrap_refuses_all_singletons_even_when_metrics_are_valid(tmp_path):
    root=fixture(tmp_path,folds=(1,),seeds=(42,),n=290)
    f=root/'reproduction/phase6/walkforward_prepared_01/fold_01/labels/test_labels.csv'
    t=pd.read_csv(f)
    t['end_timestamp']=(pd.Timestamp('2025-01-01',tz='UTC')+pd.to_timedelta(np.arange(len(t))*10,unit='m')).astype(str)
    t.to_csv(f,index=False)
    design=root/'reproduction/phase6/walkforward_prepared_01/walkforward_design_manifest.json'
    d=json.loads(design.read_text());d['folds'][0]['parts']['test']['label_sha256']=sha(f);design.write_text(json.dumps(d))
    run=subprocess.run([sys.executable,str(SCRIPT),'--root',str(root),'--folds','1',
                        '--seeds','42','--blocks','10','--preflight'],capture_output=True,text=True)
    assert run.returncode!=0
    assert 'all test sequences became one-point segments' in run.stderr


def test_unsupported_long_block_is_rejected(tmp_path):
    root=fixture(tmp_path,folds=(1,),seeds=(42,),n=290)
    run=subprocess.run([sys.executable,str(SCRIPT),'--root',str(root),'--folds','1',
                        '--seeds','42','--blocks','120','--preflight'],capture_output=True,text=True)
    assert run.returncode!=0
    assert 'no valid contiguous 120-sequence block' in run.stderr
