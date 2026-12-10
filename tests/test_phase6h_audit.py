"""Phase6H: arithmetic, provenance, independent score-replay and failure tests.

Requires phase6_gmm_ablation.py installed in the repository root (Phase 6G).
These tests use synthetic observations, never user's real held-out labels.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import phase6h_audit as h
import phase6_gmm_ablation as g


def make_metrics():
    return {"tn":7,"fp":3,"fn":1,"tp":4,"n_test":15,"positives":5,
            "precision":4/7,"recall":4/5,"f1":(2*(4/7)*(4/5))/((4/7)+(4/5)),
            "balanced_accuracy":(4/5+7/10)/2,"roc_auc":0.8,"average_precision":0.7}


def test_metric_arithmetic_passes():
    h.validate_test_metrics(make_metrics(),"synthetic")

@pytest.mark.parametrize("field",["precision","recall","f1","balanced_accuracy"])
def test_metric_arithmetic_corruption_rejected(field):
    d=make_metrics();d[field]+=0.01
    with pytest.raises(h.AuditError,match=field):h.validate_test_metrics(d,"synthetic")


def test_confusion_total_corruption_rejected():
    d=make_metrics();d["fp"]+=1
    with pytest.raises(h.AuditError,match="totals"):h.validate_test_metrics(d,"synthetic")


def valid_threshold(s, y):
    return g.choose_threshold(y,np.asarray(s,dtype=float))


def test_threshold_protocol_accepts_phase6g():
    y=np.array([0,1,0,0,1,1,0,0],dtype=np.int8)
    h.validate_threshold({"threshold_selection":valid_threshold([1,8,2,3,5,7,4,0],y)},"synthetic")


def test_threshold_rule_violation_is_rejected():
    y=np.array([0,1,0,0,1,1,0,0],dtype=np.int8)
    t=valid_threshold([1,8,2,3,5,7,4,0],y);t["selection_objective"]="maximum_validation_f1"
    with pytest.raises(h.AuditError,match="protocol"):h.validate_threshold({"threshold_selection":t},"synthetic")


def recipe(K=5,bics=(100,80,60,40)):
    return {"GMM":{"recipe":{"fit":"training_only","standardized_train_only":True,
            "score":"negative_log_density_higher_is_more_anomalous",
            "candidates":[{"K":i,"BIC":bics[i-2],"converged":True} for i in range(2,6)],
            "best_K":K,"best_BIC":bics[K-2]}},"fold":"fold_01","seed":42}


def test_gmm_bic_valid_selected_boundary():
    row=h.validate_gmm_recipe(recipe(),"synthetic")
    assert row["best_K"]==5
    assert row["upper_search_boundary_selected"]
    assert row["BIC_strictly_decreasing_K2_to_K5"]


def test_gmm_bic_misselection_rejected():
    with pytest.raises(h.AuditError,match="minimum training BIC"):
        h.validate_gmm_recipe(recipe(3),"synthetic")


def test_gmm_bic_not_monotonic_but_valid():
    row=h.validate_gmm_recipe(recipe(5,(100,80,110,40)),"synthetic")
    assert not row["BIC_strictly_decreasing_K2_to_K5"]


def test_five_fold_variability_and_leave_one_fold_out():
    d=h.describe_fold_values([0.06,0.,0.,0.,0.])
    assert d["mean"]==pytest.approx(0.012)
    assert d["sample_sd"]==pytest.approx(np.std([0.06,0,0,0,0],ddof=1))
    assert min(d["leave_one_fold_out_means"])==pytest.approx(0.0)
    assert max(d["leave_one_fold_out_means"])==pytest.approx(0.015)
    assert d["folds_positive"]==1 and d["folds_zero"]==4


def test_fold_summary_not_twenty_five_independent():
    with pytest.raises(h.AuditError,match="five finite"):
        h.describe_fold_values([0.1]*25)


def test_refuse_missing_json(tmp_path):
    with pytest.raises(h.AuditError,match="Missing"):
        h.read_json(tmp_path/"missing.json")


def synthetic_pair(tmp_path):
    yv=np.array([0,1,0,1,0,1,0,1,0,1],dtype=np.int8)
    yt=np.array([0,1,0,1,0,1,0,1,0,1,0,1],dtype=np.int8)
    train=np.array([0.1,0.25,0.15,0.3,0.12,0.22])
    val=np.array([0.1,0.9,0.2,0.8,0.2,0.7,0.2,0.6,0.1,0.75])
    test=np.array([0.1,0.9,0.2,0.8,0.3,0.7,0.2,0.6,0.1,0.75,0.4,0.9])
    vg=val*2+0.1*np.sin(val*40)
    tg=test*2+0.1*np.sin(test*40)
    paths={}
    for name,a in (("train",train),("validation",val),("test",test)):
        p=tmp_path/f"{name}_mae.npy";np.save(p,a);paths[name]=p
    archive=tmp_path/"seed_42_scores.npz"
    np.savez_compressed(archive,validation_raw_MAE=val,test_raw_MAE=test,
                        validation_gmm_nll=vg,test_gmm_nll=tg)
    raw_sel=g.choose_threshold(yv,val)
    gmm_sel=g.choose_threshold(yv,vg)
    report={"fold":"fold_01","seed":42,"checkpoint_sha256":"testhash",
            "MAE_input_SHA256":{split:h.sha256(p) for split,p in paths.items()},
            "score_archive_sha256":h.sha256(archive),
            "raw_MAE":{"threshold_selection":raw_sel,"test_metrics":g.test_metrics(yt,test,raw_sel["threshold"])},
            "GMM":{"threshold_selection":gmm_sel,"test_metrics":g.test_metrics(yt,tg,gmm_sel["threshold"])}}
    orig={"MAE":{"train":train,"validation":val,"test":test},"checkpoint_sha256":"testhash"}
    return report, orig, {"validation":yv,"test":yt}, archive, paths


def test_independent_score_replay_passes(tmp_path):
    r,o,y,z,paths=synthetic_pair(tmp_path)
    got=h.audit_score_pair(r,o,y,z,file_sources=paths)
    assert got["n_test"]==12 and got["score_archive_sha256_verified"]
    assert got["test_metrics_recomputed"]


def test_score_archive_corruption_rejected(tmp_path):
    r,o,y,z,paths=synthetic_pair(tmp_path)
    with z.open("ab") as f:f.write(b"tampered")
    with pytest.raises(h.AuditError,match="SHA mismatch"):
        h.audit_score_pair(r,o,y,z,file_sources=paths)


def test_raw_mae_corruption_rejected(tmp_path):
    r,o,y,z,paths=synthetic_pair(tmp_path)
    np.save(paths["test"],np.array([1,2,3.]))
    with pytest.raises(h.AuditError,match="original test MAE hash mismatch"):
        h.audit_score_pair(r,o,y,z,file_sources=paths)


def test_threshold_replay_mismatch_rejected(tmp_path):
    r,o,y,z,paths=synthetic_pair(tmp_path)
    r["GMM"]["threshold_selection"]["threshold"]+=1
    with pytest.raises(h.AuditError,match="GMM/threshold"):
        h.audit_score_pair(r,o,y,z,file_sources=paths)


def test_test_auc_mismatch_rejected(tmp_path):
    r,o,y,z,paths=synthetic_pair(tmp_path)
    r["GMM"]["test_metrics"]["roc_auc"]-=0.02
    with pytest.raises(h.AuditError,match="GMM/roc_auc"):
        h.audit_score_pair(r,o,y,z,file_sources=paths)


def test_prediction_count_mismatch_rejected(tmp_path):
    r,o,y,z,paths=synthetic_pair(tmp_path)
    r["raw_MAE"]["test_metrics"]["tp"]-=1
    with pytest.raises(h.AuditError,match="raw_MAE/tp"):
        h.audit_score_pair(r,o,y,z,file_sources=paths)


def test_markdown_descriptive_not_significant():
    sample={"summary":{"gmm_selected_K_counts":{5:25},"gmm_strictly_decreasing_BIC_count":24},
            "model_means":[{"name":"test",**{m:0.6 for m in h.METRICS}}],
            "paired":[{"fold":fold,**{f"delta_{m}":0.0 for m in h.METRICS}} for fold in h.FOLDS],
            "deltas":{m:h.describe_fold_values([0]*5) for m in h.METRICS}}
    text=h.markdown_report(sample,False,"0"*64)
    assert "REPORT-ONLY AUDIT" in text and "No statistical significance tests" in text
    assert "25" in text
