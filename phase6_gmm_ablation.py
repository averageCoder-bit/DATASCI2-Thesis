"""Phase 6G: training-only 1D GMM contribution test on frozen Phase 6F LSTM-MAE arrays.

Safety: original 25 LSTM models and Phase 6F artifacts are never modified.
Comparison: raw MAE vs -log(GMM density) using identical seed/fold/labels.
GMM K=2..5 selected using train-only BIC; threshold chosen using validation BA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.mixture import GaussianMixture

SEEDS = (42, 123, 456, 789, 2026)
SPLITS = ("train", "validation", "test")
METRICS = ("precision", "recall", "f1", "balanced_accuracy", "roc_auc", "average_precision")
PROTOCOL = "last_causal3"

class AuditError(ValueError):
    pass


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_array(path: Path, expected: int) -> np.ndarray:
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.shape != (expected,) or not np.issubdtype(a.dtype, np.number):
        raise AuditError(f"{path}: expected numeric 1D shape ({expected},), got {a.shape}")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all() or (a < 0).any():
        raise AuditError(f"{path}: invalid nonnegative finite MAE contract")
    return a


def load_labels(path: Path, expected: int, expected_positive: int) -> np.ndarray:
    df = pd.read_csv(path)
    if "sequence_id" not in df or PROTOCOL not in df:
        raise AuditError(f"{path}: missing sequence_id or {PROTOCOL}")
    if len(df) != expected or df.sequence_id.duplicated().any() or not np.array_equal(df.sequence_id.to_numpy(), np.arange(expected)):
        raise AuditError(f"{path}: unexpected sequence IDs/count")
    y = df[PROTOCOL].to_numpy()
    if not np.isin(y, [0, 1]).all() or int(np.sum(y)) != expected_positive:
        raise AuditError(f"{path}: binary label or proxy positive count mismatch")
    if "end_timestamp" not in df:
        raise AuditError(f"{path}: missing end timestamps")
    dates = pd.to_datetime(df.end_timestamp, utc=True, errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise AuditError(f"{path}: invalid sequence endpoint chronology")
    return y.astype(np.int8)


def choose_threshold(y: np.ndarray, scores: np.ndarray) -> dict:
    """Same exact candidate and tie policy as Phase 6 baseline_fairness v1.2.

    For >= cutoff; choose smallest cutoff among exactly equal BA maximizers.
    Includes all-negative cutoff. Never reference held-out test labels.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.int8).reshape(-1)
    if len(s) != len(y) or not len(s) or not np.isfinite(s).all() or not np.isin(y, (0,1)).all():
        raise AuditError("Invalid threshold calibration inputs")
    P, N = int(y.sum()), int(len(y) - y.sum())
    if not P or not N:
        raise AuditError("Validation requires both classes")
    above = np.nextafter(s.max(), np.inf)
    if not np.isfinite(above):
        raise AuditError("Cannot construct all-negative cutoff")
    idx = np.argsort(-s, kind="mergesort")
    sorted_s, sorted_y = s[idx], y[idx]
    last = np.r_[np.flatnonzero(np.diff(sorted_s) != 0), len(s)-1]
    tp = np.cumsum(sorted_y)[last].astype(np.float64)
    fp = last + 1 - tp
    bas = np.r_[0.5, (tp / P + (N - fp) / N)/2]
    cutoffs = np.r_[above, sorted_s[last]]
    winner = np.flatnonzero(bas == bas.max())[-1]
    t = float(cutoffs[winner])
    return {"threshold": t,"validation_balanced_accuracy":float(bas[winner]),
            "validation_predicted_positives":int(np.sum(s >= t)),
            "selection_objective":"maximum_validation_balanced_accuracy",
            "decision_rule":"score >= threshold", "score_direction":"higher_is_more_anomalous",
            "tie_break":"smallest_score_attaining_maximum_BA",
            "candidate_count":int(len(cutoffs))}


def test_metrics(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y, dtype=np.int8).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if len(y)!=len(s) or not np.isfinite(s).all() or set(y.tolist()) != {0,1}:
        raise AuditError("Test scores or class labels invalid")
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn)
    f1 = (2*precision*recall/(precision+recall)) if precision+recall else 0.0
    return {"n_test":int(len(y)), "positives":int(y.sum()),
            "tn":tn, "fp":fp, "fn":fn, "tp":tp,
            "precision":precision,"recall":recall,"f1":f1,
            "balanced_accuracy":(recall+tn/(tn+fp))/2,
            "roc_auc":float(roc_auc_score(y,s)),
            "average_precision":float(average_precision_score(y,s))}


def fit_gmm(train: np.ndarray, val: np.ndarray, test: np.ndarray, *, n_init:int=10) -> tuple[dict, np.ndarray, np.ndarray]:
    """Scale by TRAIN distribution only to avoid tiny-covariance pathology.

    The score -log density in standardized MAE units differs by a fold-constant
    from physical-unit negative log-density. This preserves within-fold ranking,
    classification after validation calibration, and BIC model selection across K.
    """
    train = np.asarray(train, dtype=np.float64).reshape(-1)
    val = np.asarray(val,dtype=np.float64).reshape(-1)
    test = np.asarray(test,dtype=np.float64).reshape(-1)
    if not len(train) or not all(np.isfinite(a).all() and (a >= 0).all() for a in (train,val,test)):
        raise AuditError("GMM input arrays must be nonempty, finite and nonnegative")
    mu = float(train.mean())
    sigma = float(train.std(ddof=0))
    if not math.isfinite(sigma) or sigma <= 0:
        raise AuditError("Training MAE has zero variance; GMM cannot be fit")
    x = ((train-mu)/sigma).reshape(-1,1)
    x_val = ((val-mu)/sigma).reshape(-1,1)
    x_test = ((test-mu)/sigma).reshape(-1,1)
    candidates=[]; winning=None; best_bic=np.inf
    for k in range(2,6):
        model = GaussianMixture(n_components=k,covariance_type="full",n_init=n_init,
                                random_state=42,reg_covar=1e-6,max_iter=200)
        model.fit(x)
        bic = float(model.bic(x)); aic = float(model.aic(x))
        candidate={"K":k,"BIC":bic,"AIC":aic,"converged":bool(model.converged_),"iterations":int(model.n_iter_)}
        candidates.append(candidate)
        if model.converged_ and np.isfinite(bic) and bic < best_bic:
            winning=model; best_bic=bic
    if winning is None:
        raise AuditError("No numerically converged 1D GMM candidate")
    vs=-winning.score_samples(x_val)
    ts=-winning.score_samples(x_test)
    if not np.isfinite(vs).all() or not np.isfinite(ts).all():
        raise AuditError("Nonfinite GMM anomaly scores")
    recipe={"fit":"training_only","features":"one_dimensional_sequence_reconstruction_MAE",
            "score":"negative_log_density_higher_is_more_anomalous",
            "training_mean_MAE":mu,"training_std_MAE":sigma,"standardized_train_only":True,
            "bic_on_standardized_MAE":True,"n_init":n_init,"random_state":42,
            "max_iter":200,"reg_covar":1e-6,"covariance_type":"full",
            "best_K":int(winning.n_components),"best_BIC":float(best_bic),
            "candidates":candidates,"means_standardized":winning.means_.reshape(-1).tolist(),
            "weights":winning.weights_.tolist(),
            "variances_standardized":winning.covariances_.reshape(-1).tolist(),
            "sklearn_version":sklearn_version}
    return recipe,vs,ts


def verify_fold(prepared:Path, runs:Path, design:dict, fold:int, seeds:list[int], *, enforce_hash:bool=True) -> dict:
    fold_id=f"fold_{fold:02d}"
    info=design["folds"][fold-1]
    if info.get("fold")!=fold or info.get("fold_id")!=fold_id:
        raise AuditError("Fold ID mismatch in walkforward design")
    base=prepared/fold_id
    original=load_json(base/"fold_manifest.json")
    if original != info:
        raise AuditError(f"{fold_id}: original fold manifest differs from design")
    parts=info["parts"]
    Xsha={}
    for split in SPLITS:
        p=base/"sequences"/f"X_{split}.npy"
        lp=base/"labels"/f"{split}_labels.csv"
        expected=parts[split]["sequences"]
        ar=np.load(p,mmap_mode="r",allow_pickle=False)
        if ar.shape!=(expected,60,7) or not np.isfinite(ar).all():
            raise AuditError(f"{fold_id}: corrupted {split} sequence array")
        Xsha[split]=digest(p) if enforce_hash else parts[split]["sequence_sha256"]
        if Xsha[split]!=parts[split]["sequence_sha256"]:
            raise AuditError(f"{fold_id}: sequence SHA mismatch {split}")
        if enforce_hash and digest(lp)!=parts[split]["label_sha256"]:
            raise AuditError(f"{fold_id}: label SHA mismatch {split}")
    labels={s:load_labels(base/"labels"/f"{s}_labels.csv",parts[s]["sequences"],parts[s]["proxy_positive"])
            for s in ("validation","test")}
    if any(set(labels[s].tolist()) != {0,1} for s in labels):
        raise AuditError("Both validation and test require positive and negative proxy labels")
    sources={}
    original_evaluation=load_json(runs/fold_id/"fold_evaluation.json")
    if original_evaluation.get("protocol") != PROTOCOL or original_evaluation.get("fold")!=fold:
        raise AuditError("Archived Phase 6F fold report has wrong protocol or ID")
    for seed in seeds:
        folder=runs/fold_id/"trainings"/f"run_seed_{seed}"
        sub=folder/f"seed_{seed}"
        run=load_json(folder/"run_manifest.json")
        summary=load_json(sub/"summary.json")
        if run.get("seeds")!=[seed] or run.get("input_sha256")!=Xsha or summary.get("seed")!=seed:
            raise AuditError(f"{fold_id}/seed{seed}: training provenance mismatch")
        if enforce_hash and digest(sub/"best.weights.h5")!=summary.get("best_checkpoint_sha256"):
            raise AuditError(f"{fold_id}/seed{seed}: checkpoint SHA mismatch")
        arrays={s:verify_array(sub/f"{s}_mae.npy",parts[s]["sequences"]) for s in SPLITS}
        if not any(int(r["seed"])==seed for r in original_evaluation.get("per_seed",[])):
            raise AuditError(f"{fold_id}/seed{seed}: missing original Phase 6F seed metrics")
        sources[seed]={"MAE":arrays,"paths":{s:sub/f"{s}_mae.npy" for s in SPLITS},
                       "checkpoint_sha256":summary["best_checkpoint_sha256"],
                       "phase6f_metrics":next(r for r in original_evaluation["per_seed"] if int(r["seed"])==seed)}
    return {"fold_id":fold_id,"info":info,"labels":labels,"seeds":sources}


def assert_raw_mae_parity(metrics:dict, prior:dict):
    for metric in METRICS:
        key=f"lstm_{metric}"
        if key not in prior or abs(float(prior[key])-metrics[metric])>2e-10:
            raise AuditError(f"Raw MAE parity failed for {metric}: original={prior.get(key)}, replay={metrics[metric]}")


def analyze_fold(fold_data:dict, *, n_init:int, output:Path) -> list[dict]:
    fold_id=fold_data["fold_id"]
    yv,yt=(fold_data["labels"]["validation"],fold_data["labels"]["test"])
    rows=[]
    output.mkdir(parents=True, exist_ok=False)
    for seed, src in fold_data["seeds"].items():
        train,val,test=(src["MAE"][s] for s in SPLITS)
        raw_sel=choose_threshold(yv,val)
        raw_metrics=test_metrics(yt,test,raw_sel["threshold"])
        assert_raw_mae_parity(raw_metrics,src["phase6f_metrics"])
        recipe,vg,tg=fit_gmm(train,val,test,n_init=n_init)
        gmm_sel=choose_threshold(yv,vg)
        gmm_met=test_metrics(yt,tg,gmm_sel["threshold"])
        diffs={m:float(gmm_met[m]-raw_metrics[m]) for m in METRICS}
        score_file=output/f"seed_{seed}_scores.npz"
        np.savez_compressed(score_file,validation_raw_MAE=val,test_raw_MAE=test,
                            validation_gmm_nll=vg,test_gmm_nll=tg)
        result={"phase":"6G","protocol":PROTOCOL,"fold":fold_id,"seed":seed,
                "checkpoint_sha256":src["checkpoint_sha256"],
                "MAE_input_SHA256":{s:digest(src["paths"][s]) for s in SPLITS},
                "score_archive":score_file.name,"score_archive_sha256":digest(score_file),
                "raw_MAE":{"threshold_selection":raw_sel,"test_metrics":raw_metrics},
                "GMM":{"recipe":recipe,"threshold_selection":gmm_sel,"test_metrics":gmm_met},
                "delta_GMM_minus_raw_MAE":diffs}
        (output/f"seed_{seed}.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        row={"fold":fold_id,"seed":seed,"best_K":recipe["best_K"],
             "raw_validation_BA":raw_sel["validation_balanced_accuracy"],
             "gmm_validation_BA":gmm_sel["validation_balanced_accuracy"],
             **{f"raw_{m}":float(raw_metrics[m]) for m in METRICS},
             **{f"gmm_{m}":float(gmm_met[m]) for m in METRICS},
             **{f"delta_{m}":diffs[m] for m in METRICS}}
        rows.append(row)
        print(f"[{fold_id}/seed{seed}] selected K={recipe['best_K']}; "
              f"held-out ΔBA={diffs['balanced_accuracy']:+.5f} "
              f"ΔROC-AUC={diffs['roc_auc']:+.5f} ΔAP={diffs['average_precision']:+.5f}",flush=True)
    return rows


def save_table(path:Path, rows:list[dict]):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()));writer.writeheader();writer.writerows(rows)


def build_summary(rows:list[dict], folds:list[int], seeds:list[int], design:dict) -> dict:
    groups=[]
    for fold in folds:
        subset=[r for r in rows if r["fold"]==f"fold_{fold:02d}"]
        f={"fold":fold,"n_seeds":len(subset),"mean_delta_GMM_minus_raw":{m:float(np.mean([r[f"delta_{m}"] for r in subset])) for m in METRICS},
           "raw_mean":{m:float(np.mean([r[f"raw_{m}"] for r in subset])) for m in METRICS},
           "gmm_mean":{m:float(np.mean([r[f"gmm_{m}"] for r in subset])) for m in METRICS}}
        groups.append(f)
    aggregate={m:{"mean_fold_delta":float(np.mean([f["mean_delta_GMM_minus_raw"][m] for f in groups])),
                  "sample_sd_across_folds":float(np.std([f["mean_delta_GMM_minus_raw"][m] for f in groups],ddof=1)) if len(groups)>1 else None,
                  "folds_positive":int(sum(f["mean_delta_GMM_minus_raw"][m]>0 for f in groups))}
               for m in METRICS}
    return {"phase":"6G","protocol":PROTOCOL,"status":"complete" if len(folds)==5 and len(seeds)==5 else "partial_experimental_run",
            "source_sha256":design["source_sha256"],"folds":groups,"n_folds":len(folds),"n_seeds_per_fold":len(seeds),
            "n_seed_fold_pairs":len(rows),"summary":aggregate,
            "limitations":["Historical proxy labels are not independently verified anomalies.",
                           "Overlapping sequences and expanding training sets make folds/seeds dependent; do not treat 25 comparisons as 25 independent samples.",
                           "GMM is fit to training MAE only. Threshold is selected using validation balanced accuracy, not test data.",
                           "GMM negative log-density is not necessarily monotonic in MAE; unusual small errors can receive high anomaly scores.",
                           "One-dimensional GMM only; the prior 7D GMM ablation is a separate experiment.",
                           "Train-only standardization is applied before GMM to avoid small covariance numerical artifacts."]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",type=Path,default=Path("reproduction/phase6/walkforward_prepared_01"))
    parser.add_argument("--runs",type=Path,default=Path("reproduction/phase6/walkforward_runs_01"))
    parser.add_argument("--folds",nargs="+",type=int,default=[1,2,3,4,5])
    parser.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    parser.add_argument("--gmm-n-init",type=int,default=10)
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.preflight == args.run or not args.folds or len(set(args.folds))!=len(args.folds) or not set(args.folds).issubset(range(1,6)) or not args.seeds or len(set(args.seeds)) != len(args.seeds) or not set(args.seeds).issubset(SEEDS) or args.gmm_n_init<1:
        parser.error("Choose exactly one of --preflight/--run, unique folds 1..5, unique documented seeds, positive n_init")
    if args.run and args.out is None:
        parser.error("--run requires a NEW --out directory")
    if args.out is not None and args.out.exists():
        parser.error("Output directory already exists: refusing overwrite")
    design_path=args.prepared/"walkforward_design_manifest.json"
    design=load_json(design_path)
    if design.get("phase")!="6F" or design.get("protocol")!=PROTOCOL or design.get("sequence_length")!=60 or len(design.get("folds",[]))!=5 or len(design.get("source_sha256",""))!=64:
        raise AuditError("Unexpected original Phase 6F manifest/protocol/sequence contract")
    validated=[]
    print("Verifying saved fold manifests, prepared tensor/label hashes, archived Phase6F metrics, and 25-model provenance...",flush=True)
    for fold in args.folds:
        v=verify_fold(args.prepared,args.runs,design,fold,args.seeds)
        validated.append(v)
        print(f"  {v['fold_id']}: {len(args.seeds)} seed(s) verified; test n={len(v['labels']['test'])}",flush=True)
    if args.preflight:
        print(f"PRE-FLIGHT PASS: {len(validated)} folds × {len(args.seeds)} seeds; no changes made")
        return
    args.out.mkdir(parents=True,exist_ok=False)
    incomplete=args.out/"INCOMPLETE_RUN.txt"
    incomplete.write_text("This evaluation did not finish successfully. Do not cite these outputs as final results.\n",encoding="utf-8")
    rows=[]
    for v in validated:
        rows.extend(analyze_fold(v,n_init=args.gmm_n_init,output=args.out/v["fold_id"]))
    save_table(args.out/"per_seed_metrics.csv",rows)
    summary=build_summary(rows,args.folds,args.seeds,design)
    (args.out/"phase6g_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    flat=[]
    for f in summary["folds"]:
        flat.append({"fold":f["fold"],"n_seeds":f["n_seeds"],
                     **{f"raw_{m}":f["raw_mean"][m] for m in METRICS},
                     **{f"gmm_{m}":f["gmm_mean"][m] for m in METRICS},
                     **{f"delta_{m}":f["mean_delta_GMM_minus_raw"][m] for m in METRICS}})
    save_table(args.out/"fold_summary.csv",flat)
    incomplete.unlink()
    print(f"DONE: {len(rows)} paired GMM/raw-MAE evaluations in {args.out}",flush=True)

if __name__=="__main__":
    main()
