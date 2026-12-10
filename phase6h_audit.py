"""Phase 6H: frozen LGMMA-X comparative audit, dependence-aware descriptive summaries.

Read-only inputs; fresh output directory only. Two explicitly labelled levels:
  --report-only: audit all archived JSON/CSV reports, not raw score arrays.
  default: same reports + ALL 25 original score archives, original MAE arrays,
           fold tensor/label hashes, checkpoint and run provenance.
No inferential hypothesis tests: the five expanding-window periods and seeds
cannot be regarded as independent samples.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

METRICS = ("precision", "recall", "f1", "balanced_accuracy", "roc_auc", "average_precision")
SEEDS = (42, 123, 456, 789, 2026)
FOLDS = (1, 2, 3, 4, 5)
PROTOCOL = "last_causal3"
BASELINE_GROUPS = {
    "zscore_median": ("zscore", "training_median"),
    "iforest": ("isolation_forest",),
    "ocsvm": ("one_class_svm",),
    "arima": ("arima_garch",),
}
LABELS = {
    "lstm_gmm": "LSTM-AE + 1D GMM",
    "lstm_mae": "LSTM-AE (raw MAE)",
    "zscore": "Z-score",
    "one_class_svm": "One-Class SVM (5k cap)",
    "isolation_forest": "Isolation Forest",
    "training_median": "Training median (canonical)",
    "arima_garch": "ARIMA-GARCH (compact)",
}

class AuditError(ValueError):
    """An input violates a stated reproducibility contract."""


def require(condition: bool, message: str):
    if not condition:
        raise AuditError(message)


def read_json(path: Path) -> dict:
    require(path.is_file(), f"Missing required JSON: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise AuditError(f"Cannot parse {path}: {exc}") from exc


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def near(actual, expected, *, field: str, atol: float = 2e-10):
    a, b = float(actual), float(expected)
    require(math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=0.0, abs_tol=atol),
            f"{field}: expected {b:.15g}, got {a:.15g}")


def validate_test_metrics(t: dict, source: str) -> None:
    """Recompute all confusion-derived metrics. Ranking metrics need score files."""
    counts = [t[k] for k in ("tn", "fp", "fn", "tp", "n_test", "positives")]
    require(all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in counts),
            f"{source}: invalid nonnegative integer confusion counts")
    tn, fp, fn, tp, n, positives = counts
    require(n > 0 and tp + fn == positives and tn + fp + fn + tp == n and 0 < positives < n,
            f"{source}: confusion totals or positive count mismatch")
    p = tp/(tp+fp) if tp+fp else 0.0
    r = tp/(tp+fn)
    f = 2*p*r/(p+r) if p+r else 0.0
    expected = {"precision":p,"recall":r,"f1":f,
                "balanced_accuracy": 0.5*(r+tn/(tn+fp))}
    for m, v in expected.items():
        near(t[m],v,field=f"{source}/{m}")
    for m in METRICS:
        v=float(t[m]); require(math.isfinite(v) and -1e-12 <= v <= 1+1e-12,
                              f"{source}/{m}: metric out of range")


def validate_threshold(record: dict, label: str):
    t=record["threshold_selection"]
    require(t["selection_objective"] == "maximum_validation_balanced_accuracy" and
            t["decision_rule"] == "score >= threshold" and
            t["score_direction"] == "higher_is_more_anomalous" and
            t["tie_break"] == "smallest_score_attaining_maximum_BA", f"{label}: threshold protocol mismatch")
    require(math.isfinite(float(t["threshold"])) and
            0.0 <= float(t["validation_balanced_accuracy"]) <= 1.0 and
            isinstance(t["candidate_count"], int) and t["candidate_count"] >= 1 and
            isinstance(t["validation_predicted_positives"], int) and t["validation_predicted_positives"] >= 0,
            f"{label}: invalid validation threshold fields")


def validate_gmm_recipe(record: dict, tag: str) -> dict:
    recipe=record["GMM"]["recipe"]
    require(recipe["fit"] == "training_only" and recipe["standardized_train_only"] is True and
            recipe["score"] == "negative_log_density_higher_is_more_anomalous", f"{tag}: GMM fitting/scoring contract mismatch")
    candidates=recipe["candidates"]
    require([c["K"] for c in candidates]==[2,3,4,5], f"{tag}: wrong GMM candidate range")
    good=[c for c in candidates if c["converged"] and math.isfinite(float(c["BIC"]))]
    require(len(good)>=1, f"{tag}: no converged finite-BIC candidate")
    best=min(good,key=lambda c:float(c["BIC"]))
    require(best["K"]==recipe["best_K"], f"{tag}: winning K not minimum training BIC")
    near(best["BIC"], recipe["best_BIC"],field=f"{tag}/best_BIC",atol=1e-6)
    strictly_decreasing=all(float(a["BIC"]) > float(b["BIC"]) for a,b in zip(candidates,candidates[1:]))
    return {"fold":record["fold"],"seed":int(record["seed"]),"best_K":int(recipe["best_K"]),
            "BIC_K2":float(candidates[0]["BIC"]),"BIC_K3":float(candidates[1]["BIC"]),
            "BIC_K4":float(candidates[2]["BIC"]),"BIC_K5":float(candidates[3]["BIC"]),
            "BIC_strictly_decreasing_K2_to_K5":strictly_decreasing,
            "upper_search_boundary_selected":recipe["best_K"]==5,
            "all_candidates_converged":len(good)==4}


def csv_records(path: Path) -> list[dict]:
    require(path.is_file(),f"Missing required CSV: {path}")
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def validate_gmm_records(root:Path, walk:dict, summary:dict) -> tuple[dict,list[dict],list[dict]]:
    require(summary["status"]=="complete" and summary["phase"]=="6G" and summary["protocol"]==PROTOCOL and
            summary["n_folds"]==5 and summary["n_seeds_per_fold"]==5 and summary["n_seed_fold_pairs"]==25,
            "Incomplete/noncanonical Phase 6G summary")
    require(walk["phase"]=="6F" and walk["protocol"]==PROTOCOL and walk["n_folds"]==5,
            "Wrong original Phase 6F walk-forward summary")
    require(not (root/"INCOMPLETE_RUN.txt").exists(),"Phase 6G output has incomplete-run marker")
    by_fold={int(x["fold"]):x for x in summary["folds"]}
    wfold={int(x["fold"]):x for x in walk["fold_summary"]}
    require(set(by_fold)==set(FOLDS) and set(wfold)==set(FOLDS),"Missing chronological folds")
    reports={}; k_rows=[]; run_rows=[]
    for fold in FOLDS:
        for seed in SEEDS:
            tag=f"fold_{fold:02d}/seed_{seed}"
            r=read_json(root/f"fold_{fold:02d}"/f"seed_{seed}.json")
            require(r["phase"]=="6G" and r["protocol"]==PROTOCOL and r["fold"]==f"fold_{fold:02d}" and r["seed"]==seed,
                    f"{tag}: wrong identity/protocol")
            for mode in ("raw_MAE","GMM"):
                validate_threshold(r[mode],f"{tag}/{mode}")
                validate_test_metrics(r[mode]["test_metrics"], f"{tag}/{mode}")
            require(r["raw_MAE"]["test_metrics"]["n_test"]==r["GMM"]["test_metrics"]["n_test"] and
                    r["raw_MAE"]["test_metrics"]["positives"]==r["GMM"]["test_metrics"]["positives"],
                    f"{tag}: raw/GMM test set differs")
            for m in METRICS:
                near(r["delta_GMM_minus_raw_MAE"][m], r["GMM"]["test_metrics"][m]-r["raw_MAE"]["test_metrics"][m],
                     field=f"{tag}/delta_{m}")
            k_rows.append(validate_gmm_recipe(r,tag))
            reports[(fold,seed)]=r
            run_rows.append({"fold":f"fold_{fold:02d}","seed":seed,"best_K":r["GMM"]["recipe"]["best_K"],
                "raw_validation_BA":r["raw_MAE"]["threshold_selection"]["validation_balanced_accuracy"],
                "gmm_validation_BA":r["GMM"]["threshold_selection"]["validation_balanced_accuracy"],
                **{f"raw_{m}":r["raw_MAE"]["test_metrics"][m] for m in METRICS},
                **{f"gmm_{m}":r["GMM"]["test_metrics"][m] for m in METRICS},
                **{f"delta_{m}":r["delta_GMM_minus_raw_MAE"][m] for m in METRICS}})
        fold_reports=[reports[(fold,seed)] for seed in SEEDS]
        sf=by_fold[fold]
        require(sf["n_seeds"]==5, f"Fold {fold}: missing seed summary")
        for m in METRICS:
            raw=float(np.mean([r["raw_MAE"]["test_metrics"][m] for r in fold_reports]))
            gmm=float(np.mean([r["GMM"]["test_metrics"][m] for r in fold_reports]))
            near(raw,sf["raw_mean"][m],field=f"fold{fold}/raw_mean_{m}")
            near(gmm,sf["gmm_mean"][m],field=f"fold{fold}/gmm_mean_{m}")
            near(gmm-raw,sf["mean_delta_GMM_minus_raw"][m],field=f"fold{fold}/delta_{m}")
            near(raw,wfold[fold][f"lstm_{m}"],field=f"fold{fold}/original_phase6f_lstm_{m}")
        n=int(fold_reports[0]["raw_MAE"]["test_metrics"]["n_test"])
        positive=int(fold_reports[0]["raw_MAE"]["test_metrics"]["positives"])
        require(all(r["raw_MAE"]["test_metrics"]["n_test"]==n and
                    r["raw_MAE"]["test_metrics"]["positives"]==positive for r in fold_reports),
                f"Fold{fold}: inconsistent test labels across seeds")
        require(wfold[fold]["test_n"]==n, f"Fold{fold}: Phase6F test n mismatch")
        near(positive/n,wfold[fold]["proxy_prevalence"],field=f"fold{fold}/test_positive_prevalence")
    # Cross-check the exported CSVs against the individual 25 run reports.
    per_seed=csv_records(root/"per_seed_metrics.csv")
    require(len(per_seed)==25,f"Phase 6G per_seed_metrics.csv must contain 25 rows, got {len(per_seed)}")
    csv_index={ (r["fold"],int(r["seed"])):r for r in per_seed }
    require(len(csv_index)==25,"Duplicate Phase 6G CSV fold-seed records")
    for row in run_rows:
        tag=(row["fold"],row["seed"]); require(tag in csv_index, f"Missing Phase 6G CSV {tag}")
        for key,val in row.items():
            if key in ("fold","seed","best_K"):
                require(str(csv_index[tag][key])==str(val),f"Phase 6G CSV {tag}/{key}: mismatch")
            else:near(csv_index[tag][key],val,field=f"Phase 6G CSV {tag}/{key}")
    fold_csv=csv_records(root/"fold_summary.csv")
    require(len(fold_csv)==5,"Phase 6G fold_summary.csv must have five folds")
    for row in fold_csv:
        f=int(row["fold"])
        for m in METRICS:
            near(row[f"raw_{m}"],by_fold[f]["raw_mean"][m],field=f"fold CSV {f}/raw_{m}")
            near(row[f"gmm_{m}"],by_fold[f]["gmm_mean"][m],field=f"fold CSV {f}/gmm_{m}")
            near(row[f"delta_{m}"],by_fold[f]["mean_delta_GMM_minus_raw"][m],field=f"fold CSV {f}/delta_{m}")
    for m in METRICS:
        values=[by_fold[f]["mean_delta_GMM_minus_raw"][m] for f in FOLDS]
        near(np.mean(values),summary["summary"][m]["mean_fold_delta"],field=f"summary/{m}/mean")
        near(np.std(values,ddof=1),summary["summary"][m]["sample_sd_across_folds"],field=f"summary/{m}/sd")
        require(sum(v>0 for v in values)==summary["summary"][m]["folds_positive"],
                f"summary/{m}: positive fold count mismatch")
    return reports,k_rows,run_rows


def load_baselines(paths:dict[str,Path], gmm_reports:dict, walk:dict, expected_source_sha:str) -> tuple[dict,list[dict]]:
    reference={} ; model_rows=[]; manifest_hashes=set(); validation_reference={}
    for group,models in BASELINE_GROUPS.items():
        base=paths[group]
        summary=read_json(base/"summary.json")
        require(summary["status"]=="completed" and summary["protocol"]==PROTOCOL and
                summary["source_sha256"]==expected_source_sha, f"{group}: baseline provenance mismatch")
        require(set(summary["models"])==set(models) and summary["folds"]==list(FOLDS),
                f"{group}: model/fold coverage mismatch")
        manifest_hashes.add(summary["manifest_sha256"])
        for fold in FOLDS:
            test_ref=gmm_reports[(fold,42)]["raw_MAE"]["test_metrics"]
            other=[gmm_reports[(fold,s)]["raw_MAE"]["test_metrics"] for s in SEEDS]
            require(all(t["n_test"]==test_ref["n_test"] and t["positives"]==test_ref["positives"] for t in other),
                    f"Fold {fold}: non-identical test proxy distribution")
            for model in models:
                tag=f"{group}/fold{fold}/{model}"
                r=read_json(base/f"fold_{fold:02d}"/f"{model}.json")
                require(r["fold"]==f"fold_{fold:02d}" and r["model"]==model and r["protocol"]==PROTOCOL,
                        f"{tag}: model/protocol mismatch")
                validate_threshold(r,tag)
                validate_test_metrics(r["test_metrics"],tag)
                require(r["test_metrics"]["n_test"]==test_ref["n_test"] and
                        r["test_metrics"]["positives"]==test_ref["positives"],
                        f"{tag}: test set counts do not align")
                val_info=(int(r["n_validation"]),int(r["validation_positives"]))
                require(0 < val_info[1] < val_info[0] and
                        r["threshold_selection"]["validation_predicted_positives"] <= val_info[0] and
                        r["threshold_selection"]["candidate_count"] <= val_info[0]+1,
                        f"{tag}: invalid validation population/candidate counts")
                if fold in validation_reference:
                    require(validation_reference[fold]==val_info,
                            f"{tag}: validation sizes/positive counts differ from other baselines")
                else:
                    validation_reference[fold]=val_info
                if model=="training_median":
                    original=walk["fold_summary"][fold-1]
                    for m in METRICS:near(r["test_metrics"][m],original[f"median_{m}"],field=f"{tag}/canonical_{m}")
                    require(r["recipe"]["fit"]=="canonical_Phase6F_reuse_not_refitted",
                            f"{tag}: median is not canonical reuse")
                if model=="one_class_svm":
                    require(r["recipe"]["subsample_cap"]==5000 and r["recipe"]["fit_rows"]==5000,
                            f"{tag}: unexpected One-Class SVM cap")
                reference[(fold,model)]=r
                model_rows.append({"fold":fold,"model":model,"n_test":test_ref["n_test"],
                                   "positives":test_ref["positives"],
                                   **{m:float(r["test_metrics"][m]) for m in METRICS}})
        summary_csv=csv_records(base/"fold_model_metrics.csv")
        require(len(summary_csv)==5*len(models), f"{group}: missing baseline CSV model-fold rows")
        # CSV rows may use different per-metric field labels; verify coverage and numerical
        # parity if common metric field names exist.
        for model in models:
            for fold in FOLDS:
                matching=[r for r in summary_csv if str(r.get("fold")) in (str(fold),f"fold_{fold:02d}") and r.get("model")==model]
                require(len(matching)==1,f"{group}: missing/duplicate CSV fold{fold}/{model}")
                for m in METRICS:
                    if m in matching[0]:near(matching[0][m],reference[(fold,model)]["test_metrics"][m],
                                            field=f"{group}/CSV/fold{fold}/{model}/{m}")
    require(len(manifest_hashes)==1,"Source design manifest hashes differ across baseline runs")
    return reference,model_rows


def audit_score_pair(report:dict, original:dict, labels:dict, score_path:Path, *, file_sources:dict) -> dict:
    """Independent replay from frozen arrays; original is Phase6G verify_fold seed data."""
    from scipy.stats import spearmanr
    from phase6_gmm_ablation import choose_threshold, test_metrics

    tag=f"{report['fold']}/seed{report['seed']}"
    require(score_path.is_file(), f"Missing score archive {score_path}")
    require(sha256(score_path)==report["score_archive_sha256"], f"{tag}: score archive SHA mismatch")
    require(report["checkpoint_sha256"]==original["checkpoint_sha256"], f"{tag}: checkpoint SHA mismatch")
    for split in ("train","validation","test"):
        require(sha256(file_sources[split])==report["MAE_input_SHA256"][split],
                f"{tag}: original {split} MAE hash mismatch")
    with np.load(score_path,allow_pickle=False) as f:
        require(set(f.files)=={"validation_raw_MAE","test_raw_MAE","validation_gmm_nll","test_gmm_nll"},
                f"{tag}: unexpected NPZ member names")
        val,tes,vg,tg=(np.asarray(f[k],dtype=np.float64) for k in
                       ("validation_raw_MAE","test_raw_MAE","validation_gmm_nll","test_gmm_nll"))
    require(np.array_equal(val,original["MAE"]["validation"]) and
            np.array_equal(tes,original["MAE"]["test"]), f"{tag}: archived raw MAE does not match LSTM inputs")
    require(all(s.ndim==1 and len(s)==len(y) and np.isfinite(s).all() for s,y in
                [(val,labels["validation"]),(tes,labels["test"]),(vg,labels["validation"]),(tg,labels["test"])]),
            f"{tag}: scores not finite, 1D or aligned with labels")
    for mode,v,t in (("raw_MAE",val,tes),("GMM",vg,tg)):
        chosen=choose_threshold(labels["validation"],v)
        logged=report[mode]["threshold_selection"]
        for key in ("threshold","validation_balanced_accuracy"):
            near(chosen[key],logged[key],field=f"{tag}/{mode}/{key}")
        for key in ("candidate_count","validation_predicted_positives"):
            require(chosen[key]==logged[key],f"{tag}/{mode}/{key}: calibration mismatch")
        actual=test_metrics(labels["test"],t,logged["threshold"])
        expected=report[mode]["test_metrics"]
        for key in (*METRICS,"tp","tn","fp","fn","n_test","positives"):
            near(actual[key],expected[key],field=f"{tag}/{mode}/{key}")
    raw_pred=tes>=report["raw_MAE"]["threshold_selection"]["threshold"]
    gmm_pred=tg>=report["GMM"]["threshold_selection"]["threshold"]
    corr=float(spearmanr(tes,tg).statistic)
    require(math.isfinite(corr),f"{tag}: nonfinite rank correlation")
    return {"fold":report["fold"],"seed":report["seed"],"n_test":len(tes),
            "changed_binary_predictions":int(np.count_nonzero(raw_pred!=gmm_pred)),
            "fraction_predictions_changed":float(np.mean(raw_pred!=gmm_pred)),
            "spearman_test_rank_correlation":corr,
            "raw_predicted_positives":int(raw_pred.sum()),"gmm_predicted_positives":int(gmm_pred.sum()),
            "source_file_hashes_verified":True,"score_archive_sha256_verified":True,
            "thresholds_recomputed":True,"test_metrics_recomputed":True}


def run_full_score_audit(args, reports, expected_source_sha:str) -> list[dict]:
    import phase6_gmm_ablation as p6g
    require(p6g.PROTOCOL==PROTOCOL and tuple(p6g.SEEDS)==SEEDS,
            "Installed Phase 6G runner uses an unexpected protocol/seeds")
    design=read_json(args.prepared/"walkforward_design_manifest.json")
    require(design["phase"]=="6F" and design["protocol"]==PROTOCOL and
            design["source_sha256"]==expected_source_sha and len(design["folds"])==5,
            "Phase6F prepared manifest identity mismatch")
    score_rows=[]
    for fold in FOLDS:
        bundle=p6g.verify_fold(args.prepared,args.runs,design,fold,list(SEEDS))
        for seed in SEEDS:
            r=reports[(fold,seed)]; original=bundle["seeds"][seed]
            p6g.assert_raw_mae_parity(r["raw_MAE"]["test_metrics"],original["phase6f_metrics"])
            row=audit_score_pair(r,original,bundle["labels"],
                                 args.phase6g/f"fold_{fold:02d}"/r["score_archive"],
                                 file_sources=original["paths"])
            score_rows.append(row)
        print(f"  SCORE-LEVEL VERIFIED fold_{fold:02d}: 5/5 seeds",flush=True)
    require(len(score_rows)==25,"Not all 25 score archives verified")
    return score_rows


def describe_fold_values(values:list[float]) ->dict:
    arr=np.asarray(values,dtype=float)
    require(arr.shape==(5,) and np.isfinite(arr).all(),"Expected five finite chronological fold values")
    loo=[float(np.mean(np.delete(arr,i))) for i in range(5)]
    return {"mean":float(np.mean(arr)),"sample_sd":float(np.std(arr,ddof=1)),
            "min_fold":float(arr.min()),"max_fold":float(arr.max()),
            "folds_positive":int((arr>0).sum()),"folds_negative":int((arr<0).sum()),
            "folds_zero":int((arr==0).sum()),
            "leave_one_fold_out_means":loo,
            "LOFO_min_mean":min(loo),"LOFO_max_mean":max(loo)}


def create_analysis(reports:dict, baseline_rows:list[dict], k_rows:list[dict]):
    fold_models=list(baseline_rows)
    paired=[]
    for fold in FOLDS:
        subset=[reports[(fold,s)] for s in SEEDS]
        row={"fold":fold,"n_seeds":5,"n_test":subset[0]["raw_MAE"]["test_metrics"]["n_test"],
             "positives":subset[0]["raw_MAE"]["test_metrics"]["positives"]}
        for m in METRICS:
            raw=float(np.mean([r["raw_MAE"]["test_metrics"][m] for r in subset]))
            gmm=float(np.mean([r["GMM"]["test_metrics"][m] for r in subset]))
            row.update({f"raw_{m}":raw,f"gmm_{m}":gmm,f"delta_{m}":gmm-raw})
        paired.append(row)
        for model,which in (("lstm_mae","raw"),("lstm_gmm","gmm")):
            fold_models.append({"fold":fold,"model":model,"n_test":row["n_test"],"positives":row["positives"],
                                **{m:row[f"{which}_{m}"] for m in METRICS}})
    models=list(LABELS)
    require(set(x["model"] for x in fold_models)==set(models) and len(fold_models)==35,
            "Expected 7 model configurations x 5 folds")
    model_means=[]
    for model in models:
        rows=sorted([r for r in fold_models if r["model"]==model],key=lambda x:x["fold"])
        require([r["fold"] for r in rows]==list(FOLDS),f"Missing folds for {model}")
        model_means.append({"model":model,"name":LABELS[model],"n_folds":5,
                            **{m:float(np.mean([r[m] for r in rows])) for m in METRICS}})
    model_means.sort(key=lambda x:-x["balanced_accuracy"])
    deltas={m:describe_fold_values([row[f"delta_{m}"] for row in paired]) for m in METRICS}
    paired_vs_lstm=[]
    for model in models:
        if model=="lstm_mae":continue
        base={f:r for f,r in ((r["fold"],r) for r in fold_models if r["model"]==model)}
        raw={f:r for f,r in ((r["fold"],r) for r in fold_models if r["model"]=="lstm_mae")}
        for m in METRICS:
            ds=[base[f][m]-raw[f][m] for f in FOLDS]
            paired_vs_lstm.append({"model":model,"metric":m,**describe_fold_values(ds)})
    kcounts=Counter(k["best_K"] for k in k_rows)
    summary={"phase":"6H","protocol":PROTOCOL,"n_chronological_folds":5,"n_seeds_per_fold":5,
             "n_gmm_seed_fold_pairs":25,"n_model_configs":7,
             "paired_gmm_minus_raw_MAE":deltas,
             "gmm_selected_K_counts":dict(sorted(kcounts.items())),
             "gmm_K5_upper_boundary_rate":sum(k["upper_search_boundary_selected"] for k in k_rows)/25,
             "gmm_strictly_decreasing_BIC_count":sum(k["BIC_strictly_decreasing_K2_to_K5"] for k in k_rows),
             "model_mean_comparisons":model_means,
             "comparison_unit":"five chronological fold-level means; seed results averaged within each fold",
             "uncertainty":"descriptive sample SD, range, and leave-one-fold-out means; no p-values or confidence intervals",
             "no_inferential_claims":True}
    return {"paired":paired,"fold_models":fold_models,"model_means":model_means,
            "k_rows":k_rows,"deltas":deltas,"vs_lstm":paired_vs_lstm,"summary":summary}


def write_csv(path:Path,rows:list[dict]):
    require(len(rows)>0,f"Cannot save empty table: {path}")
    columns=list(rows[0].keys())
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore");w.writeheader();w.writerows(rows)


def markdown_report(results:dict, full:bool, source_sha:str) -> str:
    s=results["summary"]
    method="FULL SCORE-LEVEL AUDIT" if full else "REPORT-ONLY AUDIT — NOT SCORE-LEVEL VERIFIED"
    def pp(v):return f"{100*float(v):.2f}%"
    def delta(v):return f"{100*float(v):+.3f} pp"
    out=["# Phase 6H — LGMMA-X audit and manuscript-ready results", "",
         f"**Status:** {method}",f"**Protocol:** `{PROTOCOL}` | **Five chronological folds**, five seeds within each fold.",
         f"**Dataset source SHA-256:** `{source_sha}`", "",
         "## Descriptive cross-model comparison", "",
         "**Not a significance ranking.** Each value is the unweighted mean of five fold-level test metrics. ",
         "LSTM-AE and hybrid values first average the five seeds within each fold. The other models have one configuration per fold.", "",
         "| Model | Precision | Recall | F1 | Balanced Acc. | ROC-AUC | Average Precision |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for row in results["model_means"]:
        out.append("| "+row["name"]+" | "+" | ".join(pp(row[m]) for m in METRICS)+" |")
    out += ["", "## 1D GMM contribution: paired fold-level changes", "",
            "Δ = GMM minus raw MAE, in percentage points; each fold is averaged across five seeds.","",
            "| Fold | BA Δ | ROC-AUC Δ | AP Δ | Precision Δ | Recall Δ | F1 Δ |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in results["paired"]:
        out.append(f"| {r['fold']} | "+" | ".join(delta(r[f"delta_{m}"]) for m in
            ("balanced_accuracy","roc_auc","average_precision","precision","recall","f1"))+" |")
    out += ["", "## Across-fold descriptive uncertainty", "",
            "SD uses five fold-level values (sample SD, n=5). LOFO means show sensitivity to excluding one fold,",
            "not confidence intervals. **No statistical significance tests** or iid assumptions are made.", "",
            "| Metric | Mean GMM Δ | Fold-level SD | Minimum fold Δ | Maximum fold Δ | LOFO mean range | Folds + / − / 0 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for m in METRICS:
        v=results["deltas"][m]
        out.append(f"| {m.replace('_',' ').title()} | {delta(v['mean'])} | {100*v['sample_sd']:.3f} pp | {delta(v['min_fold'])} | {delta(v['max_fold'])} | {delta(v['LOFO_min_mean'])} to {delta(v['LOFO_max_mean'])} | {v['folds_positive']}/{v['folds_negative']}/{v['folds_zero']} |")
    k=s["gmm_selected_K_counts"]
    out += ["", "## GMM selection", "",
            f"BIC minimum selected K counts: {', '.join(f'K={key}: {count}' for key,count in k.items())}.",
            f"Strict BIC decrease from K=2 to K=5: **{s['gmm_strictly_decreasing_BIC_count']}/25**.",
            "K=5 is the upper searched boundary, so global optimal mixture complexity is **not** established.",
            "", "## Interpretation and explicit limitations", "",
            "- The evaluation target is a **rule-based price proxy**, not independently verified real-world anomaly truth.",
            "- Scores reflect overlapping 60-candle sequences; seeds reuse market histories, and expanding-window folds are dependent. Do not use n=25 as an independent sample size.",
            "- One-Class SVM uses a training-only 5,000-sequence cap; ARIMA–GARCH uses a compact four-order ARIMA search rather than the historical 108-order search.",
            "- The training-median rows reuse the canonical Phase 6F reports, not regenerated predictions. Baseline reports are individually metric-verified but their score arrays are not all independently re-scored here.",
            "- ARIMA–GARCH takes a maximum over 60 candles while the proxy evaluates the final candle; note target/score alignment limitations.",
            "- A previously completed 7D GMM experiment comes from a different split/protocol scope and is not pooled into these five-fold 1D GMM results.",
            "- Negative log-density is not guaranteed to be monotonic in MAE; changing rank can improve or harm ROC-AUC/AP independent of thresholding.",
            "- Five fold-level observations yield descriptive sensitivity summaries only; LOFO ranges are not uncertainty intervals with frequentist coverage guarantees.",
            "", "## Evidence boundary", "",
            "**Full score-level status** means all 25 Phase 6G score archives have been hashed, aligned to original MAE arrays/labels,",
            "and their validation thresholds plus held-out metrics recomputed independently. It does *not* mean original baseline estimators were refitted.",
            "**Report-only status** validates JSON/CSV metric arithmetic and inter-report provenance but cannot independently reproduce ranking metrics from score arrays.",
            "", "**Suitable for manuscript drafting:** quantitative descriptions and limitations, after the full score-level audit is run and passes."
          ]
    return "\n".join(out)+"\n"


def run(args):
    require(args.report_only or (args.prepared.is_dir() and args.runs.is_dir()),
            "Full score-level audit requires saved Phase6F prepared tensors and walk-forward runs")
    walk=read_json(args.walkforward_summary)
    gmm_summary=read_json(args.phase6g/"phase6g_summary.json")
    reports, k_rows, per_seed = validate_gmm_records(args.phase6g,walk,gmm_summary)
    baseline_paths={key:getattr(args,key) for key in BASELINE_GROUPS}
    baselines, base_rows=load_baselines(baseline_paths,reports,walk,gmm_summary["source_sha256"])
    results=create_analysis(reports,base_rows,k_rows)
    score_rows=[]
    if not args.report_only:
        score_rows=run_full_score_audit(args,reports,gmm_summary["source_sha256"])
    results["summary"].update({"audit_level":"report_only" if args.report_only else "full_score_level",
                               "all_25_GMM_scores_independently_verified":not args.report_only,
                               "baseline_reports_numerically_checked":True,
                               "original_model_refitting_performed":False,
                               "source_sha256":gmm_summary["source_sha256"],
                               "n_score_archives_audited":len(score_rows),
                               "score_audit_coverage":"none" if args.report_only else "25/25"})
    k=results["summary"]["gmm_selected_K_counts"]
    print(f"Phase 6H {results['summary']['audit_level']}: 25/25 GMM reports, 25/25 baseline-fold reports, 5/5 Phase 6F folds",flush=True)
    print(f"GMM K histogram: {k}")
    print(f"Mean GMM minus raw MAE BA: {results['deltas']['balanced_accuracy']['mean']:+.8f}")
    if args.preflight:
        print("PRE-FLIGHT PASS: input audit complete, no outputs written")
        return
    require(args.out is not None,"--run requires --out NEW_DIRECTORY")
    require(not args.out.exists(), f"Refusing overwrite of existing output directory: {args.out}")
    args.out.mkdir(parents=True,exist_ok=False)
    incomplete=args.out/"INCOMPLETE_AUDIT.txt"
    incomplete.write_text("Phase 6H did not complete. Do not cite these outputs.\n",encoding="utf-8")
    write_csv(args.out/"gmm_per_seed_metrics_verified.csv",per_seed)
    write_csv(args.out/"gmm_selected_K_and_BIC.csv",k_rows)
    write_csv(args.out/"gmm_fold_paired_deltas.csv",results["paired"])
    write_csv(args.out/"all_models_fold_metrics.csv",results["fold_models"])
    write_csv(args.out/"all_models_five_fold_means.csv",results["model_means"])
    write_csv(args.out/"descriptive_model_vs_lstm_fold_deltas.csv",results["vs_lstm"])
    if score_rows:
        write_csv(args.out/"gmm_score_level_audit_25.csv",score_rows)
    manifest={"phase":"6H","audit_level":results["summary"]["audit_level"],
              "inputs": {"phase6g_summary":sha256(args.phase6g/"phase6g_summary.json"),
                         "phase6f_walkforward_summary":sha256(args.walkforward_summary),
                         **{key+"_summary":sha256(path/"summary.json") for key,path in baseline_paths.items()}},
              "code": {"phase6h_audit_sha256":sha256(Path(__file__)),
                       **({"phase6_gmm_ablation_sha256":sha256(Path(__file__).with_name("phase6_gmm_ablation.py"))}
                          if Path(__file__).with_name("phase6_gmm_ablation.py").is_file() else {})}}
    (args.out/"input_fingerprints.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (args.out/"phase6h_summary.json").write_text(json.dumps(results["summary"],indent=2),encoding="utf-8")
    (args.out/"CHAPTER_IV_V_RESULTS_DRAFT.md").write_text(markdown_report(results,not args.report_only,gmm_summary["source_sha256"]),encoding="utf-8")
    incomplete.unlink()
    print(f"PASS: wrote Phase 6H {results['summary']['audit_level']} analysis to {args.out}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--phase6g",type=Path,default=Path("reproduction/phase6/phase6g_gmm_25runs_01"))
    p.add_argument("--prepared",type=Path,default=Path("reproduction/phase6/walkforward_prepared_01"))
    p.add_argument("--runs",type=Path,default=Path("reproduction/phase6/walkforward_runs_01"))
    p.add_argument("--walkforward-summary",type=Path,default=Path("reproduction/phase6/walkforward_report_final_25runs/walkforward_summary.json"))
    p.add_argument("--zscore-median",type=Path,default=Path("reproduction/phase6/baseline_fairness_zscore_median_5folds_01"))
    p.add_argument("--iforest",type=Path,default=Path("reproduction/phase6/baseline_fairness_iforest_5folds_01"))
    p.add_argument("--ocsvm",type=Path,default=Path("reproduction/phase6/baseline_fairness_ocsvm_5folds_01"))
    p.add_argument("--arima",type=Path,default=Path("reproduction/phase6/baseline_fairness_arima_garch_compact_5folds_01"))
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true",help="Audit inputs with no files written")
    mode.add_argument("--run",action="store_true",help="Audit then write new output directory")
    p.add_argument("--report-only",action="store_true",help="Do not check NPZ or original MAE, explicitly lower evidence tier")
    p.add_argument("--out",type=Path,help="NEW empty/nonexistent directory for exported results")
    args=p.parse_args()
    try:run(args)
    except (AuditError,KeyError,TypeError,FileNotFoundError,ValueError,IndexError) as e:
        p.exit(2,f"PHASE 6H AUDIT ERROR: {e}\n")

if __name__=="__main__":
    main()
