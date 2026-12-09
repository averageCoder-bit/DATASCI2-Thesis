"""LGMMA-X Phase 6I: BA-selected thresholds, validation-F1 assessment.

Seven frozen model configurations, five chronological folds, and five seeds for
LSTM-MAE + GMM. All thresholds are chosen by validation Balanced Accuracy.
F1 is MEASURED on validation at that threshold; it never selects a threshold.
The historical test metrics are independently replayed and parity checked.
Never mutates Phase6F/G/H artifacts. No LSTM/GMM retraining.

Note: This is an exploratory validation-F1 model-family comparison, not a new
nested-CV or independently pre-registered hyperparameter search.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

import phase6i_fairness_v12_frozen as fair

FOLDS = (1, 2, 3, 4, 5)
SEEDS = (42, 123, 456, 789, 2026)
MODELS = ("zscore", "training_median", "isolation_forest", "one_class_svm",
          "arima_garch", "lstm_mae", "lstm_gmm")
METRICS = ("precision", "recall", "f1", "balanced_accuracy", "roc_auc", "average_precision")
COUNTS = ("tn", "fp", "fn", "tp")
PREFIX = Path("reproduction/phase6")
BASELINES = {
    "zscore": "baseline_fairness_zscore_median_5folds_01",
    "training_median": "baseline_fairness_zscore_median_5folds_01",
    "isolation_forest": "baseline_fairness_iforest_5folds_01",
    "one_class_svm": "baseline_fairness_ocsvm_5folds_01",
    "arima_garch": "baseline_fairness_arima_garch_compact_5folds_01",
}


class AuditFailure(RuntimeError):
    pass


def require(cond, message):
    if not cond:
        raise AuditFailure(str(message))


def read_json(path):
    path = Path(path)
    require(path.is_file(), f"Missing JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def near(a, b, label, tol=1e-10):
    require(math.isfinite(float(a)) and math.isfinite(float(b)) and
            math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol),
            f"{label}: parity failure {a!r} != {b!r}")


def metrics_parity(actual, expected, label):
    for key in COUNTS:
        require(int(actual[key]) == int(expected[key]), f"{label}: {key} confusion mismatch")
    for key in METRICS:
        near(actual[key], expected[key], f"{label}/{key}")
    near(actual["n_test"], expected["n_test"], f"{label}/n")
    near(actual["positives"], expected["positives"], f"{label}/pos")


def threshold_parity(computed, archived, label):
    require(archived["selection_objective"] == "maximum_validation_balanced_accuracy",
            f"{label}: archived objective is NOT validation BA")
    require(archived["tie_break"] == "smallest_score_attaining_maximum_BA",
            f"{label}: unexpected archived BA tie policy")
    near(computed["threshold"], archived["threshold"], f"{label}/BA_threshold", tol=1e-12)
    near(computed["validation_balanced_accuracy"], archived["validation_balanced_accuracy"],
         f"{label}/validation_BA", tol=1e-12)
    require(computed["candidate_count"] == archived["candidate_count"],
            f"{label}: BA threshold candidate count mismatch")
    require(computed["validation_predicted_positives"] == archived["validation_predicted_positives"],
            f"{label}: predicted validation positive count mismatch")


def as_row(fold, model, seed, selection, validation, test, provenance):
    return {
        "fold": f"fold_{fold:02d}", "model": model, "seed": seed if seed is not None else "",
        "selection_rule": "maximize_validation_BA", "tie_rule": "smallest_score_on_exact_BA_tie",
        "validation_F1_role": "assessed_only_not_threshold_optimized",
        "threshold": selection["threshold"],
        "validation_positives_predicted": selection["validation_predicted_positives"],
        "validation_n": validation["n_test"], "validation_positives": validation["positives"],
        **{f"validation_{k}":validation[k] for k in COUNTS + METRICS},
        "test_n": test["n_test"], "test_positives": test["positives"],
        **{f"test_{k}":test[k] for k in COUNTS + METRICS},
        "F1_validation_minus_test": validation["f1"] - test["f1"],
        "score_provenance": provenance,
    }


def load_prepared_labels(root, manifest, fold):
    d = root / PREFIX / "walkforward_prepared_01" / f"fold_{fold:02d}"
    f = manifest["folds"][fold - 1]
    result = {}
    for name in ("validation", "test"):
        part = f["parts"][name]
        p = d / "labels" / f"{name}_labels.csv"
        require(fair.sha256(p) == part["label_sha256"], f"{p}: frozen label SHA mismatch")
        table = pd.read_csv(p)
        require(len(table) == part["sequences"] and "end_timestamp" in table
                and "last_causal3" in table and "sequence_id" in table,
                f"{p}: invalid schema/length")
        require(np.array_equal(table["sequence_id"].to_numpy(), np.arange(len(table))),
                f"{p}: sequence order mismatch")
        y = fair._binary(table["last_causal3"].to_numpy(), f"{fold}/{name}")
        require(int(y.sum()) == part["proxy_positive"], f"{p}: positive count mismatch")
        timestamp = pd.to_datetime(table["end_timestamp"], utc=True, errors="raise")
        require(not timestamp.isna().any() and not timestamp.duplicated().any() and
                timestamp.is_monotonic_increasing, f"{p}: timestamp integrity failure")
        result[name] = (y, timestamp)
    return result


def eval_pair(y_valid, y_test, scores_valid, scores_test, archive, label):
    select = fair.select_balanced_accuracy_threshold(y_valid, scores_valid)
    threshold_parity(select, archive["threshold_selection"], label)
    validation = fair.evaluate(y_valid, scores_valid, select["threshold"])
    test = fair.evaluate(y_test, scores_test, select["threshold"])
    metrics_parity(test, archive["test_metrics"], label)
    near(validation["balanced_accuracy"], select["validation_balanced_accuracy"],
         f"{label}/calibrated BA")
    return select, validation, test


def validate_original_report(root, fold, model, design):
    p = root / PREFIX / BASELINES[model] / f"fold_{fold:02d}" / f"{model}.json"
    r = read_json(p)
    require(r["fold"] == f"fold_{fold:02d}" and r["model"] == model and
            r["protocol"] == "last_causal3", f"{p}: model/fold/protocol mismatch")
    for split in ("validation", "test"):
        count = design["folds"][fold-1]["parts"][split]
        if split == "validation":
            require(r["n_validation"] == count["sequences"] and
                    r["validation_positives"] == count["proxy_positive"],
                    f"{p}: validation distribution mismatch")
        else:
            require(r["test_metrics"]["n_test"] == count["sequences"] and
                    r["test_metrics"]["positives"] == count["proxy_positive"],
                    f"{p}: test distribution mismatch")
    require(r["threshold_selection"]["selection_objective"] == "maximum_validation_balanced_accuracy",
            f"{p}: prior calibration was NOT BA")
    return r


def median_one(root, fold, archived, design, labels):
    p = root / PREFIX / "walkforward_runs_01" / f"fold_{fold:02d}" / "median" / "metrics.json"
    d = read_json(p)
    require(d["model"] == "per_feature_training_median_reconstruction" and
            d["protocol"] == "last_causal3" and d["selection_objective"] == "validation_balanced_accuracy" and
            d["selection"]["tie_rule"] == "smallest score attaining maximum BA",
            f"{p}: canonical median recipe mismatch")
    for split in ("train", "validation", "test"):
        item = design["folds"][fold-1]["parts"][split]
        require(d["inputs_sha256"][split] == item["sequence_sha256"],
                f"{p}: original canonical median input SHA mismatch")
    for split in ("validation", "test"):
        require(d[f"{split}_labels_sha256"] == design["folds"][fold-1]["parts"][split]["label_sha256"],
                f"{p}: canonical median labels SHA mismatch")
    s = d["selection"]
    val_counts = {k.lower():int(s[k.upper()]) for k in COUNTS}
    y = labels["validation"][0]
    require(val_counts["tp"] + val_counts["fn"] == int(y.sum()) and
            val_counts["tn"] + val_counts["fp"] == int(len(y)-y.sum()),
            f"{p}: canonical validation confusion totals mismatch")
    tp,fp,fn,tn = (val_counts[k] for k in ("tp","fp","fn","tn"))
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    ba = .5*(recall+tn/(tn+fp))
    for field,val in (("precision",precision),("recall",recall),("f1",f1),("balanced_accuracy",ba)):
        near(s[field], val, f"canonical_median_fold{fold}/validation_{field}")
    near(archived["threshold_selection"]["threshold"], s["threshold"], "median archived threshold")
    near(archived["threshold_selection"]["validation_balanced_accuracy"],ba,"median archived validation BA")
    require(archived["threshold_selection"]["validation_predicted_positives"] == tp+fp,
            "canonical median predicted validation positives mismatch")
    t = archived["test_metrics"]
    normalized = dict(n_test=len(y), positives=int(y.sum()), **val_counts,
                      precision=precision, recall=recall, f1=f1,balanced_accuracy=ba,
                      roc_auc=None, average_precision=None)
    # Canonical median has no raw validation score arrays; report null for
    # validation ROC-AUC/AP rather than fabricating them. F1 is exact.
    return as_row(fold, "training_median", None, archived["threshold_selection"],
                  normalized, t, "canonical_original_Phase6F_validation_confusion")


def external_arima(root, fold, archived, labels):
    folder = root / PREFIX / "arima_garch_compact_5folds_01" / f"fold_{fold:02d}"
    provenance = read_json(folder / "arima_garch_provenance.json")
    require(provenance["fold"] == f"fold_{fold:02d}" and provenance["protocol"] == "last_causal3"
            and provenance["mode"] == "compact", "ARIMA-GARCH must use the completed compact five-fold fit")
    ys = [labels[s][0] for s in ("validation","test")]
    scores = []
    for split in ("validation","test"):
        path = folder / f"arima_garch_{split}.csv"
        require(fair.sha256(path)==provenance["output_hashes"][split],
                f"{path}: ARIMA score CSV SHA mismatch")
        table = pd.read_csv(path)
        require(len(table) == len(labels[split][0]) and
                "end_timestamp" in table and "score" in table,
                f"{path}: score schema or length mismatch")
        ordered = pd.to_datetime(table["end_timestamp"],utc=True,errors="raise")
        require(ordered.equals(labels[split][1]), f"{path}: exact sequence timestamp/order mismatch")
        values = table["score"].to_numpy(dtype="float64")
        require(np.isfinite(values).all(),f"{path}: nonfinite score")
        scores.append(values)
    # The candidate GARCH configuration and its threshold already underwent
    # train-BIC/validation-BA selection in Phase 6F. This is frozen reuse.
    near(provenance["selected_validation_balanced_accuracy"],
         archived["threshold_selection"]["validation_balanced_accuracy"],
         f"fold_{fold:02d}/ARIMA-selected validation BA",tol=1e-9)
    selection, validation, test = eval_pair(*ys,*scores,archived,f"fold{fold}/ARIMA")
    return as_row(fold,"arima_garch",None,selection,validation,test,"frozen_compact_ARIMA_GARCH_timestamp_aligned_scores")


def neural_runs(root, fold, seeds, labels):
    y_val, y_test = [labels[split][0] for split in ("validation","test")]
    out=[]
    for seed in seeds:
        base=root/PREFIX/"phase6g_gmm_25runs_01"/f"fold_{fold:02d}"
        rp=base/f"seed_{seed}.json"
        record=read_json(rp)
        require(record["phase"]=="6G" and record["protocol"]=="last_causal3" and
                record["fold"]==f"fold_{fold:02d}" and record["seed"]==seed,
                f"{rp}: wrong source run identity")
        archive_path=base/f"seed_{seed}_scores.npz"
        require(fair.sha256(archive_path)==record["score_archive_sha256"],
                f"{archive_path}: GMM score archive hash mismatch")
        run_dir=root/PREFIX/"walkforward_runs_01"/f"fold_{fold:02d}"/"trainings"/f"run_seed_{seed}"/f"seed_{seed}"
        checkpoint=run_dir/"best.weights.h5"
        run_summary=read_json(run_dir/"summary.json")
        checkpoint_hash=fair.sha256(checkpoint)
        require(checkpoint_hash==record["checkpoint_sha256"] and
                checkpoint_hash==run_summary["best_checkpoint_sha256"],
                f"{checkpoint}: original neural checkpoint SHA mismatch")
        for split in ("train", "validation", "test"):
            mp=run_dir/f"{split}_mae.npy"
            require(fair.sha256(mp)==record["MAE_input_SHA256"][split],
                    f"{mp}: original neural MAE hash mismatch")
        with np.load(archive_path,allow_pickle=False) as z:
            for model,stem in (("lstm_mae","raw_MAE"),("lstm_gmm","gmm_nll")):
                vs=np.asarray(z["validation_"+stem],dtype=float)
                ts=np.asarray(z["test_"+stem],dtype=float)
                require(vs.shape==(len(y_val),) and ts.shape==(len(y_test),) and
                        np.isfinite(vs).all() and np.isfinite(ts).all(),
                        f"{archive_path}/{stem}: shape/nonfinite mismatch")
                if model=="lstm_mae":
                    for split,actual in (("validation",vs),("test",ts)):
                        mp=root/PREFIX/"walkforward_runs_01"/f"fold_{fold:02d}"/"trainings"/f"run_seed_{seed}"/f"seed_{seed}"/f"{split}_mae.npy"
                        original=np.load(mp,allow_pickle=False)
                        require(np.array_equal(actual,original),
                                f"{archive_path}: raw MAE differs from frozen {split} array")
                label="raw_MAE" if model=="lstm_mae" else "GMM"
                selected,validation,test=eval_pair(y_val,y_test,vs,ts,record[label],f"fold{fold}/seed{seed}/{model}")
                out.append(as_row(fold,model,seed,selected,validation,test,
                                  "frozen_Phase6G_npz_and_original_MAE_verified"))
    return out


def archived_sklearn(root, fold, model, data, archived):
    recipe=archived["recipe"]
    require(recipe.get("model")==model,f"{model} model ID mismatch")
    seed=42
    trees=200
    cap=5000
    if model=="isolation_forest":
        require(recipe.get("fit")=="training_only", "IF training-only provenance mismatch")
        trees=int(recipe["trees"]);seed=int(recipe["random_state"])
    elif model=="one_class_svm":
        cap=int(recipe["subsample_cap"]);seed=int(recipe["subsample_seed"])
        require(recipe["fit_rows"]==min(cap,len(data.X_train)) and
                recipe["kernel"]=="rbf" and recipe["nu"]==0.05 and recipe["gamma"]=="auto",
                "OCSVM cap / kernel / parameters don't match previous fairness experiment")
    else:
        require(model=="zscore" and recipe.get("fit")=="training_only",
                "Expected zscore with training-only moments")
    va,te,fit_recipe=fair.score_model(model,data,seed=seed,
                                     ocsvm_cap=cap,iforest_trees=trees)
    select,validation,test=eval_pair(data.y_validation,data.y_test,va,te,
                                     archived,f"fold{fold}/{model}")
    del va,te
    return as_row(fold,model,None,select,validation,test,
                  "reconstructed_frozen_v1.2_baseline_recipe_with_test_parity")


def summarize(rows, folds, seeds, models):
    grouped=defaultdict(list)
    for row in rows:
        grouped[(row["fold"],row["model"])].append(row)
    fold_rows=[]
    for (fold,model), sub in sorted(grouped.items()):
        # Seed-level metrics are averaged BEFORE comparing chronological folds.
        vals={f"validation_{m}":float(np.mean([x[f"validation_{m}"] for x in sub if x[f"validation_{m}"] is not None]))
              for m in METRICS if any(x[f"validation_{m}"] is not None for x in sub)}
        tests={f"test_{m}":float(np.mean([x[f"test_{m}"] for x in sub])) for m in METRICS}
        fold_rows.append({"fold":fold,"model":model,"n_seed_replicates":len(sub),
                          "selection_rule":"maximize_validation_BA",
                          "validation_F1_role":"assessed_only_not_threshold_optimized",
                          **vals,**tests,"validation_minus_test_F1":vals.get("validation_f1",0)-tests["test_f1"]})
    model_rows=[]
    by_model=defaultdict(list)
    for row in fold_rows:
        by_model[row["model"]].append(row)
    for model,sub in sorted(by_model.items()):
        d={"model":model,"n_folds":len(sub),"mean_validation_F1":float(np.mean([x["validation_f1"] for x in sub])),
           "mean_test_F1":float(np.mean([x["test_f1"] for x in sub])),
           "mean_validation_minus_test_F1":float(np.mean([x["validation_minus_test_F1"] for x in sub])),
           "sd_fold_validation_F1":float(np.std([x["validation_f1"] for x in sub],ddof=1)) if len(sub)>1 else None,
           "sd_fold_test_F1":float(np.std([x["test_f1"] for x in sub],ddof=1)) if len(sub)>1 else None}
        for metric in ("balanced_accuracy","roc_auc","average_precision","precision","recall"):
            d["mean_test_"+metric]=float(np.mean([x["test_"+metric] for x in sub]))
        model_rows.append(d)
    winner_rows=[]
    for fold in sorted(set(x["fold"] for x in fold_rows)):
        candidates=[r for r in fold_rows if r["fold"]==fold]
        # Diagnostic only! Family selection by validation F1 is exploratory;
        # it must NOT be presented as pre-registered independent test tuning.
        winner=sorted(candidates,key=lambda r:(-r["validation_f1"],r["model"]))[0]
        winner_rows.append({"fold":fold,"top_model_by_validation_F1":winner["model"],
                            "validation_F1":winner["validation_f1"],"test_F1":winner["test_f1"],
                            "note":"exploratory_family_ranking_not_new_hyperparameter_optimization"})
    return fold_rows,model_rows,winner_rows


def write_csv(path, data):
    require(data, f"No rows to write: {path}")
    columns=[]
    for row in data:
        for k in row:
            if k not in columns: columns.append(k)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore")
        w.writeheader();w.writerows(data)


def make_markdown(models, wins, complete):
    lines=["# Phase 6I — BA threshold / validation-F1 experimental report", "",
           f"Status: {'COMPLETE 5-FOLD, 25-SEED-PAIR AUDIT' if complete else 'PARTIAL SMOKE / SUBSET; NOT FINAL'}", "",
           "Protocol: training-only fits; maximize **validation Balanced Accuracy** to select the threshold (smallest exact score wins BA ties); **measure validation F1** at that fixed BA-selected threshold; apply it unchanged on held-out testing.", "",
           "**Validation F1 is NOT used to change anomaly-classification thresholds.** Frozen GMM K uses training BIC; training checkpoints use original Phase 6F procedure. Baseline estimator recipes are frozen from Phase 6F. The diagnostic validation-F1 model-family leader is exploratory only.","",
           "| Configuration | Mean validation F1 | Mean test F1 | Mean test BA | Mean test ROC-AUC | Mean test AP |", "|---|---:|---:|---:|---:|---:|"]
    for row in sorted(models,key=lambda r:-r["mean_test_F1"]):
        lines.append(f"| {row['model']} | {row['mean_validation_F1']:.4f} | {row['mean_test_F1']:.4f} | {row['mean_test_balanced_accuracy']:.4f} | {row['mean_test_roc_auc']:.4f} | {row['mean_test_average_precision']:.4f} |")
    lines += ["", "### Exploratory model-family leader by validation F1 (BA-calibrated)", "",
              "| Fold | Model | Validation F1 | Held-out test F1 |", "|---|---|---:|---:|"]
    for r in wins:
        lines.append(f"| {r['fold']} | {r['top_model_by_validation_F1']} | {r['validation_F1']:.4f} | {r['test_F1']:.4f} |")
    lines += ["", "## Interpretation boundaries", "",
              "- This is **not F1-based threshold selection**; BA is the sole threshold optimization objective.",
              "- Validation F1 is a model-assessment diagnostic and optional exploratory family-selection statistic; do not claim test F1 was optimized.",
              "- Five chronological fold units; neural seeds averaged within fold. No p-values or iid confidence intervals.",
              "- Training median validation F1 is independently derived from the original **validation confusion matrix**; its original score arrays are not available and no validation AUC/AP is imputed.",
              "- Isolation Forest and OCSVM are reconstructed from their historical frozen estimator recipes and fail if held-out test metrics differ.",
              "- OCSVM fits only a 5,000-window train-only subset; compact ARIMA–GARCH uses a reduced four-order search; these are capacity/tuning differences.",
              "- ARIMA–GARCH scores summarize maximum of 60 candles whereas the proxy target is last-candle `last_causal3`.",
              "- Anomaly proxy labels are retrospective heuristics, not externally annotated real-world anomalies.",
              "- Models had different original hyperparameter selection recipes. Standardized BA threshold calibration does not itself equalize all hyperparameter search budgets.",
              "- This experiment leaves Phase 6F/6G/6H source records unchanged."]
    return "\n".join(lines)+"\n"


def paths_check(root, manifest, folds, seeds, models, require_source=True):
    fair.manifest_check(manifest)
    files=[root/PREFIX/"walkforward_prepared_01"/"walkforward_design_manifest.json"]
    if require_source:
        files.append(root/PREFIX/"corrected_dataset_01"/"xauusd_5m_processed_corrected.parquet")
    for f in folds:
        ff=f"fold_{f:02d}"
        for split in ("train","validation","test"):
            files += [root/PREFIX/"walkforward_prepared_01"/ff/"sequences"/f"X_{split}.npy",
                      root/PREFIX/"walkforward_prepared_01"/ff/"labels"/f"{split}_labels.csv"]
        for m in models:
            if m in BASELINES:
                files.append(root/PREFIX/BASELINES[m]/ff/f"{m}.json")
            if m=="training_median":
                files.append(root/PREFIX/"walkforward_runs_01"/ff/"median"/"metrics.json")
            if m=="arima_garch":
                for split in ("validation","test"):
                    files.append(root/PREFIX/"arima_garch_compact_5folds_01"/ff/f"arima_garch_{split}.csv")
                files.append(root/PREFIX/"arima_garch_compact_5folds_01"/ff/"arima_garch_provenance.json")
        if any(m in ("lstm_mae","lstm_gmm") for m in models):
            for seed in seeds:
                files += [root/PREFIX/"phase6g_gmm_25runs_01"/ff/f"seed_{seed}.json",
                          root/PREFIX/"phase6g_gmm_25runs_01"/ff/f"seed_{seed}_scores.npz"]
                for split in ("train","validation","test"):
                    files.append(root/PREFIX/"walkforward_runs_01"/ff/"trainings"/f"run_seed_{seed}"/f"seed_{seed}"/f"{split}_mae.npy")
                files += [root/PREFIX/"walkforward_runs_01"/ff/"trainings"/f"run_seed_{seed}"/f"seed_{seed}"/"best.weights.h5",
                          root/PREFIX/"walkforward_runs_01"/ff/"trainings"/f"run_seed_{seed}"/f"seed_{seed}"/"summary.json"]
    missing=[str(p) for p in files if not p.is_file()]
    require(not missing,"Missing required files (first 12 shown):\n"+"\n".join(missing[:12]))
    return len(files)


def cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root",type=Path,default=Path.cwd())
    p.add_argument("--folds",nargs="+",type=int,default=list(FOLDS))
    p.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    p.add_argument("--models",nargs="+",default=list(MODELS),choices=MODELS)
    p.add_argument("--out",type=Path,default=PREFIX/"phase6i_ba_threshold_f1_validation_01")
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight",action="store_true")
    group.add_argument("--run",action="store_true")
    args=p.parse_args(argv)
    require(args.folds and len(set(args.folds))==len(args.folds) and set(args.folds).issubset(FOLDS),
            "Select unique chronological folds 1..5")
    require(args.seeds and len(set(args.seeds))==len(args.seeds) and set(args.seeds).issubset(SEEDS),
            "Select unique pre-existing neural seeds")
    require(len(set(args.models))==len(args.models),"Duplicate model selections")
    root=args.repo_root.resolve()
    manifest_path=root/PREFIX/"walkforward_prepared_01"/"walkforward_design_manifest.json"
    design=read_json(manifest_path)
    n=paths_check(root,design,args.folds,args.seeds,args.models)
    print(f"PHASE 6I PREFLIGHT: {n} required local artifacts found; protocol={design['protocol']}",flush=True)
    if args.preflight:
        print("Preflight only checks presence/design; full SHA, MAE, scores and metric parity checked during --run.")
        return 0
    out=(root/args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    require(not out.exists(),f"Refusing overwrite: {out}")
    require(out != root and str(out).startswith(str((root/PREFIX).resolve())+os.sep),
            "Output must be a fresh directory inside reproduction/phase6")
    source=root/PREFIX/"corrected_dataset_01"/"xauusd_5m_processed_corrected.parquet"
    require(fair.sha256(source)==design["source_sha256"], "Corrected source SHA differs from original Phase6F manifest")
    for model in args.models:
        if model in BASELINES:
            base=root/PREFIX/BASELINES[model]
            s=read_json(base/"summary.json")
            require(s["status"]=="completed" and s["protocol"]=="last_causal3" and
                    s["source_sha256"]==design["source_sha256"] and
                    s["manifest_sha256"]==fair.sha256(manifest_path),
                    f"{base}: original baseline provenance mismatch")
    # Input source hash and directory emptiness verified; all writes now under
    # fresh output path, with marker until the complete task finishes.
    out.mkdir(parents=True,exist_ok=False)
    marker=out/"INCOMPLETE_RUN.txt"
    marker.write_text("Run started; results are NOT valid until this marker disappears.\n",encoding="utf-8")
    complete=set(args.folds)==set(FOLDS) and set(args.seeds)==set(SEEDS) and set(args.models)==set(MODELS)
    rows=[]
    try:
        need_fit=bool(set(args.models)&{"zscore","isolation_forest","one_class_svm"})
        source_df,date_col=fair._load_source(source) if need_fit else (None,None)
        for fold in args.folds:
            ff=f"fold_{fold:02d}"
            print(f"[{ff}] Loading frozen labels / verifying model parity...",flush=True)
            labels=load_prepared_labels(root,design,fold)
            data=None
            if need_fit:
                fd=fair.fold_data(source_df,date_col,design["folds"][fold-1])
                data=fair.verify_and_use_prepared_arrays(root/PREFIX/"walkforward_prepared_01"/ff,
                                                         design["folds"][fold-1],fd)
                del fd
                require(np.array_equal(data.y_validation,labels["validation"][0]) and
                        np.array_equal(data.y_test,labels["test"][0]),
                        f"{ff}: reconstructed labels differ from frozen labels")
            for model in args.models:
                print(f"[{ff}] {model}",flush=True)
                if model in BASELINES:
                    archived=validate_original_report(root,fold,model,design)
                    if model=="training_median":
                        rows.append(median_one(root,fold,archived,design,labels))
                    elif model=="arima_garch":
                        rows.append(external_arima(root,fold,archived,labels))
                    else:
                        rows.append(archived_sklearn(root,fold,model,data,archived))
                elif model in ("lstm_mae","lstm_gmm"):
                    # Read each pair once per fold, retaining only requested model rows.
                    if not any((r["fold"]==ff and r["model"]=="lstm_mae") for r in rows):
                        pair=neural_runs(root,fold,args.seeds,labels)
                        rows.extend(r for r in pair if r["model"] in args.models)
                else:
                    raise AuditFailure(f"Unknown model {model}")
            del data,labels
            gc.collect()
        fold_rows,model_rows,wins=summarize(rows,args.folds,args.seeds,args.models)
        require(len(fold_rows)==len(args.folds)*len(args.models),
                "Incomplete seven-configuration/fold coverage")
        require(len(rows)==len(args.folds)*(len(set(args.models)-{"lstm_mae","lstm_gmm"})+
                       len(set(args.models)&{"lstm_mae","lstm_gmm"})*len(args.seeds)),
                "Unexpected run count; duplicates or missing neural runs")
        write_csv(out/"per_run_validation_and_test_metrics.csv",rows)
        write_csv(out/"fold_mean_validation_and_test_metrics.csv",fold_rows)
        write_csv(out/"seven_model_validation_F1_comparison.csv",model_rows)
        write_csv(out/"exploratory_validation_F1_family_leaders.csv",wins)
        (out/"PHASE6I_RESULTS.md").write_text(make_markdown(model_rows,wins,complete),encoding="utf-8")
        provenance={"phase":"6I","status":"completed_full" if complete else "completed_subset_NOT_FINAL",
                    "protocol":"last_causal3","threshold_selection":"maximize_validation_balanced_accuracy",
                    "tie_policy":"smallest_exact_score_attaining_max_BA",
                    "validation_F1":"assessed_only_at_BA_threshold; optional exploratory model-family ranking",
                    "frozen_model_recipes":True,"retraining_LSTM":False,"refitting_GMM":False,
                    "refitting_baselines_for_validation_score_recovery":need_fit,
                    "folds":args.folds,"seeds":args.seeds,"models":args.models,"rows":len(rows),
                    "source_sha256":fair.sha256(source),"manifest_sha256":fair.sha256(manifest_path),
                    "original_experiments_unchanged":True,
                    "training_median_validation_F1_from_canonical_confusion_only":True,
                    "classical_baselines_reconstructed_with_exact_original_test_parity":True,
                    "disclaimer":"These are proxy-label comparisons with dependence among overlapping sequences/folds; no significance claims."}
        (out/"phase6i_summary.json").write_text(json.dumps(provenance,indent=2,allow_nan=False),encoding="utf-8")
        marker.unlink()
        print(f"PHASE 6I {'FULL' if complete else 'SUBSET'} PASS: {len(rows)} records, {len(fold_rows)} fold/model rows, 7-model report written to {out}",flush=True)
        return 0
    except BaseException:
        print(f"PHASE 6I FAILED: output marked incomplete at {out}",file=sys.stderr,flush=True)
        raise


if __name__=="__main__":
    try:
        raise SystemExit(cli())
    except (AuditFailure,fair.FairnessError,FileNotFoundError,ValueError,KeyError) as exc:
        print(f"PHASE 6I AUDIT ERROR: {exc}",file=sys.stderr)
        raise SystemExit(2)
