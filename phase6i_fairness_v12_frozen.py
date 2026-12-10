"""Phase 6: validation-BA-calibrated walk-forward baselines.

Safety rules:
 * One fixed, training-only feature scaler and unsupervised fits per fold.
 * Only validation labels select a binary classification threshold.
 * Same `last_causal3` target and held-out fold boundaries as Phase 6F.
 * Continuous scores always mean HIGHER = MORE ANOMALOUS.
 * Never mutates archived Exp04 or the prepared Phase 6F artifacts.
 * Refuses to emit metrics if source, sequence or proxy-count checks fail.

See docs/experiments/phase6/README_BASELINE_FAIRNESS.md before running on actual data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from sklearn import __version__ as SKLEARN_VERSION
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

FEATURES = (
    "log_return", "range_pct", "body_pct", "upper_wick_pct",
    "lower_wick_pct", "rolling_volatility", "rolling_mean_return",
)
EXPECTED_PROTOCOL = "last_causal3"
EXPECTED_SEQ_LENGTH = 60
DEFAULT_MODELS = ("zscore", "isolation_forest", "one_class_svm", "training_median")
EXTERNAL_MODEL_IDS = ("arima_garch", "lstm_raw_mae", "lstm_gmm_nll")


class FairnessError(ValueError):
    """Fail closed rather than report metrics for mismatched data."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(2 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_check(m: Mapping[str, Any], *, expected_folds: int = 5) -> None:
    """Validate the documented Phase 6F design before reading any data."""
    if m.get("phase") != "6F" or m.get("protocol") != EXPECTED_PROTOCOL:
        raise FairnessError("Wrong experiment: need Phase 6F, last_causal3.")
    if list(m.get("features", [])) != list(FEATURES):
        raise FairnessError("Feature schema/order disagrees with Phase 6 dataset.")
    if m.get("sequence_length") != EXPECTED_SEQ_LENGTH:
        raise FairnessError("Expected 60-candle sequences.")
    folds = m.get("folds", [])
    if len(folds) != expected_folds:
        raise FairnessError(f"Expected {expected_folds} folds; found {len(folds)}.")
    src = m.get("source_sha256", "")
    if len(src) != 64:
        raise FairnessError("Missing corrected-data source fingerprint.")
    previous_train_end = 0
    previous_test_end = -1
    for i, f in enumerate(folds, 1):
        if f.get("fold") != i or f.get("fold_id") != f"fold_{i:02d}":
            raise FairnessError(f"Fold ordering mismatch at index {i}.")
        parts = f["parts"]
        bounds = [parts[name]["row_bounds"] for name in ("train", "validation", "test")]
        a, b, c = bounds
        if not (a[0] == 0 and a[1] == b[0] and b[1] == c[0] and c[1] > c[0]):
            raise FairnessError(f"Nonchronological/crossing partition bounds in fold {i}.")
        if i > 1 and a[1] <= previous_train_end:
            raise FairnessError("Expanding train partition is not strictly increasing.")
        if i > 1 and c[0] < previous_test_end:
            raise FairnessError("Overlapping test periods; unexpected walk-forward design.")
        previous_train_end, previous_test_end = a[1], c[1]
        for name, (start, end) in zip(("train", "validation", "test"), bounds):
            item = parts[name]
            if item["rows"] != end - start or item["sequences"] <= 0:
                raise FairnessError(f"Unexpected {name} row/sequence count in fold {i}.")
            if not (0 <= item["proxy_positive"] <= item["sequences"]):
                raise FairnessError("Proxy-label count out of bounds.")
            if abs(item["proxy_prevalence"] - item["proxy_positive"] / item["sequences"]) > 1e-9:
                raise FairnessError("Proxy prevalence does not match positive count.")
        if not all(k in f["train_proxy_thresholds"] for k in ("extreme_return", "range_expansion", "volatility_burst")):
            raise FairnessError("Missing training-derived causal proxy thresholds.")


def _binary(y: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(y).reshape(-1)
    if x.size == 0 or not np.isin(x, [0, 1]).all():
        raise FairnessError(f"{name} must contain 0/1 labels and be nonempty.")
    return x.astype(np.int8, copy=False)


def select_balanced_accuracy_threshold(y_valid: np.ndarray, score_valid: np.ndarray) -> dict:
    """Exact validation BA maximum over all score cutoffs, O(n log n).

    Comparator is score >= cutoff. BA ties choose the SMALLEST cutoff,
    matching the original Phase 6F shared-threshold policy. Includes all-negative.
    A candidate threshold is a unique score (or nextafter(max, +inf)).
    """
    y = _binary(y_valid, "validation labels")
    s = np.asarray(score_valid, dtype=np.float64).reshape(-1)
    if len(y) != len(s) or not np.isfinite(s).all():
        raise FairnessError("Validation labels/scores mismatch or nonfinite scores.")
    P, N = int(y.sum()), int(len(y) - y.sum())
    if P == 0 or N == 0:
        raise FairnessError("Validation partition requires BOTH classes for Balanced Accuracy.")
    if not np.isfinite(np.nextafter(s.max(), np.inf)):
        raise FairnessError("Scores too close to float64 upper bound for a safe threshold.")

    order = np.argsort(-s, kind="mergesort")
    sorted_s, sorted_y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(sorted_s) != 0), len(s) - 1]
    tp = np.cumsum(sorted_y)[last].astype(np.float64)
    fp = (last + 1).astype(np.float64) - tp
    ba = (tp / P + (N - fp) / N) / 2.0
    candidate_ba = np.r_[0.5, ba]
    candidate_t = np.r_[np.nextafter(s.max(), np.inf), sorted_s[last]]
    # Last maximum = smallest score among exact BA maximizers. This is the
    # original Phase 6F threshold tie-rule. Do not use isclose(1e-12), which
    # could treat an objectively lower BA as tied and alter the threshold.
    best = np.flatnonzero(candidate_ba == candidate_ba.max())[-1]
    cutoff = float(candidate_t[best])
    return {
        "threshold": cutoff,
        "validation_balanced_accuracy": float(candidate_ba[best]),
        "validation_predicted_positives": int((s >= cutoff).sum()),
        "selection_objective": "maximum_validation_balanced_accuracy",
        "score_direction": "higher_is_more_anomalous",
        "decision_rule": "score >= threshold",
        "tie_break": "smallest_score_attaining_maximum_BA",
        "candidate_count": int(len(candidate_t)),
    }


def evaluate(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    y = _binary(y_true, "test labels")
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    if len(y) != len(s) or not np.isfinite(s).all():
        raise FairnessError("Test labels/scores mismatch or nonfinite scores.")
    if np.unique(y).size != 2:
        raise FairnessError("Test partition requires both classes for ROC-AUC.")
    pred = s >= threshold
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n_test": int(len(y)), "positives": int(y.sum()),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": (recall + (tn / (tn + fp))) / 2,
        "roc_auc": float(roc_auc_score(y, s)),
        "average_precision": float(average_precision_score(y, s)),
    }


@dataclass(frozen=True)
class FoldData:
    X_train: np.ndarray
    X_validation: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_validation: np.ndarray
    y_test: np.ndarray
    test_end: np.ndarray
    valid_end: np.ndarray
    train_rows_scaled: np.ndarray


def _load_source(path: Path, features: tuple[str, ...] = FEATURES):
    import pandas as pd
    if path.suffix.lower() == ".parquet":
        try:
            df = pd.read_parquet(path)
        except ImportError as e:
            raise FairnessError("Parquet support missing. Install pyarrow in your venv.") from e
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise FairnessError("Source must be the corrected .parquet (or synthetic-test .csv).")
    needed = set(features) | {"segment_id"}
    if not needed.issubset(df.columns):
        raise FairnessError(f"Missing required columns {sorted(needed - set(df.columns))}.")
    date_col = "Date" if "Date" in df.columns else "date" if "date" in df.columns else None
    if date_col is None:
        raise FairnessError("Missing Date timestamp column; don't infer row order alone.")
    df[date_col] = pd.to_datetime(df[date_col], utc=True, errors="raise")
    if df[date_col].isna().any() or df[date_col].duplicated().any() or not df[date_col].is_monotonic_increasing:
        raise FairnessError("Timestamp quality guard failed: missing/duplicate/unordered Date.")
    data = df.loc[:, features].to_numpy(dtype=np.float64)
    if not np.isfinite(data).all():
        raise FairnessError("Nonfinite feature values in corrected source.")
    return df, date_col


def _make_windows(raw_part, scaled_part: np.ndarray, fold_part: dict,
                  thresholds: dict, date_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gap-aware sequences; label final candle only, no flash/future.

    Uses BOTH 5-minute continuity and segment_id constancy. Confirms sequence
    length, per-fold positive counts and timestamps against saved design.
    """
    dates = raw_part[date_col].to_numpy(dtype="datetime64[ns]")
    segments = raw_part["segment_id"].to_numpy()
    breaks = np.r_[True, (np.diff(dates) != np.timedelta64(5, "m")) | (segments[1:] != segments[:-1])]
    indices = np.arange(len(raw_part))
    last_break = np.maximum.accumulate(np.where(breaks, indices, 0))
    end = indices[indices - last_break + 1 >= EXPECTED_SEQ_LENGTH]
    if len(end) != fold_part["sequences"]:
        raise FairnessError(f"Window mismatch: got {len(end)}, expected {fold_part['sequences']} (check segmentation).")
    index = end[:, None] - np.arange(EXPECTED_SEQ_LENGTH - 1, -1, -1)[None, :]
    X = scaled_part[index].astype(np.float32, copy=False)
    vals = raw_part.iloc[end]
    labels = (
        (np.abs(vals["log_return"].to_numpy(dtype=float)) > thresholds["extreme_return"])
        | (vals["range_pct"].to_numpy(dtype=float) > thresholds["range_expansion"])
        | (vals["rolling_volatility"].to_numpy(dtype=float) > thresholds["volatility_burst"])
    ).astype(np.int8)
    if int(labels.sum()) != fold_part["proxy_positive"]:
        raise FairnessError(
            f"Proxy-positive mismatch: got {labels.sum()}, expected {fold_part['proxy_positive']}. "
            "STOP: check source, flags, threshold comparison and last-candle indexing."
        )
    ends = raw_part[date_col].iloc[end].dt.strftime("%Y-%m-%dT%H:%M:%S%z").to_numpy()
    return X, labels, ends


def fold_data(df, date_col: str, f: dict) -> FoldData:
    # The saved Phase 6F design uses timestamps like
    # "2023-11-06 21:30:00+00:00", while pandas Timestamp.isoformat()
    # emits "2023-11-06T21:30:00+00:00". Compare exact UTC instants,
    # never the first N characters or timezone-naive date strings.
    import pandas as pd
    splits = {}
    parts = f["parts"]
    for name in ("train", "validation", "test"):
        a, b = parts[name]["row_bounds"]
        part = df.iloc[a:b]
        if len(part) != parts[name]["rows"]:
            raise FairnessError(f"Incorrect row bounds for {f['fold_id']} {name}.")
        try:
            expected_start = pd.Timestamp(parts[name]["start"])
            expected_end = pd.Timestamp(parts[name]["end"])
        except (ValueError, TypeError) as exc:
            raise FairnessError(f"Invalid manifest timestamp in {f['fold_id']} {name}.") from exc
        if expected_start.tzinfo is None or expected_end.tzinfo is None:
            raise FairnessError(f"Timezone missing from manifest boundary in {f['fold_id']} {name}.")
        actual_start = pd.Timestamp(part[date_col].iloc[0])
        actual_end = pd.Timestamp(part[date_col].iloc[-1])
        expected_start = expected_start.tz_convert("UTC")
        expected_end = expected_end.tz_convert("UTC")
        if actual_start != expected_start or actual_end != expected_end:
            raise FairnessError(
                f"Timestamp range mismatch in {f['fold_id']} {name}: "
                f"expected [{expected_start.isoformat()} .. {expected_end.isoformat()}], "
                f"got [{actual_start.isoformat()} .. {actual_end.isoformat()}]."
            )
        splits[name] = part
    scaler = RobustScaler().fit(splits["train"].loc[:, list(FEATURES)].to_numpy(dtype=np.float64))
    scaled_rows = {name: scaler.transform(split.loc[:, list(FEATURES)].to_numpy(dtype=np.float64))
                   for name, split in splits.items()}
    result = {name: _make_windows(splits[name], scaled_rows[name], parts[name], f["train_proxy_thresholds"], date_col)
              for name in ("train", "validation", "test")}
    return FoldData(result["train"][0], result["validation"][0], result["test"][0],
                    result["train"][1], result["validation"][1], result["test"][1],
                    result["test"][2], result["validation"][2], scaled_rows["train"])


def verify_and_use_prepared_arrays(
    prepared_fold: Path, fold_manifest: Mapping[str, Any], fd: FoldData,
) -> FoldData:
    """Verify exact saved Phase 6F tensors/labels, and score those tensors.

    The v1.1 independent window builder checks counts/timestamps/labels, but
    count agreement alone cannot prove it recreated the identical scaled
    arrays used by the LSTM. Source parquet, tensor, and label hashes must
    all match before a fair comparison can be reported. A small tolerance
    is allowed only for independent preprocessing regeneration checks;
    the ORIGINAL saved arrays are used for downstream model scoring.
    """
    import pandas as pd
    parts = fold_manifest["parts"]
    x_saved: dict[str, np.ndarray] = {}
    y_saved: dict[str, np.ndarray] = {}
    for split in ("train", "validation", "test"):
        item = parts[split]
        path = prepared_fold / "sequences" / f"X_{split}.npy"
        label_path = prepared_fold / "labels" / f"{split}_labels.csv"
        if not path.is_file() or not label_path.is_file():
            raise FairnessError(f"Missing frozen Phase 6F {split} array/label: {prepared_fold}")
        if sha256(path) != item["sequence_sha256"]:
            raise FairnessError(f"Prepared {split} tensor SHA-256 mismatch; stop.")
        if sha256(label_path) != item["label_sha256"]:
            raise FairnessError(f"Prepared {split} proxy-label SHA-256 mismatch; stop.")
        X = np.load(path, mmap_mode="r", allow_pickle=False)
        regenerated = getattr(fd, "X_" + split)
        if X.shape != (item["sequences"], EXPECTED_SEQ_LENGTH, len(FEATURES)) or X.shape != regenerated.shape:
            raise FairnessError(f"Prepared {split} tensor shape differs from regenerated fold.")
        if not np.isfinite(X).all():
            raise FairnessError(f"Nonfinite prepared {split} tensor values.")
        maxdiff = float(np.max(np.abs(np.asarray(X, dtype=np.float32) - regenerated)))
        if maxdiff > 1e-6:
            raise FairnessError(
                f"Prepared {split} values differ from regenerated preprocessing "
                f"(max absolute diff={maxdiff:g}); inspect before comparison."
            )
        labels = pd.read_csv(label_path)
        if "last_causal3" not in labels or "end_timestamp" not in labels or len(labels) != item["sequences"]:
            raise FairnessError(f"Prepared {split} label columns/count invalid.")
        y = _binary(labels["last_causal3"].to_numpy(), f"prepared {split} labels")
        if not np.array_equal(y, getattr(fd, "y_" + split)):
            raise FairnessError(f"Regenerated {split} proxy labels disagree with saved Phase 6F labels.")
        if split in ("validation", "test"):
            expected_end = pd.to_datetime(getattr(fd, "valid_end" if split=="validation" else "test_end"), utc=True)
            actual_end = pd.to_datetime(labels["end_timestamp"], utc=True)
            if not np.array_equal(expected_end.to_numpy(), actual_end.to_numpy()):
                raise FairnessError(f"Prepared {split} sequence endpoints/order mismatch.")
        x_saved[split] = X
        y_saved[split] = y
    return FoldData(x_saved["train"], x_saved["validation"], x_saved["test"],
                    y_saved["train"], y_saved["validation"], y_saved["test"],
                    fd.test_end, fd.valid_end, fd.train_rows_scaled)


def score_model(model_id: str, fd: FoldData, *, seed: int, ocsvm_cap: int,
                iforest_trees: int) -> tuple[np.ndarray, np.ndarray, dict]:
    tr, va, te = fd.X_train, fd.X_validation, fd.X_test
    flat_tr = tr.reshape(len(tr), -1)
    flat_va = va.reshape(len(va), -1)
    flat_te = te.reshape(len(te), -1)
    if model_id == "zscore":
        # Same sequence-feature definition as archived Z-score: max over T x F.
        # Train-only moment estimates and no predefined 2.5/3.0/3.5 cutoff.
        mean = fd.train_rows_scaled.mean(axis=0)
        scale = fd.train_rows_scaled.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        calc = lambda x: np.max(np.abs((x.astype(np.float64) - mean) / scale), axis=(1, 2))
        return calc(va), calc(te), {"model": model_id, "input": "60x7 train-standardized", "score": "max_abs_z", "fit": "training_only"}
    if model_id == "training_median":
        # RobustScaler median is zero; use explicit train median in case of drift.
        med = np.median(fd.train_rows_scaled, axis=0)
        calc = lambda x: np.mean(np.abs(x.astype(np.float64) - med), axis=(1, 2))
        return calc(va), calc(te), {"model": model_id, "input": "60x7 scaled", "score": "mean_abs_error_to_training_median", "fit": "training_only"}
    if model_id == "isolation_forest":
        model = IsolationForest(n_estimators=iforest_trees, random_state=seed,
                                contamination="auto", max_samples="auto", n_jobs=-1)
        model.fit(flat_tr)
        return -model.score_samples(flat_va), -model.score_samples(flat_te), {
            "model": model_id, "input": "flattened_60x7", "score": "negative_score_samples",
            "trees": iforest_trees, "random_state": seed, "fit_rows": len(tr), "fit": "training_only",
        }
    if model_id == "one_class_svm":
        rng = np.random.default_rng(seed)
        nfit = min(ocsvm_cap, len(flat_tr))
        idx = np.sort(rng.choice(len(flat_tr), size=nfit, replace=False)) if nfit < len(flat_tr) else np.arange(len(flat_tr))
        model = OneClassSVM(kernel="rbf", nu=0.05, gamma="auto")
        model.fit(flat_tr[idx])
        return -model.decision_function(flat_va).reshape(-1), -model.decision_function(flat_te).reshape(-1), {
            "model": model_id, "input": "flattened_60x7", "score": "negative_decision_function",
            "kernel": "rbf", "nu": 0.05, "gamma": "auto", "subsample_seed": seed,
            "fit_rows": nfit, "fit_rows_available": len(tr), "subsample_cap": ocsvm_cap,
            "limitation": "Training-only subsample for computational tractability; disclose against full-training models.",
        }
    raise FairnessError(f"Unknown model: {model_id}")


def _external_score(folder: Path, fold_id: str, model_id: str, partition: str,
                    expected_end: np.ndarray) -> np.ndarray:
    """Strict timestamp join: score CSV must have end_timestamp and score columns."""
    import pandas as pd
    path = folder / fold_id / f"{model_id}_{partition}.csv"
    if not path.exists():
        raise FairnessError(f"External score file missing: {path}")
    data = pd.read_csv(path)
    if "end_timestamp" not in data or "score" not in data:
        raise FairnessError(f"Expected end_timestamp,score columns in {path}.")
    if data["end_timestamp"].duplicated().any() or len(data) != len(expected_end):
        raise FairnessError(f"Missing/extra/duplicated external score endpoints: {path}")
    expected = pd.to_datetime(expected_end, utc=True)
    received = pd.to_datetime(data["end_timestamp"], utc=True)
    # Strict one-to-one matching in exact sequence-end timestamp order.
    if not np.array_equal(expected.to_numpy(), received.to_numpy()):
        raise FairnessError(f"External score timestamps/order do not match Phase 6F: {path}")
    s = data["score"].to_numpy(dtype=np.float64)
    if not np.isfinite(s).all():
        raise FairnessError(f"Nonfinite external scores: {path}")
    return s


def _record_model(out_dir: Path, fold_id: str, model_id: str,
                  fd: FoldData, vs: np.ndarray, ts: np.ndarray,
                  recipe: dict, *, write: bool) -> dict:
    selected = select_balanced_accuracy_threshold(fd.y_validation, vs)
    metrics = evaluate(fd.y_test, ts, selected["threshold"])
    rec = {
        "fold": fold_id, "model": model_id, "protocol": EXPECTED_PROTOCOL,
        "n_validation": len(fd.y_validation), "validation_positives": int(fd.y_validation.sum()),
        "threshold_selection": selected, "test_metrics": metrics,
        "recipe": recipe,
    }
    if write:
        dest = out_dir / fold_id / f"{model_id}.json"
        pred = out_dir / fold_id / f"{model_id}_test_predictions.npz"
        if dest.exists() or pred.exists():
            raise FairnessError(f"Output already exists, refusing to overwrite: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf8") as fh:
            json.dump(rec, fh, indent=2, allow_nan=False)
        np.savez_compressed(pred, end_timestamp=fd.test_end, y_true=fd.y_test,
                            score=np.asarray(ts), y_pred=np.asarray(ts) >= selected["threshold"])
    return rec


def reuse_canonical_training_median(
    reference_path: Path, fold_manifest: Mapping[str, Any], fd: FoldData,
) -> dict:
    """Reuse the ORIGINAL Phase 6F per-fold median report, with hash/count checks.

    The original 25-run walk-forward evaluated its median baseline using
    `src.experiments.phase6.median_baseline`. Our independent v1.1 runner
    instead used medians of scaled training ROWS and picked a different
    BA tie-break. Do not replace the canonical study baseline with a new
    non-equivalent implementation. No refitting or test-label tuning occurs.

    `metrics.json` includes metrics but not score arrays. We intentionally
    don't fabricate test predictions in the new output directory.
    """
    if not reference_path.is_file():
        raise FairnessError(f"Canonical Phase 6F median metrics not found: {reference_path}")
    original = json.loads(reference_path.read_text(encoding="utf8"))
    if original.get("protocol") != EXPECTED_PROTOCOL or original.get("model") != "per_feature_training_median_reconstruction":
        raise FairnessError("Original median model/protocol mismatch.")
    parts = fold_manifest["parts"]
    for split in ("train", "validation", "test"):
        if original.get("inputs_sha256", {}).get(split) != parts[split].get("sequence_sha256"):
            raise FairnessError(f"Canonical median {split} tensor SHA mismatch.")
        if original.get("n_" + split) != parts[split]["sequences"]:
            raise FairnessError(f"Canonical median {split} sequence count mismatch.")
    for split in ("validation", "test"):
        if original.get(f"{split}_labels_sha256") != parts[split].get("label_sha256"):
            raise FairnessError(f"Canonical median {split} label SHA mismatch.")
    if original.get("selection_objective") != "validation_balanced_accuracy" or original.get("decision_rule") != "score >= threshold":
        raise FairnessError("Canonical median was not calibrated by validation BA.")
    if original.get("selection", {}).get("tie_rule") != "smallest score attaining maximum BA":
        raise FairnessError("Canonical median tie policy differs from original 6F method.")
    m = original.get("test_metrics", {})
    for key in ("TP", "TN", "FP", "FN"):
        if not isinstance(m.get(key), int) or m[key] < 0:
            raise FairnessError(f"Invalid canonical median confusion entry: {key}.")
    tp, tn, fp, fn = [m[k] for k in ("TP", "TN", "FP", "FN")]
    if (tp + fn != int(fd.y_test.sum()) or tn + fp != int(len(fd.y_test) - fd.y_test.sum())
            or tp + tn + fp + fn != len(fd.y_test)):
        raise FairnessError("Canonical median confusion matrix doesn't match the prepared labels.")
    normalized = {
        "n_test": int(len(fd.y_test)), "positives": int(fd.y_test.sum()),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        **{key: float(m[key]) for key in (
            "precision", "recall", "f1", "balanced_accuracy", "roc_auc", "average_precision")},
    }
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    ba = (r + tn/(tn+fp)) / 2
    for metric, computed in (("precision", p), ("recall", r), ("f1", f1), ("balanced_accuracy", ba)):
        if not np.isclose(normalized[metric], computed, rtol=0, atol=1e-12):
            raise FairnessError(f"Canonical median {metric} disagrees with confusion matrix.")
    for metric in ("roc_auc", "average_precision"):
        if not np.isfinite(normalized[metric]) or not 0 <= normalized[metric] <= 1:
            raise FairnessError(f"Invalid canonical median {metric}.")
    v = original["selection"]
    if v.get("candidates") != parts["validation"]["sequences"]:
        raise FairnessError("Canonical median validation-candidate count mismatch.")
    if not np.isfinite(float(v["threshold"])) or not 0 <= float(v["balanced_accuracy"]) <= 1:
        raise FairnessError("Canonical median validation-selection result invalid.")
    return {
        "fold": fold_manifest["fold_id"], "model": "training_median", "protocol": EXPECTED_PROTOCOL,
        "n_validation": len(fd.y_validation), "validation_positives": int(fd.y_validation.sum()),
        "threshold_selection": {
            "threshold": float(v["threshold"]),
            "validation_balanced_accuracy": float(v["balanced_accuracy"]),
            "validation_predicted_positives": int(v["TP"] + v["FP"]),
            "selection_objective": "maximum_validation_balanced_accuracy",
            "score_direction": "higher_is_more_anomalous",
            "decision_rule": "score >= threshold",
            "tie_break": "smallest_score_attaining_maximum_BA",
            "candidate_count": int(v["candidates"]),
        },
        "test_metrics": normalized,
        "recipe": {
            "model": "training_median", "fit": "canonical_Phase6F_reuse_not_refitted",
            "source": str(reference_path), "source_sha256": sha256(reference_path),
            "note": "Exact originally reported BA-calibrated median metrics. The canonical report does NOT include test score arrays; no prediction NPZ is fabricated.",
        },
    }


def save_canonical_model_record(out: Path, fold_id: str, record: dict) -> None:
    path = out / fold_id / "training_median.json"
    if path.exists():
        raise FairnessError(f"Output already exists, refusing overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=Path.cwd())
    ap.add_argument("--manifest", type=Path, help="Override walkforward_design_manifest.json")
    ap.add_argument("--source", type=Path, help="Override corrected source parquet for synthetic testing")
    ap.add_argument("--out", type=Path, help="Output directory; must not already exist")
    ap.add_argument("--preflight", action="store_true", help="Manifest-only validation (no model fitting/writes)")
    ap.add_argument("--run", action="store_true", help="Explicitly authorize baseline fitting and output writes")
    ap.add_argument("--folds", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    ap.add_argument("--iforest-trees", type=int, default=200)
    ap.add_argument("--ocsvm-cap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--external-scores-root", type=Path, help="Optional score exports for ARIMA-GARCH/LSTM models")
    ap.add_argument("--canonical-median-root", type=Path,
                    help="Original Phase 6F run root holding fold_XX/median/metrics.json")
    ap.add_argument("--skip-source-hash", action="store_true", help="FOR TESTS ONLY: allow synthetic CSV")
    args = ap.parse_args(argv)
    root = args.repo_root.resolve()
    manifest = args.manifest or root / "reproduction/phase6/walkforward_prepared_01/walkforward_design_manifest.json"
    m = json.loads(manifest.read_text(encoding="utf8"))
    manifest_check(m)
    ids = {f["fold"] for f in m["folds"]}
    if not args.folds or len(set(args.folds)) != len(args.folds) or any(i not in ids for i in args.folds):
        raise FairnessError("--folds must contain unique indices 1..5.")
    if len(set(args.models)) != len(args.models) or any(x not in DEFAULT_MODELS + EXTERNAL_MODEL_IDS for x in args.models):
        raise FairnessError("Unrecognized/duplicate --models entry.")
    if any(x in EXTERNAL_MODEL_IDS for x in args.models) and not args.external_scores_root:
        raise FairnessError("External model selected; supply --external-scores-root with timestamp-aligned scores.")
    if args.ocsvm_cap < 100 or args.iforest_trees < 10:
        raise FairnessError("Invalid training cap/tree count.")
    print(f"VALIDATED Phase 6F manifest: protocol={m['protocol']}, folds={len(m['folds'])}, source_sha256={m['source_sha256']}")
    for f in m["folds"]:
        print(f"  {f['fold_id']}: train/val/test sequences " + "/".join(str(f['parts'][p]['sequences']) for p in ('train','validation','test')))
    if args.preflight:
        return 0
    if not args.run:
        raise FairnessError("No evaluation performed. Use --preflight, or explicitly pass --run AFTER walk-forward.")

    source = args.source or root / "reproduction/phase6/corrected_dataset_01/xauusd_5m_processed_corrected.parquet"
    if not source.exists():
        raise FairnessError(f"Source missing: {source}")
    actual_hash = sha256(source)
    if actual_hash != m["source_sha256"] and not args.skip_source_hash:
        raise FairnessError(f"Corrected source SHA256 mismatch: {actual_hash}. Refusing scoring.")
    if args.skip_source_hash and source.suffix != ".csv":
        raise FairnessError("--skip-source-hash is only permitted for synthetic CSV tests.")
    if not args.out:
        raise FairnessError("Explicit --out is required to protect existing artifacts.")
    out = args.out.resolve()
    if out.exists():
        raise FairnessError(f"Output path already exists (no overwrites): {out}")
    if out == root or str(out).startswith(str((root / 'reproduction/phase6/walkforward_runs_01').resolve())):
        raise FairnessError("Cannot write into the in-progress walk-forward runs.")

    df, date_col = _load_source(source)
    if len(df) < max(m["folds"][-1]["parts"]["test"]["row_bounds"]):
        raise FairnessError("Corrected source contains fewer rows than the fold design.")
    all_rows = []
    started = time.time()
    try:
        for fold_number in args.folds:
            f = m["folds"][fold_number - 1]
            print(f"Preparing {f['fold_id']} / validating labels and boundaries...", flush=True)
            fd = fold_data(df, date_col, f)
            if not args.skip_source_hash:
                # Synthetic CSV tests have no saved Phase 6F tensors. All
                # REAL evaluations must verify and then use the frozen arrays.
                prepared_fold = root / "reproduction/phase6/walkforward_prepared_01" / f["fold_id"]
                fd = verify_and_use_prepared_arrays(prepared_fold, f, fd)
            for model_id in args.models:
                print(f"  Scoring {model_id}...", flush=True)
                if model_id == "training_median" and not args.skip_source_hash:
                    canonical_root = args.canonical_median_root or (root / "reproduction/phase6/walkforward_runs_01")
                    canonical_file = canonical_root / f["fold_id"] / "median" / "metrics.json"
                    record = reuse_canonical_training_median(canonical_file, f, fd)
                    save_canonical_model_record(out, f["fold_id"], record)
                    all_rows.append({"fold": f["fold_id"], "model": model_id,
                        "validation_balanced_accuracy": record["threshold_selection"]["validation_balanced_accuracy"],
                        "threshold": record["threshold_selection"]["threshold"], **record["test_metrics"]})
                    continue
                if model_id in EXTERNAL_MODEL_IDS:
                    vs = _external_score(args.external_scores_root, f["fold_id"], model_id,
                                         "validation", fd.valid_end)
                    ts = _external_score(args.external_scores_root, f["fold_id"], model_id,
                                         "test", fd.test_end)
                    recipe = {"model": model_id, "fit": "external_scores_not_refitted", "source": "timestamp-aligned CSV", "note": "Verify train-only fit separately"}
                else:
                    vs, ts, recipe = score_model(model_id, fd, seed=args.seed,
                        ocsvm_cap=args.ocsvm_cap, iforest_trees=args.iforest_trees)
                record = _record_model(out, f["fold_id"], model_id, fd, vs, ts, recipe, write=True)
                all_rows.append({"fold": f["fold_id"], "model": model_id,
                    "validation_balanced_accuracy": record["threshold_selection"]["validation_balanced_accuracy"],
                    "threshold": record["threshold_selection"]["threshold"], **record["test_metrics"]})
                del vs, ts
            del fd
    except BaseException:
        print("INCOMPLETE RUN: the output directory is partial; do not use it as final results.", file=sys.stderr)
        raise
    out.mkdir(parents=True, exist_ok=True)
    with (out / "fold_model_metrics.csv").open("w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    summary = {
        "status": "completed", "protocol": EXPECTED_PROTOCOL,
        "threshold_selection": "validation_BA_exact_unique_score_sweep",
        "source_path": str(source), "source_sha256": actual_hash,
        "manifest_sha256": sha256(manifest), "sklearn_version": SKLEARN_VERSION,
        "folds": args.folds, "models": args.models,
        "config": {"seed": args.seed, "iforest_trees": args.iforest_trees,
                   "ocsvm_cap": args.ocsvm_cap,
                   "canonical_median_root": str(args.canonical_median_root or root / "reproduction/phase6/walkforward_runs_01")},
        "seconds": time.time() - started,
        "caveats": [
            "Source sequences and proxy counts were checked against the Phase 6F design manifest.",
            "Production training_median rows reuse original Phase 6F saved reports, verified by input/label hashes; no median prediction scores are regenerated.",
            "Not a re-evaluation of historical original_any60 labels or Exp04 training provenance.",
            "One-Class SVM defaults to a training-only subsample; disclose reduced fit rows.",
            "ARIMA-GARCH and LSTM are external-score adapters; provenance must be audited separately.",
            "No statistical significance or independence claims are made by this runner.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    print(f"WROTE {len(all_rows)} fold/model results under {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FairnessError, FileNotFoundError) as e:
        print(f"BASELINE FAIRNESS ERROR: {e}", file=sys.stderr)
        raise SystemExit(2)
