#!/usr/bin/env python3
"""Phase 7: collect Phase 6F–6I evidence into an immutable-by-convention ZIP.

Uses Python standard library only. Does not rerun/retune model experiments.
Works from a WSL checkout of datasci2-thesis.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

VERSION = "1.1.0"
PHASE6 = Path("reproduction/phase6")
FOLDS = (1, 2, 3, 4, 5)
SEEDS = (42, 123, 456, 789, 2026)
MODELS = ("zscore", "training_median", "isolation_forest", "one_class_svm", "arima_garch", "lstm_mae", "lstm_gmm")
BASELINE_DIRS = {
    "zscore_median": "baseline_fairness_zscore_median_5folds_01",
    "iforest": "baseline_fairness_iforest_5folds_01",
    "ocsvm": "baseline_fairness_ocsvm_5folds_01",
    "arima": "baseline_fairness_arima_garch_compact_5folds_01",
}
ACTIVE_DIRS = {
    "phase6f_prepared": "walkforward_prepared_01",
    "phase6f_runs": "walkforward_runs_01",
    "phase6f_walkforward_report": "walkforward_report_final_25runs",
    "baseline_zscore_median": BASELINE_DIRS["zscore_median"],
    "baseline_iforest": BASELINE_DIRS["iforest"],
    "baseline_ocsvm": BASELINE_DIRS["ocsvm"],
    "baseline_arima": BASELINE_DIRS["arima"],
    "phase6g_gmm": "phase6g_gmm_25runs_01",
    "phase6h_audit": "phase6h_final_score_audit_01",
    "phase6i_validation": "phase6i_ba_threshold_f1_validation_01",
}
# Optional model-selection fit output. Names may vary; absence is not a failed audit.
OPTIONAL_DIRS = (
    "arima_garch_compact_5folds_01",
    "arima_garch_compact_5folds",
    "arima_garch_fitted_5folds_01",
    "arima_garch_source_audit_01",
)
CODE_FILES = (
    "prepare_walkforward.py", "run_walkforward.py", "baseline_fairness_v12.py",
    "phase6_arima_garch_fit.py", "phase6_arima_garch_bridge.py",
    "phase6g_gmm_ablation.py", "phase6h_audit.py", "phase6i_validation_f1.py",
    "phase6i_fairness_v12_frozen.py", "compare_lstm_median.py",
    "docs/experiments/phase6/README_PHASE6G.md",
    "docs/experiments/phase6/README_PHASE6H.md",
    "docs/experiments/phase6/README_PHASE6I.md",
    "phase7_collect_evidence.py",
    "docs/experiments/phase7/README_PHASE7_COLLECTOR.md",
)
SOURCE_SUBTREES = ("src/experiments/phase6", "src/modeling/scoring")
SAFE_TEXT_EXTS = {".json", ".csv", ".md", ".txt", ".yml", ".yaml", ".toml"}
FIGURE_EXTS = {".png", ".svg", ".pdf", ".jpg", ".jpeg", ".webp"}
ALLOWED_REPORT_EXTS = SAFE_TEXT_EXTS | FIGURE_EXTS
FORBIDDEN_NAMES = {".env", "credentials.json", "service-account.json", "secrets.json", "id_rsa", "id_ed25519"}
BLOCK_PARTS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", "private", "secrets"}


def rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def json_read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"_read_error": str(exc)}


def safe_file(path: Path, root: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    parts = set(relative.parts)
    return not bool(parts & BLOCK_PARTS) and path.name.lower() not in FORBIDDEN_NAMES


def count(paths) -> int:
    return sum(p.is_file() for p in paths)


def check_repo(root: Path, verify_binary_hashes: bool = False):
    """Get a list of boolean audit checks without modifying repo contents."""
    base = root / PHASE6
    checks = []

    def check(code: str, good: bool, detail: str, required: bool = True):
        checks.append({"code": code, "pass": bool(good), "required": required, "detail": detail})

    for label, name in ACTIVE_DIRS.items():
        check("directory:" + label, (base / name).is_dir(), str(PHASE6 / name))

    manifest = base / "walkforward_prepared_01/walkforward_design_manifest.json"
    check("walkforward_design_manifest", manifest.is_file(), str(manifest.relative_to(root)))

    walk = base / "walkforward_report_final_25runs/walkforward_summary.json"
    check("phase6f_walkforward_summary", walk.is_file(), str(walk.relative_to(root)))

    for f in FOLDS:
        median = base / f"walkforward_runs_01/fold_{f:02d}/median/metrics.json"
        check(f"fold{f}:median", median.is_file(), str(median.relative_to(root)))
        for seed in SEEDS:
            training = base / f"walkforward_runs_01/fold_{f:02d}/trainings/run_seed_{seed}/seed_{seed}"
            check(f"fold{f}:seed{seed}:summary", (training / "summary.json").is_file(), str((training / "summary.json").relative_to(root)))
            for split in ("train", "validation", "test"):
                fpath = training / (split + "_mae.npy")
                check(f"fold{f}:seed{seed}:{split}_mae_present", fpath.is_file(), str(fpath.relative_to(root)))
            gmm = base / f"phase6g_gmm_25runs_01/fold_{f:02d}/seed_{seed}.json"
            score = base / f"phase6g_gmm_25runs_01/fold_{f:02d}/seed_{seed}_scores.npz"
            check(f"fold{f}:seed{seed}:gmm_report", gmm.is_file(), str(gmm.relative_to(root)))
            check(f"fold{f}:seed{seed}:gmm_scores_present", score.is_file(), str(score.relative_to(root)))
        for model, dirname in (("zscore", BASELINE_DIRS["zscore_median"]),
                               ("training_median", BASELINE_DIRS["zscore_median"]),
                               ("isolation_forest", BASELINE_DIRS["iforest"]),
                               ("one_class_svm", BASELINE_DIRS["ocsvm"]),
                               ("arima_garch", BASELINE_DIRS["arima"])):
            rel = PHASE6 / dirname / f"fold_{f:02d}" / (model + ".json")
            check(f"baseline:fold{f}:{model}", (root / rel).is_file(), str(rel))

    g = json_read(base / "phase6g_gmm_25runs_01/phase6g_summary.json")
    h = json_read(base / "phase6h_final_score_audit_01/phase6h_summary.json")
    i = json_read(base / "phase6i_ba_threshold_f1_validation_01/phase6i_summary.json")
    check("protocol:phase6g", g.get("protocol") == "last_causal3", "GMM protocol is last_causal3")
    check("protocol:phase6h", h.get("protocol") == "last_causal3", "Audit protocol is last_causal3")
    check("protocol:phase6i", i.get("protocol") == "last_causal3", "Validation protocol is last_causal3")
    check("threshold_rule:phase6i", i.get("threshold_selection") == "maximize_validation_balanced_accuracy",
          "Thresholds maximize validation BA, NOT F1")
    check("phase6i_full_status", i.get("status") == "completed_full", f"status={i.get('status')}")
    check("phase6i_75_run_summary", i.get("rows") == 75, f"rows={i.get('rows')}")
    check("phase6h_gmm_25", h.get("n_gmm_seed_fold_pairs") == 25, f"n_gmm_seed_fold_pairs={h.get('n_gmm_seed_fold_pairs')}")
    check("phase6h_7_models", h.get("n_model_configs") == 7, f"n_model_configs={h.get('n_model_configs')}")
    if g.get("source_sha256") and i.get("source_sha256"):
        check("source_sha256:6g_vs_6i", g["source_sha256"] == i["source_sha256"],
              "6G and 6I source hashes match")

    ir = rows(base / "phase6i_ba_threshold_f1_validation_01/per_run_validation_and_test_metrics.csv")
    check("phase6i_75_row_csv", len(ir) == 75, f"observed={len(ir)}, expected=75")
    expected_counts = {m: (25 if m in {"lstm_mae", "lstm_gmm"} else 5) for m in MODELS}
    actual_counts = Counter(r.get("model") for r in ir)
    check("phase6i_7_model_coverage", all(actual_counts[m] == n for m, n in expected_counts.items())
          and set(actual_counts) == set(MODELS), f"observed={dict(actual_counts)}")
    check("phase6i_BA_rule_all_rows", bool(ir) and all(r.get("selection_rule") == "maximize_validation_BA" for r in ir),
          "every row uses maximize_validation_BA")
    check("phase6i_validation_F1_assessed_only", bool(ir) and all(r.get("validation_F1_role") == "assessed_only_not_threshold_optimized" for r in ir),
          "F1 was assessed after BA threshold selection")
    i7 = rows(base / "phase6i_ba_threshold_f1_validation_01/seven_model_validation_F1_comparison.csv")
    check("phase6i_7_model_table", len(i7) == 7 and set(x.get("model") for x in i7) == set(MODELS),
          f"observed={len(i7)}")
    h7 = rows(base / "phase6h_final_score_audit_01/all_models_five_fold_means.csv")
    check("phase6h_7_model_table", len(h7) == 7 and set(x.get("model") for x in h7) == set(MODELS),
          f"observed={len(h7)}")
    score = rows(base / "phase6h_final_score_audit_01/gmm_score_level_audit_25.csv")
    check("phase6h_score_audit_25", len(score) == 25, f"observed={len(score)}")
    check("phase6h_score_audit_all_true", len(score) == 25 and all(
        all(r.get(k) == "True" for k in ("source_file_hashes_verified", "score_archive_sha256_verified",
                                        "thresholds_recomputed", "test_metrics_recomputed")) for r in score),
        "25 reports affirm source hashes, score hashes, thresholds and test metrics")
    if verify_binary_hashes:
        # Stronger evidence-freeze mode: compare current local binary inputs with
        # Phase 6G's recorded SHA-256 hashes. No model inference is performed.
        for f in FOLDS:
            for seed in SEEDS:
                run_dir = base / f"walkforward_runs_01/fold_{f:02d}/trainings/run_seed_{seed}/seed_{seed}"
                report = json_read(base / f"phase6g_gmm_25runs_01/fold_{f:02d}/seed_{seed}.json")
                ref = report.get("MAE_input_SHA256", {})
                expected = {
                    "gmm_scores": (base / f"phase6g_gmm_25runs_01/fold_{f:02d}/seed_{seed}_scores.npz",
                                   report.get("score_archive_sha256")),
                    "checkpoint": (run_dir / "best.weights.h5", report.get("checkpoint_sha256")),
                }
                for split in ("train", "validation", "test"):
                    expected[split + "_mae"] = (run_dir / (split + "_mae.npy"), ref.get(split))
                for kind, (file, digest) in expected.items():
                    ok = bool(digest and file.is_file() and sha256_file(file) == digest)
                    check(f"local_sha256:fold{f}:seed{seed}:{kind}", ok,
                          f"SHA-256 {'matches' if ok else 'MISSING/MISMATCH'}: {file.relative_to(root)}")

    gseed = rows(base / "phase6g_gmm_25runs_01/per_seed_metrics.csv")
    check("phase6g_25_rows", len(gseed) == 25, f"observed={len(gseed)}")
    # Phase 6I must reproduce Phase 6H TEST metrics (no new held-out test protocol).
    try:
        hi = {r["model"]: r for r in h7}
        ii = {r["model"]: r for r in i7}
        differences = []
        for model in MODELS:
            for hk, ik in (("f1", "mean_test_F1"), ("balanced_accuracy", "mean_test_balanced_accuracy"),
                           ("roc_auc", "mean_test_roc_auc"), ("average_precision", "mean_test_average_precision")):
                a = float(hi[model][hk]); b = float(ii[model][ik]); differences.append((model, hk, abs(a - b)))
        largest = max((d[-1] for d in differences), default=float("inf"))
        check("phase6h_phase6i_test_metric_parity", largest <= 1e-10,
              f"maximum absolute difference={largest:.3e}")
    except (KeyError, ValueError, TypeError) as exc:
        check("phase6h_phase6i_test_metric_parity", False, f"unable to compare: {exc}")
    return checks


def git_provenance(root: Path):
    def run(*args):
        try:
            p = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                               text=True, timeout=8, check=False)
            return p.stdout.strip() if p.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None
    dirty = run("status", "--porcelain", "-uno")
    return {"git_head": run("rev-parse", "HEAD"), "git_branch": run("branch", "--show-current"),
            "tracked_worktree_dirty": (bool(dirty) if dirty is not None else None),
            "note": "Untracked files are not assessed by the git dirty flag; all included files have SHA-256 hashes."}


def classify(path: Path, dirname: str, args) -> bool:
    extension = path.suffix.lower()
    if extension in ALLOWED_REPORT_EXTS:
        if dirname == "walkforward_prepared_01" and path.name.endswith("_labels.csv"):
            return args.include_labels
        return True
    if extension == ".npz":
        return args.include_scores and dirname == "phase6g_gmm_25runs_01"
    if extension == ".npy":
        if dirname == "walkforward_runs_01":
            return args.include_scores and path.name in {"train_mae.npy", "validation_mae.npy", "test_mae.npy"}
        if dirname == "walkforward_prepared_01":
            return args.include_prepared_tensors
    if extension in {".h5", ".keras"}:
        return args.include_checkpoints and dirname == "walkforward_runs_01"
    if extension == ".parquet":
        return args.include_prepared_tensors and dirname == "walkforward_prepared_01"
    return False


def find_files(root: Path, args):
    """Yield (relative path, source path, class), duplicates removed by caller."""
    phase_root = root / PHASE6
    for category, dirname in ACTIVE_DIRS.items():
        d = phase_root / dirname
        if not d.is_dir():
            continue
        for path in sorted(d.rglob("*")):
            if safe_file(path, root) and classify(path, dirname, args):
                yield path.relative_to(root), path, category
    for dirname in OPTIONAL_DIRS:
        d = phase_root / dirname
        if d.is_dir():
            for path in sorted(d.rglob("*")):
                if safe_file(path, root) and path.suffix.lower() in ALLOWED_REPORT_EXTS:
                    yield path.relative_to(root), path, "optional_model_fits"
    if args.include_historical:
        for d in sorted(phase_root.iterdir()) if phase_root.exists() else []:
            if d.is_dir() and ("phase6e" in d.name.lower() or "gmm_ablation" in d.name.lower()):
                for path in sorted(d.rglob("*")):
                    if safe_file(path, root) and path.suffix.lower() in ALLOWED_REPORT_EXTS:
                        yield path.relative_to(root), path, "historical_separate_protocol"
    # Only explicitly named scripts and relevant subtrees; no credentials, .env, or raw repo scrape.
    if args.include_code:
        for name in CODE_FILES:
            p = root / name
            if safe_file(p, root):
                yield p.relative_to(root), p, "method_code"
        for sub in SOURCE_SUBTREES:
            d = root / sub
            if d.is_dir():
                for p in sorted(d.rglob("*.py")):
                    if safe_file(p, root):
                        yield p.relative_to(root), p, "method_code"
        for p in sorted((root / "tests").glob("test_phase*.py")) if (root / "tests").is_dir() else []:
            if safe_file(p, root):
                yield p.relative_to(root), p, "method_tests"
    for specified in args.extra:
        p = (root / specified).resolve()
        if not p.is_relative_to(root.resolve()):
            raise ValueError(f"--extra must be within the repository: {specified}")
        if p.is_file():
            if safe_file(p, root):
                yield p.relative_to(root), p, "user_extra"
        elif p.is_dir():
            for item in sorted(p.rglob("*")):
                if safe_file(item, root) and item.suffix.lower() in (ALLOWED_REPORT_EXTS | {".docx", ".xlsx", ".pptx"}):
                    yield item.relative_to(root), item, "user_extra"
        else:
            raise FileNotFoundError(f"--extra does not exist: {specified}")


def chosen_files(root: Path, args):
    gathered = {}
    skipped = []
    max_bytes = args.max_file_mb * 1024 * 1024
    for relative, p, category in find_files(root, args):
        if str(relative) not in gathered:
            size = p.stat().st_size
            if size > max_bytes:
                skipped.append({"file": str(relative), "reason": f"larger than --max-file-mb={args.max_file_mb}", "bytes": size})
            else:
                gathered[str(relative)] = (p, category, size)
    return gathered, skipped


def sha256_file(file: Path) -> str:
    h = hashlib.sha256()
    with file.open("rb") as fp:
        for part in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def csv_text(records, headers):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=headers, lineterminator="\n")
    w.writeheader(); w.writerows(records)
    return out.getvalue()


def report_text(checks, counts, missing, skips, args, git):
    passed = sum(bool(c["pass"]) for c in checks)
    required_failures = [c for c in checks if c["required"] and not c["pass"]]
    lines = ["# LGMMA-X — Phase 7 evidence-collection report", "",
             f"Collector version: {VERSION}",
             f"Profile: {'report+arrays' if args.include_scores else 'manuscript evidence (compact)'}",
             f"Audit checks passed: **{passed}/{len(checks)}**", f"Required checks failed: **{len(required_failures)}**",
             f"Additional local binary SHA-256 recheck: **{'enabled' if args.verify_source_hashes else 'not requested (Phase 6H archived audit used)'}**",
             f"Evidence files packaged: **{sum(counts.values())}**", "",
             "## Coverage by evidence category", ""]
    for key, n in sorted(counts.items()):
        lines.append(f"- `{key}`: {n} files")
    lines += ["", "## Protocol and interpretation", "",
              "- Canonical protocol: `last_causal3`, five chronological folds, five LSTM seeds per fold.",
              "- **Threshold selection:** maximize validation Balanced Accuracy (BA) for all models.",
              "- **Validation F1:** assessed at the BA-selected threshold; it does **not** optimize thresholds.",
              "- Phase 6I test metrics are a replay of Phase 6H BA-calibrated test metrics, not new independent hold-out observations.",
              "- Seven model configurations: Z-score, training median, Isolation Forest, One-Class SVM, compact ARIMA-GARCH, LSTM raw MAE and LSTM+1D GMM.",
              "- The historical single-split results or 7D GMM ablations must **not** be pooled with this five-fold experiment.",
              "- No model was retrained by this evidence collector. No model score was modified.", "",
              "## Incomplete or failed required checks", ""]
    if required_failures:
        for fail in required_failures:
            lines.append(f"- `{fail['code']}`: {fail['detail']}")
    else:
        lines.append("None.")
    lines += ["", "## Skipped files due to size limit", ""]
    lines += [f"- `{s['file']}` ({s['bytes']} bytes): {s['reason']}" for s in skips] or ["None."]
    lines += ["", "## Source control provenance", "",
              f"- Commit: `{git['git_head'] or 'unavailable'}`",
              f"- Branch: `{git['git_branch'] or 'unavailable'}`",
              f"- Tracked working tree dirty: `{git['tracked_worktree_dirty']}`", "",
              "## Audit interpretation", "",
              "This package collects **existing** experiment evidence and verifies its report coverage/consistency.",
              "It does not rerun each underlying score-level computation. Consult the archived Phase 6H score-level audit,",
              "its recorded hashes, and the original local arrays for that claim. If source checks fail, this collection",
              "must be treated as incomplete and must not be labeled a frozen final evidence set.", ""]
    return "\n".join(lines)


def integration_map():
    return """# Evidence map for chapter-by-chapter manuscript revision

## Chapter I — Introduction / objectives / hypotheses
- Canonical study scope: historical XAU/USD 5-minute reconstruction-error anomaly scoring against **rule-based proxy labels**.
- Distinguish retrospective proxy-label agreement from verified real-world market anomalies, forecasting, or trading returns.
- State the evaluation protocol consistently: `last_causal3`, five chronological folds; five seeds for neural variants.
- Do not claim a hybrid advantage unless it is supported by fold-level comparisons.

## Chapter II — Related literature
- Preserve research-supported motivation; check for overstated comparative performance and unsourced claims.
- Discuss statistical baselines, reconstruction approaches, density scoring, label contamination and benchmark fairness.
- The bundle does **not** contain newly verified academic citations; references must be checked separately.

## Chapter III — Methodology
- Source: `walkforward_prepared_01/walkforward_design_manifest.json` and any fold manifests.
- Source: Phase 6F training summaries, baseline parity reports, and Phase 6G GMM model-selection records.
- Thresholds maximize **validation BA**; validation F1 is **measured at that threshold**, not threshold-optimized.
- LSTM seeds: 42, 123, 456, 789, 2026. Five chronological folds, same `last_causal3` protocol.
- GMM K selected by training-only BIC in range 2–5. 5 selected in all 25 runs (candidate-boundary caveat).
- One-Class SVM 5k training cap; compact ARIMA candidate search and ARIMA–GARCH aggregation require disclosure.
- Training/validation/test temporal alignment and proxy label provenance require explicit audit.

## Chapter IV — Results and discussion
- Phase 6H `all_models_five_fold_means.csv` and `all_models_fold_metrics.csv`: canonical test comparison.
- Phase 6I `seven_model_validation_F1_comparison.csv`, `fold_mean_validation_and_test_metrics.csv`:
  validation F1 at BA-selected threshold, and the same held-out test F1 (not newly unseen data).
- Phase 6G paired per-seed and fold summaries: incremental GMM contribution.
- Phase 6H score-level audit: exact hash / raw-MAE / threshold / test-metric parity.
- Distinguish Z-score's top test F1 from OCSVM's top BA/ROC-AUC/AP. Differences are descriptive.
- Avoid pooling historical single-split accuracy and revised five-fold metrics.

## Chapter V — Conclusions, limitations and recommendations
- Incremental one-dimensional GMM contribution was period dependent; mean BA gain dominated by Fold 1.
- Statistical proxy labels overlap features used by simpler detectors, so baseline alignment is a construct-validity concern.
- Fold dependence, repeated neural seeds, proxy label validity, 5-component search ceiling,
  capped OCSVM training subset and compact ARIMA-GARCH search are documented limitations.
- Do not infer statistical significance from 25 fold-seed outcomes as if independent replicates.

## Appendices / audit trail
- Copy exact Phase 6F–6I JSON/CSV/figures and script snapshots with SHA-256 indices.
- Add this bundle's `collection_manifest.json`, `collection_checks.json`, `evidence_index.csv`.
- Link externally to the authoritative Google Docs manuscript; its contents are not automatically scraped by this script.
"""


def main(argv=None):
    p = argparse.ArgumentParser(description="Collect LGMMA-X 6F–6I evidence for chapter-level revisions. Zero third-party dependencies.")
    p.add_argument("--repo-root", type=Path, default=Path.cwd(), help="datasci2-thesis checkout (default: current directory)")
    p.add_argument("--preflight", action="store_true", help="Check required evidence without writing files")
    p.add_argument("--run", action="store_true", help="Write evidence ZIP; refuses to overwrite")
    p.add_argument("--out", type=Path, default=Path("phase7_evidence_bundle_v1.zip"), help="New ZIP output path")
    p.add_argument("--include-scores", action="store_true", help="Include 25 GMM NPZ archives and 75 original LSTM MAE NPY arrays (larger)")
    p.add_argument("--include-checkpoints", action="store_true", help="Include LSTM .h5/.keras checkpoints (potentially very large)")
    p.add_argument("--include-labels", action="store_true", help="Include validation/train/test proxy-label CSVs")
    p.add_argument("--include-prepared-tensors", action="store_true", help="Include large prepared sequence NPY/Parquet tensors")
    p.add_argument("--include-historical", action="store_true", help="Include historical Phase 6E/other GMM ablation reports, kept separate")
    p.add_argument("--verify-source-hashes", action="store_true", help="Additionally SHA-256 verify all 25 NPZ, 75 MAE NPY, and 25 checkpoints against Phase 6G records")
    p.add_argument("--no-code", dest="include_code", action="store_false", help="Omit selected method scripts and tests")
    p.set_defaults(include_code=True)
    p.add_argument("--extra", action="append", default=[], metavar="REPO_RELATIVE_PATH", help="Include manuscript export or other explicitly selected repository file/folder")
    p.add_argument("--max-file-mb", type=int, default=200, help="Per-file size cap (default 200 MB); raises on strict audit if files skipped")
    p.add_argument("--allow-partial", action="store_true", help="Explicitly permit a ZIP with missing core inputs; marked INCOMPLETE")
    args = p.parse_args(argv)
    if not (args.preflight or args.run):
        p.error("select --preflight or --run")
    if args.max_file_mb < 1:
        p.error("--max-file-mb must be >= 1")
    root = args.repo_root.resolve()
    if not (root / PHASE6).is_dir():
        p.error(f"Not a populated thesis repo root: {root} (missing reproduction/phase6)")
    checks = check_repo(root, verify_binary_hashes=args.verify_source_hashes)
    fails = [c for c in checks if c["required"] and not c["pass"]]
    selected, skipped = chosen_files(root, args)
    cat_counts = Counter(cat for _, cat, _ in selected.values())
    print(f"PHASE 7 COLLECTOR v{VERSION}")
    print(f"Required checks: {len(checks) - len(fails)}/{len(checks)} passed")
    print(f"Selected evidence files: {len(selected)}; skipped for size: {len(skipped)}")
    for cat, n in sorted(cat_counts.items()):
        print(f"  {cat}: {n}")
    if fails:
        print(f"REQUIRED FAILURES ({len(fails)}):", file=sys.stderr)
        for c in fails[:25]:
            print(f"  - {c['code']}: {c['detail']}", file=sys.stderr)
        if len(fails) > 25:
            print(f"  ... plus {len(fails) - 25} more", file=sys.stderr)
    if skipped:
        print("OVERSIZED FILES SKIPPED:", file=sys.stderr)
        for item in skipped[:15]:
            print(f"  - {item['file']}: {item['bytes']} bytes", file=sys.stderr)
    if args.preflight and not args.run:
        print("PREFLIGHT COMPLETE: no changes made")
        return 0 if not fails and not skipped else 2
    if (fails or skipped) and not args.allow_partial:
        print("ABORT: incomplete collection. Repair inputs or explicitly use --allow-partial.", file=sys.stderr)
        return 2

    dest = args.out if args.out.is_absolute() else (root / args.out)
    if dest.exists():
        print(f"ABORT: output already exists and will not be overwritten: {dest}", file=sys.stderr)
        return 2
    dest.parent.mkdir(parents=True, exist_ok=True)
    provenance = git_provenance(root)
    manifest_items = []
    try:
        # Exclusive creation: never clobber prior archived evidence.
        with dest.open("xb") as fh, ZipFile(fh, "w", compression=ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
            for relative, (src, cat, size) in sorted(selected.items()):
                repo_relative = relative.replace("\\", "/")
                # Archive compatibility: notebook evidence references retain their original names.
                archive_aliases = {
                    "docs/experiments/phase6/README_PHASE6G.md": "README_PHASE6G.md",
                    "docs/experiments/phase6/README_PHASE6H.md": "README_PHASE6H.md",
                    "docs/experiments/phase6/README_PHASE6I.md": "README_PHASE6I.md",
                    "docs/experiments/phase7/README_PHASE7_COLLECTOR.md": "README_PHASE7_COLLECTOR.md",
                }
                key = "evidence/" + archive_aliases.get(repo_relative, repo_relative)
                digest = sha256_file(src)
                z.write(src, arcname=key)
                manifest_items.append({"archive_path": key, "repo_relative_path": relative.replace("\\", "/"),
                                       "phase": cat, "bytes": size, "sha256": digest})
            manifest = {"collector_version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
                        "status": "COMPLETE_CORE_CHECKS" if not (fails or skipped) else "INCOMPLETE_PARTIAL_COLLECTION",
                        "protocol": "last_causal3", "threshold_selection": "maximize_validation_balanced_accuracy",
                        "validation_f1_role": "assessed_at_BA_selected_threshold_not_used_to_select_threshold",
                        "expected_folds": list(FOLDS), "expected_neural_seeds": list(SEEDS),
                        "profile": {"scores": args.include_scores, "checkpoints": args.include_checkpoints,
                                    "prepared_tensors": args.include_prepared_tensors, "labels": args.include_labels,
                                    "historical": args.include_historical},
                        "model_configurations": list(MODELS), "git_provenance": provenance,
                        "source_hashes_rechecked_in_current_run": args.verify_source_hashes,
                        "files": manifest_items, "skipped_for_size": skipped}
            def writestr(name, data):
                z.writestr(name, data.encode("utf-8") if isinstance(data, str) else data)
            writestr("00_READ_ME_FIRST.md", report_text(checks, cat_counts, fails, skipped, args, provenance))
            writestr("01_MANUSCRIPT_EVIDENCE_MAP.md", integration_map())
            writestr("metadata/collection_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
            writestr("metadata/collection_checks.json", json.dumps(checks, indent=2) + "\n")
            writestr("metadata/evidence_index.csv", csv_text(manifest_items, ["archive_path", "repo_relative_path", "phase", "bytes", "sha256"]))
        print(f"COMPLETE: {len(manifest_items)} evidence files archived to {dest}")
        print(f"ZIP size: {dest.stat().st_size / 1024 / 1024:.2f} MiB")
        print("Next: upload this ZIP for Phase 7A manuscript evidence reconciliation.")
        return 0
    except Exception as exc:
        # Avoid leaving behind a plausible-looking ZIP after an exception.
        try:
            dest.unlink(missing_ok=True)
        except OSError:
            pass
        print(f"ABORT: unable to create complete ZIP: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
