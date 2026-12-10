# Phase 7 — Manuscript Evidence Collector (v1.0)

Purpose: gather the **exact existing evidence** from Phase 6F–6I, baseline fairness results, fold preparations, available figures, method-code snapshots, and numerical audit records into a single organized ZIP for **chapter-by-chapter manuscript consolidation**. It does **not** retrain or recalibrate models. Only Python 3.10+ standard library is required.

## Install

Extract `LGMMA-X_Phase7_Evidence_Collector_v1_0.zip` into the existing `datasci2-thesis` repository root. It adds:

- `phase7_collect_evidence.py`
- `README_PHASE7_COLLECTOR.md`
- `tests/test_phase7_collect_evidence.py`

It does not replace scripts from Phases 6F–6I and does not overwrite prior outputs. If a duplicate Phase 7 script appears on a subsequent install, preserve custom edits before replacing it.

## Run in WSL

```bash
python -m pytest -q tests/test_phase7_collect_evidence.py
python phase7_collect_evidence.py --preflight
python phase7_collect_evidence.py --run --out phase7_evidence_bundle_v1.zip
```

Upload `phase7_evidence_bundle_v1.zip` to this chat. The ZIP includes a front-page collection report and a SHA-256 index of every included file. It should be compact enough for review because it **does not** include 25 weights/checkpoints, prepared sequence tensors, or MAE arrays by default.

### Optional extra SHA-256 verification of local inputs

The completed Phase 6H score-level audit is included in the standard ZIP. To also **recheck current local** 25 GMM NPZ archives, 75 original LSTM reconstruction-error arrays, and 25 weight files against the SHA-256 hashes recorded by Phase 6G, run:

```bash
python phase7_collect_evidence.py --preflight --verify-source-hashes
python phase7_collect_evidence.py --run --verify-source-hashes --out phase7_evidence_sha_verified_v1.zip
```

This reads binary files to verify hashes but **does not add the large binaries** to the ZIP. It may take longer due to disk I/O. This is the strongest recommended archive for freezing the thesis evidence.

### Optional evidence enrichment

For source-level score audits, **in a separate output ZIP**:

```bash
python phase7_collect_evidence.py --run --include-scores --include-labels --out phase7_evidence_with_scores_v1.zip
```

Potentially very large; may exceed the chat upload limit. Check the size before sharing. For local disaster recovery only, `--include-checkpoints` and `--include-prepared-tensors` also exist, but are *not* necessary to rewrite the manuscript.

To include a local export of the present manuscript already saved *inside the repo*:

```bash
python phase7_collect_evidence.py --run --extra manuscript/LGMMA-X_Final_Manuscript.docx --out phase7_evidence_with_manuscript_v1.zip
```

`--extra` takes a relative path inside the checkout. It does not download from Google Docs. If the Docs file stays connected, it can be reviewed separately. Report-only current results should always be compared with the authoritative original experimental directories.

## Core preflight requirements

- Five chronological `last_causal3` folds, seeds `42 123 456 789 2026`.
- Phase 6F walk-forward report and training run summaries; original 25 × 3 reconstruction-error files **present** locally (not necessarily copied to compact ZIP).
- Phase 6G 25 paired run reports and 25 GMM `.npz` score archives **present** locally; Phase 6G summary 25 rows.
- Phase 6H audited score-level `gmm_score_level_audit_25.csv` and seven-model output.
- Phase 6I full 75-row evaluation, seven-model validation-F1 table, and **BA maximization for every model**, validation-F1 assessment only.
- Baseline folders: Z-score, training median, Isolation Forest, One-Class SVM, compact ARIMA–GARCH; exactly five fold reports per model.
- Phase 6H test metrics match Phase 6I test metrics at floating-point precision (same test protocol, not independent new data).

By default, any missing core input or size-skipped file **aborts** creation. Use `--allow-partial` only to diagnose a damaged/partial source checkout. Those ZIPs are permanently marked `INCOMPLETE_PARTIAL_COLLECTION` and **must not** be used as a frozen evidence set.

## ZIP organization

```text
00_READ_ME_FIRST.md                     preflight findings and completeness status
01_MANUSCRIPT_EVIDENCE_MAP.md           chapters I–V revision guide
metadata/collection_checks.json         exact pass/fail status
metadata/collection_manifest.json       included file bytes, category, SHA-256, source commit
metadata/evidence_index.csv             spreadsheet-friendly manifest

evidence/reproduction/phase6/
  walkforward_prepared_01/              design and fold manifests (not giant tensors)
  walkforward_runs_01/                  model summaries, median records, training histories
  walkforward_report_final_25runs/      Phase 6F summary and figures
  baseline_fairness_*/                   5-fold baseline reports
  phase6g_gmm_25runs_01/                per-seed GMM results and BIC
  phase6h_final_score_audit_01/         25 score-parity audits and seven-model comparison
  phase6i_ba_threshold_f1_validation_01/  validation F1 + held-out test tables

evidence/*.py, evidence/src/...         selected method scripts and relevant tests
```

The script only copies matching reports/code. It doesn't scrape arbitrary folders, Git credentials, `.env` files or unrelated datasets. File paths inside ZIPs stay relative; no local username path is recorded. The Git status field checks tracked files only, not untracked data.

## Protocol interpretation

**Threshold selection** is maximum validation Balanced Accuracy for *all seven* models. **Validation F1** is assessed only at the BA-selected threshold, and may be used for exploratory model-family comparisons. Test F1/BA/ROC-AUC/AP remain held-out metrics. The simple baseline winners and neural/GMM differences are descriptive; overlapping folds/seeds do not imply 25 independent observations.

Historical single-split metrics (96.59% precision, 91.48% ROC-AUC) and separate 7D GMM comparisons are distinct protocols and are deliberately excluded from the *default canonical comparison*. Optional `--include-historical` includes compatible historical report files with a separate category label—not as extra folds.

## After sharing the ZIP

Proceed section by section: **Chapter I → Chapter II → Chapter III → Chapter IV → Chapter V → appendices/abstract.** Review the original Google Docs Main tab separately, construct a chapter-level revision matrix, get the edits right, then advance to the next chapter. Do not silently replace old results or claim statistical significance without a supported test.
