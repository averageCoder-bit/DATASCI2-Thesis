"""Phase 6F ARIMA-GARCH provenance inventory and strict candle-to-window score bridge.

Does NOT fit ARIMA/GARCH. Never claim score exports reproduce historical Exp04.
External original/candidate implementation must be separately verified for causality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import os

import numpy as np
import pandas as pd

WINDOW = 60
PATTERN = re.compile(r"arima|garch|arch_model|sarimax", flags=re.IGNORECASE)
IGNORE = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "site-packages", "dist", "build", "reproduction"}


class AuditError(ValueError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def source_inventory(repo: Path) -> list[dict]:
    """Find candidate original ARIMA/GARCH files; prune expensive artifact trees."""
    items = []
    for directory, dirs, files in os.walk(repo, followlinks=False):
        dirs[:] = [name for name in dirs if name not in IGNORE and not name.startswith('.ipynb_checkpoints')]
        for name in files:
            f = Path(directory) / name
            if name in {'phase6_arima_garch_bridge.py', 'README_ARIMA_GARCH_PHASE6.md'}:
                continue
            if f.suffix.lower() not in {'.py', '.ipynb', '.md', '.toml', '.txt'}:
                continue
            if f.stat().st_size > 5_000_000:
                continue
            try:
                raw = f.read_text(encoding='utf-8')
            except (UnicodeError, OSError):
                continue
            matches = list(PATTERN.finditer(raw))
            if not matches:
                continue
            preview = []
            if f.suffix.lower() != '.ipynb':
                for i, line in enumerate(raw.splitlines(), 1):
                    if PATTERN.search(line):
                        preview.append({'line': i, 'text': line.strip()[:260]})
                    if len(preview) >= 8:
                        break
            items.append({'path': str(f.relative_to(repo)), 'sha256': sha256(f), 'matches': len(matches), 'preview': preview})
    return sorted(items, key=lambda x: (-x['matches'], x['path']))


def utc_series(values, name: str) -> pd.Series:
    result = pd.to_datetime(values, utc=True, errors="raise")
    if bool(result.isna().any()):
        raise AuditError(f"{name} has NaT timestamps")
    return pd.Series(result).reset_index(drop=True)


def load_prepared(prepared_root: Path, fold: int, split: str):
    if fold not in range(1,6) or split not in {"validation", "test"}:
        raise AuditError("Expected fold 1..5 and split validation/test")
    base = prepared_root / f"fold_{fold:02d}"
    manifest_path = base / 'fold_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('fold') != fold:
        raise AuditError("Fold ID mismatch")
    part = manifest['parts'][split]
    files = {
        "split": base / 'splits' / f'{split}.parquet',
        "labels": base / 'labels' / f'{split}_labels.csv',
        "sequences": base / 'sequences' / f'X_{split}.npy',
        "metadata": base / 'metadata' / f'{split}_sequence_metadata.parquet',
    }
    for role, key in (("split", "split_sha256"), ("labels", "label_sha256"), ("sequences", "sequence_sha256")):
        if sha256(files[role]) != part[key]:
            raise AuditError(f"Phase 6F {role} SHA-256 differs from manifest")
    candles = pd.read_parquet(files["split"])
    labels = pd.read_csv(files["labels"])
    meta = pd.read_parquet(files["metadata"])
    x = np.load(files["sequences"], mmap_mode='r', allow_pickle=False)
    if len(candles) != part['rows'] or len(meta) != len(labels) or len(meta) != part['sequences'] or len(x) != len(meta) or x.shape[1:] != (WINDOW,7):
        raise AuditError("Prepared counts/shapes differ from fold manifest")
    if not {'Date', 'segment_id', 'log_return'}.issubset(candles.columns):
        raise AuditError("Missing required split columns")
    if not {'segment_id', 'end_timestamp', 'sequence_id'}.issubset(meta.columns):
        raise AuditError("Missing required metadata columns")
    if not {'last_causal3', 'end_timestamp'}.issubset(labels.columns):
        raise AuditError("Missing last_causal3 labels and timestamps")
    if int(labels['last_causal3'].sum()) != part['proxy_positive']:
        raise AuditError("Proxy positive counts differ from saved manifest")
    if not np.array_equal(utc_series(meta['end_timestamp'], 'metadata end').to_numpy(), utc_series(labels['end_timestamp'], 'label end').to_numpy()):
        raise AuditError('Metadata and label endpoints not aligned')
    return candles, meta, manifest, files


def aggregate_scores(candles: pd.DataFrame, meta: pd.DataFrame, external: pd.DataFrame, *, window=WINDOW) -> pd.DataFrame:
    """Convert causal per-candle standardized residual score to max-T window score.

    Requires EXACTLY one score per candle, in order, with same timestamp & segment.
    No model fitting, smoothing or threshold tuning takes place here.
    """
    if not {"timestamp", "segment_id", "score"}.issubset(external.columns):
        raise AuditError("Score CSV must have timestamp,segment_id,score columns")
    if len(external) != len(candles):
        raise AuditError(f"Need exactly one score per source candle ({len(candles)}); received {len(external)}")
    dates = utc_series(candles['Date'], 'source Date')
    recv = utc_series(external['timestamp'], 'external timestamp')
    if not dates.is_monotonic_increasing or dates.duplicated().any():
        raise AuditError('Source timestamps missing, duplicate or unsorted')
    if not np.array_equal(dates.to_numpy(), recv.to_numpy()):
        raise AuditError('Score timestamps do not exactly match the prepared split')
    src_seg = candles['segment_id'].astype(str).to_numpy()
    ext_seg = external['segment_id'].astype(str).to_numpy()
    if not np.array_equal(src_seg, ext_seg):
        raise AuditError('Score segment IDs differ from prepared split')
    score = pd.to_numeric(external['score'], errors='raise').to_numpy(dtype=np.float64)
    if not np.isfinite(score).all() or (score < 0).any():
        raise AuditError('Expected finite, nonnegative |residual| / conditional_volatility scores')
    delta = dates.diff().dt.total_seconds().to_numpy()
    same_seg = np.r_[False, src_seg[1:] == src_seg[:-1]]
    if np.any(same_seg & (delta != 300)):
        raise AuditError('Timestamp discontinuity within one segment')
    # Segment IDs must not be re-used later as a different contiguous block.
    boundaries = np.r_[True, src_seg[1:] != src_seg[:-1]]
    block_values = src_seg[boundaries]
    if len(set(block_values)) != len(block_values):
        raise AuditError('Noncontiguous reuse of a segment ID')
    frame = pd.DataFrame({'Date': dates, 'segment_id': src_seg, 'score': score})
    frame['window_max'] = frame.groupby('segment_id', sort=False)['score'].transform(
        lambda s: s.rolling(window, min_periods=window).max())
    eligible = frame[frame['window_max'].notna()].copy()
    if len(eligible) != len(meta):
        raise AuditError(f'Window count mismatch: calculated {len(eligible)}, expected {len(meta)}')
    end = utc_series(meta['end_timestamp'], 'sequence end')
    if not np.array_equal(end.to_numpy(), eligible['Date'].to_numpy()):
        raise AuditError('Sequence endpoints do not match contiguous rolling-score endpoints')
    if not np.array_equal(meta['segment_id'].astype(str).to_numpy(), eligible['segment_id'].to_numpy()):
        raise AuditError('Sequence segment IDs do not match source')
    if not np.array_equal(meta['sequence_id'].to_numpy(), np.arange(len(meta))):
        raise AuditError('Sequence IDs not ordered 0..N-1')
    return pd.DataFrame({'end_timestamp':end.dt.strftime('%Y-%m-%dT%H:%M:%S%z'),
                         'score':eligible['window_max'].to_numpy(dtype=float)})


def perform_export(args) -> Path:
    prepared = Path(args.prepared_root).resolve()
    design_path = prepared / 'walkforward_design_manifest.json'
    design = json.loads(design_path.read_text(encoding='utf8'))
    if design.get('protocol') != 'last_causal3' or len(design.get('folds',[])) != 5:
        raise AuditError('Not a five-fold Phase 6F last_causal3 design')
    candles, meta, manifest, files = load_prepared(prepared,args.fold,args.split)
    candle_scores = Path(args.candle_scores).resolve()
    scores = pd.read_csv(candle_scores)
    result = aggregate_scores(candles,meta,scores)
    outroot = Path(args.out_root).resolve()
    dest = outroot / f'fold_{args.fold:02d}' / f'arima_garch_{args.split}.csv'
    sidecar = dest.with_suffix('.provenance.json')
    if dest.exists() or sidecar.exists():
        raise AuditError(f'Output exists; refuse overwrite: {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(dest,index=False,lineterminator='\n')
    info = {
        'model':'arima_garch', 'protocol':'last_causal3','fold':args.fold,'split':args.split,
        'aggregation':'maximum 60 consecutive candle |ARIMA residual| / GARCH conditional sigma scores',
        'candidate_per_candle_csv_sha256':sha256(candle_scores),
        'prepared_fold_manifest_sha256':sha256(prepared / f'fold_{args.fold:02d}' / 'fold_manifest.json'),
        'prepared_split_sha256':sha256(files['split']),'score_csv_sha256':sha256(dest),
        'rows':len(result),'status':'alignment_checked_MODEL_FITTING_AND_FORWARD_CAUSALITY_NOT_AUDITED',
        'required_manual_audit':'Confirm original ARIMA/GARCH implementation; train-only fit and order selection; strictly one-step-ahead residuals and volatilities; no test-label based tuning.'}
    sidecar.write_text(json.dumps(info, indent=2),encoding='utf-8')
    return dest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    inv=sub.add_parser('inventory',help='Locate candidate original ARIMA/GARCH source files')
    inv.add_argument('--repo',default='.')
    inv.add_argument('--output',default='arima_garch_source_inventory.json')
    ex=sub.add_parser('export',help='Align externally generated candle scores to Phase 6F windows (NO FITTING)')
    ex.add_argument('--prepared-root',default='reproduction/phase6/walkforward_prepared_01')
    ex.add_argument('--fold',type=int,required=True)
    ex.add_argument('--split',choices=['validation','test'],required=True)
    ex.add_argument('--candle-scores',required=True)
    ex.add_argument('--out-root',required=True)
    a=p.parse_args(argv)
    if a.action=='inventory':
        repo=Path(a.repo).resolve(); output=Path(a.output).resolve()
        if output.exists():
            raise AuditError(f'Refuse overwriting inventory {output}')
        found=source_inventory(repo)
        output.write_text(json.dumps({'repo':str(repo),'found':found},indent=2),encoding='utf-8')
        print(f'Saved inventory of {len(found)} matching source files to {output}')
        for item in found[:25]:
            print(f"  {item['path']}   matches={item['matches']}")
    else:
        print(f'WROTE {perform_export(a)}')


if __name__=='__main__':
    main()
