"""Run with: python -m pytest -q tests/test_phase6_baseline_fairness.py

These tests are deterministic, CPU-only, and never read/modify walk-forward runs.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'experiments' / 'phase6'))
from baseline_fairness import (
    FairnessError, EXPECTED_SEQ_LENGTH, FEATURES,
    manifest_check, select_balanced_accuracy_threshold, evaluate,
    _make_windows, main, reuse_canonical_training_median, verify_and_use_prepared_arrays,
)


def test_actual_manifest_five_folds_preflight():
    m = json.loads((ROOT / 'reference' / 'walkforward_design_manifest.json').read_text())
    manifest_check(m)
    assert m['protocol'] == 'last_causal3'
    assert [f['parts']['test']['proxy_positive'] for f in m['folds']] == [973, 942, 2030, 2168, 566]


def test_manifest_rejects_protocol_drift():
    m = json.loads((ROOT / 'reference' / 'walkforward_design_manifest.json').read_text())
    m['protocol'] = 'original_any60'
    with pytest.raises(FairnessError, match='Wrong experiment'):
        manifest_check(m)


def test_balanced_accuracy_exact_sweep_and_tie_break():
    rng = np.random.default_rng(42)
    y = np.r_[np.ones(12), np.zeros(38)]
    scores = np.round(rng.normal(size=50), 1)  # include duplicate scores
    rng.shuffle(y)
    result = select_balanced_accuracy_threshold(y, scores)
    candidates = np.r_[np.nextafter(np.max(scores), np.inf), np.unique(scores)]
    bas = np.array([balanced_accuracy_score(y, scores >= t) for t in candidates])
    assert result['validation_balanced_accuracy'] == pytest.approx(np.max(bas))
    # The original 6F policy selects the smallest threshold attaining max BA.
    best = candidates[np.isclose(bas, bas.max(), rtol=0, atol=1e-12)]
    assert result['threshold'] == float(np.min(best))
    assert result['selection_objective'] == 'maximum_validation_balanced_accuracy'


def test_threshold_only_depends_on_validation_labels_and_scores():
    val_y = np.r_[[0, 0, 1, 0, 1, 0, 1, 1]]
    val_s = np.r_[[-3, -2, 1, 0.2, 3, 0.5, 1.5, 2]]
    threshold = select_balanced_accuracy_threshold(val_y, val_s)['threshold']
    test_y1 = np.r_[[0, 1, 1, 0]]
    test_y2 = np.r_[[1, 0, 0, 1]]
    test_s = np.r_[[-1, 0.5, 1, 3]]
    a, b = evaluate(test_y1, test_s, threshold), evaluate(test_y2, test_s, threshold)
    assert a != b
    assert select_balanced_accuracy_threshold(val_y, val_s)['threshold'] == threshold


def test_score_sign_orientation():
    # Under high = anomaly, the two positives rank above the two negatives.
    y = np.array([0, 0, 1, 1])
    score = np.array([-4, -3, 0.1, 3.5])
    result = evaluate(y, score, threshold=0.0)
    assert result['tp'] == 2 and result['fp'] == 0
    assert result['roc_auc'] == pytest.approx(1.0)
    assert result['average_precision'] == pytest.approx(1.0)


def test_causal_last_candle_not_any_of_60():
    length = 62
    dates = pd.date_range('2025-01-01', periods=length, freq='5min', tz='UTC')
    data = pd.DataFrame({'Date': dates, 'segment_id': 0,
                         **{f: np.zeros(length) for f in FEATURES}})
    data.loc[0, 'log_return'] = 1.0  # not in a 60-candle sequence's final candle
    data.loc[61, 'log_return'] = 1.0  # only last window is positive
    expected = {'sequences': 3, 'proxy_positive': 1}
    X, y, ends = _make_windows(data, np.zeros((length, 7)), expected,
                              {'extreme_return': .5, 'range_expansion': .5, 'volatility_burst': .5}, 'Date')
    assert X.shape == (3, 60, 7)
    assert y.tolist() == [0, 0, 1]
    assert len(ends) == 3


def test_gap_aware_window_guard():
    length = 121
    dates = pd.date_range('2025-01-01', periods=length, freq='5min', tz='UTC').to_list()
    dates[60:] = [d + pd.Timedelta(days=1) for d in dates[60:]]
    data = pd.DataFrame({'Date': dates, 'segment_id': [0]*60 + [1]*61,
                         **{f: np.zeros(length) for f in FEATURES}})
    X, y, _ = _make_windows(data, np.zeros((length, 7)),
                            {'sequences': 3, 'proxy_positive': 0},
                            {'extreme_return': .5, 'range_expansion': .5, 'volatility_burst': .5}, 'Date')
    assert X.shape[0] == 3   # first segment contributes 1; second contributes 2


def test_fail_closed_on_proxy_count_mismatch():
    dates = pd.date_range('2025-01-01', periods=60, freq='5min', tz='UTC')
    data = pd.DataFrame({'Date': dates, 'segment_id': 0,
                         **{f: np.zeros(60) for f in FEATURES}})
    with pytest.raises(FairnessError, match='Proxy-positive mismatch'):
        _make_windows(data, np.zeros((60, 7)), {'sequences': 1, 'proxy_positive': 1},
                      {'extreme_return': .5, 'range_expansion': .5, 'volatility_burst': .5}, 'Date')


def _synthetic_manifest_and_csv(tmp_path):
    rng = np.random.default_rng(7)
    n = 1000
    df = pd.DataFrame(rng.normal(0, 0.06, size=(n, len(FEATURES))), columns=list(FEATURES))
    # Exactly one outlying observation every 37 candles; some positives in each 100-row block.
    df.loc[np.arange(19, n, 37), 'log_return'] = 1.2
    df['Date'] = pd.date_range('2024-01-01', periods=n, freq='5min', tz='UTC')
    df['segment_id'] = 0
    csv_path = tmp_path / 'synthetic_data.csv'
    df.to_csv(csv_path, index=False)
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    folds = []
    for i in range(5):
        train_end = 400 + i*100
        bounds = {'train':(0,train_end),'validation':(train_end,train_end+100),
                  'test':(train_end+100,train_end+200)}
        parts = {}
        for name,(a,b) in bounds.items():
            last = np.arange(a+59, b)
            positives = int((np.abs(df.loc[last, 'log_return']) > .7).sum())
            parts[name] = {
                'row_bounds': [a,b], 'rows': b-a, 'sequences': b-a-59,
                'proxy_positive': positives, 'proxy_prevalence': positives/(b-a-59),
                'start': str(df['Date'].iloc[a]), 'end': str(df['Date'].iloc[b-1]),
            }
        folds.append({'fold':i+1,'fold_id':f'fold_{i+1:02}', 'parts':parts,
                      'train_proxy_thresholds':{'extreme_return':.7,'range_expansion':2.0,'volatility_burst':2.0}})
    manifest = {'phase':'6F','protocol':'last_causal3','source_sha256':digest,
                'features': list(FEATURES),'sequence_length':60,'folds':folds}
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    return path, csv_path


def test_synthetic_end_to_end_no_training_checkpoint_needed(tmp_path):
    manifest, source = _synthetic_manifest_and_csv(tmp_path)
    out = tmp_path / 'outputs'
    code = main(['--manifest', str(manifest), '--source', str(source),
                 '--repo-root', str(tmp_path), '--out', str(out),
                 '--folds', '1', '2', '--models', 'zscore', 'training_median',
                 '--run', '--skip-source-hash'])
    assert code == 0
    rows = (out / 'fold_model_metrics.csv').read_text()
    assert rows.count('\n') == 5
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['status'] == 'completed' and len(summary['folds']) == 2
    assert (out / 'fold_01' / 'zscore_test_predictions.npz').exists()
    with pytest.raises(FairnessError, match='already exists'):
        main(['--manifest', str(manifest), '--source', str(source),
              '--repo-root', str(tmp_path), '--out', str(out),
              '--folds', '1', '--models', 'zscore', '--run', '--skip-source-hash'])


def test_can_preflight_real_manifest_without_data(tmp_path):
    manifest = ROOT / 'reference' / 'walkforward_design_manifest.json'
    assert main(['--manifest', str(manifest), '--preflight']) == 0


def test_reject_real_timestamp_boundary_drift_even_when_format_is_valid(tmp_path):
    """The formatter bug is fixed without weakening boundary guards."""
    manifest_path, source = _synthetic_manifest_and_csv(tmp_path)
    m = json.loads(manifest_path.read_text())
    m['folds'][0]['parts']['train']['start'] = '2024-01-01 00:05:00+00:00'
    manifest_path.write_text(json.dumps(m))
    with pytest.raises(FairnessError, match='Timestamp range mismatch in fold_01 train'):
        main(['--manifest', str(manifest_path), '--source', str(source),
              '--repo-root', str(tmp_path), '--out', str(tmp_path/'drift_output'),
              '--folds', '1', '--models', 'zscore', '--run', '--skip-source-hash'])


def test_real_manifest_uses_space_separated_utc_boundaries():
    """Regression: do not assume Timestamp.isoformat's 'T' separator."""
    m = json.loads((ROOT / 'reference' / 'walkforward_design_manifest.json').read_text())
    assert m['folds'][0]['parts']['train']['start'] == '2023-11-06 21:30:00+00:00'
    x = pd.Timestamp(m['folds'][0]['parts']['train']['start'])
    assert x == pd.Timestamp('2023-11-06T21:30:00+00:00')


def test_validation_ba_tie_uses_original_smallest_score_policy():
    # All-positive and all-negative both achieve BA=0.5; original prefers
    # all-positive (smallest cutoff) when no candidate exceeds 0.5.
    y = np.array([0, 1, 0, 1])
    scores = np.array([4., 3., 2., 1.])  # deliberately inversely predictive
    selected = select_balanced_accuracy_threshold(y, scores)
    assert selected['validation_balanced_accuracy'] == pytest.approx(0.5)
    assert selected['threshold'] == pytest.approx(1.0)
    assert selected['tie_break'] == 'smallest_score_attaining_maximum_BA'


def test_canonical_median_matches_archived_fold1_hashes_and_metrics():
    manifest = json.loads((ROOT / 'reference' / 'walkforward_design_manifest.json').read_text())
    fold = manifest['folds'][0]
    original = json.loads((ROOT / 'reference' / 'fold_01_original_median_metrics.json').read_text())
    # A deliberately wrong reference fingerprint must be rejected before
    # copying any of its test metrics into fairness outputs.
    x = np.zeros((1,60,7), dtype=np.float32)
    from baseline_fairness import FoldData
    stub = FoldData(x, x, x, np.zeros(1), np.zeros(fold['parts']['validation']['sequences'], dtype=np.int8),
                    np.r_[np.ones(973,dtype=np.int8), np.zeros(14467-973,dtype=np.int8)],
                    np.empty(1), np.empty(1), np.empty((1,7)))
    recorded = reuse_canonical_training_median(
        ROOT / 'reference' / 'fold_01_original_median_metrics.json', fold, stub)
    assert recorded['test_metrics']['roc_auc'] == pytest.approx(0.7861052325642504)
    assert recorded['test_metrics']['balanced_accuracy'] == pytest.approx(0.6326222640003984)
    assert recorded['threshold_selection']['threshold'] == pytest.approx(original['selection']['threshold'])
    bad = json.loads(json.dumps(fold))
    bad['parts']['train']['sequence_sha256'] = '0'*64
    with pytest.raises(FairnessError,match='tensor SHA mismatch'):
        reuse_canonical_training_median(
            ROOT / 'reference' / 'fold_01_original_median_metrics.json', bad, stub)


def test_frozen_prepared_sequence_parity_and_fail_closed(tmp_path):
    from baseline_fairness import FoldData, sha256
    timestamps = pd.date_range('2026-01-01',periods=3,freq='5min',tz='UTC')
    sample = np.arange(3*60*7,dtype=np.float32).reshape(3,60,7)/10000
    parts = {}
    for split in ('train','validation','test'):
        split_dir = tmp_path/'sequences'
        label_dir = tmp_path/'labels'
        split_dir.mkdir(exist_ok=True); label_dir.mkdir(exist_ok=True)
        xp = split_dir/f'X_{split}.npy'
        np.save(xp, sample)
        lp = label_dir/f'{split}_labels.csv'
        pd.DataFrame({'sequence_id': range(3),'end_timestamp': timestamps,
                      'last_causal3': [0,1,0]}).to_csv(lp,index=False)
        parts[split] = {'sequences':3,'sequence_sha256':sha256(xp),'label_sha256':sha256(lp)}
    stub = FoldData(sample,sample,sample,
                    np.array([0,1,0]),np.array([0,1,0]),np.array([0,1,0]),
                    timestamps.strftime('%Y-%m-%dT%H:%M:%S%z').to_numpy(),
                    timestamps.strftime('%Y-%m-%dT%H:%M:%S%z').to_numpy(),
                    np.zeros((6,7)))
    fold = {'fold_id':'fold_01','parts':parts}
    output=verify_and_use_prepared_arrays(tmp_path,fold,stub)
    assert np.array_equal(output.X_train,sample)
    assert np.array_equal(output.y_validation, [0,1,0])
    # Tampering with a saved tensor must not silently change model scoring.
    wrong = sample.copy(); wrong[0,0,0] += 0.1
    np.save(tmp_path/'sequences'/'X_test.npy', wrong)
    with pytest.raises(FairnessError,match='tensor SHA-256 mismatch'):
        verify_and_use_prepared_arrays(tmp_path,fold,stub)
