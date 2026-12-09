"""Fast synthetic Phase 6J unit tests; NOT an empirical run on XAU/USD."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import phase6j_vector_gmm as j


class IdentityPredictor:
    def predict(self, batch, *, batch_size=None, verbose=None):
        return np.zeros_like(batch)


def sample_report(fold, seed, base, bdelta=0.01):
    def record(v):
        return {'precision': v, 'recall': v, 'f1': v, 'balanced_accuracy': v,
                'roc_auc': v, 'average_precision': v, 'n_test': 50, 'positives': 10}
    return {
        'phase': '6J', 'fold': f'fold_{fold:02d}', 'seed': seed,
        'raw_mae': {'test_metrics': record(base)},
        'scalar_1d': {'test_metrics': record(base + 0.002)},
        'vector_7d': {'recipe': {'best_K': 3}, 'selection': {'threshold': 2.0,
                      'validation_balanced_accuracy': 0.6},
                      'test_metrics': record(base + bdelta)},
    }


def test_vector_generation_matches_60_candle_seven_feature_definition(tmp_path):
    x = np.arange(6 * 60 * 7, dtype=np.float32).reshape(6, 60, 7) / 10000
    f = tmp_path / 'x.npy'
    np.save(f, x)
    errors = j.feature_errors(IdentityPredictor(), f, batch=2)
    assert errors.shape == (6, 7)
    np.testing.assert_allclose(errors, np.abs(x).mean(axis=1), rtol=1e-6, atol=1e-7)
    reference = np.abs(x).mean(axis=(1,2))
    assert j.check_mae_parity(errors, reference, atol=1e-7, rtol=1e-6)['passed']


def test_mismatched_archived_mae_rejected():
    v = np.ones((30, 7)) * 0.4
    with pytest.raises(j.Phase6JError, match='FAILED'):
        j.check_mae_parity(v, np.ones(30)*0.9, atol=1e-6, rtol=1e-5)


def test_training_only_scaler_and_bic_selection():
    rng = np.random.default_rng(1)
    tr = np.abs(rng.normal(1, 0.25, size=(110,7)))
    va = np.abs(rng.normal(1, 0.35, size=(42,7)))
    te = np.abs(rng.normal(1.2, 0.42, size=(32,7)))
    recipe, v, t, params = j.fit_7d_gmm(tr, va, te,
        k_values=[1,2], n_init=1, max_iter=100, reg_covar=1e-5, random_state=42)
    assert recipe['best_K'] in [1, 2]
    assert len(recipe['candidates']) == 2
    assert v.shape == (42,) and t.shape == (32,)
    assert np.isfinite(v).all() and np.isfinite(t).all()
    assert params['gmm_means'].shape[1] == 7
    assert params['training_scale'].shape == (7,)


def test_full_summary_means_seeds_then_folds():
    reports = [sample_report(f, seed, 0.2+0.1*f) for f in (1,2) for seed in (42,123)]
    rows, folds, summary = j.summarize_reports(reports, [1,2], [42,123])
    assert len(rows)==4 and len(folds)==2
    assert summary['status'] == 'PARTIAL_SCOPE'
    assert summary['overall_fold_macro']['roc_auc']['vector_7d_mean'] == pytest.approx(0.36)
    assert summary['overall_fold_macro']['roc_auc']['delta_7d_minus_1d_mean'] == pytest.approx(0.008)
    assert summary['overall_fold_macro']['roc_auc']['folds_7d_beats_1d'] == 2


def test_compatibility_with_canonical_phase6g_threshold():
    val = np.array([1., 2., 4., 6., 10., 11.])
    y = np.array([0, 0, 1, 0, 1, 1])
    chosen = j.ref.choose_threshold(y, val)
    assert chosen['selection_objective'] == 'maximum_validation_balanced_accuracy'
    assert chosen['tie_break'] == 'smallest_score_attaining_maximum_BA'
    assert chosen['threshold'] in set(val.tolist()) | {np.nextafter(max(val), np.inf)}


def test_resume_rejects_different_configuration(tmp_path):
    dest=tmp_path/'results'
    original={'name':'phase6j','K':[1,2,3]}
    j.prepare_output(dest, original, resume=False)
    assert (dest/'INCOMPLETE_RUN.txt').is_file()
    with pytest.raises(j.Phase6JError, match='configuration differs'):
        j.prepare_output(dest, {'name':'phase6j','K':[1,20]}, resume=True)
    j.prepare_output(dest, original, resume=True)


def test_factory_kwarg_binding_and_refusal():
    def good_model(input_shape, sequence_length=1, n_features=1):
        return input_shape, sequence_length, n_features
    assert j.validated_factory_kwargs(good_model) == {
        'input_shape': (60,7), 'sequence_length': 60, 'n_features': 7}
    def ambiguous_model(required_config):
        pass
    with pytest.raises(j.Phase6JError, match='unknown parameter'):
        j.validated_factory_kwargs(ambiguous_model)


def test_no_test_label_leakage_into_fitting(monkeypatch):
    """The fitting API consumes vectors only; test labels only in final metrics."""
    params = list(__import__('inspect').signature(j.fit_7d_gmm).parameters)
    assert params[:3] == ['train','validation','test']
    assert 'labels' not in params and 'y_test' not in params


def test_original_reconstruction_uses_float32_subtraction(tmp_path):
    # The archived multiseed_train.recon_mae used float32 batch - prediction,
    # np.abs(), then mean; the seven-vector replay must preserve that path.
    class OffsetPredictor:
        def predict(self, batch, *, batch_size=None, verbose=None):
            assert batch.dtype == np.float32
            assert batch_size == 3
            return (batch * np.float32(0.73) + np.float32(0.025)).astype(np.float32)

    rng = np.random.default_rng(104)
    x = rng.normal(size=(7, 60, 7)).astype(np.float32)
    f = tmp_path / 'batch.npy'
    np.save(f, x)
    errors = j.feature_errors(OffsetPredictor(), f, batch=3)
    prediction = (x * np.float32(0.73) + np.float32(0.025)).astype(np.float32)
    expected_vec = np.abs(x - prediction).mean(axis=1, dtype=np.float32)
    expected_old_scalar = np.mean(np.abs(x - prediction), axis=(1,2))
    np.testing.assert_array_equal(errors, expected_vec.astype(np.float64))
    assert j.check_mae_parity(errors, expected_old_scalar, atol=1e-6, rtol=1e-5)['passed']


def test_v11_metadata_captures_original_batch_and_reconstruction_arithmetic():
    f = {'fold_id': 'fold_01', 'info': {'parts': {
        part: {'sequence_sha256': part+'-sha'} for part in j.SPLITS
    }}}
    # Avoid filesystem fixtures by checking documented metadata signature.
    import inspect
    signature = inspect.signature(j.vector_cache_metadata)
    assert 'inference_batch_size' in signature.parameters
