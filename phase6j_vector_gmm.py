#!/usr/bin/env python3
"""Phase 6J: frozen 5-fold × 5-seed, seven-dimensional GMM ablation.

Input: ORIGINAL Phase 6F prepared sequences, trained checkpoints, saved scalar MAE;
       ORIGINAL Phase 6G one-dimensional GMM reports.
No LSTM training. The only new fitted objects are training-only StandardScaler
and 7D full-covariance GaussianMixture models. No held-out labels in fitting or
threshold calibration. All results are exploratory proxy-label evaluations.

Run from the DATASCI2-Thesis repository root with the original TensorFlow env.
See docs/experiments/phase6/README_PHASE6J.md for commands and caveats.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import inspect
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import phase6j_reference_6g as ref

SEEDS = ref.SEEDS
SPLITS = ref.SPLITS
METRICS = ref.METRICS
PROTOCOL = ref.PROTOCOL
FACTORY_MODULES = (
    'src.modeling.architecture.autoencoder',
    'src.experiments.phase6.multiseed_train',
    'src.experiments.phase6.train_lstm',
)
FACTORY_NAMES = (
    'LSTMAutoencoder', 'build_model', 'build_autoencoder', 'build_lstm_autoencoder',
    'build_lstm_ae', 'create_model', 'make_model', 'make_autoencoder',
)


class Phase6JError(ValueError):
    pass


def plain_json(obj: object) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)


def save_json_atomic(path: Path, obj: object) -> None:
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(plain_json(obj) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, path)


def file_sha(path: Path) -> str:
    return ref.digest(path)


def validated_factory_kwargs(fn: Any) -> dict[str, object]:
    """Bind known shape arguments, not model architecture/hyperparameters.

    Unrecognized mandatory args are deliberately refused rather than guessed.
    """
    signature = inspect.signature(fn)
    supplied = {}
    shape_names = {'input_shape': (60, 7), 'shape': (60, 7)}
    length_names = {'sequence_length', 'seq_len', 'timesteps', 'time_steps', 'window_size', 'n_timesteps'}
    feature_names = {'n_features', 'num_features', 'feature_dim', 'features', 'input_dim', 'n_inputs'}
    for name, p in signature.parameters.items():
        if p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            continue
        if p.kind is p.POSITIONAL_ONLY and p.default is inspect.Parameter.empty:
            raise Phase6JError(f'Builder {fn.__module__}.{fn.__name__} has required positional-only parameter {name!r}')
        if name in shape_names:
            supplied[name] = shape_names[name]
        elif name in length_names:
            supplied[name] = 60
        elif name in feature_names:
            supplied[name] = 7
        elif p.default is inspect.Parameter.empty:
            raise Phase6JError(
                f'Builder {fn.__module__}.{fn.__name__} requires unknown parameter {name!r}. '
                'Provide a small zero-argument wrapper via --factory module:function.'
            )
    signature.bind(**supplied)
    return supplied


def find_builder(spec: str, hyperparameters: dict | None = None) -> tuple[Any, str, dict[str, object]]:
    # Canonical Phase 6F architecture. Its defaults (64/16) differ from the
    # actually trained frozen checkpoints (128/32), so use recorded metadata.
    if spec == 'auto':
        try:
            from src.modeling.architecture.autoencoder import LSTMAutoencoder
            hyper = hyperparameters or {}
            for key in ('hidden_units', 'latent_dim', 'dropout'):
                if key not in hyper:
                    raise Phase6JError(f'Frozen run manifest lacks architecture hyperparameter {key!r}')
            return (LSTMAutoencoder,
                    'src.modeling.architecture.autoencoder:LSTMAutoencoder',
                    {'hidden_units': int(hyper['hidden_units']),
                     'latent_dim': int(hyper['latent_dim']),
                     'dropout': float(hyper['dropout']),
                     'sequence_length': 60, 'feature_count': 7})
        except ImportError:
            pass  # Optional alternate version; try named factory discovery below.
    if spec != 'auto':
        if ':' not in spec:
            raise Phase6JError('--factory must be auto or importable.module:builder_function')
        module_name, function_name = spec.rsplit(':', 1)
        mod = importlib.import_module(module_name)
        fn = getattr(mod, function_name)
        if not callable(fn):
            raise Phase6JError(f'{spec} is not callable')
        return fn, spec, validated_factory_kwargs(fn)
    notes = []
    for module_name in FACTORY_MODULES:
        try:
            mod = importlib.import_module(module_name)
        except (ImportError, ModuleNotFoundError) as exc:
            notes.append(f'{module_name}: import failed ({exc})')
            continue
        found = []
        for name in FACTORY_NAMES:
            fn = getattr(mod, name, None)
            if callable(fn):
                try:
                    return fn, f'{module_name}:{name}', validated_factory_kwargs(fn)
                except (TypeError, ValueError, Phase6JError) as exc:
                    found.append(f'{name} unusable: {exc}')
        notes.append(f'{module_name}: ' + (', '.join(found) if found else 'no known builder names'))
    raise Phase6JError(
        'Unable to find compatible original Phase 6F architecture factory. '
        'Inspect src/experiments/phase6/multiseed_train.py and pass '
        '--factory path.to.module:function. Do NOT guess a replacement architecture.\n' + '\n'.join(notes)
    )


def build_frozen_model(factory: tuple[Any, str, dict[str, object]], checkpoint: Path):
    fn, spec, kwargs = factory
    model = fn(**kwargs)
    if isinstance(model, (tuple, list)) and model and hasattr(model[0], 'load_weights'):
        model = model[0]
    if not hasattr(model, 'load_weights') or not hasattr(model, 'predict'):
        raise Phase6JError(f'{spec} did not return a Keras-compatible model')
    # The canonical architecture is a subclassed Keras Model. Execute a dummy
    # forward pass to create variables before loading a .weights.h5 checkpoint.
    try:
        model(np.zeros((1, 60, 7), dtype=np.float32), training=False)
    except TypeError:
        model(np.zeros((1, 60, 7), dtype=np.float32))
    # Keras fails if the supplied network cannot load the frozen checkpoint.
    model.load_weights(str(checkpoint))
    try:
        ishape = model.input_shape
        oshape = model.output_shape
        if isinstance(ishape, (tuple, list)) and tuple(ishape[-2:]) != (60, 7):
            raise Phase6JError(f'Input shape from {spec} is {ishape}, expected (None, 60, 7)')
        if isinstance(oshape, (tuple, list)) and tuple(oshape[-2:]) != (60, 7):
            raise Phase6JError(f'Output shape from {spec} is {oshape}, expected (None, 60, 7)')
    except (AttributeError, TypeError):
        pass  # raw-score parity below is the non-negotiable geometry/weight check
    return model


def feature_errors(model: Any, x_path: Path, *, batch: int) -> np.ndarray:
    """Mean_t |X[t,j] - reconstruct(X)[t,j]|, shape (n_sequences, 7).

    float32 input matches TensorFlow training conventions; parity against the
    original saved scalar MAE is mandatory before any fitted model is accepted.
    """
    x = np.load(x_path, mmap_mode='r', allow_pickle=False)
    if x.ndim != 3 or x.shape[1:] != (60, 7):
        raise Phase6JError(f'{x_path}: expected (N,60,7), got {x.shape}')
    vector = np.empty((len(x), 7), dtype=np.float64)
    for start in range(0, len(x), batch):
        stop = min(start + batch, len(x))
        source = np.asarray(x[start:stop], dtype=np.float32)
        pred = model.predict(source, batch_size=batch, verbose=0)
        if isinstance(pred, (tuple, list)):
            raise Phase6JError(f'Unexpected multi-output model at {x_path}')
        pred = np.asarray(pred)
        if pred.shape != source.shape or not np.isfinite(pred).all():
            raise Phase6JError(f'Invalid reconstruction for {x_path}: got {pred.shape}')
        # Replay Phase 6F's float32 reconstruction-error arithmetic. The original
        # multiseed_train.recon_mae subtracts float32 source and float32 prediction,
        # takes abs(), then NumPy mean; casting both operands to float64 BEFORE
        # subtraction is a different, unnecessary numerical path.
        if pred.dtype != np.float32:
            raise Phase6JError(f'Frozen model emitted {pred.dtype}; expected float32 as in Phase 6F')
        vector[start:stop] = np.abs(source - pred).mean(axis=1, dtype=np.float32)
    if not np.isfinite(vector).all() or (vector < 0).any():
        raise Phase6JError(f'Nonfinite/negative feature reconstruction errors: {x_path}')
    return vector


def check_mae_parity(vector: np.ndarray, archived_mae: np.ndarray, *, atol: float, rtol: float) -> dict:
    """Reject mismatch of checkpoint, architecture, input arrays or error formula."""
    if vector.ndim != 2 or vector.shape[1] != 7 or len(vector) != len(archived_mae):
        raise Phase6JError('Feature-wise errors must be (N,7) and align to archived MAE')
    if not np.isfinite(vector).all() or (vector < 0).any():
        raise Phase6JError('Invalid seven-dimensional feature error vector')
    reconstructed = vector.mean(axis=1)
    delta = np.abs(reconstructed - archived_mae)
    max_abs = float(delta.max())
    mean_abs = float(delta.mean())
    worst = int(np.argmax(delta))
    if not np.allclose(reconstructed, archived_mae, rtol=rtol, atol=atol):
        raise Phase6JError(
            '7D-to-scalar MAE parity FAILED: max abs discrepancy '
            f'{max_abs:.9g} (row {worst}, stored {archived_mae[worst]:.9g}, '
            f'recomputed {reconstructed[worst]:.9g}). Check the ORIGINAL model '
            'factory/checkpoint and reconstruction casting. Do not raise tolerance '
            'just to make a mismatched model pass.'
        )
    return {'max_absolute_difference': max_abs, 'mean_absolute_difference': mean_abs,
            'worst_row': worst, 'atol': atol, 'rtol': rtol, 'passed': True}


def vector_cache_metadata(fold: dict, seed: int, source: dict, *, factory_name: str,
                          parity_atol: float, parity_rtol: float,
                          inference_batch_size: int) -> dict:
    return {
        'phase': '6J', 'fold': fold['fold_id'], 'seed': seed,
        'checkpoint_sha256': source['checkpoint_sha256'],
        'X_sha256': {s: fold['info']['parts'][s]['sequence_sha256'] for s in SPLITS},
        'MAE_sha256': {s: file_sha(source['paths'][s]) for s in SPLITS},
        'training_manifest_sha256': file_sha(source['paths']['train'].parent.parent / 'run_manifest.json'),
        'factory': factory_name, 'atol': parity_atol, 'rtol': parity_rtol,
        'inference_batch_size': inference_batch_size,
        'reconstruction_arithmetic': 'float32_sub_abs_mean_same_as_phase6f',
        'representation': 'seven_featurewise_mean_abs_errors_over_60_timesteps',
        'feature_order': 'EXACT_INPUT_AXIS_ORDER_FROM_PHASE6F',
    }


def load_or_make_vectors(fold: dict, seed: int, source: dict, outdir: Path, factory_spec: str,
                         *, batch: int, atol: float, rtol: float) -> tuple[dict[str, np.ndarray], Path, dict]:
    archive = outdir / f'seed_{seed}_7d_vectors.npz'
    # This is the actual original batch size that generated the frozen MAE.
    original_run_path = source['paths']['train'].parent.parent / 'run_manifest.json'
    original_run = ref.load_json(original_run_path)
    saved_batch = int(original_run['hyperparameters']['batch_size'])
    if saved_batch < 1:
        raise Phase6JError(f'{original_run_path}: invalid training/inference batch_size {saved_batch}')
    if batch is not None and batch != saved_batch:
        raise Phase6JError(
            f'Phase 6F generated MAE with batch_size={saved_batch}, but Phase 6J requested '
            f'{batch}. Remove --batch-size to replay the archived value exactly.')
    batch = saved_batch
    print(f'  {fold["fold_id"]}/seed{seed}: replaying original Phase 6F batch_size={batch}', flush=True)
    # For resume, use only a cache that can be matched back to inputs and raw MAE.
    if archive.is_file():
        with np.load(archive, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata_json'].item()))
            vectors = {s: np.asarray(data[s], dtype=np.float64) for s in SPLITS}
        if not all(meta.get(k) == v for k, v in (
            ('phase', '6J'), ('fold', fold['fold_id']), ('seed', seed),
            ('checkpoint_sha256', source['checkpoint_sha256']),
            ('X_sha256', {s: fold['info']['parts'][s]['sequence_sha256'] for s in SPLITS}),
            ('MAE_sha256', {s: file_sha(source['paths'][s]) for s in SPLITS}),
            ('training_manifest_sha256', file_sha(source['paths']['train'].parent.parent / 'run_manifest.json')),
            ('representation', 'seven_featurewise_mean_abs_errors_over_60_timesteps'),
            ('inference_batch_size', batch),
            ('reconstruction_arithmetic', 'float32_sub_abs_mean_same_as_phase6f'),
        )):
            raise Phase6JError(f'{archive}: cache provenance mismatch; do not reuse')
        parities = {s: check_mae_parity(vectors[s], source['MAE'][s], atol=atol, rtol=rtol)
                    for s in SPLITS}
        return vectors, archive, parities

    # Load factory only when reconstruction is necessary, preserving safe resume.
    folder = fold['fold_id']
    checkpoint = source['paths']['train'].parent / 'best.weights.h5'
    archived_run = original_run
    factory = find_builder(factory_spec, archived_run.get('hyperparameters', {}))
    print(f'  {folder}/seed{seed}: loading frozen model via {factory[1]}', flush=True)
    model = build_frozen_model(factory, checkpoint)
    vectors = {}
    parities = {}
    try:
        for s in SPLITS:
            x_path = fold['base'] / 'sequences' / f'X_{s}.npy'
            print(f'    reconstructing {s}: {len(source["MAE"][s]):,} sequences', flush=True)
            vectors[s] = feature_errors(model, x_path, batch=batch)
            parities[s] = check_mae_parity(vectors[s], source['MAE'][s], atol=atol, rtol=rtol)
            print(f'    MAE parity {s}: max abs diff {parities[s]["max_absolute_difference"]:.3g}', flush=True)
    finally:
        del model
        try:
            import tensorflow as tf
            tf.keras.backend.clear_session()
        except ImportError:
            pass
    meta = vector_cache_metadata(fold, seed, source, factory_name=factory[1],
                                 parity_atol=atol, parity_rtol=rtol,
                                 inference_batch_size=batch)
    save_npz_atomic(archive, **vectors, metadata_json=np.array(plain_json(meta)))
    return vectors, archive, parities


def fit_7d_gmm(train: np.ndarray, validation: np.ndarray, test: np.ndarray,
               *, k_values: list[int], n_init: int, max_iter: int,
               reg_covar: float, random_state: int) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    if not all(a.ndim == 2 and a.shape[1] == 7 and len(a) > 1 and
               np.isfinite(a).all() and (a >= 0).all() for a in (train, validation, test)):
        raise Phase6JError('GMM requires three finite nonnegative (N,7) arrays')
    scaler = StandardScaler().fit(train)
    xt = scaler.transform(train)
    xv = scaler.transform(validation)
    xh = scaler.transform(test)
    if not all(np.isfinite(a).all() for a in (xt, xv, xh)):
        raise Phase6JError('Nonfinite standardized feature-wise errors')
    candidates = []
    best = None
    best_bic = math.inf
    for k in k_values:
        gm = GaussianMixture(
            n_components=k, covariance_type='full', n_init=n_init,
            max_iter=max_iter, reg_covar=reg_covar, random_state=random_state
        )
        gm.fit(xt)  # train only, no labels
        bic = float(gm.bic(xt))
        aic = float(gm.aic(xt))
        item = {'K': k, 'BIC': bic, 'AIC': aic, 'converged': bool(gm.converged_),
                'iterations': int(gm.n_iter_), 'lower_bound': float(gm.lower_bound_)}
        candidates.append(item)
        if gm.converged_ and np.isfinite(bic) and bic < best_bic:
            best = gm
            best_bic = bic
    if best is None:
        raise Phase6JError('No 7D GMM candidate converged to a finite training BIC')
    val_nll = -best.score_samples(xv)
    test_nll = -best.score_samples(xh)
    if not np.isfinite(val_nll).all() or not np.isfinite(test_nll).all():
        raise Phase6JError('GMM produced nonfinite NLL anomaly scores')
    recipe = {
        'input': '7D_featurewise_60_timestep_MAE', 'scaler': 'training_only_StandardScaler',
        'covariance_type': 'full', 'k_candidates': k_values, 'selection': 'minimum_training_BIC_converged_only',
        'n_init': n_init, 'max_iter': max_iter, 'reg_covar': reg_covar, 'random_state': random_state,
        'best_K': int(best.n_components), 'best_BIC': best_bic,
        'score_rule': 'negative_log_density_higher_is_more_anomalous',
        'candidates': candidates, 'sklearn_version': sklearn_version,
    }
    params = {'training_mean': scaler.mean_.astype(np.float64),
              'training_scale': scaler.scale_.astype(np.float64),
              'gmm_weights': best.weights_.astype(np.float64),
              'gmm_means': best.means_.astype(np.float64),
              'gmm_covariances': best.covariances_.astype(np.float64),
              'gmm_precisions_cholesky': best.precisions_cholesky_.astype(np.float64)}
    return recipe, val_nll, test_nll, params


def check_scalar_reference(fold: dict, seed: int, source: dict, scalar_dir: Path) -> tuple[dict, Path, dict, dict]:
    doc = scalar_dir / fold['fold_id'] / f'seed_{seed}.json'
    if not doc.is_file():
        raise Phase6JError(f'Missing original 1D GMM report: {doc}')
    archived = ref.load_json(doc)
    if (archived.get('phase') != '6G' or archived.get('protocol') != PROTOCOL or
        archived.get('fold') != fold['fold_id'] or archived.get('seed') != seed or
        archived.get('checkpoint_sha256') != source['checkpoint_sha256']):
        raise Phase6JError(f'{doc}: 1D scalar report provenance mismatch')
    for s in SPLITS:
        if archived['MAE_input_SHA256'].get(s) != file_sha(source['paths'][s]):
            raise Phase6JError(f'{doc}: scalar MAE input SHA mismatch ({s})')
    yv, yt = fold['labels']['validation'], fold['labels']['test']
    val, test = source['MAE']['validation'], source['MAE']['test']
    selection = ref.choose_threshold(yv, val)
    metrics = ref.test_metrics(yt, test, selection['threshold'])
    ref.assert_raw_mae_parity(metrics, source['phase6f_metrics'])
    for m in METRICS:
        if not math.isclose(archived['raw_MAE']['test_metrics'][m], metrics[m], rel_tol=0, abs_tol=2e-10):
            raise Phase6JError(f'{doc}: scalar 6G raw MAE parity failed for {m}')
    if not math.isclose(float(archived['raw_MAE']['threshold_selection']['threshold']),
                        float(selection['threshold']), rel_tol=0, abs_tol=1e-12):
        raise Phase6JError(f'{doc}: raw MAE validation threshold parity failed')
    return archived, doc, selection, metrics


def experiment_row(report: dict) -> dict:
    v = report['vector_7d']['test_metrics']
    s = report['scalar_1d']['test_metrics']
    r = report['raw_mae']['test_metrics']
    row = {
        'fold': report['fold'], 'seed': report['seed'],
        'selected_7d_K': report['vector_7d']['recipe']['best_K'],
        'n_test': v['n_test'], 'positive_test': v['positives'],
        'threshold_7d_validation_BA': report['vector_7d']['selection']['threshold'],
        'validation_BA_7d': report['vector_7d']['selection']['validation_balanced_accuracy'],
    }
    for m in METRICS:
        row[f'raw_{m}'] = r[m]
        row[f'1d_{m}'] = s[m]
        row[f'7d_{m}'] = v[m]
        row[f'delta_7d_minus_raw_{m}'] = v[m] - r[m]
        row[f'delta_7d_minus_1d_{m}'] = v[m] - s[m]
    return row


def summarize_reports(reports: list[dict], expected_folds: list[int], seeds: list[int]) -> tuple[list[dict], list[dict], dict]:
    rows = [experiment_row(r) for r in reports]
    if len({(r['fold'], r['seed']) for r in rows}) != len(rows):
        raise Phase6JError('Duplicate fold-seed report')
    fold_rows = []
    for f in expected_folds:
        subset = [r for r in rows if r['fold'] == f'fold_{f:02d}']
        if len(subset) != len(seeds) or {r['seed'] for r in subset} != set(seeds):
            raise Phase6JError(f'fold_{f:02d}: incomplete/mismatched seed reports')
        row = {'fold': f'fold_{f:02d}', 'n_seeds': len(seeds)}
        for m in METRICS:
            for variant in ('raw', '1d', '7d'):
                row[f'{variant}_{m}'] = float(np.mean([r[f'{variant}_{m}'] for r in subset]))
            for delta in ('delta_7d_minus_raw', 'delta_7d_minus_1d'):
                row[f'{delta}_{m}'] = float(np.mean([r[f'{delta}_{m}'] for r in subset]))
        fold_rows.append(row)
    overall = {}
    for m in METRICS:
        overall[m] = {
            'raw_mean': float(np.mean([r[f'raw_{m}'] for r in fold_rows])),
            'scalar_1d_mean': float(np.mean([r[f'1d_{m}'] for r in fold_rows])),
            'vector_7d_mean': float(np.mean([r[f'7d_{m}'] for r in fold_rows])),
            'delta_7d_minus_raw_mean': float(np.mean([r[f'delta_7d_minus_raw_{m}'] for r in fold_rows])),
            'delta_7d_minus_1d_mean': float(np.mean([r[f'delta_7d_minus_1d_{m}'] for r in fold_rows])),
            'folds_7d_beats_raw': int(sum(r[f'delta_7d_minus_raw_{m}'] > 0 for r in fold_rows)),
            'folds_7d_beats_1d': int(sum(r[f'delta_7d_minus_1d_{m}'] > 0 for r in fold_rows)),
        }
    summary = {
        'phase': '6J', 'status': 'COMPLETE_25_RUN' if len(rows) == 25 and len(fold_rows) == 5 else 'PARTIAL_SCOPE',
        'protocol': PROTOCOL, 'n_folds': len(expected_folds), 'n_seeds_per_fold': len(seeds),
        'n_seed_fold_pairs': len(rows), 'GMM_configuration': '7D full covariance, training BIC, validation BA threshold',
        'primary_test_metrics': ['roc_auc', 'balanced_accuracy'],
        'threshold_selection': 'validation_balanced_accuracy_only',
        'overall_fold_macro': overall,
        'selected_7d_K_counts': dict(Counter(str(r['selected_7d_K']) for r in rows)),
        'limitations': [
            'Proxy labels are derived from price features and are not external market-event ground truth.',
            'The 7D follow-up is exploratory after inspection of original 1D test performance; do not claim a pristine independent test-selection result.',
            'Overlapping windows, historical folds, and training seeds are dependent; no IID standard errors or tests on 25 runs.',
            'Higher GMM NLL can arise from unusually low reconstruction error as well as high error.',
            'Per-fold mean over seeds, followed by equal-weight mean over folds; no pooled F1 or test-label-based calibration.',
        ],
    }
    return rows, fold_rows, summary


def csv_atomic(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise Phase6JError('Empty CSV rows')
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def prepare_output(out: Path, config: dict, *, resume: bool) -> None:
    if out.is_dir() and any(out.iterdir()):
        if not resume:
            raise Phase6JError(f'{out} exists and is nonempty; use a NEW --out or --resume for same experiment')
        config_path = out / 'run_configuration.json'
        if not config_path.is_file() or ref.load_json(config_path) != config:
            raise Phase6JError('Cannot resume: experiment configuration differs from saved run')
        return
    if out.exists() and not out.is_dir():
        raise Phase6JError(f'Not a directory: {out}')
    if resume:
        raise Phase6JError('Cannot resume: no previously configured output exists')
    out.mkdir(parents=True, exist_ok=False)
    save_json_atomic(out / 'run_configuration.json', config)
    (out / 'INCOMPLETE_RUN.txt').write_text(
        'Not yet a completed Phase 6J experiment. Do not cite until this marker is removed.\n', encoding='utf-8'
    )


def run(args: argparse.Namespace, config: dict, design: dict) -> None:
    out = args.out.resolve()
    prepare_output(out, config, resume=args.resume)
    reports = []
    for num in args.folds:
        fold = ref.verify_fold(args.prepared, args.runs, design, num, args.seeds)
        fold['base'] = args.prepared / fold['fold_id']
        folder = out / fold['fold_id']
        folder.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            src = fold['seeds'][seed]
            old, scalar_path, raw_selection, raw_metrics = check_scalar_reference(fold, seed, src, args.scalar)
            record_path = folder / f'seed_{seed}.json'
            if record_path.is_file():
                record = ref.load_json(record_path)
                if (record.get('phase') != '6J' or record.get('fold') != fold['fold_id'] or
                    record.get('seed') != seed or
                    record.get('checkpoint_sha256') != src['checkpoint_sha256'] or
                    record.get('scalar_source_sha256') != file_sha(scalar_path)):
                    raise Phase6JError(f'{record_path}: existing report provenance mismatch')
                for name, sha in record.get('artifacts_sha256', {}).items():
                    if file_sha(folder / name) != sha:
                        raise Phase6JError(f'{record_path}: saved artifact hash mismatch: {name}')
                print(f'{fold["fold_id"]}/seed{seed}: VERIFIED saved report (resume)', flush=True)
                reports.append(record)
                continue
            vectors, vector_path, parity = load_or_make_vectors(
                fold, seed, src, folder, args.factory,
                batch=args.batch_size, atol=args.mae_atol, rtol=args.mae_rtol
            )
            recipe, val_nll, test_nll, params = fit_7d_gmm(
                vectors['train'], vectors['validation'], vectors['test'],
                k_values=args.k_values, n_init=args.gmm_n_init,
                max_iter=args.max_iter, reg_covar=args.reg_covar,
                random_state=args.gmm_random_state,
            )
            selection = ref.choose_threshold(fold['labels']['validation'], val_nll)
            metrics = ref.test_metrics(fold['labels']['test'], test_nll, selection['threshold'])
            model_path = folder / f'seed_{seed}_7d_fit_parameters.npz'
            score_path = folder / f'seed_{seed}_7d_scores.npz'
            save_npz_atomic(model_path, **params)
            save_npz_atomic(score_path, validation_7d_nll=val_nll, test_7d_nll=test_nll)
            record = {
                'phase': '6J', 'protocol': PROTOCOL, 'fold': fold['fold_id'], 'seed': seed,
                'checkpoint_sha256': src['checkpoint_sha256'],
                'scalar_source_sha256': file_sha(scalar_path),
                'prepared_design_sha256': config['prepared_design_sha256'],
                'raw_mae': {'selection': raw_selection, 'test_metrics': raw_metrics},
                'scalar_1d': {'selection': old['GMM']['threshold_selection'],
                              'recipe': old['GMM']['recipe'], 'test_metrics': old['GMM']['test_metrics']},
                'vector_7d': {'recipe': recipe, 'selection': selection, 'test_metrics': metrics,
                              '7d_to_archived_raw_mae_parity': parity},
                'artifacts_sha256': {
                    vector_path.name: file_sha(vector_path),
                    model_path.name: file_sha(model_path),
                    score_path.name: file_sha(score_path),
                },
            }
            save_json_atomic(record_path, record)
            reports.append(record)
            print(f'{fold["fold_id"]}/seed{seed}: K={recipe["best_K"]} '
                  f'ΔROC-AUC(vs 1D)={metrics["roc_auc"]-old["GMM"]["test_metrics"]["roc_auc"]:+.5f}, '
                  f'ΔBA(vs 1D)={metrics["balanced_accuracy"]-old["GMM"]["test_metrics"]["balanced_accuracy"]:+.5f}',
                  flush=True)
    rows, fold_rows, summary = summarize_reports(reports, args.folds, args.seeds)
    summary['config_sha256'] = file_sha(out / 'run_configuration.json')
    summary['source_fingerprints'] = {
        'prepared_design_sha256': config['prepared_design_sha256'],
        'phase6j_reference_6g_sha256': config['reference_code_sha256'],
    }
    csv_atomic(out / 'per_seed_metrics.csv', rows)
    csv_atomic(out / 'fold_mean_metrics.csv', fold_rows)
    save_json_atomic(out / 'phase6j_summary.json', summary)
    (out / 'INCOMPLETE_RUN.txt').unlink(missing_ok=True)
    print('\nFINAL SUMMARIES — held-out ROC-AUC and BA (fold macro, not pooled):', flush=True)
    for m in ('roc_auc', 'balanced_accuracy'):
        x = summary['overall_fold_macro'][m]
        print(f'  {m}: raw={x["raw_mean"]:.5f}, 1D={x["scalar_1d_mean"]:.5f}, '
              f'7D={x["vector_7d_mean"]:.5f}; 7D − 1D={x["delta_7d_minus_1d_mean"]:+.5f}; '
              f'7D better in {x["folds_7d_beats_1d"]}/{len(args.folds)} folds', flush=True)
    print(f'COMPLETED: {len(rows)} fold-seed runs | {out}', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true', help='Verify manifests/inputs/references, do not fit or write output')
    group.add_argument('--run', action='store_true', help='Run 7D reconstruction, fitting, and paired evaluation')
    ap.add_argument('--prepared', type=Path, default=Path('reproduction/phase6/walkforward_prepared_01'))
    ap.add_argument('--runs', type=Path, default=Path('reproduction/phase6/walkforward_runs_01'))
    ap.add_argument('--scalar', type=Path, default=Path('reproduction/phase6/phase6g_gmm_25runs_01'))
    ap.add_argument('--out', type=Path, help='NEW output directory; use --resume for an interrupted matching run')
    ap.add_argument('--folds', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    ap.add_argument('--factory', default='auto', help='Original Phase6F model builder: auto or module:function')
    ap.add_argument('--batch-size', type=int, default=None,
                    help='Optional guard: must match original Phase 6F manifest; default auto-replay')
    ap.add_argument('--k-max', type=int, default=10, help='K candidates are 1 through k-max, train BIC selection')
    ap.add_argument('--gmm-n-init', type=int, default=2)
    ap.add_argument('--max-iter', type=int, default=200)
    ap.add_argument('--reg-covar', type=float, default=1e-5)
    ap.add_argument('--gmm-random-state', type=int, default=42)
    ap.add_argument('--mae-atol', type=float, default=2e-6)
    ap.add_argument('--mae-rtol', type=float, default=1e-5)
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    args.prepared = args.prepared.resolve()
    args.runs = args.runs.resolve()
    args.scalar = args.scalar.resolve()
    args.folds = sorted(args.folds)
    args.seeds = sorted(args.seeds)
    args.k_values = list(range(1, args.k_max + 1))
    if (not args.folds or len(args.folds) != len(set(args.folds)) or not set(args.folds).issubset(set(range(1, 6))) or
        not args.seeds or len(args.seeds) != len(set(args.seeds)) or not set(args.seeds).issubset(set(SEEDS)) or
        not (1 <= args.k_max <= 20) or args.gmm_n_init < 1 or
        (args.batch_size is not None and args.batch_size < 1) or args.max_iter < 1 or
        args.mae_atol < 0 or args.mae_rtol < 0 or not (0 < args.reg_covar < 1)):
        ap.error('Invalid folds, seeds, BIC range, batch size, or GMM/tolerance settings')
    if args.run and args.out is None:
        ap.error('--run requires --out')
    if args.preflight and args.resume:
        ap.error('--resume is only valid with --run')
    design_path = args.prepared / 'walkforward_design_manifest.json'
    design = ref.load_json(design_path)
    if (design.get('phase') != '6F' or design.get('protocol') != PROTOCOL or
        design.get('sequence_length') != 60 or len(design.get('folds', [])) != 5 or
        len(design.get('source_sha256', '')) != 64):
        raise Phase6JError('Unrecognized Phase 6F chronological design')
    if args.out is not None:
        out = args.out.resolve()
        if any(out == p or out in p.parents or p in out.parents for p in (args.prepared, args.runs, args.scalar)):
            raise Phase6JError('Output must not overlap any archived input directory')
    if args.preflight:
        for num in args.folds:
            fold = ref.verify_fold(args.prepared, args.runs, design, num, args.seeds)
            fold['base'] = args.prepared / fold['fold_id']
            for seed in args.seeds:
                check_scalar_reference(fold, seed, fold['seeds'][seed], args.scalar)
            print(f'{fold["fold_id"]}: verified {len(args.seeds)} checkpoint(s), split files, original metrics, scalar GMM reports', flush=True)
        print('PREFLIGHT PASS: all requested inputs verified; NO outputs created and NO neural training.', flush=True)
        print('NOTE: model factory/weights and reconstructed 7D-to-scalar parity are tested during --run.', flush=True)
        return
    config = {
        'phase': '6J', 'protocol': PROTOCOL,
        'prepared': str(args.prepared), 'runs': str(args.runs), 'scalar': str(args.scalar),
        'prepared_design_sha256': file_sha(design_path),
        'runner_code_sha256': file_sha(Path(__file__)),
        'architecture_source_sha256': {name: file_sha(Path('src/modeling/architecture') / name)
                                       if (Path('src/modeling/architecture') / name).is_file() else None
                                       for name in ('autoencoder.py','encoder.py','decoder.py')},
        'reference_code_sha256': file_sha(Path(ref.__file__)),
        'folds': args.folds, 'seeds': args.seeds, 'factory': args.factory,
        'gmm': {'K': args.k_values, 'n_init': args.gmm_n_init, 'max_iter': args.max_iter,
                'reg_covar': args.reg_covar, 'random_state': args.gmm_random_state,
                'covariance_type': 'full'},
        'batch_size': args.batch_size, 'parity': {'mae_atol': args.mae_atol, 'mae_rtol': args.mae_rtol},
    }
    try:
        run(args, config, design)
    except Exception as exc:
        print(f'PHASE 6J NOT COMPLETE: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        print('No original checkpoints, Phase 6F, or Phase 6G artifacts have been modified.', file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    main()
