"""Phase 6E/1: reproduce five frozen LSTM checkpoints and extract 7D errors.

Seven dimensions are mean absolute reconstruction errors PER FEATURE averaged
across 60 timesteps. Original scalar MAE scores are verified, not overwritten.
No model training, hyperparameter fitting, or test-label access occurs here.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from .compare_lstm_median import sha256, score_array


SPLITS = ('train', 'validation', 'test')


def feature_errors_from_batch(original: np.ndarray, reconstructed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (N,7) per-feature MAE and (N,) overall MAE.

    Float32 reduction matches historical recon_mae(model) as closely as possible.
    """
    original = np.asarray(original, dtype=np.float32)
    reconstructed = np.asarray(reconstructed, dtype=np.float32)
    if original.ndim != 3 or original.shape[1:] != (60, 7):
        raise ValueError(f'Expected (N,60,7), found {original.shape}')
    if reconstructed.shape != original.shape:
        raise ValueError(f'Reconstruction shape mismatch: {reconstructed.shape} vs {original.shape}')
    if not np.isfinite(original).all() or not np.isfinite(reconstructed).all():
        raise ValueError('Nonfinite sequence or reconstruction')
    abs_error = np.abs(original - reconstructed)
    return (np.mean(abs_error, axis=1, dtype=np.float32).astype(np.float64),
            np.mean(abs_error, axis=(1, 2), dtype=np.float32).astype(np.float64))


def infer_feature_errors(model, sequences: np.ndarray, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    n = len(sequences)
    errors = np.empty((n, 7), dtype=np.float64)
    scalar_scores = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        batch = np.asarray(sequences[start:start+batch_size], dtype=np.float32)
        reconstruction = model.predict(batch, batch_size=batch_size, verbose=0)
        e7, scalar = feature_errors_from_batch(batch, reconstruction)
        errors[start:start+len(batch)] = e7
        scalar_scores[start:start+len(batch)] = scalar
    return errors, scalar_scores


def verify_scalar_reproduction(recomputed: np.ndarray, archived: np.ndarray,
                               atol: float = 2e-5, rtol: float = 1e-5) -> dict:
    if recomputed.shape != archived.shape:
        raise ValueError('Recomputed and archived scalar scores have different lengths')
    delta = np.abs(np.asarray(recomputed) - np.asarray(archived))
    if not np.allclose(recomputed, archived, atol=atol, rtol=rtol):
        where = int(np.argmax(delta))
        raise ValueError(f'Frozen MAE mismatch at position {where}: '
                         f'recomputed={recomputed[where]:.9g}, archived={archived[where]:.9g}, '
                         f'max_diff={delta.max():.8g}. DO NOT overwrite frozen artifacts.')
    return {'max_abs_diff': float(delta.max(initial=0.0)),
            'mean_abs_diff': float(delta.mean()) if len(delta) else 0.0,
            'atol': atol, 'rtol': rtol}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--sequences', type=Path, required=True)
    p.add_argument('--comparison-json', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error('--batch-size must be positive')
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        p.error(f'Output must be new or empty: {output}')
    runs = args.runs.resolve()
    train_manifest = json.loads((runs/'run_manifest.json').read_text(encoding='utf-8'))
    comparison = json.loads(args.comparison_json.read_text(encoding='utf-8'))
    seeds = [int(s) for s in train_manifest['seeds']]
    if len(seeds) != 5 or len(set(seeds)) != 5 or seeds != comparison['seeds']:
        raise ValueError('The five seed identifiers disagree with Phase 6C')
    config = train_manifest['hyperparameters']
    expected_config = {'hidden_units':128,'latent_dim':32,'dropout':0.10}
    for key, value in expected_config.items():
        if abs(float(config[key]) - value) > 1e-12:
            raise ValueError(f'Architecture {key} differs from fixed Phase 6B configuration')
    arrays, file_hashes = {}, {}
    for split in SPLITS:
        path = (args.sequences/f'X_{split}.npy').resolve()
        arr = np.load(path, mmap_mode='r', allow_pickle=False)
        if arr.ndim != 3 or arr.shape[1:] != (60,7) or not len(arr):
            raise ValueError(f'{split}: expected nonempty (N,60,7)')
        file_hashes[split] = sha256(path)
        if file_hashes[split] != train_manifest['input_sha256'][split] or file_hashes[split] != comparison['input_hashes'][split]:
            raise ValueError(f'{split}: sequence hash does not match both frozen experiments')
        arrays[split] = arr
    # TensorFlow is imported only after all static provenance checks succeed.
    import tensorflow as tf
    from src.modeling.architecture.autoencoder import LSTMAutoencoder
    output.mkdir(parents=True, exist_ok=True)
    output_manifest = {
        'phase':'6E_extract', 'seeds':seeds, 'feature_error_definition':'mean_t abs(X[t,j]-Xhat[t,j])',
        'model_source':'src.modeling.architecture.autoencoder.LSTMAutoencoder',
        'source_run_manifest_sha256':sha256(runs/'run_manifest.json'),
        'source_phase6c_json_sha256':sha256(args.comparison_json),
        'source_sequence_hashes':file_hashes, 'tensorflow':tf.__version__,
        'batch_size':args.batch_size, 'outputs':{}
    }
    for seed in seeds:
        source_folder = runs/f'seed_{seed}'
        source_summary = json.loads((source_folder/'summary.json').read_text(encoding='utf-8'))
        weight_path = source_folder/'best.weights.h5'
        if int(source_summary['seed']) != seed or sha256(weight_path) != source_summary['best_checkpoint_sha256']:
            raise ValueError(f'Seed {seed}: archived best weights altered')
        for split in ('validation','test'):
            if sha256(source_folder/f'{split}_mae.npy') != comparison['per_seed'][str(seed)][f'{split}_mae_sha256']:
                raise ValueError(f'Seed {seed}: archived {split} MAE changed')
        tf.keras.backend.clear_session()
        model = LSTMAutoencoder(hidden_units=128, latent_dim=32, dropout=0.10,
                                sequence_length=60, feature_count=7)
        model(tf.convert_to_tensor(np.asarray(arrays['train'][:1]), dtype=tf.float32))
        model.load_weights(str(weight_path))
        per_split = {}
        output_seed = output/f'seed_{seed}'
        output_seed.mkdir(exist_ok=False)
        for split in SPLITS:
            saved_scalar = score_array(source_folder/f'{split}_mae.npy',len(arrays[split]))
            e7, scalar = infer_feature_errors(model,arrays[split],args.batch_size)
            checks = verify_scalar_reproduction(scalar,saved_scalar)
            out_path = output_seed/f'{split}_error_7d.npy'
            np.save(out_path,e7)
            per_split[split] = {'n_sequences':len(arrays[split]),'file_sha256':sha256(out_path),
                                'original_scalar_mae_sha256':sha256(source_folder/f'{split}_mae.npy'),
                                'scalar_reproduction':checks}
            print(f'Seed {seed} {split}: 7D {e7.shape}, max MAE discrepancy={checks["max_abs_diff"]:.3g}',flush=True)
        output_manifest['outputs'][str(seed)] = {'checkpoint_sha256':source_summary['best_checkpoint_sha256'],
                                                'splits':per_split}
        (output_seed/'extract_report.json').write_text(json.dumps(output_manifest['outputs'][str(seed)],indent=2),encoding='utf-8')
        del model
        gc.collect()
    (output/'feature_error_manifest.json').write_text(json.dumps(output_manifest,indent=2),encoding='utf-8')
    print('Saved seven-dimensional reconstruction errors:',output)

if __name__ == '__main__':
    main()
