"""Phase 6D: scalar-error GMM ablation on frozen five-seed LSTM MAE arrays.

For every seed: fit K=1..10 univariate Gaussian mixtures using TRAIN MAE only,
select K by training BIC, score validation/test using -log density, and apply the
same validation-balanced-accuracy calibration as direct MAE. No LSTM retraining.

Caution: 1D negative log-density is not guaranteed to be monotonic in MAE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from scipy.stats import spearmanr

from .compare_lstm_median import METRICS, aggregate, score_array, sha256
from .median_baseline import aligned_labels
from .shared_threshold import calibrate_and_evaluate


def select_gmm_on_training(
    train_mae: np.ndarray,
    *,
    max_components: int = 10,
    random_state: int = 42,
    reg_covar: float = 1e-6,
    n_init: int = 2,
    max_iter: int = 200,
) -> tuple[GaussianMixture, list[dict]]:
    """Fit and select a scalar GMM by BIC using only training reconstruction errors."""
    values = np.asarray(train_mae, dtype=np.float64)
    if values.ndim != 1 or len(values) < max_components + 1:
        raise ValueError('Training MAE must be 1D with more values than max_components')
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Training MAE must be finite and nonnegative')
    if max_components < 1 or n_init < 1 or reg_covar <= 0:
        raise ValueError('Invalid GaussianMixture fitting parameters')
    X = values.reshape(-1, 1)
    candidates: list[tuple[float, GaussianMixture]] = []
    table: list[dict] = []
    for k in range(1, max_components + 1):
        gm = GaussianMixture(
            n_components=k, covariance_type='full', random_state=random_state,
            reg_covar=reg_covar, n_init=n_init, max_iter=max_iter,
        )
        with warnings.catch_warnings(record=True) as found:
            warnings.simplefilter('always', ConvergenceWarning)
            gm.fit(X)
        bic = float(gm.bic(X))
        aic = float(gm.aic(X))
        converged = bool(gm.converged_)
        table.append({'components': k, 'bic': bic, 'aic': aic,
                      'converged': converged, 'iterations': int(gm.n_iter_),
                      'convergence_warnings': sum(issubclass(w.category, ConvergenceWarning) for w in found)})
        if not converged:
            raise RuntimeError(f'GMM component K={k} did not converge; check BIC selection')
        candidates.append((bic, gm))
    # Earlier K wins BIC ties (no validation/test-informed choice).
    index = min(range(len(candidates)), key=lambda i: candidates[i][0])
    return candidates[index][1], table


def gmm_nll(model: GaussianMixture, mae: np.ndarray) -> np.ndarray:
    values = np.asarray(mae, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('GMM scores require finite, nonnegative 1D MAE')
    score = -model.score_samples(values.reshape(-1, 1))
    if not np.isfinite(score).all():
        raise ValueError('Nonfinite GMM negative log-likelihood')
    return np.asarray(score, dtype=np.float64)


def metric_delta(reference: dict, other: dict) -> dict:
    return {metric: float(other[metric]) - float(reference[metric]) for metric in METRICS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True,
                        help='Directory containing five seed directories and run_manifest.json')
    parser.add_argument('--sequences', type=Path, required=True,
                        help='Directory holding X_train.npy, X_validation.npy, X_test.npy')
    parser.add_argument('--comparison-json', type=Path, required=True,
                        help='Phase 6C comparison_summary.json to verify MAE scores')
    parser.add_argument('--validation-labels', type=Path, required=True)
    parser.add_argument('--test-labels', type=Path, required=True)
    parser.add_argument('--protocol', choices=('original_any60','last_causal3','at_least2_causal3'),
                        default='last_causal3')
    parser.add_argument('--max-components', type=int, default=10)
    parser.add_argument('--n-init', type=int, default=2)
    parser.add_argument('--max-iter', type=int, default=200)
    parser.add_argument('--reg-covar', type=float, default=1e-6)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f'Output directory must be new or empty: {output}')
    runs = args.runs.resolve()
    comparison = json.loads(args.comparison_json.read_text(encoding='utf-8'))
    run_manifest = json.loads((runs/'run_manifest.json').read_text(encoding='utf-8'))
    seeds = [int(s) for s in run_manifest['seeds']]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError(f'Expected exactly five independent seeds, got {seeds}')
    if seeds != [int(s) for s in comparison['seeds']]:
        raise ValueError('Phase 6C comparison seeds differ from training manifest')
    if comparison['protocol'] != args.protocol:
        raise ValueError('Protocol does not match Phase 6C comparison')

    lengths = {}
    input_hashes = {}
    for part in ('train', 'validation', 'test'):
        path = args.sequences / f'X_{part}.npy'
        arr = np.load(path, mmap_mode='r', allow_pickle=False)
        if arr.ndim != 3 or arr.shape[1:] != (60,7):
            raise ValueError(f'{part}: incorrect sequence dimensions {arr.shape}')
        lengths[part] = len(arr)
        input_hashes[part] = sha256(path)
        if input_hashes[part] != run_manifest['input_sha256'][part]:
            raise ValueError(f'{part}: training array hash changed since model training')
    if input_hashes != comparison['input_hashes']:
        raise ValueError('Phase 6C comparison uses different input data')
    label_hashes = {'validation': sha256(args.validation_labels),
                    'test': sha256(args.test_labels)}
    if label_hashes != comparison['label_hashes']:
        raise ValueError('Phase 6C comparison uses different label files')
    validation_y = aligned_labels(args.validation_labels,lengths['validation'],args.protocol)
    test_y = aligned_labels(args.test_labels,lengths['test'],args.protocol)
    if len(set(validation_y)) != 2 or len(set(test_y)) != 2:
        raise ValueError('Both partitions require positive and negative proxy labels')

    output.mkdir(parents=True, exist_ok=True)
    rows, bic_rows, per_seed, notices = [], [], {}, []
    for seed in seeds:
        folder = runs / f'seed_{seed}'
        summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        if int(summary['seed']) != seed:
            raise ValueError(f'Seed summary mismatch: {seed}')
        if sha256(folder/'best.weights.h5') != summary['best_checkpoint_sha256']:
            raise ValueError(f'Frozen LSTM checkpoint changed: seed {seed}')
        values = {
            split: score_array(folder/f'{split}_mae.npy',lengths[split])
            for split in ('train','validation','test')
        }
        prior = comparison['per_seed'][str(seed)]
        for part in ('validation','test'):
            if sha256(folder/f'{part}_mae.npy') != prior[f'{part}_mae_sha256']:
                raise ValueError(f'Seed {seed} {part} MAE differs from Phase 6C scores')
        # Recalculate direct MAE to ensure identical calibration/evaluation code.
        direct = calibrate_and_evaluate(values['validation'], validation_y,values['test'],test_y)
        for metric in METRICS:
            if abs(float(direct['test_metrics'][metric]) - float(prior['test_metrics'][metric])) > 1e-10:
                raise ValueError(f'Direct MAE metric mismatch for seed {seed}: {metric}')
        if abs(float(direct['selection']['threshold'])-float(prior['selection']['threshold'])) > 1e-10:
            raise ValueError(f'Direct MAE validation threshold differs from Phase 6C, seed {seed}')

        gmm, bic_table = select_gmm_on_training(
            values['train'], max_components=args.max_components, random_state=seed,
            reg_covar=args.reg_covar, n_init=args.n_init, max_iter=args.max_iter,
        )
        k = int(gmm.n_components)
        if k == args.max_components:
            notices.append(f'Seed {seed}: BIC minimum occurs at max K={k}; cannot claim a global K optimum')
        for record in bic_table:
            bic_rows.append({'seed':seed,**record,'chosen':record['components']==k})
        validation_nll = gmm_nll(gmm, values['validation'])
        test_nll = gmm_nll(gmm, values['test'])
        fitted = calibrate_and_evaluate(validation_nll, validation_y, test_nll,test_y)
        direct_metrics, gmm_metrics = direct['test_metrics'], fitted['test_metrics']
        raw_corr = spearmanr(values['test'],test_nll).statistic
        corr = float(raw_corr) if np.isfinite(raw_corr) else None
        out_seed = output/f'seed_{seed}'
        out_seed.mkdir()
        np.save(out_seed/'validation_gmm_nll.npy',validation_nll)
        np.save(out_seed/'test_gmm_nll.npy',test_nll)
        np.savez(out_seed/'gmm_parameters.npz',
                 weights=gmm.weights_, means=gmm.means_, covariances=gmm.covariances_,
                 precisions_cholesky=gmm.precisions_cholesky_)
        fitted_params = {
            'seed':seed,'selected_k_by_training_bic':k,
            'converged':bool(gmm.converged_), 'iterations':int(gmm.n_iter_),
            'direct_mae':direct,'gmm_negative_log_density':fitted,
            'test_spearman_correlation_mae_vs_nll':corr,
            'test_metric_gmm_minus_mae':metric_delta(direct_metrics,gmm_metrics),
            'sha256': {
                'train_mae':sha256(folder/'train_mae.npy'),
                'validation_mae':sha256(folder/'validation_mae.npy'),
                'test_mae':sha256(folder/'test_mae.npy'),
                'gmm_parameters':sha256(out_seed/'gmm_parameters.npz'),
                'validation_gmm_nll':sha256(out_seed/'validation_gmm_nll.npy'),
                'test_gmm_nll':sha256(out_seed/'test_gmm_nll.npy'),
                'checkpoint':summary['best_checkpoint_sha256'],
            }
        }
        (out_seed/'report.json').write_text(json.dumps(fitted_params,indent=2,default=float),encoding='utf-8')
        per_seed[str(seed)] = fitted_params
        rows.append({'seed':seed,'chosen_k':k,'test_spearman_mae_nll':corr,
                     **{f'mae_{m}':float(direct_metrics[m]) for m in METRICS},
                     **{f'gmm_{m}':float(gmm_metrics[m]) for m in METRICS},
                     **{f'delta_{m}':float(gmm_metrics[m])-float(direct_metrics[m]) for m in METRICS}})
        print(f'Seed {seed}: K={k}; MAE AUC={direct_metrics["roc_auc"]:.4f}; GMM AUC={gmm_metrics["roc_auc"]:.4f}; '
              f'MAE AP={direct_metrics["average_precision"]:.4f}; GMM AP={gmm_metrics["average_precision"]:.4f}',flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(output/'per_seed_gmm_ablation.csv',index=False)
    pd.DataFrame(bic_rows).to_csv(output/'training_bic_by_seed.csv',index=False)
    direct_aggregate=aggregate([{m:r[f'mae_{m}'] for m in METRICS} for r in rows])
    gmm_aggregate=aggregate([{m:r[f'gmm_{m}'] for m in METRICS} for r in rows])
    delta_aggregate=aggregate([{m:r[f'delta_{m}'] for m in METRICS} for r in rows])
    for metric in METRICS:
        if abs(direct_aggregate[metric]['mean']-comparison['aggregate'][metric]['mean']) > 1e-10:
            raise ValueError(f'Aggregate MAE differs from Phase 6C comparison: {metric}')
    report = {
        'phase':'6D', 'protocol':args.protocol, 'seeds':seeds,
        'n_train':lengths['train'],'n_validation':lengths['validation'],'n_test':lengths['test'],
        'test_proxy_positive':int(test_y.sum()),
        'fitting':'GaussianMixture trained on each frozen LSTM seed train_mae.npy only',
        'component_selection':'minimum training BIC over K=1..max_components, no validation/test choice',
        'gmm_config':{'k_min':1,'k_max':args.max_components,'n_init':args.n_init,
                      'max_iter':args.max_iter,'reg_covar':args.reg_covar,'covariance_type':'full'},
        'scoring':'GMM: negative log-density of scalar MAE. Direct baseline: MAE itself.',
        'threshold_rule':'max validation balanced accuracy; tie: smallest score; higher scores are anomalous',
        'direct_mae_aggregate':direct_aggregate,
        'gmm_nll_aggregate':gmm_aggregate,
        'gmm_minus_direct_aggregate':delta_aggregate,
        'input_hashes':input_hashes,'label_hashes':label_hashes,
        'source_comparison_json_sha256':sha256(args.comparison_json),
        'notices':notices,
        'interpretation_note':'Scalar GMM log-density can be nonmonotonic in MAE. These are repeated-seed metrics on overlapping proxy-labeled test sequences, NOT independent confidence intervals or demonstrated trading utility.',
        'per_seed':per_seed,
    }
    (output/'gmm_ablation_summary.json').write_text(json.dumps(report,indent=2,default=float),encoding='utf-8')
    print('\nMEAN PERFORMANCE ACROSS FIVE SEEDS')
    for metric in METRICS:
        v=direct_aggregate[metric]; g=gmm_aggregate[metric]; d=delta_aggregate[metric]
        print(f'{metric:20s} Direct MAE {v["mean"]:.4f} ± {v["sample_sd"]:.4f} | '
              f'GMM NLL {g["mean"]:.4f} ± {g["sample_sd"]:.4f} | '
              f'delta {d["mean"]:+.4f}')
    for item in notices: print('NOTE:',item)
    print('\nSaved:', output)


if __name__ == '__main__':
    main()
