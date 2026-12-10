"""Phase 6E/2: five-seed 7D feature-error Gaussian-mixture ablation.

K=1 full-covariance Gaussian and K=1..10 BIC-selected GMM are fitted to
TRAIN reconstruction-error vectors only. StandardScaler fits TRAIN only.
Thresholds are selected with VALIDATION labels; TEST labels only evaluate.
Historical MAE and scalar-GMM metrics are read-only controls.
"""
from __future__ import annotations
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .compare_lstm_median import METRICS, aggregate, score_array, sha256
from .median_baseline import aligned_labels
from .shared_threshold import calibrate_and_evaluate

SPLITS = ('train','validation','test')


def load_feature_error(path:Path,expected:int)->np.ndarray:
    array = np.load(path,mmap_mode='r',allow_pickle=False)
    if array.shape != (expected,7):
        raise ValueError(f'{path}: expected ({expected},7), found {array.shape}')
    values = np.asarray(array,dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f'{path}: errors must be finite and nonnegative')
    return values


def transform_training_only(train:np.ndarray, validation:np.ndarray, test:np.ndarray):
    for x in (train,validation,test):
        if x.ndim != 2 or x.shape[1]!=7 or not np.isfinite(x).all() or np.any(x<0):
            raise ValueError('Require nonnegative finite (N,7) errors')
    scaler=StandardScaler()
    xtrain=scaler.fit_transform(train)
    xval=scaler.transform(validation)
    xtest=scaler.transform(test)
    if not all(np.isfinite(x).all() for x in (xtrain,xval,xtest)):
        raise ValueError('Nonfinite standardized errors')
    return scaler,(xtrain,xval,xtest)


def fit_gaussians_bic(xtrain:np.ndarray,max_components:int=10,seed:int=42,
                      n_init:int=2,max_iter:int=200,reg_covar:float=1e-5):
    if xtrain.ndim!=2 or xtrain.shape[1]!=7 or len(xtrain)<max_components+1 or not np.isfinite(xtrain).all():
        raise ValueError('Invalid (N,7) standardized training array')
    if max_components<1 or n_init<1 or max_iter<1 or reg_covar<=0:
        raise ValueError('Invalid GMM hyperparameters')
    models={}
    records=[]
    for k in range(1,max_components+1):
        gm=GaussianMixture(n_components=k,covariance_type='full',n_init=n_init,
                           random_state=seed, max_iter=max_iter,reg_covar=reg_covar)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            gm.fit(xtrain)
        row={'k':k,'bic':float(gm.bic(xtrain)),'aic':float(gm.aic(xtrain)),
             'converged':bool(gm.converged_),'iterations':int(gm.n_iter_),
             'convergence_warnings':sum(issubclass(w.category,ConvergenceWarning) for w in caught)}
        records.append(row)
        if not gm.converged_:
            raise RuntimeError(f'GMM K={k} did not converge; no silent model selection')
        models[k]=gm
    # Tie rule: smallest K, never tuned on validation/test performance.
    selected=min(records,key=lambda item:(item['bic'],item['k']))['k']
    return models[1],models[selected],records,int(selected)


def negative_log_density(model:GaussianMixture,values:np.ndarray)->np.ndarray:
    values=np.asarray(values,dtype=np.float64)
    if values.ndim!=2 or values.shape[1]!=7 or not np.isfinite(values).all():
        raise ValueError('GMM requires finite (N,7) vectors')
    scores=-model.score_samples(values)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite negative log-density')
    return np.asarray(scores,dtype=np.float64)


def delta_metrics(candidate:dict,baseline:dict)->dict:
    return {m:float(candidate[m])-float(baseline[m]) for m in METRICS}


def assert_metrics_equal(actual:dict,expected:dict,seed:int,context:str,tol:float=1e-9)->None:
    for metric in METRICS:
        if abs(float(actual[metric])-float(expected[metric]))>tol:
            raise ValueError(f'Seed {seed}: {context} {metric} does not reproduce archived evaluation')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--sequences',type=Path,required=True)
    p.add_argument('--feature-errors',type=Path,required=True)
    p.add_argument('--comparison-json',type=Path,required=True)
    p.add_argument('--scalar-gmm-json',type=Path,required=True)
    p.add_argument('--validation-labels',type=Path,required=True)
    p.add_argument('--test-labels',type=Path,required=True)
    p.add_argument('--protocol',choices=('original_any60','last_causal3','at_least2_causal3'),default='last_causal3')
    p.add_argument('--max-components',type=int,default=10)
    p.add_argument('--n-init',type=int,default=2)
    p.add_argument('--max-iter',type=int,default=200)
    p.add_argument('--reg-covar',type=float,default=1e-5)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()):
        p.error(f'Output must be new or empty: {output}')
    runs=args.runs.resolve()
    comparison=json.loads(args.comparison_json.read_text(encoding='utf-8'))
    scalar_gmm=json.loads(args.scalar_gmm_json.read_text(encoding='utf-8'))
    feature_manifest=json.loads((args.feature_errors/'feature_error_manifest.json').read_text(encoding='utf-8'))
    run_manifest=json.loads((runs/'run_manifest.json').read_text(encoding='utf-8'))
    seeds=[int(s) for s in run_manifest['seeds']]
    if not (len(seeds)==5 and len(set(seeds))==5 and seeds==comparison['seeds']==scalar_gmm['seeds']==feature_manifest['seeds']):
        raise ValueError('Five-seed provenance mismatch across Phase 6B/C/D/E')
    if args.protocol!=comparison['protocol'] or args.protocol!=scalar_gmm['protocol']:
        raise ValueError('Labeling protocol mismatch')
    if feature_manifest['source_run_manifest_sha256']!=sha256(runs/'run_manifest.json'):
        raise ValueError('Training manifest differs from Phase 6E extraction')
    if feature_manifest['source_phase6c_json_sha256']!=sha256(args.comparison_json):
        raise ValueError('Phase 6C comparison differs from Phase 6E extraction')
    lengths={}
    hashes={}
    for split in SPLITS:
        path=args.sequences/f'X_{split}.npy'
        arr=np.load(path,mmap_mode='r',allow_pickle=False)
        if arr.ndim!=3 or arr.shape[1:]!=(60,7) or not len(arr):
            raise ValueError(f'{split}: expected nonempty (N,60,7) input')
        lengths[split]=len(arr)
        hashes[split]=sha256(path)
    if not(hashes==comparison['input_hashes']==scalar_gmm['input_hashes']==feature_manifest['source_sequence_hashes']):
        raise ValueError('Input hashes do not match frozen Phase 6 training/evaluation')
    label_hashes={'validation':sha256(args.validation_labels),'test':sha256(args.test_labels)}
    if not(label_hashes==comparison['label_hashes']==scalar_gmm['label_hashes']):
        raise ValueError('Label hashes do not match the earlier ablations')
    val_y=aligned_labels(args.validation_labels,lengths['validation'],args.protocol)
    test_y=aligned_labels(args.test_labels,lengths['test'],args.protocol)
    if len(np.unique(val_y))!=2 or len(np.unique(test_y))!=2:
        raise ValueError('Proxy labels must contain both classes')
    output.mkdir(parents=True,exist_ok=True)
    rows=[]; bic_rows=[]; per_seed={}; notices=[]
    for seed in seeds:
        source_folder=runs/f'seed_{seed}'
        source_summary=json.loads((source_folder/'summary.json').read_text(encoding='utf-8'))
        checkpoint_hash=sha256(source_folder/'best.weights.h5')
        if checkpoint_hash!=source_summary['best_checkpoint_sha256'] or checkpoint_hash!=feature_manifest['outputs'][str(seed)]['checkpoint_sha256']:
            raise ValueError(f'Seed {seed}: checkpoint altered')
        extracted_folder=args.feature_errors/f'seed_{seed}'
        error_vectors={}
        for split in SPLITS:
            path=extracted_folder/f'{split}_error_7d.npy'
            if sha256(path)!=feature_manifest['outputs'][str(seed)]['splits'][split]['file_sha256']:
                raise ValueError(f'Seed {seed} {split}: feature-error hash mismatch')
            error_vectors[split]=load_feature_error(path,lengths[split])
        scaler,(xtrain,xval,xtest)=transform_training_only(*(error_vectors[s] for s in SPLITS))
        gaussian, gmm, bic_table, selected_k=fit_gaussians_bic(
            xtrain,max_components=args.max_components,seed=seed,n_init=args.n_init,
            max_iter=args.max_iter,reg_covar=args.reg_covar)
        if selected_k==args.max_components:
            notices.append(f'Seed {seed}: selected K={selected_k} is search upper bound')
        for row in bic_table:
            bic_rows.append({'seed':seed,**row,'chosen':row['k']==selected_k})
        saved_direct={s:score_array(source_folder/f'{s}_mae.npy',lengths[s])
                      for s in ('validation','test')}
        direct=calibrate_and_evaluate(saved_direct['validation'],val_y,saved_direct['test'],test_y)
        prior_direct=comparison['per_seed'][str(seed)]
        assert_metrics_equal(direct['test_metrics'],prior_direct['test_metrics'],seed,'direct MAE')
        if abs(float(direct['selection']['threshold'])-float(prior_direct['selection']['threshold']))>1e-9:
            raise ValueError(f'Seed {seed}: MAE threshold mismatch')
        prior_scalar=scalar_gmm['per_seed'][str(seed)]['gmm_negative_log_density']
        assert_metrics_equal(scalar_gmm['per_seed'][str(seed)]['direct_mae']['test_metrics'],
                             direct['test_metrics'],seed,'scalar GMM control')
        scores={
            '7d_gaussian':(negative_log_density(gaussian,xval),negative_log_density(gaussian,xtest)),
            '7d_gmm':(negative_log_density(gmm,xval),negative_log_density(gmm,xtest))
        }
        fitted={name:calibrate_and_evaluate(val_scores,val_y,test_scores,test_y)
                for name,(val_scores,test_scores) in scores.items()}
        out_seed=output/f'seed_{seed}'
        out_seed.mkdir(exist_ok=False)
        for name,(val_scores,test_scores) in scores.items():
            np.save(out_seed/f'{name}_validation_nll.npy',val_scores)
            np.save(out_seed/f'{name}_test_nll.npy',test_scores)
        np.savez(out_seed/'training_scaler.npz',mean=scaler.mean_,scale=scaler.scale_,var=scaler.var_)
        for name,model in (('gaussian_k1',gaussian),('gmm_bic',gmm)):
            np.savez(out_seed/f'{name}_parameters.npz',weights=model.weights_,means=model.means_,
                     covariances=model.covariances_,precisions_cholesky=model.precisions_cholesky_)
        references={'mae':direct['test_metrics'],'scalar_gmm':prior_scalar['test_metrics'],
                    '7d_gaussian':fitted['7d_gaussian']['test_metrics'],
                    '7d_gmm':fitted['7d_gmm']['test_metrics']}
        row={'seed':seed,'chosen_k_7d':selected_k}
        for name,metric_values in references.items():
            for metric in METRICS:
                row[f'{name}_{metric}']=float(metric_values[metric])
        rows.append(row)
        per_seed[str(seed)] = {
            'k_by_train_bic':selected_k,
            'test_metrics':references,
            'calibration':{name:rec['selection'] for name,rec in fitted.items()},
            'gmm_minus_mae':delta_metrics(references['7d_gmm'],references['mae']),
            'gmm_minus_scalar_gmm':delta_metrics(references['7d_gmm'],references['scalar_gmm']),
            'gmm_minus_gaussian_k1':delta_metrics(references['7d_gmm'],references['7d_gaussian']),
            'artifact_sha256':{file.name:sha256(file) for file in sorted(out_seed.glob('*')) if file.is_file()},
        }
        (out_seed/'report.json').write_text(json.dumps(per_seed[str(seed)],indent=2),encoding='utf-8')
        print(f'Seed {seed}: 7D K={selected_k}; MAE AUC {references["mae"]["roc_auc"]:.4f}; '
              f'scalar GMM AUC {references["scalar_gmm"]["roc_auc"]:.4f}; '
              f'7D Gaussian AUC {references["7d_gaussian"]["roc_auc"]:.4f}; '
              f'7D GMM AUC {references["7d_gmm"]["roc_auc"]:.4f}',flush=True)
    summary={name:aggregate([{m:r[f'{name}_{m}'] for m in METRICS} for r in rows])
             for name in ('mae','scalar_gmm','7d_gaussian','7d_gmm')}
    differences={comparison_name:aggregate([
        delta_metrics(per_seed[str(seed)]['test_metrics']['7d_gmm'],
                      per_seed[str(seed)]['test_metrics'][base]) for seed in seeds])
        for comparison_name,base in (('7d_gmm_minus_mae','mae'),
                                    ('7d_gmm_minus_scalar_gmm','scalar_gmm'),
                                    ('7d_gmm_minus_gaussian_k1','7d_gaussian'))}
    # Exact historical controls, to avoid accidentally reporting a different evaluation.
    for metric in METRICS:
        if abs(summary['mae'][metric]['mean']-comparison['aggregate'][metric]['mean'])>1e-9:
            raise ValueError(f'Phase 6C MAE aggregation differed for {metric}')
        if abs(summary['scalar_gmm'][metric]['mean']-scalar_gmm['gmm_nll_aggregate'][metric]['mean'])>1e-9:
            raise ValueError(f'Phase 6D scalar GMM aggregation differed for {metric}')
    pd.DataFrame(rows).to_csv(output/'per_seed_7d_comparison.csv',index=False)
    pd.DataFrame(bic_rows).to_csv(output/'training_bic_7d.csv',index=False)
    result={'phase':'6E','protocol':args.protocol,'seeds':seeds,'n_train':lengths['train'],
            'n_validation':lengths['validation'],'n_test':lengths['test'],
            'feature_vector':'mean absolute reconstruction error per engineered feature, over 60 timesteps',
            'feature_transform':'StandardScaler fitted on training 7D errors only, used for validation/test',
            'gaussian':'one full-covariance Gaussian fit on training 7D errors',
            'gmm':'full-covariance Gaussian mixture; K chosen by training BIC only',
            'gmm_config':{'k_range':[1,args.max_components],'n_init':args.n_init,
                          'max_iter':args.max_iter,'reg_covar':args.reg_covar},
            'threshold':'validation balanced accuracy, shared with Phase 6C/D',
            'aggregate':summary,'paired_seed_differences':differences,'per_seed':per_seed,
            'input_hashes':hashes,'label_hashes':label_hashes,
            'source_phase6c_sha256':sha256(args.comparison_json),
            'source_phase6d_sha256':sha256(args.scalar_gmm_json),
            'source_extraction_manifest_sha256':sha256(args.feature_errors/'feature_error_manifest.json'),
            'notices':notices,
            'limitations':'Overlapping test sequences; proxy labels not verified anomalies. Five-seed SD is initialization variability, not a temporal confidence interval. Model choice by test metrics would invalidate held-out assessment.'}
    (output/'phase6e_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('\nFIVE-SEED MEAN ROC-AUC AND AP')
    for name in ('mae','scalar_gmm','7d_gaussian','7d_gmm'):
        print(f'{name:14s} ROC-AUC {summary[name]["roc_auc"]["mean"]:.4f} +/- {summary[name]["roc_auc"]["sample_sd"]:.4f} | '
              f'AP {summary[name]["average_precision"]["mean"]:.4f} +/- {summary[name]["average_precision"]["sample_sd"]:.4f}')
    for notice in notices: print('NOTE:',notice)
    print('\nSaved:',output)

if __name__=='__main__':
    main()
