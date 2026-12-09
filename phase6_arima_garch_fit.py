"""Adapt the existing LGMMA-X ARIMA-GARCH econometric baseline to Phase 6F.

Safe by default: --preflight or --run required. Archival Exp04 unchanged.

Three modes:
 * fixed: fast, explicit ARIMA(1,0,0) + GARCH(1,1) smoke check only.
 * compact: four predeclared, train-BIC ARIMA candidates + three validation-selected GARCH candidates.
 * full: 108 train-only BIC ARIMA candidates and three validation-selected GARCH candidates.

ARIMA returns are train-std normalized for optimizer stability; residuals are
converted back before the original percentage-scaled GARCH fit.
The resulting scores use the original per-candle |ARIMA innovation|/GARCH sigma
and max-of-60-window aggregation. Model fitting and parameter selection never use
held-out test values, except one-step-ahead filtering updates with PAST values.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd

from phase6_arima_garch_bridge import AuditError, sha256, aggregate_scores, load_prepared

ORIGINAL_REPO = 'https://github.com/averageCoder-bit/DATASCI2-Thesis/blob/main/src/baseline/traditional/arima_garch.py'
ORIGINAL_BLOB_SHA = '0d815f8386d165e859fce161cf71de038d68b6ad'
GARCH_CANDIDATES = ((1, 1), (1, 2), (2, 1))
COMPACT_ARIMA_ORDERS = ((0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1))


def require_deps():
    try:
        import statsmodels
        from statsmodels.tsa.arima.model import ARIMA
        import arch
        from arch import arch_model
    except ImportError as exc:
        raise AuditError('Missing econometric dependency. In active WSL venv run: python -m pip install statsmodels arch pyarrow') from exc
    return ARIMA, arch_model, {'statsmodels': statsmodels.__version__, 'arch': arch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}


def checked_returns(frame: pd.DataFrame, split: str, fold: dict, expected_hash: str, source: Path) -> np.ndarray:
    part = fold['parts'][split]
    if sha256(source) != expected_hash:
        raise AuditError(f'{split} parquet changed; SHA256 mismatch')
    if len(frame) != part['rows']:
        raise AuditError(f'{split} row count mismatch')
    if not {'Date', 'segment_id', 'log_return'}.issubset(frame.columns):
        raise AuditError(f'{split} lacks required fields')
    dates = pd.to_datetime(frame['Date'], utc=True, errors='raise')
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise AuditError(f'{split} invalid chronological timestamps')
    if dates.iloc[0] != pd.Timestamp(part['start']) or dates.iloc[-1] != pd.Timestamp(part['end']):
        raise AuditError(f'{split} timestamp bounds mismatch')
    a = frame['log_return'].to_numpy(dtype=np.float64)
    if not np.isfinite(a).all():
        raise AuditError(f'{split} nonfinite returns')
    return a


def select_arima_numeric_scale(train: np.ndarray) -> float:
    """Normalize training log-return std to ~1 for reliable ARIMA MLE.

    Applied to ARIMA inputs and its one-step-ahead filter ONLY. Convert
    innovations back into original log-return units before fitting GARCH.
    Scale is derived strictly from the training partition.
    """
    a=np.asarray(train,dtype=np.float64)
    if a.ndim != 1 or len(a)<30 or not np.isfinite(a).all():
        raise AuditError('ARIMA requires finite one-dimensional training returns')
    std=float(np.std(a))
    if not np.isfinite(std) or std <= 1e-14:
        raise AuditError('ARIMA training returns have zero or near-zero variance')
    scale=1.0/std
    if not np.isfinite(scale):
        raise AuditError('Invalid ARIMA scaling coefficient')
    return float(scale)


def fit_arima_scaled(train_scaled: np.ndarray, ARIMA, order: tuple[int,int,int]):
    """Fit ARIMA with an explicit optimizer iteration budget and convergence check."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit=ARIMA(train_scaled, order=order, trend='c' if order[1]==0 else 'n').fit(
            method_kwargs={'maxiter':500})
    if not bool(fit.mle_retvals.get('converged',False)):
        raise AuditError(f'ARIMA{order} did not converge after scaled fitting; '
                         f'optimizer info: {fit.mle_retvals}')
    if not np.isfinite([fit.aic,fit.bic]).all():
        raise AuditError('ARIMA has nonfinite information criteria')
    return fit


def arima_grid_search(train: np.ndarray, ARIMA, *, mode: str):
    """Select ARIMA with train-only BIC (AIC tie-break); never score test labels.

    ``fixed`` is a smoke test only: historical (1,0,0) is not reselected.
    ``compact`` is a new, transparently reduced grid for practical five-fold work.
    ``full`` mirrors the historical 108-order search (often VERY costly).
    """
    if mode == 'fixed':
        return (1,0,0), [{'order':[1,0,0], 'selection':'fixed historical configuration (SMOKE ONLY)'}]
    if mode == 'compact':
        orders=COMPACT_ARIMA_ORDERS
    elif mode == 'full':
        orders=tuple((p,d,q) for p in range(6) for d in range(3) for q in range(6))
    else:
        raise AuditError('Unknown ARIMA search mode')
    rows=[]
    for index,order in enumerate(orders,1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                res=ARIMA(train, order=order, trend='c' if order[1]==0 else 'n').fit(method_kwargs={'maxiter':500})
            convergence=bool(res.mle_retvals.get('converged', False))
            finite=bool(np.isfinite(res.bic) and np.isfinite(res.aic))
            rows.append({'order':list(order), 'bic':float(res.bic), 'aic':float(res.aic),
                         'converged':convergence, 'eligible':convergence and finite})
        except Exception as exc:
            rows.append({'order':list(order), 'converged':False, 'eligible':False,
                         'error':f'{type(exc).__name__}: {exc}'[:500]})
        if index%10==0 or index==len(orders):
            print(f'    ARIMA candidate {index}/{len(orders)}',flush=True)
    eligible=[r for r in rows if r.get('eligible')]
    if not eligible:
        raise AuditError('No fully converged finite-BIC ARIMA candidate in train-only grid')
    best=min(eligible,key=lambda r:(r['bic'],r['aic'],r['order']))
    return tuple(best['order']),rows


def sequential_residuals(arima_result, validation: np.ndarray, test: np.ndarray, *, scale: float = 1.0):
    # Append updates the filter with PAST observed returns while leaving coefficients fixed.
    # The ARIMA model was fitted in scaled units. Restore original units for GARCH.
    if not np.isfinite(scale) or scale <= 0:
        raise AuditError('Invalid ARIMA residual scale')
    va_result=arima_result.append(validation * scale, refit=False)
    va=np.asarray(va_result.resid[-len(validation):],dtype=np.float64)/scale
    te_result=va_result.append(test * scale, refit=False)
    te=np.asarray(te_result.resid[-len(test):],dtype=np.float64)/scale
    if not np.isfinite(va).all() or not np.isfinite(te).all():
        raise AuditError('ARIMA innovation is nonfinite')
    return va, te


def garch_params(fitted, p: int, q: int):
    params=fitted.params
    omega=float(params['omega'])
    alphas=np.array([float(params[f'alpha[{i}]']) for i in range(1,p+1)],dtype=np.float64)
    betas=np.array([float(params[f'beta[{i}]']) for i in range(1,q+1)],dtype=np.float64)
    if not np.isfinite([omega,*alphas,*betas]).all():
        raise AuditError('Nonfinite GARCH coefficients')
    if omega < 0 or (alphas < 0).any() or (betas < 0).any():
        raise AuditError('Negative GARCH coefficients')
    return omega, alphas, betas


def volatility_roll_forward(new_residuals: np.ndarray, omega: float,
                            alphas: np.ndarray, betas: np.ndarray,
                            history_residuals: np.ndarray, history_sigma: np.ndarray):
    """Forecast sigma_t from earlier residuals and sigmas, THEN observe epsilon_t.

    Exactly mirrors original recursive_garch_volatility(), with percentage scaling.
    """
    p,q=len(alphas),len(betas)
    prior_res=list(np.asarray(history_residuals,dtype=np.float64)*100.)
    prior_var=list(np.square(np.asarray(history_sigma,dtype=np.float64)*100.))
    if len(prior_res)<p or len(prior_var)<q:
        raise AuditError('Insufficient GARCH state history')
    sigmas=np.empty(len(new_residuals),dtype=np.float64)
    for j,epsilon in enumerate(np.asarray(new_residuals,dtype=np.float64)*100.):
        var=omega
        for i,alpha in enumerate(alphas):
            var+=alpha*prior_res[-(i+1)]**2
        for i,beta in enumerate(betas):
            var+=beta*prior_var[-(i+1)]
        if not np.isfinite(var):
            raise AuditError(f'GARCH recursion diverged at candle {j}')
        var=max(var,1e-12)
        sigmas[j]=np.sqrt(var)/100.
        prior_res.append(float(epsilon))
        prior_var.append(float(var))
    return sigmas


def fit_garch_train(residuals, p, q, arch_model):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit=arch_model(residuals*100.,mean='Zero',vol='GARCH',p=p,q=q,dist='normal',rescale=False).fit(disp='off')
    if getattr(fit,'convergence_flag',1)!=0:
        raise AuditError(f'GARCH({p},{q}) nonconverged optimizer convergence_flag={fit.convergence_flag}')
    train_vol=np.asarray(fit.conditional_volatility,dtype=np.float64)/100.
    if len(train_vol)!=len(residuals) or not np.isfinite(train_vol).all() or (train_vol<=0).any():
        raise AuditError('Invalid training GARCH conditional volatility')
    return fit,train_vol


def model_scores(va_res, te_res, tr_res, fit, train_vol, p, q):
    omega, alpha, beta=garch_params(fit,p,q)
    n=max(p,q,2)
    va_vol=volatility_roll_forward(va_res,omega,alpha,beta,tr_res[-n:],train_vol[-n:])
    test_history_res=np.r_[tr_res[-n:],va_res][-n:]
    test_history_vol=np.r_[train_vol[-n:],va_vol][-n:]
    te_vol=volatility_roll_forward(te_res,omega,alpha,beta,test_history_res,test_history_vol)
    if (va_vol<=0).any() or (te_vol<=0).any():
        raise AuditError('Nonpositive held-out conditional volatility')
    va_score=np.abs(va_res)/va_vol
    te_score=np.abs(te_res)/te_vol
    if not np.isfinite(va_score).all() or not np.isfinite(te_score).all():
        raise AuditError('Nonfinite standardized residual score')
    return va_score,te_score


def max_ba_threshold(y, scores):
    """Exact Phase 6F BA threshold and smaller-score tie-rule, using sorted candidate values."""
    y=np.asarray(y,dtype=np.int8)
    s=np.asarray(scores,dtype=np.float64)
    if len(y)!=len(s) or len(s)==0 or not np.isfinite(s).all() or set(np.unique(y))!={0,1}:
        raise AuditError('Threshold requires finite scores and two validation classes')
    idx=np.argsort(-s,kind='mergesort'); so=s[idx]; yo=y[idx]
    ends=np.r_[np.flatnonzero(np.diff(so)!=0),len(s)-1]
    tp=np.cumsum(yo)[ends].astype(float)
    fp=ends+1-tp
    P=float(y.sum());N=float(len(y)-y.sum())
    ba=np.r_[0.5, (tp/P+(N-fp)/N)/2]
    thresholds=np.r_[np.nextafter(so[0],np.inf),so[ends]]
    if not np.isfinite(thresholds).all():
        raise AuditError('Threshold includes nonfinite values')
    best=np.flatnonzero(ba==ba.max())[-1]
    return float(thresholds[best]),float(ba[best])


def read_labels(prepared_root, fold_number, split, count, manifest):
    labels=pd.read_csv(prepared_root/f'fold_{fold_number:02d}'/'labels'/f'{split}_labels.csv')
    if len(labels)!=count or int(labels['last_causal3'].sum())!=manifest['parts'][split]['proxy_positive']:
        raise AuditError('Prepared label length/prevalence mismatch')
    y=labels['last_causal3'].to_numpy(dtype=np.int8)
    if not np.isin(y,[0,1]).all():
        raise AuditError('Nonbinary labels')
    return y


def make_candle_frame(candles, scores):
    return pd.DataFrame({'timestamp':pd.to_datetime(candles['Date'],utc=True),
                         'segment_id':candles['segment_id'], 'score':scores})


def verify_fold(prepared: Path, d: dict, fold_number: int):
    fold=d['folds'][fold_number-1]
    if fold.get('fold')!=fold_number or fold.get('fold_id')!=f'fold_{fold_number:02d}':
        raise AuditError('Fold index/order mismatch')
    base=prepared/f'fold_{fold_number:02d}'
    local=json.loads((base/'fold_manifest.json').read_text(encoding='utf-8'))
    if local!=fold:
        raise AuditError('Fold manifest differs from frozen Phase 6F design')
    frames={}
    for split in ('train','validation','test'):
        path=base/'splits'/f'{split}.parquet'
        if sha256(path)!=fold['parts'][split]['split_sha256']:
            raise AuditError(f'{split} SHA-256 mismatch')
        frame=pd.read_parquet(path)
        checked_returns(frame,split,fold,fold['parts'][split]['split_sha256'],path)
        frames[split]=frame
    if not (pd.to_datetime(frames['train']['Date'].iloc[-1],utc=True)<pd.to_datetime(frames['validation']['Date'].iloc[0],utc=True)<pd.to_datetime(frames['test']['Date'].iloc[0],utc=True)):
        raise AuditError('Cross-split chronology invalid')
    # Verify saved sequence shape/timestamp labels for validation/test. This reads frozen tensors (mmap).
    for split in ('validation','test'):
        from phase6_arima_garch_bridge import load_prepared
        load_prepared(prepared,fold_number,split)
    return fold,frames


def run_fold(args, prepared, d, fold_number, ARIMA, arch_model, versions, outroot):
    fold,frames=verify_fold(prepared,d,fold_number)
    train,valid,test=[frames[x]['log_return'].to_numpy(dtype=np.float64) for x in ('train','validation','test')]
    fold_id=f'fold_{fold_number:02d}'
    print(f'[{fold_id}] ARIMA selection mode: {args.search_mode}',flush=True)
    t0=time.monotonic()
    arima_scale=select_arima_numeric_scale(train)
    train_scaled=train*arima_scale
    print(f'[{fold_id}] ARIMA numeric scaling: train std={np.std(train):.6g}, '
          f'factor={arima_scale:.6g}; residuals restored before GARCH',flush=True)
    order, search_log=arima_grid_search(train_scaled,ARIMA,mode=args.search_mode)
    result=fit_arima_scaled(train_scaled,ARIMA,order)
    train_res=np.asarray(result.resid,dtype=np.float64)/arima_scale
    if len(train_res)!=len(train) or not np.isfinite(train_res).all():
        raise AuditError('ARIMA training residual invalid')
    va_res,te_res=sequential_residuals(result,valid,test,scale=arima_scale)
    print(f'[{fold_id}] ARIMA{order} fitted; selecting GARCH using validation BA only...',flush=True)
    candidates=GARCH_CANDIDATES if args.search_mode in ('compact','full') else GARCH_CANDIDATES[:1]
    va_y=read_labels(prepared,fold_number,'validation',fold['parts']['validation']['sequences'],fold)
    selection=[];winner=None
    for p,q in candidates:
        try:
            fit,train_vol=fit_garch_train(train_res,p,q,arch_model)
            va_candle,_=model_scores(va_res,np.array([],dtype=float),train_res,fit,train_vol,p,q)
            va_table=aggregate_scores(frames['validation'],pd.read_parquet(prepared/fold_id/'metadata'/'validation_sequence_metadata.parquet'),make_candle_frame(frames['validation'],va_candle))
            thr,ba=max_ba_threshold(va_y,va_table['score'].to_numpy())
            record={'garch_p':p,'garch_q':q,'validation_balanced_accuracy':ba,'validation_threshold':thr,'aic':float(fit.aic),'bic':float(fit.bic),'converged':True}
            selection.append(record)
            print(f'[{fold_id}] GARCH({p},{q}) BA={ba:.5f}',flush=True)
            if winner is None or ba>winner['ba']:
                winner={'fit':fit,'train_vol':train_vol,'p':p,'q':q,'ba':ba,'threshold':thr,'va_candle':va_candle,'va_table':va_table}
        except Exception as e:
            selection.append({'garch_p':p,'garch_q':q,'converged':False,'error':f'{type(e).__name__}: {e}'})
            print(f'[{fold_id}] GARCH({p},{q}) failed: {e}',flush=True)
    if winner is None:
        raise AuditError(f'No converged GARCH configuration in {fold_id}')
    # Generate test scores ONLY after selecting model/threshold on validation.
    _,te_candle=model_scores(va_res,te_res,train_res,winner['fit'],winner['train_vol'],winner['p'],winner['q'])
    te_table=aggregate_scores(frames['test'],pd.read_parquet(prepared/fold_id/'metadata'/'test_sequence_metadata.parquet'),make_candle_frame(frames['test'],te_candle))
    fold_dir=outroot/fold_id
    fold_dir.mkdir(parents=True,exist_ok=False)
    for split,table in [('validation',winner['va_table']),('test',te_table)]:
        table.to_csv(fold_dir/f'arima_garch_{split}.csv',index=False,lineterminator='\n')
    audit={
        'fold':fold_id,'phase':'6F','protocol':'last_causal3','score_aggregation':'max_60',
        'source_original_url':ORIGINAL_REPO,'source_original_git_blob_sha':ORIGINAL_BLOB_SHA,
        'methodological_adaptation':'Train-only ARIMA search or prespecified fixed smoke; train-only GARCH fit; validation-only GARCH/threshold selection; frozen params on test',
        'mode':args.search_mode,'arima_order':list(order),
        'arima_return_scale':arima_scale,
        'arima_numeric_scaling':'train-only std normalization for ARIMA; innovations unscaled before GARCH',
        'arima_aic':float(result.aic),'arima_bic':float(result.bic),
        'arima_mle_converged':True,'arima_search':search_log,
        'garch_candidates':selection,'selected_garch':[winner['p'],winner['q']],
        'selected_validation_balanced_accuracy':winner['ba'],'selection_threshold_recomputed_by_fairness_runner':True,
        'versions':versions,'elapsed_model_seconds':time.monotonic()-t0,
        'sha256':{split:sha256(prepared/fold_id/'splits'/f'{split}.parquet') for split in ('train','validation','test')},
        'output_hashes':{s:sha256(fold_dir/f'arima_garch_{s}.csv') for s in ('validation','test')},
        'limitations':['The ARIMA/GARCH fit regards observed candles as a sequence despite chronological gaps; metadata restricts windows to contiguous 5-minute segments.',
                       'Maximum-window score flags any candle, whereas Phase6F proxy label uses only final candle.',
                       'Fixed-mode historic order was chosen on a different experiment and is a smoke test, not fully independent per-fold order selection.',
                       'Compact mode uses a REDUCED four-order ARIMA search, not the historical 108-order grid.']}
    (fold_dir/'arima_garch_provenance.json').write_text(json.dumps(audit,indent=2,allow_nan=False),encoding='utf-8')
    print(f'[{fold_id}] Saved validation and test sequence scores to {fold_dir}',flush=True)
    return audit


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',type=Path,default=Path.cwd())
    p.add_argument('--prepared-root',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--folds',type=int,nargs='+',default=[1])
    p.add_argument('--search-mode',choices=['fixed','compact','full'],default='fixed')
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--run',action='store_true')
    args=p.parse_args(argv)
    root=args.repo_root.resolve();prepared=(args.prepared_root or (root/'reproduction/phase6/walkforward_prepared_01')).resolve()
    design_path=prepared/'walkforward_design_manifest.json'
    design=json.loads(design_path.read_text(encoding='utf-8'))
    if design.get('phase')!='6F' or design.get('protocol')!='last_causal3' or len(design.get('folds',[]))!=5 or design.get('sequence_length')!=60:
        raise AuditError('Wrong Phase6F design manifest')
    if len(set(args.folds))!=len(args.folds) or not args.folds or any(n not in range(1,6) for n in args.folds):
        raise AuditError('--folds must be distinct indices 1..5')
    print('Phase6F manifest validated; source fingerprint:',design['source_sha256'],flush=True)
    for number in args.folds:
        fold=design['folds'][number-1]
        if fold['fold']!=number:
            raise AuditError('Unexpected fold ordering in design')
        print('  fold',number,':','/'.join(str(fold['parts'][s]['sequences']) for s in ('train','validation','test')),flush=True)
    if args.preflight:
        for number in args.folds:
            verify_fold(prepared,design,number)
        print('PRE-FLIGHT PASS: hashes, chronological splits, tensors and labels verified; no model fitting or output written')
        return
    if args.out is None:
        raise AuditError('Explicit --out required')
    outroot=(root/args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    if outroot.exists():
        raise AuditError(f'Output already exists; choose a NEW directory: {outroot}')
    if outroot==root or outroot==prepared or root not in outroot.parents:
        raise AuditError('Output must be a fresh directory under the thesis repository')
    ARIMA,arch_model,versions=require_deps()
    for number in args.folds:
        verify_fold(prepared,design,number)
    print(f'Starting {args.search_mode} mode: '+('108 ARIMA candidates per fold (VERY EXPENSIVE)' if args.search_mode=='full' else 'four train-BIC ARIMA candidates + 3 validation GARCH candidates' if args.search_mode=='compact' else 'fixed historical order - SMOKE ONLY'),flush=True)
    outroot.mkdir(parents=True,exist_ok=False)
    try:
        for number in args.folds:
            run_fold(args,prepared,design,number,ARIMA,arch_model,versions,outroot)
    except BaseException:
        print(f'INCOMPLETE ARIMA-GARCH export under {outroot}; do not use as final scores',file=sys.stderr)
        raise
    print(f'DONE. Score exports for {len(args.folds)} fold(s) under {outroot}',flush=True)


if __name__=='__main__':
    main()
