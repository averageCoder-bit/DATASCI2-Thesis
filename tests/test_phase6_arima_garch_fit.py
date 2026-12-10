import numpy as np
import pytest
from phase6_arima_garch_fit import volatility_roll_forward, max_ba_threshold, arima_grid_search, COMPACT_ARIMA_ORDERS


def test_garch_forecast_uses_prior_residual_only():
    sig=volatility_roll_forward(np.array([3.,4.]),omega=1.0,
        alphas=np.array([0.5]),betas=np.array([0.25]),
        history_residuals=np.array([1.]),history_sigma=np.array([2.]))
    # All residuals are in original log-return units; internal *100.
    var1=1+0.5*(100*1)**2+0.25*(100*2)**2
    var2=1+0.5*(100*3)**2+0.25*var1
    assert np.allclose(sig,[np.sqrt(var1)/100,np.sqrt(var2)/100])


def test_current_residual_cannot_change_own_sigma():
    kw=dict(omega=0.15,alphas=np.array([0.1]),betas=np.array([0.8]),
            history_residuals=np.array([0.01]),history_sigma=np.array([0.1]))
    a=volatility_roll_forward(np.array([0.01,0.02]),**kw)
    b=volatility_roll_forward(np.array([9999.,0.02]),**kw)
    assert a[0]==b[0] and a[1]!=b[1]


def test_threshold_prefers_smallest_equal_max_ba():
    y=[0,1,0,1]
    s=[0.1,0.8,0.2,0.9]
    thresh,ba=max_ba_threshold(y,s)
    assert thresh==0.8 and ba==1.0


def test_threshold_requires_two_classes():
    with pytest.raises(Exception):max_ba_threshold([1,1],[1.,2.])


def test_fixed_smoke_order_skips_search():
    def unreachable(*args,**kwargs): raise AssertionError('no ARIMA fits should occur in fixed-order selection')
    order,log=arima_grid_search(np.arange(5),unreachable,mode="fixed")
    assert order==(1,0,0) and len(log)==1


def test_compact_grid_picks_smallest_bic_from_train_only():
    class Result:
        def __init__(self,bic,aic):
            self.bic=bic;self.aic=aic;self.mle_retvals={'converged':True}
    class Candidate:
        def __init__(self,order): self.order=order
        def fit(self, **kwargs):
            return Result({(0,0,0):5,(1,0,0):2,(0,0,1):3,(1,0,1):1}[self.order],1.)
    class SpyARIMA:
        seen=[]
        def __new__(cls, data,*,order,trend):
            cls.seen.append((data.copy(),order,trend))
            return Candidate(order)
    train=np.array([2.,5.,8.])
    selected,log=arima_grid_search(train,SpyARIMA,mode='compact')
    assert selected==(1,0,1) and len(log)==4
    assert set(x[1] for x in SpyARIMA.seen)==set(COMPACT_ARIMA_ORDERS)
    assert all(np.array_equal(x[0],train) for x in SpyARIMA.seen)

def test_bad_arima_mode_is_rejected():
    with pytest.raises(Exception):arima_grid_search(np.ones(5),None,mode='invalid')

def test_validation_cutoff_is_strictly_score_based():
    y=[0,1,0,1,1,0]
    s=[.1,.1,.7,.7,.9,.9]
    cutoff,ba=max_ba_threshold(y,s)
    assert cutoff in {0.1,0.7,0.9} or cutoff>max(s)
    assert 0.5<=ba<=1

def test_changing_future_residuals_cannot_change_past_conditional_vol():
    kwargs=dict(omega=.2,alphas=np.array([.12]),betas=np.array([.75]),
                history_residuals=np.array([.02]),history_sigma=np.array([.03]))
    x=volatility_roll_forward(np.array([.001,.02,.03]),**kwargs)
    z=volatility_roll_forward(np.array([.001,20.,999.]),**kwargs)
    assert x[0]==z[0] and x[1]==z[1]


def test_arima_test_residuals_do_not_look_ahead_if_statsmodels_available():
    pytest.importorskip('statsmodels')
    from statsmodels.tsa.arima.model import ARIMA
    from phase6_arima_garch_fit import sequential_residuals
    rng=np.random.default_rng(56)
    tr=rng.normal(scale=.01,size=90)
    va=rng.normal(scale=.01,size=14)
    te=rng.normal(scale=.01,size=8)
    model=ARIMA(tr,order=(1,0,0),trend='c').fit()
    a_val,a_test=sequential_residuals(model,va,te)
    changed=te.copy();changed[-2:]+=100.
    b_val,b_test=sequential_residuals(model,va,changed)
    assert np.array_equal(a_val,b_val)
    assert np.allclose(a_test[:-2],b_test[:-2],atol=1e-12,rtol=1e-12)


def test_arima_scaling_uses_training_standard_deviation():
    from phase6_arima_garch_fit import select_arima_numeric_scale
    tr=np.array([.0001, -.0002, .0003, -.0004]*20)
    scale=select_arima_numeric_scale(tr)
    assert np.isclose(np.std(tr*scale),1.0)
    assert np.isclose(scale,1.0/np.std(tr))


def test_arima_scaling_rejects_constant_inputs():
    from phase6_arima_garch_fit import select_arima_numeric_scale
    with pytest.raises(Exception):
        select_arima_numeric_scale(np.zeros(80))


def test_scaled_arima_training_converges_and_residuals_have_original_scale():
    pytest.importorskip('statsmodels')
    from statsmodels.tsa.arima.model import ARIMA
    from phase6_arima_garch_fit import select_arima_numeric_scale, fit_arima_scaled, sequential_residuals
    rng=np.random.default_rng(991)
    tr=rng.normal(scale=.00025,size=360)
    va=rng.normal(scale=.00025,size=44)
    te=rng.normal(scale=.00025,size=32)
    scale=select_arima_numeric_scale(tr)
    fit=fit_arima_scaled(tr*scale,ARIMA,(1,0,0))
    tr_res=np.asarray(fit.resid)/scale
    va_res,te_res=sequential_residuals(fit,va,te,scale=scale)
    assert fit.mle_retvals['converged']
    assert tr_res.shape == tr.shape and va_res.shape == va.shape and te_res.shape == te.shape
    assert .00002 < np.std(va_res) < .002
    modified=te.copy();modified[-1]+=0.02
    a,b=sequential_residuals(fit,va,modified,scale=scale)
    assert np.allclose(va_res,a,rtol=0,atol=1e-12)
    assert np.allclose(te_res[:-1],b[:-1],rtol=0,atol=1e-12)
