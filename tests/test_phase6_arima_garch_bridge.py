from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from phase6_arima_garch_bridge import AuditError, aggregate_scores, source_inventory


def sample_data():
    dates1=pd.date_range('2025-01-01',periods=61,freq='5min',tz='UTC')
    dates2=pd.date_range('2025-01-03',periods=61,freq='5min',tz='UTC')
    dates=dates1.append(dates2)
    source=pd.DataFrame({'Date':dates,'segment_id':[1]*61+[2]*61})
    meta=pd.DataFrame({'sequence_id':[0,1,2,3], 'segment_id':[1,1,2,2],
        'end_timestamp':[dates[59],dates[60],dates[120],dates[121]]})
    external=pd.DataFrame({'timestamp':dates,'segment_id':source['segment_id'],
                           'score':list(range(61))+list(range(61,122))})
    return source,meta,external


def test_endpoints_and_rolling_max():
    source,meta,external=sample_data()
    out=aggregate_scores(source,meta,external)
    assert len(out)==4
    assert list(out['score'])==[59.,60.,120.,121.]
    assert pd.to_datetime(out['end_timestamp'],utc=True).tolist()==pd.to_datetime(meta['end_timestamp'],utc=True).tolist()


def test_reject_timestamp_drift():
    source,meta,external=sample_data()
    external.loc[60,'timestamp']=external.loc[59,'timestamp']
    with pytest.raises(AuditError,match='timestamps'):
        aggregate_scores(source,meta,external)


def test_reject_segment_mismatch():
    source,meta,external=sample_data()
    external.loc[61,'segment_id']=1
    with pytest.raises(AuditError,match='segment IDs'):
        aggregate_scores(source,meta,external)


def test_reject_label_window_mismatch():
    source,meta,external=sample_data()
    meta.loc[1,'end_timestamp']=meta.loc[0,'end_timestamp']
    with pytest.raises(AuditError,match='endpoints'):
        aggregate_scores(source,meta,external)


def test_reject_lookahead_in_split_gap():
    source,meta,external=sample_data()
    source.loc[18:60,'Date']+=pd.Timedelta(minutes=5)
    external.loc[18:60,'timestamp']=source.loc[18:60,'Date']
    with pytest.raises(AuditError,match='discontinuity'):
        aggregate_scores(source,meta,external)


def test_reject_nonfinite_and_negative_scores():
    source,meta,external=sample_data()
    external.loc[1,'score']=np.nan
    with pytest.raises(AuditError,match='finite'):
        aggregate_scores(source,meta,external)
    external.loc[1,'score']=-1
    with pytest.raises(AuditError,match='finite'):
        aggregate_scores(source,meta,external)


def test_inventory_excludes_venv(tmp_path):
    (tmp_path/'my_arima.py').write_text('from statsmodels.tsa.arima.model import ARIMA\n')
    (tmp_path/'.venv').mkdir()
    (tmp_path/'.venv'/'garch.py').write_text('from arch import arch_model\n')
    found=source_inventory(tmp_path)
    assert len(found)==1 and found[0]['path']=='my_arima.py'
