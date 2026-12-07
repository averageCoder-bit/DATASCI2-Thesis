"""Synthetic Phase 6 tests; no market data or TensorFlow required."""
import unittest
import numpy as np
import pandas as pd
from src.experiments.phase6.label_protocols import sequence_label_variants
from src.experiments.phase6.median_baseline import median_mae
from src.experiments.phase6.shared_threshold import calibrate_and_evaluate

class Phase6Contracts(unittest.TestCase):
    def test_label_variants_keep_historical_rule_and_exclude_flash_for_causal(self):
        times=pd.date_range('2026-01-01',periods=120,freq='5min',tz='UTC')
        df=pd.DataFrame({'Date':times,'segment_id':[7]*120})
        for c in ('extreme_return','range_expansion','volatility_burst','flash_movement'):
            df[c]=False
        df.loc[21,'extreme_return']=True
        df.loc[87,'flash_movement']=True
        df.loc[119,'volatility_burst']=True
        meta=pd.DataFrame({'sequence_id':[0,1], 'segment_id':[7,7],
                'start_timestamp':[times[0],times[60]],
                'end_timestamp':[times[59],times[119]]})
        labels=sequence_label_variants(df,meta)
        self.assertEqual(labels.original_any60.tolist(),[1,1])
        self.assertEqual(labels.last_causal3.tolist(),[0,1])
        self.assertEqual(labels.at_least2_causal3.tolist(),[0,0])
        self.assertEqual(labels.flash_any60.tolist(),[0,1])

    def test_metadata_mismatch_must_fail(self):
        ts=pd.date_range('2026-01-01',periods=60,freq='5min',tz='UTC')
        df=pd.DataFrame({'Date':ts,'segment_id':[0]*60})
        for c in ('extreme_return','range_expansion','volatility_burst','flash_movement'):
            df[c]=False
        meta=pd.DataFrame({'sequence_id':[0],'segment_id':[0],
               'start_timestamp':[ts[0]],'end_timestamp':[ts[58]]})
        with self.assertRaises(ValueError):
            sequence_label_variants(df,meta)

    def test_median_score(self):
        arr=np.ones((2,60,7),dtype=np.float32)
        arr[1]=3
        got=median_mae(arr,np.ones(7))
        np.testing.assert_allclose(got,[0,2])

    def test_balanced_accuracy_rule(self):
        scores_val=np.array([.1,.2,.5,.8])
        y_val=np.array([0,0,1,1])
        scores_test=np.array([.1,.6,.9,.3])
        y_test=np.array([0,1,1,0])
        result=calibrate_and_evaluate(scores_val,y_val,scores_test,y_test)
        self.assertEqual(result['selection']['threshold'],.5)
        self.assertEqual(result['test_metrics']['balanced_accuracy'],1)

if __name__=='__main__':unittest.main()
