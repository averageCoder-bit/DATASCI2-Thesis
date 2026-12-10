"""No model training needed; fast guardrail tests for Phase 6F."""
import unittest
import numpy as np
import pandas as pd
from src.experiments.phase6.prepare_walkforward import fold_bounds,assert_chronological,label_last_causal3
from src.experiments.phase6.run_walkforward import parse_seeds,parse_folds
from src.experiments.phase6.report_walkforward import summarize

class Phase6WalkforwardTests(unittest.TestCase):
    def test_five_disjoint_forward_test_ranges(self):
        b=fold_bounds(188338)
        self.assertEqual(len(b),5)
        self.assertEqual(b[0]['train'],[0,int(188338*.4)])
        self.assertEqual(b[-1]['test'][1],188338)
        for i,fold in enumerate(b):
            self.assertLess(fold['train'][1],fold['validation'][1])
            self.assertLess(fold['validation'][1],fold['test'][1])
            self.assertEqual(fold['train'][1],fold['validation'][0])
            self.assertEqual(fold['validation'][1],fold['test'][0])
            if i:
                self.assertEqual(b[i-1]['test'][1],fold['test'][0])
                self.assertGreater(b[i]['train'][1],b[i-1]['train'][1])

    def test_strict_dates_prevent_leak(self):
        dates=pd.date_range('2026-01-01',periods=180,freq='5min',tz='UTC')
        def part(lo,hi):
            f=pd.DataFrame({'Date':dates[lo:hi], **{col:np.full(hi-lo,1.0) for col in
                ('log_return','range_pct','body_pct','upper_wick_pct',
                 'lower_wick_pct','rolling_volatility','rolling_mean_return')}})
            return f
        pieces={'train':part(0,60),'validation':part(60,120),'test':part(120,180)}
        assert_chronological(pieces)
        pieces['validation'].loc[pieces['validation'].index[0],'Date']=dates[59]
        with self.assertRaises(ValueError):
            assert_chronological(pieces)

    def test_label_end_candle_and_boundary_only(self):
        dates=pd.date_range('2026-03-01',periods=70,freq='5min',tz='UTC')
        df=pd.DataFrame({'Date':dates,'segment_id':1,'log_return':np.zeros(70),
                         'range_pct':np.zeros(70),'rolling_volatility':np.zeros(70)})
        df.loc[10,'log_return']=100.0 # old flag, not final candle
        df.loc[64,'range_pct']=.5 # final-candle flag for window ending 64
        meta=pd.DataFrame({'sequence_id':[0,1], 'segment_id':[1,1],
                           'end_timestamp':[dates[63],dates[64]]})
        y=label_last_causal3(df,meta,{'extreme_return':1.,'range_expansion':.1,'volatility_burst':.1})
        self.assertEqual(y['last_causal3'].tolist(),[0,1])
        # Anything AFTER the window must not change the label of that window.
        df.loc[69,'log_return']=1000.
        z=label_last_causal3(df,meta,{'extreme_return':1.,'range_expansion':.1,'volatility_burst':.1})
        self.assertEqual(z['last_causal3'].tolist(),[0,1])

    def test_missing_sequence_endpoint_fails(self):
        df=pd.DataFrame({'Date':pd.date_range('2026-01-01',periods=4,freq='5min',tz='UTC'),
                         'segment_id':0,'log_return':0.,'range_pct':0.,'rolling_volatility':0.})
        meta=pd.DataFrame({'sequence_id':[0], 'segment_id':[0],
                           'end_timestamp':[pd.Timestamp('2027-01-01',tz='UTC')]})
        with self.assertRaises(ValueError):
            label_last_causal3(df,meta,{'extreme_return':1.,'range_expansion':1.,'volatility_burst':1.})

    def test_seed_and_fold_parser(self):
        self.assertEqual(parse_seeds('42,123,2026'),[42,123,2026])
        self.assertEqual(parse_folds('all'),[1,2,3,4,5])
        self.assertEqual(parse_folds('3,1'),[1,3])
        for bad in ['42,42','42,foo','']:
            with self.assertRaises(ValueError):parse_seeds(bad)
        for bad in ['6','1,1','x']:
            with self.assertRaises(ValueError):parse_folds(bad)

    def test_fold_aggregation_does_not_pseudoreplicate_seeds(self):
        fold_reports=[]
        metrics=('precision','recall','f1','balanced_accuracy','roc_auc','average_precision')
        for fold,offset in ((1,.02),(2,-.01)):
            baseline={m:.5 for m in metrics}
            rows=[]
            for seed in [42,123]:
                rows.append({'seed':seed,
                             **{f'lstm_{m}':.5+offset for m in metrics},
                             **{f'median_{m}':.5 for m in metrics},
                             **{f'delta_{m}':offset for m in metrics}})
            fold_reports.append({'fold':fold,'seeds':[42,123],'test_n':100,
                                 'test_positive':10,'baseline':baseline,'per_seed':rows})
        result=summarize(fold_reports)
        self.assertEqual(result['n_folds'],2)
        self.assertEqual(result['aggregate_fold_deltas']['roc_auc']['n_folds'],2)
        self.assertAlmostEqual(result['aggregate_fold_deltas']['roc_auc']['mean_fold_delta'],.005)
        self.assertEqual(result['aggregate_fold_deltas']['roc_auc']['folds_lstm_better'],1)

if __name__=='__main__':unittest.main()
